"""Domestic-API proxy isolation and unified httpx / Patchright proxy helpers.

Prevents host VPN / proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`,
Windows system proxy) from silently hijacking domestic Bilibili and Douyin
requests (which triggers -352 / 412 / captcha challenges), while still allowing
an explicit proxy URL or opt-in environment proxy inheritance when desired.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote, urlsplit

import httpx
from astrbot.api import logger

SUPPORTED_PROXY_SCHEMES: frozenset[str] = frozenset(
    ("http", "https", "socks5", "socks5h")
)


def redact_proxy_url(proxy_url: str) -> str:
    """Return a log-safe proxy URL with any embedded username/password masked."""
    raw = str(proxy_url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return "<invalid-proxy-url>"
    if not parsed.scheme or not parsed.netloc:
        return "<invalid-proxy-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    auth_part = "***@" if (parsed.username is not None or parsed.password is not None) else ""
    path_part = parsed.path if parsed.path and parsed.path != "/" else ""
    return f"{parsed.scheme.lower()}://{auth_part}{host}{port_part}{path_part}"


def validate_proxy_url(proxy_url: str) -> str:
    """Validate and normalize an optional proxy URL.

    Empty / whitespace-only input returns ``""`` (meaning no explicit proxy).
    Non-empty input must use one of ``http``, ``https``, ``socks5``, ``socks5h``
    and include a valid host.
    """
    cleaned = str(proxy_url or "").strip()
    if not cleaned:
        return ""
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("代理地址格式无效") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in SUPPORTED_PROXY_SCHEMES:
        supported = ", ".join(sorted(SUPPORTED_PROXY_SCHEMES))
        raise ValueError(
            f"不支持的代理协议 {scheme!r}，仅支持：{supported}"
        )
    if not parsed.hostname:
        raise ValueError(f"代理地址缺少主机名：{redact_proxy_url(cleaned)}")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"代理端口无效：{redact_proxy_url(cleaned)}") from exc
    return cleaned


def _extract_proxy_settings(
    config: Any | None = None,
    *,
    proxy_url: str | None = None,
    respect_env_proxy: bool | None = None,
) -> tuple[str, bool]:
    raw_proxy = (
        proxy_url
        if proxy_url is not None
        else (getattr(config, "proxy_url", "") if config is not None else "")
    )
    raw_respect = (
        respect_env_proxy
        if respect_env_proxy is not None
        else (
            bool(getattr(config, "respect_env_proxy", False))
            if config is not None
            else False
        )
    )
    return validate_proxy_url(str(raw_proxy or "")), bool(raw_respect)


def resolve_httpx_proxy_kwargs(
    config: Any | None = None,
    *,
    proxy_url: str | None = None,
    respect_env_proxy: bool | None = None,
    has_custom_transport: bool = False,
) -> dict[str, Any]:
    """Build ``httpx.AsyncClient`` proxy/trust_env keyword arguments.

    - Explicit ``proxy_url`` set -> ``{"proxy": proxy_url, "trust_env": False}``
      (unless a custom ``transport`` is supplied, in which case ``proxy`` is omitted).
    - Empty ``proxy_url`` + ``respect_env_proxy=False`` (default) -> ``{"trust_env": False}``.
    - Empty ``proxy_url`` + ``respect_env_proxy=True`` -> ``{"trust_env": True}``.
    """
    eff_proxy, eff_respect = _extract_proxy_settings(
        config,
        proxy_url=proxy_url,
        respect_env_proxy=respect_env_proxy,
    )
    if eff_proxy:
        result: dict[str, Any] = {"trust_env": False}
        if not has_custom_transport:
            result["proxy"] = eff_proxy
        return result
    return {"trust_env": eff_respect}


def build_httpx_client(
    config: Any | None = None,
    *,
    proxy_url: str | None = None,
    respect_env_proxy: bool | None = None,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Create an ``httpx.AsyncClient`` enforcing domestic proxy isolation."""
    has_transport = kwargs.get("transport") is not None
    proxy_kwargs = resolve_httpx_proxy_kwargs(
        config,
        proxy_url=proxy_url,
        respect_env_proxy=respect_env_proxy,
        has_custom_transport=has_transport,
    )
    merged = {**proxy_kwargs, **kwargs}
    return httpx.AsyncClient(**merged)


def resolve_playwright_proxy(
    config: Any | None = None,
    *,
    proxy_url: str | None = None,
    respect_env_proxy: bool | None = None,
) -> tuple[dict[str, str] | None, list[str]]:
    """Resolve Patchright/Chromium ``proxy`` dict and extra launch ``args``.

    - Explicit ``proxy_url`` -> ``({"server": ..., ...}, [])`` (converting
      ``socks5h`` to Chromium's ``socks5`` scheme).
    - Direct mode (empty ``proxy_url`` and ``respect_env_proxy=False``) ->
      ``(None, ["--no-proxy-server"])`` so Chromium bypasses OS/WinINET proxy.
    - Inherit mode (empty ``proxy_url`` and ``respect_env_proxy=True``) ->
      ``(None, [])``.
    """
    eff_proxy, eff_respect = _extract_proxy_settings(
        config,
        proxy_url=proxy_url,
        respect_env_proxy=respect_env_proxy,
    )
    if not eff_proxy:
        return (None, []) if eff_respect else (None, ["--no-proxy-server"])

    parsed = urlsplit(eff_proxy)
    scheme = (parsed.scheme or "http").lower()
    if scheme == "socks5h":
        scheme = "socks5"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    proxy_cfg: dict[str, str] = {"server": f"{scheme}://{host}{port_part}"}
    if parsed.username is not None:
        proxy_cfg["username"] = unquote(parsed.username)
    if parsed.password is not None:
        proxy_cfg["password"] = unquote(parsed.password)
    return proxy_cfg, []
