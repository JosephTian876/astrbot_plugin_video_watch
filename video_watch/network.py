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
SUPPORTED_CDP_SCHEMES: frozenset[str] = frozenset(("http", "ws"))
LOOPBACK_CDP_HOSTS: frozenset[str] = frozenset(("127.0.0.1", "localhost", "::1"))


class ProxyDeliveryError(httpx.ProxyError):
    """Raised when an explicit proxy fails; never silently falls back to direct egress."""

    def __init__(self, message: str, *, redacted_proxy: str = "") -> None:
        super().__init__(message)
        self.redacted_proxy = redacted_proxy


def wrap_proxy_error(exc: BaseException, proxy_url: str) -> ProxyDeliveryError:
    """Wrap any proxy transport error with credential-redacted diagnostics."""
    safe_proxy = redact_proxy_url(proxy_url) or "<configured-proxy>"
    return ProxyDeliveryError(
        f"代理连接失败（已禁止静默回退直连，proxy={safe_proxy}）：{type(exc).__name__}",
        redacted_proxy=safe_proxy,
    )


class StrictProxyAsyncClient(httpx.AsyncClient):
    """`httpx.AsyncClient` that strictly enforces configured proxy and never falls back direct."""

    def __init__(self, *args: Any, configured_proxy_url: str = "", **kwargs: Any) -> None:
        self._configured_proxy_url = str(configured_proxy_url or "").strip()
        super().__init__(*args, **kwargs)

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        try:
            return await super().send(request, **kwargs)
        except (httpx.ProxyError, httpx.ConnectError, httpx.ConnectTimeout) as exc:
            if self._configured_proxy_url:
                wrapped = wrap_proxy_error(exc, self._configured_proxy_url)
                logger.warning("%s", wrapped)
                raise wrapped from exc
            raise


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
    """Create an ``httpx.AsyncClient`` enforcing domestic proxy isolation & no silent direct fallback."""
    has_transport = kwargs.get("transport") is not None
    eff_proxy, _ = _extract_proxy_settings(
        config,
        proxy_url=proxy_url,
        respect_env_proxy=respect_env_proxy,
    )
    proxy_kwargs = resolve_httpx_proxy_kwargs(
        config,
        proxy_url=proxy_url,
        respect_env_proxy=respect_env_proxy,
        has_custom_transport=has_transport,
    )
    merged = {**proxy_kwargs, **kwargs}
    if eff_proxy:
        return StrictProxyAsyncClient(configured_proxy_url=eff_proxy, **merged)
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


def validate_cdp_url(raw: str) -> str:
    """Validate and normalize an optional local-loopback CDP endpoint URL (anti-SSRF).

    - Empty / whitespace-only returns ``""``.
    - Non-empty input must strictly use ``http`` or ``ws`` on a loopback host
      (``127.0.0.1``, ``localhost``, or ``::1``) with an explicit port ``1..65535``,
      no credentials, no control characters, no fragment, and no query string.
    - ``http`` endpoints allow only an empty path or ``/`` and normalize without trailing ``/``.
    - ``ws`` endpoints additionally allow ``/devtools/...`` paths.
    """
    raw_s = str(raw or "")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_s):
        raise ValueError("本机浏览器调试地址不能包含控制字符或换行")
    cleaned = raw_s.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("本机浏览器调试地址不能包含空白字符")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("本机浏览器调试地址格式无效，请填写如 http://127.0.0.1:9222") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in SUPPORTED_CDP_SCHEMES:
        raise ValueError("本机浏览器调试地址仅支持 http:// 或 ws:// 协议（如 http://127.0.0.1:9222）")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("本机浏览器调试地址不允许包含用户名或密码")
    if parsed.fragment:
        raise ValueError("本机浏览器调试地址不允许包含 # 片段")
    if parsed.query:
        raise ValueError("本机浏览器调试地址不允许包含查询参数")

    host = (parsed.hostname or "").strip().lower()
    if host not in LOOPBACK_CDP_HOSTS:
        raise ValueError("为防止 SSRF 风险，调试地址仅允许本机回环（127.0.0.1、localhost 或 [::1]）")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("本机浏览器调试地址端口无效（需为 1–65535 整数）") from exc
    if port is None or port < 1 or port > 65535:
        raise ValueError("本机浏览器调试地址必须指定有效端口（1–65535），例如 http://127.0.0.1:9222")

    path = parsed.path or ""
    host_fmt = f"[{host}]" if ":" in host else host
    if scheme == "http":
        if path not in ("", "/"):
            raise ValueError("http 调试地址仅允许根路径，例如 http://127.0.0.1:9222")
        return f"http://{host_fmt}:{port}"

    if path not in ("", "/") and not path.startswith("/devtools/"):
        raise ValueError("ws 调试地址路径仅允许 /devtools/... 或根路径")
    decoded_once = unquote(path)
    decoded_twice = unquote(decoded_once)
    for cand_path in (path, decoded_once, decoded_twice):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cand_path):
            raise ValueError("ws 调试地址路径包含非法控制字符")
        if "\\" in cand_path:
            raise ValueError("ws 调试地址路径不允许包含反斜杠")
        if ".." in cand_path.split("/"):
            raise ValueError("ws 调试地址路径不合法")
    norm_path = "" if path in ("", "/") else path
    return f"ws://{host_fmt}:{port}{norm_path}"
