"""Bilibili WBI request signing helper with 6-hour key caching and -352 invalidation."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from ..base import BilibiliTransportError, RateLimitError

BILI_NAV_URL = "https://api.bilibili.com/x/web-interface/nav"

# Official Bilibili WBI mixin permutation table (64 indices, truncated to 32 chars).
MIXIN_KEY_ENC_TAB: tuple[int, ...] = (
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
)

_WBI_UNSAFE_CHARS_RE = re.compile(r"[!'()*]")

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}


def extract_wbi_key_from_url(url: str) -> str:
    """Extract hex WBI key stem from `img_url` or `sub_url`."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    filename = cleaned.rsplit("/", 1)[-1]
    return filename.split(".", 1)[0].strip()


def derive_mixin_key(img_key: str, sub_key: str) -> str:
    """Permute `img_key + sub_key` with `MIXIN_KEY_ENC_TAB` and take first 32 chars."""
    combined = f"{img_key}{sub_key}"
    if not combined:
        raise ValueError("WBI img_key and sub_key must not be empty")
    return "".join(
        combined[idx] for idx in MIXIN_KEY_ENC_TAB if idx < len(combined)
    )[:32]


def sanitize_wbi_value(value: Any) -> str:
    """Strip characters disallowed by Bilibili WBI signing (`!'()*`)."""
    return _WBI_UNSAFE_CHARS_RE.sub("", str(value))


def sign_wbi_params(
    params: Mapping[str, Any],
    img_key: str,
    sub_key: str,
    *,
    wts: int | None = None,
) -> dict[str, str]:
    """Sign query parameters with Bilibili WBI (`wts` + `w_rid`)."""
    mixin_key = derive_mixin_key(img_key, sub_key)
    ts = int(time.time()) if wts is None else int(wts)

    raw_items: dict[str, str] = {}
    for k, v in params.items():
        if v is None or k == "w_rid":
            continue
        raw_items[str(k)] = sanitize_wbi_value(v)
    raw_items["wts"] = str(ts)

    sorted_items = dict(sorted(raw_items.items(), key=lambda kv: kv[0]))
    query = urllib.parse.urlencode(sorted_items, quote_via=urllib.parse.quote)
    w_rid = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    sorted_items["w_rid"] = w_rid
    return sorted_items


class WbiSigner:
    """Async WBI key cache and request parameter signer (6h TTL + invalidation)."""

    def __init__(
        self,
        *,
        ttl_s: float = 6 * 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_s = max(60.0, float(ttl_s))
        self._clock = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._img_key: str = ""
        self._sub_key: str = ""
        self._fetched_at: float = 0.0

    @property
    def has_valid_keys(self) -> bool:
        return bool(
            self._img_key
            and self._sub_key
            and (self._clock() - self._fetched_at) < self.ttl_s
        )

    def set_keys(self, img_key: str, sub_key: str) -> None:
        """Warm cache directly with known WBI keys."""
        if img_key and sub_key:
            self._img_key = img_key.strip()
            self._sub_key = sub_key.strip()
            self._fetched_at = self._clock()

    def set_keys_from_urls(self, img_url: str, sub_url: str) -> None:
        """Warm cache from `/x/web-interface/nav` `wbi_img` URLs."""
        ik = extract_wbi_key_from_url(img_url)
        sk = extract_wbi_key_from_url(sub_url)
        self.set_keys(ik, sk)

    def invalidate(self) -> None:
        """Drop cached WBI keys (call on `code == -352` or HTTP `412`)."""
        self._img_key = ""
        self._sub_key = ""
        self._fetched_at = 0.0

    async def get_keys(
        self,
        client: httpx.AsyncClient,
        *,
        headers: Mapping[str, str] | None = None,
        cookies: Mapping[str, str] | None = None,
        force_refresh: bool = False,
        timeout_s: float = 15.0,
    ) -> tuple[str, str]:
        """Return cached `(img_key, sub_key)` or fetch fresh keys from `/x/web-interface/nav`."""
        if not force_refresh and self.has_valid_keys:
            return self._img_key, self._sub_key

        async with self._lock:
            if not force_refresh and self.has_valid_keys:
                return self._img_key, self._sub_key

            req_headers = dict(_DEFAULT_HEADERS)
            if headers:
                req_headers.update({str(k): str(v) for k, v in headers.items()})
            if cookies:
                req_headers["Cookie"] = "; ".join(
                    f"{k}={v}" for k, v in cookies.items() if v
                )

            try:
                resp = await client.get(
                    BILI_NAV_URL,
                    headers=req_headers,
                    timeout=timeout_s,
                )
            except httpx.HTTPError as exc:
                raise BilibiliTransportError(
                    f"Failed to fetch Bilibili WBI keys from nav: {exc}"
                ) from exc

            if resp.status_code == 412:
                raise RateLimitError("Bilibili /nav returned HTTP 412 (risk control)")
            if resp.status_code != 200:
                raise BilibiliTransportError(
                    f"Bilibili /nav returned HTTP {resp.status_code}"
                )

            try:
                payload = resp.json()
            except ValueError as exc:
                raise BilibiliTransportError("Bilibili /nav returned invalid JSON") from exc

            data = payload.get("data") if isinstance(payload, Mapping) else None
            wbi_img = data.get("wbi_img") if isinstance(data, Mapping) else None
            if not isinstance(wbi_img, Mapping):
                raise BilibiliTransportError(
                    f"Bilibili /nav missing data.wbi_img (code={payload.get('code') if isinstance(payload, Mapping) else '?'})"
                )

            img_key = extract_wbi_key_from_url(str(wbi_img.get("img_url") or ""))
            sub_key = extract_wbi_key_from_url(str(wbi_img.get("sub_url") or ""))
            if not img_key or not sub_key:
                raise BilibiliTransportError("Bilibili /nav returned empty WBI keys")

            self._img_key = img_key
            self._sub_key = sub_key
            self._fetched_at = self._clock()
            return self._img_key, self._sub_key

    async def sign(
        self,
        params: Mapping[str, Any],
        client: httpx.AsyncClient,
        *,
        headers: Mapping[str, str] | None = None,
        cookies: Mapping[str, str] | None = None,
        force_refresh: bool = False,
        wts: int | None = None,
        timeout_s: float = 15.0,
    ) -> dict[str, str]:
        """Fetch/reuse WBI keys and return signed parameter dictionary."""
        img_key, sub_key = await self.get_keys(
            client,
            headers=headers,
            cookies=cookies,
            force_refresh=force_refresh,
            timeout_s=timeout_s,
        )
        return sign_wbi_params(params, img_key, sub_key, wts=wts)
