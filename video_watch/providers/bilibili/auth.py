"""Bilibili Web QR login, buvid3/buvid4 fingerprint injection, and session persistence.

Key live-verified behaviors:
- Cloud VPS IPs get HTTP 412 without `buvid3`/`buvid4`; `ensure_buvid()` fetches them
  unauthenticated from `/x/frontend/finger/spi` and caches them persistently (even after logout).
- QR poll status is in `data.code`: `86101` (waiting), `86090` (scanned), `86038` (expired), `0` (ok).
- 2026 cookie delivery: `SESSDATA`, `bili_jct`, `DedeUserID`, `DedeUserID__ckMd5`, `sid`
  arrive via `Set-Cookie` headers while `data.url` may be empty. Always read `Set-Cookie`
  first, falling back to `data.url` query params.
- Secrets (`SESSDATA`, `bili_jct`, `refresh_token`) are persisted ONLY in `bili_session.json`
  and NEVER returned in `get_account_info()` or logged.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import os
import re
import time
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from astrbot.api import logger

from ...models import BiliAccountInfo, WatchConfig
from ...network import build_httpx_client
from ..base import BilibiliTransportError, RateLimitError
from ..cookie_import import (
    detect_import_format,
    extract_cookie_map,
    extract_refresh_token,
)

BILI_HOME_URL = "https://www.bilibili.com/"
BILI_SPI_URL = "https://api.bilibili.com/x/frontend/finger/spi"
BILI_QR_GENERATE_URL = (
    "https://passport.bilibili.com/x/passport-login/web/qrcode/generate"
)
BILI_QR_POLL_URL = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"
BILI_NAV_URL = "https://api.bilibili.com/x/web-interface/nav"
BILI_COOKIE_INFO_URL = "https://passport.bilibili.com/x/passport-login/web/cookie/info"
BILI_CORRESPOND_URL = "https://www.bilibili.com/correspond/1/{correspond_path}"
BILI_COOKIE_REFRESH_URL = (
    "https://passport.bilibili.com/x/passport-login/web/cookie/refresh"
)
BILI_CONFIRM_REFRESH_URL = (
    "https://passport.bilibili.com/x/passport-login/web/confirm/refresh"
)

# Public RSA-1024 key published by Bilibili Web Passport for correspondPath OAEP-SHA256
_BILI_CORRESPOND_PUBLIC_KEY_PEM: bytes = (
    b"-----BEGIN PUBLIC KEY-----\n"
    b"MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQDLgd2OAkcGVtoE3ThUREbio0Eg\n"
    b"Uc/prcajMKXvkCKFCWhJYJcLkcM2DKKcSeFpD/j6Boy538YXnR6VhcuUJOhH2x71\n"
    b"nzPjfdTcqMz7djHum0qSZA0AyCBDABUqCrfNgCiJ00Ra7GmRj+YCK1NJEuewlb40\n"
    b"JNrRuoEUXpabUzGB8QIDAQAB\n"
    b"-----END PUBLIC KEY-----\n"
)
_REFRESH_CSRF_RE = re.compile(
    r'<div\s+id=["\']1-name["\'][^>]*>\s*([^<\s]+)\s*</div>',
    re.IGNORECASE,
)

BILI_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/136.0.0.0 Safari/537.36"
)

def _mask_uid(uid: Any) -> str:
    """Mask numeric Bilibili UID for logs (keep at most last 3 digits)."""
    s = str(uid or "").strip()
    if not s or s == "0" or len(s) <= 3:
        return "***"
    return f"***{s[-3:]}"


BILI_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": BILI_DESKTOP_UA,
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

QR_TTL_SECONDS = 180.0
BUVID_TTL_SECONDS = 7 * 86_400.0
_B_NUT_PROBE_TIMEOUT_S = 6.0

_AUTH_COOKIE_KEYS: tuple[str, ...] = (
    "SESSDATA",
    "bili_jct",
    "DedeUserID",
    "DedeUserID__ckMd5",
    "sid",
)
# Whitelist of real browser session cookies preserved ONLY when explicitly provided via
# `import_cookies()` (never synthesized/forged, never sent on anonymous/CDN/guest requests).
_IMPORT_EXTRA_COOKIE_KEYS: tuple[str, ...] = (
    "bili_ticket",
    "bili_ticket_expires",
    "_uuid",
    "b_lsid",
    "buvid_fp",
    "rpdid",
)
_IMPORT_EXTRA_COOKIE_KEY_LOOKUP: dict[str, str] = {
    k.lower(): k for k in _IMPORT_EXTRA_COOKIE_KEYS
}
_SET_COOKIE_PAIR_RE = re.compile(r"^\s*([^=;\s]+)=([^;]*)")


def _sanitize_cookie_value(raw: Any, *, max_len: int = 2048) -> str:
    """Return a header-safe cookie value or empty string when invalid."""
    val = str(raw or "").strip()
    if not val or len(val) > max_len:
        return ""
    if any(ch in val for ch in (";", "\r", "\n", "\x00")):
        return ""
    return val


def render_qr_png_bytes(url: str) -> bytes:
    """Render a Bilibili passport QR login URL into in-memory PNG bytes."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Cannot render QR image from empty URL")
    try:
        import qrcode  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "qrcode package is required to render Bilibili login QR codes"
        ) from exc

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(cleaned)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def extract_auth_cookies_from_poll(
    resp: httpx.Response,
    data_payload: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Extract Bilibili auth cookies from `Set-Cookie` headers first, then `data.url` fallback."""
    extracted: dict[str, str] = {}

    # 1. Primary (2026 live behavior): parse raw Set-Cookie headers.
    raw_headers: list[str] = []
    if hasattr(resp.headers, "get_list"):
        raw_headers = list(resp.headers.get_list("set-cookie"))
    else:
        sc = resp.headers.get("set-cookie")
        if sc:
            raw_headers = [sc]

    for line in raw_headers:
        match = _SET_COOKIE_PAIR_RE.match(str(line))
        if not match:
            continue
        name = match.group(1).strip()
        value = match.group(2).strip()
        if name in _AUTH_COOKIE_KEYS and value:
            extracted[name] = value

    # 2. Also inspect httpx response cookie jar if populated.
    try:
        for k, v in resp.cookies.items():
            if k in _AUTH_COOKIE_KEYS and v and k not in extracted:
                extracted[k] = str(v).strip()
    except Exception:
        pass

    # 3. Fallback: parse `data.url` query parameters (legacy behavior).
    if isinstance(data_payload, Mapping):
        raw_url = str(data_payload.get("url") or "").strip()
        if raw_url:
            parsed = urllib.parse.urlparse(raw_url)
            qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
            for key in _AUTH_COOKIE_KEYS:
                if key not in extracted and key in qs and qs[key]:
                    val = str(qs[key][0]).strip()
                    if val:
                        extracted[key] = val

    return extracted


def build_correspond_path(
    timestamp_ms: int,
    *,
    public_key_pem: bytes = _BILI_CORRESPOND_PUBLIC_KEY_PEM,
) -> str:
    """Compute Bilibili Web `correspondPath` by RSA-OAEP(SHA-256) encrypting `refresh_<ts_ms>`."""
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
    except ImportError as exc:
        raise RuntimeError(
            "cryptography package is required for Bilibili cookie RSA-OAEP refresh"
        ) from exc

    public_key = serialization.load_pem_public_key(public_key_pem)
    plaintext = f"refresh_{int(timestamp_ms)}".encode("utf-8")
    ciphertext = public_key.encrypt(
        plaintext,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    return ciphertext.hex()


def extract_refresh_csrf(html_text: str) -> str:
    """Extract `refresh_csrf` token from Bilibili `/correspond/1/<path>` HTML page."""
    match = _REFRESH_CSRF_RE.search(str(html_text or ""))
    return match.group(1).strip() if match else ""


class BilibiliAuthManager:
    """Manages Bilibili `buvid3`/`buvid4` fingerprints, Web QR login, and cookie persistence."""

    def __init__(
        self,
        data_dir: str | Path | None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float | None = None,
        config: WatchConfig | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.session_path = self.data_dir / "bili_session.json" if self.data_dir else None
        self.config = config or WatchConfig()
        eff_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else float(self.config.http_timeout_s)
        )
        self.timeout_s = max(3.0, eff_timeout)
        self._client = http_client
        self._owns_client = http_client is None
        self._buvid_lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        # Changed on every explicit login/logout, even when the same account logs in again.
        self.login_generation = object()

        # Fingerprints (kept even after logout!)
        self.buvid3: str = ""
        self.buvid4: str = ""
        self.b_nut: str = ""
        self.buvid_fetched_at: float = 0.0

        # Auth secrets (persisted in bili_session.json ONLY)
        self._sessdata: str = ""
        self._bili_jct: str = ""
        self._dede_user_id: str = ""
        self._dede_user_id_ckmd5: str = ""
        self._sid: str = ""
        self._refresh_token: str = ""
        self._extra_cookies: dict[str, str] = {}

        # Safe account profile metadata
        self._mid: int = 0
        self._last_account_mid: int = 0
        self._uname: str = ""
        self._face: str = ""
        self._level: int = 0
        self._need_refresh: bool = False
        self._last_refreshed_at: float = 0.0
        self.last_wbi_urls: tuple[str, str] = ("", "")
        self._last_health_check_at: float = 0.0
        self._last_auto_refresh_attempt_at: float = 0.0

        self._load_session()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = build_httpx_client(
                self.config,
                headers=dict(BILI_DEFAULT_HEADERS),
                follow_redirects=True,
                timeout=self.timeout_s,
            )
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_session(self) -> None:
        if self.session_path is None or not self.session_path.is_file():
            return
        try:
            raw = json.loads(self.session_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Failed to read bili_session.json: %s", exc)
            return
        if not isinstance(raw, Mapping):
            return

        self.buvid3 = str(raw.get("buvid3") or "").strip()
        self.buvid4 = str(raw.get("buvid4") or "").strip()
        self.b_nut = str(raw.get("b_nut") or "").strip()
        try:
            self.buvid_fetched_at = float(raw.get("buvid_fetched_at") or 0.0)
        except (TypeError, ValueError):
            self.buvid_fetched_at = 0.0

        self._sessdata = str(raw.get("SESSDATA") or "").strip()
        self._bili_jct = str(raw.get("bili_jct") or "").strip()
        self._dede_user_id = str(raw.get("DedeUserID") or "").strip()
        self._dede_user_id_ckmd5 = str(raw.get("DedeUserID__ckMd5") or "").strip()
        self._sid = str(raw.get("sid") or "").strip()
        self._refresh_token = str(raw.get("refresh_token") or "").strip()

        try:
            self._mid = int(raw.get("mid") or 0)
        except (TypeError, ValueError):
            self._mid = 0
        if self._mid <= 0 and self._dede_user_id.isdigit():
            self._mid = int(self._dede_user_id)
        try:
            self._last_account_mid = max(0, int(raw.get("last_account_mid") or 0))
        except (TypeError, ValueError):
            self._last_account_mid = 0
        if self._last_account_mid <= 0 and self._mid > 0:
            self._last_account_mid = self._mid

        self._extra_cookies = {}
        raw_extra = raw.get("extra_cookies")
        if self.is_logged_in() and isinstance(raw_extra, Mapping):
            for k, v in raw_extra.items():
                canon = _IMPORT_EXTRA_COOKIE_KEY_LOOKUP.get(str(k or "").strip().lower())
                if not canon:
                    continue
                clean_val = _sanitize_cookie_value(v)
                if clean_val:
                    self._extra_cookies[canon] = clean_val

        self._uname = str(raw.get("uname") or "").strip()
        self._face = str(raw.get("face") or "").strip()
        try:
            self._level = int(raw.get("level") or 0)
        except (TypeError, ValueError):
            self._level = 0
        self._need_refresh = bool(raw.get("need_refresh", False))
        try:
            self._last_refreshed_at = max(0.0, float(raw.get("last_refreshed_at") or 0.0))
        except (TypeError, ValueError):
            self._last_refreshed_at = 0.0

    def _save_session(self) -> None:
        if self.session_path is None or self.data_dir is None:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "buvid3": self.buvid3,
            "buvid4": self.buvid4,
            "b_nut": self.b_nut,
            "buvid_fetched_at": self.buvid_fetched_at,
            "SESSDATA": self._sessdata,
            "bili_jct": self._bili_jct,
            "DedeUserID": self._dede_user_id,
            "DedeUserID__ckMd5": self._dede_user_id_ckmd5,
            "sid": self._sid,
            "refresh_token": self._refresh_token,
            "extra_cookies": dict(self._extra_cookies),
            "mid": self._mid,
            "last_account_mid": self._last_account_mid,
            "uname": self._uname,
            "face": self._face,
            "level": self._level,
            "need_refresh": self._need_refresh,
            "last_refreshed_at": self._last_refreshed_at,
            "updated_at": time.time(),
        }
        tmp = self.session_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.session_path)
        try:
            os.chmod(self.session_path, 0o600)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # State & Cookie Accessors
    # ------------------------------------------------------------------

    @property
    def csrf(self) -> str:
        return self._bili_jct

    @property
    def self_mid(self) -> int:
        if self._mid > 0:
            return self._mid
        if self._dede_user_id.isdigit():
            return int(self._dede_user_id)
        return 0

    def is_logged_in(self) -> bool:
        return bool(self._sessdata and self._bili_jct)

    def get_account_info(self) -> BiliAccountInfo:
        """Return safe, non-secret account summary for Dashboard & status commands."""
        logged = self.is_logged_in()
        if not logged:
            return BiliAccountInfo(
                logged_in=False,
                uid=0,
                nickname="",
                avatar="",
                level=0,
                need_refresh=False,
                status_text="未登录（免登录也可直接看链接）",
            )
        status_text = (
            "登录即将过期，建议重新扫码" if self._need_refresh else "已登录"
        )
        return BiliAccountInfo(
            logged_in=True,
            uid=self.self_mid,
            nickname=self._uname or (f"UID {self.self_mid}" if self.self_mid else "已登录B站账号"),
            avatar=self._face,
            level=self._level,
            need_refresh=self._need_refresh,
            status_text=status_text,
        )

    def account_info(self) -> BiliAccountInfo:
        """Alias for `get_account_info()`."""
        return self.get_account_info()

    def get_auto_refresh_status(self) -> dict[str, Any]:
        """Return safe, non-sensitive Cookie RSA-OAEP auto-refresh status for Dashboard UI."""
        logged = self.is_logged_in()
        has_token = self.has_refresh_token()
        last_ts = float(self._last_refreshed_at or 0.0) if logged else 0.0
        if not logged:
            code = "logged_out"
            label = "扫码登录后自动开启"
        elif not has_token:
            code = "missing_refresh_token"
            label = "旧登录缺续期凭证 · 建议重扫开启"
        elif self._need_refresh:
            code = "pending_refresh"
            label = "待静默续期 · 自动续期就绪"
        else:
            code = "ready"
            label = "自动续期正常"
        return {
            "auto_refresh_supported": True,
            "has_refresh_token": has_token,
            "auto_refresh_ready": bool(logged and has_token),
            "last_refreshed_at": last_ts,
            "status_code": code,
            "status_label": label,
        }

    def get_cookies_dict(self, *, include_auth: bool = True) -> dict[str, str]:
        """Build cookie dict for `api.bilibili.com` / `api.vc.bilibili.com` (NEVER send to CDN!)."""
        out: dict[str, str] = {}
        if self.buvid3:
            out["buvid3"] = self.buvid3
        if self.buvid4:
            out["buvid4"] = self.buvid4
        if self.b_nut:
            out["b_nut"] = self.b_nut
        if include_auth and self.is_logged_in():
            out["SESSDATA"] = self._sessdata
            out["bili_jct"] = self._bili_jct
            if self._dede_user_id:
                out["DedeUserID"] = self._dede_user_id
            if self._dede_user_id_ckmd5:
                out["DedeUserID__ckMd5"] = self._dede_user_id_ckmd5
            if self._sid:
                out["sid"] = self._sid
            for key in _IMPORT_EXTRA_COOKIE_KEYS:
                val = self._extra_cookies.get(key, "")
                if val and key not in out:
                    out[key] = val
        return out

    def get_cookie_header(self, *, include_auth: bool = True) -> str:
        cookies = self.get_cookies_dict(include_auth=include_auth)
        return "; ".join(f"{k}={v}" for k, v in cookies.items())

    def cookie_header(self) -> str:
        """Return Cookie header for authenticated Bilibili API calls (deduplicated)."""
        return self.get_cookie_header(include_auth=True)

    def anonymous_cookie_header(self) -> str:
        """Return Cookie header for anonymous Bilibili requests (never includes auth or extra_cookies)."""
        return self.get_cookie_header(include_auth=False)

    def get_media_headers(self, *, include_auth: bool = True) -> dict[str, str]:
        """Return safe read-only HTTP headers for Bilibili media/API resolution (no refresh_token)."""
        headers = {
            "User-Agent": BILI_DESKTOP_UA,
            "Referer": "https://www.bilibili.com/",
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        cookie_hdr = self.get_cookie_header(include_auth=include_auth)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr
        return headers

    def has_refresh_token(self) -> bool:
        """Return True when a persisted `refresh_token` is available for silent rotation."""
        return bool(self._refresh_token)

    def capture_response_cookies(self, resp: httpx.Response | None) -> bool:
        """Capture and persist Bilibili `b_nut` fingerprint cookie from `Set-Cookie` headers."""
        if resp is None:
            return False
        found_bnut = ""
        raw_headers: list[str] = []
        headers = getattr(resp, "headers", None)
        if headers is not None:
            get_list = getattr(headers, "get_list", None)
            if callable(get_list):
                raw_headers = list(get_list("set-cookie"))
            else:
                sc = headers.get("set-cookie")
                if sc:
                    raw_headers = [str(sc)]
        for line in raw_headers:
            m = _SET_COOKIE_PAIR_RE.match(str(line))
            if not m:
                continue
            if m.group(1).strip() == "b_nut":
                cand = m.group(2).strip()
                if cand and len(cand) <= 128 and not any(ch in cand for ch in (";", "\r", "\n")):
                    found_bnut = cand
                    break
        if not found_bnut:
            try:
                jar = getattr(resp, "cookies", None)
                if jar is not None:
                    cand = str(jar.get("b_nut") or "").strip()
                    if cand and len(cand) <= 128 and not any(ch in cand for ch in (";", "\r", "\n")):
                        found_bnut = cand
            except Exception:
                pass
        if found_bnut and found_bnut != self.b_nut:
            self.b_nut = found_bnut
            try:
                self._save_session()
            except OSError as exc:
                logger.debug("Failed to persist captured b_nut cookie: %s", exc)
            return True
        return False

    # ------------------------------------------------------------------
    # buvid3 / buvid4 Anti-412 Fingerprint Injection
    # ------------------------------------------------------------------

    async def ensure_buvid(self, *, force_refresh: bool = False) -> tuple[str, str]:
        """Ensure fresh `buvid3`/`buvid4` from `/x/frontend/finger/spi` to prevent VPS HTTP 412."""
        now = time.time()
        if (
            not force_refresh
            and self.buvid3
            and self.buvid4
            and (now - self.buvid_fetched_at) < BUVID_TTL_SECONDS
        ):
            return self.buvid3, self.buvid4

        async with self._buvid_lock:
            now = time.time()
            if (
                not force_refresh
                and self.buvid3
                and self.buvid4
                and (now - self.buvid_fetched_at) < BUVID_TTL_SECONDS
            ):
                return self.buvid3, self.buvid4

            client = self._get_client()
            try:
                resp = await self._send_stateless_get(
                    client,
                    BILI_SPI_URL,
                    headers=dict(BILI_DEFAULT_HEADERS),
                    timeout=self.timeout_s,
                )
            except httpx.HTTPError as exc:
                if self.buvid3 and self.buvid4:
                    return self.buvid3, self.buvid4
                raise BilibiliTransportError(
                    f"Failed to fetch Bilibili buvid fingerprint: {exc}"
                ) from exc

            self.capture_response_cookies(resp)
            if resp.status_code == 412:
                raise RateLimitError("Bilibili /finger/spi returned HTTP 412")
            if resp.status_code != 200:
                if self.buvid3 and self.buvid4:
                    return self.buvid3, self.buvid4
                raise BilibiliTransportError(
                    f"Bilibili /finger/spi returned HTTP {resp.status_code}"
                )

            try:
                payload = resp.json()
            except ValueError as exc:
                raise BilibiliTransportError(
                    "Bilibili /finger/spi returned invalid JSON"
                ) from exc

            data = payload.get("data") if isinstance(payload, Mapping) else None
            b3 = str(data.get("b_3") or "").strip() if isinstance(data, Mapping) else ""
            b4 = str(data.get("b_4") or "").strip() if isinstance(data, Mapping) else ""
            if b3:
                self.buvid3 = b3
            if b4:
                self.buvid4 = b4
            if self.buvid3:
                self.buvid_fetched_at = time.time()
                self._save_session()
                if not self.b_nut:
                    await self._probe_homepage_b_nut(client)
            return self.buvid3, self.buvid4

    async def _probe_homepage_b_nut(self, client: httpx.AsyncClient) -> bool:
        """Best-effort fail-open probe to capture server-issued `Set-Cookie: b_nut` from bilibili.com."""
        if self.b_nut:
            return False
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Accept"] = (
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
        )
        anon_cookie = self.get_cookie_header(include_auth=False)
        if anon_cookie:
            headers["Cookie"] = anon_cookie
        try:
            resp = await self._send_stateless_get(
                client,
                BILI_HOME_URL,
                headers=headers,
                timeout=min(_B_NUT_PROBE_TIMEOUT_S, self.timeout_s),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "Non-fatal Bilibili homepage b_nut probe skipped: %s",
                type(exc).__name__,
            )
            return False
        return self.capture_response_cookies(resp)

    @staticmethod
    def _is_different_account(
        new_mid: int,
        *,
        prev_mid: int,
        prev_last_mid: int,
    ) -> bool:
        """Return True when `new_mid` represents a different account than `prev_mid` or `prev_last_mid`."""
        if new_mid <= 0:
            return False
        if prev_mid > 0 and new_mid != prev_mid:
            return True
        if prev_last_mid > 0 and new_mid != prev_last_mid:
            return True
        return False

    @staticmethod
    def _snapshot_http_cookie_jar(client: Any) -> list[Any] | None:
        """Snapshot httpx client cookie jar entries without touching internal locks."""
        cookies = getattr(client, "cookies", None)
        jar = getattr(cookies, "jar", None)
        if jar is None:
            return None
        try:
            return [copy.copy(ck) for ck in jar]
        except Exception:
            return None

    @staticmethod
    def _restore_http_cookie_jar(client: Any, snapshot: list[Any] | None) -> None:
        """Restore a previously captured httpx cookie jar snapshot."""
        if snapshot is None:
            return
        cookies = getattr(client, "cookies", None)
        jar = getattr(cookies, "jar", None)
        if jar is None:
            return
        try:
            jar.clear()
            for ck in snapshot:
                jar.set_cookie(ck)
        except Exception:
            pass

    async def _send_stateless_get(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        headers: Mapping[str, str],
        params: Mapping[str, Any] | None = None,
        timeout: float,
        preserve_cookie_jar: bool = True,
    ) -> httpx.Response:
        """Send a GET whose wire `Cookie` header comes strictly from `headers` (never reads `client.cookies`).

        Also preserves `client.cookies` across the call when `preserve_cookie_jar=True`
        (unless `self.login_generation` rotates concurrently), so anonymous/verification
        responses never pollute the client's shared cookie jar.
        """
        gen_before = self.login_generation
        jar_snapshot = (
            self._snapshot_http_cookie_jar(client) if preserve_cookie_jar else None
        )
        send_fn = getattr(client, "send", None)
        try:
            if callable(send_fn):
                req = httpx.Request(
                    "GET",
                    url,
                    params=params,
                    headers=dict(headers),
                )
                req.extensions["timeout"] = httpx.Timeout(timeout).as_dict()
                return await send_fn(req, follow_redirects=False)
            if params is not None:
                return await client.get(
                    url,
                    params=params,
                    headers=dict(headers),
                    timeout=timeout,
                )
            return await client.get(
                url,
                headers=dict(headers),
                timeout=timeout,
            )
        finally:
            if (
                preserve_cookie_jar
                and jar_snapshot is not None
                and self.login_generation is gen_before
            ):
                self._restore_http_cookie_jar(client, jar_snapshot)

    def _clear_http_cookie_jar(self) -> None:
        """Clear httpx client cookie jar on logout/account switch to prevent cross-account bleed."""
        client = self._client
        if client is None:
            return
        cookies = getattr(client, "cookies", None)
        clear_fn = getattr(cookies, "clear", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Web QR Login Flow (Zero Browser, In-Memory PNG)
    # ------------------------------------------------------------------

    async def start_qr_login(self) -> dict[str, Any]:
        """Generate a Bilibili Web QR login session and render PNG bytes in memory."""
        try:
            await self.ensure_buvid()
        except Exception as exc:
            logger.debug("Non-fatal buvid fetch before QR generate: %s", exc)

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        cookie_hdr = self.get_cookie_header(include_auth=False)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr

        try:
            resp = await self._send_stateless_get(
                client,
                BILI_QR_GENERATE_URL,
                headers=headers,
                timeout=self.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise BilibiliTransportError(f"QR generate request failed: {exc}") from exc

        if resp.status_code != 200:
            raise BilibiliTransportError(
                f"QR generate returned HTTP {resp.status_code}"
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise BilibiliTransportError("QR generate returned invalid JSON") from exc

        if not isinstance(payload, Mapping) or int(payload.get("code", -1)) != 0:
            raise BilibiliTransportError(
                f"QR generate error: {payload.get('message') if isinstance(payload, Mapping) else 'unknown'}"
            )
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise BilibiliTransportError("QR generate missing data payload")

        qr_url = str(data.get("url") or "").strip()
        qrcode_key = str(data.get("qrcode_key") or "").strip()
        if not qr_url or not qrcode_key:
            raise BilibiliTransportError("QR generate returned empty url or qrcode_key")

        png_bytes = render_qr_png_bytes(qr_url)
        return {
            "qrcode_key": qrcode_key,
            "url": qr_url,
            "qr_png_bytes": png_bytes,
            "expires_at": time.time() + QR_TTL_SECONDS,
        }

    async def poll_qr_login(self, qrcode_key: str) -> dict[str, Any]:
        """Poll Bilibili Web QR login status once (`86101`/`86090`/`86038`/`0`)."""
        generation = self.login_generation
        key = (qrcode_key or "").strip()
        if not key:
            return {"status": "expired", "code": 86038, "message": "二维码参数缺失"}

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        cookie_hdr = self.get_cookie_header(include_auth=False)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr

        try:
            resp = await self._send_stateless_get(
                client,
                BILI_QR_POLL_URL,
                params={"qrcode_key": key},
                headers=headers,
                timeout=self.timeout_s,
            )
        except httpx.HTTPError as exc:
            return {"status": "error", "code": -1, "message": f"网络异常：{exc}"}

        if resp.status_code != 200:
            return {
                "status": "error",
                "code": resp.status_code,
                "message": f"扫码查询返回 HTTP {resp.status_code}",
            }
        try:
            payload = resp.json()
        except ValueError:
            return {"status": "error", "code": -1, "message": "扫码响应格式异常"}

        data = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(data, Mapping):
            return {"status": "error", "code": -1, "message": "扫码响应缺少数据"}

        try:
            code = int(data.get("code", -1))
        except (TypeError, ValueError):
            code = -1

        if code == 86101:
            return {
                "status": "waiting",
                "code": 86101,
                "message": "等待哔哩哔哩 App 扫码...",
            }
        if code == 86090:
            return {
                "status": "scanned",
                "code": 86090,
                "message": "已扫码，请在手机上点击确认登录",
            }
        if code == 86038:
            return {
                "status": "expired",
                "code": 86038,
                "message": "二维码已过期，请点击刷新重新扫码",
            }
        if code == 0:
            cookies = extract_auth_cookies_from_poll(resp, data)
            sessdata = cookies.get("SESSDATA", "")
            bili_jct = cookies.get("bili_jct", "")
            if not sessdata or not bili_jct:
                return {
                    "status": "error",
                    "code": -2,
                    "message": "扫码成功但未收到完整登录凭证，请重试",
                }
            if self.login_generation is not generation:
                return {"status": "expired", "code": 86038, "message": "登录状态已变更，请重新扫码"}
            prev_mid = self.self_mid
            prev_last_mid = self._last_account_mid
            dede_uid = cookies.get("DedeUserID", "")
            new_mid = int(dede_uid) if dede_uid.isdigit() else 0
            switched = self._is_different_account(
                new_mid, prev_mid=prev_mid, prev_last_mid=prev_last_mid
            )

            self.login_generation = generation = object()
            self._clear_persisted_room_grants()
            self._extra_cookies = {}
            if switched:
                self.buvid3 = ""
                self.buvid4 = ""
                self.b_nut = ""
                self.buvid_fetched_at = 0.0
                self._clear_http_cookie_jar()
            self._mid = 0
            self._uname = ""
            self._face = ""
            self._level = 0
            self._sessdata = sessdata
            self._bili_jct = bili_jct
            self._dede_user_id = dede_uid
            self._dede_user_id_ckmd5 = cookies.get("DedeUserID__ckMd5", "")
            self._sid = cookies.get("sid", "")
            self._refresh_token = str(data.get("refresh_token") or "").strip()
            self._need_refresh = False
            if new_mid > 0:
                self._mid = new_mid
                self._last_account_mid = new_mid
            if not switched:
                self.capture_response_cookies(resp)
            self._save_session()

            try:
                await self.refresh_account_profile()
            except Exception as exc:
                logger.debug("Non-fatal profile hydration after QR login: %s", exc)

            if self.login_generation is not generation:
                return {"status": "expired", "code": 86038, "message": "登录状态已变更，请重新扫码"}
            if (
                not switched
                and self.self_mid > 0
                and self._is_different_account(
                    self.self_mid, prev_mid=prev_mid, prev_last_mid=prev_last_mid
                )
            ):
                self.buvid3 = ""
                self.buvid4 = ""
                self.b_nut = ""
                self.buvid_fetched_at = 0.0
                self._last_account_mid = self.self_mid
                self._clear_http_cookie_jar()
                self._save_session()
            elif self.self_mid > 0 and self._last_account_mid != self.self_mid:
                self._last_account_mid = self.self_mid
                self._save_session()
            info = self.get_account_info()
            return {
                "status": "logged_in",
                "code": 0,
                "message": "B 站扫码登录成功",
                "account": info.to_dict(),
            }

        return {
            "status": "error",
            "code": code,
            "message": str(data.get("message") or f"扫码异常（code={code}）"),
        }

    # ------------------------------------------------------------------
    # Universal Credential Import (Zero-Browser, Online Nav Verification)
    # ------------------------------------------------------------------

    async def import_cookies(
        self,
        raw_cookie_str: str,
        *,
        refresh_token: str = "",
    ) -> dict[str, Any]:
        """Import Bilibili credentials from cURL / Netscape / JSON / Cookie header and verify online.

        Verifies via `/x/web-interface/nav` BEFORE mutating in-memory state or `bili_session.json`.
        Never logs or returns raw secret values (`SESSDATA`, `bili_jct`, `refresh_token`).
        """
        generation = self.login_generation
        detected_fmt = detect_import_format(raw_cookie_str)
        cookie_map = extract_cookie_map(
            raw_cookie_str,
            default_domain=".bilibili.com",
            domain_suffixes=("bilibili.com",),
        )
        lower_lookup = {k.lower(): v for k, v in cookie_map.items()}

        sessdata = (cookie_map.get("SESSDATA") or lower_lookup.get("sessdata") or "").strip()
        bili_jct = (cookie_map.get("bili_jct") or lower_lookup.get("bili_jct") or "").strip()
        if not sessdata or not bili_jct:
            return {
                "ok": False,
                "reason": "missing_required_fields",
                "format": detected_fmt,
                "message": "未识别到必需的登录凭证字段，请确认导出自已登录的哔哩哔哩网页",
            }

        dede_uid = (cookie_map.get("DedeUserID") or lower_lookup.get("dedeuserid") or "").strip()
        dede_ckmd5 = (
            cookie_map.get("DedeUserID__ckMd5") or lower_lookup.get("dedeuserid__ckmd5") or ""
        ).strip()
        sid = (cookie_map.get("sid") or lower_lookup.get("sid") or "").strip()
        cand_buvid3 = (cookie_map.get("buvid3") or lower_lookup.get("buvid3") or "").strip()
        cand_buvid4 = (cookie_map.get("buvid4") or lower_lookup.get("buvid4") or "").strip()
        cand_b_nut = (cookie_map.get("b_nut") or lower_lookup.get("b_nut") or "").strip()
        cand_extra_cookies: dict[str, str] = {}
        for extra_key in _IMPORT_EXTRA_COOKIE_KEYS:
            raw_extra = cookie_map.get(extra_key) or lower_lookup.get(extra_key.lower()) or ""
            clean_extra = _sanitize_cookie_value(raw_extra)
            if clean_extra:
                cand_extra_cookies[extra_key] = clean_extra
        eff_refresh = str(refresh_token or "").strip() or extract_refresh_token(raw_cookie_str)
        cand_mid_hint = int(dede_uid) if dede_uid.isdigit() else 0
        pre_switched = self._is_different_account(
            cand_mid_hint,
            prev_mid=self.self_mid,
            prev_last_mid=self._last_account_mid,
        )

        client = self._get_client()
        if pre_switched:
            eff_b3 = cand_buvid3
            eff_b4 = cand_buvid4
            eff_bnut = cand_b_nut
            if not eff_b3:
                # Fetch a fresh isolated buvid pair for /nav verification without mutating
                # the previous account's state (preserves old session if verification fails).
                try:
                    spi_resp = await self._send_stateless_get(
                        client,
                        BILI_SPI_URL,
                        headers=dict(BILI_DEFAULT_HEADERS),
                        timeout=min(_B_NUT_PROBE_TIMEOUT_S, self.timeout_s),
                    )
                    if spi_resp.status_code == 200:
                        spi_payload = spi_resp.json()
                        spi_data = (
                            spi_payload.get("data")
                            if isinstance(spi_payload, Mapping)
                            else None
                        )
                        if isinstance(spi_data, Mapping):
                            eff_b3 = str(spi_data.get("b_3") or "").strip()
                            eff_b4 = eff_b4 or str(spi_data.get("b_4") or "").strip()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug(
                        "Non-fatal isolated buvid probe before account-switch import verify: %s",
                        type(exc).__name__,
                    )
        else:
            if not cand_buvid3 and not self.buvid3:
                try:
                    await self.ensure_buvid()
                except Exception as exc:
                    logger.debug("Non-fatal buvid fetch before cookie import verify: %s", exc)
            eff_b3 = cand_buvid3 or self.buvid3
            eff_b4 = cand_buvid4 or self.buvid4
            eff_bnut = cand_b_nut or self.b_nut

        cand_cookies: dict[str, str] = {}
        if eff_b3:
            cand_cookies["buvid3"] = eff_b3
        if eff_b4:
            cand_cookies["buvid4"] = eff_b4
        if eff_bnut:
            cand_cookies["b_nut"] = eff_bnut
        cand_cookies["SESSDATA"] = sessdata
        cand_cookies["bili_jct"] = bili_jct
        if dede_uid:
            cand_cookies["DedeUserID"] = dede_uid
        if dede_ckmd5:
            cand_cookies["DedeUserID__ckMd5"] = dede_ckmd5
        if sid:
            cand_cookies["sid"] = sid
        for extra_k, extra_v in cand_extra_cookies.items():
            if extra_k not in cand_cookies:
                cand_cookies[extra_k] = extra_v

        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in cand_cookies.items())

        try:
            resp = await self._send_stateless_get(
                client,
                BILI_NAV_URL,
                headers=headers,
                timeout=self.timeout_s,
            )
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "reason": "network_error",
                "format": detected_fmt,
                "message": f"核验 B 站凭证时网络异常（{type(exc).__name__}），原登录态未改动",
            }

        if self.login_generation is not generation:
            return {"ok": False, "reason": "login_changed", "message": "登录状态已变更，请刷新后重试"}
        if resp.status_code == 412:
            return {
                "ok": False,
                "reason": "rate_limited",
                "format": detected_fmt,
                "message": "B 站风控暂限（HTTP 412），请稍后再试，原登录态未改动",
            }
        if resp.status_code != 200:
            return {
                "ok": False,
                "reason": "http_error",
                "format": detected_fmt,
                "message": f"核验 B 站凭证返回 HTTP {resp.status_code}，原登录态未改动",
            }

        try:
            payload = resp.json()
        except ValueError:
            return {
                "ok": False,
                "reason": "invalid_response",
                "format": detected_fmt,
                "message": "B 站核验响应格式异常，原登录态未改动",
            }

        code = int(payload.get("code", -1)) if isinstance(payload, Mapping) else -1
        data = payload.get("data") if isinstance(payload, Mapping) else None
        if code in (-352, -412):
            return {
                "ok": False,
                "reason": "rate_limited",
                "format": detected_fmt,
                "message": f"B 站风控暂限（code={code}），请稍后再试，原登录态未改动",
            }
        if code != 0 or not isinstance(data, Mapping) or not bool(data.get("isLogin")):
            return {
                "ok": False,
                "reason": "invalid_or_expired",
                "format": detected_fmt,
                "message": "登录凭证无效或已过期，请确认已在浏览器登录哔哩哔哩后重新导出",
            }

        try:
            new_mid = int(data.get("mid") or (int(dede_uid) if dede_uid.isdigit() else 0))
        except (TypeError, ValueError):
            new_mid = int(dede_uid) if dede_uid.isdigit() else 0
        new_uname = str(data.get("uname") or "").strip()
        new_face = str(data.get("face") or "").strip()
        new_level = 0
        level_info = data.get("level_info")
        if isinstance(level_info, Mapping):
            try:
                new_level = int(level_info.get("current_level") or 0)
            except (TypeError, ValueError):
                new_level = 0

        wbi_img = data.get("wbi_img")
        if isinstance(wbi_img, Mapping):
            iu = str(wbi_img.get("img_url") or "").strip()
            su = str(wbi_img.get("sub_url") or "").strip()
            if iu and su:
                self.last_wbi_urls = (iu, su)

        # Preserve existing refresh_token only when re-importing the same UID without a new token
        prev_mid = self.self_mid
        prev_last_mid = self._last_account_mid
        switched = self._is_different_account(
            new_mid, prev_mid=prev_mid, prev_last_mid=prev_last_mid
        )
        if eff_refresh:
            final_refresh = eff_refresh
        elif prev_mid > 0 and new_mid == prev_mid and self._refresh_token:
            final_refresh = self._refresh_token
        else:
            final_refresh = ""

        self.login_generation = object()
        self._clear_persisted_room_grants()
        self._sessdata = sessdata
        self._bili_jct = bili_jct
        self._dede_user_id = dede_uid or (str(new_mid) if new_mid > 0 else "")
        self._dede_user_id_ckmd5 = dede_ckmd5
        self._sid = sid
        self._refresh_token = final_refresh
        self._extra_cookies = dict(cand_extra_cookies)
        if switched:
            # Switched to a different account (direct switch or logout -> different account):
            # drop previous account's buvid3/buvid4/b_nut unless explicitly imported for this account.
            self.buvid3 = cand_buvid3
            self.buvid4 = cand_buvid4
            self.b_nut = cand_b_nut
            self.buvid_fetched_at = (
                time.time() if (cand_buvid3 and cand_buvid4) else 0.0
            )
            self._clear_http_cookie_jar()
        else:
            if cand_buvid3:
                self.buvid3 = cand_buvid3
                self.buvid_fetched_at = time.time()
            if cand_buvid4:
                self.buvid4 = cand_buvid4
            if cand_b_nut:
                self.b_nut = cand_b_nut
        self.capture_response_cookies(resp)
        self._mid = new_mid
        if new_mid > 0:
            self._last_account_mid = new_mid
        self._uname = new_uname
        self._face = new_face
        self._level = new_level
        self._need_refresh = False
        self._save_session()

        logger.info(
            "Bilibili session imported via %s for uid=%s (auto_refresh_ready=%s)",
            detected_fmt,
            _mask_uid(self.self_mid),
            bool(self._refresh_token),
        )
        info = self.get_account_info()
        return {
            "ok": True,
            "uid": str(info.uid or ""),
            "nickname": info.nickname,
            "avatar": info.avatar,
            "level": info.level,
            "auto_refresh_ready": bool(self._refresh_token),
            "format": detected_fmt,
            "account": info.to_dict(),
            "message": (
                "B 站登录凭证已导入并核验成功（已开启自动续期）"
                if self._refresh_token
                else "B 站登录凭证已导入并核验成功（未附带续期令牌，后续可重新扫码或补充续期令牌开启自动续期）"
            ),
        }

    # ------------------------------------------------------------------
    # Profile Hydration, Cookie Health & Logout
    # ------------------------------------------------------------------

    async def refresh_account_profile(self) -> BiliAccountInfo:
        """Hydrate `mid`/`uname`/`face`/`level` from `/x/web-interface/nav`."""
        generation = self.login_generation
        await self.ensure_buvid()
        if self.login_generation is not generation or not self.is_logged_in():
            return self.get_account_info()

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Cookie"] = self.get_cookie_header(include_auth=True)

        resp = await client.get(BILI_NAV_URL, headers=headers, timeout=self.timeout_s)
        if self.login_generation is not generation:
            return self.get_account_info()
        self.capture_response_cookies(resp)
        if resp.status_code == 412:
            raise RateLimitError("Bilibili /nav returned HTTP 412")
        if resp.status_code != 200:
            raise BilibiliTransportError(f"Bilibili /nav returned HTTP {resp.status_code}")

        payload = resp.json()
        code = int(payload.get("code", -1)) if isinstance(payload, Mapping) else -1
        data = payload.get("data") if isinstance(payload, Mapping) else None

        if isinstance(data, Mapping):
            wbi_img = data.get("wbi_img")
            if isinstance(wbi_img, Mapping):
                iu = str(wbi_img.get("img_url") or "").strip()
                su = str(wbi_img.get("sub_url") or "").strip()
                if iu and su:
                    self.last_wbi_urls = (iu, su)

        if code in (-352, -412):
            raise RateLimitError(
                f"Bilibili /nav rate limited (code={code}): {payload.get('message') if isinstance(payload, Mapping) else ''}"
            )

        if code == -101 or (
            code == 0 and isinstance(data, Mapping) and data.get("isLogin") is False
        ):
            self._clear_auth_only()
            return self.get_account_info()

        if code != 0 or not isinstance(data, Mapping) or not data.get("isLogin"):
            raise BilibiliTransportError(
                f"Bilibili /nav unexpected response (code={code}); keeping existing session intact"
            )

        new_mid = int(data.get("mid") or self._mid or 0)
        if self.self_mid and new_mid != self.self_mid:
            raise BilibiliTransportError("Account changed during profile check")
        self._mid = new_mid
        if new_mid > 0:
            self._last_account_mid = new_mid
        self._uname = str(data.get("uname") or self._uname or "").strip()
        self._face = str(data.get("face") or self._face or "").strip()
        level_info = data.get("level_info")
        if isinstance(level_info, Mapping):
            try:
                self._level = int(level_info.get("current_level") or self._level or 0)
            except (TypeError, ValueError):
                pass
        self._save_session()
        return self.get_account_info()

    @staticmethod
    def _changed_login() -> dict[str, Any]:
        # An older request must never return the replacement account's profile.
        return {"ok": False, "refreshed": False, "reason": "login_changed"}

    async def refresh_cookies(
        self,
        *,
        timestamp_ms: int | None = None,
    ) -> dict[str, Any]:
        """Silently rotate Bilibili Web cookies via RSA-OAEP `correspondPath` + `/cookie/refresh`.

        Keeps existing session intact on any network/protocol error and never logs credentials.
        """
        generation = self.login_generation
        async with self._refresh_lock:
            if self.login_generation is not generation:
                return self._changed_login()
            if not self.is_logged_in():
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": "not_logged_in",
                    "account": self.get_account_info().to_dict(),
                }
            old_refresh_token = self._refresh_token.strip()
            old_jct = self._bili_jct.strip()
            if not old_refresh_token:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": "missing_refresh_token",
                    "account": self.get_account_info().to_dict(),
                }

            try:
                await self.ensure_buvid()
            except Exception as exc:
                logger.debug("Non-fatal buvid fetch before cookie refresh: %s", exc)

            if self.login_generation is not generation:
                return self._changed_login()
            ts_ms = int(timestamp_ms) if timestamp_ms else int(time.time() * 1000)
            try:
                correspond_path = build_correspond_path(ts_ms)
            except Exception as exc:
                logger.warning("Bilibili cookie refresh correspondPath failed: %s", type(exc).__name__)
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"correspond_encrypt_error:{type(exc).__name__}",
                    "account": self.get_account_info().to_dict(),
                }

            client = self._get_client()
            old_headers = dict(BILI_DEFAULT_HEADERS)
            old_headers["Cookie"] = self.get_cookie_header(include_auth=True)

            # Step 1: Fetch refresh_csrf from correspond page
            try:
                corr_resp = await client.get(
                    BILI_CORRESPOND_URL.format(correspond_path=correspond_path),
                    headers=old_headers,
                    timeout=self.timeout_s,
                )
            except httpx.HTTPError as exc:
                logger.debug("Bilibili correspond request failed: %s", type(exc).__name__)
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"correspond_http_error:{type(exc).__name__}",
                    "account": self.get_account_info().to_dict(),
                }
            if self.login_generation is not generation:
                return self._changed_login()
            if corr_resp.status_code != 200:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"correspond_status_{corr_resp.status_code}",
                    "account": self.get_account_info().to_dict(),
                }

            refresh_csrf = extract_refresh_csrf(corr_resp.text)
            if not refresh_csrf:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": "refresh_csrf_missing",
                    "account": self.get_account_info().to_dict(),
                }

            # Step 2: Request rotated cookies + next refresh_token
            try:
                rot_resp = await client.post(
                    BILI_COOKIE_REFRESH_URL,
                    data={
                        "csrf": old_jct,
                        "refresh_csrf": refresh_csrf,
                        "source": "main_web",
                        "refresh_token": old_refresh_token,
                    },
                    headers=old_headers,
                    timeout=self.timeout_s,
                )
            except httpx.HTTPError as exc:
                logger.debug("Bilibili cookie/refresh request failed: %s", type(exc).__name__)
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"refresh_http_error:{type(exc).__name__}",
                    "account": self.get_account_info().to_dict(),
                }
            if self.login_generation is not generation:
                return self._changed_login()
            if rot_resp.status_code != 200:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"refresh_status_{rot_resp.status_code}",
                    "account": self.get_account_info().to_dict(),
                }

            try:
                rot_payload = rot_resp.json()
            except ValueError:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": "refresh_invalid_json",
                    "account": self.get_account_info().to_dict(),
                }

            rot_code = int(rot_payload.get("code", -1)) if isinstance(rot_payload, Mapping) else -1
            rot_data = rot_payload.get("data") if isinstance(rot_payload, Mapping) else None
            if rot_code != 0 or not isinstance(rot_data, Mapping):
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": f"refresh_api_code_{rot_code}",
                    "account": self.get_account_info().to_dict(),
                }

            new_cookies = extract_auth_cookies_from_poll(rot_resp, rot_data)
            new_sessdata = new_cookies.get("SESSDATA", "")
            new_bili_jct = new_cookies.get("bili_jct", "")
            new_refresh_token = str(rot_data.get("refresh_token") or "").strip()
            if not new_sessdata or not new_bili_jct:
                return {
                    "ok": False,
                    "refreshed": False,
                    "reason": "refresh_incomplete_cookies",
                    "account": self.get_account_info().to_dict(),
                }

            new_id = new_cookies.get("DedeUserID")
            if new_id and self.self_mid and new_id != str(self.self_mid):
                return self._changed_login()
            # Atomically commit new credentials before confirmation call
            self._sessdata = new_sessdata
            self._bili_jct = new_bili_jct
            if new_cookies.get("DedeUserID"):
                self._dede_user_id = new_cookies["DedeUserID"]
            if new_cookies.get("DedeUserID__ckMd5"):
                self._dede_user_id_ckmd5 = new_cookies["DedeUserID__ckMd5"]
            if new_cookies.get("sid"):
                self._sid = new_cookies["sid"]
            if new_refresh_token:
                self._refresh_token = new_refresh_token
            self._need_refresh = False
            self._last_refreshed_at = time.time()
            if self._dede_user_id.isdigit():
                self._mid = int(self._dede_user_id)
            self._save_session()

            # Step 3: Confirm refresh using NEW cookies + OLD refresh_token
            confirmed = False
            try:
                new_headers = dict(BILI_DEFAULT_HEADERS)
                new_headers["Cookie"] = self.get_cookie_header(include_auth=True)
                conf_resp = await client.post(
                    BILI_CONFIRM_REFRESH_URL,
                    data={
                        "csrf": self._bili_jct,
                        "refresh_token": old_refresh_token,
                    },
                    headers=new_headers,
                    timeout=self.timeout_s,
                )
                if conf_resp.status_code == 200:
                    conf_payload = conf_resp.json()
                    confirmed = (
                        isinstance(conf_payload, Mapping)
                        and int(conf_payload.get("code", -1)) == 0
                    )
            except Exception as exc:
                logger.debug("Bilibili confirm/refresh failed softly: %s", type(exc).__name__)

            if self.login_generation is not generation:
                return self._changed_login()
            try:
                await self.refresh_account_profile()
            except Exception as exc:
                logger.debug("Non-fatal profile hydration after cookie refresh: %s", type(exc).__name__)

            if self.login_generation is not generation:
                return self._changed_login()
            logger.info(
                "Bilibili cookies silently refreshed (uid=%s, confirmed=%s)",
                _mask_uid(self.self_mid),
                confirmed,
            )
            return {
                "ok": True,
                "refreshed": True,
                "confirmed": confirmed,
                "reason": "refreshed",
                "account": self.get_account_info().to_dict(),
            }

    async def check_cookie_health(self, *, auto_refresh: bool = False) -> dict[str, Any]:
        """Verify auth session via `/x/web-interface/nav` and `/x/passport-login/web/cookie/info`.

        When ``auto_refresh=True`` and Bilibili reports ``refresh=True`` with a persisted
        ``refresh_token``, silently performs RSA-OAEP cookie rotation before returning.
        """
        generation = self.login_generation
        await self.ensure_buvid()
        if self.login_generation is not generation:
            return self._changed_login()
        if not self.is_logged_in():
            return {
                "ok": False,
                "logged_in": False,
                "expired": False,
                "need_refresh": False,
                "refreshed": False,
                "reason": "not_logged_in",
                "account": self.get_account_info().to_dict(),
            }

        info = await self.refresh_account_profile()
        if not info.logged_in:
            return {
                "ok": False,
                "logged_in": False,
                "expired": True,
                "need_refresh": False,
                "refreshed": False,
                "reason": "auth_expired",
                "account": info.to_dict(),
            }

        if self.login_generation is not generation:
            return self._changed_login()
        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Cookie"] = self.get_cookie_header(include_auth=True)
        info_timestamp_ms: int | None = None
        try:
            resp = await client.get(
                BILI_COOKIE_INFO_URL,
                params={"csrf": self._bili_jct},
                headers=headers,
                timeout=self.timeout_s,
            )
            if self.login_generation is not generation:
                return self._changed_login()
            if resp.status_code == 200:
                payload = resp.json()
                code = int(payload.get("code", -1)) if isinstance(payload, Mapping) else -1
                if code == -101:
                    self._clear_auth_only()
                    return {
                        "ok": False,
                        "logged_in": False,
                        "expired": True,
                        "need_refresh": False,
                        "refreshed": False,
                        "reason": "auth_expired",
                        "account": self.get_account_info().to_dict(),
                    }
                data = payload.get("data") if isinstance(payload, Mapping) else None
                if isinstance(data, Mapping):
                    self._need_refresh = bool(data.get("refresh", False))
                    raw_ts = data.get("timestamp")
                    try:
                        if raw_ts is not None:
                            info_timestamp_ms = int(raw_ts)
                    except (TypeError, ValueError):
                        info_timestamp_ms = None
                    self._save_session()
        except Exception as exc:
            logger.debug("cookie/info health probe failed softly: %s", exc)

        if self.login_generation is not generation:
            return self._changed_login()
        refreshed = False
        if auto_refresh and self._need_refresh and self._refresh_token:
            rot = await self.refresh_cookies(timestamp_ms=info_timestamp_ms)
            refreshed = bool(rot.get("refreshed"))

        if self.login_generation is not generation:
            return self._changed_login()
        now_mono = time.monotonic()
        self._last_health_check_at = now_mono
        if refreshed or self._need_refresh:
            self._last_auto_refresh_attempt_at = now_mono

        latest = self.get_account_info()
        return {
            "ok": True,
            "logged_in": True,
            "expired": False,
            "need_refresh": latest.need_refresh,
            "refreshed": refreshed,
            "reason": "refreshed" if refreshed else ("need_refresh" if latest.need_refresh else "ok"),
            "account": latest.to_dict(),
        }

    async def maybe_auto_refresh(
        self,
        *,
        force_probe: bool = False,
        probe_cooldown_s: float = 21600.0,
        retry_cooldown_s: float = 1800.0,
    ) -> dict[str, Any]:
        """Debounced, fail-safe automatic RSA-OAEP cookie health check & silent rotation.

        Never raises and never logs credentials; preserves existing session on network failures.
        """
        if not self.is_logged_in():
            return {
                "ok": False,
                "logged_in": False,
                "expired": False,
                "need_refresh": False,
                "refreshed": False,
                "skipped": True,
                "reason": "not_logged_in",
                "account": self.get_account_info().to_dict(),
            }
        if not self.has_refresh_token() and not force_probe:
            return {
                "ok": True,
                "logged_in": True,
                "expired": False,
                "need_refresh": self._need_refresh,
                "refreshed": False,
                "skipped": True,
                "reason": "missing_refresh_token",
                "account": self.get_account_info().to_dict(),
            }

        now_mono = time.monotonic()
        if force_probe:
            should_run = True
        elif self._need_refresh and self.has_refresh_token():
            should_run = (self._last_auto_refresh_attempt_at <= 0.0) or (
                (now_mono - self._last_auto_refresh_attempt_at) >= max(0.0, float(retry_cooldown_s))
            )
        else:
            should_run = (self._last_health_check_at <= 0.0) or (
                (now_mono - self._last_health_check_at) >= max(0.0, float(probe_cooldown_s))
            )

        if not should_run:
            return {
                "ok": True,
                "logged_in": True,
                "expired": False,
                "need_refresh": self._need_refresh,
                "refreshed": False,
                "skipped": True,
                "reason": "cooldown",
                "account": self.get_account_info().to_dict(),
            }

        self._last_health_check_at = now_mono
        if self._need_refresh:
            self._last_auto_refresh_attempt_at = now_mono

        try:
            res = await self.check_cookie_health(auto_refresh=True)
        except Exception as exc:
            logger.debug("Bilibili auto cookie refresh degraded softly: %s", type(exc).__name__)
            return {
                "ok": False,
                "logged_in": self.is_logged_in(),
                "expired": False,
                "need_refresh": self._need_refresh,
                "refreshed": False,
                "skipped": False,
                "reason": f"error:{type(exc).__name__}",
                "account": self.get_account_info().to_dict(),
            }
        return {**res, "skipped": False}

    def _clear_persisted_room_grants(self) -> None:
        """Remove persisted Watch Together room grants when auth identity changes or logs out."""
        if self.data_dir is None:
            return
        try:
            (self.data_dir / "room_media_grants.json").unlink(missing_ok=True)
        except OSError:
            pass

    def _clear_auth_only(self) -> None:
        """Clear auth tokens, imported extra cookies, and profile while preserving `buvid3`/`buvid4`/`b_nut` and `last_account_mid`."""
        cur_mid = self.self_mid
        if cur_mid > 0:
            self._last_account_mid = cur_mid
        self.login_generation = object()
        self._clear_persisted_room_grants()
        self._clear_http_cookie_jar()
        self._sessdata = ""
        self._bili_jct = ""
        self._dede_user_id = ""
        self._dede_user_id_ckmd5 = ""
        self._sid = ""
        self._refresh_token = ""
        self._extra_cookies = {}
        self._mid = 0
        self._uname = ""
        self._face = ""
        self._level = 0
        self._need_refresh = False
        self._last_refreshed_at = 0.0
        self._last_health_check_at = 0.0
        self._last_auto_refresh_attempt_at = 0.0
        self._save_session()

    async def logout(self) -> None:
        """Log out cleanly while preserving `buvid3`/`buvid4` for anonymous video watching."""
        self._clear_auth_only()
