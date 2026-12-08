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

BILI_SPI_URL = "https://api.bilibili.com/x/frontend/finger/spi"
BILI_QR_GENERATE_URL = (
    "https://passport.bilibili.com/x/passport-login/web/qrcode/generate"
)
BILI_QR_POLL_URL = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"
BILI_NAV_URL = "https://api.bilibili.com/x/web-interface/nav"
BILI_COOKIE_INFO_URL = "https://passport.bilibili.com/x/passport-login/web/cookie/info"

BILI_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BILI_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": BILI_DESKTOP_UA,
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

QR_TTL_SECONDS = 180.0
BUVID_TTL_SECONDS = 7 * 86_400.0

_AUTH_COOKIE_KEYS: tuple[str, ...] = (
    "SESSDATA",
    "bili_jct",
    "DedeUserID",
    "DedeUserID__ckMd5",
    "sid",
)
_SET_COOKIE_PAIR_RE = re.compile(r"^\s*([^=;\s]+)=([^;]*)")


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


class BilibiliAuthManager:
    """Manages Bilibili `buvid3`/`buvid4` fingerprints, Web QR login, and cookie persistence."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float | None = None,
        config: WatchConfig | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.session_path = self.data_dir / "bili_session.json"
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

        # Fingerprints (kept even after logout!)
        self.buvid3: str = ""
        self.buvid4: str = ""
        self.buvid_fetched_at: float = 0.0

        # Auth secrets (persisted in bili_session.json ONLY)
        self._sessdata: str = ""
        self._bili_jct: str = ""
        self._dede_user_id: str = ""
        self._dede_user_id_ckmd5: str = ""
        self._sid: str = ""
        self._refresh_token: str = ""

        # Safe account profile metadata
        self._mid: int = 0
        self._uname: str = ""
        self._face: str = ""
        self._level: int = 0
        self._need_refresh: bool = False
        self.last_wbi_urls: tuple[str, str] = ("", "")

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
        if not self.session_path.is_file():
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
        self._uname = str(raw.get("uname") or "").strip()
        self._face = str(raw.get("face") or "").strip()
        try:
            self._level = int(raw.get("level") or 0)
        except (TypeError, ValueError):
            self._level = 0
        self._need_refresh = bool(raw.get("need_refresh", False))

    def _save_session(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "buvid3": self.buvid3,
            "buvid4": self.buvid4,
            "buvid_fetched_at": self.buvid_fetched_at,
            "SESSDATA": self._sessdata,
            "bili_jct": self._bili_jct,
            "DedeUserID": self._dede_user_id,
            "DedeUserID__ckMd5": self._dede_user_id_ckmd5,
            "sid": self._sid,
            "refresh_token": self._refresh_token,
            "mid": self._mid,
            "uname": self._uname,
            "face": self._face,
            "level": self._level,
            "need_refresh": self._need_refresh,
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

    def get_cookies_dict(self, *, include_auth: bool = True) -> dict[str, str]:
        """Build cookie dict for `api.bilibili.com` / `api.vc.bilibili.com` (NEVER send to CDN!)."""
        out: dict[str, str] = {}
        if self.buvid3:
            out["buvid3"] = self.buvid3
        if self.buvid4:
            out["buvid4"] = self.buvid4
        if include_auth and self.is_logged_in():
            out["SESSDATA"] = self._sessdata
            out["bili_jct"] = self._bili_jct
            if self._dede_user_id:
                out["DedeUserID"] = self._dede_user_id
            if self._dede_user_id_ckmd5:
                out["DedeUserID__ckMd5"] = self._dede_user_id_ckmd5
            if self._sid:
                out["sid"] = self._sid
        return out

    def get_cookie_header(self, *, include_auth: bool = True) -> str:
        cookies = self.get_cookies_dict(include_auth=include_auth)
        return "; ".join(f"{k}={v}" for k, v in cookies.items())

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
                resp = await client.get(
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
            return self.buvid3, self.buvid4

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
            resp = await client.get(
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
        key = (qrcode_key or "").strip()
        if not key:
            return {"status": "expired", "code": 86038, "message": "二维码参数缺失"}

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        cookie_hdr = self.get_cookie_header(include_auth=False)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr

        try:
            resp = await client.get(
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
            self._sessdata = sessdata
            self._bili_jct = bili_jct
            self._dede_user_id = cookies.get("DedeUserID", "")
            self._dede_user_id_ckmd5 = cookies.get("DedeUserID__ckMd5", "")
            self._sid = cookies.get("sid", "")
            self._refresh_token = str(data.get("refresh_token") or "").strip()
            self._need_refresh = False
            if self._dede_user_id.isdigit():
                self._mid = int(self._dede_user_id)
            self._save_session()

            try:
                await self.refresh_account_profile()
            except Exception as exc:
                logger.debug("Non-fatal profile hydration after QR login: %s", exc)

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
    # Profile Hydration, Cookie Health & Logout
    # ------------------------------------------------------------------

    async def refresh_account_profile(self) -> BiliAccountInfo:
        """Hydrate `mid`/`uname`/`face`/`level` from `/x/web-interface/nav`."""
        await self.ensure_buvid()
        if not self.is_logged_in():
            return self.get_account_info()

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Cookie"] = self.get_cookie_header(include_auth=True)

        resp = await client.get(BILI_NAV_URL, headers=headers, timeout=self.timeout_s)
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

        self._mid = int(data.get("mid") or self._mid or 0)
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

    async def check_cookie_health(self) -> dict[str, Any]:
        """Verify auth session via `/x/web-interface/nav` and `/x/passport-login/web/cookie/info`."""
        await self.ensure_buvid()
        if not self.is_logged_in():
            return {
                "ok": False,
                "logged_in": False,
                "expired": False,
                "need_refresh": False,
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
                "reason": "auth_expired",
                "account": info.to_dict(),
            }

        client = self._get_client()
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Cookie"] = self.get_cookie_header(include_auth=True)
        try:
            resp = await client.get(
                BILI_COOKIE_INFO_URL,
                params={"csrf": self._bili_jct},
                headers=headers,
                timeout=self.timeout_s,
            )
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
                        "reason": "auth_expired",
                        "account": self.get_account_info().to_dict(),
                    }
                data = payload.get("data") if isinstance(payload, Mapping) else None
                if isinstance(data, Mapping):
                    self._need_refresh = bool(data.get("refresh", False))
                    self._save_session()
        except Exception as exc:
            logger.debug("cookie/info health probe failed softly: %s", exc)

        latest = self.get_account_info()
        return {
            "ok": True,
            "logged_in": True,
            "expired": False,
            "need_refresh": latest.need_refresh,
            "reason": "need_refresh" if latest.need_refresh else "ok",
            "account": latest.to_dict(),
        }

    def _clear_auth_only(self) -> None:
        """Clear auth tokens and profile while preserving `buvid3`/`buvid4` anti-412 cookies."""
        self._sessdata = ""
        self._bili_jct = ""
        self._dede_user_id = ""
        self._dede_user_id_ckmd5 = ""
        self._sid = ""
        self._refresh_token = ""
        self._mid = 0
        self._uname = ""
        self._face = ""
        self._level = 0
        self._need_refresh = False
        self._save_session()

    async def logout(self) -> None:
        """Log out cleanly while preserving `buvid3`/`buvid4` for anonymous video watching."""
        self._clear_auth_only()
