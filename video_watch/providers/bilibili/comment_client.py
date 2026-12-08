"""Bilibili Web API client for comment-section `@` / reply inbox feeds and reply posting.

Protocol contract (verified against production Web clients):
- Inbox feeds:
  - `GET https://api.bilibili.com/x/msgfeed/at`
  - `GET https://api.bilibili.com/x/msgfeed/reply`
  - Headers: `Referer: https://message.bilibili.com/`, `Origin: https://message.bilibili.com`,
    plus authenticated cookies (`SESSDATA`, `bili_jct`, `DedeUserID`, `buvid3`, `buvid4`).
  - Only `item.type == "reply"` entries (with `hide_reply_button` false, `source_id > 0`,
    `subject_id > 0`, and allowlisted `business_id`) represent actual replyable comments.
- Posting replies:
  - `POST https://api.bilibili.com/x/v2/reply/add` (`application/x-www-form-urlencoded`, CSRF=`bili_jct`).
  - Critical `root` / `parent` rule:
    - 1st-level comment (`root_id == 0`): `root = source_id`, `parent = source_id`.
    - 2nd-level sub-reply (`root_id > 0`): `root = root_id`, `parent = source_id`.
  - Network timeouts are NEVER auto-retried to prevent duplicate comment posting (`12051`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import re
import time
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from ...log_utils import get_logger
from ...models import WatchConfig
from ..base import AuthExpiredError, BilibiliTransportError, RateLimitError
from .auth import BILI_DEFAULT_HEADERS, BilibiliAuthManager

logger = get_logger("astrbot_plugin_video_watch.providers.bilibili.comment_client")

BILI_MSGFEED_AT_URL = "https://api.bilibili.com/x/msgfeed/at"
BILI_MSGFEED_REPLY_URL = "https://api.bilibili.com/x/msgfeed/reply"
BILI_REPLY_ADD_URL = "https://api.bilibili.com/x/v2/reply/add"

# Allowlist mapping `item.business_id` -> `/x/v2/reply/add` `type`
BUSINESS_ID_TO_REPLY_TYPE: dict[int, int] = {
    1: 1,    # Video (oid = aid)
    11: 11,  # Album / image dynamic (oid = draw rid)
    12: 12,  # Column article (oid = cvid)
    14: 14,  # Audio (oid = auid)
    17: 17,  # Text / opus / repost dynamic (oid = dynamic_id)
}

_BACKOFF_STEPS_S: tuple[float, ...] = (30.0, 60.0, 120.0, 300.0)
_CAPTCHA_COOLDOWN_S: float = 1800.0

_PERMANENT_SKIP_CODES: frozenset[int] = frozenset(
    {
        -404,   # target gone
        12002,  # comment area closed
        12009,  # invalid type/oid
        12022,  # target comment deleted
        12035,  # blocked by UP
        12045,  # permission restricted
        12052,  # comment area closed
        12061,  # reply permission restricted
    }
)
_RISK_CODES: frozenset[int] = frozenset({-352, -412})
_AUTH_CODES: frozenset[int] = frozenset({-101, -111})

_BVID_RE = re.compile(r"\b(BV[0-9A-Za-z]{10})\b")
_LEADING_REPLY_PREFIX_RE = re.compile(r"^\s*回复\s*@[^\s:：]{1,40}\s*[:：]\s*")

FeedKind = Literal["at", "reply"]


@dataclass(slots=True)
class CommentInboxItem:
    """Normalized Bilibili comment-section `@` mention or reply notification."""

    feed_kind: FeedKind
    rpid: int
    oid: int
    reply_type: int
    root_id: int
    parent_id: int
    business_id: int
    bvid: str = ""
    uri: str = ""
    title: str = ""
    sender_mid: str = ""
    sender_name: str = ""
    content: str = ""
    parent_content: str = ""
    event_time: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_reply_root_and_parent(item: CommentInboxItem) -> tuple[int, int]:
    """Compute exact Bilibili `/x/v2/reply/add` `(root, parent)` IDs for replying to `item`."""
    if item.root_id > 0:
        return int(item.root_id), int(item.rpid)
    return int(item.rpid), int(item.rpid)


def _extract_bvid_from_uris(*uris: str) -> str:
    for raw in uris:
        if not raw:
            continue
        match = _BVID_RE.search(str(raw))
        if match:
            return match.group(1)
    return ""


def _safe_bili_referer(uri: str) -> str:
    cleaned = str(uri or "").strip()
    if cleaned:
        try:
            parsed = urlparse(cleaned)
            host = (parsed.hostname or "").lower()
            if parsed.scheme in ("http", "https") and (
                host == "bilibili.com" or host.endswith(".bilibili.com")
            ):
                return cleaned
        except Exception:
            pass
    return "https://www.bilibili.com/"


def parse_msgfeed_items(
    payload: Mapping[str, Any],
    *,
    feed_kind: FeedKind,
    limit: int = 20,
) -> list[CommentInboxItem]:
    """Parse `/x/msgfeed/at` or `/x/msgfeed/reply` JSON into replyable `CommentInboxItem`s."""
    data = payload.get("data")
    if not isinstance(data, Mapping):
        return []
    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        return []

    time_field = "at_time" if feed_kind == "at" else "reply_time"
    parsed: list[CommentInboxItem] = []

    for entry in raw_items:
        if not isinstance(entry, Mapping):
            continue
        item = entry.get("item")
        if not isinstance(item, Mapping):
            continue

        # Only actual comment-section items (`item.type == "reply"`) carry a valid reply rpid
        if str(item.get("type") or "").strip().lower() != "reply":
            continue
        if bool(item.get("hide_reply_button", False)):
            continue

        try:
            business_id = int(item.get("business_id") or 0)
            oid = int(item.get("subject_id") or 0)
            source_id = int(item.get("source_id") or 0)
            root_id = int(item.get("root_id") or 0)
            target_id = int(item.get("target_id") or 0)
        except (TypeError, ValueError):
            continue

        reply_type = BUSINESS_ID_TO_REPLY_TYPE.get(business_id)
        if reply_type is None or oid <= 0 or source_id <= 0:
            continue

        user = entry.get("user") if isinstance(entry.get("user"), Mapping) else {}
        sender_mid = str(user.get("mid") or "").strip()
        sender_name = str(user.get("nickname") or "").strip()[:80]

        uri = str(item.get("uri") or "").strip()
        native_uri = str(item.get("native_uri") or "").strip()
        bvid = _extract_bvid_from_uris(uri, native_uri)
        title = " ".join(str(item.get("title") or "").split()).strip()[:160]
        content = " ".join(str(item.get("source_content") or "").split()).strip()[:600]
        parent_content = " ".join(
            str(
                item.get("target_reply_content")
                or item.get("root_reply_content")
                or ""
            ).split()
        ).strip()[:400]

        try:
            event_time = int(entry.get(time_field) or entry.get("at_time") or entry.get("reply_time") or 0)
        except (TypeError, ValueError):
            event_time = 0

        parsed.append(
            CommentInboxItem(
                feed_kind=feed_kind,
                rpid=source_id,
                oid=oid,
                reply_type=reply_type,
                root_id=max(0, root_id),
                parent_id=max(0, target_id),
                business_id=business_id,
                bvid=bvid,
                uri=uri,
                title=title,
                sender_mid=sender_mid,
                sender_name=sender_name,
                content=content,
                parent_content=parent_content,
                event_time=max(0, event_time),
            )
        )
        if len(parsed) >= max(1, int(limit)):
            break

    return parsed


class BilibiliCommentClient:
    """Authenticated Bilibili Web client for comment `@`/reply inbox polling and posting."""

    def __init__(
        self,
        auth: BilibiliAuthManager,
        config: WatchConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.auth = auth
        self.config = config or WatchConfig()
        self._client = http_client
        self._owns_client = http_client is None
        self._clock = clock or time.monotonic
        # Isolated per-endpoint cooldowns: key -> (cooldown_until_mono, fail_count, reason)
        self._cooldowns: dict[str, tuple[float, int, str]] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers=dict(BILI_DEFAULT_HEADERS),
                follow_redirects=True,
                timeout=max(5.0, float(self.config.http_timeout_s)),
            )
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def _is_in_cooldown(self, endpoint: str) -> tuple[bool, float, str]:
        entry = self._cooldowns.get(endpoint)
        if entry is None:
            return False, 0.0, ""
        until, _fails, reason = entry
        rem = until - self._clock()
        if rem > 0:
            return True, round(rem, 1), reason
        return False, 0.0, ""

    def _trip_backoff(self, endpoint: str, reason: str, *, fixed_seconds: float | None = None) -> float:
        prev = self._cooldowns.get(endpoint)
        fails = (prev[1] + 1) if prev is not None else 1
        if fixed_seconds is not None:
            wait_s = max(1.0, float(fixed_seconds))
        else:
            idx = min(fails - 1, len(_BACKOFF_STEPS_S) - 1)
            wait_s = _BACKOFF_STEPS_S[idx]
        self._cooldowns[endpoint] = (self._clock() + wait_s, fails, reason[:120])
        return wait_s

    def _clear_backoff(self, endpoint: str) -> None:
        self._cooldowns.pop(endpoint, None)

    def clear_cooldowns(self) -> None:
        """Clear all in-memory comment endpoint cooldowns (used by Dashboard breaker reset)."""
        self._cooldowns.clear()

    def status(self) -> dict[str, Any]:
        active: dict[str, dict[str, Any]] = {}
        now = self._clock()
        for ep, (until, fails, reason) in self._cooldowns.items():
            rem = until - now
            if rem > 0:
                active[ep] = {
                    "remaining_s": round(rem, 1),
                    "fail_count": fails,
                    "reason": reason,
                }
        return {
            "logged_in": self.auth.is_logged_in(),
            "self_mid": self.auth.self_mid,
            "active_cooldowns": active,
        }

    def _build_auth_headers(self, *, referer: str, origin: str) -> dict[str, str]:
        headers = dict(BILI_DEFAULT_HEADERS)
        headers["Referer"] = referer
        headers["Origin"] = origin
        cookie_hdr = self.auth.get_cookie_header(include_auth=True)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr
        return headers

    async def _fetch_feed(self, *, url: str, endpoint: str, feed_kind: FeedKind, limit: int) -> list[CommentInboxItem]:
        if not self.auth.is_logged_in():
            raise AuthExpiredError("Bilibili account is not logged in")
        in_cd, rem_s, reason = self._is_in_cooldown(endpoint)
        if in_cd:
            raise RateLimitError(f"Endpoint {endpoint} in cooldown ({rem_s}s remaining: {reason})")

        try:
            await self.auth.ensure_buvid()
        except Exception as exc:
            logger.debug("Non-fatal ensure_buvid error before %s: %s", endpoint, exc)

        params = {
            "platform": "web",
            "mobi_app": "web",
            "build": "0",
            "web_location": "333.40164",
        }
        headers = self._build_auth_headers(
            referer="https://message.bilibili.com/",
            origin="https://message.bilibili.com",
        )
        client = self._get_client()
        try:
            resp = await client.get(
                url,
                params=params,
                headers=headers,
                timeout=max(5.0, float(self.config.http_timeout_s)),
            )
        except httpx.HTTPError as exc:
            raise BilibiliTransportError(f"Bilibili {endpoint} request failed: {exc}") from exc

        if resp.status_code == 412:
            self._trip_backoff(endpoint, "http_412")
            raise RateLimitError(f"Bilibili {endpoint} returned HTTP 412")
        if resp.status_code != 200:
            raise BilibiliTransportError(f"Bilibili {endpoint} returned HTTP {resp.status_code}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise BilibiliTransportError(f"Bilibili {endpoint} returned invalid JSON") from exc

        if not isinstance(payload, Mapping):
            raise BilibiliTransportError(f"Bilibili {endpoint} returned non-object JSON")

        code = int(payload.get("code", -1))
        msg = str(payload.get("message") or payload.get("msg") or "")
        if code in _AUTH_CODES:
            raise AuthExpiredError(f"Bilibili {endpoint} auth error ({code}): {msg}")
        if code in _RISK_CODES:
            self._trip_backoff(endpoint, f"code_{code}")
            raise RateLimitError(f"Bilibili {endpoint} risk error ({code}): {msg}")
        if code != 0:
            raise BilibiliTransportError(f"Bilibili {endpoint} error ({code}): {msg}")

        self._clear_backoff(endpoint)
        return parse_msgfeed_items(payload, feed_kind=feed_kind, limit=limit)

    async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        """Fetch recent comment-section `@` mentions from `/x/msgfeed/at`."""
        return await self._fetch_feed(
            url=BILI_MSGFEED_AT_URL,
            endpoint="msgfeed_at",
            feed_kind="at",
            limit=limit,
        )

    async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        """Fetch recent comment-section replies from `/x/msgfeed/reply`."""
        return await self._fetch_feed(
            url=BILI_MSGFEED_REPLY_URL,
            endpoint="msgfeed_reply",
            feed_kind="reply",
            limit=limit,
        )

    async def post_comment_reply(
        self,
        item: CommentInboxItem,
        message: str,
    ) -> dict[str, Any]:
        """Post a single reply to `item` via `POST /x/v2/reply/add`.

        Safety guarantees:
        - NEVER retries on network timeout (avoids double-posting / `12051`).
        - Enforces isolated backoff on `-352` / `-412` / HTTP 412 and aborts round on `12015` captcha.
        - Explicitly classifies terminal error codes (`12002`, `12015`, `12025`, `12035`, `12051`, etc.).
        """
        if not self.auth.is_logged_in() or not self.auth.csrf:
            return {
                "ok": False,
                "rpid": 0,
                "code": -101,
                "status": "auth_expired",
                "error": "Bilibili 账号未登录或缺少 CSRF 凭据",
                "abort_round": True,
            }

        in_cd, rem_s, reason = self._is_in_cooldown("reply_add")
        if in_cd:
            return {
                "ok": False,
                "rpid": 0,
                "code": -412,
                "status": "risk_blocked",
                "error": f"评论发送接口冷却中（剩余 {rem_s}s：{reason}）",
                "abort_round": True,
            }

        if item.reply_type not in BUSINESS_ID_TO_REPLY_TYPE.values() or item.oid <= 0 or item.rpid <= 0:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12009,
                "status": "skipped_permanent",
                "error": "不支持的评论区类型或缺少有效 oid/rpid",
                "abort_round": False,
            }

        # Strip accidental manual "回复 @xxx :" prefix (Bilibili renders it automatically from parent)
        cleaned_msg = _LEADING_REPLY_PREFIX_RE.sub("", str(message or "")).strip()
        if not cleaned_msg:
            return {
                "ok": False,
                "rpid": 0,
                "code": "empty_message",
                "status": "failed",
                "error": "回复文本为空",
                "abort_round": False,
            }
        if len(cleaned_msg) > 300:
            cleaned_msg = cleaned_msg[:300].rstrip()

        try:
            await self.auth.ensure_buvid()
        except Exception as exc:
            logger.debug("Non-fatal ensure_buvid error before reply_add: %s", exc)

        root_id, parent_id = compute_reply_root_and_parent(item)
        form_data = {
            "type": str(item.reply_type),
            "oid": str(item.oid),
            "root": str(root_id),
            "parent": str(parent_id),
            "message": cleaned_msg,
            "plat": "1",
            "csrf": self.auth.csrf,
        }
        headers = self._build_auth_headers(
            referer=_safe_bili_referer(item.uri),
            origin="https://www.bilibili.com",
        )
        headers["Content-Type"] = "application/x-www-form-urlencoded; charset=UTF-8"

        client = self._get_client()
        # CRITICAL: Single attempt ONLY — NEVER retry on timeout or network ambiguity!
        try:
            resp = await client.post(
                BILI_REPLY_ADD_URL,
                data=form_data,
                headers=headers,
                timeout=max(5.0, float(self.config.http_timeout_s)),
            )
        except httpx.TimeoutException as exc:
            logger.warning(
                "Bilibili /x/v2/reply/add timed out for rpid=%s (NO RETRY to prevent duplicate post): %s",
                item.rpid,
                exc,
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": "timeout",
                "status": "timeout",
                "error": "评论提交超时（为防重复发评不自动重试）",
                "abort_round": False,
            }
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "rpid": 0,
                "code": "network_error",
                "status": "failed",
                "error": f"网络错误：{exc}",
                "abort_round": False,
            }

        if resp.status_code == 412:
            self._trip_backoff("reply_add", "http_412")
            return {
                "ok": False,
                "rpid": 0,
                "code": -412,
                "status": "risk_blocked",
                "error": "B站评论接口返回 HTTP 412 风控限流",
                "abort_round": True,
            }
        if resp.status_code != 200:
            return {
                "ok": False,
                "rpid": 0,
                "code": resp.status_code,
                "status": "failed",
                "error": f"HTTP {resp.status_code}",
                "abort_round": False,
            }

        try:
            payload = resp.json()
        except ValueError:
            return {
                "ok": False,
                "rpid": 0,
                "code": "invalid_json",
                "status": "failed",
                "error": "评论接口返回无效 JSON",
                "abort_round": False,
            }

        if not isinstance(payload, Mapping):
            return {
                "ok": False,
                "rpid": 0,
                "code": "invalid_payload",
                "status": "failed",
                "error": "评论接口返回结构异常",
                "abort_round": False,
            }

        code = int(payload.get("code", -1))
        msg = str(payload.get("message") or payload.get("msg") or "").strip()

        if code == 0:
            self._clear_backoff("reply_add")
            data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
            reply_obj = data.get("reply") if isinstance(data.get("reply"), Mapping) else {}
            posted_rpid = int(data.get("rpid") or reply_obj.get("rpid") or 0)
            return {
                "ok": True,
                "rpid": posted_rpid,
                "code": 0,
                "status": "posted",
                "error": "",
                "abort_round": False,
            }

        if code in _AUTH_CODES:
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "auth_expired",
                "error": msg or "登录已过期或 CSRF 失效",
                "abort_round": True,
            }
        if code in _RISK_CODES:
            self._trip_backoff("reply_add", f"code_{code}")
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "risk_blocked",
                "error": msg or f"触发风控拦截 ({code})",
                "abort_round": True,
            }
        if code == 12015:
            self._trip_backoff("reply_add", "captcha_12015", fixed_seconds=_CAPTCHA_COOLDOWN_S)
            return {
                "ok": False,
                "rpid": 0,
                "code": 12015,
                "status": "captcha_required",
                "error": msg or "需要验证码，已暂停本轮评论互动并冷却",
                "abort_round": True,
            }
        if code == 12051:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12051,
                "status": "duplicate",
                "error": msg or "重复评论 (12051)",
                "abort_round": False,
            }
        if code == 12025:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12025,
                "status": "failed",
                "error": msg or "评论字数超限 (12025)",
                "abort_round": False,
            }
        if code == 12016:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12016,
                "status": "skipped_permanent",
                "error": msg or "评论含敏感词被拦截 (12016)",
                "abort_round": False,
            }
        if code in _PERMANENT_SKIP_CODES:
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "skipped_permanent",
                "error": msg or f"评论区不可回复 ({code})",
                "abort_round": False,
            }
        return {
            "ok": False,
            "rpid": 0,
            "code": code,
            "status": "failed",
            "error": msg or f"发送失败 ({code})",
            "abort_round": False,
        }


__all__ = [
    "BILI_MSGFEED_AT_URL",
    "BILI_MSGFEED_REPLY_URL",
    "BILI_REPLY_ADD_URL",
    "BUSINESS_ID_TO_REPLY_TYPE",
    "BilibiliCommentClient",
    "CommentInboxItem",
    "FeedKind",
    "compute_reply_root_and_parent",
    "parse_msgfeed_items",
]
