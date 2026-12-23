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
import asyncio
import json
import re
import time
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from astrbot.api import logger

from ...models import WatchConfig
from ...network import build_httpx_client
from ..base import AuthExpiredError, BilibiliTransportError, RateLimitError
from .auth import BILI_DEFAULT_HEADERS, BilibiliAuthManager

BILI_MSGFEED_AT_URL = "https://api.bilibili.com/x/msgfeed/at"
BILI_MSGFEED_REPLY_URL = "https://api.bilibili.com/x/msgfeed/reply"
BILI_REPLY_ADD_URL = "https://api.bilibili.com/x/v2/reply/add"
BILI_REPLY_MAIN_URL = "https://api.bilibili.com/x/v2/reply/main"
BILI_REPLY_SUB_URL = "https://api.bilibili.com/x/v2/reply/reply"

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
        12006,  # target comment missing or author-only (state=17)
        12009,  # invalid type/oid
        12022,  # target comment deleted
        12035,  # blocked by UP
        12045,  # permission restricted
        12052,  # comment area closed
        12061,  # reply permission restricted
    }
)
_RISK_CODES: frozenset[int] = frozenset({-352, -412, -509})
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


def build_at_mention_payload(
    message: str,
    *,
    owner_mid: str | int,
    owner_name: str,
    max_chars: int = 300,
) -> tuple[str, dict[str, int]]:
    """Construct a real Bilibili comment `@` mention body and `at_name_to_mid` mapping.

    Strictly binds the exact configured `(owner_name -> int(owner_mid))` pair without
    searching strangers by nickname, preventing accidental mis-mentions.
    """
    raw_mid = str(owner_mid or "").strip()
    if not raw_mid.isdigit() or int(raw_mid) <= 0:
        raise ValueError("owner_mid must be a positive numeric Bilibili UID")
    clean_name = " ".join(str(owner_name or "").lstrip("@").split()).strip()
    if not clean_name:
        raise ValueError("owner_name must be a non-empty exact Bilibili nickname")

    body = " ".join(str(message or "").split()).strip()
    mention_token = f"@{clean_name}"
    if mention_token not in body:
        body = f"{mention_token} {body}".strip() if body else mention_token

    limit = max(len(mention_token) + 4, int(max_chars))
    if len(body) > limit:
        body = body[:limit].rstrip()
        if mention_token not in body:
            remain = max(0, limit - len(mention_token) - 1)
            body = f"{mention_token} {body[:remain]}".strip()

    return body, {clean_name: int(raw_mid)}


def _reply_contains_member_mids(
    reply_obj: Mapping[str, Any],
    expected_mids: set[int],
) -> bool:
    if not expected_mids or not isinstance(reply_obj, Mapping):
        return False
    content = reply_obj.get("content")
    if not isinstance(content, Mapping):
        return False
    members = content.get("members")
    if not isinstance(members, list):
        return False
    found: set[int] = set()
    for m in members:
        if not isinstance(m, Mapping):
            continue
        raw = str(m.get("mid") or "").strip()
        if raw.isdigit():
            found.add(int(raw))
    return expected_mids.issubset(found)


def _find_reply_by_rpid(
    data: Mapping[str, Any],
    target_rpid: int,
) -> Mapping[str, Any] | None:
    """Search top-level, pinned, upper-top, and nested sub-replies for `target_rpid`."""
    buckets: list[Any] = []
    for key in ("replies", "top_replies", "hots"):
        items = data.get(key)
        if isinstance(items, list):
            buckets.extend(items)
    upper = data.get("upper")
    if isinstance(upper, Mapping):
        utop = upper.get("top")
        if isinstance(utop, Mapping):
            buckets.append(utop)
    top = data.get("top")
    if isinstance(top, Mapping):
        for sub_key in ("admin", "upper", "vote"):
            entry = top.get(sub_key)
            if isinstance(entry, Mapping):
                buckets.append(entry)

    for entry in buckets:
        if not isinstance(entry, Mapping):
            continue
        try:
            if int(entry.get("rpid") or 0) == target_rpid:
                return entry
        except (TypeError, ValueError):
            pass
        sub_replies = entry.get("replies")
        if isinstance(sub_replies, list):
            for sub in sub_replies:
                if not isinstance(sub, Mapping):
                    continue
                try:
                    if int(sub.get("rpid") or 0) == target_rpid:
                        return sub
                except (TypeError, ValueError):
                    pass
    return None


def _extract_bvid_from_uris(*uris: str) -> str:
    for raw in uris:
        if not raw:
            continue
        match = _BVID_RE.search(str(raw))
        if match:
            return match.group(1)
    return ""


def _safe_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_nonneg_int(val: Any) -> int:
    parsed = _safe_opt_int(val)
    return parsed if parsed is not None and parsed > 0 else 0


def _extract_reply_flags(entry: Mapping[str, Any] | None) -> tuple[int | None, bool, bool]:
    """Extract `(state, invisible, folded)` from a Bilibili reply entry."""
    if not isinstance(entry, Mapping):
        return None, False, False
    state = _safe_opt_int(entry.get("state"))
    invisible = bool(entry.get("invisible", False))
    folder = entry.get("folder") if isinstance(entry.get("folder"), Mapping) else {}
    folded = bool(folder.get("is_folded") or folder.get("has_folded"))
    return state, invisible, folded


def _safe_bili_referer(uri: str, *, bvid: str = "") -> str:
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
    bv_match = _BVID_RE.search(str(bvid or ""))
    if bv_match:
        return f"https://www.bilibili.com/video/{bv_match.group(1)}/"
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
        risk_hub: Any | None = None,
    ) -> None:
        self.auth = auth
        self.config = config or WatchConfig()
        self._client = http_client
        self._owns_client = http_client is None
        self._clock = clock or time.monotonic
        self.risk_hub = risk_hub
        # Isolated per-endpoint cooldowns: key -> (cooldown_until_mono, fail_count, reason)
        self._cooldowns: dict[str, tuple[float, int, str]] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = build_httpx_client(
                self.config,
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

    def snapshot_cooldowns(self) -> list[dict[str, Any]]:
        """Return active per-endpoint cooldowns for unified Dashboard RiskHub projection."""
        out: list[dict[str, Any]] = []
        now = self._clock()
        for ep, (until, fails, reason) in self._cooldowns.items():
            rem = until - now
            if rem > 0.0:
                out.append(
                    {
                        "key": ep,
                        "endpoint": ep,
                        "remaining_s": round(rem, 1),
                        "fail_count": fails,
                        "reason": reason,
                    }
                )
        return out

    def _record_hub_request(self, method: str, url: str) -> None:
        hub = getattr(self, "risk_hub", None)
        rec_fn = getattr(hub, "record_request", None) if hub is not None else None
        if callable(rec_fn):
            try:
                rec_fn(method, url)
            except Exception:
                pass

    def _capture_auth_cookies(self, resp: httpx.Response | None) -> None:
        cap_fn = getattr(self.auth, "capture_response_cookies", None)
        if callable(cap_fn):
            try:
                cap_fn(resp)
            except Exception:
                pass

    async def _report_hub_risk(
        self,
        source: str,
        code: int,
        *,
        detail: str = "",
        channel: str = "",
        is_write: bool = False,
    ) -> None:
        hub = getattr(self, "risk_hub", None)
        rep_fn = getattr(hub, "record_risk_event", None) if hub is not None else None
        if callable(rep_fn):
            try:
                await rep_fn(
                    source,
                    code,
                    detail=detail,
                    channel=channel,
                    is_write=is_write,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    def _report_hub_healthy(self) -> None:
        hub = getattr(self, "risk_hub", None)
        ok_fn = getattr(hub, "record_healthy_call", None) if hub is not None else None
        if callable(ok_fn):
            try:
                ok_fn()
            except Exception:
                pass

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
        if self.risk_hub is not None:
            cd_fn = getattr(self.risk_hub, "is_cooling_down", None)
            if callable(cd_fn):
                cooling, acct_rem, acct_reason = cd_fn("comment_poll")
                if cooling:
                    raise RateLimitError(
                        f"Bilibili account risk bus cooling down before {endpoint} ({acct_rem}s remaining: {acct_reason})"
                    )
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
        self._record_hub_request("GET", url)
        try:
            resp = await client.get(
                url,
                params=params,
                headers=headers,
                timeout=max(5.0, float(self.config.http_timeout_s)),
            )
        except httpx.HTTPError as exc:
            raise BilibiliTransportError(f"Bilibili {endpoint} request failed: {exc}") from exc

        self._capture_auth_cookies(resp)

        if resp.status_code == 412:
            self._trip_backoff(endpoint, "http_412")
            await self._report_hub_risk(
                f"bili_comment:{endpoint}", 412, detail="http_412", channel="comment_poll"
            )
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
            await self._report_hub_risk(
                f"bili_comment:{endpoint}", code, detail=msg, channel="comment_poll"
            )
            raise AuthExpiredError(f"Bilibili {endpoint} auth error ({code}): {msg}")
        if code in _RISK_CODES:
            self._trip_backoff(endpoint, f"code_{code}")
            await self._report_hub_risk(
                f"bili_comment:{endpoint}", code, detail=msg, channel="comment_poll"
            )
            raise RateLimitError(f"Bilibili {endpoint} risk error ({code}): {msg}")
        if code != 0:
            raise BilibiliTransportError(f"Bilibili {endpoint} error ({code}): {msg}")

        self._clear_backoff(endpoint)
        self._report_hub_healthy()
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

    async def _submit_reply_add(
        self,
        *,
        reply_type: int,
        oid: int,
        message: str,
        uri: str = "",
        bvid: str = "",
        root_id: int = 0,
        parent_id: int = 0,
        at_name_to_mid: Mapping[str, int] | None = None,
        log_ref: str = "",
    ) -> dict[str, Any]:
        """Single-attempt zero-retry `POST /x/v2/reply/add` shared by replies & top-level comments."""
        if not self.auth.is_logged_in() or not self.auth.csrf:
            return {
                "ok": False,
                "rpid": 0,
                "code": -101,
                "status": "auth_expired",
                "error": "Bilibili 账号未登录或缺少 CSRF 凭据",
                "abort_round": True,
                "at_verified_in_response": False,
            }

        if self.risk_hub is not None:
            ro_fn = getattr(self.risk_hub, "is_emergency_read_only", None)
            if callable(ro_fn):
                ro_on, ro_reason = ro_fn()
                if ro_on:
                    return {
                        "ok": False,
                        "rpid": 0,
                        "code": -412,
                        "status": "emergency_read_only",
                        "uncertain": False,
                        "error": f"B站紧急只读保护中，已暂停发送评论（{ro_reason}）",
                        "abort_round": True,
                        "at_verified_in_response": False,
                    }
            cd_fn = getattr(self.risk_hub, "is_cooling_down", None)
            if callable(cd_fn):
                cooling, acct_rem, acct_reason = cd_fn("reply_add")
                if cooling:
                    return {
                        "ok": False,
                        "rpid": 0,
                        "code": -412,
                        "status": "risk_blocked",
                        "uncertain": False,
                        "error": f"B站账号共享风控冷却中（剩余 {acct_rem}s：{acct_reason}）",
                        "abort_round": True,
                        "at_verified_in_response": False,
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
                "at_verified_in_response": False,
            }

        if reply_type not in BUSINESS_ID_TO_REPLY_TYPE.values() or oid <= 0:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12009,
                "status": "skipped_permanent",
                "error": "不支持的评论区类型或缺少有效 oid",
                "abort_round": False,
                "at_verified_in_response": False,
            }

        cleaned_msg = str(message or "").strip()
        if not cleaned_msg:
            return {
                "ok": False,
                "rpid": 0,
                "code": "empty_message",
                "status": "failed",
                "error": "评论文本为空",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        if len(cleaned_msg) > 300:
            cleaned_msg = cleaned_msg[:300].rstrip()

        try:
            await self.auth.ensure_buvid()
        except Exception as exc:
            logger.debug("Non-fatal ensure_buvid error before reply_add: %s", exc)

        form_data: dict[str, str] = {
            "type": str(int(reply_type)),
            "oid": str(int(oid)),
            "message": cleaned_msg,
            "plat": "1",
            "csrf": self.auth.csrf,
        }
        if root_id > 0:
            form_data["root"] = str(int(root_id))
        if parent_id > 0:
            form_data["parent"] = str(int(parent_id))

        expected_at_mids: set[int] = set()
        if at_name_to_mid:
            normalized_at: dict[str, int] = {}
            for k, v in at_name_to_mid.items():
                name = str(k or "").lstrip("@").strip()
                try:
                    mid_int = int(v)
                except (TypeError, ValueError):
                    continue
                if name and mid_int > 0:
                    normalized_at[name] = mid_int
                    expected_at_mids.add(mid_int)
            if normalized_at:
                form_data["at_name_to_mid"] = json.dumps(
                    normalized_at, ensure_ascii=False, separators=(",", ":")
                )

        headers = self._build_auth_headers(
            referer=_safe_bili_referer(uri, bvid=bvid),
            origin="https://www.bilibili.com",
        )
        headers["Content-Type"] = "application/x-www-form-urlencoded; charset=UTF-8"

        client = self._get_client()
        self._record_hub_request("POST", BILI_REPLY_ADD_URL)
        # CRITICAL: Single attempt ONLY — NEVER retry on timeout or network ambiguity!
        try:
            resp = await client.post(
                BILI_REPLY_ADD_URL,
                data=form_data,
                headers=headers,
                timeout=max(5.0, float(self.config.http_timeout_s)),
            )
        except (
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
            httpx.ConnectError,
            httpx.ProxyError,
            httpx.LocalProtocolError,
            httpx.UnsupportedProtocol,
        ) as exc:
            # Connection never reached Bilibili / request definitely not delivered.
            err_code = (
                "connect_timeout"
                if isinstance(exc, httpx.ConnectTimeout)
                else (
                    "pool_timeout"
                    if isinstance(exc, httpx.PoolTimeout)
                    else (
                        "connect_error"
                        if isinstance(exc, httpx.ConnectError)
                        else "network_error"
                    )
                )
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": err_code,
                "status": "failed",
                "uncertain": False,
                "error": f"连接失败（请求未发出）：{exc}",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        except httpx.TimeoutException as exc:
            logger.warning(
                "Bilibili /x/v2/reply/add timed out for %s (NO RETRY to prevent duplicate post): %s",
                log_ref or f"oid={oid}",
                exc,
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": "timeout",
                "status": "timeout",
                "uncertain": True,
                "error": "评论提交超时（结果不明，为防重复发评进入核对状态）",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        except httpx.HTTPError as exc:
            # ReadError / WriteError / RemoteProtocolError / DecodingError / stream reset:
            # request may have already been accepted by Bilibili before the response stream broke.
            err_code = (
                "decoding_error"
                if isinstance(exc, httpx.DecodingError)
                else "response_stream_error"
            )
            logger.info(
                "Bilibili /x/v2/reply/add outcome uncertain for %s (%s): %s",
                log_ref or f"oid={oid}",
                type(exc).__name__,
                exc,
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": err_code,
                "status": "uncertain",
                "uncertain": True,
                "error": f"响应读取中断（结果不明，需核对是否已发评）：{exc}",
                "abort_round": False,
                "at_verified_in_response": False,
            }

        self._capture_auth_cookies(resp)

        if resp.status_code == 412:
            self._trip_backoff("reply_add", "http_412")
            await self._report_hub_risk(
                "bili_comment:reply_add", 412, detail="http_412", channel="reply_add", is_write=True
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": -412,
                "status": "risk_blocked",
                "uncertain": False,
                "error": "B站评论接口返回 HTTP 412 风控限流",
                "abort_round": True,
                "at_verified_in_response": False,
            }
        if resp.status_code != 200:
            return {
                "ok": False,
                "rpid": 0,
                "code": resp.status_code,
                "status": "failed",
                "uncertain": False,
                "error": f"HTTP {resp.status_code}",
                "abort_round": False,
                "at_verified_in_response": False,
            }

        try:
            payload = resp.json()
        except ValueError:
            logger.info(
                "Bilibili /x/v2/reply/add returned HTTP 200 with invalid/empty JSON for %s; marking outcome uncertain",
                log_ref or f"oid={oid}",
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": "invalid_json",
                "status": "uncertain",
                "uncertain": True,
                "error": "评论接口返回 HTTP 200 但 JSON 解析失败（结果不明，需核对）",
                "abort_round": False,
                "at_verified_in_response": False,
            }

        if not isinstance(payload, Mapping):
            return {
                "ok": False,
                "rpid": 0,
                "code": "invalid_payload",
                "status": "uncertain",
                "uncertain": True,
                "error": "评论接口返回 HTTP 200 但结构异常（结果不明，需核对）",
                "abort_round": False,
                "at_verified_in_response": False,
            }

        code = int(payload.get("code", -1))
        msg = str(payload.get("message") or payload.get("msg") or "").strip()

        if code == 0:
            self._clear_backoff("reply_add")
            self._report_hub_healthy()
            data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
            reply_obj = data.get("reply") if isinstance(data.get("reply"), Mapping) else {}
            posted_rpid = int(data.get("rpid") or reply_obj.get("rpid") or 0)
            at_verified = _reply_contains_member_mids(reply_obj, expected_at_mids)
            reply_state, reply_invisible, reply_folded = _extract_reply_flags(reply_obj)
            eff_root_rpid = (
                _safe_nonneg_int(data.get("root"))
                or _safe_nonneg_int(reply_obj.get("root"))
                or (int(root_id) if int(root_id or 0) > 0 else 0)
            )
            need_captcha = bool(data.get("need_captcha", False))
            success_action = _safe_opt_int(data.get("success_action"))
            success_toast = str(data.get("success_toast") or "").strip()[:120]
            return {
                "ok": True,
                "rpid": posted_rpid,
                "code": 0,
                "status": "posted",
                "uncertain": False,
                "error": "",
                "abort_round": False,
                "at_verified_in_response": at_verified,
                "reply_state": reply_state,
                "reply_invisible": reply_invisible,
                "reply_folded": reply_folded,
                "root_rpid": eff_root_rpid,
                "need_captcha": need_captcha,
                "success_action": success_action,
                "success_toast": success_toast,
            }

        if code in _AUTH_CODES:
            await self._report_hub_risk(
                "bili_comment:reply_add", code, detail=msg, channel="reply_add", is_write=True
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "auth_expired",
                "uncertain": False,
                "error": msg or "登录已过期或 CSRF 失效",
                "abort_round": True,
                "at_verified_in_response": False,
            }
        if code in _RISK_CODES:
            self._trip_backoff("reply_add", f"code_{code}")
            await self._report_hub_risk(
                "bili_comment:reply_add", code, detail=msg, channel="reply_add", is_write=True
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "risk_blocked",
                "uncertain": False,
                "error": msg or f"触发风控拦截 ({code})",
                "abort_round": True,
                "at_verified_in_response": False,
            }
        if code == 12015:
            self._trip_backoff("reply_add", "captcha_12015", fixed_seconds=_CAPTCHA_COOLDOWN_S)
            await self._report_hub_risk(
                "bili_comment:reply_add", 12015, detail=msg, channel="reply_add", is_write=True
            )
            return {
                "ok": False,
                "rpid": 0,
                "code": 12015,
                "status": "captcha_required",
                "uncertain": False,
                "error": msg or "需要验证码，已暂停本轮评论互动并冷却",
                "abort_round": True,
                "at_verified_in_response": False,
            }
        if code == 12051:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12051,
                "status": "duplicate",
                "uncertain": False,
                "error": msg or "重复评论 (12051)",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        if code == 12025:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12025,
                "status": "failed",
                "uncertain": False,
                "error": msg or "评论字数超限 (12025)",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        if code == 12016:
            return {
                "ok": False,
                "rpid": 0,
                "code": 12016,
                "status": "skipped_permanent",
                "uncertain": False,
                "error": msg or "评论含敏感词被拦截 (12016)",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        if code in _PERMANENT_SKIP_CODES:
            return {
                "ok": False,
                "rpid": 0,
                "code": code,
                "status": "skipped_permanent",
                "uncertain": False,
                "error": msg or f"评论区不可回复 ({code})",
                "abort_round": False,
                "at_verified_in_response": False,
            }
        return {
            "ok": False,
            "rpid": 0,
            "code": code,
            "status": "failed",
            "uncertain": False,
            "error": msg or f"发送失败 ({code})",
            "abort_round": False,
            "at_verified_in_response": False,
        }

    async def post_comment_reply(
        self,
        item: CommentInboxItem,
        message: str,
        *,
        bvid: str = "",
    ) -> dict[str, Any]:
        """Post a single reply to `item` via `POST /x/v2/reply/add`.

        Safety guarantees:
        - NEVER retries on network timeout (avoids double-posting / `12051`).
        - Enforces isolated backoff on `-352` / `-412` / HTTP 412 and aborts round on `12015` captcha.
        - Explicitly classifies terminal error codes (`12002`, `12015`, `12025`, `12035`, `12051`, etc.).
        """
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
        root_id, parent_id = compute_reply_root_and_parent(item)
        return await self._submit_reply_add(
            reply_type=item.reply_type,
            oid=item.oid,
            message=cleaned_msg,
            uri=item.uri,
            bvid=str(bvid or item.bvid or "").strip(),
            root_id=root_id,
            parent_id=parent_id,
            log_ref=f"rpid={item.rpid}",
        )

    async def post_video_comment(
        self,
        *,
        oid: int,
        message: str,
        reply_type: int = 1,
        uri: str = "",
        bvid: str = "",
        at_name_to_mid: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Post a top-level Bilibili comment (optionally with real `at_name_to_mid` `@` mention)."""
        return await self._submit_reply_add(
            reply_type=reply_type,
            oid=oid,
            message=message,
            uri=uri,
            bvid=bvid,
            root_id=0,
            parent_id=0,
            at_name_to_mid=at_name_to_mid,
            log_ref=f"oid={oid}",
        )

    async def _probe_reply_sub_thread(
        self,
        *,
        oid: int,
        eff_root: int,
        target_rpid: int,
        reply_type: int = 1,
        authenticated: bool = True,
        endpoint: str = "reply_verify_auth",
        uri: str = "",
        bvid: str = "",
    ) -> dict[str, Any]:
        """Locate `target_rpid` via `/x/v2/reply/reply` (supports top-level `root` & sub-reply pagination)."""
        if authenticated:
            headers = self._build_auth_headers(
                referer=_safe_bili_referer(uri, bvid=bvid),
                origin="https://www.bilibili.com",
            )
        else:
            # Strict guest probe: NEVER send SESSDATA / bili_jct / DedeUserID.
            # Include anonymous buvid3 only if available to reduce guest -352 risk.
            headers = dict(BILI_DEFAULT_HEADERS)
            headers["Referer"] = _safe_bili_referer(uri, bvid=bvid)
            headers["Origin"] = "https://www.bilibili.com"
            headers.pop("Cookie", None)
            anon_buvid3 = str(getattr(self.auth, "buvid3", "") or "").strip()
            if anon_buvid3 and ";" not in anon_buvid3 and "\r" not in anon_buvid3 and "\n" not in anon_buvid3:
                headers["Cookie"] = f"buvid3={anon_buvid3}"

        timeout_s = max(5.0, float(self.config.http_timeout_s))

        async def _get_page(pn: int, ps: int = 20) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            params = {
                "type": str(int(reply_type)),
                "oid": str(int(oid)),
                "root": str(int(eff_root)),
                "pn": str(max(1, int(pn))),
                "ps": str(max(1, int(ps))),
            }
            self._record_hub_request("GET", BILI_REPLY_SUB_URL)
            try:
                if not authenticated and (self._client is None or self._owns_client):
                    async with build_httpx_client(
                        self.config,
                        headers=dict(BILI_DEFAULT_HEADERS),
                        follow_redirects=True,
                        timeout=timeout_s,
                    ) as guest_client:
                        resp = await guest_client.get(
                            BILI_REPLY_SUB_URL,
                            params=params,
                            headers=headers,
                            timeout=timeout_s,
                        )
                else:
                    client = self._get_client()
                    resp = await client.get(
                        BILI_REPLY_SUB_URL,
                        params=params,
                        headers=headers,
                        timeout=timeout_s,
                    )
            except httpx.HTTPError as exc:
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": -1,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": 0,
                    "last_pn": 1,
                    "error": f"http_error:{exc}",
                }

            if authenticated:
                self._capture_auth_cookies(resp)

            if resp.status_code == 412:
                self._trip_backoff(endpoint, "http_412")
                if authenticated:
                    await self._report_hub_risk(
                        f"bili_comment:{endpoint}", 412, detail="http_412", channel="comment_probe"
                    )
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": -412,
                    "authenticated": bool(authenticated),
                    "risk_blocked": True,
                    "http_status": 412,
                    "last_pn": 1,
                    "error": "http_412",
                }
            if resp.status_code != 200:
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": resp.status_code,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": resp.status_code,
                    "last_pn": 1,
                    "error": f"http_{resp.status_code}",
                }

            try:
                payload = resp.json()
            except ValueError:
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": -1,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": 200,
                    "last_pn": 1,
                    "error": "invalid_json",
                }
            if not isinstance(payload, Mapping):
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": -1,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": 200,
                    "last_pn": 1,
                    "error": "invalid_payload",
                }

            code = int(payload.get("code", -1))
            if code in _RISK_CODES:
                self._trip_backoff(endpoint, f"code_{code}")
                if authenticated:
                    await self._report_hub_risk(
                        f"bili_comment:{endpoint}", code, detail=f"risk_{code}", channel="comment_probe"
                    )
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": code,
                    "authenticated": bool(authenticated),
                    "risk_blocked": True,
                    "http_status": 200,
                    "last_pn": 1,
                    "error": f"risk_{code}",
                }
            if code in (12006, 12022):
                self._clear_backoff(endpoint)
                return None, {
                    "checked": True,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": code,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": 200,
                    "last_pn": 1,
                    "error": str(payload.get("message") or f"code_{code}"),
                }
            if code != 0:
                return None, {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": code,
                    "authenticated": bool(authenticated),
                    "risk_blocked": False,
                    "http_status": 200,
                    "last_pn": 1,
                    "error": str(payload.get("message") or f"code_{code}"),
                }

            self._clear_backoff(endpoint)
            data = payload.get("data")
            return (dict(data) if isinstance(data, Mapping) else {}), None

        def _find_in_sub_data(data: Mapping[str, Any]) -> Mapping[str, Any] | None:
            root_obj = data.get("root")
            if isinstance(root_obj, Mapping):
                if _safe_nonneg_int(root_obj.get("rpid")) == target_rpid:
                    return root_obj
                nested = root_obj.get("replies")
                if isinstance(nested, list):
                    for sub in nested:
                        if isinstance(sub, Mapping) and _safe_nonneg_int(sub.get("rpid")) == target_rpid:
                            return sub
            replies = data.get("replies")
            if isinstance(replies, list):
                for entry in replies:
                    if isinstance(entry, Mapping) and _safe_nonneg_int(entry.get("rpid")) == target_rpid:
                        return entry
            return _find_reply_by_rpid(data, target_rpid)

        page1, err1 = await _get_page(1, ps=20)
        if err1 is not None:
            return err1
        assert page1 is not None

        root_obj = page1.get("root") if isinstance(page1.get("root"), Mapping) else None
        root_state, root_invisible, _root_folded = _extract_reply_flags(root_obj)

        page_info = page1.get("page") if isinstance(page1.get("page"), Mapping) else {}
        total_count = _safe_nonneg_int(page_info.get("count"))
        page_size = _safe_nonneg_int(page_info.get("size")) or 20
        last_pn = (total_count + page_size - 1) // page_size if total_count > 0 else 1

        match = _find_in_sub_data(page1)
        if match is None and target_rpid != eff_root and last_pn > 1:
            checked_pages = {1}
            for pn_cand in (last_pn, last_pn - 1):
                if pn_cand <= 1 or pn_cand in checked_pages:
                    continue
                checked_pages.add(pn_cand)
                page_n, err_n = await _get_page(pn_cand, ps=page_size)
                if err_n is not None:
                    if err_n.get("code") in (12006, 12022):
                        return err_n
                    break
                if page_n is not None:
                    match = _find_in_sub_data(page_n)
                    if match is not None:
                        break

        if match is None:
            return {
                "checked": True,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": root_state,
                "root_invisible": root_invisible,
                "has_root": root_obj is not None,
                "code": 0,
                "authenticated": bool(authenticated),
                "risk_blocked": False,
                "http_status": 200,
                "last_pn": last_pn,
                "error": "",
            }

        remote_state, is_invisible, is_folded = _extract_reply_flags(match)
        return {
            "checked": True,
            "found": True,
            "folded": is_folded,
            "invisible": is_invisible,
            "remote_state": remote_state,
            "root_state": root_state,
            "root_invisible": root_invisible,
            "has_root": root_obj is not None,
            "code": 0,
            "authenticated": bool(authenticated),
            "risk_blocked": False,
            "http_status": 200,
            "last_pn": last_pn,
            "error": "",
        }

    async def inspect_target_comment(
        self,
        oid: int,
        rpid: int,
        *,
        reply_type: int = 1,
        root_id: int = 0,
        uri: str = "",
        bvid: str = "",
    ) -> dict[str, Any]:
        """Pre-reply logged-in probe on an incoming comment to skip hidden/deleted targets (`12006`/`state=17`)."""
        oid_i = int(oid or 0)
        rpid_i = int(rpid or 0)
        root_i = max(0, int(root_id or 0))
        if oid_i <= 0 or rpid_i <= 0 or reply_type not in BUSINESS_ID_TO_REPLY_TYPE.values():
            return {
                "checked": False,
                "visible": True,
                "reason": "probe_unavailable",
                "code": 12009,
                "remote_state": None,
                "root_state": None,
                "invisible": False,
                "folded": False,
                "detail": "参数无效，跳过发前探针",
            }
        if not self.auth.is_logged_in():
            return {
                "checked": False,
                "visible": True,
                "reason": "probe_unavailable",
                "code": -101,
                "remote_state": None,
                "root_state": None,
                "invisible": False,
                "folded": False,
                "detail": "未登录，跳过发前探针",
            }
        in_cd, rem_s, cd_reason = self._is_in_cooldown("reply_inspect")
        if in_cd:
            return {
                "checked": False,
                "visible": True,
                "reason": "probe_unavailable",
                "code": -412,
                "remote_state": None,
                "root_state": None,
                "invisible": False,
                "folded": False,
                "detail": f"探针冷却中（剩余 {rem_s}s：{cd_reason}）",
            }

        eff_root = root_i if root_i > 0 else rpid_i
        probe = await self._probe_reply_sub_thread(
            oid=oid_i,
            eff_root=eff_root,
            target_rpid=rpid_i,
            reply_type=reply_type,
            authenticated=True,
            endpoint="reply_inspect",
            uri=uri,
            bvid=bvid,
        )
        code = int(probe.get("code", -1))
        remote_state = probe.get("remote_state")
        root_state = probe.get("root_state")
        invisible = bool(probe.get("invisible", False))
        root_invisible = bool(probe.get("root_invisible", False))
        folded = bool(probe.get("folded", False))

        if not probe.get("checked"):
            return {
                "checked": False,
                "visible": True,
                "reason": "probe_unavailable",
                "code": code,
                "remote_state": remote_state,
                "root_state": root_state,
                "invisible": invisible,
                "folded": folded,
                "detail": str(probe.get("error") or "probe_unavailable")[:160],
            }

        if code in (12006, 12022):
            return {
                "checked": True,
                "visible": False,
                "reason": "deleted_or_hidden",
                "code": code,
                "remote_state": remote_state,
                "root_state": root_state,
                "invisible": False,
                "folded": False,
                "detail": f"原评论已删除或仅原作者可见 (code={code})",
            }

        # Check root-level hidden states even when inspecting a sub-reply
        if (
            root_state == 17
            or root_invisible
            or (root_state is not None and root_state not in (0, 11))
        ):
            return {
                "checked": True,
                "visible": False,
                "reason": "shadow_hidden",
                "code": 0,
                "remote_state": remote_state if remote_state is not None else root_state,
                "root_state": root_state,
                "invisible": invisible or root_invisible,
                "folded": folded,
                "detail": f"主楼评论不可见 (root_state={root_state})",
            }
        if root_state == 11 and not probe.get("found"):
            return {
                "checked": True,
                "visible": False,
                "reason": "under_review",
                "code": 0,
                "remote_state": root_state,
                "root_state": root_state,
                "invisible": invisible,
                "folded": folded,
                "detail": "主楼评论审核中 (state=11)",
            }

        if not probe.get("found"):
            # Top-level reply missing `data.root` despite code=0 (e.g. minimal response/mock): fail-open.
            # Real deleted/author-only top-level replies return code=12006/12022 or data.root.state != 0.
            if rpid_i == eff_root and not probe.get("has_root"):
                return {
                    "checked": False,
                    "visible": True,
                    "reason": "probe_unavailable",
                    "code": 0,
                    "remote_state": None,
                    "root_state": root_state,
                    "invisible": False,
                    "folded": False,
                    "detail": "响应省略主楼 root 信息（放行）",
                }
            # In giant threads (>3 pages), the target may sit in unscanned middle pages -> fail-open
            if int(probe.get("last_pn", 1) or 1) > 3:
                return {
                    "checked": False,
                    "visible": True,
                    "reason": "probe_unavailable",
                    "code": 0,
                    "remote_state": None,
                    "root_state": root_state,
                    "invisible": False,
                    "folded": False,
                    "detail": "楼中楼页数过多，未扫描中间页（放行）",
                }
            return {
                "checked": True,
                "visible": False,
                "reason": "deleted_or_hidden",
                "code": 0,
                "remote_state": None,
                "root_state": root_state,
                "invisible": False,
                "folded": False,
                "detail": "楼中楼全部页内未找到原评论（可能已删除或仅原作者可见）",
            }

        if (
            remote_state == 17
            or invisible
            or (remote_state is not None and remote_state not in (0, 11))
        ):
            return {
                "checked": True,
                "visible": False,
                "reason": "shadow_hidden",
                "code": 0,
                "remote_state": remote_state,
                "root_state": root_state,
                "invisible": invisible,
                "folded": folded,
                "detail": f"原评论受限不可见 (state={remote_state}, invisible={invisible})",
            }
        if remote_state == 11 or root_state == 11:
            return {
                "checked": True,
                "visible": False,
                "reason": "under_review",
                "code": 0,
                "remote_state": remote_state if remote_state is not None else root_state,
                "root_state": root_state,
                "invisible": invisible,
                "folded": folded,
                "detail": "原评论审核中 (state=11)",
            }

        return {
            "checked": True,
            "visible": True,
            "reason": "ok",
            "code": 0,
            "remote_state": remote_state,
            "root_state": root_state,
            "invisible": invisible,
            "folded": folded,
            "detail": "原评论正常可见",
        }

    async def _probe_reply_main_seek(
        self,
        *,
        oid: int,
        rpid: int,
        reply_type: int = 1,
        authenticated: bool = False,
        uri: str = "",
        bvid: str = "",
    ) -> dict[str, Any]:
        """Single-view legacy `/x/v2/reply/main?seek_rpid=...` probe with `state` extraction."""
        endpoint = "reply_verify_auth" if authenticated else "reply_verify_anon"
        if int(oid) <= 0 or int(rpid) <= 0:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": 12009,
                "authenticated": bool(authenticated),
                "error": "invalid_oid_or_rpid",
            }
        if authenticated and not self.auth.is_logged_in():
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -101,
                "authenticated": True,
                "error": "not_logged_in",
            }
        in_cd, rem_s, reason = self._is_in_cooldown(endpoint)
        if in_cd:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -412,
                "authenticated": bool(authenticated),
                "error": f"cooldown:{rem_s}s:{reason}",
            }

        params = {
            "type": str(int(reply_type)),
            "oid": str(int(oid)),
            "mode": "2",
            "seek_rpid": str(int(rpid)),
            "ps": "20",
        }
        if authenticated:
            headers = self._build_auth_headers(
                referer=_safe_bili_referer(uri, bvid=bvid),
                origin="https://www.bilibili.com",
            )
        else:
            # Strict guest probe: zero authentication cookies
            headers = dict(BILI_DEFAULT_HEADERS)
            headers["Referer"] = _safe_bili_referer(uri, bvid=bvid)
            headers["Origin"] = "https://www.bilibili.com"
            headers.pop("Cookie", None)

        timeout_s = max(5.0, float(self.config.http_timeout_s))
        self._record_hub_request("GET", BILI_REPLY_MAIN_URL)
        try:
            if not authenticated and (self._client is None or self._owns_client):
                async with build_httpx_client(
                    self.config,
                    headers=dict(BILI_DEFAULT_HEADERS),
                    follow_redirects=True,
                    timeout=timeout_s,
                ) as guest_client:
                    resp = await guest_client.get(
                        BILI_REPLY_MAIN_URL,
                        params=params,
                        headers=headers,
                        timeout=timeout_s,
                    )
            else:
                client = self._get_client()
                resp = await client.get(
                    BILI_REPLY_MAIN_URL,
                    params=params,
                    headers=headers,
                    timeout=timeout_s,
                )
        except httpx.HTTPError as exc:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -1,
                "authenticated": bool(authenticated),
                "error": f"http_error:{exc}",
            }

        if authenticated:
            self._capture_auth_cookies(resp)

        if resp.status_code == 412:
            self._trip_backoff(endpoint, "http_412")
            if authenticated:
                await self._report_hub_risk(
                    f"bili_comment:{endpoint}", 412, detail="http_412", channel="comment_probe"
                )
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -412,
                "authenticated": bool(authenticated),
                "error": "http_412",
            }
        if resp.status_code != 200:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": resp.status_code,
                "authenticated": bool(authenticated),
                "error": f"http_{resp.status_code}",
            }

        try:
            payload = resp.json()
        except ValueError:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -1,
                "authenticated": bool(authenticated),
                "error": "invalid_json",
            }
        if not isinstance(payload, Mapping):
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": -1,
                "authenticated": bool(authenticated),
                "error": "invalid_payload",
            }

        code = int(payload.get("code", -1))
        if code in _RISK_CODES:
            self._trip_backoff(endpoint, f"code_{code}")
            if authenticated:
                await self._report_hub_risk(
                    f"bili_comment:{endpoint}", code, detail=f"risk_{code}", channel="comment_probe"
                )
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": code,
                "authenticated": bool(authenticated),
                "error": f"risk_{code}",
            }
        if code in (12006, 12022):
            self._clear_backoff(endpoint)
            return {
                "checked": True,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": code,
                "authenticated": bool(authenticated),
                "error": str(payload.get("message") or f"code_{code}"),
            }
        if code != 0:
            return {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": code,
                "authenticated": bool(authenticated),
                "error": str(payload.get("message") or f"code_{code}"),
            }

        self._clear_backoff(endpoint)
        data = payload.get("data")
        if not isinstance(data, Mapping):
            return {
                "checked": True,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": 0,
                "authenticated": bool(authenticated),
                "error": "",
            }

        match = _find_reply_by_rpid(data, int(rpid))
        if match is None:
            return {
                "checked": True,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "code": 0,
                "authenticated": bool(authenticated),
                "error": "",
            }

        remote_state, is_invisible, is_folded = _extract_reply_flags(match)
        return {
            "checked": True,
            "found": True,
            "folded": is_folded,
            "invisible": is_invisible,
            "remote_state": remote_state,
            "root_state": None,
            "code": 0,
            "authenticated": bool(authenticated),
            "error": "",
        }

    async def check_comment_visibility(
        self,
        oid: int,
        rpid: int,
        *,
        reply_type: int = 1,
        root_id: int = 0,
        check_anonymous: bool = True,
        authenticated: bool | None = None,
        uri: str = "",
        bvid: str = "",
    ) -> dict[str, Any]:
        """Probe comment visibility via `/x/v2/reply/reply` (or legacy single-view `seek_rpid`).

        - When `authenticated` is explicitly `True`/`False` and `root_id <= 0`, executes the
          backward-compatible single-view `seek_rpid` probe with `remote_state` extraction.
        - When `authenticated` is explicitly `True`/`False` and `root_id > 0`, executes a
          single-view `/x/v2/reply/reply` sub-thread probe.
        - When `authenticated is None` (Issue #51 unified dual-view mode), queries logged-in
          `/x/v2/reply/reply` first (reading authoritative `state`/`root_state`/`invisible`),
          falling back to `/x/v2/reply/main` if needed, then performs an isolated guest
          cross-check only when logged-in sees `state in (None, 0)` and `check_anonymous=True`.
        """
        oid_i = int(oid or 0)
        rpid_i = int(rpid or 0)
        root_i = max(0, int(root_id or 0))

        # Mode 1: Backward-compatible explicit single-view probe
        if authenticated is not None:
            if root_i <= 0:
                return await self._probe_reply_main_seek(
                    oid=oid_i,
                    rpid=rpid_i,
                    reply_type=reply_type,
                    authenticated=bool(authenticated),
                    uri=uri,
                    bvid=bvid,
                )
            endpoint = "reply_verify_auth" if authenticated else "reply_verify_anon"
            if oid_i <= 0 or rpid_i <= 0:
                return {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "code": 12009,
                    "authenticated": bool(authenticated),
                    "error": "invalid_oid_or_rpid",
                }
            if authenticated and not self.auth.is_logged_in():
                return {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "code": -101,
                    "authenticated": True,
                    "error": "not_logged_in",
                }
            in_cd, rem_s, cd_reason = self._is_in_cooldown(endpoint)
            if in_cd:
                return {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "code": -412,
                    "authenticated": bool(authenticated),
                    "error": f"cooldown:{rem_s}s:{cd_reason}",
                }
            return await self._probe_reply_sub_thread(
                oid=oid_i,
                eff_root=root_i,
                target_rpid=rpid_i,
                reply_type=reply_type,
                authenticated=bool(authenticated),
                endpoint=endpoint,
                uri=uri,
                bvid=bvid,
            )

        # Mode 2: Issue #51 unified dual-view `/x/v2/reply/reply` probe (auth first + conditional guest)
        if oid_i <= 0 or rpid_i <= 0:
            return {
                "checked": False,
                "found": False,
                "auth_found": False,
                "anon_found": False,
                "anon_checked": False,
                "anon_skipped": True,
                "remote_state": None,
                "root_state": None,
                "auth_invisible": False,
                "auth_folded": False,
                "invisible": False,
                "folded": False,
                "code": 12009,
                "error": "invalid_oid_or_rpid",
                "auth_check": {"checked": False, "found": False, "code": 12009},
                "anon_check": {"checked": False, "found": False, "code": 12009},
            }

        eff_root = root_i if root_i > 0 else rpid_i
        auth_check: dict[str, Any]
        if not self.auth.is_logged_in():
            auth_check = {
                "checked": False,
                "found": False,
                "folded": False,
                "invisible": False,
                "remote_state": None,
                "root_state": None,
                "root_invisible": False,
                "code": -101,
                "authenticated": True,
                "error": "not_logged_in",
            }
        else:
            in_cd, rem_s, cd_reason = self._is_in_cooldown("reply_verify_auth")
            if in_cd:
                auth_check = {
                    "checked": False,
                    "found": False,
                    "folded": False,
                    "invisible": False,
                    "remote_state": None,
                    "root_state": None,
                    "root_invisible": False,
                    "code": -412,
                    "authenticated": True,
                    "error": f"cooldown:{rem_s}s:{cd_reason}",
                }
            else:
                auth_check = await self._probe_reply_sub_thread(
                    oid=oid_i,
                    eff_root=eff_root,
                    target_rpid=rpid_i,
                    reply_type=reply_type,
                    authenticated=True,
                    endpoint="reply_verify_auth",
                    uri=uri,
                    bvid=bvid,
                )
                # Compatibility fallback if a test mock only implements `/x/v2/reply/main`
                if (
                    not auth_check.get("checked")
                    and not auth_check.get("risk_blocked")
                    and int(auth_check.get("http_status", 0) or 0) in (404, 405)
                ):
                    auth_check = await self._probe_reply_main_seek(
                        oid=oid_i,
                        rpid=rpid_i,
                        reply_type=reply_type,
                        authenticated=True,
                        uri=uri,
                        bvid=bvid,
                    )

        auth_checked = bool(auth_check.get("checked"))
        auth_found = bool(auth_checked and auth_check.get("found"))
        remote_state = auth_check.get("remote_state")
        root_state = auth_check.get("root_state")
        auth_invisible = bool(auth_check.get("invisible", False) or auth_check.get("root_invisible", False))
        auth_folded = bool(auth_check.get("folded", False))

        # Only run isolated guest cross-check when logged-in sees normal visible state
        anon_check: dict[str, Any] = {
            "checked": False,
            "found": False,
            "folded": False,
            "invisible": False,
            "remote_state": None,
            "root_state": None,
            "code": 0,
            "authenticated": False,
            "error": "",
        }
        anon_skipped = True
        should_probe_anon = (
            bool(check_anonymous)
            and auth_checked
            and auth_found
            and remote_state in (None, 0)
            and root_state in (None, 0)
            and not auth_invisible
        )
        if should_probe_anon:
            in_cd_a, rem_a, reason_a = self._is_in_cooldown("reply_verify_anon")
            if in_cd_a:
                anon_check["code"] = -412
                anon_check["error"] = f"cooldown:{rem_a}s:{reason_a}"
                anon_skipped = True
            else:
                anon_probe = await self._probe_reply_sub_thread(
                    oid=oid_i,
                    eff_root=eff_root,
                    target_rpid=rpid_i,
                    reply_type=reply_type,
                    authenticated=False,
                    endpoint="reply_verify_anon",
                    uri=uri,
                    bvid=bvid,
                )
                if (
                    not anon_probe.get("checked")
                    and not anon_probe.get("risk_blocked")
                    and int(anon_probe.get("http_status", 0) or 0) in (404, 405)
                ):
                    anon_probe = await self._probe_reply_main_seek(
                        oid=oid_i,
                        rpid=rpid_i,
                        reply_type=reply_type,
                        authenticated=False,
                        uri=uri,
                        bvid=bvid,
                    )
                anon_check = anon_probe
                if not anon_check.get("checked"):
                    anon_skipped = True
                elif (
                    not anon_check.get("found")
                    and int(anon_check.get("code", 0) or 0) == 0
                    and int(anon_check.get("last_pn", 1) or 1) > 3
                ):
                    # Avoid false shadow_hidden when reply sits in unscanned middle page of a huge thread
                    anon_skipped = True
                    anon_check["checked"] = False
                    anon_check["error"] = "giant_thread_unscanned_middle"
                else:
                    anon_skipped = False

        anon_checked = bool(anon_check.get("checked"))
        anon_found = bool(anon_checked and anon_check.get("found"))
        err_bits: list[str] = []
        if auth_check.get("error"):
            err_bits.append(f"auth:{auth_check['error']}")
        if anon_check.get("error"):
            err_bits.append(f"anon:{anon_check['error']}")

        return {
            "checked": auth_checked or anon_checked,
            "found": auth_found,
            "auth_found": auth_found,
            "anon_found": anon_found,
            "anon_checked": anon_checked,
            "anon_skipped": anon_skipped,
            "remote_state": remote_state,
            "root_state": root_state,
            "auth_invisible": auth_invisible,
            "auth_folded": auth_folded,
            "invisible": auth_invisible or bool(anon_check.get("invisible", False)),
            "folded": auth_folded or bool(anon_check.get("folded", False)),
            "code": int(auth_check.get("code", 0) or 0),
            "error": "; ".join(err_bits)[:180],
            "auth_check": auth_check,
            "anon_check": anon_check,
        }

    async def find_self_reply_in_thread(
        self,
        item: CommentInboxItem,
        *,
        self_mid: str | int = "",
        reply_text_hint: str = "",
        min_ctime: float = 0.0,
    ) -> dict[str, Any]:
        """Query Bilibili sub-reply thread (`/x/v2/reply/reply`) to verify whether our reply landed.

        Used to reconcile uncertain post outcomes (stream break, read timeout, HTTP 200 bad JSON)
        before deciding whether a single safe resend is permitted (Issue #43).
        """
        endpoint = "reply_reconcile"
        if item.reply_type not in BUSINESS_ID_TO_REPLY_TYPE.values() or item.oid <= 0 or item.rpid <= 0:
            return {
                "checked": False,
                "found": False,
                "rpid": 0,
                "matched_text": "",
                "permanent_gone": False,
                "code": 12009,
                "error": "invalid_item",
            }
        norm_mid = str(self_mid or getattr(self.auth, "self_mid", "") or "").strip()
        if not norm_mid:
            return {
                "checked": False,
                "found": False,
                "rpid": 0,
                "matched_text": "",
                "permanent_gone": False,
                "code": -101,
                "error": "missing_self_mid",
            }
        if not self.auth.is_logged_in():
            return {
                "checked": False,
                "found": False,
                "rpid": 0,
                "matched_text": "",
                "permanent_gone": False,
                "code": -101,
                "error": "not_logged_in",
            }
        in_cd, rem_s, cd_reason = self._is_in_cooldown(endpoint)
        if in_cd:
            return {
                "checked": False,
                "found": False,
                "rpid": 0,
                "matched_text": "",
                "permanent_gone": False,
                "code": -412,
                "error": f"cooldown:{rem_s}s:{cd_reason}",
            }

        root_id, parent_id = compute_reply_root_and_parent(item)
        hint_clean = _LEADING_REPLY_PREFIX_RE.sub("", str(reply_text_hint or "")).strip()
        hint_compact = re.sub(r"\s+", "", hint_clean)
        hint_prefix = hint_compact[:16] if len(hint_compact) >= 16 else hint_compact

        headers = self._build_auth_headers(
            referer=_safe_bili_referer(item.uri),
            origin="https://www.bilibili.com",
        )
        client = self._get_client()
        timeout_s = max(5.0, float(self.config.http_timeout_s))

        async def _fetch_page(pn: int, ps: int = 20) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            params = {
                "type": str(int(item.reply_type)),
                "oid": str(int(item.oid)),
                "root": str(int(root_id)),
                "pn": str(max(1, int(pn))),
                "ps": str(max(1, int(ps))),
            }
            self._record_hub_request("GET", BILI_REPLY_SUB_URL)
            try:
                resp = await client.get(
                    BILI_REPLY_SUB_URL,
                    params=params,
                    headers=headers,
                    timeout=timeout_s,
                )
            except httpx.HTTPError as exc:
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": -1,
                    "error": f"http_error:{exc}",
                }
            self._capture_auth_cookies(resp)
            if resp.status_code == 412:
                self._trip_backoff(endpoint, "http_412")
                await self._report_hub_risk(
                    f"bili_comment:{endpoint}", 412, detail="http_412", channel="comment_probe"
                )
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": -412,
                    "error": "http_412",
                }
            if resp.status_code != 200:
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": resp.status_code,
                    "error": f"http_{resp.status_code}",
                }
            try:
                payload = resp.json()
            except ValueError:
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": -1,
                    "error": "invalid_json",
                }
            if not isinstance(payload, Mapping):
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": -1,
                    "error": "invalid_payload",
                }
            code = int(payload.get("code", -1))
            if code in _RISK_CODES:
                self._trip_backoff(endpoint, f"code_{code}")
                await self._report_hub_risk(
                    f"bili_comment:{endpoint}", code, detail=f"risk_{code}", channel="comment_probe"
                )
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": code,
                    "error": f"risk_{code}",
                }
            if code in _PERMANENT_SKIP_CODES:
                return None, {
                    "checked": True,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": True,
                    "code": code,
                    "error": str(payload.get("message") or f"code_{code}"),
                }
            if code != 0:
                return None, {
                    "checked": False,
                    "found": False,
                    "rpid": 0,
                    "matched_text": "",
                    "permanent_gone": False,
                    "code": code,
                    "error": str(payload.get("message") or f"code_{code}"),
                }
            self._clear_backoff(endpoint)
            data = payload.get("data")
            return (dict(data) if isinstance(data, Mapping) else {}), None

        def _match_in_data(data: Mapping[str, Any]) -> tuple[int, str] | None:
            candidates: list[Mapping[str, Any]] = []
            raw_replies = data.get("replies")
            if isinstance(raw_replies, list):
                candidates.extend(r for r in raw_replies if isinstance(r, Mapping))
            root_obj = data.get("root")
            if isinstance(root_obj, Mapping):
                nested = root_obj.get("replies")
                if isinstance(nested, list):
                    candidates.extend(r for r in nested if isinstance(r, Mapping))

            for entry in candidates:
                try:
                    entry_rpid = int(entry.get("rpid") or 0)
                except (TypeError, ValueError):
                    entry_rpid = 0
                if entry_rpid <= 0 or entry_rpid == item.rpid:
                    continue

                member = entry.get("member") if isinstance(entry.get("member"), Mapping) else {}
                entry_mid = str(member.get("mid") or entry.get("mid") or "").strip()
                if entry_mid != norm_mid:
                    continue

                try:
                    entry_parent = int(entry.get("parent") or 0)
                except (TypeError, ValueError):
                    entry_parent = 0
                if entry_parent > 0 and entry_parent != parent_id:
                    continue

                content_obj = entry.get("content") if isinstance(entry.get("content"), Mapping) else {}
                raw_msg = str(content_obj.get("message") or entry.get("message") or "").strip()
                clean_msg = _LEADING_REPLY_PREFIX_RE.sub("", raw_msg).strip()
                compact_msg = re.sub(r"\s+", "", clean_msg)

                if hint_compact:
                    if (
                        compact_msg == hint_compact
                        or (len(hint_prefix) >= 4 and (compact_msg.startswith(hint_prefix) or hint_prefix in compact_msg))
                        or (len(compact_msg) >= 4 and hint_compact.startswith(compact_msg))
                    ):
                        e_state, e_inv, e_fold = _extract_reply_flags(entry)
                        return entry_rpid, clean_msg[:200], e_state, e_inv, e_fold
                else:
                    try:
                        ctime = int(entry.get("ctime") or 0)
                    except (TypeError, ValueError):
                        ctime = 0
                    floor_ts = max(int(item.event_time or 0) - 5, int(min_ctime) - 120 if min_ctime > 0 else 0)
                    if ctime <= 0 or ctime >= floor_ts:
                        e_state, e_inv, e_fold = _extract_reply_flags(entry)
                        return entry_rpid, clean_msg[:200], e_state, e_inv, e_fold
            return None

        page1_data, err1 = await _fetch_page(1, ps=20)
        if err1 is not None:
            return err1
        assert page1_data is not None
        hit = _match_in_data(page1_data)
        if hit is not None:
            return {
                "checked": True,
                "found": True,
                "rpid": hit[0],
                "matched_text": hit[1],
                "remote_state": hit[2],
                "reply_state": hit[2],
                "invisible": hit[3],
                "folded": hit[4],
                "root_rpid": root_id,
                "permanent_gone": False,
                "code": 0,
                "error": "",
            }

        page_info = page1_data.get("page") if isinstance(page1_data.get("page"), Mapping) else {}
        try:
            total_count = max(0, int(page_info.get("count") or 0))
            page_size = max(1, int(page_info.get("size") or 20))
        except (TypeError, ValueError):
            total_count, page_size = 0, 20
        last_pn = (total_count + page_size - 1) // page_size if total_count > 0 else 1

        if last_pn > 1:
            last_data, err_last = await _fetch_page(last_pn, ps=page_size)
            if err_last is not None:
                return err_last
            assert last_data is not None
            hit_last = _match_in_data(last_data)
            if hit_last is not None:
                return {
                    "checked": True,
                    "found": True,
                    "rpid": hit_last[0],
                    "matched_text": hit_last[1],
                    "remote_state": hit_last[2],
                    "reply_state": hit_last[2],
                    "invisible": hit_last[3],
                    "folded": hit_last[4],
                    "root_rpid": root_id,
                    "permanent_gone": False,
                    "code": 0,
                    "error": "",
                }

        return {
            "checked": True,
            "found": False,
            "rpid": 0,
            "matched_text": "",
            "permanent_gone": False,
            "code": 0,
            "error": "",
        }


__all__ = [
    "BILI_MSGFEED_AT_URL",
    "BILI_MSGFEED_REPLY_URL",
    "BILI_REPLY_ADD_URL",
    "BILI_REPLY_MAIN_URL",
    "BILI_REPLY_SUB_URL",
    "BUSINESS_ID_TO_REPLY_TYPE",
    "BilibiliCommentClient",
    "CommentInboxItem",
    "FeedKind",
    "build_at_mention_payload",
    "compute_reply_root_and_parent",
    "parse_msgfeed_items",
]
