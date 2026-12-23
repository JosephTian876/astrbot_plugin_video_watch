"""Two-tier LLM-judged role-state browse gate integrated with private_companion.

Tier 0 runs zero-token deterministic guardrails (active physical sleep receipt,
foreground reply in flight, and share-only lockout when silent browsing is off).
Tier 1 invokes a lightweight generative LLM with a compact read-only snapshot of
role_state, calendar, active role_life activities, chat context, and persona
profile, returning a strictly validated JSON verdict with dynamic recheck delay,
organic share count hint (0..3), mood keywords, and platform preference.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from astrbot.api import logger

from ..decision_client import BooleanQuestionSpec, ChoiceQuestionSpec
from ..models import is_unlimited_cap

if TYPE_CHECKING:
    from .bridge import CompanionBridge

GateMode = Literal["auto", "llm", "off"]
PlatformPreference = Literal["douyin", "bilibili", "any"]
DecisionTier = Literal[
    "disabled",
    "standalone",
    "tier0",
    "tier1_decision",
    "tier1_llm",
    "cache",
    "fallback_closed",
    "fallback_open",
]

VALID_GATE_MODES: frozenset[str] = frozenset({"auto", "llm", "off"})
VALID_PLATFORM_PREFERENCES: frozenset[str] = frozenset({"douyin", "bilibili", "any"})

_SHARE_BLOCK_REASON_LABELS: dict[str, str] = {
    "companion_daily_budget_reached": "陪伴插件 24h 主动联系预算已满（非视频插件分享上限）",
    "video_watch_daily_share_cap_reached": "视频插件今日分享次数已达上限",
    "max_shares_per_session_zero": "视频插件单次最多分享条数已设为 0",
    "proactive_quiet_hours": "当前处于陪伴插件勿扰时段",
    "unanswered_paused": "对方尚未回复上次主动消息，暂缓再次打扰",
    "proactive_denied": "陪伴插件当前未授权主动联系",
    "share_channel_unavailable": "当前主动分享渠道不可用",
    "local_quiet_hours": "当前处于本地作息静默时段",
}

_MISLEADING_SHARE_QUOTA_RE = re.compile(
    r"(?:今日|今天|当天)?(?:视频)?分享(?:额度|配额|次数|上限)(?:已|已经)?(?:用完|用尽|耗尽|达上限|到达上限|已满|为\s*0)"
)


def classify_share_block_source(reason: str) -> str:
    """Classify a deterministic share block reason into its originating subsystem."""
    clean = str(reason or "").strip()
    if not clean:
        return ""
    if clean == "companion_daily_budget_reached":
        return "companion_proactive_budget"
    if clean in ("video_watch_daily_share_cap_reached", "max_shares_per_session_zero"):
        return "video_watch_share_cap"
    return "companion_policy"


def format_share_block_reason(reason: str) -> str:
    """Return a clear Chinese explanation distinguishing PC 24h budget vs video_watch share cap."""
    clean = str(reason or "").strip()
    if not clean:
        return ""
    return _SHARE_BLOCK_REASON_LABELS.get(clean, clean)

DEFAULT_MIN_RECHECK_MINUTES = 15
DEFAULT_MAX_RECHECK_MINUTES = 360
DEFAULT_STALE_STATE_MINUTES = 360
DEFAULT_CACHE_TTL_MINUTES = 45
DEFAULT_JUDGE_TIMEOUT_S = 25.0
DEFAULT_MAX_SHARE_COUNT_HINT = 3
DEFAULT_MIN_PROMOTE_SCORE = 6.5

_BACKOFF_SCHEDULE_MINUTES: tuple[int, ...] = (15, 30, 60)
_BROWSE_RECHECK_BUCKETS: tuple[int, ...] = (15, 30, 60, 90, 180, 360)
_COMMENT_RECHECK_BUCKETS: tuple[int, ...] = (10, 20, 30, 60, 120, 240)
_COMMENT_TONE_BUCKETS: dict[str, tuple[str, str]] = {
    "relaxed": ("轻松随意：像刷手机顺手回消息一样自然松弛", "轻松随意，顺手自然回应"),
    "warm": ("温柔亲近：心情温和友善，愿意多聊两句", "温柔亲近，心情不错"),
    "brief_polite": ("简短礼貌：略有事但顺手礼貌回应一句", "简短礼貌，点到为止"),
    "playful": ("俏皮吐槽：兴致不错，带点玩笑或轻松吐槽", "俏皮轻松，可以稍微玩梗"),
    "calm_reserved": ("克制冷淡：精力偏低或偏静，话少克制", "克制简短，语气偏淡"),
}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _build_recheck_bucket_options(
    min_minutes: int,
    max_minutes: int,
    base_buckets: Sequence[int],
) -> dict[str, str]:
    """Build >=2 ordered recheck minute buckets within `[min_minutes, max_minutes]`."""
    lo = max(5, int(min_minutes))
    hi = max(lo + 5, int(max_minutes))
    vals = sorted({b for b in base_buckets if lo <= b <= hi})
    if len(vals) < 2:
        mid = (lo + hi) // 2
        vals = sorted({lo, mid, hi})
    return {str(v): f"建议约 {v} 分钟后再复核状态" for v in vals}


def _extract_short_topics(raw: Any) -> list[str]:
    items: list[str] = []
    if isinstance(raw, str):
        for piece in re.split(r"[,，、;；/|]+", raw):
            cleaned = " ".join(piece.split()).strip("# ")[:24]
            if cleaned:
                items.append(cleaned)
    elif isinstance(raw, (list, tuple, set)):
        for entry in raw:
            cleaned = " ".join(str(entry or "").split()).strip("# ")[:24]
            if cleaned:
                items.append(cleaned)
    return items


def _collect_mood_topic_pool(
    snapshot: RoleContextSnapshot,
    config: RoleGateConfig,
    *,
    extra_topics: Sequence[str] = (),
) -> dict[str, str]:
    """Assemble a compact choice pool for optional `mood_topic_pick` (always starts with `auto_feed`)."""
    options: dict[str, str] = {
        "auto_feed": "随缘逛推荐流，不刻意指定特定主题",
    }
    seen_low: set[str] = {"auto_feed"}
    sources: list[Any] = [
        config.configured_interests,
        list(extra_topics),
    ]
    if isinstance(snapshot.role_profile, Mapping):
        for k in ("interests", "interest_topics", "owner_hints", "hot_topics"):
            if snapshot.role_profile.get(k):
                sources.append(snapshot.role_profile.get(k))
    if isinstance(snapshot.chat_context, Mapping):
        for k in ("owner_hints", "interest_topics", "hot_topics"):
            if snapshot.chat_context.get(k):
                sources.append(snapshot.chat_context.get(k))

    for src in sources:
        for topic in _extract_short_topics(src):
            low = topic.casefold()
            if low in seen_low:
                continue
            seen_low.add(low)
            options[topic] = f"想看与「{topic}」相关的内容"
            if len(options) >= 24:
                return options
    return options


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value: Any, default: int, *, lo: int | None = None, hi: int | None = None) -> int:
    try:
        if isinstance(value, bool):
            return default
        parsed = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return default
    if lo is not None:
        parsed = max(lo, parsed)
    if hi is not None:
        parsed = min(hi, parsed)
    return parsed


def _resolve_max_share_count_hint(
    value: Any,
    default: int = DEFAULT_MAX_SHARE_COUNT_HINT,
) -> int:
    """Resolve per-session share hint ceiling; treat `-1` (unlimited) as natural ceiling `3`."""
    if is_unlimited_cap(value):
        return DEFAULT_MAX_SHARE_COUNT_HINT
    return _as_int(value, default, lo=0, hi=3)


def _as_float(value: Any, default: float, *, lo: float | None = None, hi: float | None = None) -> float:
    try:
        if isinstance(value, bool):
            return default
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if lo is not None:
        parsed = max(lo, parsed)
    if hi is not None:
        parsed = min(hi, parsed)
    return parsed


def _as_str_list(value: Any, default: Sequence[str] = ()) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return list(default)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from an LLM completion string."""
    cleaned = _THINK_TAG_RE.sub("", str(raw_text or "")).strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("no JSON object found in judge response")

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError("parsed top-level JSON value is not an object")

    raise ValueError("unterminated JSON object in judge response")


@dataclass(slots=True)
class RoleGateConfig:
    """Configuration for the LLM-judged role-state browse gate."""

    gate_mode: GateMode = "auto"
    judge_provider_id: str = ""
    allow_silent_browse: bool = True
    browse_only_when_shareable: bool = False
    hard_block_on_sleep_execution: bool = True
    hard_block_on_foreground_busy: bool = True
    fail_closed_when_companion_connected: bool = True
    judge_timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S
    cache_ttl_minutes: int = DEFAULT_CACHE_TTL_MINUTES
    min_recheck_minutes: int = DEFAULT_MIN_RECHECK_MINUTES
    max_recheck_minutes: int = DEFAULT_MAX_RECHECK_MINUTES
    stale_state_minutes: int = DEFAULT_STALE_STATE_MINUTES
    max_share_count_hint: int = DEFAULT_MAX_SHARE_COUNT_HINT
    min_promote_score: float = DEFAULT_MIN_PROMOTE_SCORE
    promote_score_soft_mode: bool = False
    worldview_device_gate: bool = False
    configured_interests: list[str] = field(default_factory=list)
    available_platforms: list[str] = field(default_factory=lambda: ["douyin", "bilibili"])

    @property
    def silent_browse_permitted(self) -> bool:
        return bool(self.allow_silent_browse) and not bool(self.browse_only_when_shareable)

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> RoleGateConfig:
        cfg = config if isinstance(config, Mapping) else {}
        rg = cfg.get("role_gate") if isinstance(cfg.get("role_gate"), Mapping) else {}
        pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        comp = cfg.get("companion") if isinstance(cfg.get("companion"), Mapping) else {}

        def _pick(key: str, *alt_keys: str, default: Any = None) -> Any:
            for src in (rg, pro, comp):
                if key in src and src[key] is not None:
                    return src[key]
                for alt in alt_keys:
                    if alt in src and src[alt] is not None:
                        return src[alt]
            return default

        raw_mode = str(_pick("gate_mode", "role_gate_mode", default="auto") or "auto").strip().lower()
        if raw_mode in ("enabled", "on", "true", "1"):
            raw_mode = "auto"
        elif raw_mode in ("disabled", "false", "0", "none"):
            raw_mode = "off"
        if raw_mode not in VALID_GATE_MODES:
            raw_mode = "auto"

        # Support explicit boolean toggle `enable` / `role_gate_enabled` if present
        explicit_enable = _pick("enable", "role_gate_enabled", default=None)
        if explicit_enable is not None and not _as_bool(explicit_enable, True):
            raw_mode = "off"

        min_recheck = _as_int(
            _pick("min_recheck_minutes", default=DEFAULT_MIN_RECHECK_MINUTES),
            DEFAULT_MIN_RECHECK_MINUTES,
            lo=5,
            hi=180,
        )
        max_recheck = _as_int(
            _pick("max_recheck_minutes", default=DEFAULT_MAX_RECHECK_MINUTES),
            DEFAULT_MAX_RECHECK_MINUTES,
            lo=max(min_recheck, 30),
            hi=720,
        )

        platforms = [
            p.lower()
            for p in _as_str_list(
                pro.get("browse_platforms", rg.get("available_platforms")),
                ("douyin", "bilibili"),
            )
            if p.lower() in ("douyin", "bilibili")
        ]
        if not platforms:
            platforms = ["douyin", "bilibili"]

        return cls(
            gate_mode=raw_mode,  # type: ignore[arg-type]
            judge_provider_id=str(
                _pick("judge_provider_id", "role_gate_provider_id", default="") or ""
            ).strip(),
            allow_silent_browse=_as_bool(
                _pick("allow_silent_browse", default=True),
                True,
            ),
            browse_only_when_shareable=_as_bool(
                _pick("browse_only_when_shareable", default=False),
                False,
            ),
            hard_block_on_sleep_execution=_as_bool(
                _pick("hard_block_on_sleep_execution", default=True),
                True,
            ),
            hard_block_on_foreground_busy=_as_bool(
                _pick("hard_block_on_foreground_busy", default=True),
                True,
            ),
            fail_closed_when_companion_connected=_as_bool(
                _pick("fail_closed_when_companion_connected", "fail_closed", default=True),
                True,
            ),
            judge_timeout_s=_as_float(
                _pick("judge_timeout_s", default=DEFAULT_JUDGE_TIMEOUT_S),
                DEFAULT_JUDGE_TIMEOUT_S,
                lo=3.0,
                hi=60.0,
            ),
            cache_ttl_minutes=_as_int(
                _pick("cache_ttl_minutes", default=DEFAULT_CACHE_TTL_MINUTES),
                DEFAULT_CACHE_TTL_MINUTES,
                lo=0,
                hi=240,
            ),
            min_recheck_minutes=min_recheck,
            max_recheck_minutes=max_recheck,
            stale_state_minutes=_as_int(
                _pick("stale_state_minutes", default=DEFAULT_STALE_STATE_MINUTES),
                DEFAULT_STALE_STATE_MINUTES,
                lo=30,
                hi=2880,
            ),
            max_share_count_hint=_resolve_max_share_count_hint(
                _pick("max_share_count_hint", "max_shares_per_session", default=DEFAULT_MAX_SHARE_COUNT_HINT),
                DEFAULT_MAX_SHARE_COUNT_HINT,
            ),
            min_promote_score=_as_float(
                _pick("min_promote_score", default=DEFAULT_MIN_PROMOTE_SCORE),
                DEFAULT_MIN_PROMOTE_SCORE,
                lo=1.0,
                hi=10.0,
            ),
            promote_score_soft_mode=_as_bool(
                _pick("promote_score_soft_mode", default=False),
                False,
            ),
            worldview_device_gate=_as_bool(
                _pick("worldview_device_gate", default=False),
                False,
            ),
            configured_interests=_as_str_list(pro.get("interests"), ()),
            available_platforms=platforms,
        )


@dataclass(slots=True)
class RoleContextSnapshot:
    """Bounded, read-only snapshot of private_companion state for browse-gate evaluation."""

    companion_connected: bool
    companion_version: str = ""
    target_user_id_redacted: str = ""
    target_user_id: str = ""
    captured_at_iso: str = ""
    local_time: dict[str, Any] = field(default_factory=dict)
    role_profile: dict[str, str] = field(default_factory=dict)
    role_state: dict[str, Any] = field(default_factory=dict)
    sleep_execution: dict[str, Any] | None = None
    life_lease: dict[str, Any] | None = None
    schedule_simulation_mode: str = "orchestrated"
    calendar_items: list[dict[str, Any]] = field(default_factory=list)
    active_activities: list[dict[str, Any]] = field(default_factory=list)
    recent_life: list[dict[str, Any]] = field(default_factory=list)
    chat_context: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Compute a state fingerprint that invalidates cache on meaningful life/chat changes."""
        local_iso = str(self.local_time.get("iso") or self.captured_at_iso or "")
        time_bucket = ""
        parsed = _parse_iso_utc(local_iso)
        if parsed is not None:
            time_bucket = f"{parsed.strftime('%Y-%m-%dT%H')}:{parsed.minute // 30}"

        cal_sig = [
            (
                str(item.get("id") or item.get("title") or ""),
                str(item.get("kind") or ""),
                str(item.get("state") or ""),
                str(item.get("start") or ""),
                str(item.get("end") or ""),
            )
            for item in self.calendar_items[:12]
        ]
        act_sig = [
            (
                str(item.get("id") or item.get("description") or ""),
                str(item.get("state") or ""),
                str(item.get("kind") or ""),
            )
            for item in self.active_activities[:8]
        ]
        lease_sig = None
        if isinstance(self.life_lease, Mapping):
            lease_sig = (
                str(self.life_lease.get("activity") or ""),
                str(self.life_lease.get("locked_until") or ""),
            )
        sleep_sig = None
        if isinstance(self.sleep_execution, Mapping):
            sleep_sig = (
                str(self.sleep_execution.get("state") or ""),
                str(self.sleep_execution.get("planned_wake_at") or ""),
            )

        payload = {
            "connected": self.companion_connected,
            "target": self.target_user_id_redacted,
            "state_rev": self.role_state.get("revision"),
            "state_status": self.role_state.get("state"),
            "sleep": sleep_sig,
            "lease": lease_sig,
            "cal": cal_sig,
            "act": act_sig,
            "last_input": self.chat_context.get("last_input_at"),
            "fg_busy": bool(self.chat_context.get("foreground_busy")),
            "denied": bool(self.chat_context.get("proactive_denied")),
            "quiet": bool(self.chat_context.get("quiet_hours_active")),
            "policy_reason": str(self.chat_context.get("proactive_policy_reason") or ""),
            "unanswered_paused": bool(self.chat_context.get("unanswered_paused")),
            "time_bucket": time_bucket,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def is_share_channel_available(
        self,
        *,
        share_quota_remaining: int | None = None,
        ignore_companion_qq_budget: bool = False,
    ) -> tuple[bool, str]:
        """Evaluate deterministic sharing availability from companion policy and local quota."""
        chat = self.chat_context or {}
        if chat.get("proactive_denied"):
            return False, "proactive_denied"
        policy_reason = str(chat.get("proactive_policy_reason") or "").strip()
        if policy_reason:
            return False, policy_reason
        if chat.get("quiet_hours_active"):
            return False, "proactive_quiet_hours"
        if not ignore_companion_qq_budget:
            if chat.get("unanswered_paused"):
                return False, "unanswered_paused"
            comp_limit = _as_int(chat.get("companion_daily_limit"), 0, lo=0)
            comp_used = _as_int(chat.get("companion_daily_used"), 0, lo=0)
            if comp_limit > 0 and comp_used >= comp_limit:
                return False, "companion_daily_budget_reached"
        if share_quota_remaining is not None and share_quota_remaining <= 0:
            return False, "video_watch_daily_share_cap_reached"
        if not ignore_companion_qq_budget and chat.get("share_channel_available") is False:
            return False, "share_channel_unavailable"
        return True, ""

    def _is_role_state_stale(self, stale_state_minutes: int = DEFAULT_STALE_STATE_MINUTES) -> bool:
        rs = self.role_state or {}
        if rs.get("stale") is True:
            return True
        state_status = str(rs.get("state") or "unknown")
        age_minutes = rs.get("age_minutes")
        return (
            state_status in ("disabled", "unknown")
            or (isinstance(age_minutes, (int, float)) and age_minutes > stale_state_minutes)
        )

    def to_prompt_dict(
        self,
        *,
        stale_state_minutes: int = DEFAULT_STALE_STATE_MINUTES,
        configured_interests: Sequence[str] = (),
        available_platforms: Sequence[str] = ("douyin", "bilibili"),
        share_channel_available: bool = True,
        share_block_reason: str = "",
        share_quota_remaining: int | None = None,
    ) -> dict[str, Any]:
        """Serialize a lean, PII-free JSON payload (~350-600 tokens) for the Tier 1 LLM judge."""
        rs = dict(self.role_state or {})
        state_status = str(rs.get("state") or "unknown")
        age_minutes = rs.get("age_minutes")
        is_stale = self._is_role_state_stale(stale_state_minutes)

        compact_state: dict[str, Any] = {
            "state": state_status,
            "stale": bool(is_stale),
        }
        if isinstance(age_minutes, (int, float)):
            compact_state["age_minutes"] = int(age_minutes)
        if is_stale:
            compact_state["stale_note"] = (
                "状态未维护或已超过时效阈值，切勿把过期的忙碌/困倦文案当成此刻事实，请以当前时间、日历与近期对话为主。"
            )
        for key in (
            "energy",
            "sleep",
            "sleep_level",
            "busy",
            "busy_level",
            "mood",
            "mood_axes",
            "hunger",
            "hunger_level",
            "health",
            "health_level",
            "location",
            "room_category",
            "outing_kind",
            "presence",
            "online_mode",
            "conditions",
        ):
            val = rs.get(key)
            if val is not None and val != "" and val != [] and val != {}:
                compact_state[key] = val

        compact_chat: dict[str, Any] = {
            "share_channel_available": bool(share_channel_available),
        }
        if share_block_reason:
            compact_chat["share_block_reason"] = share_block_reason
            compact_chat["share_block_source"] = classify_share_block_source(share_block_reason)
            compact_chat["share_block_label"] = format_share_block_reason(share_block_reason)
        compact_chat["video_watch_share_quota_unlimited"] = share_quota_remaining is None
        if share_quota_remaining is not None:
            compact_chat["video_watch_share_quota_remaining"] = max(0, int(share_quota_remaining))
        for key in (
            "quiet_hours_active",
            "quiet_window",
            "minutes_since_last_user_msg",
            "unanswered_proactive_count",
            "unanswered_paused",
        ):
            val = self.chat_context.get(key)
            if val is not None and val != "":
                compact_chat[key] = val
        comp_limit = _as_int(self.chat_context.get("companion_daily_limit"), 0, lo=0)
        if comp_limit > 0:
            compact_chat["companion_daily_used"] = _as_int(
                self.chat_context.get("companion_daily_used"), 0, lo=0
            )
            compact_chat["companion_daily_limit"] = comp_limit
        recent_turns = self.chat_context.get("recent_turns") or []
        if recent_turns:
            compact_chat["recent_turns"] = recent_turns[-4:]
        self_utterances = self.chat_context.get("recent_self_utterances") or []
        if self_utterances:
            compact_chat["recent_self_utterances"] = self_utterances[-4:]

        doc: dict[str, Any] = {
            "local_time": dict(self.local_time or {}),
            "role_state": compact_state,
            "chat_context": compact_chat,
            "available_platforms": list(available_platforms or ("douyin", "bilibili")),
        }
        if self.role_profile:
            doc["role_profile"] = {
                k: v for k, v in self.role_profile.items() if isinstance(v, str) and v.strip()
            }
        if self.sleep_execution:
            doc["sleep_execution"] = {
                k: v
                for k, v in self.sleep_execution.items()
                if k
                in (
                    "state",
                    "kind",
                    "planned_wake_at",
                    "slept_minutes",
                    "awake_minutes",
                    "sleep_pressure",
                    "sleep_debt_minutes",
                )
                and v is not None
            }
        if self.life_lease:
            doc["life_lease"] = dict(self.life_lease)
        if self.calendar_items:
            doc["calendar"] = {
                "mode": self.schedule_simulation_mode,
                "items": self.calendar_items[:10],
            }
        if self.active_activities:
            doc["active_activities"] = self.active_activities[:6]
        if self.recent_life:
            doc["recent_life"] = self.recent_life[:3]
        if configured_interests:
            doc["configured_interests"] = list(configured_interests)[:10]
        return doc

    def to_public_dict(
        self,
        *,
        stale_state_minutes: int = DEFAULT_STALE_STATE_MINUTES,
    ) -> dict[str, Any]:
        """Sanitized, privacy-safe summary for Dashboard preview & diagnostics (no raw UIDs/chat text)."""
        rs = self.role_state or {}
        chat = self.chat_context or {}
        state_status = str(rs.get("state") or "unknown")
        is_stale = self._is_role_state_stale(stale_state_minutes)
        public_role_state: dict[str, Any] = {
            "state": state_status,
            "stale": bool(is_stale),
        }
        for k in (
            "age_minutes",
            "energy",
            "mood",
            "sleep",
            "sleep_level",
            "busy",
            "busy_level",
            "location",
            "room_category",
            "outing_kind",
            "presence",
            "online_mode",
        ):
            val = rs.get(k)
            if val is not None and val != "":
                public_role_state[k] = val
        return {
            "companion_connected": self.companion_connected,
            "companion_version": self.companion_version,
            "target_redacted": self.target_user_id_redacted,
            "local_time": dict(self.local_time or {}),
            "role_name": str((self.role_profile or {}).get("name") or ""),
            "role_state": public_role_state,
            "sleep_execution_state": (
                str(self.sleep_execution.get("state") or "")
                if isinstance(self.sleep_execution, Mapping)
                else ""
            ),
            "life_lease": dict(self.life_lease) if isinstance(self.life_lease, Mapping) else None,
            "calendar_count": len(self.calendar_items),
            "calendar_preview": [
                {
                    "kind": str(item.get("kind") or ""),
                    "title": str(item.get("title") or "")[:60],
                    "start": str(item.get("start") or ""),
                    "end": str(item.get("end") or ""),
                }
                for item in self.calendar_items[:4]
            ],
            "active_activities_count": len(self.active_activities),
            "foreground_busy": bool(chat.get("foreground_busy")),
            "quiet_hours_active": bool(chat.get("quiet_hours_active")),
            "proactive_denied": bool(chat.get("proactive_denied")),
            "proactive_policy_reason": str(chat.get("proactive_policy_reason") or ""),
            "minutes_since_last_user_msg": chat.get("minutes_since_last_user_msg"),
            "unanswered_proactive_count": chat.get("unanswered_proactive_count"),
            "unanswered_paused": bool(chat.get("unanswered_paused", False)),
            "share_channel_available": bool(chat.get("share_channel_available", True)),
            "companion_daily_used": _as_int(chat.get("companion_daily_used"), 0, lo=0),
            "companion_daily_limit": _as_int(chat.get("companion_daily_limit"), 0, lo=0),
        }


@dataclass(slots=True)
class RoleBrowseDecision:
    """Result of evaluating whether the character can browse and/or share videos right now."""

    allow_browse: bool
    allow_share: bool
    share_count_hint: int = 1
    reason: str = ""
    suggested_recheck_minutes: int = 90
    mood_keywords: list[str] = field(default_factory=list)
    platform_preference: PlatformPreference = "any"
    tier: DecisionTier = "tier1_llm"
    provider_used: str = ""
    cached: bool = False
    evaluated_at: float = 0.0
    snapshot_fingerprint: str = ""
    snapshot_summary: dict[str, Any] = field(default_factory=dict)
    share_block_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RoleCommentDecision:
    """Result of evaluating whether the character should reply to Bilibili comment @/replies now."""

    allow_reply: bool
    reason: str = ""
    suggested_recheck_minutes: int = 30
    max_replies_this_round: int = 1
    tone_hint: str = ""
    tier: DecisionTier = "tier1_llm"
    provider_used: str = ""
    cached: bool = False
    evaluated_at: float = 0.0
    snapshot_fingerprint: str = ""
    snapshot_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_role_gate_prompts(
    snapshot: RoleContextSnapshot,
    config: RoleGateConfig,
    *,
    share_channel_available: bool = True,
    share_block_reason: str = "",
    share_quota_remaining: int | None = None,
    taste_summary: str = "",
    pending_watchlist_count: int = 0,
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for the Tier 1 lightweight LLM Judge."""
    worldview_rule = (
        "6. 若角色设定明确禁止或不符合使用短视频平台，可据此保守判定。"
        if config.worldview_device_gate
        else (
            "6. 世界观与时代豁免：无论角色设定是古代、奇幻、科幻还是架空背景，"
            "都只根据她的【日程安排、精力、情绪、空闲程度与社交时机】判断是否适合放松刷视频和分享，"
            "绝不要因为“古代/异世界没有手机或抖音/B站”而拒绝。"
        )
    )
    effective_max_hint = _resolve_max_share_count_hint(config.max_share_count_hint)
    silent_rule = (
        "4. 区分刷片与分享：当角色本人有空放松、`share_channel_available=true` 且对方近期未明确表示正在忙/考试/开会/休息时，"
        "应返回 `allow_browse: true, allow_share: true, share_count_hint >= 1`；"
        "仅当处于勿扰时段、对方刚说过自己在忙/不宜打扰、或 `share_channel_available=false` 时，"
        "才返回 `allow_browse: true, allow_share: false, share_count_hint: 0`。"
        "`allow_share` 布尔值必须与 `reason` 语义严格一致（`reason` 写适合分享时 `allow_share` 必须为 `true`；"
        "`allow_share=false` 时 `reason` 必须明确写出暂不分享的具体原因）。"
        if config.silent_browse_permitted
        else (
            "4. 当前未开启静默自刷：当角色本人有空放松、`share_channel_available=true` 且对方近期不忙时，"
            "应返回 `allow_browse: true, allow_share: true, share_count_hint >= 1`；"
            "如果此刻不适合向对方分享（或 `share_channel_available=false`），"
            "请直接返回 `allow_browse: false, allow_share: false, share_count_hint: 0`。"
            "`allow_share` 布尔值必须与 `reason` 语义严格一致。"
        )
    )
    extra_context_note = ""
    if int(pending_watchlist_count or 0) > 0:
        extra_context_note = (
            "8. 若 `pending_watchlist_count > 0`，说明待看清单里有对方之前推荐、角色还没来得及看的视频，"
            "在角色此刻方便放松时可自然优先放行去补看（并可参考 `recent_watch_taste` 调整 `mood_keywords`）。\n"
        )
    elif str(taste_summary or "").strip():
        extra_context_note = (
            "8. 可参考 `recent_watch_taste`（近期自刷口味偏好）生成更贴合角色近期兴趣的 `mood_keywords`。\n"
        )

    budget_distinction_note = (
        "注意区分预算来源：若 `share_block_reason` 为 `companion_daily_budget_reached`，reason 中必须说明是“陪伴插件 24h 主动联系预算已满”，"
        "严禁误写成“今日分享额度已用完”；仅当 `share_block_reason` 为 `video_watch_daily_share_cap_reached` 时才说明视频插件今日分享次数已达上限。"
        if (not share_channel_available or bool(share_block_reason))
        else ""
    )

    system_prompt = (
        "你是角色生活节奏门禁裁判。根据下方已核实的实时状态快照，从角色本人的生活作息与社交分寸出发，"
        "判断她【此刻】是否适合打开短视频/视频平台（抖音或B站）刷一会儿，以及是否适合把刷到的视频顺手分享给对方。\n"
        "判定原则：\n"
        "1. 综合参考 local_time、role_state、sleep_execution、life_lease、calendar（区分 role_plan 角色安排、"
        "commitment 双方约定、user_report 对方近况）、active_activities 与 chat_context。\n"
        "2. 角色正在睡觉、上课/开会/考试/专心忙碌、外出赶路/聚会（life_lease 或日程明确占用且不宜玩手机）、"
        "或精力极低/明显不适且需要休息时，应返回 `allow_browse: false`，并结合日程/预计结束时间给出合理的 `suggested_recheck_minutes`。\n"
        "3. 如果 `role_state.stale` 为 true 或状态为 unknown/disabled，不要把过期的“忙碌/困倦”当成此刻状态，"
        "主要参考 local_time、calendar、active_activities 和近期对话。\n"
        f"{silent_rule}\n"
        f"5. 动态自然分享条数 `share_count_hint`（0~{effective_max_hint} 的整数）："
        "`allow_share=false` 时必须为 0；普通随手分享给 1；只有在角色当下非常清闲、兴致高且对方近期聊天氛围轻松不忙时，"
        "才自然给到 2（极少数特别闲聊兴致高时给 3），避免机械刷屏。"
        f"{budget_distinction_note}\n"
        f"{worldview_rule}\n"
        "7. 仅输出一个严格合法的 JSON 对象，不要包含 Markdown 代码块、解释文字或多余字段。\n"
        f"{extra_context_note}"
        "输出 JSON 结构：\n"
        f'{{"allow_browse": boolean, "allow_share": boolean, "share_count_hint": int(0..{effective_max_hint}), '
        '"reason": "简短中文理由(<=80字)", "suggested_recheck_minutes": int(15..360), '
        '"mood_keywords": ["最多3个符合当下心境与爱好的搜索/兴趣词"], '
        '"platform_preference": "douyin" | "bilibili" | "any"}'
    )

    payload = snapshot.to_prompt_dict(
        stale_state_minutes=config.stale_state_minutes,
        configured_interests=config.configured_interests,
        available_platforms=config.available_platforms,
        share_channel_available=share_channel_available,
        share_block_reason=share_block_reason,
        share_quota_remaining=share_quota_remaining,
    )
    cleaned_taste = " ".join(str(taste_summary or "").split()).strip()
    if cleaned_taste:
        payload["recent_watch_taste"] = cleaned_taste[:260]
    wl_count = max(0, int(pending_watchlist_count or 0))
    if wl_count > 0:
        payload["pending_watchlist_count"] = wl_count
    user_prompt = (
        "请根据以下实时角色状态快照输出 JSON 判定：\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return system_prompt, user_prompt


def parse_role_gate_response(
    raw_text: str,
    config: RoleGateConfig,
    *,
    share_channel_available: bool = True,
    share_block_reason: str = "",
    share_quota_remaining: int | None = None,
    provider_used: str = "",
    snapshot_fingerprint: str = "",
    snapshot_summary: dict[str, Any] | None = None,
    evaluated_at: float = 0.0,
) -> RoleBrowseDecision:
    """Strictly parse, validate, and clamp a Tier 1 LLM Judge JSON response."""
    data = _extract_json_object(raw_text)

    if "allow_browse" not in data or not isinstance(data.get("allow_browse"), bool):
        raise ValueError("judge response missing boolean allow_browse")
    if "allow_share" not in data or not isinstance(data.get("allow_share"), bool):
        raise ValueError("judge response missing boolean allow_share")

    raw_allow_browse = bool(data["allow_browse"])
    allow_browse = raw_allow_browse
    raw_allow_share = bool(data["allow_share"])
    allow_share = raw_allow_share
    eff_block_reason = str(share_block_reason or "").strip()

    if not allow_browse:
        allow_share = False
    if not share_channel_available:
        allow_share = False
        if not eff_block_reason:
            eff_block_reason = "share_channel_unavailable"
    if not allow_share and not config.silent_browse_permitted:
        allow_browse = False

    max_hint = _resolve_max_share_count_hint(config.max_share_count_hint)
    if share_quota_remaining is not None:
        max_hint = min(max_hint, max(0, int(share_quota_remaining)))

    if not allow_share or max_hint <= 0:
        if max_hint <= 0 and not eff_block_reason:
            eff_block_reason = (
                "video_watch_daily_share_cap_reached"
                if (share_quota_remaining is not None and share_quota_remaining <= 0)
                else "max_shares_per_session_zero"
            )
        allow_share = False
        share_count_hint = 0
        if not config.silent_browse_permitted:
            allow_browse = False
    else:
        raw_hint = data.get("share_count_hint", 1)
        share_count_hint = _as_int(raw_hint, 1, lo=1, hi=max_hint)

    recheck = _as_int(
        data.get("suggested_recheck_minutes", 90),
        90,
        lo=config.min_recheck_minutes,
        hi=config.max_recheck_minutes,
    )

    reason = " ".join(str(data.get("reason") or "").split())[:120]
    if not reason:
        reason = "状态评估完成" if allow_browse else "当前状态暂不适合刷视频"
    eff_block_reason = eff_block_reason if not allow_share else ""
    if eff_block_reason == "companion_daily_budget_reached" and _MISLEADING_SHARE_QUOTA_RE.search(
        reason
    ):
        reason = _MISLEADING_SHARE_QUOTA_RE.sub(
            _SHARE_BLOCK_REASON_LABELS["companion_daily_budget_reached"],
            reason,
        )[:120]
    elif raw_allow_share and not allow_share and eff_block_reason:
        block_label = format_share_block_reason(eff_block_reason)
        if block_label and block_label not in reason:
            suffix = f"（暂不分享：{block_label}）"
            keep = max(0, 120 - len(suffix))
            reason = f"{reason[:keep]}{suffix}" if keep > 0 else suffix[:120]

    if raw_allow_share != allow_share or raw_allow_browse != allow_browse:
        logger.info(
            "RoleBrowseGate Tier-1 LLM verdict overridden: provider=%s raw_allow_browse=%s raw_allow_share=%s "
            "final_allow_browse=%s final_allow_share=%s share_ok=%s max_hint=%d block_reason=%s",
            provider_used or "-",
            raw_allow_browse,
            raw_allow_share,
            allow_browse,
            allow_share,
            bool(share_channel_available),
            max_hint,
            eff_block_reason or "-",
        )
    else:
        logger.debug(
            "RoleBrowseGate Tier-1 LLM verdict: provider=%s raw_allow_browse=%s raw_allow_share=%s "
            "final_allow_browse=%s final_allow_share=%s share_ok=%s max_hint=%d block_reason=%s",
            provider_used or "-",
            raw_allow_browse,
            raw_allow_share,
            allow_browse,
            allow_share,
            bool(share_channel_available),
            max_hint,
            eff_block_reason or "-",
        )

    raw_keywords = data.get("mood_keywords")
    mood_keywords: list[str] = []
    seen_kw: set[str] = set()
    if isinstance(raw_keywords, (list, tuple)):
        for item in raw_keywords:
            kw = " ".join(str(item or "").split()).strip("# ")[:24]
            low = kw.casefold()
            if kw and low not in seen_kw:
                seen_kw.add(low)
                mood_keywords.append(kw)
                if len(mood_keywords) >= 3:
                    break

    raw_pref = str(data.get("platform_preference") or "any").strip().lower()
    if raw_pref in ("bili", "b站", "bilibili"):
        pref: PlatformPreference = "bilibili"
    elif raw_pref in ("dy", "抖音", "douyin"):
        pref = "douyin"
    elif raw_pref in VALID_PLATFORM_PREFERENCES:
        pref = raw_pref  # type: ignore[assignment]
    else:
        pref = "any"

    avail = set(config.available_platforms or ("douyin", "bilibili"))
    if pref != "any" and avail and pref not in avail:
        pref = "any"

    return RoleBrowseDecision(
        allow_browse=allow_browse,
        allow_share=allow_share,
        share_count_hint=share_count_hint,
        reason=reason,
        suggested_recheck_minutes=recheck,
        mood_keywords=mood_keywords,
        platform_preference=pref,
        tier="tier1_llm",
        provider_used=provider_used,
        cached=False,
        evaluated_at=evaluated_at,
        snapshot_fingerprint=snapshot_fingerprint,
        snapshot_summary=dict(snapshot_summary or {}),
        share_block_reason=eff_block_reason,
    )


def build_comment_gate_prompts(
    snapshot: RoleContextSnapshot,
    config: RoleGateConfig,
    *,
    pending_count: int = 0,
    pending_preview: str = "",
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for the Tier 1 comment-reply role-state judge."""
    worldview_rule = (
        "5. 若角色设定明确禁止或不符合使用B站评论区互动，可据此保守判定。"
        if config.worldview_device_gate
        else (
            "5. 世界观与时代豁免：无论角色设定是古代、奇幻、科幻还是架空背景，"
            "都只根据她的【日程安排、精力、情绪与空闲程度】判断是否适合回复评论区 @/回复，"
            "绝不要因为“古代/异世界没有手机或B站”而拒绝。"
        )
    )
    system_prompt = (
        "你是角色生活节奏门禁裁判。根据下方已核实的实时状态快照，从角色本人的生活作息、精力与心情出发，"
        "判断她【此刻】是否适合打开 B 站消息通知、回复评论区的 @ 提及或评论回复。\n"
        "判定原则：\n"
        "1. 综合参考 local_time、role_state、sleep_execution、life_lease、calendar、active_activities 与 chat_context。\n"
        "2. 角色正在睡觉、上课/开会/考试/专心忙碌、外出赶路/聚会（life_lease 或日程明确占用且不宜看手机）、"
        "或精力极低/情绪很差不想应付评论区时，应返回 `allow_reply: false`，并给出合理的 `suggested_recheck_minutes`（10..240）。\n"
        "3. 如果 `role_state.stale` 为 true 或状态为 unknown/disabled，不要把过期的忙碌/困倦当成此刻事实，"
        "主要参考 local_time、calendar、active_activities 和近期状态。\n"
        "4. `max_replies_this_round`（0..3）：`allow_reply=false` 时必须为 0；普通空档回 1~2 条，非常清闲兴致好时最多 3 条。\n"
        f"{worldview_rule}\n"
        "6. 仅输出一个严格合法的 JSON 对象，不要包含 Markdown 代码块或多余文字。\n"
        "输出 JSON 结构：\n"
        '{"allow_reply": boolean, "reason": "简短中文理由(<=80字)", '
        '"suggested_recheck_minutes": int(10..240), '
        '"max_replies_this_round": int(0..3), '
        '"tone_hint": "此刻回复评论区的自然情绪/语气提示(<=40字)"}'
    )
    payload = snapshot.to_prompt_dict(
        stale_state_minutes=config.stale_state_minutes,
        configured_interests=config.configured_interests,
        available_platforms=("bilibili",),
        share_channel_available=True,
    )
    payload["pending_comment_count"] = max(0, int(pending_count or 0))
    preview = " ".join(str(pending_preview or "").split()).strip()
    if preview:
        payload["pending_comment_preview"] = preview[:240]
    user_prompt = (
        "请根据以下实时角色状态快照与待回复评论概况输出 JSON 判定：\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return system_prompt, user_prompt


def parse_comment_gate_response(
    raw_text: str,
    *,
    provider_used: str = "",
    snapshot_fingerprint: str = "",
    snapshot_summary: dict[str, Any] | None = None,
    evaluated_at: float = 0.0,
) -> RoleCommentDecision:
    """Strictly parse, validate, and clamp a Tier 1 LLM comment-interaction JSON verdict."""
    data = _extract_json_object(raw_text)
    if "allow_reply" not in data or not isinstance(data.get("allow_reply"), bool):
        raise ValueError("comment judge response missing boolean allow_reply")

    allow_reply = bool(data["allow_reply"])
    recheck = _as_int(data.get("suggested_recheck_minutes"), 30, lo=10, hi=240)
    if not allow_reply:
        max_replies = 0
    else:
        max_replies = _as_int(data.get("max_replies_this_round"), 1, lo=1, hi=3)

    reason = " ".join(str(data.get("reason") or "").split()).strip()[:100]
    if not reason:
        reason = "角色此刻方便回复评论区互动" if allow_reply else "角色此刻暂不方便回复评论区"
    tone_hint = " ".join(str(data.get("tone_hint") or "").split()).strip()[:60]

    return RoleCommentDecision(
        allow_reply=allow_reply,
        reason=reason,
        suggested_recheck_minutes=recheck,
        max_replies_this_round=max_replies,
        tone_hint=tone_hint,
        tier="tier1_llm",
        provider_used=provider_used,
        cached=False,
        evaluated_at=evaluated_at,
        snapshot_fingerprint=snapshot_fingerprint,
        snapshot_summary=dict(snapshot_summary or {}),
    )


def _resolve_llm_model_name(
    ctx: Any = None,
    provider_id: str = "",
    *,
    provider_obj: Any = None,
    resp: Any = None,
) -> str:
    if resp is not None:
        raw = getattr(resp, "raw_completion", None)
        if isinstance(raw, Mapping):
            m = str(raw.get("model") or "").strip()
            if m:
                return m
        elif raw is not None:
            for attr in ("model", "model_version"):
                m = str(getattr(raw, attr, "") or "").strip()
                if m:
                    return m
        for attr in ("model", "model_name"):
            m = str(getattr(resp, attr, "") or "").strip()
            if m:
                return m

    def _from_prov(p: Any) -> str:
        if p is None:
            return ""
        get_model = getattr(p, "get_model", None)
        if callable(get_model):
            try:
                m = str(get_model() or "").strip()
                if m:
                    return m
            except Exception:
                pass
        meta_fn = getattr(p, "meta", None)
        if callable(meta_fn):
            try:
                m = str(getattr(meta_fn(), "model", "") or "").strip()
                if m:
                    return m
            except Exception:
                pass
        cfg = getattr(p, "provider_config", None)
        if isinstance(cfg, Mapping):
            m = str(cfg.get("model") or "").strip()
            if m:
                return m
        return str(getattr(p, "model_name", "") or "").strip()

    m = _from_prov(provider_obj)
    if m:
        return m

    clean_pid = str(provider_id or "").strip()
    if ctx is not None and clean_pid:
        get_by_id = getattr(ctx, "get_provider_by_id", None)
        if callable(get_by_id) and not inspect.iscoroutinefunction(get_by_id):
            try:
                cand = get_by_id(clean_pid)
                if inspect.isawaitable(cand):
                    close_fn = getattr(cand, "close", None)
                    if callable(close_fn):
                        close_fn()
                else:
                    m = _from_prov(cand)
                    if m:
                        return m
            except Exception:
                pass
        get_all = getattr(ctx, "get_all_providers", None)
        if callable(get_all) and not inspect.iscoroutinefunction(get_all):
            try:
                for cand in list(get_all() or ()):
                    meta_fn = getattr(cand, "meta", None)
                    cid = ""
                    if callable(meta_fn):
                        try:
                            cid = str(getattr(meta_fn(), "id", "") or "").strip()
                        except Exception:
                            cid = ""
                    if not cid:
                        cid = str(getattr(cand, "provider_id", "") or getattr(cand, "id", "") or "").strip()
                    if cid == clean_pid:
                        m = _from_prov(cand)
                        if m:
                            return m
            except Exception:
                pass
    return ""


async def _safe_record_llm_call(recorder_or_store: Any = None, **kwargs: Any) -> None:
    try:
        from ..usage_tracker import record_llm_call
    except Exception:
        return
    try:
        await record_llm_call(recorder_or_store, **kwargs)
    except asyncio.CancelledError:
        raise
    except Exception:
        return


class RoleBrowseGate:
    """Two-tier role-state browse gate with fingerprint caching and fail-closed/open semantics."""

    def __init__(
        self,
        bridge: CompanionBridge,
        context: Any | None = None,
        config: RoleGateConfig | Mapping[str, Any] | None = None,
        clock: Callable[[], float] | None = None,
        risk_hub: Any | None = None,
    ) -> None:
        self.bridge = bridge
        self.context = context if context is not None else getattr(bridge, "context", None)
        self.config = (
            config
            if isinstance(config, RoleGateConfig)
            else RoleGateConfig.from_plugin_config(config)
        )
        self._clock = clock or time.monotonic
        self.risk_hub = risk_hub
        self.decision_client: Any | None = None

        self._cached_decision: RoleBrowseDecision | None = None
        self._cache_expires_mono: float = 0.0
        self._last_decision: RoleBrowseDecision | None = None
        self._consecutive_errors: int = 0
        self._cached_comment_decision: RoleCommentDecision | None = None
        self._comment_cache_expires_mono: float = 0.0
        self._last_comment_decision: RoleCommentDecision | None = None
        self._comment_consecutive_errors: int = 0

    def update_config(self, config: RoleGateConfig | Mapping[str, Any] | None) -> None:
        self.config = (
            config
            if isinstance(config, RoleGateConfig)
            else RoleGateConfig.from_plugin_config(config)
        )
        self.clear_cache()

    def clear_cache(self) -> None:
        self._cached_decision = None
        self._cache_expires_mono = 0.0
        self._cached_comment_decision = None
        self._comment_cache_expires_mono = 0.0

    def _is_companion_installed(self) -> bool:
        """Return True if private_companion's live extension API is currently loaded."""
        discover_fn = getattr(self.bridge, "discover_api", None)
        if not callable(discover_fn):
            return False
        try:
            api, _source, _version = discover_fn()
            return api is not None
        except Exception:
            return False

    async def _check_standalone_local_quiet_hours(
        self,
        *,
        now_utc: datetime | None = None,
    ) -> tuple[bool, str]:
        """Check configured local quiet hours ONLY for standalone mode (no private_companion)."""
        hub = self.risk_hub
        if hub is None:
            return False, ""
        fn = getattr(hub, "is_local_quiet_hours", None)
        if not callable(fn):
            return False, ""
        try:
            try:
                res = fn(now=now_utc) if now_utc is not None else fn()
            except TypeError:
                res = fn()
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, tuple) and len(res) >= 2:
                return bool(res[0]), str(res[1] or "").strip()
            return bool(res), ""
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Standalone local quiet hours check skipped (fail-open): %s", exc)
            return False, ""

    def _next_error_backoff_minutes(self) -> int:
        idx = min(max(0, self._consecutive_errors - 1), len(_BACKOFF_SCHEDULE_MINUTES) - 1)
        raw = _BACKOFF_SCHEDULE_MINUTES[idx]
        return max(self.config.min_recheck_minutes, min(self.config.max_recheck_minutes, raw))

    def _compute_sleep_recheck_minutes(
        self,
        sleep_exec: Mapping[str, Any],
        now_utc: datetime,
    ) -> int:
        planned_wake = _parse_iso_utc(sleep_exec.get("planned_wake_at"))
        if planned_wake is not None:
            delta_m = int(round((planned_wake - now_utc).total_seconds() / 60.0)) + 10
            return max(
                self.config.min_recheck_minutes,
                min(self.config.max_recheck_minutes, delta_m),
            )
        return max(self.config.min_recheck_minutes, min(self.config.max_recheck_minutes, 60))

    async def _invoke_judge_llm(
        self,
        *,
        provider_id: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        ctx = self.context
        llm_generate = getattr(ctx, "llm_generate", None) if ctx is not None else None
        if not callable(llm_generate):
            raise RuntimeError("astrbot_context_llm_generate_unavailable")

        recorder = (
            getattr(self, "usage_recorder", None)
            or getattr(self, "store", None)
            or getattr(getattr(self, "bridge", None), "usage_recorder", None)
            or getattr(getattr(self, "bridge", None), "store", None)
        )
        t0 = time.perf_counter()
        try:
            coro = llm_generate(
                chat_provider_id=provider_id,
                prompt=user_prompt,
                system_prompt=system_prompt,
            )
            resp = await asyncio.wait_for(coro, timeout=float(self.config.judge_timeout_s))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            await _safe_record_llm_call(
                recorder,
                scene="role_gate_llm",
                call_kind="llm",
                provider_id=provider_id,
                model_name=_resolve_llm_model_name(ctx, provider_id),
                response=None,
                latency_ms=latency_ms,
                status="error",
                error_type=type(exc).__name__,
            )
            raise

        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        model_name = _resolve_llm_model_name(ctx, provider_id, resp=resp)
        text = str(getattr(resp, "completion_text", None) or "").strip()
        if not text:
            await _safe_record_llm_call(
                recorder,
                scene="role_gate_llm",
                call_kind="llm",
                provider_id=provider_id,
                model_name=model_name,
                response=resp,
                latency_ms=latency_ms,
                status="error",
                error_type="ValueError",
            )
            raise ValueError("empty completion_text from judge provider")
        await _safe_record_llm_call(
            recorder,
            scene="role_gate_llm",
            call_kind="llm",
            provider_id=provider_id,
            model_name=model_name,
            response=resp,
            latency_ms=latency_ms,
            status="ok",
        )
        return text

    def _decision_client_ready(self) -> Any | None:
        """Return attached `AstrBotDecisionClient` when ready for `role_gate`, else `None`."""
        dc = getattr(self, "decision_client", None)
        if dc is None or not callable(getattr(dc, "ask_batch", None)):
            return None
        avail_fn = getattr(dc, "is_available_for", None)
        if callable(avail_fn):
            try:
                if not avail_fn("role_gate"):
                    return None
            except Exception:
                return None
        return dc

    async def _evaluate_browse_via_decision(
        self,
        *,
        snapshot: RoleContextSnapshot,
        share_ok: bool,
        share_block_reason: str,
        share_quota_remaining: int | None,
        taste_summary: str,
        wl_count: int,
        extra_topics: Sequence[str],
        fp: str,
        pub_summary: dict[str, Any],
        now_mono: float,
    ) -> RoleBrowseDecision | None:
        """Fast single-batch `ProviderType.DECISION` browse gate (returns `None` to fall back)."""
        dc = self._decision_client_ready()
        if dc is None:
            return None

        avail_platforms = [
            p
            for p in (self.config.available_platforms or ("douyin", "bilibili"))
            if p in ("douyin", "bilibili")
        ] or ["douyin", "bilibili"]

        max_hint = _resolve_max_share_count_hint(self.config.max_share_count_hint)
        if share_quota_remaining is not None:
            max_hint = min(max_hint, max(0, int(share_quota_remaining)))

        payload = snapshot.to_prompt_dict(
            stale_state_minutes=self.config.stale_state_minutes,
            configured_interests=self.config.configured_interests,
            available_platforms=avail_platforms,
            share_channel_available=share_ok,
            share_block_reason=share_block_reason,
            share_quota_remaining=share_quota_remaining,
        )
        cleaned_taste = " ".join(str(taste_summary or "").split()).strip()
        if cleaned_taste:
            payload["recent_watch_taste"] = cleaned_taste[:260]
        if wl_count > 0:
            payload["pending_watchlist_count"] = wl_count
        payload["silent_browse_permitted"] = bool(self.config.silent_browse_permitted)
        payload["worldview_device_gate"] = bool(self.config.worldview_device_gate)
        payload["max_share_count_hint"] = max_hint

        worldview_note = (
            "若角色设定明确禁止使用短视频平台则偏否。"
            if self.config.worldview_device_gate
            else "世界观豁免：无论古代/奇幻/架空设定，只看作息、精力、日程与空闲程度，绝不因时代设定拒绝。"
        )
        stale_note = "若 role_state.stale=true 或状态为 unknown/disabled，不要把过期忙碌/困倦当此刻事实。"
        silent_note = (
            "角色空闲但对方忙/勿扰/不可分享时，仍可静默自刷（allow_browse=true, allow_share=false）。"
            if self.config.silent_browse_permitted
            else "未开启静默自刷，不可分享时不应刷视频。"
        )
        wl_note = "有 pending_watchlist_count>0 时，角色空闲可自然优先去补看。" if wl_count > 0 else ""

        plat_options: dict[str, str] = {"any": "抖音或B站都可以，无明显倾向"}
        if "bilibili" in avail_platforms:
            plat_options["bilibili"] = "此刻更偏向去 B 站看中长视频、二次元、游戏或知识内容"
        if "douyin" in avail_platforms:
            plat_options["douyin"] = "此刻更偏向去抖音轻松刷短视频、日常搞笑或热梗"

        recheck_options = _build_recheck_bucket_options(
            self.config.min_recheck_minutes,
            self.config.max_recheck_minutes,
            _BROWSE_RECHECK_BUCKETS,
        )
        share_count_options = {
            "0": "暂不分享或仅静默自刷",
            "1": "普通随手分享 1 条最合胃口的视频",
            "2": "清闲兴致高且对方聊天氛围轻松，可分享 2 条",
            "3": "非常清闲且兴致极高，最多分享 3 条",
        }

        questions: dict[str, Any] = {
            "allow_browse": BooleanQuestionSpec(
                instructions=(
                    "判断角色此刻是否适合打开视频平台放松刷一会儿。"
                    "真：角色清醒空闲、休息摸鱼或适合放松；"
                    "假：正在睡觉、上课开会考试专心忙碌、外出赶路聚会或精力极低明显不适。"
                    f"{stale_note}{silent_note}{worldview_note}{wl_note}"
                )
            ),
            "allow_share": BooleanQuestionSpec(
                instructions=(
                    "判断角色此刻刷到好视频后是否适合顺手分享给对方。"
                    "真：允许刷片、share_channel_available=true 且对方当下不忙不打扰；"
                    "假：不可刷片、处于勿扰/配额不足、或对方刚说自己在忙/休息不宜打扰。"
                )
            ),
            "share_count_hint": ChoiceQuestionSpec(
                instructions="选择本轮自然分享条数上限（0~3），allow_share=false 时选 0。",
                options=share_count_options,
            ),
            "recheck_bucket": ChoiceQuestionSpec(
                instructions="结合角色当前作息、日程与忙碌程度，选择下次复核状态的间隔分钟数。",
                options=recheck_options,
            ),
            "platform_preference": ChoiceQuestionSpec(
                instructions="结合角色人设、心情与空闲时段，选择此刻偏好的视频平台。",
                options=plat_options,
            ),
        }

        topic_pool = _collect_mood_topic_pool(snapshot, self.config, extra_topics=extra_topics)
        if len(topic_pool) >= 2:
            questions["mood_topic_pick"] = ChoiceQuestionSpec(
                instructions="从已知兴趣与话题池中选 1 个此刻最想刷的方向，无明确偏好选 auto_feed。",
                options=topic_pool,
            )

        batch = await dc.ask_batch(
            scene="role_gate",
            state=payload,
            questions=questions,
            timeout_s=min(float(self.config.judge_timeout_s), 12.0),
        )
        if batch is None:
            return None

        browse_prob = batch.bool_prob("allow_browse")
        if browse_prob is None:
            return None

        allow_browse = browse_prob >= 0.50
        share_prob = batch.bool_prob("allow_share")
        allow_share = (share_prob >= 0.55) if share_prob is not None else False

        if not allow_browse or not share_ok:
            allow_share = False
        if not allow_share and not self.config.silent_browse_permitted:
            allow_browse = False

        eff_block_reason = str(share_block_reason or "").strip()
        if not allow_share or max_hint <= 0:
            if max_hint <= 0 and not eff_block_reason:
                eff_block_reason = (
                    "video_watch_daily_share_cap_reached"
                    if (share_quota_remaining is not None and share_quota_remaining <= 0)
                    else "max_shares_per_session_zero"
                )
            allow_share = False
            share_count_hint = 0
            if not self.config.silent_browse_permitted:
                allow_browse = False
        else:
            raw_hint = batch.choice("share_count_hint", "1")
            share_count_hint = _as_int(raw_hint, 1, lo=1, hi=max_hint)

        recheck_raw = batch.choice("recheck_bucket", "90")
        recheck = _as_int(
            recheck_raw,
            90,
            lo=self.config.min_recheck_minutes,
            hi=self.config.max_recheck_minutes,
        )

        raw_pref = str(batch.choice("platform_preference", "any") or "any").strip().lower()
        pref: PlatformPreference = (
            raw_pref  # type: ignore[assignment]
            if raw_pref in VALID_PLATFORM_PREFERENCES and (raw_pref == "any" or raw_pref in avail_platforms)
            else "any"
        )

        mood_keywords: list[str] = []
        picked_topic = str(batch.choice("mood_topic_pick", "auto_feed") or "auto_feed").strip()
        if picked_topic and picked_topic != "auto_feed" and picked_topic in topic_pool:
            mood_keywords = [picked_topic[:24]]

        plat_cn = {"bilibili": "偏好B站", "douyin": "偏好抖音"}.get(pref, "")
        share_p_str = f"{share_prob:.2f}" if share_prob is not None else "n/a"
        if allow_browse and allow_share:
            extras = [p for p in (plat_cn, f"想看{mood_keywords[0]}" if mood_keywords else "") if p]
            extra_str = f"，{'/'.join(extras)}" if extras else ""
            reason = (
                f"决策放行（刷片 {browse_prob:.2f} / 分享 {share_p_str}，"
                f"预计分享 {share_count_hint} 条{extra_str}）"
            )
        elif allow_browse:
            block_label = format_share_block_reason(eff_block_reason)
            block_note = f"（{block_label}）" if block_label else ""
            extra_str = f"，{plat_cn}" if plat_cn else ""
            reason = f"决策静默自刷（刷片 {browse_prob:.2f} / 暂不分享 {share_p_str}{block_note}{extra_str}）"
        else:
            reason = f"决策暂缓刷片（刷片意愿 {browse_prob:.2f}，建议 {recheck} 分钟后复核）"

        return RoleBrowseDecision(
            allow_browse=allow_browse,
            allow_share=allow_share,
            share_count_hint=share_count_hint,
            reason=reason[:120],
            suggested_recheck_minutes=recheck,
            mood_keywords=mood_keywords,
            platform_preference=pref,
            tier="tier1_decision",
            provider_used=batch.provider_id,
            cached=False,
            evaluated_at=now_mono,
            snapshot_fingerprint=fp,
            snapshot_summary=pub_summary,
            share_block_reason=(eff_block_reason if not allow_share else ""),
        )

    async def _evaluate_comment_via_decision(
        self,
        *,
        snapshot: RoleContextSnapshot,
        pending_count: int,
        pending_preview: str,
        fp: str,
        pub_summary: dict[str, Any],
        now_mono: float,
    ) -> RoleCommentDecision | None:
        """Fast single-batch `ProviderType.DECISION` comment-inbox gate (returns `None` to fall back)."""
        dc = self._decision_client_ready()
        if dc is None:
            return None

        payload = snapshot.to_prompt_dict(
            stale_state_minutes=self.config.stale_state_minutes,
            configured_interests=self.config.configured_interests,
            available_platforms=("bilibili", "douyin"),
            share_channel_available=True,
        )
        payload["pending_comment_count"] = max(0, int(pending_count or 0))
        preview = " ".join(str(pending_preview or "").split()).strip()
        if preview:
            payload["pending_comment_preview"] = preview[:240]
        payload["worldview_device_gate"] = bool(self.config.worldview_device_gate)

        worldview_note = (
            "若角色设定明确禁止使用评论区互动则偏否。"
            if self.config.worldview_device_gate
            else "世界观豁免：无论古代/奇幻/架空设定，只看作息、日程、精力与空闲程度。"
        )
        stale_note = "若 role_state.stale=true 或状态为 unknown/disabled，不把过期忙碌/困倦当此刻事实。"

        questions: dict[str, Any] = {
            "allow_reply": BooleanQuestionSpec(
                instructions=(
                    "判断角色此刻是否适合打开视频平台消息通知、回复评论区的 @ 提及或评论回复。"
                    "真：角色清醒且有空档、心情尚可；"
                    "假：正在睡觉、上课开会考试专心忙碌、外出赶路聚会或精力极低心情差不想应付评论区。"
                    f"{stale_note}{worldview_note}"
                )
            ),
            "max_replies_this_round": ChoiceQuestionSpec(
                instructions="选择本轮适合回复的评论条数上限（0~3），allow_reply=false 选 0。",
                options={
                    "0": "暂不回复评论区",
                    "1": "小空档顺手回 1 条",
                    "2": "较空闲回 1~2 条",
                    "3": "很清闲兴致好最多回 3 条",
                },
            ),
            "recheck_bucket": ChoiceQuestionSpec(
                instructions="选择下次复核评论区通知的建议间隔分钟数（10~240）。",
                options=_build_recheck_bucket_options(10, 240, _COMMENT_RECHECK_BUCKETS),
            ),
            "tone_bucket": ChoiceQuestionSpec(
                instructions="结合角色此刻心情与精力，选择回复评论区的自然语气基调。",
                options={k: desc for k, (desc, _hint) in _COMMENT_TONE_BUCKETS.items()},
            ),
        }

        batch = await dc.ask_batch(
            scene="role_gate",
            state=payload,
            questions=questions,
            timeout_s=min(float(self.config.judge_timeout_s), 12.0),
        )
        if batch is None:
            return None

        reply_prob = batch.bool_prob("allow_reply")
        if reply_prob is None:
            return None

        allow_reply = reply_prob >= 0.50
        recheck = _as_int(batch.choice("recheck_bucket", "30"), 30, lo=10, hi=240)
        if not allow_reply:
            max_replies = 0
        else:
            max_replies = _as_int(batch.choice("max_replies_this_round", "1"), 1, lo=1, hi=3)

        tone_key = str(batch.choice("tone_bucket", "relaxed") or "relaxed").strip()
        tone_hint = _COMMENT_TONE_BUCKETS.get(tone_key, _COMMENT_TONE_BUCKETS["relaxed"])[1]
        reason = (
            f"决策放行评论互动（意愿 {reply_prob:.2f}，本轮最多 {max_replies} 条）"
            if allow_reply
            else f"决策暂缓评论互动（意愿 {reply_prob:.2f}，建议 {recheck} 分钟后复核）"
        )

        return RoleCommentDecision(
            allow_reply=allow_reply,
            reason=reason[:100],
            suggested_recheck_minutes=recheck,
            max_replies_this_round=max_replies,
            tone_hint=tone_hint[:60],
            tier="tier1_decision",
            provider_used=batch.provider_id,
            cached=False,
            evaluated_at=now_mono,
            snapshot_fingerprint=fp,
            snapshot_summary=pub_summary,
        )

    async def evaluate(
        self,
        *,
        user_id: str | None = None,
        force_fresh: bool = False,
        share_quota_remaining: int | None = None,
        now: datetime | None = None,
        taste_summary: str = "",
        pending_watchlist_count: int = 0,
        extra_topics: Sequence[str] = (),
        ignore_foreground_busy: bool = False,
        ignore_companion_qq_budget: bool = False,
    ) -> RoleBrowseDecision:
        """Evaluate whether browsing and/or sharing is appropriate right now."""
        now_mono = self._clock()
        now_utc = (
            now.astimezone(timezone.utc)
            if isinstance(now, datetime) and now.tzinfo is not None
            else (now.replace(tzinfo=timezone.utc) if isinstance(now, datetime) else datetime.now(timezone.utc))
        )

        effective_max_hint = _resolve_max_share_count_hint(self.config.max_share_count_hint)
        eff_max_hint = (
            min(effective_max_hint, max(0, int(share_quota_remaining)))
            if share_quota_remaining is not None
            else effective_max_hint
        )

        # 1. Gate disabled explicitly -> fail-open immediately
        if self.config.gate_mode == "off":
            quota_ok = share_quota_remaining is None or share_quota_remaining > 0
            share_ok = quota_ok and effective_max_hint > 0
            off_block = (
                ""
                if share_ok
                else (
                    "video_watch_daily_share_cap_reached"
                    if not quota_ok
                    else "max_shares_per_session_zero"
                )
            )
            decision = RoleBrowseDecision(
                allow_browse=True,
                allow_share=share_ok,
                share_count_hint=1 if share_ok else 0,
                reason="角色状态门禁已关闭，按默认定时策略放行",
                suggested_recheck_minutes=max(self.config.min_recheck_minutes, 90),
                tier="disabled",
                evaluated_at=now_mono,
                share_block_reason=off_block,
            )
            self._last_decision = decision
            return decision

        # 2. Collect read-only companion context snapshot
        snapshot: RoleContextSnapshot | None = None
        snapshot_err = ""
        try:
            snapshot = await self.bridge.collect_role_context_snapshot(
                user_id=user_id,
                now=now_utc,
            )
        except Exception as exc:
            snapshot_err = type(exc).__name__
            logger.warning(
                "RoleBrowseGate snapshot collection failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            snapshot = None

        # When private_companion IS installed/loaded, a failed/empty snapshot MUST follow fail-closed/open policy
        if snapshot is None or not snapshot.companion_connected:
            quota_ok = share_quota_remaining is None or share_quota_remaining > 0
            share_ok = quota_ok and effective_max_hint > 0
            solo_block = (
                ""
                if share_ok
                else (
                    "video_watch_daily_share_cap_reached"
                    if not quota_ok
                    else "max_shares_per_session_zero"
                )
            )
            if self._is_companion_installed():
                reason = (
                    f"陪伴插件状态快照读取失败（{snapshot_err}）"
                    if snapshot_err
                    else "陪伴插件已加载但当前无法读取角色状态快照"
                )
                return self._handle_judge_failure(
                    reason=reason,
                    now_mono=now_mono,
                    fp="",
                    pub_summary={},
                    share_ok=share_ok,
                    share_block_reason=solo_block,
                )
            in_quiet, quiet_window = await self._check_standalone_local_quiet_hours(now_utc=now_utc)
            if in_quiet:
                win_note = f"（{quiet_window}）" if quiet_window else ""
                decision = RoleBrowseDecision(
                    allow_browse=False,
                    allow_share=False,
                    share_count_hint=0,
                    reason=f"处于本地作息静默时段{win_note}，暂不主动刷片",
                    suggested_recheck_minutes=max(self.config.min_recheck_minutes, 30),
                    tier="tier0",
                    evaluated_at=now_mono,
                    share_block_reason="local_quiet_hours",
                )
                self._last_decision = decision
                return decision
            decision = RoleBrowseDecision(
                allow_browse=True,
                allow_share=share_ok,
                share_count_hint=1 if share_ok else 0,
                reason="未检测到 private_companion，按独立模式默认放行",
                suggested_recheck_minutes=max(self.config.min_recheck_minutes, 90),
                tier="standalone",
                evaluated_at=now_mono,
                share_block_reason=solo_block,
            )
            self._last_decision = decision
            return decision

        wl_count = max(0, int(pending_watchlist_count or 0))
        pub_summary = snapshot.to_public_dict(
            stale_state_minutes=self.config.stale_state_minutes,
        )
        if wl_count > 0:
            pub_summary["pending_watchlist_count"] = wl_count
        if str(taste_summary or "").strip():
            pub_summary["recent_watch_taste"] = " ".join(str(taste_summary).split()).strip()[:200]
        share_ok, share_block_reason = snapshot.is_share_channel_available(
            share_quota_remaining=share_quota_remaining,
            ignore_companion_qq_budget=ignore_companion_qq_budget,
        )
        if share_ok and effective_max_hint <= 0:
            share_ok = False
            share_block_reason = "max_shares_per_session_zero"

        base_fp = snapshot.fingerprint()
        fp_parts = [base_fp]
        if wl_count > 0:
            fp_parts.append(f"wl{wl_count}")
        if ignore_foreground_busy:
            fp_parts.append("ifb")
        if ignore_companion_qq_budget:
            fp_parts.append("icb")
        fp_parts.append("sh1" if share_ok else f"sh0:{share_block_reason or 'blocked'}")
        fp = ":".join(fp_parts)

        # 3. Tier 0 — Zero-token deterministic hard guardrails
        sleep_exec = snapshot.sleep_execution
        if (
            self.config.hard_block_on_sleep_execution
            and isinstance(sleep_exec, Mapping)
            and str(sleep_exec.get("state") or "").strip().lower() == "sleeping"
        ):
            recheck_m = self._compute_sleep_recheck_minutes(sleep_exec, now_utc)
            decision = RoleBrowseDecision(
                allow_browse=False,
                allow_share=False,
                share_count_hint=0,
                reason="角色当前处于睡眠执行中，暂不刷视频",
                suggested_recheck_minutes=recheck_m,
                tier="tier0",
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=share_block_reason,
            )
            self._last_decision = decision
            return decision

        if (
            not ignore_foreground_busy
            and self.config.hard_block_on_foreground_busy
            and snapshot.chat_context.get("foreground_busy")
        ):
            decision = RoleBrowseDecision(
                allow_browse=False,
                allow_share=False,
                share_count_hint=0,
                reason="角色正在前台回复消息中，稍后再判断",
                suggested_recheck_minutes=self.config.min_recheck_minutes,
                tier="tier0",
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=share_block_reason,
            )
            self._last_decision = decision
            return decision

        if not share_ok and not self.config.silent_browse_permitted:
            block_label = format_share_block_reason(share_block_reason) or "策略限制"
            decision = RoleBrowseDecision(
                allow_browse=False,
                allow_share=False,
                share_count_hint=0,
                reason=f"当前不可分享（{block_label}）且未开启静默自刷",
                suggested_recheck_minutes=max(self.config.min_recheck_minutes, 60),
                tier="tier0",
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=share_block_reason,
            )
            self._last_decision = decision
            return decision

        allow_cache = not (ignore_foreground_busy or ignore_companion_qq_budget)

        # 4. State-fingerprint cache hit (only if not force_fresh and standard background context)
        if (
            allow_cache
            and not force_fresh
            and self.config.cache_ttl_minutes > 0
            and self._cached_decision is not None
            and self._cached_decision.snapshot_fingerprint == fp
            and now_mono < self._cache_expires_mono
        ):
            cached_allow_share = self._cached_decision.allow_share and share_ok and eff_max_hint > 0
            cached_block = "" if cached_allow_share else (share_block_reason or self._cached_decision.share_block_reason)
            cached_hint = (
                max(1, min(int(self._cached_decision.share_count_hint or 1), eff_max_hint))
                if cached_allow_share
                else 0
            )
            cached = RoleBrowseDecision(
                allow_browse=self._cached_decision.allow_browse,
                allow_share=cached_allow_share,
                share_count_hint=cached_hint,
                reason=self._cached_decision.reason,
                suggested_recheck_minutes=self._cached_decision.suggested_recheck_minutes,
                mood_keywords=list(self._cached_decision.mood_keywords),
                platform_preference=self._cached_decision.platform_preference,
                tier="cache",
                provider_used=self._cached_decision.provider_used,
                cached=True,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=cached_block,
            )
            if not cached.allow_share and not self.config.silent_browse_permitted:
                cached.allow_browse = False
            self._last_decision = cached
            return cached

        # 5. Tier 1A — Fast AstrBot DecisionProvider (falls back seamlessly to Tier 1B LLM)
        decision_verdict = await self._evaluate_browse_via_decision(
            snapshot=snapshot,
            share_ok=share_ok,
            share_block_reason=share_block_reason,
            share_quota_remaining=share_quota_remaining,
            taste_summary=taste_summary,
            wl_count=wl_count,
            extra_topics=extra_topics,
            fp=fp,
            pub_summary=pub_summary,
            now_mono=now_mono,
        )
        if decision_verdict is not None:
            self._consecutive_errors = 0
            self._last_decision = decision_verdict
            if allow_cache and self.config.cache_ttl_minutes > 0:
                ttl_m = min(
                    int(self.config.cache_ttl_minutes),
                    int(decision_verdict.suggested_recheck_minutes),
                )
                self._cached_decision = decision_verdict
                self._cache_expires_mono = now_mono + max(60.0, float(ttl_m) * 60.0)
            return decision_verdict

        # 5B. Tier 1B — Lightweight generative LLM JSON Judge
        provider_id = ""
        try:
            resolve_async = getattr(self.bridge, "resolve_judge_provider_id_async", None)
            if callable(resolve_async):
                provider_id = await resolve_async(
                    user_id=snapshot.target_user_id or user_id,
                    preferred_provider_id=self.config.judge_provider_id,
                )
            else:
                provider_id = self.bridge.resolve_judge_provider_id(
                    user_id=snapshot.target_user_id or user_id,
                    preferred_provider_id=self.config.judge_provider_id,
                )
        except Exception as exc:
            logger.warning("RoleBrowseGate provider resolution failed: %s", exc)
            provider_id = ""

        if not provider_id:
            return self._handle_judge_failure(
                reason="未找到可用的轻量判定模型提供商",
                now_mono=now_mono,
                fp=fp,
                pub_summary=pub_summary,
                share_ok=share_ok,
                share_block_reason=share_block_reason,
            )

        system_prompt, user_prompt = build_role_gate_prompts(
            snapshot,
            self.config,
            share_channel_available=share_ok,
            share_block_reason=share_block_reason,
            share_quota_remaining=share_quota_remaining,
            taste_summary=taste_summary,
            pending_watchlist_count=wl_count,
        )

        try:
            raw_text = await self._invoke_judge_llm(
                provider_id=provider_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            decision = parse_role_gate_response(
                raw_text,
                self.config,
                share_channel_available=share_ok,
                share_block_reason=share_block_reason,
                share_quota_remaining=share_quota_remaining,
                provider_used=provider_id,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                evaluated_at=now_mono,
            )
        except Exception as exc:
            logger.warning(
                "RoleBrowseGate Tier 1 LLM judge failed (%s): %s: %s",
                provider_id,
                type(exc).__name__,
                exc,
            )
            return self._handle_judge_failure(
                reason=f"状态裁判调用或解析失败（{type(exc).__name__}）",
                now_mono=now_mono,
                fp=fp,
                pub_summary=pub_summary,
                share_ok=share_ok,
                share_block_reason=share_block_reason,
                provider_used=provider_id,
            )

        self._consecutive_errors = 0
        self._last_decision = decision
        if allow_cache and self.config.cache_ttl_minutes > 0:
            ttl_m = min(int(self.config.cache_ttl_minutes), int(decision.suggested_recheck_minutes))
            self._cached_decision = decision
            self._cache_expires_mono = now_mono + max(60.0, float(ttl_m) * 60.0)
        return decision

    def _handle_judge_failure(
        self,
        *,
        reason: str,
        now_mono: float,
        fp: str,
        pub_summary: dict[str, Any],
        share_ok: bool,
        share_block_reason: str = "",
        provider_used: str = "",
    ) -> RoleBrowseDecision:
        self._consecutive_errors += 1
        backoff_m = self._next_error_backoff_minutes()

        if self.config.fail_closed_when_companion_connected:
            decision = RoleBrowseDecision(
                allow_browse=False,
                allow_share=False,
                share_count_hint=0,
                reason=f"{reason}，已安全拦截（{backoff_m}分钟后重试）",
                suggested_recheck_minutes=backoff_m,
                tier="fallback_closed",
                provider_used=provider_used,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=share_block_reason,
            )
        else:
            effective_max_hint = _resolve_max_share_count_hint(self.config.max_share_count_hint)
            eff_share_ok = bool(share_ok) and effective_max_hint > 0
            eff_block = (
                ""
                if eff_share_ok
                else (
                    share_block_reason
                    or ("max_shares_per_session_zero" if effective_max_hint <= 0 else "")
                )
            )
            decision = RoleBrowseDecision(
                allow_browse=True,
                allow_share=eff_share_ok,
                share_count_hint=1 if eff_share_ok else 0,
                reason=f"{reason}，按配置降级放行",
                suggested_recheck_minutes=backoff_m,
                tier="fallback_open",
                provider_used=provider_used,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                share_block_reason=eff_block,
            )
        self._last_decision = decision
        return decision

    async def evaluate_role_gate_preview(
        self,
        *,
        user_id: str | None = None,
        share_quota_remaining: int | None = None,
        taste_summary: str = "",
        pending_watchlist_count: int = 0,
    ) -> dict[str, Any]:
        """Force a fresh evaluation for Dashboard's '试测此刻状态判断' preview button."""
        decision = await self.evaluate(
            user_id=user_id,
            force_fresh=True,
            share_quota_remaining=share_quota_remaining,
            taste_summary=taste_summary,
            pending_watchlist_count=pending_watchlist_count,
        )
        return decision.to_dict()

    def _next_comment_error_backoff_minutes(self) -> int:
        idx = min(max(0, self._comment_consecutive_errors - 1), len(_BACKOFF_SCHEDULE_MINUTES) - 1)
        raw = _BACKOFF_SCHEDULE_MINUTES[idx]
        return max(10, min(240, raw))

    def _handle_comment_judge_failure(
        self,
        *,
        reason: str,
        now_mono: float,
        fp: str,
        pub_summary: dict[str, Any],
        provider_used: str = "",
    ) -> RoleCommentDecision:
        self._comment_consecutive_errors += 1
        backoff_m = self._next_comment_error_backoff_minutes()
        if self.config.fail_closed_when_companion_connected:
            decision = RoleCommentDecision(
                allow_reply=False,
                reason=f"{reason}，已安全拦截（{backoff_m}分钟后重试）",
                suggested_recheck_minutes=backoff_m,
                max_replies_this_round=0,
                tier="fallback_closed",
                provider_used=provider_used,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
            )
        else:
            decision = RoleCommentDecision(
                allow_reply=True,
                reason=f"{reason}，按配置降级放行",
                suggested_recheck_minutes=backoff_m,
                max_replies_this_round=1,
                tier="fallback_open",
                provider_used=provider_used,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
            )
        self._last_comment_decision = decision
        return decision

    async def evaluate_comment_interaction(
        self,
        *,
        user_id: str | None = None,
        pending_count: int = 0,
        pending_preview: str = "",
        force_fresh: bool = False,
        now: datetime | None = None,
    ) -> RoleCommentDecision:
        """Evaluate whether the character should reply to Bilibili comment @/replies right now."""
        now_mono = self._clock()
        now_utc = (
            now.astimezone(timezone.utc)
            if isinstance(now, datetime) and now.tzinfo is not None
            else (now.replace(tzinfo=timezone.utc) if isinstance(now, datetime) else datetime.now(timezone.utc))
        )

        # 1. Gate disabled explicitly -> fail-open
        if self.config.gate_mode == "off":
            decision = RoleCommentDecision(
                allow_reply=True,
                reason="角色状态门禁已关闭，按默认策略允许回复评论区互动",
                suggested_recheck_minutes=30,
                max_replies_this_round=2,
                tier="disabled",
                evaluated_at=now_mono,
            )
            self._last_comment_decision = decision
            return decision

        # 2. Collect read-only companion context snapshot
        snapshot: RoleContextSnapshot | None = None
        snapshot_err = ""
        try:
            snapshot = await self.bridge.collect_role_context_snapshot(
                user_id=user_id,
                now=now_utc,
            )
        except Exception as exc:
            snapshot_err = type(exc).__name__
            logger.warning(
                "RoleBrowseGate comment snapshot collection failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            snapshot = None

        if snapshot is None or not snapshot.companion_connected:
            if self._is_companion_installed():
                reason = (
                    f"陪伴插件状态快照读取失败（{snapshot_err}）"
                    if snapshot_err
                    else "陪伴插件已加载但当前无法读取角色状态快照"
                )
                return self._handle_comment_judge_failure(
                    reason=reason,
                    now_mono=now_mono,
                    fp="",
                    pub_summary={},
                )
            in_quiet, quiet_window = await self._check_standalone_local_quiet_hours(now_utc=now_utc)
            if in_quiet:
                win_note = f"（{quiet_window}）" if quiet_window else ""
                decision = RoleCommentDecision(
                    allow_reply=False,
                    reason=f"处于本地作息静默时段{win_note}，暂不自动回复评论区",
                    suggested_recheck_minutes=max(self.config.min_recheck_minutes, 30),
                    max_replies_this_round=0,
                    tier="tier0",
                    evaluated_at=now_mono,
                )
                self._last_comment_decision = decision
                return decision
            decision = RoleCommentDecision(
                allow_reply=True,
                reason="未检测到 private_companion，按独立模式放行评论区互动",
                suggested_recheck_minutes=30,
                max_replies_this_round=2,
                tier="standalone",
                evaluated_at=now_mono,
            )
            self._last_comment_decision = decision
            return decision

        fp = snapshot.fingerprint()
        pub_summary = snapshot.to_public_dict(
            stale_state_minutes=self.config.stale_state_minutes,
        )

        # 3. Tier 0 — Zero-token hard guardrails (sleeping / foreground_busy)
        sleep_exec = snapshot.sleep_execution
        if (
            self.config.hard_block_on_sleep_execution
            and isinstance(sleep_exec, Mapping)
            and str(sleep_exec.get("state") or "").strip().lower() == "sleeping"
        ):
            recheck_m = min(240, max(10, self._compute_sleep_recheck_minutes(sleep_exec, now_utc)))
            decision = RoleCommentDecision(
                allow_reply=False,
                reason="角色当前处于睡眠执行中，暂不回复评论区",
                suggested_recheck_minutes=recheck_m,
                max_replies_this_round=0,
                tier="tier0",
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
            )
            self._last_comment_decision = decision
            return decision

        if self.config.hard_block_on_foreground_busy and snapshot.chat_context.get("foreground_busy"):
            decision = RoleCommentDecision(
                allow_reply=False,
                reason="角色正在前台回复消息中，稍后再看评论区通知",
                suggested_recheck_minutes=15,
                max_replies_this_round=0,
                tier="tier0",
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
            )
            self._last_comment_decision = decision
            return decision

        # 4. State-fingerprint cache hit
        if (
            not force_fresh
            and self.config.cache_ttl_minutes > 0
            and self._cached_comment_decision is not None
            and self._cached_comment_decision.snapshot_fingerprint == fp
            and now_mono < self._comment_cache_expires_mono
        ):
            cached = RoleCommentDecision(
                allow_reply=self._cached_comment_decision.allow_reply,
                reason=self._cached_comment_decision.reason,
                suggested_recheck_minutes=self._cached_comment_decision.suggested_recheck_minutes,
                max_replies_this_round=self._cached_comment_decision.max_replies_this_round,
                tone_hint=self._cached_comment_decision.tone_hint,
                tier="cache",
                provider_used=self._cached_comment_decision.provider_used,
                cached=True,
                evaluated_at=now_mono,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
            )
            self._last_comment_decision = cached
            return cached

        # 5. Tier 1A — Fast AstrBot DecisionProvider (falls back seamlessly to Tier 1B LLM)
        comment_decision_verdict = await self._evaluate_comment_via_decision(
            snapshot=snapshot,
            pending_count=pending_count,
            pending_preview=pending_preview,
            fp=fp,
            pub_summary=pub_summary,
            now_mono=now_mono,
        )
        if comment_decision_verdict is not None:
            self._comment_consecutive_errors = 0
            self._last_comment_decision = comment_decision_verdict
            if self.config.cache_ttl_minutes > 0:
                ttl_m = min(
                    int(self.config.cache_ttl_minutes),
                    int(comment_decision_verdict.suggested_recheck_minutes),
                )
                self._cached_comment_decision = comment_decision_verdict
                self._comment_cache_expires_mono = now_mono + max(60.0, float(ttl_m) * 60.0)
            return comment_decision_verdict

        # 5B. Tier 1B — Lightweight LLM Judge
        provider_id = ""
        try:
            resolve_async = getattr(self.bridge, "resolve_judge_provider_id_async", None)
            if callable(resolve_async):
                provider_id = await resolve_async(
                    user_id=snapshot.target_user_id or user_id,
                    preferred_provider_id=self.config.judge_provider_id,
                )
            else:
                provider_id = self.bridge.resolve_judge_provider_id(
                    user_id=snapshot.target_user_id or user_id,
                    preferred_provider_id=self.config.judge_provider_id,
                )
        except Exception as exc:
            logger.warning("RoleBrowseGate comment provider resolution failed: %s", exc)
            provider_id = ""

        if not provider_id:
            return self._handle_comment_judge_failure(
                reason="未找到可用的轻量判定模型提供商",
                now_mono=now_mono,
                fp=fp,
                pub_summary=pub_summary,
            )

        system_prompt, user_prompt = build_comment_gate_prompts(
            snapshot,
            self.config,
            pending_count=pending_count,
            pending_preview=pending_preview,
        )
        try:
            raw_text = await self._invoke_judge_llm(
                provider_id=provider_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            decision = parse_comment_gate_response(
                raw_text,
                provider_used=provider_id,
                snapshot_fingerprint=fp,
                snapshot_summary=pub_summary,
                evaluated_at=now_mono,
            )
        except Exception as exc:
            logger.warning(
                "RoleBrowseGate comment LLM judge failed (%s): %s: %s",
                provider_id,
                type(exc).__name__,
                exc,
            )
            return self._handle_comment_judge_failure(
                reason=f"评论区状态裁判调用或解析失败（{type(exc).__name__}）",
                now_mono=now_mono,
                fp=fp,
                pub_summary=pub_summary,
                provider_used=provider_id,
            )

        self._comment_consecutive_errors = 0
        self._last_comment_decision = decision
        if self.config.cache_ttl_minutes > 0:
            ttl_m = min(int(self.config.cache_ttl_minutes), int(decision.suggested_recheck_minutes))
            self._cached_comment_decision = decision
            self._comment_cache_expires_mono = now_mono + max(60.0, float(ttl_m) * 60.0)
        return decision

    async def evaluate_comment_gate_preview(
        self,
        *,
        user_id: str | None = None,
        pending_count: int = 0,
        pending_preview: str = "",
    ) -> dict[str, Any]:
        """Force a fresh comment-reply gate evaluation for Dashboard preview."""
        decision = await self.evaluate_comment_interaction(
            user_id=user_id,
            pending_count=pending_count,
            pending_preview=pending_preview,
            force_fresh=True,
        )
        return decision.to_dict()

    def status(self) -> dict[str, Any]:
        now_mono = self._clock()
        cache_active = (
            self._cached_decision is not None and now_mono < self._cache_expires_mono
        )
        return {
            "gate_mode": self.config.gate_mode,
            "judge_provider_id": self.config.judge_provider_id,
            "allow_silent_browse": self.config.silent_browse_permitted,
            "browse_only_when_shareable": bool(self.config.browse_only_when_shareable),
            "max_share_count_hint": _resolve_max_share_count_hint(self.config.max_share_count_hint),
            "fail_closed": self.config.fail_closed_when_companion_connected,
            "min_promote_score": self.config.min_promote_score,
            "consecutive_errors": self._consecutive_errors,
            "cache_active": cache_active,
            "cache_remaining_s": (
                round(max(0.0, self._cache_expires_mono - now_mono), 1)
                if cache_active
                else 0.0
            ),
            "last_decision": self._last_decision.to_dict() if self._last_decision else None,
            "last_comment_decision": (
                self._last_comment_decision.to_dict() if self._last_comment_decision else None
            ),
        }


__all__ = [
    "DecisionTier",
    "GateMode",
    "PlatformPreference",
    "RoleBrowseDecision",
    "RoleBrowseGate",
    "RoleCommentDecision",
    "RoleContextSnapshot",
    "RoleGateConfig",
    "VALID_GATE_MODES",
    "VALID_PLATFORM_PREFERENCES",
    "build_comment_gate_prompts",
    "build_role_gate_prompts",
    "parse_comment_gate_response",
    "parse_role_gate_response",
]
