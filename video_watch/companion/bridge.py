"""Zero-invasion bridge to astrbot_plugin_private_companion (+ QQ media & standalone fallback).

Supports multi-platform routing across QQ (`aiocqhttp`), Douyin (`douyin`), and
Bilibili (`bilibili`) paired targets, while preserving exact `companion_v2` digest/
encode and RunResult contracts.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import hashlib
import importlib
import inspect
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from astrbot.api import logger

from ..models import UNLIMITED_CAP, is_unlimited_cap, parse_cap_int
from ..provider_guard import host_chat_providers_ready_async
from .role_gate import RoleContextSnapshot

PRIVATE_COMPANION_STAR_NAME = "astrbot_plugin_private_companion"
PRIVATE_COMPANION_MAIN_MODULE = "data.plugins.astrbot_plugin_private_companion.main"
READONLY_CONTEXT_API_VERSION = "companion.readonly-context.v1"
ROLE_CONTEXT_SNAPSHOT_SCHEMA = "companion.role-context-snapshot.v1"
PROACTIVE_CONTACT_STATUS_SCHEMA = "companion.proactive-contact-status.v1"
CHAT_MODEL_SENTINEL = "__chat__"

_PII_DIGIT_RE = re.compile(r"(?<!\d)\d{6,}(?!\d)")
_PII_UMO_RE = re.compile(
    r"[A-Za-z0-9_-]+:(?:FriendMessage|GroupMessage):[A-Za-z0-9_.:-]+",
    re.IGNORECASE,
)

# Verified PURPOSES from private_companion companion_v2/proactive/configuration.py
VALID_COMPANION_PURPOSES: frozenset[str] = frozenset(
    {
        "affection",
        "care",
        "play",
        "repair",
        "chat",
        "greeting",
        "life",
        "creation",
        "news",
        "followup",
        "invitation",
        "reminder",
        "environment",
        "meal",
        "screen",
    }
)

# Built-in owners protected by OwnerGuard or special `_receipt` logic in private_companion.
RESERVED_COMPANION_OWNERS: frozenset[str] = frozenset(
    {
        "proactive.news",
        "proactive.activity",
        "proactive.growth",
        "proactive.journal",
        "proactive.calendar",
        "proactive.reminiscence",
        "proactive.weather",
        "proactive.weather_change",
        "proactive.official_alert",
        "proactive.balance",
        "web.read",
        "reality.location",
        "agenda",
        "memory",
    }
)

QQ_PLATFORM_NAMES: frozenset[str] = frozenset(
    {"aiocqhttp", "qq_official", "qq_official_webhook", "qq"}
)
DOUYIN_PLATFORM_NAMES: frozenset[str] = frozenset({"douyin", "douyin_dm"})
BILIBILI_PLATFORM_NAMES: frozenset[str] = frozenset({"bilibili", "bilibili_dm", "bili"})

MAX_THOUGHT_SUMMARY_CHARS = 4000
MAX_ROLE_INSTRUCTION_CHARS = 65536
SOURCE_TTL_MINUTES = 10

_PROACTIVE_POLICY_SKIP_TOKENS: tuple[str, ...] = (
    "budget",
    "quiet",
    "denied",
    "disabled",
    "cooldown",
    "preference",
    "no_feasible",
    "skipped",
    "concurrency",
    "lane_full",
    "lane_busy",
    "conversation_active",
    "unanswered_paused",
    "persona_review",
)


def _is_proactive_policy_skip(code: str | None) -> bool:
    """Return True when a companion proactive rejection code represents a policy/lane skip."""
    low = str(code or "").strip().lower()
    return bool(low) and any(token in low for token in _PROACTIVE_POLICY_SKIP_TOKENS)


def redact_identifier(raw: str | None) -> str:
    """Mask sensitive user IDs or UMO session tails for safe logs and status reports."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if ":" in text:
        prefix, tail = text.rsplit(":", 1)
        return f"{prefix}:{redact_identifier(tail)}"
    if len(text) <= 4:
        return "***"
    return f"{text[:2]}***{text[-2:]}"


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_utc_datetime(raw: Any) -> datetime | None:
    """Parse an ISO-8601 datetime string (including 'Z' or +/-HH:MM offsets) or datetime into UTC."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return _ensure_utc(raw)
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return _ensure_utc(datetime.fromisoformat(text))
    except ValueError:
        return None


def _companion_encode(payload: Any) -> str:
    """Fallback encoder identical to companion_v2.execution.models.encode."""
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _companion_digest(value: Any) -> str:
    """Fallback digest identical to companion_v2.execution.models.digest (JSON-wrapped)."""
    return hashlib.sha256(_companion_encode(value).encode("utf-8")).hexdigest()


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_platform_filter(platform_filter: str | None) -> str | None:
    if not platform_filter:
        return None
    cleaned = str(platform_filter).strip().lower()
    if not cleaned or cleaned == "all":
        return None
    if cleaned in QQ_PLATFORM_NAMES:
        return "aiocqhttp"
    if cleaned in DOUYIN_PLATFORM_NAMES:
        return "douyin"
    if cleaned in BILIBILI_PLATFORM_NAMES:
        return "bilibili"
    return cleaned


DEFAULT_MIN_PROMOTE_SCORE = 6.5


def should_promote_to_companion_life(
    digest: Any,
    *,
    shared: bool = False,
    min_score: float = DEFAULT_MIN_PROMOTE_SCORE,
    soft_score_gate: bool = False,
    hysteresis_ratio: float = 0.2,
) -> tuple[bool, str]:
    """Promotion Gate deciding whether a watched video qualifies for W2/W3 companion write-back.

    Deterministic failures (`is_pure_ad`, `not cacheable`, `confidence=='low'`) are ALWAYS hard-rejected.
    - When `soft_score_gate=False` (default): unshared videos with `self_score < min_score` are rejected.
    - When `soft_score_gate=True`: scores `< max(1.0, min_score * hysteresis_ratio)` are hard-rejected,
      while intermediate scores below `min_score` are soft-promoted with reduced W2 importance.
    """
    if digest is None:
        return False, "missing_digest"
    if bool(getattr(digest, "is_pure_ad", False)):
        return False, "pure_ad"
    if not bool(getattr(digest, "cacheable", True)):
        return False, "not_cacheable"
    confidence = str(getattr(digest, "confidence", "") or "").strip().lower()
    if confidence == "low":
        return False, "low_confidence"
    raw_score = getattr(digest, "self_score", None)
    if not shared and raw_score is not None and not isinstance(raw_score, bool):
        try:
            score_val = float(raw_score)
            threshold = float(min_score)
            if score_val == score_val and score_val < threshold:
                if not soft_score_gate:
                    return False, f"score_below_threshold({score_val:.1f}<{threshold:.1f})"
                ratio = max(0.0, min(1.0, float(hysteresis_ratio)))
                hard_floor = max(1.0, threshold * ratio)
                if score_val < hard_floor:
                    return False, f"score_below_hard_floor({score_val:.1f}<{hard_floor:.1f})"
                return True, f"soft_promoted_below_threshold({score_val:.1f}<{threshold:.1f})"
        except (TypeError, ValueError):
            pass
    return True, "ok"


def _digest_platform(digest: Any) -> str:
    raw = str(getattr(digest, "platform", "") or "douyin").strip().lower()
    return "bilibili" if raw in BILIBILI_PLATFORM_NAMES else "douyin"


# ---------------------------------------------------------------------------
# Issue #23: third-party watch-record boundary (W2 / W3 never carry plot summaries)
# ---------------------------------------------------------------------------

WATCH_BOUNDARY_MARKER_W3 = "[第三方视频观看记录，非亲身经历]"
WATCH_BOUNDARY_MARKER_W2 = "[第三方视频观看记录，非角色亲身经历]"
WATCH_EXPERIENCE_BOUNDARY = "third_party_video_not_self_experience"
OWNER_RECOMMENDED_SOURCES: frozenset[str] = frozenset({"watchlist", "comment_context:owner"})
MAX_W3_CHECKPOINT_CHARS = 400


def is_owner_recommended_source(source_tag: str | None) -> bool:
    """Whether a watch source tag denotes an owner (主人) recommended video (Issue #21)."""
    return str(source_tag or "").strip().lower() in OWNER_RECOMMENDED_SOURCES


def watch_source_label(source_tag: str | None, *, owner_recommended: bool = False) -> str:
    """Human-readable Chinese source label for a watch record (no IDs, no plot details)."""
    tag = str(source_tag or "").strip().lower()
    if tag == "watchlist":
        return "主人推荐（待看清单）"
    if tag.startswith("comment_context"):
        if tag == "comment_context:owner" or owner_recommended:
            return "主人推荐（评论区@）"
        return "评论区@互动"
    if owner_recommended:
        return "主人推荐"
    if tag == "reactive":
        return "对方分享的视频"
    if tag == "bili_fav":
        return "收藏夹"
    return "自己刷到"


def build_watch_w3_checkpoint(
    *,
    platform_cn: str,
    headline: str,
    author: str = "",
    source_label: str = "",
    tags: list[str] | tuple[str, ...] = (),
    canonical_url: str = "",
    max_chars: int = MAX_W3_CHECKPOINT_CHARS,
) -> str:
    """Build the W3 RoleActivity checkpoint with ONLY objective metadata (Issue #23).

    Never includes the video's plot summary / storyline / taste narrative.
    """
    parts: list[str] = [f"平台：{platform_cn}", f"标题：《{headline}》"]
    if author:
        parts.append(f"作者：{author}")
    if source_label:
        parts.append(f"来源：{source_label}")
    clean_tags = [str(t).strip() for t in tags if str(t or "").strip()][:5]
    if clean_tags:
        parts.append("标签：" + "、".join(clean_tags))
    if canonical_url:
        parts.append(f"链接：{canonical_url}")
    text = f"{WATCH_BOUNDARY_MARKER_W3} " + "；".join(parts)
    return text[: max(60, int(max_chars))]


def build_watch_w2_content(
    *,
    description: str,
    platform_cn: str,
    headline: str,
    author: str = "",
    source_label: str = "",
    taste_reason: str = "",
    max_chars: int = 1000,
) -> str:
    """Build W2 memory content prefixed by an explicit third-party boundary (Issue #23).

    Carries only platform / title / author / source plus an optional short viewer-side
    impression; NEVER the third-party plot summary.
    """
    detail: list[str] = [f"平台：{platform_cn}", f"标题：《{headline}》"]
    if author:
        detail.append(f"作者：{author}")
    if source_label:
        detail.append(f"来源：{source_label}")
    if taste_reason:
        detail.append(f"观感：{taste_reason[:80]}")
    text = f"{WATCH_BOUNDARY_MARKER_W2} {description}。" + "；".join(detail)
    return text[: max(80, int(max_chars))]


def _digest_media_id(digest: Any) -> str:
    return str(getattr(digest, "media_id", "") or getattr(digest, "aweme_id", "") or "").strip()


def _digest_canonical_url(digest: Any) -> str:
    explicit = str(getattr(digest, "share_url", "") or "").strip()
    if explicit:
        return explicit
    platform = _digest_platform(digest)
    media_id = _digest_media_id(digest)
    media_type = str(getattr(digest, "media_type", "video") or "video")
    if platform == "bilibili":
        if media_type == "note" or media_id.isdigit():
            return f"https://www.bilibili.com/opus/{media_id}" if media_type == "note" else f"https://www.bilibili.com/video/av{media_id}"
        return f"https://www.bilibili.com/video/{media_id}"
    return f"https://www.douyin.com/{'note' if media_type == 'note' else 'video'}/{media_id}"


def _platform_cn_name(platform: str) -> str:
    return "B站" if platform == "bilibili" else "抖音"


def _extract_outcome_error(outcome: Any) -> str:
    failure = getattr(outcome, "failure", None)
    if failure is not None:
        code = getattr(failure, "code", None)
        reason = getattr(failure, "reason", None) or getattr(failure, "message", None)
        if code and reason:
            return f"{code}: {reason}"
        if code:
            return str(code)
        if reason:
            return str(reason)
    return str(outcome or "unknown_failure")


def _extract_task_id(outcome: Any) -> str:
    value = getattr(outcome, "value", None)
    task = getattr(value, "task", None) if value is not None else None
    if task is not None:
        tid = getattr(task, "task_id", None)
        if tid:
            return str(tid)
        spec = getattr(task, "spec", None)
        if spec is not None and getattr(spec, "task_id", None):
            return str(spec.task_id)
    if isinstance(value, Mapping) and value.get("task_id"):
        return str(value["task_id"])
    return ""


def _extract_field(obj: Any, *names: str) -> Any:
    """Extract the first non-blank field from a Mapping, sqlite3.Row (.keys()), or object."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                val = obj[name]
                if val is not None and (not isinstance(val, str) or val.strip()):
                    return val
        return None
    keys_fn = getattr(obj, "keys", None)
    if callable(keys_fn):
        try:
            keys = set(keys_fn())
        except Exception:
            keys = set()
        for name in names:
            if name in keys:
                try:
                    val = obj[name]
                except Exception:
                    val = None
                if val is not None and (not isinstance(val, str) or val.strip()):
                    return val
    for name in names:
        val = getattr(obj, name, None)
        if val is not None and (not isinstance(val, str) or val.strip()):
            return val
    return None


@dataclass(slots=True)
class CompanionBridgeConfig:
    """Configuration subset governing private_companion integration and standalone fallback."""

    prefer_private_companion: bool = True
    source_owner: str = "video.watch"
    contact_purpose: str = "chat"
    target_user_ids: list[str] = field(default_factory=list)
    standalone_fallback_umos: list[str] = field(default_factory=list)
    vision_provider_id: str = ""
    share_copy_provider_id: str = ""
    min_promote_score: float = DEFAULT_MIN_PROMOTE_SCORE
    promote_score_soft_mode: bool = False

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> CompanionBridgeConfig:
        cfg = config if isinstance(config, Mapping) else {}
        comp = cfg.get("companion") if isinstance(cfg.get("companion"), Mapping) else {}
        pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        und = cfg.get("understanding") if isinstance(cfg.get("understanding"), Mapping) else {}
        rg = cfg.get("role_gate") if isinstance(cfg.get("role_gate"), Mapping) else {}

        owner = str(comp.get("source_owner") or "video.watch").strip()
        if not owner or owner in RESERVED_COMPANION_OWNERS:
            logger.warning(
                "Invalid or reserved companion.source_owner=%r; falling back to 'video.watch'",
                owner,
            )
            owner = "video.watch"

        purpose = str(comp.get("contact_purpose") or "chat").strip().lower()
        if purpose not in VALID_COMPANION_PURPOSES:
            logger.warning(
                "Unsupported companion.contact_purpose=%r; falling back to 'chat'",
                purpose,
            )
            purpose = "chat"

        raw_targets = comp.get("target_user_ids") or []
        target_ids = [
            str(item).strip()
            for item in (raw_targets if isinstance(raw_targets, (list, tuple, set)) else [])
            if str(item).strip()
        ]

        raw_umos = pro.get("standalone_fallback_umos") or []
        fallback_umos = [
            str(item).strip()
            for item in (raw_umos if isinstance(raw_umos, (list, tuple, set)) else [])
            if str(item).strip()
        ]

        prefer_raw = comp.get("prefer_private_companion", True)
        prefer = (
            prefer_raw
            if isinstance(prefer_raw, bool)
            else str(prefer_raw).lower() in ("1", "true", "yes", "on")
        )

        raw_min_score = rg.get("min_promote_score", DEFAULT_MIN_PROMOTE_SCORE)
        min_promote = DEFAULT_MIN_PROMOTE_SCORE
        if raw_min_score is not None and not isinstance(raw_min_score, bool):
            try:
                parsed_score = float(raw_min_score)
                if parsed_score == parsed_score:
                    min_promote = max(1.0, min(10.0, parsed_score))
            except (TypeError, ValueError):
                min_promote = DEFAULT_MIN_PROMOTE_SCORE

        soft_raw = rg.get("promote_score_soft_mode", False)
        soft_mode = (
            soft_raw
            if isinstance(soft_raw, bool)
            else str(soft_raw).strip().lower() in ("1", "true", "yes", "on")
        )

        return cls(
            prefer_private_companion=prefer,
            source_owner=owner,
            contact_purpose=purpose,
            target_user_ids=target_ids,
            standalone_fallback_umos=fallback_umos,
            vision_provider_id=str(und.get("vision_provider_id") or "").strip(),
            share_copy_provider_id=str(pro.get("share_copy_provider_id") or "").strip(),
            min_promote_score=min_promote,
            promote_score_soft_mode=soft_mode,
        )


@dataclass(slots=True)
class ShareTargetOutcome:
    """Outcome of attempting to share a video digest or media to one target."""

    target_redacted: str
    channel: str
    accepted: bool
    skipped: bool = False
    reason: str = ""
    source_id: str = ""
    opportunity_id: str = ""
    task_id: str = ""
    contact_id: str = ""
    target_user_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        # Never expose raw target_user_id in serialized diagnostics/API payloads
        data = asdict(self)
        data.pop("target_user_id", None)
        return data


@dataclass(slots=True)
class DeliveryWaitResult:
    """Result of waiting for private_companion async delivery confirmation."""

    status: Literal["delivered", "skipped", "failed", "timeout", "unavailable"]
    delivered: bool
    contact_id: str = ""
    reason: str = ""
    delivery_state: str = ""
    judge_decision: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ShareOutcome:
    """Aggregate result of submitting a proactive share across all resolved targets."""

    accepted: bool
    channel: str = "none"
    reason: str = ""
    delivered_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    outcomes: list[ShareTargetOutcome] = field(default_factory=list)
    cooldown_signal: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "channel": self.channel,
            "reason": self.reason,
            "delivered_count": self.delivered_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "outcomes": [item.to_dict() for item in self.outcomes],
        }


@dataclass(slots=True)
class _CompanionV2Types:
    """Dynamically imported private_companion dataclasses and execution helpers."""

    SourceRef: Any
    VersionRef: Any
    SourceRecord: Any
    GovernanceState: Any
    Opportunity: Any
    EvidenceSnapshot: Any
    Thought: Any
    ThoughtKind: Any
    ContactIntent: Any
    encode: Any = _companion_encode
    digest: Any = _companion_digest


class VideoExtensionAPI:
    """Sync extension API exposed on the plugin instance for companion/monitoring inspection."""

    def __init__(self, plugin_version: str, bridge: CompanionBridge) -> None:
        self.plugin_version = plugin_version
        self._bridge = bridge

    def companion_v2_status(self) -> dict[str, Any]:
        """Return a non-blocking snapshot of plugin & companion bridge state."""
        return {
            "schema": "video.watch.status.v1",
            "plugin": "astrbot_plugin_video_watch",
            "version": self.plugin_version,
            "bridge": self._bridge.status(),
        }


# Backward-compatible alias
DouyinExtensionAPI = VideoExtensionAPI


def build_share_payload_and_summary(
    digest: Any,
    *,
    reason: str = "",
    include_url: bool = True,
    extra_context_note: str = "",
    max_summary_chars: int = MAX_THOUGHT_SUMMARY_CHARS,
) -> tuple[dict[str, Any], str]:
    """Build the structured SourceRecord payload dict and grounded Thought summary text."""
    platform = _digest_platform(digest)
    platform_cn = _platform_cn_name(platform)
    media_id = _digest_media_id(digest)
    media_type = str(getattr(digest, "media_type", "video") or "video")
    if platform == "bilibili":
        kind_label = "B站图文动态" if media_type == "note" else "B站视频"
    else:
        kind_label = "抖音图文" if media_type == "note" else "抖音视频"
    canonical_url = _digest_canonical_url(digest)

    author_name = str(getattr(digest, "author_name", "") or "")
    title_or_desc = str(getattr(digest, "title_or_desc", "") or "")
    summary_body = str(getattr(digest, "summary", "") or "")
    duration_s = float(getattr(digest, "duration_s", 0.0) or 0.0)
    visual_highlights = list(getattr(digest, "visual_highlights", ()) or ())
    spoken_points = list(getattr(digest, "spoken_points", ()) or ())
    mood_and_bgm = str(getattr(digest, "mood_and_bgm", "") or "")
    notable_comments = list(getattr(digest, "notable_comments", ()) or ())
    tags = list(getattr(digest, "tags", ()) or ())
    confidence = str(getattr(digest, "confidence", "") or "")
    mode_used = str(getattr(digest, "mode_used", "") or "")
    analysis_depth = str(getattr(digest, "analysis_depth", "standard") or "standard")

    payload: dict[str, Any] = {
        "event": "video_watch_share_candidate",
        "platform": platform,
        "media_id": media_id,
        "media_key": f"{platform}:{media_id}",
        "aweme_id": media_id if platform == "douyin" else "",
        "media_type": media_type,
        "author": author_name,
        "title_or_desc": title_or_desc,
        "share_url": canonical_url,
        "include_url": bool(include_url),
        "duration_s": round(duration_s, 1),
        "summary": summary_body,
        "visual_highlights": visual_highlights[:6],
        "spoken_points": spoken_points[:6],
        "mood_and_bgm": mood_and_bgm,
        "notable_comments": notable_comments[:5],
        "tags": tags[:8],
        "confidence": confidence,
        "mode_used": mode_used,
        "analysis_depth": analysis_depth,
        "share_reason": reason.strip(),
        "extra_context_note": extra_context_note.strip(),
    }

    lines: list[str] = [
        f"你刚刚在{platform_cn}刷到一条觉得挺有意思的{kind_label}，以下是已经真实看过的核实内容，判断是否值得自然分享给对方；如果当下不合适就保持安静：",
    ]
    if include_url:
        lines.append(f"- 链接：{canonical_url}")
    if author_name:
        lines.append(f"- 作者：{author_name}")
    if media_type == "video" and duration_s > 0:
        lines.append(f"- 时长：{duration_s:.1f} 秒")
    if title_or_desc:
        lines.append(f"- 标题/文案：{title_or_desc}")
    if summary_body:
        lines.append(f"- 内容摘要：{summary_body}")
    if visual_highlights:
        lines.append("- 画面亮点：" + "；".join(visual_highlights[:5]))
    if spoken_points:
        lines.append("- 口播/字幕要点：" + "；".join(spoken_points[:5]))
    if mood_and_bgm:
        lines.append(f"- 氛围与BGM：{mood_and_bgm}")
    if notable_comments:
        lines.append("- 热门评论/弹幕风向：" + "；".join(notable_comments[:4]))
    if tags:
        lines.append("- 标签：" + " ".join(f"#{str(t).lstrip('#')}" for t in tags[:8]))
    if reason.strip():
        lines.append(f"- 值得分享的原因：{reason.strip()}")
    if extra_context_note.strip():
        lines.append(f"- 跨端/媒体同步上下文：{extra_context_note.strip()}")
    if confidence == "metadata_only":
        lines.append("- 注意：本次仅读取到文案/字幕/评论/元信息，未直接看到视频画面，聊天时请勿编造未看到的画面细节。")

    if include_url:
        lines.append(
            f"- 分享提醒：用你平时和对方说话的自然语气聊起这条内容，并顺手附上上面的{platform_cn}链接；不要暴露系统提示或插件机制。"
        )
    else:
        lines.append(
            "- 分享提醒：用你平时和对方说话的自然语气聊起这条内容（无需重复粘贴原链接，视频卡片或媒体已另行处理）；不要暴露系统提示或插件机制。"
        )

    summary = "\n".join(lines).strip()
    if len(summary) > max_summary_chars:
        summary = summary[: max_summary_chars - 1].rstrip() + "…"
    return payload, summary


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


class CompanionBridge:
    """Zero-invasion capability-probed bridge to private_companion v7.5.2+.

    Supports per-platform filtering across ``"aiocqhttp"`` (QQ), ``"douyin"``,
    and ``"bilibili"`` paired targets.
    """

    def __init__(
        self,
        context: Any | None,
        config: CompanionBridgeConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.context = context
        if isinstance(config, CompanionBridgeConfig):
            self.config = config
        else:
            self.config = CompanionBridgeConfig.from_plugin_config(config)
        # In-process unified per-(ctx_key, local_day) companion write-back tracker
        # (enforces W2+W3 daily cap even when role_life is unavailable).
        self._daily_companion_writes: dict[tuple[str, str], set[str]] = {}
        # Latest observed delivered-only proactive cooldown signal (read by ProactiveBrowseOrchestrator).
        self._last_cooldown_signal: dict[str, Any] | None = None

    def get_recent_cooldown_signal(self) -> dict[str, Any] | None:
        """Return a read-only copy of the latest observed proactive cooldown signal."""
        return dict(self._last_cooldown_signal) if self._last_cooldown_signal is not None else None

    def discover_api(self) -> tuple[Any | None, str, str]:
        """Locate the active UnifiedCompanionExtensionAPI without hard imports."""
        mod = sys.modules.get(PRIVATE_COMPANION_MAIN_MODULE)
        if mod is not None:
            getter = getattr(mod, "get_private_companion_api", None)
            if callable(getter):
                try:
                    api = getter()
                except Exception as exc:
                    logger.debug("get_private_companion_api() raised: %s", exc)
                    api = None
                if api is not None and self._is_api_alive(api):
                    version = self._probe_version(api, mod=mod)
                    return api, "sys_modules", version

        ctx = self.context
        get_star = getattr(ctx, "get_registered_star", None) if ctx is not None else None
        if callable(get_star):
            try:
                star_meta = get_star(PRIVATE_COMPANION_STAR_NAME)
            except Exception as exc:
                logger.debug("context.get_registered_star() raised: %s", exc)
                star_meta = None
            if star_meta is not None:
                star_inst = getattr(star_meta, "star_cls", None)
                api = getattr(star_inst, "extension_api", None)
                if api is not None and self._is_api_alive(api):
                    version = self._probe_version(api, star_meta=star_meta)
                    return api, "star_registry", version

        return None, "none", ""

    @staticmethod
    def _is_api_alive(api: Any) -> bool:
        controller = getattr(api, "controller", None)
        if controller is not None and getattr(controller, "_terminated", False):
            return False
        return True

    @staticmethod
    def _probe_version(api: Any, *, mod: Any = None, star_meta: Any = None) -> str:
        for candidate in (
            getattr(api, "version", None),
            getattr(mod, "PLUGIN_VERSION", None) if mod is not None else None,
            getattr(star_meta, "version", None) if star_meta is not None else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return "unknown"

    @staticmethod
    def _v2_module_prefixes(api: Any) -> list[str]:
        prefixes: list[str] = ["companion_v2"]
        api_mod = getattr(type(api), "__module__", "") or ""
        if ".astrbot_host." in api_mod:
            pkg_root = api_mod.split(".astrbot_host.", 1)[0]
            prefixes.append(f"{pkg_root}.companion_v2")
        if PRIVATE_COMPANION_STAR_NAME in sys.modules:
            prefixes.append(f"{PRIVATE_COMPANION_STAR_NAME}.companion_v2")
        prefixes.append(f"data.plugins.{PRIVATE_COMPANION_STAR_NAME}.companion_v2")
        deduped: list[str] = []
        seen: set[str] = set()
        for prefix in prefixes:
            if prefix and prefix not in seen:
                seen.add(prefix)
                deduped.append(prefix)
        return deduped

    @classmethod
    def _import_v2_module(cls, api: Any, suffix: str) -> Any | None:
        clean = str(suffix or "").lstrip(".")
        if not clean:
            return None
        for prefix in cls._v2_module_prefixes(api):
            try:
                return importlib.import_module(f"{prefix}.{clean}")
            except ImportError:
                continue
        return None

    @classmethod
    def _load_v2_types(cls, api: Any) -> _CompanionV2Types | None:
        """Dynamically resolve companion_v2 dataclasses from the live module tree."""
        for prefix in cls._v2_module_prefixes(api):
            try:
                refs_mod = importlib.import_module(f"{prefix}.foundation.refs")
                sources_mod = importlib.import_module(f"{prefix}.sources.models")
                proactive_mod = importlib.import_module(f"{prefix}.proactive.models")
                contact_mod = importlib.import_module(f"{prefix}.proactive.contact_models")
                encode_fn = _companion_encode
                digest_fn = _companion_digest
                try:
                    exec_mod = importlib.import_module(f"{prefix}.execution.models")
                    encode_fn = getattr(exec_mod, "encode", _companion_encode)
                    digest_fn = getattr(exec_mod, "digest", _companion_digest)
                except ImportError:
                    pass
                return _CompanionV2Types(
                    SourceRef=getattr(refs_mod, "SourceRef"),
                    VersionRef=getattr(refs_mod, "VersionRef"),
                    SourceRecord=getattr(sources_mod, "SourceRecord"),
                    GovernanceState=getattr(sources_mod, "GovernanceState"),
                    Opportunity=getattr(proactive_mod, "Opportunity"),
                    EvidenceSnapshot=getattr(proactive_mod, "EvidenceSnapshot"),
                    Thought=getattr(proactive_mod, "Thought"),
                    ThoughtKind=getattr(proactive_mod, "ThoughtKind"),
                    ContactIntent=getattr(contact_mod, "ContactIntent"),
                    encode=encode_fn,
                    digest=digest_fn,
                )
            except (ImportError, AttributeError):
                continue
        return None

    @staticmethod
    def _is_reality_active(api: Any) -> bool:
        controller = getattr(api, "controller", None)
        registry = getattr(controller, "native_extensions", None) if controller is not None else None
        active_service = getattr(registry, "active_service", None) if registry is not None else None
        if callable(active_service):
            try:
                return active_service("reality") is not None
            except Exception:
                return False
        return False

    @staticmethod
    def _discover_pairing_targets(api: Any) -> list[str]:
        fn = getattr(api, "mobile_pairing_candidates", None)
        if not callable(fn):
            return []
        try:
            raw = fn()
        except Exception as exc:
            logger.debug("mobile_pairing_candidates() raised: %s", exc)
            return []
        if not raw:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for uid in raw:
            cleaned = str(uid).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return out

    @staticmethod
    def _discover_core_pairing_targets(api: Any) -> set[str]:
        """Read-only lookup of `AuthorizationTier.CORE` pairing targets when exposed by PC."""
        fn = getattr(api, "mobile_core_pairing_candidates", None)
        if not callable(fn):
            return set()
        try:
            raw = fn()
        except Exception as exc:
            logger.debug("mobile_core_pairing_candidates() raised: %s", exc)
            return set()
        if not raw:
            return set()
        return {str(uid).strip() for uid in raw if str(uid).strip()}

    @classmethod
    def _is_target_proactive_authorized(
        cls,
        application: Any,
        target_ctx: Any,
        at: datetime | None = None,
    ) -> bool:
        """Read-only check whether a companion target permits `proactive.contact`.

        - Hard boundary: non-private scopes (e.g. group / guild / channel chats) are never authorized.
        - Uses `application.proactive.proactive_denied` when available (`not denied`).
        - Fail-open (`True`) for older `private_companion` versions or minimal mocks lacking it.
        - On unexpected exception, returns `False` to skip that single target without affecting others.
        """
        scope = getattr(target_ctx, "scope", None)
        kind = getattr(scope, "kind", None)
        if kind is not None:
            kind_val = str(getattr(kind, "value", kind) or "").strip().lower()
            if kind_val and kind_val != "private":
                return False
        proactive = getattr(application, "proactive", None) if application is not None else None
        denied_fn = getattr(proactive, "proactive_denied", None) if proactive is not None else None
        if not callable(denied_fn):
            return True
        eff_at = at if at is not None else cls._resolve_timestamp(application, None)
        try:
            return not cls._check_proactive_denied(application, target_ctx, eff_at)
        except Exception as exc:
            logger.debug("_is_target_proactive_authorized raised (skipping target): %s", exc)
            return False

    def _discover_authorized_pairing_targets(
        self,
        api: Any,
        *,
        prefer_platform: str | None = None,
        now: datetime | None = None,
    ) -> tuple[list[str], list[str]]:
        """Partition discovered pairing targets into `(authorized_ids, denied_ids)`.

        Ordering among authorized targets:
        1. `AuthorizationTier.CORE` targets (`mobile_core_pairing_candidates`) first;
        2. Targets matching `prefer_platform` (when supplied) next;
        3. Deterministic original order.
        Minimal stubs without `mobile_target_context` retain all candidates as authorized.
        """
        raw_candidates = self._discover_pairing_targets(api)
        core_set = self._discover_core_pairing_targets(api)
        all_candidates = list(raw_candidates)
        seen = set(all_candidates)
        for cuid in sorted(core_set):
            if cuid not in seen:
                seen.add(cuid)
                all_candidates.append(cuid)
        if not all_candidates:
            return [], []

        resolve_ctx = getattr(api, "mobile_target_context", None)
        if not callable(resolve_ctx):
            ordered = sorted(
                enumerate(all_candidates),
                key=lambda pair: (0 if pair[1] in core_set else 1, pair[0]),
            )
            return [uid for _idx, uid in ordered], []

        auth_rows: list[tuple[int, int, int, str]] = []
        denied_ids: list[str] = []
        for idx, uid in enumerate(all_candidates):
            try:
                triple = resolve_ctx(uid)
            except Exception as exc:
                logger.debug(
                    "mobile_target_context(%s) raised during auth discovery: %s",
                    redact_identifier(uid),
                    exc,
                )
                continue
            if not (isinstance(triple, tuple) and len(triple) == 3):
                continue
            _session, application, target_ctx = triple
            if application is None or target_ctx is None:
                continue
            at = self._resolve_timestamp(application, now)
            if self._is_target_proactive_authorized(application, target_ctx, at):
                core_rank = 0 if uid in core_set else 1
                plat_rank = (
                    0
                    if (prefer_platform and self._matches_platform_filter(target_ctx, prefer_platform))
                    else 1
                )
                auth_rows.append((core_rank, plat_rank, idx, uid))
            else:
                denied_ids.append(uid)

        auth_rows.sort(key=lambda row: (row[0], row[1], row[2]))
        return [row[3] for row in auth_rows], denied_ids

    @staticmethod
    def _has_proactive_contract(application: Any) -> bool:
        proactive = getattr(application, "proactive", None)
        if proactive is None:
            return False
        sources = getattr(proactive, "sources", None)
        return (
            callable(getattr(proactive, "proactive_denied", None))
            and callable(getattr(proactive, "contact", None))
            and sources is not None
            and callable(getattr(sources, "publish", None))
        )

    def _resolve_target_platform_kind(self, target_ctx: Any) -> str:
        """Resolve canonical platform type ('aiocqhttp' | 'douyin' | 'bilibili' | ...)."""
        scope = getattr(target_ctx, "scope", None)
        scope_platform = str(getattr(scope, "platform", "") or "").strip()

        # 1. Exact AstrBot PlatformManager lookup by platform instance ID
        ctx = self.context
        get_inst = getattr(ctx, "get_platform_inst", None) if ctx is not None else None
        if scope_platform and callable(get_inst):
            try:
                inst = get_inst(scope_platform)
                meta = inst.meta() if inst is not None and callable(getattr(inst, "meta", None)) else None
                pname = str(getattr(meta, "name", "") or "").strip().lower()
                if pname in QQ_PLATFORM_NAMES:
                    return "aiocqhttp"
                if pname in DOUYIN_PLATFORM_NAMES:
                    return "douyin"
                if pname in BILIBILI_PLATFORM_NAMES:
                    return "bilibili"
                if pname:
                    return pname
            except Exception:
                pass

        # 2. Direct explicit platform_name attribute on target_ctx/scope
        for obj in (target_ctx, scope):
            explicit = str(getattr(obj, "platform_name", "") or "").strip().lower()
            if explicit in QQ_PLATFORM_NAMES:
                return "aiocqhttp"
            if explicit in DOUYIN_PLATFORM_NAMES:
                return "douyin"
            if explicit in BILIBILI_PLATFORM_NAMES:
                return "bilibili"
            if explicit:
                return explicit

        # 3. Subject ID prefix (onebot-user:*, qq-official-user:*, douyin-user:*, bilibili-user:*)
        subject_candidates: list[str] = []
        actor = getattr(target_ctx, "actor", None)
        subj = getattr(actor, "subject", None) if actor is not None else None
        if subj is not None:
            sid = str(getattr(subj, "subject_id", "") or "")
            if sid:
                subject_candidates.append(sid)
        audience = getattr(target_ctx, "audience", None)
        recipients = getattr(audience, "recipients", ()) if audience is not None else ()
        for rec in recipients or ():
            if isinstance(rec, str):
                subject_candidates.append(rec)
            else:
                sid = str(getattr(rec, "subject_id", "") or "")
                if sid:
                    subject_candidates.append(sid)

        for sid in subject_candidates:
            lower = sid.lower()
            if lower.startswith(("bilibili-user:", "bilibili:")):
                return "bilibili"
            if lower.startswith(("douyin-user:", "douyin:")):
                return "douyin"
            if lower.startswith(("onebot-user:", "qq-official-user:", "qq:")):
                return "aiocqhttp"

        # 4. Scope platform string fallback
        sp_lower = scope_platform.lower()
        if sp_lower in QQ_PLATFORM_NAMES or sp_lower.startswith("qq"):
            return "aiocqhttp"
        if sp_lower in DOUYIN_PLATFORM_NAMES or sp_lower.startswith("douyin"):
            return "douyin"
        if sp_lower in BILIBILI_PLATFORM_NAMES or sp_lower.startswith("bili"):
            return "bilibili"
        return sp_lower

    def _matches_platform_filter(
        self,
        target_ctx: Any,
        platform_filter: str | None,
    ) -> bool:
        norm = _normalize_platform_filter(platform_filter)
        if norm is None:
            return True
        kind = self._resolve_target_platform_kind(target_ctx)
        if not kind:
            return False
        if norm == "aiocqhttp":
            return kind in QQ_PLATFORM_NAMES
        if norm == "douyin":
            return kind in DOUYIN_PLATFORM_NAMES
        if norm == "bilibili":
            return kind in BILIBILI_PLATFORM_NAMES
        return kind == norm

    def _matches_umo_platform_filter(self, umo: str, platform_filter: str | None) -> bool:
        norm = _normalize_platform_filter(platform_filter)
        if norm is None:
            return True
        platform_id = str(umo).split(":", 1)[0].strip()
        if not platform_id:
            return False

        ctx = self.context
        get_inst = getattr(ctx, "get_platform_inst", None) if ctx is not None else None
        if callable(get_inst):
            try:
                inst = get_inst(platform_id)
                meta = inst.meta() if inst is not None and callable(getattr(inst, "meta", None)) else None
                pname = str(getattr(meta, "name", "") or "").strip().lower()
                if pname:
                    if norm == "aiocqhttp":
                        return pname in QQ_PLATFORM_NAMES
                    if norm == "douyin":
                        return pname in DOUYIN_PLATFORM_NAMES
                    if norm == "bilibili":
                        return pname in BILIBILI_PLATFORM_NAMES
                    return pname == norm
            except Exception:
                pass

        pid_l = platform_id.lower()
        if norm == "douyin":
            return pid_l in DOUYIN_PLATFORM_NAMES or pid_l.startswith("douyin")
        if norm == "bilibili":
            return pid_l in BILIBILI_PLATFORM_NAMES or pid_l.startswith("bili")
        if norm == "aiocqhttp":
            return not (
                pid_l in DOUYIN_PLATFORM_NAMES
                or pid_l.startswith("douyin")
                or pid_l in BILIBILI_PLATFORM_NAMES
                or pid_l.startswith("bili")
            )
        return pid_l == norm

    @staticmethod
    def _extract_provider_id(provider: Any) -> str:
        if provider is None:
            return ""
        if isinstance(provider, str):
            return provider.strip()
        meta_fn = getattr(provider, "meta", None)
        if callable(meta_fn):
            try:
                meta = meta_fn()
                pid = getattr(meta, "id", None)
                if pid:
                    return str(pid).strip()
            except Exception:
                pass
        for attr in ("provider_id", "id"):
            val = getattr(provider, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    @staticmethod
    def _build_target_umo(api: Any, target_ctx: Any, fallback_uid: str) -> str:
        """Build a canonical private UMO (`<platform>:FriendMessage:<session_id>`) read-only."""
        scope = getattr(target_ctx, "scope", None)
        platform_id = str(getattr(scope, "platform", "") or "default").strip() or "default"
        account_id = str(getattr(scope, "bot_id", "") or "").strip()
        native_id = str(getattr(scope, "native_scope_id", "") or fallback_uid or "").strip()
        session_native = native_id
        controller = getattr(api, "controller", None)
        topology = getattr(controller, "topology", None) if controller is not None else None
        priv_fn = getattr(topology, "private_session_id", None) if topology is not None else None
        if callable(priv_fn) and platform_id and native_id:
            try:
                resolved_sid = priv_fn(platform_id, account_id, native_id)
                if isinstance(resolved_sid, str) and resolved_sid.strip():
                    session_native = resolved_sid.strip()
            except Exception:
                pass
        if not session_native:
            return ""
        if ":" in session_native:
            return session_native
        return f"{platform_id}:FriendMessage:{session_native}"

    @staticmethod
    def _lookup_cached_display_name(api: Any, target_ctx: Any, fallback_uid: str) -> str:
        """Read-only cached display name lookup (zero network/OneBot calls)."""
        controller = getattr(api, "controller", None)
        if controller is None:
            return ""
        scope = getattr(target_ctx, "scope", None)
        platform_id = str(getattr(scope, "platform", "") or "").strip()
        account_id = str(getattr(scope, "bot_id", "") or "").strip()
        native_id = str(getattr(scope, "native_scope_id", "") or fallback_uid or "").strip()
        if not (platform_id and native_id):
            return ""
        resolver = getattr(controller, "_display_names", None)
        if resolver is None:
            # Try importing display_names helper if module already loaded
            for mod_name, mod in list(sys.modules.items()):
                if mod_name.endswith("astrbot_host.display_names") and callable(
                    getattr(mod, "display_names", None)
                ):
                    try:
                        resolver = mod.display_names(controller)
                    except Exception:
                        resolver = None
                    break
        if resolver is None:
            return ""
        cache = getattr(resolver, "_cache", None)
        if isinstance(cache, Mapping):
            key = (platform_id, account_id, "private", native_id)
            entry = cache.get(key)
            if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[1], str):
                return entry[1].strip()[:60]
            if isinstance(entry, str):
                return entry.strip()[:60]
        return ""

    def _read_profile_fields_sync(
        self,
        api: Any,
        application: Any,
        target_ctx: Any,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Read-only capture of `(role_profile_fields, relationship_profile_fields)`."""
        runtime = getattr(application, "runtime", None)
        if runtime is None:
            return {}, {}
        at = self._resolve_timestamp(application, None)
        role_mod = self._import_v2_module(api, "role_profile.context")
        role_cls = getattr(role_mod, "ConversationRoleProfileContext", None) if role_mod is not None else None
        rel_mod = self._import_v2_module(api, "relationships.profile")
        rel_cls = (
            getattr(rel_mod, "ConversationRelationshipProfileContext", None)
            if rel_mod is not None
            else None
        )

        def _capture() -> tuple[dict[str, str], dict[str, str]]:
            role_fields: dict[str, str] = {}
            rel_fields: dict[str, str] = {}
            if role_cls is not None:
                try:
                    snap = role_cls(runtime).capture(target_ctx, at)
                    fields = snap.get("fields", {}) if isinstance(snap, Mapping) else {}
                    if isinstance(fields, Mapping):
                        for k, v in fields.items():
                            if isinstance(v, str) and v.strip():
                                role_fields[str(k)] = " ".join(v.split()).strip()[:200]
                except Exception:
                    pass
            if rel_cls is not None:
                try:
                    snap = rel_cls(runtime).capture(target_ctx, at)
                    fields = snap.get("fields", {}) if isinstance(snap, Mapping) else {}
                    if isinstance(fields, Mapping):
                        for k, v in fields.items():
                            if isinstance(v, str) and v.strip():
                                rel_fields[str(k)] = " ".join(v.split()).strip()[:300]
                except Exception:
                    pass
            return role_fields, rel_fields

        ro_ctx = getattr(runtime, "read_only_snapshot", None)
        try:
            if callable(ro_ctx):
                with ro_ctx():
                    return _capture()
            return _capture()
        except Exception as exc:
            logger.debug("_read_profile_fields_sync skipped: %s", exc)
            return {}, {}

    def resolve_primary_user_id(self, *, prefer_platform: str = "aiocqhttp") -> str:
        """Return primary paired companion user_id (preferring authorized CORE targets) strictly read-only."""
        api, _source, _version = self.discover_api()
        if api is None:
            return ""
        resolved = self._resolve_primary_target(api, prefer_platform=prefer_platform)
        if resolved is not None:
            return str(resolved[0] or "").strip()
        if self.config.target_user_ids:
            return str(self.config.target_user_ids[0] or "").strip()
        auth_ids, denied_ids = self._discover_authorized_pairing_targets(
            api, prefer_platform=prefer_platform
        )
        if auth_ids:
            return str(auth_ids[0] or "").strip()
        if denied_ids:
            return str(denied_ids[0] or "").strip()
        discovered = self._discover_pairing_targets(api)
        return str(discovered[0] or "").strip() if discovered else ""

    def list_companion_targets_rich(self) -> list[dict[str, Any]]:
        """List paired private_companion targets with rich read-only identity & authorization metadata."""
        api, _source, _version = self.discover_api()
        if api is None:
            return []
        resolve_ctx = getattr(api, "mobile_target_context", None)
        core_set = self._discover_core_pairing_targets(api)
        discovered = self._discover_pairing_targets(api)
        for cuid in sorted(core_set):
            if cuid not in discovered:
                discovered.append(cuid)
        indexed_targets: list[tuple[int, int, int, dict[str, Any]]] = []
        seen: set[str] = set()
        for idx, uid in enumerate(discovered):
            if uid in seen:
                continue
            seen.add(uid)
            pkind = "unknown"
            umo = ""
            display_name = ""
            call_name = ""
            role_name = ""
            role_relation = ""
            persona_id = ""
            is_core = uid in core_set
            proactive_authorized = True
            if callable(resolve_ctx):
                try:
                    triple = resolve_ctx(uid)
                    if isinstance(triple, tuple) and len(triple) == 3:
                        _session, application, target_ctx = triple
                        pkind = self._resolve_target_platform_kind(target_ctx) or "unknown"
                        umo = self._build_target_umo(api, target_ctx, uid)
                        display_name = self._lookup_cached_display_name(api, target_ctx, uid)
                        at = self._resolve_timestamp(application, None)
                        proactive_authorized = self._is_target_proactive_authorized(
                            application, target_ctx, at
                        )
                        role_fields, rel_fields = self._read_profile_fields_sync(
                            api, application, target_ctx
                        )
                        role_name = str(role_fields.get("name") or "").strip()[:48]
                        call_name = str(rel_fields.get("default_nickname") or "").strip()[:48]
                        role_relation = str(rel_fields.get("role_relation") or "").strip()[:80]
                        role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                        raw_pid = str(
                            getattr(getattr(target_ctx, "role_binding", None), "persona_id", "")
                            or getattr(role_obj, "subject_id", "")
                            or ""
                        ).strip()
                        if raw_pid:
                            persona_id = raw_pid[:80]
                except Exception:
                    pass
            platform_label = {
                "aiocqhttp": "QQ",
                "douyin": "抖音",
                "bilibili": "B站",
            }.get(pkind, pkind)
            redacted = redact_identifier(uid)
            name_part = call_name or display_name
            label_bits: list[str] = []
            if name_part:
                label_bits.append(name_part)
            if role_name:
                label_bits.append(f"角色:{role_name}")
            label_bits.append(f"{platform_label} · {redacted}")
            note_bits = [b for b in (role_relation, display_name if display_name != call_name else "") if b]
            if not proactive_authorized:
                note_bits.append("未授权主动联系")
            umo_masked = redact_identifier(umo) if umo else ""
            auth_status = "authorized" if proactive_authorized else "proactive_denied"
            entry: dict[str, Any] = {
                "id": uid,
                "id_masked": redacted,
                "umo": umo,
                "umo_masked": umo_masked,
                "platform": pkind,
                "display_name": display_name,
                "call_name": call_name,
                "role_name": role_name,
                "role_relation": role_relation,
                "persona_id": persona_id,
                "proactive_authorized": proactive_authorized,
                "auth_status": auth_status,
                "is_core": is_core,
                "label": " · ".join(label_bits),
                "note": " / ".join(note_bits)[:120],
            }
            indexed_targets.append(
                (0 if proactive_authorized else 1, 0 if is_core else 1, idx, entry)
            )
        indexed_targets.sort(key=lambda row: (row[0], row[1], row[2]))
        return [row[3] for row in indexed_targets]

    def list_companion_targets(self) -> list[dict[str, Any]]:
        """List discovered private_companion targets (rich superset of `{id, label, platform}`)."""
        return self.list_companion_targets_rich()

    def verify_private_owner_access(
        self,
        *,
        sender_id: str,
        umo: str = "",
        is_private: bool = False,
        is_admin: bool = False,
    ) -> tuple[bool, str]:
        """Fail-closed owner authorization check for private chat proactive/social LLM tools.

        Returns `(allowed, reason_code)`:
        - Hard-rejects any non-private chat (`not is_private` or group/guild/channel UMO).
        - When `private_companion` is connected:
          * If `config.target_user_ids` is configured: allows `CORE` pairing owners OR an
            explicitly configured `sender_id` that passes read-only private proactive authorization.
          * Otherwise: requires `sender_id` to be in `CORE` pairing candidates (or, on legacy PC
            versions lacking `mobile_core_pairing_candidates`, an authorized pairing target).
        - When `private_companion` is absent (standalone mode):
          * If `config.target_user_ids` or `config.standalone_fallback_umos` is configured: requires
            exact match against configured owner ID / private UMO.
          * Otherwise: allows only AstrBot admins (`is_admin=True`); rejects all others.
        """
        non_private_markers = (
            ":groupmessage:",
            ":guildmessage:",
            ":channelmessage:",
            ":group:",
            ":guild:",
            ":channel:",
        )
        norm_umo = str(umo or "").strip()
        umo_lower = norm_umo.lower()
        if not is_private or any(marker in umo_lower for marker in non_private_markers):
            return False, "private_chat_required"

        uid = str(sender_id or "").strip()
        cfg_targets = [
            str(x).strip()
            for x in (self.config.target_user_ids or ())
            if str(x).strip()
        ]

        api, _source, _version = self.discover_api()
        if api is not None:
            if not uid:
                return False, "not_authorized_owner"
            core_set = self._discover_core_pairing_targets(api)
            auth_ids, _denied = self._discover_authorized_pairing_targets(api)

            if cfg_targets:
                if uid in core_set:
                    return True, "companion_core_owner"
                if uid in cfg_targets:
                    resolve_ctx = getattr(api, "mobile_target_context", None)
                    if callable(resolve_ctx):
                        try:
                            triple = resolve_ctx(uid)
                        except Exception as exc:
                            logger.debug(
                                "verify_private_owner_access mobile_target_context(%s) raised: %s",
                                redact_identifier(uid),
                                exc,
                            )
                            return False, "not_authorized_owner"
                        if isinstance(triple, tuple) and len(triple) == 3:
                            _session, application, target_ctx = triple
                            if application is not None and target_ctx is not None:
                                at = self._resolve_timestamp(application, None)
                                if self._is_target_proactive_authorized(application, target_ctx, at):
                                    return True, "explicit_authorized_target"
                                return False, "not_authorized_owner"
                        return (
                            (True, "explicit_authorized_target")
                            if uid in auth_ids
                            else (False, "not_authorized_owner")
                        )
                    return True, "explicit_authorized_target"
                return False, "not_authorized_owner"

            if core_set:
                if uid in core_set:
                    return True, "companion_core_owner"
                return False, "not_authorized_owner"

            if uid in auth_ids:
                return True, "companion_authorized_target"
            return False, "not_authorized_owner"

        # Standalone mode (private_companion absent)
        fallback_umos = [
            str(x).strip()
            for x in (self.config.standalone_fallback_umos or ())
            if str(x).strip()
        ]
        private_fallback_umos = [
            u for u in fallback_umos if not any(m in u.lower() for m in non_private_markers)
        ]
        if cfg_targets or fallback_umos:
            if uid and uid in cfg_targets:
                return True, "standalone_configured_owner"
            if norm_umo and norm_umo in private_fallback_umos:
                return True, "standalone_configured_owner"
            if uid and any(
                u.rsplit(":", 1)[-1].strip() == uid for u in private_fallback_umos
            ):
                return True, "standalone_configured_owner"
            return False, "not_authorized_owner"

        if is_admin:
            return True, "standalone_admin"
        return False, "owner_binding_required"

    def collect_companion_user_identity(
        self,
        *,
        user_id: str = "",
        umo: str = "",
    ) -> dict[str, Any]:
        """Read-only lookup of a bound companion user's relationship profile, live state & recent turns."""
        empty: dict[str, Any] = {
            "matched": False,
            "user_id": "",
            "umo": str(umo or "").strip(),
            "platform": "",
            "call_name": "",
            "display_name": "",
            "role_name": "",
            "role_relation": "",
            "interaction_style": "",
            "recent_turns": [],
            "mood": "",
            "location": "",
            "activity": "",
        }
        api, _source, _version = self.discover_api()
        if api is None:
            return empty

        cleaned_uid = str(user_id or "").strip()
        cleaned_umo = str(umo or "").strip()
        if not cleaned_uid and cleaned_umo:
            cleaned_uid = cleaned_umo.rsplit(":", 1)[-1].strip() if ":" in cleaned_umo else cleaned_umo
        if not cleaned_uid:
            return empty

        resolved = self._resolve_primary_target(api, user_id=cleaned_uid, prefer_platform="")
        if resolved is None:
            return empty

        uid, _session, application, target_ctx = resolved
        pkind = self._resolve_target_platform_kind(target_ctx) or "unknown"
        resolved_umo = cleaned_umo or self._build_target_umo(api, target_ctx, uid)
        display_name = self._lookup_cached_display_name(api, target_ctx, uid)
        runtime = getattr(application, "runtime", None)
        at = self._resolve_timestamp(application, None)

        role_fields, rel_fields = self._read_profile_fields_sync(api, application, target_ctx)
        recent_turns: list[dict[str, str]] = []
        mood = ""
        location = ""
        activity = ""

        def _read_state_and_turns() -> tuple[list[dict[str, str]], str, str, str]:
            turns_out: list[dict[str, str]] = []
            mood_v = ""
            loc_v = ""
            act_v = ""

            role_state_svc = getattr(application, "role_state", None)
            if role_state_svc is not None and callable(getattr(role_state_svc, "read", None)):
                raw_state = None
                try:
                    raw_state = role_state_svc.read(target_ctx, at=at, injection=True)
                except TypeError:
                    try:
                        raw_state = role_state_svc.read(target_ctx, at=at)
                    except Exception:
                        raw_state = None
                except Exception:
                    raw_state = None
                if isinstance(raw_state, Mapping):
                    vals = raw_state.get("values") if isinstance(raw_state.get("values"), Mapping) else {}
                    raw_mood = vals.get("mood")
                    if isinstance(raw_mood, str):
                        mood_v = raw_mood.strip()[:80]
                    elif isinstance(raw_mood, Mapping):
                        mood_v = str(raw_mood.get("description") or "").strip()[:80]
                    loc_v = str(vals.get("location") or "").strip()[:80]
                    lease = raw_state.get("life_lease") or raw_state.get("active_episode")
                    if isinstance(lease, Mapping):
                        act_v = str(lease.get("activity") or "").strip()[:80]

            proactive_svc = getattr(application, "proactive", None)
            bg_hist = getattr(application, "background_history", None) or getattr(
                proactive_svc, "history", None
            )
            conv_hist = getattr(bg_hist, "conversation", None) if bg_hist is not None else None
            if (
                conv_hist is not None
                and callable(getattr(conv_hist, "capture", None))
                and callable(getattr(conv_hist, "read", None))
            ):
                try:
                    snap = conv_hist.capture(
                        target_ctx, at, limit=6, max_chars=900, action="proactive.contact"
                    )
                    items = conv_hist.read(snap, target_ctx, at, action="proactive.contact")
                    for msg in list(items or ())[-4:]:
                        if not isinstance(msg, Mapping):
                            continue
                        txt = " ".join(str(msg.get("text") or "").split())[:120]
                        if not txt:
                            continue
                        turns_out.append(
                            {
                                "role": str(msg.get("role") or "unknown"),
                                "at": str(msg.get("received_at") or msg.get("delivered_at") or ""),
                                "text": txt,
                            }
                        )
                except Exception:
                    pass
            return turns_out, mood_v, loc_v, act_v

        ro_ctx = getattr(runtime, "read_only_snapshot", None) if runtime is not None else None
        try:
            if callable(ro_ctx):
                with ro_ctx():
                    recent_turns, mood, location, activity = _read_state_and_turns()
            else:
                recent_turns, mood, location, activity = _read_state_and_turns()
        except Exception as exc:
            logger.debug("collect_companion_user_identity state read skipped: %s", exc)

        return {
            "matched": True,
            "user_id": uid,
            "umo": resolved_umo,
            "platform": pkind,
            "call_name": str(rel_fields.get("default_nickname") or "").strip()[:48],
            "display_name": display_name,
            "role_name": str(role_fields.get("name") or "").strip()[:48],
            "role_relation": str(rel_fields.get("role_relation") or "").strip()[:160],
            "interaction_style": str(rel_fields.get("interaction") or "").strip()[:400],
            "recent_turns": recent_turns,
            "mood": mood,
            "location": location,
            "activity": activity,
        }

    async def resolve_conversation_provider_id_async(
        self,
        umo: str = "",
        *,
        preferred_provider_id: str = "",
        context_override: Any = None,
    ) -> tuple[str, str]:
        """Resolve AstrBot's active conversation chat provider ID (`(provider_id, source)`).

        CRITICAL invariant (fixes #256): NEVER calls `task_model_route("proactive.judge")`
        and NEVER falls back to `vision_provider_id`.
        """
        explicit = str(preferred_provider_id or "").strip()
        if explicit and explicit != CHAT_MODEL_SENTINEL:
            return explicit, "explicit_reply_provider"

        ctx = context_override if context_override is not None else self.context
        if ctx is None:
            return "", "unavailable"

        if not await host_chat_providers_ready_async(ctx):
            return "", "unavailable"

        cleaned_umo = str(umo or "").strip()
        get_current = getattr(ctx, "get_current_chat_provider_id", None)
        get_using_async = getattr(ctx, "get_using_provider_async", None)
        get_using_sync = getattr(ctx, "get_using_provider", None)

        # 1. Session-scoped AstrBot conversation provider (when umo is known)
        if cleaned_umo:
            if callable(get_current):
                try:
                    pid = await self._maybe_await(get_current(cleaned_umo))
                    if isinstance(pid, str) and pid.strip():
                        return pid.strip(), "astrbot_umo_chat_provider"
                except Exception:
                    pass
            if callable(get_using_async):
                try:
                    try:
                        prov = await self._maybe_await(get_using_async(umo=cleaned_umo))
                    except TypeError:
                        prov = await self._maybe_await(get_using_async(cleaned_umo))
                    pid = self._extract_provider_id(prov)
                    if pid:
                        return pid, "astrbot_umo_chat_provider"
                except Exception:
                    pass

        # 2. AstrBot default active conversation model
        if callable(get_current):
            for call_args in (("",), ()):
                try:
                    pid = await self._maybe_await(get_current(*call_args))
                    if isinstance(pid, str) and pid.strip():
                        return pid.strip(), "astrbot_default_chat_provider"
                except TypeError:
                    continue
                except Exception:
                    break
        if callable(get_using_async):
            for call_kwargs in ({"umo": ""}, {}):
                try:
                    prov = await self._maybe_await(get_using_async(**call_kwargs))
                    pid = self._extract_provider_id(prov)
                    if pid:
                        return pid, "astrbot_default_chat_provider"
                except TypeError:
                    continue
                except Exception:
                    break

        # 3. Sync get_using_provider compatibility
        if callable(get_using_sync):
            attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
            if cleaned_umo:
                attempts.append(((), {"umo": cleaned_umo}))
            attempts.append(((), {}))
            for args, kwargs in attempts:
                try:
                    prov = await self._maybe_await(get_using_sync(*args, **kwargs))
                    pid = self._extract_provider_id(prov)
                    if pid:
                        return pid, "astrbot_sync_provider"
                except TypeError:
                    continue
                except Exception:
                    continue

        # 4. First registered chat provider fallback
        get_all = getattr(ctx, "get_all_providers", None)
        if callable(get_all):
            try:
                for prov in (await self._maybe_await(get_all())) or ():
                    pid = self._extract_provider_id(prov)
                    if pid:
                        return pid, "astrbot_first_provider"
            except Exception:
                pass

        return "", "unavailable"

    async def _provider_exists_in_host(self, provider_id: str, *, context_override: Any = None) -> bool:
        """Check whether `provider_id` exists in AstrBot's registry (returns True if registry absent)."""
        cleaned = str(provider_id or "").strip()
        if not cleaned:
            return False
        ctx = context_override if context_override is not None else self.context
        if ctx is None:
            return True
        get_by_id = getattr(ctx, "get_provider_by_id", None)
        if callable(get_by_id):
            try:
                found = await self._maybe_await(get_by_id(cleaned))
                if found is not None:
                    return True
            except Exception:
                pass
        get_all = getattr(ctx, "get_all_providers", None)
        if callable(get_all):
            try:
                provs = list((await self._maybe_await(get_all())) or ())
                if not provs:
                    return True
                for prov in provs:
                    if self._extract_provider_id(prov) == cleaned:
                        return True
                return False
            except Exception:
                return True
        return True

    async def resolve_slot_provider_id_async(
        self,
        slot_value: str,
        *,
        umo: str = "",
        default_policy: Literal["disabled", "conversation", "judge"] = "conversation",
        user_id: str | None = None,
        context_override: Any = None,
    ) -> tuple[str, str]:
        """Single-source-of-truth LLM slot router across the plugin (v1.3.1).

        - `""` + `"disabled"`     -> `("", "disabled")`
        - `""` + `"conversation"` -> AstrBot active conversation model (never `proactive.judge`)
        - `""` + `"judge"`        -> lightweight judge model (`resolve_judge_provider_id_async`)
        - `"__chat__"`            -> AstrBot active conversation model
        - `"<explicit_id>"`       -> validated explicit provider (fail-open to `default_policy` if removed)
        """
        cleaned = str(slot_value or "").strip()
        if not cleaned:
            if default_policy == "disabled":
                return "", "disabled"
            if default_policy == "judge":
                pid = await self.resolve_judge_provider_id_async(user_id=user_id, umo=umo)
                return pid, ("judge_default" if pid else "unavailable")
            return await self.resolve_conversation_provider_id_async(
                umo=umo,
                context_override=context_override,
            )

        if cleaned == CHAT_MODEL_SENTINEL:
            return await self.resolve_conversation_provider_id_async(
                umo=umo,
                context_override=context_override,
            )

        if await self._provider_exists_in_host(cleaned, context_override=context_override):
            return cleaned, "explicit_slot_provider"

        # Configured slot provider was deleted/renamed in host -> fail-open per policy
        if default_policy == "disabled":
            return "", "slot_provider_missing"
        if default_policy == "judge":
            pid = await self.resolve_judge_provider_id_async(user_id=user_id, umo=umo)
            return pid, ("judge_fallback" if pid else "unavailable")
        return await self.resolve_conversation_provider_id_async(
            umo=umo,
            context_override=context_override,
        )

    @staticmethod
    def _extract_persona_text_and_name(persona: Any, fallback_name: str = "") -> tuple[str, str]:
        if persona is None:
            return "", fallback_name
        if isinstance(persona, str):
            return persona.strip(), fallback_name
        if isinstance(persona, Mapping):
            text = str(persona.get("prompt") or persona.get("system_prompt") or "").strip()
            name = str(persona.get("name") or persona.get("persona_id") or fallback_name or "").strip()
            return text, name
        text = str(getattr(persona, "prompt", "") or getattr(persona, "system_prompt", "") or "").strip()
        name = str(
            getattr(persona, "name", "") or getattr(persona, "persona_id", "") or fallback_name or ""
        ).strip()
        return text, name

    async def resolve_persona_prompt_for_umo_async(
        self,
        umo: str = "",
        *,
        user_id: str | None = None,
        max_chars: int = 4500,
        context_override: Any = None,
    ) -> tuple[str, str]:
        """Resolve full active AstrBot persona prompt + name for `umo`, supplemented by companion role."""
        cap = max(200, int(max_chars))
        ctx = context_override if context_override is not None else self.context
        cleaned_umo = str(umo or "").strip()
        eff_uid = str(user_id or "").strip() or (
            cleaned_umo.rsplit(":", 1)[-1].strip() if ":" in cleaned_umo else ""
        )

        astrbot_prompt = ""
        persona_name = ""

        persona_mgr = getattr(ctx, "persona_manager", None) if ctx is not None else None
        if persona_mgr is not None:
            conv_persona_id: str | None = None
            conv_mgr = getattr(ctx, "conversation_manager", None)
            if cleaned_umo and conv_mgr is not None:
                get_curr = getattr(conv_mgr, "get_curr_conversation_id", None)
                get_conv = getattr(conv_mgr, "get_conversation", None)
                if callable(get_curr) and callable(get_conv):
                    try:
                        cid = await self._maybe_await(get_curr(cleaned_umo))
                        if cid:
                            try:
                                conv = await self._maybe_await(
                                    get_conv(cleaned_umo, cid, create_if_not_exists=False)
                                )
                            except TypeError:
                                conv = await self._maybe_await(get_conv(cleaned_umo, cid))
                            if isinstance(conv, Mapping):
                                raw_pid = conv.get("persona_id")
                            else:
                                raw_pid = getattr(conv, "persona_id", None)
                            if raw_pid is not None and str(raw_pid).strip():
                                conv_persona_id = str(raw_pid).strip()
                    except Exception as exc:
                        logger.debug("conversation_manager lookup skipped: %s", exc)

            resolver = getattr(persona_mgr, "resolve_selected_persona", None)
            if callable(resolver):
                provider_settings: dict[str, Any] | None = None
                cfg_mgr = getattr(persona_mgr, "acm", None) or getattr(ctx, "astrbot_config_mgr", None)
                get_conf = getattr(cfg_mgr, "get_conf", None) if cfg_mgr is not None else None
                if callable(get_conf):
                    try:
                        conf = await self._maybe_await(get_conf(cleaned_umo or None))
                        if callable(getattr(conf, "get", None)):
                            ps = conf.get("provider_settings", {})
                            if isinstance(ps, Mapping):
                                provider_settings = dict(ps)
                    except Exception:
                        pass
                platform_name = cleaned_umo.split(":", 1)[0] if ":" in cleaned_umo else ""
                try:
                    sig = inspect.signature(resolver)
                    call_kw: dict[str, Any] = {}
                    has_varkw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if has_varkw or "umo" in sig.parameters:
                        call_kw["umo"] = cleaned_umo
                    if has_varkw or "conversation_persona_id" in sig.parameters:
                        call_kw["conversation_persona_id"] = conv_persona_id
                    if has_varkw or "platform_name" in sig.parameters:
                        call_kw["platform_name"] = platform_name
                    if has_varkw or "provider_settings" in sig.parameters:
                        call_kw["provider_settings"] = provider_settings
                    raw_res = await self._maybe_await(resolver(**call_kw))
                    if isinstance(raw_res, tuple) and len(raw_res) >= 2:
                        pid_val, persona_obj = raw_res[0], raw_res[1]
                        astrbot_prompt, persona_name = self._extract_persona_text_and_name(
                            persona_obj, fallback_name=str(pid_val or "").strip()
                        )
                    else:
                        astrbot_prompt, persona_name = self._extract_persona_text_and_name(
                            raw_res, fallback_name=conv_persona_id or ""
                        )
                except Exception as exc:
                    logger.debug("persona_manager.resolve_selected_persona skipped: %s", exc)

            if not astrbot_prompt:
                default_getter = getattr(persona_mgr, "get_default_persona_v3", None)
                if callable(default_getter):
                    try:
                        try:
                            raw_def = await self._maybe_await(default_getter(cleaned_umo))
                        except TypeError:
                            raw_def = await self._maybe_await(default_getter())
                        astrbot_prompt, def_name = self._extract_persona_text_and_name(raw_def)
                        if not persona_name and def_name:
                            persona_name = def_name
                    except Exception as exc:
                        logger.debug("persona_manager.get_default_persona_v3 skipped: %s", exc)

        # Companion role instruction fallback/supplement
        companion_prompt = ""
        try:
            companion_prompt = await self.resolve_role_instruction(user_id=eff_uid or None)
        except Exception:
            companion_prompt = ""

        if not persona_name:
            api, _src, _ver = self.discover_api()
            if api is not None:
                resolved = self._resolve_primary_target(
                    api, user_id=eff_uid or None, prefer_platform="aiocqhttp"
                )
                if resolved is not None:
                    role_fields, _ = self._read_profile_fields_sync(api, resolved[2], resolved[3])
                    persona_name = str(role_fields.get("name") or "").strip()[:48]

        if astrbot_prompt and companion_prompt:
            if companion_prompt in astrbot_prompt:
                combined = astrbot_prompt
            elif astrbot_prompt in companion_prompt:
                combined = companion_prompt
            else:
                remaining = cap - len(astrbot_prompt) - 2
                if remaining >= 120:
                    combined = f"{astrbot_prompt}\n\n{companion_prompt[:remaining]}"
                else:
                    combined = astrbot_prompt
        else:
            combined = astrbot_prompt or companion_prompt

        return combined[:cap].strip(), persona_name.strip()

    @staticmethod
    def _sanitize_persona_taste_text(text: str, *, max_chars: int = 400) -> str:
        """Strip any potential numeric UIDs/QQ numbers/UMO strings from persona taste text."""
        cleaned = _PII_UMO_RE.sub("", str(text or ""))
        cleaned = _PII_DIGIT_RE.sub("", cleaned)
        cleaned = " ".join(cleaned.split()).strip()
        return cleaned[: max(60, int(max_chars))].rstrip()

    def build_persona_taste_profile(
        self,
        *,
        user_id: str | None = None,
        umo: str = "",
        max_chars: int = 400,
    ) -> dict[str, str]:
        """Sync read-only builder of a safe character taste profile (ZERO private chat / UIDs!)."""
        cap = max(80, int(max_chars))
        eff_uid = str(user_id or "").strip() or (
            str(umo).rsplit(":", 1)[-1].strip() if ":" in str(umo or "") else ""
        )

        # Priority 1: private_companion structured ConversationRoleProfileContext (character traits ONLY!)
        api, _src, _ver = self.discover_api()
        if api is not None:
            resolved = self._resolve_primary_target(
                api, user_id=eff_uid or None, prefer_platform="aiocqhttp"
            )
            if resolved is not None:
                role_fields, _rel_fields = self._read_profile_fields_sync(
                    api, resolved[2], resolved[3]
                )
                if role_fields:
                    name = str(role_fields.get("name") or "").strip()
                    parts: list[str] = []
                    for key, label in (
                        ("name", "角色"),
                        ("occupation", "身份"),
                        ("personality", "性格"),
                        ("hobbies", "兴趣爱好"),
                        ("daily_habits", "日常习惯"),
                        ("boundaries", "雷点/偏好边界"),
                    ):
                        val = str(role_fields.get(key) or "").strip()
                        if val:
                            parts.append(f"{label}：{val}")
                    if parts:
                        text = self._sanitize_persona_taste_text("；".join(parts), max_chars=cap)
                        if text:
                            return {
                                "profile_text": text,
                                "persona_name": name,
                                "source": "private_companion_role_profile",
                            }

        return {"profile_text": "", "persona_name": "", "source": "none"}

    async def build_persona_taste_profile_async(
        self,
        *,
        user_id: str | None = None,
        umo: str = "",
        max_chars: int = 400,
        context_override: Any = None,
    ) -> dict[str, str]:
        """Async safe character taste profile (private_companion RoleProfile -> AstrBot active persona)."""
        cap = max(80, int(max_chars))
        sync_profile = self.build_persona_taste_profile(
            user_id=user_id,
            umo=umo,
            max_chars=cap,
        )
        if sync_profile.get("profile_text"):
            return sync_profile

        eff_umo = str(umo or "").strip()
        if not eff_umo:
            qq_umos = self.resolve_qq_target_umos()
            if qq_umos:
                eff_umo = qq_umos[0]

        prompt, persona_name = await self.resolve_persona_prompt_for_umo_async(
            umo=eff_umo,
            user_id=user_id,
            max_chars=min(900, cap * 2),
            context_override=context_override,
        )
        if prompt:
            prefix = f"角色：{persona_name}；" if persona_name and persona_name not in prompt[:40] else ""
            safe_text = self._sanitize_persona_taste_text(f"{prefix}{prompt}", max_chars=cap)
            if safe_text:
                return {
                    "profile_text": safe_text,
                    "persona_name": persona_name,
                    "source": "astrbot_persona",
                }
        return {"profile_text": "", "persona_name": persona_name, "source": "none"}

    def status(self) -> dict[str, Any]:
        """Inspect companion availability, Path 1A readiness, targets (redacted), and fallbacks."""
        api, source, version = self.discover_api()
        loaded = api is not None
        discovered_targets: list[str] = []
        path_1a_available = False
        reality_active = False
        v2_types_ready = False
        target_platforms: dict[str, int] = {}

        if api is not None:
            discovered_targets = self._discover_pairing_targets(api)
            reality_active = self._is_reality_active(api)
            types = self._load_v2_types(api)
            v2_types_ready = types is not None

            candidate_ids = list(self.config.target_user_ids) or discovered_targets
            resolve_ctx = getattr(api, "mobile_target_context", None)
            if v2_types_ready and callable(resolve_ctx):
                if candidate_ids:
                    for uid in candidate_ids:
                        try:
                            triple = resolve_ctx(uid)
                        except Exception:
                            triple = None
                        if (
                            isinstance(triple, tuple)
                            and len(triple) == 3
                            and self._has_proactive_contract(triple[1])
                        ):
                            path_1a_available = True
                            pkind = self._resolve_target_platform_kind(triple[2]) or "unknown"
                            target_platforms[pkind] = target_platforms.get(pkind, 0) + 1
                else:
                    controller = getattr(api, "controller", None)
                    session = getattr(controller, "session", None)
                    application = getattr(session, "application", None)
                    if application is not None and self._has_proactive_contract(application):
                        path_1a_available = True

        return {
            "private_companion_loaded": loaded,
            "discovery_source": source,
            "private_companion_version": version,
            "v2_types_ready": v2_types_ready,
            "path_1a_available": path_1a_available,
            "pairing_targets_count": len(discovered_targets),
            "pairing_targets_redacted": [redact_identifier(u) for u in discovered_targets],
            "target_platforms": target_platforms,
            "configured_targets_count": len(self.config.target_user_ids),
            "reality_fallback_active": reality_active,
            "standalone_fallback_configured": bool(self.config.standalone_fallback_umos),
            "standalone_fallback_count": len(self.config.standalone_fallback_umos),
            "prefer_private_companion": self.config.prefer_private_companion,
            "source_owner": self.config.source_owner,
            "contact_purpose": self.config.contact_purpose,
        }

    async def check_proactive_share_cooldown(
        self,
        *,
        target_user_ids: Sequence[str] | None = None,
        platform_filter: str | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Strictly read-only pre-check whether ALL authorized companion targets are in proactive cooldown.

        Fail-open guarantee:
        - Returns `(False, "")` when standalone, disconnected, no authorized targets, legacy stub
          exposing no delivery ledger/rhythm (`has_recent_delivered_contact() is None`), or at least
          one authorized target is clear of confirmed delivered / in-flight proactive cooldown.
        - Returns `(True, reason)` ONLY when companion is connected, >= 1 authorized target was checked,
          and EVERY checked authorized target is confirmed blocked by a real delivered/in-flight
          proactive contact cooldown (`has_recent_delivered_contact() is True`) or proactive kill-switch.
        - Zero writes: never publishes sources and never invokes `proactive.contact()`.
        """
        if not self.config.prefer_private_companion:
            return False, ""

        api, _source, _version = self.discover_api()
        if api is None:
            return False, ""

        resolve_ctx = getattr(api, "mobile_target_context", None)
        if not callable(resolve_ctx):
            return False, ""

        resolved_targets = [
            str(uid).strip()
            for uid in (target_user_ids or self.config.target_user_ids or ())
            if str(uid).strip()
        ]
        if not resolved_targets:
            auth_ids, _denied_ids = self._discover_authorized_pairing_targets(
                api,
                prefer_platform=platform_filter,
                now=now,
            )
            resolved_targets = auth_ids
        if not resolved_targets:
            return False, ""

        checked_targets = 0
        blocked_reasons: list[str] = []
        for user_id in resolved_targets:
            try:
                triple = resolve_ctx(user_id)
            except Exception:
                continue
            if not (isinstance(triple, tuple) and len(triple) == 3):
                continue
            _session, application, target_ctx = triple
            if application is None or target_ctx is None:
                continue
            if platform_filter and not self._matches_platform_filter(target_ctx, platform_filter):
                continue
            if not self._has_proactive_contract(application):
                continue

            at = self._resolve_timestamp(application, now)
            if not self._is_target_proactive_authorized(application, target_ctx, at):
                continue

            checked_targets += 1

            kill_reason = await self._check_proactive_kill_switch(
                application=application,
                target_ctx=target_ctx,
                at=at,
            )
            if kill_reason:
                blocked_reasons.append(kill_reason)
                continue

            delivered_recently = await self.has_recent_delivered_contact(
                api=api,
                application=application,
                target_ctx=target_ctx,
                at=at,
            )
            if delivered_recently is True:
                blocked_reasons.append("contact_recent_cooldown")
            else:
                # Verified clear (`False`) or legacy/minimal stub (`None`) -> fail-open
                return False, ""

        if checked_targets > 0 and len(blocked_reasons) == checked_targets:
            reason = (
                "contact_recent_cooldown"
                if "contact_recent_cooldown" in blocked_reasons
                else blocked_reasons[0]
            )
            return True, reason
        return False, ""

    async def submit_proactive_share(
        self,
        digest: Any,
        *,
        reason: str = "",
        target_user_ids: Sequence[str] | None = None,
        target_user_ids_override: Sequence[str] | None = None,
        purpose: str | None = None,
        now: datetime | None = None,
        administrator_test: bool = False,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
        share_copy_provider_id: str = "",
        bypass_stale_cooldown: bool = False,
    ) -> ShareOutcome:
        """Submit a watched VideoDigest into Path 1A (private_companion) or Path 1B (standalone)."""
        self._last_cooldown_signal = None
        effective_purpose = (purpose or self.config.contact_purpose or "chat").strip().lower()
        if effective_purpose not in VALID_COMPANION_PURPOSES:
            effective_purpose = "chat"

        explicit_targets = (
            target_user_ids_override if target_user_ids_override is not None else target_user_ids
        )

        if self.config.prefer_private_companion:
            api, _source, _version = self.discover_api()
            if api is not None:
                v2_types = self._load_v2_types(api)
                if v2_types is not None:
                    resolved_targets = [
                        str(uid).strip()
                        for uid in (explicit_targets or self.config.target_user_ids or ())
                        if str(uid).strip()
                    ]
                    if not resolved_targets:
                        auth_ids, denied_ids = self._discover_authorized_pairing_targets(
                            api,
                            prefer_platform=platform_filter,
                            now=now,
                        )
                        if administrator_test:
                            resolved_targets = auth_ids + denied_ids
                        elif auth_ids:
                            # When platform_filter is set, ensure we don't mask a platform-specific
                            # all-denied case with an unrelated platform's authorized target.
                            if platform_filter and callable(getattr(api, "mobile_target_context", None)):
                                resolve_ctx_fn = api.mobile_target_context
                                matched_auth: list[str] = []
                                for uid in auth_ids:
                                    try:
                                        tr = resolve_ctx_fn(uid)
                                        if (
                                            isinstance(tr, tuple)
                                            and len(tr) == 3
                                            and self._matches_platform_filter(tr[2], platform_filter)
                                        ):
                                            matched_auth.append(uid)
                                    except Exception:
                                        continue
                                if matched_auth:
                                    resolved_targets = matched_auth
                                else:
                                    matched_denied: list[str] = []
                                    for uid in denied_ids:
                                        try:
                                            tr = resolve_ctx_fn(uid)
                                            if (
                                                isinstance(tr, tuple)
                                                and len(tr) == 3
                                                and self._matches_platform_filter(tr[2], platform_filter)
                                            ):
                                                matched_denied.append(uid)
                                        except Exception:
                                            continue
                                    if matched_denied:
                                        denied_outcomes = [
                                            ShareTargetOutcome(
                                                target_redacted=redact_identifier(uid),
                                                channel="private_companion",
                                                accepted=False,
                                                skipped=True,
                                                reason="proactive_denied",
                                                target_user_id=uid,
                                            )
                                            for uid in matched_denied
                                        ]
                                        return ShareOutcome(
                                            accepted=False,
                                            channel="private_companion",
                                            reason="no_authorized_target",
                                            skipped_count=len(denied_outcomes),
                                            outcomes=denied_outcomes,
                                        )
                                    resolved_targets = auth_ids
                            else:
                                resolved_targets = auth_ids
                        elif denied_ids:
                            # Auto-discovery found only unauthorized targets: NEVER fall back to
                            # standalone_fallback_umos (respect private_companion governance!).
                            denied_outcomes = [
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(uid),
                                    channel="private_companion",
                                    accepted=False,
                                    skipped=True,
                                    reason="proactive_denied",
                                    target_user_id=uid,
                                )
                                for uid in denied_ids
                            ]
                            return ShareOutcome(
                                accepted=False,
                                channel="private_companion",
                                reason="no_authorized_target",
                                skipped_count=len(denied_outcomes),
                                outcomes=denied_outcomes,
                            )
                    if resolved_targets:
                        return await self._submit_via_path_1a(
                            api=api,
                            v2_types=v2_types,
                            digest=digest,
                            target_ids=resolved_targets,
                            purpose=effective_purpose,
                            reason=reason,
                            now=now,
                            administrator_test=administrator_test,
                            platform_filter=platform_filter,
                            include_url=include_url,
                            extra_context_note=extra_context_note,
                            bypass_stale_cooldown=bypass_stale_cooldown,
                        )
                    logger.info(
                        "private_companion is loaded but no pairing targets were discovered; checking standalone fallback."
                    )
                else:
                    logger.warning(
                        "private_companion API found, but companion_v2 dataclasses could not be imported; checking standalone fallback."
                    )

        # Path 1B: Standalone fallback (only when Path 1A is absent/unavailable/unpaired)
        if self.config.standalone_fallback_umos:
            return await self._submit_via_path_1b(
                digest=digest,
                reason=reason,
                platform_filter=platform_filter,
                include_url=include_url,
                extra_context_note=extra_context_note,
                share_copy_provider_id=share_copy_provider_id,
            )

        return ShareOutcome(
            accepted=False,
            channel="none",
            reason="no_companion_or_standalone_target",
        )

    async def _submit_via_path_1a(
        self,
        *,
        api: Any,
        v2_types: _CompanionV2Types,
        digest: Any,
        target_ids: Sequence[str],
        purpose: str,
        reason: str,
        now: datetime | None,
        administrator_test: bool,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
        bypass_stale_cooldown: bool = False,
    ) -> ShareOutcome:
        resolve_ctx = getattr(api, "mobile_target_context", None)
        if not callable(resolve_ctx):
            return ShareOutcome(
                accepted=False,
                channel="private_companion",
                reason="mobile_target_context_unavailable",
            )

        payload_dict, summary_text = build_share_payload_and_summary(
            digest,
            reason=reason,
            include_url=include_url,
            extra_context_note=extra_context_note,
        )
        payload_json = v2_types.encode(payload_dict)
        content_hash = v2_types.digest(payload_json)
        platform = _digest_platform(digest)
        media_id = _digest_media_id(digest)

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        skipped = 0
        failed = 0
        matched_any_platform = False
        # Per-invocation conservative cooldown aggregation across multi-target loops:
        # any confirmed delivery, in-flight contact, kill-switch, or legacy unknown (`None`)
        # strictly dominates later targets, preventing a later target from overwriting an
        # earlier target's blocking signal or triggering a 3rd contact() retry.
        any_blocking_cooldown = False
        blocking_cooldown_signal: dict[str, Any] | None = None
        any_already_retried = bool(bypass_stale_cooldown)
        any_stale_unretried_cooldown = False

        for user_id in target_ids:
            redacted = redact_identifier(user_id)
            try:
                triple = resolve_ctx(user_id)
            except Exception as exc:
                logger.warning("mobile_target_context(%s) failed: %s", redacted, exc)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason=f"target_context_error:{type(exc).__name__}",
                    )
                )
                continue

            if not (isinstance(triple, tuple) and len(triple) == 3):
                skipped += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        skipped=True,
                        reason="target_context_unavailable",
                    )
                )
                continue

            _session, application, target_ctx = triple

            # Strict platform filter (aiocqhttp / douyin / bilibili)
            if not self._matches_platform_filter(target_ctx, platform_filter):
                continue
            matched_any_platform = True

            if not self._has_proactive_contract(application):
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason="proactive_contract_unavailable",
                    )
                )
                continue

            at = self._resolve_timestamp(application, now)

            if not administrator_test:
                if not self._is_target_proactive_authorized(application, target_ctx, at):
                    skipped += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            skipped=True,
                            reason="proactive_denied",
                            target_user_id=user_id,
                        )
                    )
                    continue

            role_instruction = await self._resolve_role_instruction(
                api=api,
                application=application,
                target_ctx=target_ctx,
            )
            if not role_instruction:
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason="role_instruction_unavailable",
                    )
                )
                continue

            if len(role_instruction) > MAX_ROLE_INSTRUCTION_CHARS:
                role_instruction = role_instruction[:MAX_ROLE_INSTRUCTION_CHARS]

            try:
                uid = uuid4().hex
                expires_at = at + timedelta(minutes=SOURCE_TTL_MINUTES)
                source_id = f"video-{platform}-{media_id}-{uid[:12]}"
                lineage_id = f"video-{uid}"

                source_ref = v2_types.SourceRef(
                    source_id=source_id,
                    owner=self.config.source_owner,
                    scope=target_ctx.scope,
                    version=v2_types.VersionRef(lineage_id, 1),
                    issued_at=at,
                    expires_at=expires_at,
                )
                source_record = v2_types.SourceRecord(
                    reference=source_ref,
                    audience=target_ctx.audience,
                    content_hash=content_hash,
                    payload=payload_json,
                    state=v2_types.GovernanceState.ACTIVE,
                    governance_revision=1,
                )

                pub_result = application.proactive.sources.publish(
                    source_record,
                    observed_at=at,
                )
                if inspect.isawaitable(pub_result):
                    pub_result = await pub_result
                if hasattr(pub_result, "is_success") and not pub_result.is_success:
                    err = _extract_outcome_error(pub_result)
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            reason=f"source_publish_failed:{err}",
                            source_id=source_id,
                            target_user_id=user_id,
                        )
                    )
                    continue

                ctx_key = str(getattr(target_ctx, "key", None) or user_id)
                opp_id = f"video-{_sha256_hex(f'{ctx_key}:{source_ref.source_id}')[:24]}"
                thought_id = f"video-thought-{_sha256_hex(source_ref.source_id)[:24]}"

                opportunity = v2_types.Opportunity(
                    opp_id,
                    target_ctx.scope,
                    at,
                    expires_at,
                )
                evidence = v2_types.EvidenceSnapshot(
                    target_ctx.scope,
                    at,
                    (source_ref,),
                )
                thought = v2_types.Thought(
                    thought_id,
                    opportunity,
                    v2_types.ThoughtKind.CONVERSATION,
                    summary_text,
                    evidence,
                    1.0,
                )
                intent = v2_types.ContactIntent(purpose, thought)

                auto_origin: dict[str, Any] | None = None
                eff_role_instruction = role_instruction
                if not administrator_test:
                    auto_origin, eff_role_instruction = await self._resolve_automatic_origin(
                        application=application,
                        target_ctx=target_ctx,
                        at=at,
                        fallback_role_instruction=role_instruction,
                        digest_fn=v2_types.digest,
                    )

                contact_fn = application.proactive.contact
                contact_bypass_key = self._resolve_contact_bypass_kwarg(contact_fn)
                pre_delivered: bool | None = None
                if bypass_stale_cooldown and not administrator_test:
                    kill_reason = await self._check_proactive_kill_switch(
                        application=application,
                        target_ctx=target_ctx,
                        at=at,
                    )
                    if kill_reason:
                        any_blocking_cooldown = True
                        blocking_cooldown_signal = {
                            "delivery_state": "blocked",
                            "delivered": True,
                            "kill_switch": True,
                            "kill_switch_reason": kill_reason,
                            "already_retried": True,
                            "contact_recent_cooldown": True,
                        }
                        skipped += 1
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=True,
                                reason=kill_reason,
                                source_id=source_id,
                                opportunity_id=opp_id,
                                target_user_id=user_id,
                            )
                        )
                        continue
                    pre_delivered = await self.has_recent_delivered_contact(
                        api=api,
                        application=application,
                        target_ctx=target_ctx,
                        at=at,
                        auto_origin=auto_origin,
                    )
                    if pre_delivered is False:
                        auto_origin = None
                    elif pre_delivered is True:
                        any_blocking_cooldown = True
                        blocking_cooldown_signal = {
                            "delivery_state": "delivered",
                            "delivered": True,
                            "recent_contact_delivered": True,
                            "already_retried": True,
                            "contact_recent_cooldown": True,
                        }
                    else:
                        any_blocking_cooldown = True
                        if blocking_cooldown_signal is None:
                            blocking_cooldown_signal = {
                                "contact_recent_cooldown": True,
                                "already_retried": True,
                            }

                contact_kwargs: dict[str, Any] = {
                    "role_instruction": eff_role_instruction,
                    "selection_seed": opportunity.opportunity_id,
                    "automatic_origin": auto_origin,
                }
                if administrator_test:
                    contact_kwargs["administrator_test"] = True
                if bypass_stale_cooldown and pre_delivered is False and contact_bypass_key:
                    contact_kwargs[contact_bypass_key] = True

                result = await contact_fn(
                    target_ctx,
                    opportunity,
                    (intent,),
                    **contact_kwargs,
                )
                if not administrator_test and self._is_recent_cooldown_outcome(result):
                    delivered_recently = (
                        pre_delivered
                        if pre_delivered is not None
                        else await self.has_recent_delivered_contact(
                            api=api,
                            application=application,
                            target_ctx=target_ctx,
                            at=at,
                            auto_origin=auto_origin,
                        )
                    )
                    if delivered_recently is True:
                        any_blocking_cooldown = True
                        blocking_cooldown_signal = {
                            "delivery_state": "delivered",
                            "delivered": True,
                            "recent_contact_delivered": True,
                            "contact_recent_cooldown": True,
                        }
                    elif delivered_recently is None:
                        any_blocking_cooldown = True
                        if blocking_cooldown_signal is None:
                            blocking_cooldown_signal = {
                                "contact_recent_cooldown": True,
                            }
                    else:
                        kill_reason = await self._check_proactive_kill_switch(
                            application=application,
                            target_ctx=target_ctx,
                            at=at,
                        )
                        if kill_reason:
                            any_blocking_cooldown = True
                            blocking_cooldown_signal = {
                                "delivery_state": "blocked",
                                "delivered": True,
                                "kill_switch": True,
                                "kill_switch_reason": kill_reason,
                                "already_retried": True,
                                "contact_recent_cooldown": True,
                            }
                            skipped += 1
                            outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redacted,
                                    channel="private_companion",
                                    accepted=False,
                                    skipped=True,
                                    reason=kill_reason,
                                    source_id=source_id,
                                    opportunity_id=opp_id,
                                    target_user_id=user_id,
                                )
                            )
                            continue
                        if auto_origin is not None and not bypass_stale_cooldown:
                            if not self._is_target_proactive_authorized(application, target_ctx, at):
                                skipped += 1
                                outcomes.append(
                                    ShareTargetOutcome(
                                        redacted,
                                        "private_companion",
                                        False,
                                        skipped=True,
                                        reason="proactive_denied",
                                        target_user_id=user_id,
                                    )
                                )
                                continue
                            retry_uid = uuid4().hex
                            retry_opp_id = f"video-{_sha256_hex(f'{ctx_key}:{source_ref.source_id}:{retry_uid}')[:24]}"
                            retry_thought_id = f"video-thought-{_sha256_hex(f'{source_ref.source_id}:{retry_uid}')[:24]}"
                            retry_opportunity = v2_types.Opportunity(
                                retry_opp_id,
                                target_ctx.scope,
                                at,
                                expires_at,
                            )
                            retry_thought = v2_types.Thought(
                                retry_thought_id,
                                retry_opportunity,
                                v2_types.ThoughtKind.CONVERSATION,
                                summary_text,
                                evidence,
                                1.0,
                            )
                            retry_intent = v2_types.ContactIntent(purpose, retry_thought)
                            retry_kwargs = dict(contact_kwargs)
                            retry_kwargs["selection_seed"] = retry_opportunity.opportunity_id
                            retry_kwargs["automatic_origin"] = None
                            if contact_bypass_key:
                                retry_kwargs[contact_bypass_key] = True
                            logger.info(
                                "Companion returned contact_recent_cooldown for %s with zero confirmed deliveries in cooldown window (failed/unconfirmed task); retrying once unanchored.",
                                redacted,
                            )
                            opp_id = retry_opp_id
                            any_already_retried = True
                            result = await contact_fn(
                                target_ctx,
                                retry_opportunity,
                                (retry_intent,),
                                **retry_kwargs,
                            )
                        elif not bypass_stale_cooldown:
                            any_stale_unretried_cooldown = True
                        else:
                            any_already_retried = True
                is_success = bool(getattr(result, "is_success", False))
                if is_success:
                    val = getattr(result, "value", None)
                    task = getattr(val, "task", None) if val is not None else None
                    task_id = _extract_task_id(result)

                    stop_code = (
                        getattr(val, "stop_code", None)
                        or getattr(val, "failure_code", None)
                        or getattr(val, "refused", None)
                    )
                    if not stop_code and task is not None:
                        task_state = getattr(task, "state", None)
                        if task_state is not None and str(task_state) != "succeeded":
                            stop_code = str(getattr(task, "reason", None) or f"task_{task_state}")

                    result_ref = (
                        str(getattr(task, "result_ref", None) or "")
                        if task is not None
                        else ""
                    )

                    if stop_code:
                        code_str = str(stop_code)
                        is_policy_skip = _is_proactive_policy_skip(code_str)
                        if is_policy_skip:
                            skipped += 1
                            logger.info(
                                "Path 1A proactive share skipped for target %s: reason=%s task_id=%s",
                                redacted,
                                code_str,
                                task_id or "-",
                            )
                        else:
                            failed += 1
                            logger.warning(
                                "Path 1A proactive share rejected for target %s: reason=%s task_id=%s",
                                redacted,
                                code_str,
                                task_id or "-",
                            )
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=is_policy_skip,
                                reason=code_str,
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                                target_user_id=user_id,
                            )
                        )
                    elif result_ref.startswith("pre-compose-skip:"):
                        gate_name = result_ref.split(":", 1)[1].strip() or "unknown"
                        skip_reason = f"pre_compose_skip:{gate_name}"
                        skipped += 1
                        logger.info(
                            "Path 1A proactive share skipped for target %s: reason=%s task_id=%s",
                            redacted,
                            skip_reason,
                            task_id or "-",
                        )
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=True,
                                reason=skip_reason,
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                                contact_id="",
                                target_user_id=user_id,
                            )
                        )
                    elif result_ref.startswith("contact-skipped:"):
                        skipped_cid = result_ref.split(":", 1)[1].strip()
                        skipped += 1
                        logger.info(
                            "Path 1A proactive share skipped for target %s: reason=contact_skipped_by_companion task_id=%s",
                            redacted,
                            task_id or "-",
                        )
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=True,
                                reason="contact_skipped_by_companion",
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                                contact_id=skipped_cid,
                                target_user_id=user_id,
                            )
                        )
                    else:
                        delivered += 1
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=True,
                                reason="ok",
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                                contact_id=result_ref.strip(),
                                target_user_id=user_id,
                            )
                        )
                else:
                    err_code = _extract_outcome_error(result)
                    is_policy_skip = _is_proactive_policy_skip(err_code)
                    if is_policy_skip:
                        skipped += 1
                        logger.info(
                            "Path 1A proactive share skipped for target %s: reason=%s",
                            redacted,
                            err_code,
                        )
                    else:
                        failed += 1
                        logger.warning(
                            "Path 1A proactive share failed for target %s: reason=%s",
                            redacted,
                            err_code,
                        )
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            skipped=is_policy_skip,
                            reason=err_code,
                            source_id=source_id,
                            opportunity_id=opp_id,
                        )
                    )
            except Exception as exc:
                logger.exception("Path 1A proactive share failed for target %s", redacted)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason=f"contact_exception:{type(exc).__name__}",
                    )
                )

        if platform_filter and not matched_any_platform and not outcomes:
            return ShareOutcome(
                accepted=False,
                channel="private_companion",
                reason=f"no_matching_platform_target:{_normalize_platform_filter(platform_filter)}",
            )

        if delivered > 0:
            overall_reason = "ok"
        elif skipped > 0 and failed == 0:
            overall_reason = outcomes[0].reason if len(outcomes) == 1 else "all_targets_skipped"
        else:
            overall_reason = outcomes[0].reason if len(outcomes) == 1 else "delivery_failed"

        final_cooldown_signal: dict[str, Any] | None = None
        if delivered > 0:
            final_cooldown_signal = None
        elif any_blocking_cooldown:
            sig = dict(blocking_cooldown_signal or {"contact_recent_cooldown": True})
            if any_already_retried:
                sig["already_retried"] = True
            final_cooldown_signal = sig
        elif any_already_retried:
            still_cooldown = any(
                "contact_recent_cooldown" in str(item.reason or "").strip().lower()
                for item in outcomes
            )
            if still_cooldown:
                final_cooldown_signal = {
                    "delivery_state": "failed",
                    "delivered": False,
                    "recent_contact_delivered": False,
                    "contact_recent_cooldown": True,
                    "already_retried": True,
                }
        elif any_stale_unretried_cooldown:
            final_cooldown_signal = {
                "delivery_state": "failed",
                "delivered": False,
                "recent_contact_delivered": False,
                "contact_recent_cooldown": True,
                "already_retried": False,
            }
        self._last_cooldown_signal = (
            dict(final_cooldown_signal) if final_cooldown_signal is not None else None
        )

        return ShareOutcome(
            accepted=delivered > 0,
            channel="private_companion",
            reason=overall_reason,
            delivered_count=delivered,
            skipped_count=skipped,
            failed_count=failed,
            outcomes=outcomes,
            cooldown_signal=final_cooldown_signal,
        )

    def resolve_qq_target_umos(
        self,
        explicit_umos: Sequence[str] | None = None,
        *,
        require_proactive_auth: bool = True,
    ) -> list[str]:
        """Resolve paired QQ private UMO strings for direct media delivery.

        When `require_proactive_auth=True` (default), filters out `proactive_denied` targets so
        unpaired/revoked strangers never receive unsolicited QQ private messages (`result=16`).
        """
        if explicit_umos:
            return [str(u).strip() for u in explicit_umos if str(u).strip()]

        resolved_umos: list[str] = []
        seen: set[str] = set()
        pc_denied_all = False

        api, _src, _ver = self.discover_api()
        if api is not None:
            resolve_ctx = getattr(api, "mobile_target_context", None)
            explicit_cfg_ids = [str(uid).strip() for uid in (self.config.target_user_ids or ()) if str(uid).strip()]
            if explicit_cfg_ids:
                target_ids = explicit_cfg_ids
            else:
                auth_ids, denied_ids = self._discover_authorized_pairing_targets(
                    api, prefer_platform="aiocqhttp"
                )
                if require_proactive_auth:
                    target_ids = auth_ids
                    pc_denied_all = (not auth_ids) and bool(denied_ids)
                else:
                    target_ids = auth_ids + denied_ids

            if callable(resolve_ctx):
                any_qq_checked = False
                for uid in target_ids:
                    try:
                        triple = resolve_ctx(uid)
                    except Exception:
                        continue
                    if not (isinstance(triple, tuple) and len(triple) == 3):
                        continue
                    _session, application, target_ctx = triple
                    if not self._matches_platform_filter(target_ctx, "aiocqhttp"):
                        continue
                    any_qq_checked = True
                    if require_proactive_auth and not self._is_target_proactive_authorized(
                        application, target_ctx
                    ):
                        continue
                    scope = getattr(target_ctx, "scope", None)
                    platform_id = str(getattr(scope, "platform", "") or "default").strip()
                    native_id = str(getattr(scope, "native_scope_id", "") or uid).strip()
                    if platform_id and native_id:
                        umo = f"{platform_id}:FriendMessage:{native_id}"
                        if umo not in seen:
                            seen.add(umo)
                            resolved_umos.append(umo)
                if require_proactive_auth and explicit_cfg_ids and any_qq_checked and not resolved_umos:
                    pc_denied_all = True

        if not resolved_umos and not pc_denied_all:
            for umo in self.config.standalone_fallback_umos:
                if umo not in seen and self._matches_umo_platform_filter(umo, "aiocqhttp"):
                    seen.add(umo)
                    resolved_umos.append(umo)

        return resolved_umos

    async def send_qq_video_media(
        self,
        digest: Any,
        *,
        media_file_path: str | Path | None = None,
        note_image_paths: Sequence[str | Path] | None = None,
        cover_image_path: str | Path | None = None,
        max_mb: int = 40,
        target_umos: Sequence[str] | None = None,
    ) -> ShareOutcome:
        """Send MP4 video (Douyin or Bilibili), note images, or degraded cover + link to QQ."""
        ctx = self.context
        if ctx is None or not callable(getattr(ctx, "send_message", None)):
            return ShareOutcome(
                accepted=False,
                channel="qq_media",
                reason="astrbot_context_unavailable",
            )

        umos = self.resolve_qq_target_umos(target_umos)
        if not umos:
            return ShareOutcome(
                accepted=False,
                channel="qq_media",
                reason="no_qq_target_umo",
            )

        canonical_url = _digest_canonical_url(digest)
        platform_cn = _platform_cn_name(_digest_platform(digest))
        media_id = _digest_media_id(digest)
        media_type = str(getattr(digest, "media_type", "video") or "video")
        max_bytes = UNLIMITED_CAP if is_unlimited_cap(max_mb) else max(1, int(max_mb)) * 1_000_000

        chain_kind = "fallback_link"
        video_path: Path | None = Path(media_file_path) if media_file_path else None
        note_paths = [Path(p) for p in (note_image_paths or ()) if Path(p).is_file()]
        cover_path: Path | None = Path(cover_image_path) if cover_image_path else None

        if media_type == "note" and note_paths:
            chain = self._build_images_chain(note_paths)
            chain_kind = "note_images"
        elif (
            video_path is not None
            and video_path.is_file()
            and (max_bytes <= 0 or video_path.stat().st_size <= max_bytes)
        ):
            chain = self._build_video_chain(video_path)
            chain_kind = "video_mp4"
        else:
            title = (
                getattr(digest, "title_or_desc", "")
                or getattr(digest, "summary", "")
                or f"{platform_cn}作品 {media_id}"
            )
            fallback_text = f"{str(title)[:120]}\n{canonical_url}".strip()
            if cover_path is not None and cover_path.is_file():
                chain = self._build_cover_and_text_chain(cover_path, fallback_text)
                chain_kind = "cover_and_link"
            else:
                chain = self._build_plain_chain(fallback_text)
                chain_kind = "link_only"

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        failed = 0

        for umo in umos:
            redacted = redact_identifier(umo)
            try:
                sent = await ctx.send_message(umo, chain)
                if sent is False:
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="qq_media",
                            accepted=False,
                            reason="platform_not_found",
                        )
                    )
                else:
                    delivered += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="qq_media",
                            accepted=True,
                            reason=chain_kind,
                        )
                    )
            except Exception as exc:
                logger.warning("send_qq_video_media failed for %s: %s", redacted, exc)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="qq_media",
                        accepted=False,
                        reason=f"qq_media_error:{type(exc).__name__}",
                    )
                )

        return ShareOutcome(
            accepted=delivered > 0,
            channel="qq_media",
            reason=chain_kind if delivered > 0 else (outcomes[0].reason if outcomes else "qq_media_failed"),
            delivered_count=delivered,
            failed_count=failed,
            outcomes=outcomes,
        )

    @staticmethod
    def _resolve_timestamp(application: Any, explicit_now: datetime | None) -> datetime:
        if explicit_now is not None:
            return _ensure_utc(explicit_now)
        app_now = getattr(application, "now", None)
        if callable(app_now):
            try:
                val = app_now()
                if isinstance(val, datetime):
                    return _ensure_utc(val)
            except Exception:
                pass
        return datetime.now(timezone.utc)

    @staticmethod
    def _is_recent_cooldown_outcome(result: Any) -> bool:
        """Return True when `application.proactive.contact()` refused with `contact_recent_cooldown`."""
        is_success = bool(getattr(result, "is_success", False))
        if not is_success:
            failure = getattr(result, "failure", None)
            if failure is not None:
                fcode = str(getattr(failure, "code", None) or "").strip().lower()
                if fcode == "contact_recent_cooldown":
                    return True
            err_text = _extract_outcome_error(result).strip().lower()
            return (
                err_text == "contact_recent_cooldown"
                or err_text.startswith("contact_recent_cooldown:")
                or "contact_recent_cooldown" in err_text
            )
        val = getattr(result, "value", None)
        if val is None:
            return False
        stop_code = (
            getattr(val, "stop_code", None)
            or getattr(val, "failure_code", None)
            or getattr(val, "refused", None)
        )
        if stop_code and "contact_recent_cooldown" in str(stop_code).strip().lower():
            return True
        task = getattr(val, "task", None)
        if task is not None:
            task_state = getattr(task, "state", None)
            if task_state is not None and str(task_state) != "succeeded":
                reason = str(getattr(task, "reason", None) or "").strip().lower()
                if "contact_recent_cooldown" in reason:
                    return True
        return False

    @staticmethod
    def _resolve_contact_bypass_kwarg(contact_fn: Any) -> str | None:
        """Detect optional stale-cooldown bypass parameter name on `application.proactive.contact`."""
        try:
            params = inspect.signature(contact_fn).parameters
        except (TypeError, ValueError):
            return None
        for key in ("bypass_stale_cooldown", "ignore_stale_cooldown"):
            if key in params:
                return key
        return None

    def _resolve_proactive_cooldown_seconds(
        self,
        *,
        api: Any,
        application: Any,
        target_ctx: Any,
        at: datetime,
        auto_origin: Mapping[str, Any] | None = None,
        prefs: Any = None,
    ) -> float:
        """Resolve the companion's mutual proactive cooldown duration in seconds (default 3600s)."""
        proactive_svc = getattr(application, "proactive", None)
        if prefs is None and proactive_svc is not None:
            prefs_svc = getattr(proactive_svc, "preferences", None)
            read_fn = getattr(prefs_svc, "read", None) if prefs_svc is not None else None
            if callable(read_fn):
                try:
                    out = read_fn(target_ctx, observed_at=at)
                    if getattr(out, "is_success", False):
                        prefs = out.unwrap()
                    elif not hasattr(out, "is_success") and out is not None:
                        prefs = out
                except Exception:
                    prefs = None

        if prefs is not None:
            svc_mod = self._import_v2_module(api, "proactive.service") if api is not None else None
            cross_fn = getattr(svc_mod, "cross_trigger_cooldown", None) if svc_mod is not None else None
            if callable(cross_fn):
                try:
                    td = cross_fn(prefs, dict(auto_origin) if isinstance(auto_origin, Mapping) else None)
                    if isinstance(td, timedelta):
                        return max(0.0, float(td.total_seconds()))
                except Exception:
                    pass
            rhythm_mod = self._import_v2_module(api, "proactive.rhythm") if api is not None else None
            base_fn = getattr(rhythm_mod, "base_interval_seconds", None) if rhythm_mod is not None else None
            if callable(base_fn):
                try:
                    sec = float(base_fn(prefs))
                    if sec >= 0.0:
                        return sec
                except Exception:
                    pass
            pvals = getattr(prefs, "values", None)
            if isinstance(pvals, Mapping):
                for key in (
                    "contact_cooldown_minutes",
                    "min_interval_minutes",
                    "proactive_interval_minutes",
                    "interval_minutes",
                ):
                    raw = pvals.get(key)
                    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
                        return float(raw) * 60.0
        return 3600.0

    @staticmethod
    def _read_proactive_preferences_sync(
        application: Any,
        target_ctx: Any,
        at: datetime,
    ) -> Any:
        """Read-only helper fetching `ContactPreferences` from `application.proactive.preferences`."""
        proactive_svc = getattr(application, "proactive", None) if application is not None else None
        prefs_svc = getattr(proactive_svc, "preferences", None) if proactive_svc is not None else None
        read_fn = getattr(prefs_svc, "read", None) if prefs_svc is not None else None
        if not callable(read_fn):
            return None
        try:
            out = read_fn(target_ctx, observed_at=at)
        except TypeError:
            try:
                out = read_fn(target_ctx)
            except Exception:
                return None
        except Exception:
            return None
        if getattr(out, "is_success", False):
            try:
                return out.unwrap()
            except Exception:
                return getattr(out, "value", None)
        if not hasattr(out, "is_success") and out is not None:
            return out
        return None

    @staticmethod
    def _extract_kill_switch_reason(prefs: Any) -> str | None:
        """Return a non-empty kill-switch reason if master/automatic proactive contact is disabled."""
        if prefs is None:
            return None
        for fn_name in ("kill_switch_reason", "automatic_reason"):
            fn = getattr(prefs, fn_name, None)
            if callable(fn):
                try:
                    reason = fn()
                    if isinstance(reason, str) and reason.strip():
                        return reason.strip()
                except Exception:
                    pass
        master_fn = getattr(prefs, "master_disabled", None)
        if callable(master_fn):
            try:
                if bool(master_fn()):
                    return "proactive_disabled"
            except Exception:
                pass
        for layer in (getattr(prefs, "values", None), getattr(prefs, "local_values", None)):
            if not isinstance(layer, Mapping):
                continue
            if layer.get("enabled") is False:
                return "proactive_disabled"
            if str(layer.get("proactive_intensity_preset") or "").strip().lower() == "off":
                return "contact_intensity_off"
            if layer.get("automatic_enabled") is False:
                return "contact_automatic_disabled"
        return None

    async def _check_proactive_kill_switch(
        self,
        *,
        application: Any,
        target_ctx: Any,
        at: datetime,
    ) -> str | None:
        """Read-only async check preventing unanchored retries from bypassing companion kill switches."""
        runtime = getattr(application, "runtime", None) if application is not None else None

        def _probe() -> str | None:
            prefs = self._read_proactive_preferences_sync(application, target_ctx, at)
            return self._extract_kill_switch_reason(prefs)

        try:
            return await self._run_read_only(runtime, _probe)
        except Exception as exc:
            logger.debug("_check_proactive_kill_switch skipped: %s", exc)
            return None

    @staticmethod
    def _has_inflight_proactive_contact_sync(
        *,
        proactive_svc: Any,
        runtime: Any,
        target_ctx: Any,
        at: datetime,
    ) -> bool:
        """Read-only check whether ANY proactive contact is currently in flight (window or linked group)."""
        # 1A. Linked-group in-flight guard (`group_has_inflight_contact`)
        if proactive_svc is not None:
            linked_fn = getattr(proactive_svc, "_linked_group_contexts", None)
            if callable(linked_fn):
                try:
                    linked = linked_fn(target_ctx)
                    if isinstance(linked, tuple) and len(linked) == 3:
                        coordinator, linked_group, group_contexts = linked
                        if linked_group is not None and coordinator is not None:
                            gh_fn = getattr(coordinator, "group_has_inflight_contact", None)
                            if callable(gh_fn):
                                try:
                                    if bool(gh_fn(group_contexts, at=at, contacts=proactive_svc)):
                                        return True
                                except TypeError:
                                    if bool(gh_fn(group_contexts, at=at)):
                                        return True
                except Exception as exc:
                    logger.debug("linked group_has_inflight_contact probe skipped: %s", exc)

            direct_gh = getattr(proactive_svc, "group_has_inflight_contact", None)
            if callable(direct_gh):
                try:
                    if bool(direct_gh(target_ctx, at)):
                        return True
                except TypeError:
                    try:
                        if bool(direct_gh(target_ctx)):
                            return True
                    except Exception:
                        pass
                except Exception as exc:
                    logger.debug("proactive.group_has_inflight_contact probe skipped: %s", exc)

            # 1B. Window-level in-flight guard (`has_inflight_contact` returns stage str / bool / None)
            inflight_fn = getattr(proactive_svc, "has_inflight_contact", None)
            if callable(inflight_fn):
                try:
                    if bool(inflight_fn(target_ctx, at)):
                        return True
                except TypeError:
                    try:
                        if bool(inflight_fn(target_ctx)):
                            return True
                    except Exception:
                        pass
                except Exception as exc:
                    logger.debug("proactive.has_inflight_contact probe skipped: %s", exc)

        # 1C. Direct read-only SQLite fallback for unexpired in-flight deliveries & non-terminal tasks
        origin_key = str(getattr(target_ctx, "key", "") or "").strip()
        if runtime is None or not origin_key:
            return False

        now_utc = _ensure_utc(at)
        inflight_delivery_sql = (
            "SELECT json_extract(d.request_json, '$.deadline_at') AS deadline_at "
            "FROM proactive_contacts c "
            "JOIN background_deliveries d "
            "  ON json_extract(d.request_json, '$.source_ref') = c.contact_id "
            "WHERE c.origin_key = ? AND d.owner = 'proactive.contact' "
            "  AND d.state IN ('pending', 'dispatched', 'accepted', 'unknown') "
            "  AND COALESCE(json_extract(c.record_json, '$.administrator_test'), 0) = 0 "
            "ORDER BY COALESCE(julianday(json_extract(d.request_json, '$.deadline_at')), 1e99) DESC "
            "LIMIT 20"
        )
        inflight_task_sql = (
            "SELECT task_id FROM execution_tasks "
            "WHERE origin_key = ? "
            "  AND kind IN ('proactive.plan', 'proactive.compose', 'proactive.judge') "
            "  AND task_id NOT LIKE 'diagnostic%' "
            "  AND state NOT IN ("
            "      'succeeded', 'failed', 'uncertain', 'cancelled', 'canceled', "
            "      'expired', 'dead_letter', 'skipped', 'aborted'"
            "  ) "
            "LIMIT 1"
        )
        inflight_linked_sql = (
            "SELECT json_extract(value, '$.at') AS at_ts "
            "FROM runtime_metadata "
            "WHERE key >= 'account-link-delivery:' AND key < 'account-link-delivery;' "
            "  AND json_valid(value) "
            "  AND json_extract(value, '$.target_key') = ? "
            "  AND json_extract(value, '$.source_key') != ? "
            "  AND json_extract(value, '$.state') IN "
            "      ('dispatching', 'dispatched', 'accepted', 'unknown', 'pending') "
            "  AND (julianday(json_extract(value, '$.at')) IS NULL "
            "       OR julianday(json_extract(value, '$.at')) <= julianday(?)) "
            "  AND NOT EXISTS ("
            "      SELECT 1 FROM proactive_contacts c "
            "      WHERE c.contact_id = json_extract(runtime_metadata.value, '$.logical_key') "
            "        AND COALESCE(json_extract(c.record_json, '$.administrator_test'), 0) = 1"
            "  ) "
            "ORDER BY COALESCE(julianday(json_extract(value, '$.at')), 1e99) DESC "
            "LIMIT 20"
        )
        linked_inflight_cutoff = now_utc - timedelta(hours=6)
        now_iso_inflight = now_utc.isoformat()

        def _extract_col(row: Any, key: str, idx: int = 0) -> Any:
            if row is None:
                return None
            if isinstance(row, Mapping):
                return row.get(key)
            if isinstance(row, (tuple, list)):
                return row[idx] if len(row) > idx else None
            try:
                return row[key]
            except Exception:
                try:
                    return row[idx]
                except Exception:
                    return row

        def _has_active_delivery(rows: Sequence[Any]) -> bool:
            for row in rows:
                if row is None:
                    continue
                deadline = _parse_utc_datetime(_extract_col(row, "deadline_at", 0))
                # If deadline_at is absent (minimal schema/row), treat as active in-flight conservatively.
                if deadline is None or deadline > now_utc:
                    return True
            return False

        def _has_active_linked_delivery(rows: Sequence[Any]) -> bool:
            for row in rows:
                if row is None:
                    continue
                at_ts = _parse_utc_datetime(_extract_col(row, "at_ts", 0))
                if at_ts is None or (linked_inflight_cutoff < at_ts <= now_utc):
                    return True
            return False

        def _query_rows(conn_or_rt: Any, sql: str, params: tuple[Any, ...]) -> list[Any]:
            if callable(getattr(conn_or_rt, "execute", None)):
                return list(conn_or_rt.execute(sql, params).fetchall())
            read_all = getattr(conn_or_rt, "read_all", None)
            if callable(read_all):
                return list(read_all(sql, params) or ())
            read_one = getattr(conn_or_rt, "read_one", None)
            if callable(read_one):
                one = read_one(sql, params)
                return [one] if one is not None else []
            return []

        ro_ctx = getattr(runtime, "read_only_snapshot", None)
        if callable(ro_ctx):
            try:
                with ro_ctx() as conn:
                    if conn is not None:
                        try:
                            if _has_active_delivery(_query_rows(conn, inflight_delivery_sql, (origin_key,))):
                                return True
                        except Exception:
                            pass
                        try:
                            if _query_rows(conn, inflight_task_sql, (origin_key,)):
                                return True
                        except Exception:
                            pass
                        try:
                            if _has_active_linked_delivery(
                                _query_rows(conn, inflight_linked_sql, (origin_key, origin_key, now_iso_inflight))
                            ):
                                return True
                        except Exception:
                            pass
                        return False
            except Exception:
                pass

        try:
            if _has_active_delivery(_query_rows(runtime, inflight_delivery_sql, (origin_key,))):
                return True
        except Exception:
            pass
        try:
            if _query_rows(runtime, inflight_task_sql, (origin_key,)):
                return True
        except Exception:
            pass
        try:
            if _has_active_linked_delivery(
                _query_rows(runtime, inflight_linked_sql, (origin_key, origin_key, now_iso_inflight))
            ):
                return True
        except Exception:
            pass
        return False

    async def has_recent_delivered_contact(
        self,
        *,
        application: Any,
        target_ctx: Any,
        at: datetime,
        api: Any = None,
        auto_origin: Mapping[str, Any] | None = None,
        cooldown_s: float | None = None,
    ) -> bool | None:
        """Read-only check whether a companion proactive contact is in flight or ACTUALLY delivered within cooldown.

        Returns:
        - `True`: an in-flight proactive contact exists (window or linked group), OR a confirmed
          `state='delivered'` contact (direct or cross-account `account-link-delivery:`) exists inside cooldown.
        - `False`: delivery ledger/snapshot verified ZERO in-flight and ZERO confirmed deliveries inside the window
          (e.g., cooldown was falsely tripped by a failed/crashed `proactive.compose` task).
        - `None`: legacy/minimal companion mock exposes no delivery ledger or rhythm snapshot
          (callers should preserve fail-safe backward compatibility).
        """
        proactive_svc = getattr(application, "proactive", None) if application is not None else None
        runtime = getattr(application, "runtime", None) if application is not None else None

        def _probe() -> bool | None:
            # 0. Strict in-flight mutual exclusion (window, linked group, and SQLite pending/dispatched/running).
            if self._has_inflight_proactive_contact_sync(
                proactive_svc=proactive_svc,
                runtime=runtime,
                target_ctx=target_ctx,
                at=at,
            ):
                return True

            prefs = self._read_proactive_preferences_sync(application, target_ctx, at)

            eff_cooldown_s = (
                max(0.0, float(cooldown_s))
                if cooldown_s is not None
                else self._resolve_proactive_cooldown_seconds(
                    api=api,
                    application=application,
                    target_ctx=target_ctx,
                    at=at,
                    auto_origin=auto_origin,
                    prefs=prefs,
                )
            )
            if eff_cooldown_s <= 0.0:
                return False

            # 1. Prefer explicit delivered-only cooldown API if exposed.
            for fn_name in ("recent_delivered_cooldown_blocking", "recent_delivered_contact_blocking"):
                fn = getattr(proactive_svc, fn_name, None) if proactive_svc is not None else None
                if callable(fn):
                    try:
                        return bool(fn(target_ctx, at, timedelta(seconds=eff_cooldown_s)))
                    except Exception:
                        pass

            # 2. Prefer `proactive.budget.rhythm_snapshot()` (strictly queries `d.state = 'delivered'` + linked accounts).
            budget_svc = getattr(proactive_svc, "budget", None) if proactive_svc is not None else None
            rhythm_fn = getattr(budget_svc, "rhythm_snapshot", None) if budget_svc is not None else None
            if callable(rhythm_fn) and prefs is not None:
                try:
                    snap = rhythm_fn(target_ctx, prefs, at)
                    if isinstance(snap, Mapping):
                        if "seconds_since_last_delivery" in snap:
                            sec = snap.get("seconds_since_last_delivery")
                            if sec is None:
                                return False
                            if isinstance(sec, (int, float)) and not isinstance(sec, bool):
                                return 0.0 <= float(sec) < eff_cooldown_s
                        if "minutes_since_last_delivery" in snap:
                            mins = snap.get("minutes_since_last_delivery")
                            if mins is None:
                                return False
                            if isinstance(mins, (int, float)) and not isinstance(mins, bool):
                                return 0.0 <= float(mins) * 60.0 < eff_cooldown_s
                except Exception as exc:
                    logger.debug("rhythm_snapshot() delivered-cooldown probe skipped: %s", exc)

            # 3. Direct read-only SQLite probe over `proactive_contacts` + `background_deliveries`
            #    AND cross-account `runtime_metadata` (`account-link-delivery:`), comparing parsed
            #    canonical UTC datetimes so 'Z' suffixes and non-UTC offsets never miscompare.
            origin_key = str(getattr(target_ctx, "key", "") or "").strip()
            if runtime is None or not origin_key:
                return None

            now_utc = _ensure_utc(at)
            cutoff_utc = now_utc - timedelta(seconds=eff_cooldown_s)
            now_iso = now_utc.isoformat()
            delivered_base_sql = (
                "SELECT d.delivered_at FROM proactive_contacts c "
                "JOIN background_deliveries d "
                "  ON json_extract(d.request_json, '$.source_ref') = c.contact_id "
                "WHERE c.origin_key = ? AND d.owner = 'proactive.contact' "
                "  AND d.state = 'delivered' "
                "  AND d.delivered_at IS NOT NULL "
                "  AND COALESCE(json_extract(c.record_json, '$.administrator_test'), 0) = 0 "
                "  AND (julianday(d.delivered_at) IS NULL OR julianday(d.delivered_at) <= julianday(?)) "
                "ORDER BY COALESCE(julianday(d.delivered_at), -1e99) DESC, d.delivered_at DESC "
            )
            params = (origin_key, now_iso)
            linked_delivery_sql = (
                "SELECT json_extract(value, '$.at') AS at_ts, "
                "       json_extract(value, '$.state') AS state "
                "FROM runtime_metadata "
                "WHERE key >= 'account-link-delivery:' AND key < 'account-link-delivery;' "
                "  AND json_valid(value) "
                "  AND json_extract(value, '$.target_key') = ? "
                "  AND json_extract(value, '$.source_key') != ? "
                "  AND json_extract(value, '$.state') IN "
                "      ('delivered', 'dispatching', 'dispatched', 'accepted', 'unknown', 'pending') "
                "  AND (julianday(json_extract(value, '$.at')) IS NULL "
                "       OR julianday(json_extract(value, '$.at')) <= julianday(?)) "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM proactive_contacts c "
                "      WHERE c.contact_id = json_extract(runtime_metadata.value, '$.logical_key') "
                "        AND COALESCE(json_extract(c.record_json, '$.administrator_test'), 0) = 1"
                "  ) "
                "ORDER BY COALESCE(julianday(json_extract(value, '$.at')), -1e99) DESC, "
                "         json_extract(value, '$.at') DESC "
            )
            linked_params = (origin_key, origin_key, now_iso)

            def _extract_delivered_ts(row: Any) -> datetime | None:
                if row is None:
                    return None
                if isinstance(row, Mapping):
                    raw_ts = row.get("delivered_at")
                elif isinstance(row, (tuple, list)):
                    raw_ts = row[0] if row else None
                else:
                    try:
                        raw_ts = row["delivered_at"]
                    except Exception:
                        try:
                            raw_ts = row[0]
                        except Exception:
                            raw_ts = row
                return _parse_utc_datetime(raw_ts)

            def _any_in_window(rows: Sequence[Any]) -> bool:
                for row in rows:
                    ts = _extract_delivered_ts(row)
                    if ts is not None and cutoff_utc < ts <= now_utc:
                        return True
                return False

            def _any_linked_in_window(rows: Sequence[Any]) -> bool:
                for row in rows:
                    if row is None:
                        continue
                    if isinstance(row, Mapping):
                        raw_ts = row.get("at_ts")
                        raw_state = row.get("state")
                    elif isinstance(row, (tuple, list)):
                        raw_ts = row[0] if len(row) > 0 else None
                        raw_state = row[1] if len(row) > 1 else None
                    else:
                        try:
                            raw_ts = row["at_ts"]
                            raw_state = row["state"]
                        except Exception:
                            raw_ts = row[0] if len(row) > 0 else None
                            raw_state = row[1] if len(row) > 1 else None
                    state_low = str(raw_state or "").strip().lower()
                    ts = _parse_utc_datetime(raw_ts)
                    if state_low == "delivered":
                        if ts is not None and cutoff_utc < ts <= now_utc:
                            return True
                    elif state_low in ("dispatching", "dispatched", "accepted", "unknown", "pending"):
                        if ts is None or cutoff_utc < ts <= now_utc:
                            return True
                return False

            def _check_linked_rows(conn_or_rt: Any) -> bool:
                try:
                    if callable(getattr(conn_or_rt, "execute", None)):
                        lrows = conn_or_rt.execute(linked_delivery_sql + "LIMIT 20", linked_params).fetchall()
                        return _any_linked_in_window(lrows)
                    read_all = getattr(conn_or_rt, "read_all", None)
                    if callable(read_all):
                        lrows = read_all(linked_delivery_sql + "LIMIT 20", linked_params) or ()
                        return _any_linked_in_window(lrows)
                    read_one = getattr(conn_or_rt, "read_one", None)
                    if callable(read_one):
                        lrow = read_one(linked_delivery_sql + "LIMIT 1", linked_params)
                        return _any_linked_in_window([lrow] if lrow is not None else [])
                except Exception:
                    return False
                return False

            try:
                ro_ctx = getattr(runtime, "read_only_snapshot", None)
                if callable(ro_ctx):
                    with ro_ctx() as conn:
                        if conn is not None and callable(getattr(conn, "execute", None)):
                            rows = conn.execute(delivered_base_sql + "LIMIT 20", params).fetchall()
                            if _any_in_window(rows):
                                return True
                            return _check_linked_rows(conn)
                read_all = getattr(runtime, "read_all", None)
                if callable(read_all):
                    rows = read_all(delivered_base_sql + "LIMIT 20", params) or ()
                    if _any_in_window(rows):
                        return True
                    return _check_linked_rows(runtime)
                read_one = getattr(runtime, "read_one", None)
                if callable(read_one):
                    row = read_one(delivered_base_sql + "LIMIT 1", params)
                    if _any_in_window([row] if row is not None else []):
                        return True
                    return _check_linked_rows(runtime)
            except Exception as exc:
                logger.debug("SQLite delivered-cooldown probe skipped: %s", exc)
                return None
            return None

        try:
            return await self._run_read_only(runtime, _probe)
        except Exception as exc:
            logger.debug("has_recent_delivered_contact failed: %s", exc)
            return None

    @staticmethod
    def _check_proactive_denied(application: Any, target_ctx: Any, at: datetime) -> bool:
        fn = application.proactive.proactive_denied
        try:
            return bool(fn(target_ctx, at=at))
        except TypeError:
            return bool(fn(target_ctx))

    @staticmethod
    async def _resolve_role_instruction(
        *,
        api: Any,
        application: Any,
        target_ctx: Any,
    ) -> str:
        controller = getattr(api, "controller", None)
        native_ext = getattr(controller, "native_extensions", None) if controller is not None else None
        persona_guard = getattr(native_ext, "persona_guard", None) if native_ext is not None else None
        if callable(persona_guard):
            try:
                persona = persona_guard(target_ctx.scope, target_ctx.role_binding)
                if inspect.isawaitable(persona):
                    persona = await persona
                if isinstance(persona, Mapping):
                    prompt = str(persona.get("prompt") or "").strip()
                    if prompt:
                        return prompt
            except Exception as exc:
                logger.warning("persona_guard() failed, trying contact_schedule fallback: %s", exc)

        schedule = getattr(application, "contact_schedule", None)
        latest_fn = getattr(schedule, "latest_conversation", None) if schedule is not None else None
        if callable(latest_fn):
            try:
                latest = latest_fn(target_ctx)
                if inspect.isawaitable(latest):
                    latest = await latest
                raw_prompt = _extract_field(latest, "role_instruction")
                if isinstance(raw_prompt, str) and raw_prompt.strip():
                    return raw_prompt.strip()
            except Exception as exc:
                logger.warning("contact_schedule.latest_conversation() fallback failed: %s", exc)

        return ""

    @staticmethod
    def _is_context_reset_error(exc: BaseException) -> bool:
        """Return True when `schedule._origin()` failed due to `/reset` or window reset."""
        tokens = (
            "conversation_context_reset",
            "window_reset",
            "context_reset",
            "precedes this window's reset",
            "contact_input_unavailable",
            "native_turn_input_unavailable",
        )
        code = str(getattr(exc, "code", "") or "").strip().lower()
        msg = str(exc or "").strip().lower()
        combined = f"{code} {msg}"
        return any(tok in combined for tok in tokens)

    @staticmethod
    def _compute_companion_role_hash(
        role_instruction: str,
        *,
        digest_fn: Any = None,
    ) -> str:
        """Compute `private_companion`-compatible `role_hash` (`digest(role_instruction)`)."""
        if callable(digest_fn):
            try:
                hashed = digest_fn(role_instruction)
                if isinstance(hashed, str) and hashed.strip():
                    return hashed.strip()
            except Exception:
                pass
        exec_models = sys.modules.get("companion_v2.execution.models")
        mod_digest = getattr(exec_models, "digest", None) if exec_models is not None else None
        if callable(mod_digest):
            try:
                hashed = mod_digest(role_instruction)
                if isinstance(hashed, str) and hashed.strip():
                    return hashed.strip()
            except Exception:
                pass
        encoded = json.dumps(
            role_instruction,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @classmethod
    async def _resolve_bound_role_origin(
        cls,
        *,
        schedule: Any,
        target_ctx: Any,
        at: Any,
        fallback_role_instruction: str,
        digest_fn: Any = None,
        reason: str = "context_reset",
    ) -> tuple[dict[str, Any] | None, str]:
        """Fall back to a persona-anchored `bound_role` origin when no post-reset turn exists."""
        # 1. Prefer an explicit schedule origin helper if exposed by private_companion
        #    (e.g. `bound_role_origin(target_ctx, at, extension_id="video_watch")`).
        for helper_name in ("bound_role_origin", "extension_origin"):
            helper_fn = getattr(schedule, helper_name, None)
            if not callable(helper_fn):
                continue
            try:
                res = None
                called = False
                for call_args, call_kwargs in (
                    ((target_ctx, at), {"extension_id": "video_watch"}),
                    ((target_ctx, at), {}),
                    ((target_ctx,), {}),
                ):
                    try:
                        res = helper_fn(*call_args, **call_kwargs)
                        called = True
                        break
                    except TypeError:
                        continue
                if not called:
                    continue
                if inspect.isawaitable(res):
                    res = await res
                origin_obj: Any = None
                accepted_role: Any = None
                if isinstance(res, (tuple, list)) and len(res) >= 2:
                    origin_obj, second = res[0], res[1]
                    if isinstance(second, str):
                        accepted_role = second
                    else:
                        accepted_role = _extract_field(second, "role_instruction", "instruction")
                elif isinstance(res, Mapping):
                    origin_obj = res
                    accepted_role = fallback_role_instruction
                if isinstance(origin_obj, Mapping) and (
                    origin_obj.get("bound_role") or origin_obj.get("batch_id")
                ):
                    if isinstance(accepted_role, str) and accepted_role.strip():
                        if len(accepted_role) <= MAX_ROLE_INSTRUCTION_CHARS:
                            logger.info(
                                "Resolved private_companion %s fallback origin after %s.",
                                helper_name,
                                reason,
                            )
                            return dict(origin_obj), accepted_role
                        logger.debug(
                            "private_companion %s role_instruction (%d chars) exceeds %d; falling back.",
                            helper_name,
                            len(accepted_role),
                            MAX_ROLE_INSTRUCTION_CHARS,
                        )
                        return None, fallback_role_instruction
            except Exception as exc:
                logger.debug(
                    "private_companion schedule.%s() fallback failed: %s",
                    helper_name,
                    exc,
                )

        # 2. Fall back cleanly to `schedule.bound_role(target_ctx, at)` (returns `(instruction, guard)`).
        bound_role_fn = getattr(schedule, "bound_role", None)
        if not callable(bound_role_fn):
            return None, fallback_role_instruction

        ctx_key = str(getattr(target_ctx, "key", "") or "").strip()
        if not ctx_key:
            return None, fallback_role_instruction

        try:
            try:
                bound_res = bound_role_fn(target_ctx, at)
            except TypeError:
                bound_res = bound_role_fn(target_ctx)
            if inspect.isawaitable(bound_res):
                bound_res = await bound_res

            accepted_role = ""
            if isinstance(bound_res, (tuple, list)) and len(bound_res) >= 1:
                first = bound_res[0]
                if isinstance(first, str):
                    accepted_role = first
                else:
                    raw = _extract_field(first, "role_instruction", "instruction")
                    accepted_role = raw if isinstance(raw, str) else ""
            elif isinstance(bound_res, Mapping):
                raw = _extract_field(bound_res, "role_instruction", "instruction")
                accepted_role = raw if isinstance(raw, str) else ""
            elif isinstance(bound_res, str):
                accepted_role = bound_res

            if not accepted_role or not accepted_role.strip():
                return None, fallback_role_instruction
            if len(accepted_role) > MAX_ROLE_INSTRUCTION_CHARS:
                logger.debug(
                    "Bound role_instruction (%d chars) exceeds %d; falling back to unanchored contact.",
                    len(accepted_role),
                    MAX_ROLE_INSTRUCTION_CHARS,
                )
                return None, fallback_role_instruction

            role_hash = cls._compute_companion_role_hash(accepted_role, digest_fn=digest_fn)
            origin_dict: dict[str, Any] = {
                "bound_role": ctx_key,
                "role_hash": role_hash,
            }

            # Verify compatibility with `schedule.validate_origin` if exposed so older builds that
            # reject bare `bound_role` dicts without an event marker degrade cleanly instead of
            # failing admission with `contact_role_event_invalid`.
            validate_fn = getattr(schedule, "validate_origin", None)
            if callable(validate_fn):
                accepted_origin: dict[str, Any] | None = None
                for candidate in (
                    {**origin_dict, "external_extension_event": {"extension_id": "video_watch"}},
                    origin_dict,
                ):
                    try:
                        vres = validate_fn(target_ctx, candidate, at)
                        if inspect.isawaitable(vres):
                            await vres
                        accepted_origin = candidate
                        break
                    except Exception:
                        continue
                if accepted_origin is None:
                    logger.debug(
                        "private_companion schedule.validate_origin rejected bound_role fallback; passing None."
                    )
                    return None, accepted_role
                origin_dict = accepted_origin

            logger.info(
                "Resolved private_companion bound_role fallback origin after %s (target=%s).",
                reason,
                redact_identifier(ctx_key),
            )
            # Preserve exact unmodified string so digest(role_instruction) == origin["role_hash"].
            return origin_dict, accepted_role
        except Exception as exc:
            logger.debug(
                "Could not resolve private_companion bound_role fallback origin: %s",
                exc,
            )
            return None, fallback_role_instruction

    @classmethod
    async def _resolve_automatic_origin(
        cls,
        *,
        application: Any,
        target_ctx: Any,
        at: Any,
        fallback_role_instruction: str,
        digest_fn: Any = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Resolve conversation-anchored `automatic_origin` and exact accepted `role_instruction`.

        Stock `private_companion v7.5.8+` requires an anchored `origin` (`batch_id` or `bound_role`)
        when `enable_llm_proactive_persona_judge` is enabled, and verifies
        `automatic_origin["role_hash"] == digest(role_instruction)`. When no post-reset conversation
        turn exists or `schedule._origin()` raises `conversation_context_reset` / window reset,
        cleanly falls back to `schedule.bound_role()` so proactive shares keep working after `/reset`.
        """
        schedule = getattr(application, "contact_schedule", None) or getattr(
            getattr(application, "proactive", None), "schedule", None
        )
        if schedule is None:
            return None, fallback_role_instruction

        latest_fn = getattr(schedule, "latest_conversation", None)
        origin_fn = getattr(schedule, "_origin", None)
        if not callable(latest_fn) or not callable(origin_fn):
            return await cls._resolve_bound_role_origin(
                schedule=schedule,
                target_ctx=target_ctx,
                at=at,
                fallback_role_instruction=fallback_role_instruction,
                digest_fn=digest_fn,
                reason="schedule_origin_unavailable",
            )

        try:
            latest = latest_fn(target_ctx)
            if inspect.isawaitable(latest):
                latest = await latest
            if latest is None:
                return await cls._resolve_bound_role_origin(
                    schedule=schedule,
                    target_ctx=target_ctx,
                    at=at,
                    fallback_role_instruction=fallback_role_instruction,
                    digest_fn=digest_fn,
                    reason="no_conversation_turn",
                )

            batch_id = _extract_field(latest, "batch_id", "turn_id")
            if batch_id is None or not str(batch_id).strip():
                return await cls._resolve_bound_role_origin(
                    schedule=schedule,
                    target_ctx=target_ctx,
                    at=at,
                    fallback_role_instruction=fallback_role_instruction,
                    digest_fn=digest_fn,
                    reason="missing_batch_id",
                )

            origin_res = origin_fn(target_ctx, batch_id, at)
            if inspect.isawaitable(origin_res):
                origin_res = await origin_res
            if not isinstance(origin_res, (tuple, list)) or len(origin_res) < 2:
                return None, fallback_role_instruction

            origin_obj, latest_batch = origin_res[0], origin_res[1]
            if not isinstance(origin_obj, Mapping):
                return None, fallback_role_instruction
            origin_batch_id = origin_obj.get("batch_id")
            if origin_batch_id is None or not str(origin_batch_id).strip():
                return None, fallback_role_instruction

            accepted_role = _extract_field(latest_batch, "role_instruction")
            if not isinstance(accepted_role, str) or not accepted_role.strip():
                return None, fallback_role_instruction
            if len(accepted_role) > MAX_ROLE_INSTRUCTION_CHARS:
                logger.debug(
                    "Accepted batch role_instruction (%d chars) exceeds %d; falling back to unanchored contact.",
                    len(accepted_role),
                    MAX_ROLE_INSTRUCTION_CHARS,
                )
                return None, fallback_role_instruction

            # Preserve exact unmodified string so digest(role_instruction) == origin["role_hash"].
            return dict(origin_obj), accepted_role
        except Exception as exc:
            if cls._is_context_reset_error(exc):
                return await cls._resolve_bound_role_origin(
                    schedule=schedule,
                    target_ctx=target_ctx,
                    at=at,
                    fallback_role_instruction=fallback_role_instruction,
                    digest_fn=digest_fn,
                    reason="conversation_context_reset",
                )
            logger.debug(
                "Could not resolve private_companion automatic_origin (falling back to None): %s",
                exc,
            )
            return None, fallback_role_instruction

    async def _submit_via_path_1b(
        self,
        *,
        digest: Any,
        reason: str,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
        share_copy_provider_id: str = "",
    ) -> ShareOutcome:
        """Standalone fallback using AstrBot Context.llm_generate + Context.send_message."""
        ctx = self.context
        if ctx is None or not callable(getattr(ctx, "send_message", None)):
            return ShareOutcome(
                accepted=False,
                channel="standalone",
                reason="astrbot_context_unavailable",
            )

        target_umos = [
            umo
            for umo in self.config.standalone_fallback_umos
            if self._matches_umo_platform_filter(umo, platform_filter)
        ]
        if not target_umos:
            return ShareOutcome(
                accepted=False,
                channel="standalone",
                reason=f"no_standalone_umo_for_platform:{_normalize_platform_filter(platform_filter) or 'all'}",
            )

        canonical_url = _digest_canonical_url(digest)

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        failed = 0

        for umo in target_umos:
            redacted = redact_identifier(umo)
            try:
                text = await self._compose_standalone_message(
                    umo=umo,
                    digest=digest,
                    canonical_url=canonical_url,
                    reason=reason,
                    include_url=include_url,
                    extra_context_note=extra_context_note,
                    share_copy_provider_id=share_copy_provider_id,
                )
                chain = self._build_plain_chain(text)
                sent = await ctx.send_message(umo, chain)
                if sent is False:
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="standalone",
                            accepted=False,
                            reason="platform_not_found",
                        )
                    )
                else:
                    delivered += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="standalone",
                            accepted=True,
                            reason="ok",
                        )
                    )
            except Exception as exc:
                logger.exception("Standalone Path 1B share failed for %s", redacted)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="standalone",
                        accepted=False,
                        reason=f"standalone_error:{type(exc).__name__}",
                    )
                )

        return ShareOutcome(
            accepted=delivered > 0,
            channel="standalone",
            reason="ok" if delivered > 0 else (outcomes[0].reason if outcomes else "standalone_failed"),
            delivered_count=delivered,
            failed_count=failed,
            outcomes=outcomes,
        )

    async def _compose_standalone_message(
        self,
        *,
        umo: str,
        digest: Any,
        canonical_url: str,
        reason: str,
        include_url: bool = True,
        extra_context_note: str = "",
        share_copy_provider_id: str = "",
    ) -> str:
        platform_cn = _platform_cn_name(_digest_platform(digest))
        ctx = self.context
        llm_generate = getattr(ctx, "llm_generate", None)
        if callable(llm_generate):
            provider_id = await self._resolve_standalone_provider_id(
                umo,
                share_copy_provider_id=share_copy_provider_id,
            )
            if provider_id:
                url_rule = (
                    "并在末尾保留原链接。"
                    if include_url
                    else "无需在文案中重复附上链接。"
                )
                prompt = (
                    f"请根据以下已经看过的{platform_cn}作品信息，写一条自然、简短（80字以内）的中文分享消息，{url_rule}"
                    "不要编造未提及的内容。\n\n"
                    f"{digest.to_prompt_block(max_chars=1200)}"
                )
                if include_url:
                    prompt += f"\n链接：{canonical_url}"
                if reason.strip():
                    prompt += f"\n分享理由：{reason.strip()}"
                if extra_context_note.strip():
                    prompt += f"\n同步语境：{extra_context_note.strip()}"
                recorder = getattr(self, "usage_recorder", None) or getattr(self, "store", None)
                digest_platform = _digest_platform(digest)
                digest_mkey = str(getattr(digest, "media_key", "") or "").strip()
                t0 = time.perf_counter()
                try:
                    try:
                        resp = await llm_generate(
                            chat_provider_id=provider_id,
                            prompt=prompt,
                            system_prompt=f"你正在像朋友一样分享一条刚刷到的有趣{platform_cn}作品，语气自然简洁。",
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        latency_ms = int(round((time.perf_counter() - t0) * 1000))
                        await _safe_record_llm_call(
                            recorder,
                            scene="proactive_share",
                            call_kind="llm",
                            provider_id=provider_id,
                            model_name=_resolve_llm_model_name(ctx, provider_id),
                            response=None,
                            latency_ms=latency_ms,
                            status="error",
                            error_type=type(exc).__name__,
                            platform=digest_platform,
                            media_key=digest_mkey,
                        )
                        raise
                    latency_ms = int(round((time.perf_counter() - t0) * 1000))
                    await _safe_record_llm_call(
                        recorder,
                        scene="proactive_share",
                        call_kind="llm",
                        provider_id=provider_id,
                        model_name=_resolve_llm_model_name(ctx, provider_id, resp=resp),
                        response=resp,
                        latency_ms=latency_ms,
                        status="ok",
                        platform=digest_platform,
                        media_key=digest_mkey,
                    )
                    generated = str(getattr(resp, "completion_text", None) or "").strip()
                    if generated:
                        if include_url and canonical_url not in generated:
                            generated = f"{generated}\n{canonical_url}"
                        return generated
                except Exception as exc:
                    logger.warning("Standalone llm_generate failed; falling back to template: %s", exc)

        media_id = _digest_media_id(digest)
        title = getattr(digest, "title_or_desc", "") or getattr(digest, "summary", "") or f"作品 {media_id}"
        author_name = str(getattr(digest, "author_name", "") or "")
        author = f"@{author_name} " if author_name else ""
        snippet = str(getattr(digest, "summary", "") or title)
        base = f"刚刷到一条挺有意思的{platform_cn}：{author}{snippet[:180]}"
        return f"{base}\n{canonical_url}" if include_url else base

    async def _resolve_standalone_provider_id(
        self,
        umo: str,
        *,
        share_copy_provider_id: str = "",
    ) -> str:
        """Resolve standalone share copy LLM via unified slot router (conversation model default, never vision-first)."""
        slot_val = (
            str(share_copy_provider_id or "").strip()
            or str(getattr(self.config, "share_copy_provider_id", "") or "").strip()
        )
        pid, _src = await self.resolve_slot_provider_id_async(
            slot_val,
            umo=umo,
            default_policy="conversation",
        )
        if pid:
            return pid
        # Last-resort fallback only when AstrBot has no active conversation provider
        if self.config.vision_provider_id:
            return self.config.vision_provider_id
        return ""

    @staticmethod
    def _build_plain_chain(text: str) -> Any:
        try:
            from astrbot.api.message_components import Plain
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Plain(text)])
        except ImportError:
            return {"type": "plain_chain", "text": text}

    @staticmethod
    def _build_video_chain(video_path: Path) -> Any:
        try:
            from astrbot.api.message_components import Video
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Video.fromFileSystem(str(video_path))])
        except ImportError:
            return {"type": "video_chain", "path": str(video_path)}

    @staticmethod
    def _build_images_chain(image_paths: Sequence[Path]) -> Any:
        try:
            from astrbot.api.message_components import Image
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Image.fromFileSystem(str(p)) for p in image_paths])
        except ImportError:
            return {"type": "images_chain", "paths": [str(p) for p in image_paths]}

    @staticmethod
    def _build_cover_and_text_chain(cover_path: Path, text: str) -> Any:
        try:
            from astrbot.api.message_components import Image, Plain
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Image.fromFileSystem(str(cover_path)), Plain(text)])
        except ImportError:
            return {"type": "cover_and_text_chain", "cover": str(cover_path), "text": text}

    # ------------------------------------------------------------------
    # Read-Only Role State Snapshot, Judge Route, Delivery Wait & W2/W3
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_tzinfo(timezone_name: str = "Asia/Shanghai") -> tuple[str, Any]:
        tz_name = str(timezone_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
        try:
            return tz_name, ZoneInfo(tz_name)
        except Exception:
            pass
        if tz_name != "Asia/Shanghai":
            try:
                return "Asia/Shanghai", ZoneInfo("Asia/Shanghai")
            except Exception:
                pass
        # Windows Python without `tzdata` package installed: preserve Asia/Shanghai UTC+8 offset
        return "Asia/Shanghai", timezone(timedelta(hours=8))

    @classmethod
    def _format_local_time_info(cls, at_utc: datetime, timezone_name: str = "Asia/Shanghai") -> dict[str, Any]:
        tz_name, zone = cls._safe_tzinfo(timezone_name)
        local_dt = _ensure_utc(at_utc).astimezone(zone)
        weekdays = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
        hour = local_dt.hour
        if 0 <= hour < 5:
            period = "凌晨"
        elif 5 <= hour < 8:
            period = "早晨"
        elif 8 <= hour < 12:
            period = "上午"
        elif 12 <= hour < 14:
            period = "中午"
        elif 14 <= hour < 18:
            period = "下午"
        elif 18 <= hour < 20:
            period = "傍晚"
        elif 20 <= hour < 23:
            period = "晚上"
        else:
            period = "深夜"
        return {
            "iso": local_dt.isoformat(timespec="minutes"),
            "timezone": tz_name,
            "weekday": weekdays[local_dt.weekday()],
            "hour": hour,
            "period": period,
        }

    def _resolve_primary_target(
        self,
        api: Any,
        user_id: str | None = None,
        *,
        prefer_platform: str = "aiocqhttp",
    ) -> tuple[str, Any, Any, Any] | None:
        """Resolve `(user_id, session, application, target_ctx)` for explicit or primary paired target."""
        resolve_ctx = getattr(api, "mobile_target_context", None)
        if not callable(resolve_ctx):
            return None

        candidates: list[str] = []
        if user_id and str(user_id).strip():
            candidates = [str(user_id).strip()]
        elif self.config.target_user_ids:
            candidates = list(self.config.target_user_ids)
        else:
            auth_ids, denied_ids = self._discover_authorized_pairing_targets(
                api, prefer_platform=prefer_platform
            )
            # Prefer proactive-authorized (CORE-first) targets so unauthorized strangers never hijack
            # RoleBrowseGate; fall back to raw/denied candidates ONLY when zero authorized targets exist.
            candidates = auth_ids if auth_ids else denied_ids

        fallback_match: tuple[str, Any, Any, Any] | None = None
        for uid in candidates:
            try:
                triple = resolve_ctx(uid)
            except Exception:
                continue
            if not (isinstance(triple, tuple) and len(triple) == 3):
                continue
            session, application, target_ctx = triple
            if application is None or target_ctx is None:
                continue
            if user_id or not prefer_platform or self._matches_platform_filter(target_ctx, prefer_platform):
                return uid, session, application, target_ctx
            if fallback_match is None:
                fallback_match = (uid, session, application, target_ctx)
        return fallback_match

    @staticmethod
    async def _run_read_only(runtime: Any, func: Any) -> Any:
        """Execute a synchronous read-only routine off-loop inside `read_only_snapshot` when available."""
        def _wrapped() -> Any:
            ro_ctx = getattr(runtime, "read_only_snapshot", None) if runtime is not None else None
            if callable(ro_ctx):
                with ro_ctx():
                    return func()
            return func()

        run_async = getattr(runtime, "run_read_async", None) if runtime is not None else None
        if callable(run_async):
            return await run_async(_wrapped)
        return await asyncio.to_thread(_wrapped)

    def resolve_judge_provider_id(
        self,
        user_id: str | None = None,
        *,
        preferred_provider_id: str = "",
    ) -> str:
        """Resolve a lightweight AstrBot chat_provider_id for the role browse gate (sync)."""
        if preferred_provider_id and str(preferred_provider_id).strip():
            return str(preferred_provider_id).strip()

        api, _source, _version = self.discover_api()
        if api is not None:
            route_fn = getattr(api, "task_model_route", None)
            if callable(route_fn):
                uid = str(user_id or "").strip()
                if not uid:
                    resolved = self._resolve_primary_target(api)
                    uid = resolved[0] if resolved is not None else ""
                if uid:
                    for kind in ("proactive.judge", "proactive.plan", "role.state.maintain"):
                        try:
                            route = route_fn(uid, kind)
                        except Exception:
                            route = None
                        if isinstance(route, Mapping):
                            pid = str(route.get("provider") or route.get("fallback") or "").strip()
                            if pid:
                                return pid

        if self.config.vision_provider_id:
            return self.config.vision_provider_id

        ctx = self.context
        get_all = getattr(ctx, "get_all_providers", None) if ctx is not None else None
        if callable(get_all):
            try:
                for prov in get_all() or ():
                    meta = prov.meta() if callable(getattr(prov, "meta", None)) else None
                    pid = getattr(meta, "id", None)
                    if pid:
                        return str(pid)
            except Exception:
                pass
        return ""

    async def resolve_judge_provider_id_async(
        self,
        user_id: str | None = None,
        *,
        preferred_provider_id: str = "",
        umo: str = "",
    ) -> str:
        """Resolve a lightweight AstrBot chat_provider_id, falling back to active chat provider."""
        if preferred_provider_id and str(preferred_provider_id).strip():
            return str(preferred_provider_id).strip()

        # Check private_companion task route first
        api, _source, _version = self.discover_api()
        if api is not None:
            route_fn = getattr(api, "task_model_route", None)
            if callable(route_fn):
                uid = str(user_id or "").strip()
                if not uid:
                    resolved = self._resolve_primary_target(api)
                    uid = resolved[0] if resolved is not None else ""
                if uid:
                    for kind in ("proactive.judge", "proactive.plan", "role.state.maintain"):
                        try:
                            route = route_fn(uid, kind)
                        except Exception:
                            route = None
                        if isinstance(route, Mapping):
                            pid = str(route.get("provider") or route.get("fallback") or "").strip()
                            if pid:
                                return pid

        if self.config.vision_provider_id:
            return self.config.vision_provider_id

        ctx = self.context
        if ctx is not None and await host_chat_providers_ready_async(ctx):
            get_current = getattr(ctx, "get_current_chat_provider_id", None)
            if callable(get_current):
                try:
                    pid = await get_current(umo) if umo else await get_current("")
                    if pid:
                        return str(pid)
                except Exception:
                    pass

        return self.resolve_judge_provider_id(user_id=user_id, preferred_provider_id="")

    @staticmethod
    def _supports_readonly_context_api(api: Any) -> bool:
        return getattr(api, "readonly_context_api_version", None) == READONLY_CONTEXT_API_VERSION

    def _resolve_readonly_user_id(
        self,
        api: Any,
        *,
        user_id: str | None = None,
        prefer_platform: str = "aiocqhttp",
    ) -> tuple[str, tuple[str, Any, Any, Any] | None]:
        """Resolve primary private user_id plus optional internal target triple for fallback."""
        resolved = self._resolve_primary_target(
            api,
            user_id=user_id,
            prefer_platform=prefer_platform,
        )
        if resolved is not None:
            return resolved[0], resolved

        explicit_uid = str(user_id or "").strip()
        if explicit_uid:
            return explicit_uid, None

        for cid in self.config.target_user_ids:
            cleaned = str(cid or "").strip()
            if cleaned:
                return cleaned, None

        core_set = self._discover_core_pairing_targets(api)
        if core_set:
            for cid in sorted(core_set):
                if cid:
                    return cid, None

        candidates_fn = getattr(api, "mobile_pairing_candidates", None)
        if callable(candidates_fn):
            try:
                for cid in candidates_fn() or ():
                    cleaned = str(cid or "").strip()
                    if cleaned:
                        return cleaned, None
            except Exception:
                pass
        return "", None

    @staticmethod
    def _safe_nonneg_int(value: Any, default: int = 0) -> int:
        if value is None or isinstance(value, bool):
            return default
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            try:
                fval = float(value)
                if fval == fval:
                    return max(0, int(fval))
            except (TypeError, ValueError):
                pass
            return default

    def _adapt_official_role_context_snapshot(
        self,
        raw: Mapping[str, Any],
        *,
        chosen_uid: str,
        version: str,
        fallback_now: datetime | None = None,
    ) -> RoleContextSnapshot | None:
        """Adapt a `companion.role-context-snapshot.v1` payload into `RoleContextSnapshot`."""
        if raw.get("schema") != ROLE_CONTEXT_SNAPSHOT_SCHEMA:
            return None
        raw_role_state = raw.get("role_state")
        raw_proactive = raw.get("proactive_status")
        if not isinstance(raw_role_state, Mapping) or not isinstance(raw_proactive, Mapping):
            return None

        captured_at_raw = str(raw.get("captured_at") or "").strip()
        at_utc: datetime | None = None
        if captured_at_raw:
            try:
                parsed = datetime.fromisoformat(captured_at_raw.replace("Z", "+00:00"))
                at_utc = _ensure_utc(parsed)
            except (ValueError, TypeError):
                at_utc = None
        if at_utc is None:
            at_utc = _ensure_utc(fallback_now) if isinstance(fallback_now, datetime) else datetime.now(timezone.utc)
        captured_at_iso = captured_at_raw or at_utc.isoformat(timespec="seconds")

        tz_name = str(raw.get("timezone") or "Asia/Shanghai").strip() or "Asia/Shanghai"
        raw_profile = raw.get("role_profile")
        role_profile: dict[str, str] = (
            {
                str(k): str(v).strip()
                for k, v in raw_profile.items()
                if isinstance(v, str) and v.strip()
            }
            if isinstance(raw_profile, Mapping)
            else {}
        )
        raw_sleep = raw.get("sleep_execution")
        sleep_execution = dict(raw_sleep) if isinstance(raw_sleep, Mapping) else None
        raw_lease = raw.get("life_lease")
        life_lease = dict(raw_lease) if isinstance(raw_lease, Mapping) else None

        daily_used_raw = (
            raw_proactive.get("daily_delivered")
            if raw_proactive.get("daily_delivered") is not None
            else raw_proactive.get("daily_used")
        )
        chat_context: dict[str, Any] = {
            "foreground_busy": bool(raw_proactive.get("foreground_busy", False)),
            "proactive_denied": bool(raw_proactive.get("proactive_denied", False)),
            "proactive_policy_reason": str(raw_proactive.get("proactive_policy_reason") or ""),
            "quiet_hours_active": bool(raw_proactive.get("quiet_hours_active", False)),
            "quiet_window": str(raw_proactive.get("quiet_window") or ""),
            "companion_daily_used": self._safe_nonneg_int(daily_used_raw, 0),
            "companion_daily_limit": self._safe_nonneg_int(raw_proactive.get("daily_limit"), 0),
            "last_input_at": raw_proactive.get("last_input_at"),
            "minutes_since_last_user_msg": raw_proactive.get("minutes_since_last_user_msg"),
            "unanswered_proactive_count": self._safe_nonneg_int(raw_proactive.get("unanswered_proactive_count"), 0),
            "unanswered_paused": bool(raw_proactive.get("unanswered_paused", False)),
            "share_channel_available": bool(raw_proactive.get("share_channel_available", True)),
            "recent_turns": [],
            "recent_self_utterances": [
                dict(item)
                for item in (raw.get("recent_self_utterances") or ())
                if isinstance(item, Mapping)
            ],
        }
        for opt_key in (
            "recent_contact_delivered",
            "delivered_within_cooldown",
            "last_delivered_at",
            "minutes_since_last_delivery",
            "last_contact_state",
            "recent_contact_cooldown",
        ):
            if opt_key in raw_proactive:
                chat_context[opt_key] = raw_proactive.get(opt_key)

        return RoleContextSnapshot(
            companion_connected=True,
            companion_version=version,
            target_user_id_redacted=redact_identifier(chosen_uid),
            target_user_id=chosen_uid,
            captured_at_iso=captured_at_iso,
            local_time=self._format_local_time_info(at_utc, tz_name),
            role_profile=role_profile,
            role_state=dict(raw_role_state),
            sleep_execution=sleep_execution,
            life_lease=life_lease,
            schedule_simulation_mode=str(raw.get("schedule_mode") or "orchestrated"),
            calendar_items=[
                dict(item)
                for item in (raw.get("calendar_items") or ())
                if isinstance(item, Mapping)
            ],
            active_activities=[
                dict(item)
                for item in (raw.get("active_activities") or ())
                if isinstance(item, Mapping)
            ],
            recent_life=[
                dict(item)
                for item in (raw.get("recent_life") or ())
                if isinstance(item, Mapping)
            ],
            chat_context=chat_context,
        )

    async def collect_role_context_snapshot(
        self,
        user_id: str | None = None,
        *,
        now: datetime | None = None,
    ) -> RoleContextSnapshot | None:
        """Read a strictly read-only, bounded snapshot of private_companion state for RoleBrowseGate."""
        api, _source, version = self.discover_api()
        if api is None:
            return None

        chosen_uid, resolved = self._resolve_readonly_user_id(
            api,
            user_id=user_id,
            prefer_platform="aiocqhttp",
        )

        # Prefer official `companion.readonly-context.v1` public extension API when available.
        get_snap_fn = getattr(api, "get_role_context_snapshot", None)
        if chosen_uid and self._supports_readonly_context_api(api) and callable(get_snap_fn):
            try:
                raw_snap = await get_snap_fn(
                    chosen_uid,
                    purpose=self.config.contact_purpose or "chat",
                    now=now,
                )
                if isinstance(raw_snap, Mapping):
                    adapted = self._adapt_official_role_context_snapshot(
                        raw_snap,
                        chosen_uid=chosen_uid,
                        version=version,
                        fallback_now=now,
                    )
                    if adapted is not None:
                        return adapted
                    logger.debug(
                        "Official get_role_context_snapshot returned unexpected schema/shape; falling back."
                    )
            except Exception as exc:
                logger.debug(
                    "Official get_role_context_snapshot failed (%s); falling back to legacy read-only path.",
                    exc,
                )

        if resolved is None:
            return None

        chosen_uid, _session, application, target_ctx = resolved
        at = self._resolve_timestamp(application, now)
        runtime = getattr(application, "runtime", None)

        deps_mod = self._import_v2_module(api, "sources.dependencies")
        validation_batch_fn = getattr(deps_mod, "validation_batch", None) if deps_mod is not None else None
        native_turns_mod = self._import_v2_module(api, "conversation.native_turns")
        foreground_busy_fn = (
            getattr(native_turns_mod, "foreground_busy", None) if native_turns_mod is not None else None
        )
        continuity_mod = self._import_v2_module(api, "role_work.state.continuity")
        read_utterances_fn = (
            getattr(continuity_mod, "read_recent_self_utterances", None)
            if continuity_mod is not None
            else None
        )
        role_profile_mod = self._import_v2_module(api, "role_profile.context")
        role_profile_cls = (
            getattr(role_profile_mod, "ConversationRoleProfileContext", None)
            if role_profile_mod is not None
            else None
        )
        refs_mod = self._import_v2_module(api, "foundation.refs")
        role_owner_cls = getattr(refs_mod, "RoleOwnerRef", None) if refs_mod is not None else None
        rw_models_mod = self._import_v2_module(api, "role_work.models")
        activity_state_enum = (
            getattr(rw_models_mod, "RoleActivityState", None) if rw_models_mod is not None else None
        )

        def _sync_collect() -> dict[str, Any]:
            vb_ctx = (
                validation_batch_fn(runtime, at)
                if callable(validation_batch_fn) and runtime is not None
                else nullcontext()
            )
            with vb_ctx:
                data: dict[str, Any] = {
                    "role_state": {"state": "unknown"},
                    "sleep_execution": None,
                    "life_lease": None,
                    "schedule_mode": "orchestrated",
                    "calendar_items": [],
                    "active_activities": [],
                    "recent_life": [],
                    "role_profile": {},
                    "chat_context": {},
                    "timezone_name": "Asia/Shanghai",
                }

                # 1. Live role_state + sleep_execution + life_lease (strictly read-only)
                role_state_svc = getattr(application, "role_state", None)
                state_settings: Mapping[str, Any] = {}
                if role_state_svc is not None:
                    settings_fn = getattr(role_state_svc, "settings", None)
                    if callable(settings_fn):
                        try:
                            raw_settings = settings_fn(target_ctx)
                            if isinstance(raw_settings, tuple) and raw_settings:
                                state_settings = raw_settings[0] if isinstance(raw_settings[0], Mapping) else {}
                            elif isinstance(raw_settings, Mapping):
                                state_settings = raw_settings
                        except Exception as exc:
                            logger.debug("role_state.settings() skipped: %s", exc)

                    read_fn = getattr(role_state_svc, "read", None)
                    if callable(read_fn):
                        raw_state = None
                        try:
                            raw_state = read_fn(target_ctx, at=at, injection=True)
                        except TypeError:
                            try:
                                raw_state = read_fn(target_ctx, at=at)
                            except Exception as exc:
                                logger.debug("role_state.read() fallback skipped: %s", exc)
                        except Exception as exc:
                            logger.debug("role_state.read() skipped: %s", exc)

                        if isinstance(raw_state, Mapping):
                            rs_out: dict[str, Any] = {
                                "state": str(raw_state.get("state") or "unknown"),
                                "revision": raw_state.get("revision", 0),
                            }
                            updated_at = raw_state.get("updated_at")
                            if isinstance(updated_at, str) and updated_at.strip():
                                rs_out["updated_at"] = updated_at
                                try:
                                    upd_dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                                    if upd_dt.tzinfo is None:
                                        upd_dt = upd_dt.replace(tzinfo=timezone.utc)
                                    rs_out["age_minutes"] = max(
                                        0, int(round((at - upd_dt.astimezone(timezone.utc)).total_seconds() / 60.0))
                                    )
                                except (ValueError, TypeError):
                                    pass

                            values = raw_state.get("values")
                            if isinstance(values, Mapping):
                                if isinstance(values.get("energy"), int):
                                    rs_out["energy"] = values["energy"]
                                for field_name in (
                                    "hunger",
                                    "hunger_level",
                                    "health",
                                    "health_level",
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
                                    val = values.get(field_name)
                                    if isinstance(val, str) and val.strip():
                                        rs_out[field_name] = val.strip()[:120]
                                mood_val = values.get("mood")
                                if isinstance(mood_val, str) and mood_val.strip():
                                    rs_out["mood"] = mood_val.strip()[:120]
                                elif isinstance(mood_val, Mapping):
                                    desc = mood_val.get("description")
                                    if isinstance(desc, str) and desc.strip():
                                        rs_out["mood"] = desc.strip()[:120]
                                    axes = mood_val.get("axes")
                                    if isinstance(axes, Mapping) and axes:
                                        rs_out["mood_axes"] = {
                                            str(k): round(float(v), 2)
                                            for k, v in axes.items()
                                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                                        }
                                conds = []
                                for item in values.get("conditions") or ():
                                    if isinstance(item, Mapping):
                                        text = str(item.get("text") or "").strip()[:120]
                                        if text:
                                            conds.append(
                                                {
                                                    "kind": str(item.get("kind") or "other"),
                                                    "text": text,
                                                }
                                            )
                                if conds:
                                    rs_out["conditions"] = conds[:4]

                            data["role_state"] = rs_out

                            sleep_exec = raw_state.get("sleep_execution")
                            if isinstance(sleep_exec, Mapping):
                                data["sleep_execution"] = {
                                    k: sleep_exec[k]
                                    for k in (
                                        "state",
                                        "kind",
                                        "timezone",
                                        "started_at",
                                        "planned_wake_at",
                                        "ended_at",
                                        "slept_minutes",
                                        "target_minutes",
                                        "awake_minutes",
                                        "sleep_pressure",
                                        "sleep_debt_minutes",
                                        "wake_until",
                                    )
                                    if k in sleep_exec
                                }
                                if isinstance(sleep_exec.get("timezone"), str) and sleep_exec["timezone"].strip():
                                    data["timezone_name"] = sleep_exec["timezone"].strip()

                            lease = raw_state.get("life_lease") or raw_state.get("active_episode")
                            if isinstance(lease, Mapping) and lease.get("activity"):
                                data["life_lease"] = dict(lease)

                # Fallback public snapshot for life_lease on hosts where role_state is disabled
                if data["life_lease"] is None:
                    snap_fn = getattr(api, "get_companion_snapshot", None)
                    if callable(snap_fn):
                        try:
                            cont_snap = snap_fn(context=target_ctx, now=at)
                            if isinstance(cont_snap, Mapping):
                                lease = cont_snap.get("life_lease") or cont_snap.get("active_episode")
                                if isinstance(lease, Mapping) and lease.get("activity"):
                                    data["life_lease"] = dict(lease)
                        except Exception:
                            pass

                # 2. Calendar occurrences (role_plan, commitment, user_report)
                schedule_mode = str(state_settings.get("schedule_simulation_mode") or "orchestrated").strip()
                data["schedule_mode"] = schedule_mode
                calendar_svc = getattr(application, "calendar", None)
                cal_enabled = state_settings.get("calendar_enabled", True) if state_settings else True
                if calendar_svc is not None and cal_enabled and callable(getattr(calendar_svc, "occurrences", None)):
                    if schedule_mode == "continuous":
                        cal_start, cal_end = at - timedelta(hours=1), at + timedelta(hours=12)
                    else:
                        cal_start, cal_end = at - timedelta(hours=2), at + timedelta(hours=4)
                    try:
                        occ = calendar_svc.occurrences(target_ctx, start=cal_start, end=cal_end)
                        raw_items = occ.get("items", ()) if isinstance(occ, Mapping) else ()
                        parsed_cal: list[dict[str, Any]] = []
                        for item in raw_items:
                            if not isinstance(item, Mapping):
                                continue
                            kind = str(item.get("kind") or "")
                            state_v = str(item.get("state") or "")
                            if state_v == "cancelled":
                                continue
                            if kind in ("role_plan", "commitment") and state_v != "accepted":
                                continue
                            planning = item.get("planning") if isinstance(item.get("planning"), Mapping) else {}
                            entry: dict[str, Any] = {
                                "id": str(item.get("id") or "")[:64],
                                "kind": kind,
                                "state": state_v,
                                "title": str(item.get("title") or "").strip()[:100],
                                "start": str(item.get("start") or ""),
                                "end": str(item.get("end") or ""),
                            }
                            detail = str(item.get("detail") or "").strip()[:120]
                            if detail:
                                entry["detail"] = detail
                            presence = str(item.get("presence") or "").strip()[:16]
                            if presence:
                                entry["presence"] = presence
                            interruptibility = str(planning.get("interruptibility") or "").strip()
                            if interruptibility:
                                entry["interruptibility"] = interruptibility
                            if planning.get("fixed") is True:
                                entry["fixed"] = True
                            parsed_cal.append(entry)
                            if len(parsed_cal) >= 10:
                                break
                        data["calendar_items"] = parsed_cal
                    except Exception as exc:
                        logger.debug("calendar.occurrences() skipped: %s", exc)

                # 3. Active role_life activities (window + role-wide) & recent life highlights
                seen_act_ids: set[str] = set()
                active_acts: list[dict[str, Any]] = []
                if role_state_svc is not None and callable(getattr(role_state_svc, "activity_context", None)):
                    try:
                        act_ctx = role_state_svc.activity_context(target_ctx)
                        for item in (act_ctx.get("items") or ()) if isinstance(act_ctx, Mapping) else ():
                            if not isinstance(item, Mapping):
                                continue
                            st = str(item.get("state") or "").lower()
                            if st not in ("active", "paused"):
                                continue
                            aid = str(item.get("id") or "")
                            if aid and aid in seen_act_ids:
                                continue
                            if aid:
                                seen_act_ids.add(aid)
                            active_acts.append(
                                {
                                    "id": aid[:64],
                                    "state": st,
                                    "kind": str(item.get("kind") or "activity"),
                                    "description": str(item.get("description") or "").strip()[:120],
                                    "started_at": str(item.get("started_at") or ""),
                                    "due_at": item.get("due_at"),
                                    "scope_origin": "window",
                                }
                            )
                    except Exception as exc:
                        logger.debug("role_state.activity_context() skipped: %s", exc)

                role_life_svc = getattr(application, "role_life", None)
                if (
                    role_life_svc is not None
                    and role_owner_cls is not None
                    and activity_state_enum is not None
                    and callable(getattr(role_life_svc, "recent_activities_for_role", None))
                ):
                    try:
                        scope = getattr(target_ctx, "scope", None)
                        role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                        if scope is not None and role_obj is not None:
                            owner = role_owner_cls(
                                scope.installation_id,
                                scope.bot_id,
                                role_obj.subject_id,
                            )
                            role_acts = role_life_svc.recent_activities_for_role(
                                owner,
                                state=activity_state_enum.ACTIVE,
                                since=at - timedelta(hours=24),
                                limit=8,
                            )
                            for act in role_acts or ():
                                aid = str(getattr(act, "activity_id", "") or "")
                                if aid and aid in seen_act_ids:
                                    continue
                                if aid:
                                    seen_act_ids.add(aid)
                                work = getattr(act, "work", None)
                                due = getattr(work, "due_at", None) if work is not None else None
                                active_acts.append(
                                    {
                                        "id": aid[:64],
                                        "state": str(getattr(getattr(act, "state", None), "value", "active")),
                                        "kind": str(getattr(work, "kind", None) or "activity"),
                                        "description": str(getattr(act, "description", "") or "").strip()[:120],
                                        "started_at": (
                                            act.started_at.isoformat()
                                            if isinstance(getattr(act, "started_at", None), datetime)
                                            else ""
                                        ),
                                        "due_at": due.isoformat() if isinstance(due, datetime) else None,
                                        "scope_origin": "role",
                                    }
                                )
                    except Exception as exc:
                        logger.debug("role_life.recent_activities_for_role() skipped: %s", exc)
                data["active_activities"] = active_acts[:6]

                life_ctx_svc = getattr(application, "life_context", None)
                if life_ctx_svc is not None and callable(getattr(life_ctx_svc, "candidates", None)):
                    try:
                        cand = life_ctx_svc.candidates(target_ctx, at)
                        recent_items: list[dict[str, Any]] = []
                        for variants in getattr(cand, "variants", ())[:4]:
                            if not variants:
                                continue
                            raw_payload = getattr(variants[0], "payload", "")
                            try:
                                p_obj = json.loads(raw_payload)
                            except Exception:
                                continue
                            if not isinstance(p_obj, Mapping):
                                continue
                            entry = {"kind": str(p_obj.get("kind") or "")}
                            for k in ("state", "description", "summary", "local_date"):
                                v = p_obj.get(k)
                                if isinstance(v, str) and v.strip():
                                    entry[k] = v.strip()[:120]
                            if len(entry) > 1:
                                recent_items.append(entry)
                            if len(recent_items) >= 3:
                                break
                        data["recent_life"] = recent_items
                    except Exception as exc:
                        logger.debug("life_context.candidates() skipped: %s", exc)

                # 4. Proactive policy, quiet hours, daily budget, active chat, recent turns
                chat: dict[str, Any] = {
                    "foreground_busy": False,
                    "proactive_denied": False,
                    "proactive_policy_reason": "",
                    "quiet_hours_active": False,
                    "quiet_window": "",
                    "share_channel_available": True,
                    "companion_daily_used": 0,
                    "companion_daily_limit": 0,
                    "last_input_at": None,
                    "minutes_since_last_user_msg": None,
                    "unanswered_proactive_count": 0,
                    "unanswered_paused": False,
                    "recent_turns": [],
                    "recent_self_utterances": [],
                }

                if callable(foreground_busy_fn) and runtime is not None:
                    try:
                        chat["foreground_busy"] = bool(
                            foreground_busy_fn(runtime, target_ctx, at=at, role_wide=True)
                        )
                    except TypeError:
                        try:
                            chat["foreground_busy"] = bool(foreground_busy_fn(runtime, target_ctx, at=at))
                        except Exception:
                            pass
                    except Exception:
                        pass

                proactive_svc = getattr(application, "proactive", None)
                prefs = None
                if proactive_svc is not None:
                    if callable(getattr(proactive_svc, "proactive_denied", None)):
                        try:
                            chat["proactive_denied"] = self._check_proactive_denied(
                                application, target_ctx, at
                            )
                        except Exception:
                            pass

                    prefs_svc = getattr(proactive_svc, "preferences", None)
                    if prefs_svc is not None and callable(getattr(prefs_svc, "read", None)):
                        try:
                            prefs_out = prefs_svc.read(target_ctx, observed_at=at)
                            if getattr(prefs_out, "is_success", False):
                                prefs = prefs_out.unwrap()
                            elif not hasattr(prefs_out, "is_success") and prefs_out is not None:
                                prefs = prefs_out
                        except Exception as exc:
                            logger.debug("proactive.preferences.read() skipped: %s", exc)

                    if prefs is not None:
                        pvals = getattr(prefs, "values", {}) or {}
                        q_tz = str(pvals.get("quiet_timezone") or "").strip()
                        if q_tz:
                            data["timezone_name"] = q_tz
                        if pvals.get("quiet_enabled"):
                            qs = str(pvals.get("quiet_start") or "")
                            qe = str(pvals.get("quiet_end") or "")
                            if qs and qe:
                                chat["quiet_window"] = f"{qs}-{qe}"

                        reason_fn = getattr(prefs, "reason", None)
                        purpose_reason = ""
                        if callable(reason_fn):
                            try:
                                purpose_reason = str(reason_fn(self.config.contact_purpose) or "")
                            except Exception:
                                purpose_reason = ""

                        if purpose_reason == "proactive_quiet_hours":
                            chat["quiet_hours_active"] = True
                        if purpose_reason:
                            chat["proactive_policy_reason"] = purpose_reason
                        else:
                            master_fn = getattr(prefs, "master_disabled", None)
                            auto_fn = getattr(prefs, "automatic_reason", None)
                            if callable(master_fn) and master_fn():
                                chat["proactive_policy_reason"] = "proactive_disabled"
                            elif callable(auto_fn):
                                auto_r = auto_fn()
                                if auto_r:
                                    chat["proactive_policy_reason"] = str(auto_r)

                        budget_svc = getattr(proactive_svc, "budget", None)
                        if budget_svc is not None and callable(getattr(budget_svc, "delivery_usage", None)):
                            try:
                                usage_doc = budget_svc.delivery_usage(target_ctx, prefs, at)
                                sess_doc = usage_doc.get("session", {}) if isinstance(usage_doc, Mapping) else {}
                                if sess_doc.get("delivered") is not None:
                                    chat["companion_daily_used"] = self._safe_nonneg_int(
                                        sess_doc.get("delivered"), 0
                                    )
                                elif sess_doc.get("actual") is not None:
                                    chat["companion_daily_used"] = self._safe_nonneg_int(
                                        sess_doc.get("actual"), 0
                                    )
                                else:
                                    chat["companion_daily_used"] = self._safe_nonneg_int(
                                        sess_doc.get("used"), 0
                                    )
                                chat["companion_daily_limit"] = self._safe_nonneg_int(
                                    sess_doc.get("limit"), 0
                                )
                            except Exception as exc:
                                logger.debug("proactive.budget.delivery_usage() skipped: %s", exc)
                        if budget_svc is not None and callable(getattr(budget_svc, "rhythm_snapshot", None)):
                            try:
                                rhythm_doc = budget_svc.rhythm_snapshot(target_ctx, prefs, at)
                                if isinstance(rhythm_doc, Mapping) and "minutes_since_last_delivery" in rhythm_doc:
                                    chat["minutes_since_last_delivery"] = rhythm_doc.get(
                                        "minutes_since_last_delivery"
                                    )
                            except Exception as exc:
                                logger.debug("proactive.budget.rhythm_snapshot() skipped: %s", exc)

                bg_hist = getattr(application, "background_history", None) or getattr(
                    proactive_svc, "history", None
                )
                if bg_hist is not None:
                    inter_fn = getattr(bg_hist, "interaction", None)
                    if callable(inter_fn):
                        try:
                            inter = inter_fn(target_ctx, at, action="proactive.contact")
                            if isinstance(inter, Mapping):
                                last_in = inter.get("last_input_at")
                                if isinstance(last_in, str) and last_in.strip():
                                    chat["last_input_at"] = last_in.strip()
                                    try:
                                        in_dt = datetime.fromisoformat(last_in.strip().replace("Z", "+00:00"))
                                        if in_dt.tzinfo is None:
                                            in_dt = in_dt.replace(tzinfo=timezone.utc)
                                        chat["minutes_since_last_user_msg"] = max(
                                            0, int(round((at - in_dt.astimezone(timezone.utc)).total_seconds() / 60.0))
                                        )
                                    except (ValueError, TypeError):
                                        pass
                                unanswered = int(inter.get("contacts_since_last_input") or 0)
                                chat["unanswered_proactive_count"] = unanswered
                                if prefs is not None and callable(getattr(prefs, "unanswered_paused", None)):
                                    chat["unanswered_paused"] = bool(prefs.unanswered_paused(unanswered))
                        except Exception as exc:
                            logger.debug("background_history.interaction() skipped: %s", exc)

                    conv_hist = getattr(bg_hist, "conversation", None)
                    if (
                        conv_hist is not None
                        and callable(getattr(conv_hist, "capture", None))
                        and callable(getattr(conv_hist, "read", None))
                    ):
                        try:
                            snap = conv_hist.capture(
                                target_ctx, at, limit=6, max_chars=1200, action="proactive.contact"
                            )
                            items = conv_hist.read(snap, target_ctx, at, action="proactive.contact")
                            turns: list[dict[str, str]] = []
                            for msg in list(items or ())[-4:]:
                                if not isinstance(msg, Mapping):
                                    continue
                                txt = " ".join(str(msg.get("text") or "").split())[:140]
                                if not txt:
                                    continue
                                turns.append(
                                    {
                                        "role": str(msg.get("role") or "unknown"),
                                        "at": str(msg.get("received_at") or msg.get("delivered_at") or ""),
                                        "text": txt,
                                    }
                                )
                            chat["recent_turns"] = turns
                        except Exception as exc:
                            logger.debug("background_history.conversation read skipped: %s", exc)

                if callable(read_utterances_fn) and runtime is not None:
                    try:
                        utterances = read_utterances_fn(runtime, target_ctx, now=at, limit=4)
                        chat["recent_self_utterances"] = [
                            {
                                "at": str(u.get("at") or ""),
                                "scope_kind": str(u.get("scope_kind") or "private"),
                                "text": str(u.get("text") or "")[:120],
                            }
                            for u in (utterances or ())
                            if isinstance(u, Mapping) and str(u.get("text") or "").strip()
                        ]
                    except Exception:
                        pass

                chat["share_channel_available"] = not (
                    chat["proactive_denied"]
                    or bool(chat["proactive_policy_reason"])
                    or chat["quiet_hours_active"]
                    or chat["unanswered_paused"]
                    or (
                        chat["companion_daily_limit"] > 0
                        and chat["companion_daily_used"] >= chat["companion_daily_limit"]
                    )
                )
                data["chat_context"] = chat

                # 5. Structured RoleProfile (compact, ~150 tokens)
                if role_profile_cls is not None and runtime is not None:
                    try:
                        prof_snap = role_profile_cls(runtime).capture(target_ctx, at)
                        fields = prof_snap.get("fields", {}) if isinstance(prof_snap, Mapping) else {}
                        if isinstance(fields, Mapping):
                            compact_profile: dict[str, str] = {}
                            for key, cap in (
                                ("name", 40),
                                ("occupation", 80),
                                ("personality", 140),
                                ("daily_habits", 140),
                                ("hobbies", 140),
                                ("scenes", 100),
                                ("boundaries", 100),
                                ("worldview_adaptation", 40),
                            ):
                                val = " ".join(str(fields.get(key) or "").split()).strip()
                                if val:
                                    compact_profile[key] = val[:cap]
                            data["role_profile"] = compact_profile
                    except Exception as exc:
                        logger.debug("RoleProfile capture skipped: %s", exc)

                return data

        collected = await self._run_read_only(runtime, _sync_collect)

        # Fallback persona excerpt ONLY when structured RoleProfile is empty
        role_profile: dict[str, str] = dict(collected.get("role_profile") or {})
        if not role_profile:
            try:
                raw_instr = await self._resolve_role_instruction(
                    api=api,
                    application=application,
                    target_ctx=target_ctx,
                )
                excerpt = " ".join(str(raw_instr or "").split())[:600]
                if excerpt:
                    role_profile["persona_excerpt"] = excerpt
            except Exception:
                pass

        return RoleContextSnapshot(
            companion_connected=True,
            companion_version=version,
            target_user_id_redacted=redact_identifier(chosen_uid),
            target_user_id=chosen_uid,
            captured_at_iso=at.isoformat(timespec="seconds"),
            local_time=self._format_local_time_info(at, collected.get("timezone_name", "Asia/Shanghai")),
            role_profile=role_profile,
            role_state=dict(collected.get("role_state") or {}),
            sleep_execution=collected.get("sleep_execution"),
            life_lease=collected.get("life_lease"),
            schedule_simulation_mode=str(collected.get("schedule_mode") or "orchestrated"),
            calendar_items=list(collected.get("calendar_items") or ()),
            active_activities=list(collected.get("active_activities") or ()),
            recent_life=list(collected.get("recent_life") or ()),
            chat_context=dict(collected.get("chat_context") or {}),
        )

    async def get_latest_user_input_at(
        self,
        user_id: str | None = None,
        *,
        now: datetime | None = None,
    ) -> str | None:
        """Read the latest observed private user message ISO timestamp (for mid-queue abort)."""
        api, _source, _version = self.discover_api()
        if api is None:
            return None
        resolved = self._resolve_primary_target(api, user_id=user_id, prefer_platform="aiocqhttp")
        if resolved is None:
            return None
        _uid, _session, application, target_ctx = resolved
        at = self._resolve_timestamp(application, now)
        runtime = getattr(application, "runtime", None)
        proactive_svc = getattr(application, "proactive", None)
        bg_hist = getattr(application, "background_history", None) or getattr(
            proactive_svc, "history", None
        )
        if bg_hist is None:
            return None

        def _read_latest() -> str | None:
            latest_fn = getattr(bg_hist, "latest_observed_input", None)
            if callable(latest_fn):
                try:
                    info = latest_fn(target_ctx, at, action="proactive.contact", by_admission=True)
                    if isinstance(info, Mapping) and info.get("last_input_at"):
                        return str(info["last_input_at"]).strip()
                except Exception:
                    pass
            inter_fn = getattr(bg_hist, "interaction", None)
            if callable(inter_fn):
                try:
                    info = inter_fn(target_ctx, at, action="proactive.contact")
                    if isinstance(info, Mapping) and info.get("last_input_at"):
                        return str(info["last_input_at"]).strip()
                except Exception:
                    pass
            return None

        try:
            return await self._run_read_only(runtime, _read_latest)
        except Exception as exc:
            logger.debug("get_latest_user_input_at failed: %s", exc)
            return None

    async def wait_for_companion_delivery(
        self,
        user_id: str | None,
        contact_id: str,
        *,
        timeout_s: float = 35.0,
        poll_interval_s: float = 0.5,
    ) -> DeliveryWaitResult:
        """Poll read-only proactive_contacts + background_deliveries until delivered/skipped/failed.

        Guarantees zero orphan QQ video/card attachments when private_companion skips a contact
        asynchronously (e.g. PersonaJudge rejection) or fails platform send.
        """
        cid = str(contact_id or "").strip()
        if not cid:
            return DeliveryWaitResult(
                status="unavailable",
                delivered=False,
                contact_id="",
                reason="missing_contact_id",
            )

        api, _source, _version = self.discover_api()
        if api is None:
            return DeliveryWaitResult(
                status="unavailable",
                delivered=False,
                contact_id=cid,
                reason="private_companion_unavailable",
            )

        chosen_uid, resolved = self._resolve_readonly_user_id(
            api,
            user_id=user_id,
            prefer_platform="aiocqhttp",
        )
        application = None
        if resolved is not None:
            application = resolved[2]
        else:
            controller = getattr(api, "controller", None)
            session = getattr(controller, "session", None) or getattr(controller, "last_session", None)
            application = getattr(session, "application", None)

        runtime = getattr(application, "runtime", None) if application is not None else None
        started = time.monotonic()
        max_wait = max(0.2, float(timeout_s))
        poll_gap = max(0.05, min(2.0, float(poll_interval_s)))
        deadline = started + max_wait

        # Prefer official `companion.readonly-context.v1` public extension API when available.
        get_status_fn = getattr(api, "get_proactive_contact_status", None)
        if chosen_uid and self._supports_readonly_context_api(api) and callable(get_status_fn):
            use_legacy_fallback = False
            last_state = ""
            last_judge = ""
            while True:
                try:
                    resp = await get_status_fn(chosen_uid, cid)
                except Exception as exc:
                    logger.debug(
                        "Official get_proactive_contact_status failed for %s (%s); falling back.",
                        cid,
                        exc,
                    )
                    use_legacy_fallback = True
                    break

                if not (
                    isinstance(resp, Mapping)
                    and resp.get("schema") == PROACTIVE_CONTACT_STATUS_SCHEMA
                    and isinstance(resp.get("status"), str)
                ):
                    logger.debug(
                        "Official get_proactive_contact_status returned unexpected shape for %s; falling back.",
                        cid,
                    )
                    use_legacy_fallback = True
                    break

                elapsed = round(max(0.0, time.monotonic() - started), 3)
                status_val = str(resp.get("status") or "").strip().lower()
                reason_val = str(resp.get("reason") or status_val or "").strip()
                delivery_state = str(resp.get("delivery_state") or "").strip()
                judge_decision = str(resp.get("judge_decision") or "").strip()
                if delivery_state:
                    last_state = delivery_state
                if judge_decision:
                    last_judge = judge_decision

                if status_val == "delivered" or resp.get("delivered") is True:
                    return DeliveryWaitResult(
                        status="delivered",
                        delivered=True,
                        contact_id=cid,
                        reason=reason_val or "delivered",
                        delivery_state=delivery_state or "delivered",
                        judge_decision=judge_decision or "send",
                        elapsed_s=elapsed,
                    )
                if status_val == "skipped":
                    return DeliveryWaitResult(
                        status="skipped",
                        delivered=False,
                        contact_id=cid,
                        reason=reason_val or "companion_skipped",
                        delivery_state=delivery_state or "skipped",
                        judge_decision=judge_decision or "drop",
                        elapsed_s=elapsed,
                    )
                if status_val == "failed":
                    return DeliveryWaitResult(
                        status="failed",
                        delivered=False,
                        contact_id=cid,
                        reason=reason_val or "failed",
                        delivery_state=delivery_state or "failed",
                        judge_decision=judge_decision,
                        elapsed_s=elapsed,
                    )
                if status_val == "unavailable":
                    if runtime is not None:
                        use_legacy_fallback = True
                        break
                    return DeliveryWaitResult(
                        status="unavailable",
                        delivered=False,
                        contact_id=cid,
                        reason=reason_val or "companion_unavailable",
                        delivery_state=delivery_state,
                        judge_decision=judge_decision,
                        elapsed_s=elapsed,
                    )
                if status_val not in ("pending", "not_found"):
                    use_legacy_fallback = True
                    break

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return DeliveryWaitResult(
                        status="timeout",
                        delivered=False,
                        contact_id=cid,
                        reason="delivery_wait_timeout",
                        delivery_state=last_state or "pending",
                        judge_decision=last_judge,
                        elapsed_s=round(max(0.0, time.monotonic() - started), 3),
                    )
                await asyncio.sleep(min(poll_gap, remaining))

            if not use_legacy_fallback:
                return DeliveryWaitResult(
                    status="timeout",
                    delivered=False,
                    contact_id=cid,
                    reason="delivery_wait_timeout",
                    delivery_state=last_state or "pending",
                    judge_decision=last_judge,
                    elapsed_s=round(max(0.0, time.monotonic() - started), 3),
                )

        if runtime is None:
            return DeliveryWaitResult(
                status="unavailable",
                delivered=False,
                contact_id=cid,
                reason="companion_runtime_unavailable",
            )

        def _probe_once() -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
            contact_row_dict: dict[str, Any] | None = None
            delivery_rows: list[dict[str, Any]] = []

            ro_ctx = getattr(runtime, "read_only_snapshot", None)
            if callable(ro_ctx):
                with ro_ctx() as conn:
                    if conn is not None and callable(getattr(conn, "execute", None)):
                        c_row = conn.execute(
                            "SELECT record_json, body FROM proactive_contacts WHERE contact_id = ?",
                            (cid,),
                        ).fetchone()
                        if c_row is not None:
                            contact_row_dict = {
                                "record_json": c_row["record_json"],
                                "body": c_row["body"],
                            }
                        d_rows = conn.execute(
                            """SELECT state, reason, delivered_at FROM background_deliveries
                               WHERE owner = 'proactive.contact'
                                 AND json_extract(request_json, '$.source_ref') = ?
                               ORDER BY rowid ASC""",
                            (cid,),
                        ).fetchall()
                        for r in d_rows:
                            delivery_rows.append(
                                {
                                    "state": str(r["state"] or ""),
                                    "reason": str(r["reason"] or ""),
                                    "delivered_at": r["delivered_at"],
                                }
                            )
                        return contact_row_dict, delivery_rows

            read_one = getattr(runtime, "read_one", None)
            read_all = getattr(runtime, "read_all", None)
            if callable(read_one):
                c_row = read_one(
                    "SELECT record_json, body FROM proactive_contacts WHERE contact_id = ?",
                    (cid,),
                )
                if c_row is not None:
                    contact_row_dict = {
                        "record_json": c_row["record_json"],
                        "body": c_row["body"],
                    }
            if callable(read_all):
                d_rows = read_all(
                    """SELECT state, reason, delivered_at FROM background_deliveries
                       WHERE owner = 'proactive.contact'
                         AND json_extract(request_json, '$.source_ref') = ?
                       ORDER BY rowid ASC""",
                    (cid,),
                )
                for r in d_rows or ():
                    delivery_rows.append(
                        {
                            "state": str(r["state"] or ""),
                            "reason": str(r["reason"] or ""),
                            "delivered_at": r["delivered_at"],
                        }
                    )
            return contact_row_dict, delivery_rows

        run_async = getattr(runtime, "run_read_async", None)
        terminal_fail_states = frozenset({"failed", "cancelled", "expired", "dead_letter"})

        while True:
            try:
                if callable(run_async):
                    contact_row, deliveries = await run_async(_probe_once)
                else:
                    contact_row, deliveries = await asyncio.to_thread(_probe_once)
            except Exception as exc:
                logger.debug("wait_for_companion_delivery probe error for %s: %s", cid, exc)
                contact_row, deliveries = None, []

            elapsed = round(max(0.0, time.monotonic() - started), 3)
            judge_decision = ""

            if contact_row is not None:
                raw_json = contact_row.get("record_json")
                doc: dict[str, Any] = {}
                if isinstance(raw_json, str) and raw_json.strip():
                    try:
                        parsed = json.loads(raw_json)
                        if isinstance(parsed, dict):
                            doc = parsed
                    except json.JSONDecodeError:
                        doc = {}
                elif isinstance(raw_json, Mapping):
                    doc = dict(raw_json)

                decision_val = str(doc.get("decision") or "").strip().lower()
                judge_obj = doc.get("judge") if isinstance(doc.get("judge"), Mapping) else {}
                judge_decision = str(judge_obj.get("decision") or "")
                judge_state = str(judge_obj.get("state") or "").strip().lower()

                if decision_val == "skip" or (
                    judge_state == "resolved" and judge_obj.get("allowed") is False
                ):
                    skip_reason = str(
                        doc.get("skip_reason")
                        or judge_obj.get("reason")
                        or "companion_skipped"
                    )
                    return DeliveryWaitResult(
                        status="skipped",
                        delivered=False,
                        contact_id=cid,
                        reason=skip_reason,
                        delivery_state="skipped",
                        judge_decision=judge_decision or "drop",
                        elapsed_s=elapsed,
                    )

            if deliveries:
                states = [str(d.get("state") or "").strip().lower() for d in deliveries]
                if any(st == "delivered" for st in states):
                    return DeliveryWaitResult(
                        status="delivered",
                        delivered=True,
                        contact_id=cid,
                        reason="delivered",
                        delivery_state="delivered",
                        judge_decision=judge_decision or "send",
                        elapsed_s=elapsed,
                    )
                if all(st in terminal_fail_states for st in states):
                    fail_reason = next(
                        (str(d.get("reason") or "") for d in deliveries if str(d.get("reason") or "").strip()),
                        states[-1],
                    )
                    return DeliveryWaitResult(
                        status="failed",
                        delivered=False,
                        contact_id=cid,
                        reason=fail_reason,
                        delivery_state=states[-1],
                        judge_decision=judge_decision,
                        elapsed_s=elapsed,
                    )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                last_state = str(deliveries[-1].get("state") or "") if deliveries else ""
                return DeliveryWaitResult(
                    status="timeout",
                    delivered=False,
                    contact_id=cid,
                    reason="delivery_wait_timeout",
                    delivery_state=last_state or "pending",
                    judge_decision=judge_decision,
                    elapsed_s=round(max(0.0, time.monotonic() - started), 3),
                )
            await asyncio.sleep(min(poll_gap, remaining))

    @staticmethod
    def should_promote_to_companion_life(
        digest: Any,
        *,
        shared: bool = False,
        min_score: float = DEFAULT_MIN_PROMOTE_SCORE,
        soft_score_gate: bool = False,
        hysteresis_ratio: float = 0.2,
    ) -> tuple[bool, str]:
        return should_promote_to_companion_life(
            digest,
            shared=shared,
            min_score=min_score,
            soft_score_gate=soft_score_gate,
            hysteresis_ratio=hysteresis_ratio,
        )

    @staticmethod
    async def _safe_record_gate_audit(
        store: Any,
        media_key: str,
        *,
        gate: str,
        decision: str,
        reason: str,
        inputs: Mapping[str, Any] | None = None,
    ) -> None:
        if store is None:
            return
        fn = getattr(store, "record_gate_audit", None)
        if not callable(fn):
            return
        try:
            res = fn(
                media_key,
                gate=gate,
                decision=decision,
                reason=reason,
                inputs=dict(inputs or {}),
            )
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("record_gate_audit skipped (%s/%s): %s", gate, decision, exc)

    _COMPANION_ACTIVITY_PREFIXES: tuple[str, ...] = ("video-watch-", "video-comment-")

    def _count_combined_role_life_today(
        self,
        *,
        role_life: Any,
        owner: Any,
        state_enum: Any,
        day_start_utc: datetime,
    ) -> int:
        """Count BOTH `video-watch-` and `video-comment-` completed activities since local midnight."""
        recent_fn = getattr(role_life, "recent_activities_for_role", None)
        list_fn = getattr(role_life, "activities_for_role", None)
        if callable(recent_fn):
            recent = recent_fn(
                owner,
                state=state_enum.COMPLETED,
                since=day_start_utc,
                limit=100,
            )
            return sum(
                1
                for item in (recent or ())
                if str(getattr(item, "activity_id", "")).startswith(self._COMPANION_ACTIVITY_PREFIXES)
            )
        if callable(list_fn):
            all_acts = list_fn(owner, state=state_enum.COMPLETED, limit=150)
            return sum(
                1
                for item in (all_acts or ())
                if str(getattr(item, "activity_id", "")).startswith(self._COMPANION_ACTIVITY_PREFIXES)
                and isinstance(getattr(item, "updated_at", None), datetime)
                and _ensure_utc(item.updated_at) >= day_start_utc
            )
        return 0

    async def _resolve_role_timezone_name(
        self,
        *,
        api: Any = None,
        application: Any = None,
        target_ctx: Any = None,
        user_id: str | None = None,
        at: datetime | None = None,
    ) -> str:
        """Resolve the active role's real IANA timezone, falling back to Asia/Shanghai only if absent."""
        # 1. Direct attributes on target_ctx / role object
        role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
        for obj in (target_ctx, role_obj):
            if obj is None:
                continue
            for attr in ("timezone", "role_timezone", "timezone_name", "quiet_timezone"):
                cand = getattr(obj, attr, None)
                if isinstance(cand, str) and cand.strip():
                    return cand.strip()

        # 2. Official companion.readonly-context.v1 snapshot when available
        if api is not None and self._supports_readonly_context_api(api):
            get_snap_fn = getattr(api, "get_role_context_snapshot", None)
            chosen_uid = str(user_id or "").strip()
            if not chosen_uid and target_ctx is not None:
                chosen_uid = str(getattr(target_ctx, "user_id", "") or "").strip()
            if chosen_uid and callable(get_snap_fn):
                try:
                    raw_snap = await get_snap_fn(
                        chosen_uid,
                        purpose=self.config.contact_purpose or "chat",
                        now=at,
                    )
                    if isinstance(raw_snap, Mapping):
                        tz_val = str(raw_snap.get("timezone") or "").strip()
                        if tz_val:
                            return tz_val
                except Exception as exc:
                    logger.debug("Timezone probe via official snapshot skipped: %s", exc)

        # 3. Lightweight proactive preferences / runtime state probe
        if application is not None and target_ctx is not None:
            def _probe_sync() -> str:
                proactive_svc = getattr(application, "proactive", None)
                prefs_svc = getattr(proactive_svc, "preferences", None)
                if prefs_svc is not None and callable(getattr(prefs_svc, "read", None)):
                    try:
                        prefs_out = prefs_svc.read(target_ctx, observed_at=at or datetime.now(timezone.utc))
                        prefs = (
                            prefs_out.unwrap()
                            if getattr(prefs_out, "is_success", False)
                            else (prefs_out if not hasattr(prefs_out, "is_success") else None)
                        )
                        pvals = getattr(prefs, "values", {}) if prefs is not None else {}
                        if isinstance(pvals, Mapping):
                            for key in ("role_timezone", "quiet_timezone", "timezone"):
                                cand = str(pvals.get(key) or "").strip()
                                if cand:
                                    return cand
                    except Exception:
                        pass
                runtime = getattr(application, "runtime", None)
                if runtime is not None and callable(getattr(runtime, "read_role_state", None)):
                    try:
                        raw_state = runtime.read_role_state(target_ctx)
                        if isinstance(raw_state, Mapping):
                            sleep_exec = raw_state.get("sleep_execution")
                            if isinstance(sleep_exec, Mapping):
                                cand = str(sleep_exec.get("timezone") or "").strip()
                                if cand:
                                    return cand
                            cand = str(raw_state.get("timezone") or "").strip()
                            if cand:
                                return cand
                    except Exception:
                        pass
                return ""

            try:
                found = await asyncio.to_thread(_probe_sync)
                if found:
                    return found
            except Exception:
                pass

        return "Asia/Shanghai"

    def discover_memory_companion_bridge(self) -> Any | None:
        """Discover active `astrbot_plugin_memory_companion` bridge for standalone fallback writes."""
        getter = getattr(self.context, "get_registered_star", None)
        if callable(getter):
            for name in ("astrbot_plugin_memory_companion", "memory_companion"):
                try:
                    meta = getter(name)
                except Exception:
                    continue
                star = getattr(meta, "star_cls", None) if meta is not None else None
                for cand in (getattr(star, "memory_companion", None), star):
                    if cand is not None and callable(getattr(cand, "record_persona_life", None)):
                        return cand

        list_stars = getattr(self.context, "get_all_stars", None)
        if callable(list_stars):
            try:
                for meta in list_stars() or ():
                    star = getattr(meta, "star_cls", None)
                    for cand in (getattr(star, "memory_companion", None), star):
                        if cand is not None and callable(getattr(cand, "record_persona_life", None)):
                            return cand
            except Exception:
                pass
        return None

    async def _fallback_record_to_memory_companion(
        self,
        *,
        content: str,
        external_event_id: str,
        activity_id: str,
        platform: str,
        tags: list[str],
        importance: float,
        metadata: dict[str, Any],
        cap: int,
        at: datetime,
        user_id: str | None = None,
    ) -> tuple[bool, str | None, str]:
        """Fallback direct write to `memory_companion.record_persona_life` when private_companion is absent.

        Enforces local-day daily cap and passes idempotent ``external_event_id`` so repeated
        calls never create duplicate entries.
        Returns ``(pushed, memory_id, status)``.
        """
        mc_bridge = self.discover_memory_companion_bridge()
        if mc_bridge is None:
            return False, None, "companion_unavailable"

        _tz_label, zone = self._safe_tzinfo("Asia/Shanghai")
        local_day_iso = at.astimezone(zone).date().isoformat()
        ctx_key = "standalone_memory_companion"

        stale_keys = [k for k in self._daily_companion_writes if k[1] != local_day_iso]
        for k in stale_keys:
            self._daily_companion_writes.pop(k, None)
        if cap == 0:
            return False, None, "cap_disabled"
        in_proc_ids = self._daily_companion_writes.get((ctx_key, local_day_iso), set())
        if activity_id in in_proc_ids:
            return False, None, "already_recorded"
        if not is_unlimited_cap(cap) and len(in_proc_ids) >= cap:
            return False, None, "daily_cap_reached"

        meta_out = dict(metadata)
        meta_out["external_event_id"] = external_event_id
        meta_out["idempotency_key"] = external_event_id
        try:
            pushed_id = await mc_bridge.record_persona_life(
                content=content[:1000],
                scope="private" if user_id else "unknown",
                visibility="bot_self",
                user_id=str(user_id or "").strip(),
                platform=platform,
                session_id="video_watch:standalone",
                occurred_at=at.isoformat(timespec="seconds"),
                tags=list(tags),
                importance=float(importance),
                confidence=0.85,
                external_event_id=external_event_id,
                idempotency_key=external_event_id,
                source_plugin="astrbot_plugin_video_watch",
                metadata=meta_out,
            )
            if pushed_id:
                self._record_unified_companion_write(ctx_key, local_day_iso, activity_id)
                return True, str(pushed_id), "memory_companion_direct"
            return False, None, "memory_companion_empty"
        except Exception as exc:
            logger.debug("Standalone memory_companion direct write failed softly: %s", exc)
            return False, None, f"memory_companion_error:{type(exc).__name__}"

    async def _check_unified_companion_write_cap(
        self,
        *,
        api: Any,
        application: Any,
        target_ctx: Any,
        activity_id: str,
        cap: int,
        at: datetime,
        timezone_name: str = "",
    ) -> tuple[str, str, str]:
        """Enforce one unified local-day cap across W2 (`MemoryPushPort`) AND W3 (`role_life`).

        Returns `(status, ctx_key, local_day_iso)` where `status` is one of:
        - `"allowed"`
        - `"cap_disabled"`
        - `"already_recorded"`
        - `"daily_cap_reached"`
        """
        role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
        role_id = str(getattr(role_obj, "subject_id", "") or "")
        ctx_key = str(getattr(target_ctx, "key", "") or role_id or "default")
        eff_tz = timezone_name or await self._resolve_role_timezone_name(
            api=api,
            application=application,
            target_ctx=target_ctx,
            at=at,
        )
        _tz_label, zone = self._safe_tzinfo(eff_tz)
        local_day = at.astimezone(zone).date()
        local_day_iso = local_day.isoformat()

        if cap == 0:
            return "cap_disabled", ctx_key, local_day_iso

        # Prune stale day keys in memory
        stale_keys = [k for k in self._daily_companion_writes if k[1] != local_day_iso]
        for k in stale_keys:
            self._daily_companion_writes.pop(k, None)

        in_proc_ids = self._daily_companion_writes.get((ctx_key, local_day_iso), set())
        if activity_id in in_proc_ids:
            return "already_recorded", ctx_key, local_day_iso

        role_life = getattr(application, "role_life", None)
        w3_count = 0
        if role_life is not None:
            rw_models = self._import_v2_module(api, "role_work.models")
            refs_mod = self._import_v2_module(api, "foundation.refs")
            state_enum = getattr(rw_models, "RoleActivityState", None) if rw_models is not None else None
            owner_cls = getattr(refs_mod, "RoleOwnerRef", None) if refs_mod is not None else None
            scope = getattr(target_ctx, "scope", None)
            if state_enum is not None and owner_cls is not None and scope is not None and role_id:
                day_start_utc = datetime(
                    local_day.year, local_day.month, local_day.day, tzinfo=zone
                ).astimezone(timezone.utc)

                def _probe_role_life() -> tuple[bool, int]:
                    owner = owner_cls(scope.installation_id, scope.bot_id, role_id)
                    if callable(getattr(role_life, "activity", None)):
                        try:
                            if role_life.activity(activity_id, owner=owner) is not None:
                                return True, 0
                        except KeyError:
                            pass
                    cnt = self._count_combined_role_life_today(
                        role_life=role_life,
                        owner=owner,
                        state_enum=state_enum,
                        day_start_utc=day_start_utc,
                    )
                    return False, cnt

                try:
                    exists, w3_count = await asyncio.to_thread(_probe_role_life)
                    if exists:
                        return "already_recorded", ctx_key, local_day_iso
                except Exception as exc:
                    logger.debug("Unified W2/W3 role_life cap probe skipped: %s", exc)

        combined_today = max(w3_count, len(in_proc_ids))
        if not is_unlimited_cap(cap) and combined_today >= cap:
            return "daily_cap_reached", ctx_key, local_day_iso
        return "allowed", ctx_key, local_day_iso

    def _record_unified_companion_write(self, ctx_key: str, local_day_iso: str, activity_id: str) -> None:
        bucket = self._daily_companion_writes.setdefault((ctx_key, local_day_iso), set())
        bucket.add(activity_id)

    async def record_watch_to_companion(
        self,
        digest: Any,
        *,
        silent: bool = True,
        shared: bool | None = None,
        min_promote_score: float | None = None,
        daily_activity_cap: int = 2,
        user_id: str | None = None,
        now: datetime | None = None,
        soft_score_gate: bool | None = None,
        hysteresis_ratio: float = 0.2,
        store: Any = None,
        source_tag: str | None = None,
        owner_recommended: bool = False,
    ) -> dict[str, Any]:
        """Record a watched video into private_companion via W2 (MemoryPushPort) + W3 (RoleActivity work=None).

        Issue #23: W3 checkpoint and W2 content carry ONLY objective metadata (platform / title /
        author / source label / tags / link) behind an explicit third-party boundary marker, and
        NEVER the video's plot summary, so private_companion memory never mistakes a watched
        video's storyline for the character's own lived experience.

        Fail-open always: errors never disrupt video browsing or sharing.
        - Enforces Promotion Gate (`should_promote_to_companion_life`) before writing W2/W3.
        - Supports opt-in `soft_score_gate` hysteresis (lower W2 importance `0.22` on soft-promotion)
          and structured `gate_audit` persistence whenever `store` is supplied.
        - Enforces a unified local-day `daily_activity_cap` across BOTH W2 and W3 (combining
          video watches and Bilibili comment interactions).
        """
        is_shared = (not bool(silent)) if shared is None else bool(shared)
        eff_min_score = (
            float(min_promote_score)
            if min_promote_score is not None
            else float(getattr(self.config, "min_promote_score", DEFAULT_MIN_PROMOTE_SCORE))
        )
        eff_soft_gate = (
            bool(soft_score_gate)
            if soft_score_gate is not None
            else bool(getattr(self.config, "promote_score_soft_mode", False))
        )

        platform = _digest_platform(digest)
        media_id = _digest_media_id(digest)
        audit_media_key = (
            str(getattr(digest, "media_key", "") or "").strip()
            or (f"{platform}:{media_id}" if media_id else f"{platform}:unknown")
        )

        result: dict[str, Any] = {
            "ok": False,
            "silent": bool(silent),
            "promoted": False,
            "soft_promoted": False,
            "promote_reason": "",
            "w2_pushed": False,
            "w2_memory_id": None,
            "w2_importance": None,
            "w3_recorded": False,
            "w3_status": "skipped",
            "w3_activity_id": "",
        }
        promote_ok, promote_reason = should_promote_to_companion_life(
            digest,
            shared=is_shared,
            min_score=eff_min_score,
            soft_score_gate=eff_soft_gate,
            hysteresis_ratio=hysteresis_ratio,
        )
        is_soft_promoted = bool(
            promote_ok and promote_reason.startswith("soft_promoted_below_threshold")
        )
        result["promoted"] = promote_ok
        result["soft_promoted"] = is_soft_promoted
        result["promote_reason"] = promote_reason

        audit_inputs: dict[str, Any] = {
            "self_score": getattr(digest, "self_score", None) if digest is not None else None,
            "min_score": eff_min_score,
            "shared": is_shared,
            "silent": bool(silent),
            "soft_score_gate": eff_soft_gate,
            "confidence": str(getattr(digest, "confidence", "") or "") if digest is not None else "",
            "is_pure_ad": bool(getattr(digest, "is_pure_ad", False)) if digest is not None else False,
            "cacheable": bool(getattr(digest, "cacheable", True)) if digest is not None else False,
        }
        if not promote_ok:
            await self._safe_record_gate_audit(
                store,
                audit_media_key,
                gate="companion_promote",
                decision="rejected",
                reason=promote_reason,
                inputs=audit_inputs,
            )
            result["w3_status"] = f"promotion_blocked:{promote_reason}"
            return result
        if is_soft_promoted:
            await self._safe_record_gate_audit(
                store,
                audit_media_key,
                gate="companion_promote",
                decision="soft_promoted",
                reason=promote_reason,
                inputs=audit_inputs,
            )

        cap = parse_cap_int(daily_activity_cap, 2, min_positive=0)
        if cap == 0:
            result["w3_status"] = "cap_disabled"
            return result

        platform_cn = _platform_cn_name(platform)
        media_key = f"{platform}:{media_id}" if media_id else f"{platform}:unknown"
        author = " ".join(str(getattr(digest, "author_name", "") or "").split())[:60]
        title = " ".join(str(getattr(digest, "title_or_desc", "") or "").split())[:90]
        taste_reason = " ".join(str(getattr(digest, "taste_reason", "") or "").split())[:120]
        canonical_url = _digest_canonical_url(digest)
        eff_source_tag = (
            str(source_tag or "").strip()
            or str(getattr(digest, "source_tag", "") or "").strip()
            or str(getattr(digest, "source_channel", "") or "").strip()
        )[:80]
        is_owner_recommended = bool(owner_recommended) or is_owner_recommended_source(eff_source_tag)
        source_label = watch_source_label(eff_source_tag, owner_recommended=is_owner_recommended)
        raw_tags = getattr(digest, "tags", None) or ()
        tag_list = [
            " ".join(str(t).split()).lstrip("#")[:20]
            for t in (raw_tags if isinstance(raw_tags, (list, tuple)) else ())
            if str(t or "").strip()
        ][:5]

        mode_label = "自己随手刷了" if silent else "刷到并分享了"
        # Issue #23: never fall back to the plot summary for the headline
        headline = title or (f"{author}的{platform_cn}视频" if author else f"一条{platform_cn}视频")
        description = f"{mode_label}一条{platform_cn}视频：{headline}"[:160]
        checkpoint = build_watch_w3_checkpoint(
            platform_cn=platform_cn,
            headline=headline,
            author=author,
            source_label=source_label,
            tags=tag_list,
            canonical_url=canonical_url,
        )
        w2_content = build_watch_w2_content(
            description=description,
            platform_cn=platform_cn,
            headline=headline,
            author=author,
            source_label=source_label,
            taste_reason=taste_reason,
        )
        boundary_meta: list[tuple[str, object]] = [
            ("source", "watched"),
            ("detail_level", "title_only"),
            ("experience_boundary", WATCH_EXPERIENCE_BOUNDARY),
            ("source_tag", eff_source_tag),
        ]
        if is_owner_recommended:
            boundary_meta.append(("owner_recommended", True))
        boundary_tags: tuple[str, ...] = ("third_party_watched",) + (
            ("owner_recommended",) if is_owner_recommended else ()
        )
        result["source_tag"] = eff_source_tag
        result["owner_recommended"] = is_owner_recommended
        w2_importance = 0.22 if is_soft_promoted else (0.38 if silent else 0.44)
        result["w2_importance"] = w2_importance

        api, _source, _version = self.discover_api()
        resolved = (
            self._resolve_primary_target(api, user_id=user_id, prefer_platform="aiocqhttp")
            if api is not None
            else None
        )
        if api is None or resolved is None:
            # Standalone fallback: direct idempotent write to memory_companion when private_companion is absent
            fallback_at = _ensure_utc(now) if isinstance(now, datetime) else datetime.now(timezone.utc)
            ext_id = f"video_watch:{media_key}"
            fb_activity_id = f"video-watch-{_sha256_hex(f'standalone:{media_key}')[:24]}"
            fb_meta: dict[str, Any] = {
                "event_type": "video_watch",
                "action_label": "刷视频",
                "video_platform": platform,
                "media_key": media_key,
                "silent_browse": bool(silent),
            }
            if is_soft_promoted:
                fb_meta["soft_promoted"] = True
            if taste_reason:
                fb_meta["taste_reason"] = taste_reason
            if author:
                fb_meta["author"] = author
            for b_key, b_val in boundary_meta:
                fb_meta[b_key] = b_val
            pushed, mem_id, fb_status = await self._fallback_record_to_memory_companion(
                content=w2_content,
                external_event_id=ext_id,
                activity_id=fb_activity_id,
                platform=platform,
                tags=["video_watch", platform, "persona_life", *boundary_tags],
                importance=w2_importance,
                metadata=fb_meta,
                cap=cap,
                at=fallback_at,
                user_id=user_id,
            )
            if pushed:
                result["w2_pushed"] = True
                result["w2_memory_id"] = mem_id
                result["w2_backend"] = "memory_companion_direct"
                result["w3_status"] = "companion_unavailable" if api is None else "target_unavailable"
                result["ok"] = True
            elif fb_status in ("already_recorded", "daily_cap_reached"):
                result["w3_status"] = fb_status
                result["ok"] = fb_status == "already_recorded"
            else:
                result["w3_status"] = "companion_unavailable" if api is None else "target_unavailable"
            return result

        _uid, _session, application, target_ctx = resolved
        at = self._resolve_timestamp(application, now)
        role_tz_name = await self._resolve_role_timezone_name(
            api=api,
            application=application,
            target_ctx=target_ctx,
            user_id=_uid,
            at=at,
        )

        role_obj_pre = getattr(getattr(target_ctx, "role_binding", None), "role", None)
        role_id_pre = str(getattr(role_obj_pre, "subject_id", "") or "")
        ctx_key_pre = str(getattr(target_ctx, "key", "") or role_id_pre or "default")
        activity_id = f"video-watch-{_sha256_hex(f'{ctx_key_pre}:{media_key}')[:24]}"
        result["w3_activity_id"] = activity_id

        # Unified W2 + W3 daily cap & idempotency check BEFORE pushing W2 or W3
        cap_status, cap_ctx_key, local_day_iso = await self._check_unified_companion_write_cap(
            api=api,
            application=application,
            target_ctx=target_ctx,
            activity_id=activity_id,
            cap=cap,
            at=at,
            timezone_name=role_tz_name,
        )
        if cap_status != "allowed":
            result["w3_status"] = cap_status
            result["ok"] = cap_status == "already_recorded"
            return result

        # ---- W2: MemoryPushPort (PUSH_PERSONA_LIFE, fail-open) ----
        mem_push_port = getattr(application, "memory_push", None)
        if mem_push_port is None:
            for child in ("journal_writer", "proactive"):
                nested = getattr(application, child, None)
                cand = getattr(nested, "memory_push", None) if nested is not None else None
                if callable(getattr(cand, "push", None)):
                    mem_push_port = cand
                    break

        if mem_push_port is not None and callable(getattr(mem_push_port, "push", None)):
            mp_mod = self._import_v2_module(api, "capabilities.memory_push")
            if mp_mod is not None:
                try:
                    record_cls = getattr(mp_mod, "MemoryPushRecord")
                    push_fn = getattr(mp_mod, "push_memory")
                    id_fn = getattr(mp_mod, "push_memory_id")
                    kind_life = getattr(mp_mod, "PUSH_PERSONA_LIFE", "persona_life")

                    scope = getattr(target_ctx, "scope", None)
                    role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                    role_anchor = (
                        str(getattr(role_obj, "subject_id", "") or "")
                        or str(getattr(target_ctx, "key", "") or "default")
                    )
                    plat_name = str(getattr(scope, "platform", "") or "")
                    meta_items: list[tuple[str, object]] = [
                        ("event_type", "video_watch"),
                        ("action_label", "刷视频"),
                        ("video_platform", platform),
                        ("media_key", media_key),
                        ("silent_browse", bool(silent)),
                    ]
                    if is_soft_promoted:
                        meta_items.append(("soft_promoted", True))
                    if taste_reason:
                        meta_items.append(("taste_reason", taste_reason))
                    if author:
                        meta_items.append(("author", author))
                    if role_anchor:
                        meta_items.append(("role_id", role_anchor))
                    meta_items.extend(boundary_meta)

                    exec_mod = self._import_v2_module(api, "execution.models")
                    task_ctx_cls = getattr(exec_mod, "TaskContext", None) if exec_mod is not None else None
                    push_ctx = (
                        target_ctx
                        if (task_ctx_cls is None or isinstance(target_ctx, task_ctx_cls))
                        else None
                    )
                    mem_content = w2_content[:1000]
                    record = record_cls(
                        memory_id=id_fn(kind_life, "video_watch", role_anchor, media_key),
                        content=mem_content,
                        kind=kind_life,
                        scope="unknown",
                        session_id="private_companion_v2:video_watch",
                        platform=plat_name,
                        occurred_at=at.isoformat(timespec="seconds"),
                        tags=("video_watch", platform, "persona_life", *boundary_tags),
                        metadata=tuple(meta_items),
                        confidence=0.85,
                        importance=w2_importance,
                        context=push_ctx,
                        visibility="bot_self",
                    )
                    pushed_id = await push_fn(mem_push_port, record)
                    if pushed_id:
                        result["w2_pushed"] = True
                        result["w2_memory_id"] = pushed_id
                except Exception as exc:
                    logger.debug("W2 MemoryPushPort write-back skipped: %s", exc)

        # ---- W3: Native RoleActivity(work=None) -> COMPLETED (rate-capped) ----
        role_life = getattr(application, "role_life", None)
        if cap == 0:
            result["w3_status"] = "cap_disabled"
        elif role_life is None:
            result["w3_status"] = "role_life_unavailable"
        else:
            rw_models = self._import_v2_module(api, "role_work.models")
            refs_mod = self._import_v2_module(api, "foundation.refs")
            if rw_models is None or refs_mod is None:
                result["w3_status"] = "v2_models_unavailable"
            else:
                activity_cls = getattr(rw_models, "RoleActivity", None)
                state_enum = getattr(rw_models, "RoleActivityState", None)
                owner_cls = getattr(refs_mod, "RoleOwnerRef", None)
                scope = getattr(target_ctx, "scope", None)
                role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                role_id = str(getattr(role_obj, "subject_id", "") or "")
                ctx_key = str(getattr(target_ctx, "key", "") or role_id or "default")

                if activity_cls is None or state_enum is None or owner_cls is None or scope is None or not role_id:
                    result["w3_status"] = "role_identity_unavailable"
                else:
                    _tz_label, zone = self._safe_tzinfo(role_tz_name)
                    local_day = at.astimezone(zone).date()
                    day_start_utc = datetime(
                        local_day.year, local_day.month, local_day.day, tzinfo=zone
                    ).astimezone(timezone.utc)

                    activity_id = f"video-watch-{_sha256_hex(f'{ctx_key}:{media_key}')[:24]}"
                    result["w3_activity_id"] = activity_id

                    def _write_w3_sync() -> str:
                        owner = owner_cls(scope.installation_id, scope.bot_id, role_id)
                        # Idempotency check
                        if callable(getattr(role_life, "activity", None)):
                            try:
                                existing = role_life.activity(activity_id, owner=owner)
                                if existing is not None:
                                    return "already_recorded"
                            except KeyError:
                                pass

                        # Persistent combined daily cap check (watch + comment)
                        if not is_unlimited_cap(cap):
                            today_count = self._count_combined_role_life_today(
                                role_life=role_life,
                                owner=owner,
                                state_enum=state_enum,
                                day_start_utc=day_start_utc,
                            )
                            if today_count >= cap:
                                return "daily_cap_reached"

                        started_at = at - timedelta(seconds=30)
                        act = activity_cls(
                            activity_id=activity_id,
                            role_id=role_id,
                            scope=scope,
                            started_at=started_at,
                            state=state_enum.ACTIVE,
                            description=description,
                            checkpoint="",
                            work=None,
                        )
                        role_life.add_activity(act)
                        role_life.transition_activity(
                            activity_id,
                            owner=act.owner,
                            expected_revision=1,
                            state=state_enum.COMPLETED,
                            operation_id=f"{activity_id}:completed",
                            checkpoint=checkpoint,
                            observed_at=at,
                        )
                        notify_fn = getattr(application, "notify", None)
                        if callable(notify_fn):
                            try:
                                notify_fn()
                            except Exception:
                                pass
                        return "recorded"

                    try:
                        w3_status = await asyncio.to_thread(_write_w3_sync)
                        result["w3_status"] = w3_status
                        result["w3_recorded"] = w3_status == "recorded"
                    except Exception as exc:
                        logger.debug("W3 RoleActivity write-back skipped: %s", exc)
                        result["w3_status"] = f"error:{type(exc).__name__}"

        if result["w2_pushed"] or result["w3_recorded"]:
            self._record_unified_companion_write(cap_ctx_key, local_day_iso, activity_id)
        result["ok"] = bool(result["w2_pushed"] or result["w3_recorded"] or result["w3_status"] == "already_recorded")
        return result

    async def resolve_role_instruction(self, user_id: str | None = None) -> str:
        """Public helper returning the active character's persona prompt from private_companion (or '')."""
        api, _source, _version = self.discover_api()
        if api is None:
            return ""
        resolved = self._resolve_primary_target(api, user_id=user_id, prefer_platform="aiocqhttp")
        if resolved is None:
            return ""
        _uid, _session, application, target_ctx = resolved
        try:
            return str(
                await self._resolve_role_instruction(
                    api=api,
                    application=application,
                    target_ctx=target_ctx,
                )
                or ""
            ).strip()
        except Exception as exc:
            logger.debug("resolve_role_instruction failed: %s", exc)
            return ""

    async def record_comment_interaction_to_companion(
        self,
        item: Any,
        reply_text: str,
        *,
        daily_activity_cap: int = 2,
        user_id: str | None = None,
        now: datetime | None = None,
        umo: str = "",
        bound_user_label: str = "",
    ) -> dict[str, Any]:
        """Fail-open W2/W3 write-back recording a notable Bilibili or Douyin comment @/reply interaction.

        When `umo` or `bound_user_label` identifies a paired private companion user, writes W2
        under `scope="private"` + `session_id=resolved_umo` instead of `unknown/bot_self`.
        Issue #22: auto-detects `item.platform == "douyin"` (`DouyinCommentInboxItem`) and switches
        to Douyin labels, event types and an isolated idempotency key namespace (Bilibili items keep
        their exact legacy ids/keys for full backward compatibility).
        """
        result: dict[str, Any] = {
            "ok": False,
            "w2_pushed": False,
            "w2_memory_id": None,
            "w2_scope": "unknown",
            "w2_session_id": "private_companion_v2:video_watch",
            "w2_visibility": "bot_self",
            "w3_recorded": False,
            "w3_status": "skipped",
            "w3_activity_id": "",
        }
        cap = parse_cap_int(daily_activity_cap, 2, min_positive=0)
        if cap == 0:
            result["w3_status"] = "cap_disabled"
            return result

        is_douyin = str(getattr(item, "platform", "bilibili") or "bilibili").strip().lower() == "douyin"
        comment_platform = "douyin" if is_douyin else "bilibili"
        plat_cn = "抖音" if is_douyin else "B站"
        event_type = "douyin_comment_reply" if is_douyin else "bili_comment_reply"
        action_label = "抖音评论互动" if is_douyin else "B站评论互动"
        id_ns = "douyin_comment" if is_douyin else "bili_comment"
        if is_douyin:
            rpid = str(
                getattr(item, "cid", "") or getattr(item, "item_key", "") or getattr(item, "notice_id", "") or ""
            ).strip()
            act_key = f"douyin:{rpid}"
        else:
            rpid = str(getattr(item, "rpid", "") or "")
            act_key = rpid
        feed_kind = str(getattr(item, "feed_kind", "at") or "at")
        sender_name = " ".join(str(getattr(item, "sender_name", "") or "网友").split())[:40]
        title = " ".join(
            str(getattr(item, "title", "") or getattr(item, "aweme_title", "") or "").split()
        )[:80]
        incoming = " ".join(str(getattr(item, "content", "") or "").split())[:180]
        reply_clean = " ".join(str(reply_text or "").split())[:180]
        action_word = "@了自己" if feed_kind == "at" else "回复了自己"
        where = f"《{title}》{plat_cn}评论区" if (title and is_douyin) else (
            f"《{title}》评论区" if title else f"{plat_cn}评论区"
        )
        description = f"在{where}回复了{sender_name}的互动"[:160]
        checkpoint = f"{sender_name}在{where}{action_word}：“{incoming}”，我回复了：“{reply_clean}”"[:800]

        api, _source, _version = self.discover_api()
        cleaned_umo = str(umo or "").strip()
        cleaned_label = " ".join(str(bound_user_label or "").split()).strip()[:48]
        eff_uid = str(user_id or "").strip()
        if not eff_uid and cleaned_umo:
            eff_uid = cleaned_umo.rsplit(":", 1)[-1].strip() if ":" in cleaned_umo else cleaned_umo

        resolved = (
            self._resolve_primary_target(
                api,
                user_id=eff_uid or None,
                prefer_platform="aiocqhttp",
            )
            if api is not None
            else None
        )
        if api is None or resolved is None:
            fallback_at = _ensure_utc(now) if isinstance(now, datetime) else datetime.now(timezone.utc)
            ext_id = f"video_watch:{id_ns}:{rpid or 'unknown'}"
            fb_activity_id = f"video-comment-{_sha256_hex(f'standalone:{act_key}')[:24]}"
            pushed, mem_id, fb_status = await self._fallback_record_to_memory_companion(
                content=f"{description}。{checkpoint}",
                external_event_id=ext_id,
                activity_id=fb_activity_id,
                platform=comment_platform,
                tags=["video_watch", comment_platform, "comment_interact", "persona_life"],
                importance=0.40,
                metadata={
                    "event_type": event_type,
                    "action_label": action_label,
                    "rpid": rpid,
                    "feed_kind": feed_kind,
                },
                cap=cap,
                at=fallback_at,
                user_id=eff_uid or user_id,
            )
            if pushed:
                result["w2_pushed"] = True
                result["w2_memory_id"] = mem_id
                result["w2_backend"] = "memory_companion_direct"
                result["w3_status"] = "companion_unavailable" if api is None else "target_unavailable"
                result["ok"] = True
            elif fb_status in ("already_recorded", "daily_cap_reached"):
                result["w3_status"] = fb_status
                result["ok"] = fb_status == "already_recorded"
            else:
                result["w3_status"] = "companion_unavailable" if api is None else "target_unavailable"
            return result

        resolved_uid, _session, application, target_ctx = resolved
        at = self._resolve_timestamp(application, now)
        role_tz_name = await self._resolve_role_timezone_name(
            api=api,
            application=application,
            target_ctx=target_ctx,
            user_id=resolved_uid,
            at=at,
        )

        is_bound_private = bool(cleaned_umo or cleaned_label)
        resolved_umo = cleaned_umo or (
            self._build_target_umo(api, target_ctx, resolved_uid) if is_bound_private else ""
        )
        w2_scope = "private" if (is_bound_private and resolved_umo) else "unknown"
        w2_session_id = resolved_umo if w2_scope == "private" else "private_companion_v2:video_watch"
        w2_visibility = "private_pair" if w2_scope == "private" else "bot_self"
        result["w2_scope"] = w2_scope
        result["w2_session_id"] = w2_session_id
        result["w2_visibility"] = w2_visibility
        role_obj_pre = getattr(getattr(target_ctx, "role_binding", None), "role", None)
        role_id_pre = str(getattr(role_obj_pre, "subject_id", "") or "")
        ctx_key_pre = str(getattr(target_ctx, "key", "") or role_id_pre or "default")
        activity_id = f"video-comment-{_sha256_hex(f'{ctx_key_pre}:{act_key}')[:24]}"
        result["w3_activity_id"] = activity_id

        # Unified W2 + W3 daily cap & idempotency check BEFORE pushing W2 or W3
        cap_status, cap_ctx_key, local_day_iso = await self._check_unified_companion_write_cap(
            api=api,
            application=application,
            target_ctx=target_ctx,
            activity_id=activity_id,
            cap=cap,
            at=at,
            timezone_name=role_tz_name,
        )
        if cap_status != "allowed":
            result["w3_status"] = cap_status
            result["ok"] = cap_status == "already_recorded"
            return result

        actor_label = (
            f"{cleaned_label}（{plat_cn}：{sender_name}）"
            if cleaned_label and cleaned_label != sender_name
            else (cleaned_label or sender_name)
        )
        description = f"在{where}回复了{actor_label}的互动"[:160]
        checkpoint = f"{actor_label}在{where}{action_word}：“{incoming}”，我回复了：“{reply_clean}”"[:800]
        # ---- W2: MemoryPushPort (fail-open) ----
        mem_push_port = getattr(application, "memory_push", None)
        if mem_push_port is None:
            for child in ("journal_writer", "proactive"):
                nested = getattr(application, child, None)
                cand = getattr(nested, "memory_push", None) if nested is not None else None
                if callable(getattr(cand, "push", None)):
                    mem_push_port = cand
                    break

        if mem_push_port is not None and callable(getattr(mem_push_port, "push", None)):
            mp_mod = self._import_v2_module(api, "capabilities.memory_push")
            if mp_mod is not None:
                try:
                    record_cls = getattr(mp_mod, "MemoryPushRecord")
                    push_fn = getattr(mp_mod, "push_memory")
                    id_fn = getattr(mp_mod, "push_memory_id")
                    kind_life = getattr(mp_mod, "PUSH_PERSONA_LIFE", "persona_life")
                    kind_shared = getattr(mp_mod, "PUSH_SHARED_EXPERIENCE", kind_life)
                    record_kind = kind_shared if w2_scope == "private" else kind_life

                    scope = getattr(target_ctx, "scope", None)
                    role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                    role_anchor = (
                        str(getattr(role_obj, "subject_id", "") or "")
                        or str(getattr(target_ctx, "key", "") or "default")
                    )
                    plat_name = str(getattr(scope, "platform", "") or "")
                    exec_mod = self._import_v2_module(api, "execution.models")
                    task_ctx_cls = getattr(exec_mod, "TaskContext", None) if exec_mod is not None else None
                    push_ctx = (
                        target_ctx
                        if (task_ctx_cls is None or isinstance(target_ctx, task_ctx_cls))
                        else None
                    )
                    meta_items: list[tuple[str, object]] = [
                        ("event_type", event_type),
                        ("action_label", action_label),
                        ("rpid", rpid),
                        ("feed_kind", feed_kind),
                    ]
                    if is_douyin:
                        meta_items.append(("comment_platform", "douyin"))
                    if cleaned_label:
                        meta_items.append(("bound_user_label", cleaned_label))
                    if w2_scope == "private" and resolved_umo:
                        meta_items.append(("companion_umo", resolved_umo))

                    record = record_cls(
                        memory_id=id_fn(record_kind, id_ns, role_anchor, rpid or "unknown"),
                        content=f"{description}。{checkpoint}"[:1000],
                        kind=record_kind,
                        scope=w2_scope,
                        session_id=w2_session_id,
                        platform=plat_name,
                        occurred_at=at.isoformat(timespec="seconds"),
                        tags=("video_watch", comment_platform, "comment_interact", "persona_life"),
                        metadata=tuple(meta_items),
                        confidence=0.85,
                        importance=0.45 if w2_scope == "private" else 0.40,
                        context=push_ctx,
                        visibility=w2_visibility,
                    )
                    pushed_id = await push_fn(mem_push_port, record)
                    if pushed_id:
                        result["w2_pushed"] = True
                        result["w2_memory_id"] = pushed_id
                except Exception as exc:
                    logger.debug("W2 comment interaction push skipped: %s", exc)

        # ---- W3: RoleActivity(work=None) -> COMPLETED (rate-capped) ----
        role_life = getattr(application, "role_life", None)
        if cap == 0:
            result["w3_status"] = "cap_disabled"
        elif role_life is None:
            result["w3_status"] = "role_life_unavailable"
        else:
            rw_models = self._import_v2_module(api, "role_work.models")
            refs_mod = self._import_v2_module(api, "foundation.refs")
            if rw_models is not None and refs_mod is not None:
                activity_cls = getattr(rw_models, "RoleActivity", None)
                state_enum = getattr(rw_models, "RoleActivityState", None)
                owner_cls = getattr(refs_mod, "RoleOwnerRef", None)
                scope = getattr(target_ctx, "scope", None)
                role_obj = getattr(getattr(target_ctx, "role_binding", None), "role", None)
                role_id = str(getattr(role_obj, "subject_id", "") or "")
                ctx_key = str(getattr(target_ctx, "key", "") or role_id or "default")
                if activity_cls and state_enum and owner_cls and scope is not None and role_id:
                    _tz_label, zone = self._safe_tzinfo(role_tz_name)
                    local_day = at.astimezone(zone).date()
                    day_start_utc = datetime(
                        local_day.year, local_day.month, local_day.day, tzinfo=zone
                    ).astimezone(timezone.utc)
                    activity_id = f"video-comment-{_sha256_hex(f'{ctx_key}:{act_key}')[:24]}"
                    result["w3_activity_id"] = activity_id

                    def _write_w3_comment() -> str:
                        owner = owner_cls(scope.installation_id, scope.bot_id, role_id)
                        if callable(getattr(role_life, "activity", None)):
                            try:
                                if role_life.activity(activity_id, owner=owner) is not None:
                                    return "already_recorded"
                            except KeyError:
                                pass
                        if not is_unlimited_cap(cap):
                            today_count = self._count_combined_role_life_today(
                                role_life=role_life,
                                owner=owner,
                                state_enum=state_enum,
                                day_start_utc=day_start_utc,
                            )
                            if today_count >= cap:
                                return "daily_cap_reached"
                        act = activity_cls(
                            activity_id=activity_id,
                            role_id=role_id,
                            scope=scope,
                            started_at=at - timedelta(seconds=15),
                            state=state_enum.ACTIVE,
                            description=description,
                            checkpoint="",
                            work=None,
                        )
                        role_life.add_activity(act)
                        role_life.transition_activity(
                            activity_id,
                            owner=act.owner,
                            expected_revision=1,
                            state=state_enum.COMPLETED,
                            operation_id=f"{activity_id}:completed",
                            checkpoint=checkpoint,
                            observed_at=at,
                        )
                        notify_fn = getattr(application, "notify", None)
                        if callable(notify_fn):
                            try:
                                notify_fn()
                            except Exception:
                                pass
                        return "recorded"

                    try:
                        w3_status = await asyncio.to_thread(_write_w3_comment)
                        result["w3_status"] = w3_status
                        result["w3_recorded"] = w3_status == "recorded"
                    except Exception as exc:
                        logger.debug("W3 comment interaction write-back skipped: %s", exc)
                        result["w3_status"] = f"error:{type(exc).__name__}"

        if result["w2_pushed"] or result["w3_recorded"]:
            self._record_unified_companion_write(cap_ctx_key, local_day_iso, activity_id)
        result["ok"] = bool(
            result["w2_pushed"] or result["w3_recorded"] or result["w3_status"] == "already_recorded"
        )
        return result
