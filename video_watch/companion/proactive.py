"""Multi-platform autonomous browsing (Douyin + Bilibili) and 3-channel (QQ × Douyin × Bilibili) share matrix."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..media import async_media_workdir
from ..models import (
    BrowseCandidate,
    HotTopic,
    VideoDigest,
    VideoMedia,
    WatchConfig,
)
from ..providers.base import (
    AuthExpiredError,
    BrowserUnavailableError,
    CaptchaError,
    LoginWallError,
    MediaTooLargeError,
    RateLimitError,
    VideoTransportError,
)
from ..providers.bilibili.dm_client import BilibiliDmClient
from ..providers.bilibili.http_client import BilibiliHttpClient
from ..providers.douyin.browser_xhr import BrowserXhrTransport
from ..providers.douyin.dm_client import DouyinDmClient
from ..providers.douyin.http_fast import HttpFastTransport
from ..store import WatchStore, make_content_hash
from ..url_parser import (
    extract_media_refs_from_text,
    is_valid_avid,
    is_valid_aweme_id,
    is_valid_bvid,
)
from .bridge import (
    CompanionBridge,
    ShareOutcome,
    ShareTargetOutcome,
    _digest_canonical_url,
    _digest_media_id,
    _digest_platform,
    _platform_cn_name,
    redact_identifier,
)
from .reactive import (
    CIRCUIT_BILI_AUTH_EXPIRED,
    CIRCUIT_BILI_RATE_LIMIT,
    CIRCUIT_BROWSER_CAPTCHA,
    CIRCUIT_BROWSER_LOGIN_WALL,
    VideoWatchService,
)

from ..log_utils import get_logger

logger = get_logger("astrbot_plugin_video_watch.companion.proactive")

QqShareMode = Literal["off", "message_only", "video_only", "video_and_message"]
DmShareMode = Literal["off", "card_only", "message_only", "card_and_message"]
DouyinShareMode = DmShareMode
BilibiliShareMode = DmShareMode
ChannelOverride = Literal["all", "qq", "douyin", "bilibili"]

VALID_QQ_SHARE_MODES: frozenset[str] = frozenset(
    {"off", "message_only", "video_only", "video_and_message"}
)
VALID_DM_SHARE_MODES: frozenset[str] = frozenset(
    {"off", "card_only", "message_only", "card_and_message"}
)
VALID_DOUYIN_SHARE_MODES = VALID_DM_SHARE_MODES
VALID_BILIBILI_SHARE_MODES = VALID_DM_SHARE_MODES

_AD_SPAM_MARKERS: tuple[str, ...] = (
    "商品橱窗",
    "点击左下角小黄车",
    "同款链接在下方",
    "限时特惠秒杀",
    "#广告",
    "#推广",
)


@dataclass(slots=True)
class ProactiveConfig:
    """Configuration for autonomous multi-platform browsing and 3-channel sharing."""

    auto_browse_enabled: bool = False
    interval_minutes: int = 180
    jitter_minutes: int = 25
    browse_platforms: list[str] = field(default_factory=lambda: ["douyin", "bilibili"])
    browse_sources: list[str] = field(default_factory=lambda: ["hot_search", "feed", "popular"])
    interests: list[str] = field(default_factory=list)
    max_candidates_per_run: int = 5
    daily_share_limit: int = 2
    daily_watch_limit: int = 20
    dry_run: bool = False
    min_gap_seconds: int = 30
    captcha_cooldown_s: int = 7200
    login_wall_cooldown_s: int = 3600

    # 3-Channel Share Matrix (QQ × Douyin × Bilibili)
    qq_share_mode: QqShareMode = "message_only"
    qq_video_max_mb: int = 40
    qq_message_include_url: bool = True

    douyin_share_mode: DouyinShareMode = "off"
    douyin_card_fallback_to_link: bool = True
    douyin_target_friend_name: str = ""
    douyin_target_user_id: str = ""

    bilibili_share_mode: BilibiliShareMode = "off"
    bilibili_card_fallback_to_link: bool = True
    bilibili_target_uid: str = ""
    bilibili_target_name: str = ""

    cross_channel_context_hint: bool = True

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> ProactiveConfig:
        cfg = config if isinstance(config, Mapping) else {}
        pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        pol = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}

        def _b(d: Mapping[str, Any], key: str, default: bool) -> bool:
            val = d.get(key, default)
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes", "on")

        def _i(d: Mapping[str, Any], key: str, default: int, lo: int = 0) -> int:
            try:
                return max(lo, int(d.get(key, default)))
            except (TypeError, ValueError):
                return default

        def _sl(d: Mapping[str, Any], key: str, default: list[str]) -> list[str]:
            raw = d.get(key)
            if isinstance(raw, (list, tuple)):
                return [str(x).strip() for x in raw if str(x).strip()]
            return list(default)

        platforms = [
            p.lower()
            for p in _sl(pro, "browse_platforms", ["douyin", "bilibili"])
            if p.lower() in ("douyin", "bilibili")
        ]
        if not platforms:
            platforms = ["douyin", "bilibili"]

        sources = _sl(pro, "browse_sources", ["hot_search", "feed", "popular"])
        if not sources:
            sources = ["hot_search", "feed", "popular"]

        qq_mode = str(pro.get("qq_share_mode") or "message_only").strip().lower()
        if qq_mode not in VALID_QQ_SHARE_MODES:
            qq_mode = "message_only"

        dy_mode = str(pro.get("douyin_share_mode") or "off").strip().lower()
        if dy_mode not in VALID_DOUYIN_SHARE_MODES:
            dy_mode = "off"

        bi_mode = str(pro.get("bilibili_share_mode") or "off").strip().lower()
        if bi_mode not in VALID_BILIBILI_SHARE_MODES:
            bi_mode = "off"

        return cls(
            auto_browse_enabled=_b(pro, "auto_browse_enabled", False),
            interval_minutes=_i(pro, "interval_minutes", 180, lo=5),
            jitter_minutes=_i(pro, "jitter_minutes", 25, lo=0),
            browse_platforms=platforms,
            browse_sources=sources,
            interests=_sl(pro, "interests", []),
            max_candidates_per_run=_i(pro, "max_candidates_per_run", 5, lo=1),
            daily_share_limit=_i(pro, "daily_share_limit", 2, lo=0),
            daily_watch_limit=_i(pro, "daily_watch_limit", 20, lo=1),
            dry_run=_b(pro, "dry_run", False),
            min_gap_seconds=_i(pol, "min_gap_seconds", 30, lo=0),
            captcha_cooldown_s=_i(pol, "captcha_cooldown_minutes", 120, lo=1) * 60,
            login_wall_cooldown_s=_i(pol, "login_wall_cooldown_minutes", 60, lo=1) * 60,
            qq_share_mode=qq_mode,  # type: ignore[arg-type]
            qq_video_max_mb=_i(pro, "qq_video_max_mb", 40, lo=1),
            qq_message_include_url=_b(pro, "qq_message_include_url", True),
            douyin_share_mode=dy_mode,  # type: ignore[arg-type]
            douyin_card_fallback_to_link=_b(pro, "douyin_card_fallback_to_link", True),
            douyin_target_friend_name=str(pro.get("douyin_target_friend_name") or "").strip(),
            douyin_target_user_id=str(pro.get("douyin_target_user_id") or "").strip(),
            bilibili_share_mode=bi_mode,  # type: ignore[arg-type]
            bilibili_card_fallback_to_link=_b(pro, "bilibili_card_fallback_to_link", True),
            bilibili_target_uid=str(pro.get("bilibili_target_uid") or "").strip(),
            bilibili_target_name=str(pro.get("bilibili_target_name") or "").strip(),
            cross_channel_context_hint=_b(pro, "cross_channel_context_hint", True),
        )


@dataclass(slots=True)
class BrowseRunResult:
    """Structured outcome of a manual or scheduled browse/share cycle."""

    status: str
    keyword: str = ""
    dry_run: bool = False
    hot_topics: list[HotTopic] = field(default_factory=list)
    candidates_discovered: int = 0
    candidates_after_triage: int = 0
    selected_candidate: BrowseCandidate | None = None
    digest: VideoDigest | None = None
    share_outcome: ShareOutcome | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "keyword": self.keyword,
            "dry_run": self.dry_run,
            "hot_topics": [t.to_dict() for t in self.hot_topics[:10]],
            "candidates_discovered": self.candidates_discovered,
            "candidates_after_triage": self.candidates_after_triage,
            "selected_media_key": self.selected_candidate.media_key if self.selected_candidate else "",
            "selected_media_id": self.selected_candidate.media_id if self.selected_candidate else "",
            "digest": self.digest.to_dict() if self.digest else None,
            "share_outcome": self.share_outcome.to_dict() if self.share_outcome else None,
            "notes": list(self.notes),
        }

    def format_summary(self) -> str:
        lines: list[str] = [f"【刷视频结果】状态：{self.status}"]
        if self.keyword:
            lines.append(f"关键词：{self.keyword}")
        if self.dry_run:
            lines.append("模式：演练（dry_run，不触发主动推送）")
        lines.append(
            f"候选发现：{self.candidates_discovered} 条 → 初筛去重后：{self.candidates_after_triage} 条"
        )
        if self.hot_topics:
            top_words = " / ".join(t.word for t in self.hot_topics[:5])
            lines.append(f"热榜参考：{top_words}")
        if self.digest is not None:
            lines.append("")
            lines.append(self.digest.to_prompt_block(max_chars=900))
            if self.digest.share_url:
                lines.append(f"链接：{self.digest.share_url}")
        if self.share_outcome is not None:
            so = self.share_outcome
            lines.append(
                f"\n主动分享：channel={so.channel}, accepted={so.accepted}, "
                f"delivered={so.delivered_count}, skipped={so.skipped_count}, "
                f"failed={so.failed_count}, reason={so.reason}"
            )
            for sub in so.outcomes:
                lines.append(
                    f"  - [{sub.channel}] target={sub.target_redacted or '-'} "
                    f"accepted={sub.accepted} skipped={sub.skipped} reason={sub.reason}"
                )
        if self.notes:
            lines.append("备注：" + "；".join(self.notes[:5]))
        return "\n".join(lines).strip()


def score_browse_candidate(
    candidate: BrowseCandidate,
    *,
    interests: list[str],
    max_duration_s: float = 300.0,
) -> tuple[bool, float, str]:
    """Stage 0 metadata triage: filter spam/oversize items and assign a relevance score."""
    if not candidate.media_id:
        return False, 0.0, "missing_media_id"
    if candidate.media_type == "video" and candidate.duration_s > max_duration_s > 0:
        return False, 0.0, f"duration_exceeded({candidate.duration_s:.0f}s)"

    haystack = " ".join(
        [
            candidate.title or "",
            candidate.desc or "",
            candidate.author_name or "",
            " ".join(candidate.tags or ()),
        ]
    ).lower()

    for marker in _AD_SPAM_MARKERS:
        if marker.lower() in haystack:
            return False, 0.0, f"ad_spam_marker({marker})"

    score = 0.0

    matched_interests = 0
    for kw in interests:
        cleaned = kw.strip().lower()
        if cleaned and cleaned in haystack:
            matched_interests += 1
            score += 3.0

    diggs = max(0, int(candidate.stats.digg_count))
    comments = max(0, int(candidate.stats.comment_count))
    plays = max(0, int(candidate.stats.play_count))
    score += math.log10(diggs + 1) * 0.6 + math.log10(comments + 1) * 0.4 + math.log10(plays + 1) * 0.15

    if candidate.media_type == "note":
        score += 1.0
    elif 8.0 <= candidate.duration_s <= 120.0:
        score += 1.5
    elif 0 < candidate.duration_s <= 240.0:
        score += 0.7

    if len((candidate.title or candidate.desc or "").strip()) >= 8:
        score += 0.5

    if candidate.keyword:
        score += 0.8

    reason = f"interests={matched_interests}" if matched_interests else "engagement"
    return True, round(score, 3), reason


class ProactiveBrowseOrchestrator:
    """Schedules and executes autonomous Douyin + Bilibili browsing & 3-channel (QQ × Douyin × Bilibili) sharing."""

    def __init__(
        self,
        *,
        http_transport: HttpFastTransport,
        browser_transport: BrowserXhrTransport | None,
        watch_service: VideoWatchService,
        bridge: CompanionBridge,
        store: WatchStore,
        watch_config: WatchConfig,
        proactive_config: ProactiveConfig,
        dm_client: DouyinDmClient | None = None,
        bili_http_client: BilibiliHttpClient | None = None,
        bili_dm_client: BilibiliDmClient | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.http_transport = http_transport
        self.browser_transport = browser_transport
        self.watch_service = watch_service
        self.bridge = bridge
        self.store = store
        self.watch_config = watch_config
        self.proactive_config = proactive_config
        self.dm_client = dm_client
        self.bili_http_client = bili_http_client
        self.bili_dm_client = bili_dm_client
        self._clock = clock or time.monotonic

        self._run_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_run_mono: float = 0.0
        self._last_status: str = "idle"
        self._interest_cursor: int = 0

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._background_loop(), name="video_watch_proactive")
        logger.info(
            "Started video proactive browse loop (interval=%dm ±%dm, platforms=%s, qq=%s, douyin=%s, bili=%s, dry_run=%s)",
            self.proactive_config.interval_minutes,
            self.proactive_config.jitter_minutes,
            self.proactive_config.browse_platforms,
            self.proactive_config.qq_share_mode,
            self.proactive_config.douyin_share_mode,
            self.proactive_config.bilibili_share_mode,
            self.proactive_config.dry_run,
        )

    async def stop(self) -> None:
        self._stop_event.set()
        task = self._task
        self._task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Proactive browse task exited with error on stop: %s", exc)

    def _compute_next_delay_seconds(self) -> float:
        base_m = float(self.proactive_config.interval_minutes)
        jitter_m = float(self.proactive_config.jitter_minutes)
        effective_m = base_m + (random.uniform(-jitter_m, jitter_m) if jitter_m > 0 else 0.0)
        return max(60.0, effective_m * 60.0)

    async def _background_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                delay = self._compute_next_delay_seconds()
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    break
                except asyncio.TimeoutError:
                    pass
                if self._stop_event.is_set():
                    break
                try:
                    result = await self.run_once(respect_min_gap=True)
                    logger.info(
                        "Scheduled video browse finished: status=%s discovered=%d triaged=%d",
                        result.status,
                        result.candidates_discovered,
                        result.candidates_after_triage,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Scheduled video proactive browse cycle failed unexpectedly")
        except asyncio.CancelledError:
            raise

    async def _browser_circuit_status(self) -> tuple[bool, str]:
        for key in (CIRCUIT_BROWSER_CAPTCHA, CIRCUIT_BROWSER_LOGIN_WALL):
            is_open, reason, remaining = await self.store.is_circuit_open(key)
            if is_open:
                return True, f"{key}冷却中（剩余 {int(remaining // 60)} 分钟：{reason}）"
        return False, ""

    async def _bili_circuit_status(self) -> tuple[bool, str]:
        for key in (CIRCUIT_BILI_RATE_LIMIT, CIRCUIT_BILI_AUTH_EXPIRED):
            is_open, reason, remaining = await self.store.is_circuit_open(key)
            if is_open:
                return True, f"{key}冷却中（剩余 {int(remaining // 60)} 分钟：{reason}）"
        return False, ""

    def _resolve_douyin_friend_name(self) -> str:
        if self.proactive_config.douyin_target_friend_name:
            return self.proactive_config.douyin_target_friend_name
        if self.watch_config.dm_share_friend_name:
            return self.watch_config.dm_share_friend_name
        if self.watch_config.dm_watched_conversations:
            return self.watch_config.dm_watched_conversations[0]
        return ""

    def _resolve_bili_target_uid(self) -> str:
        if self.proactive_config.bilibili_target_uid:
            return self.proactive_config.bilibili_target_uid
        if self.watch_config.bili_share_target_uid:
            return self.watch_config.bili_share_target_uid
        if self.watch_config.bili_watched_uids:
            return self.watch_config.bili_watched_uids[0]
        return ""

    async def deliver_cross_channel_share(
        self,
        digest: VideoDigest,
        *,
        media: VideoMedia | None = None,
        reason: str = "",
        channel_override: ChannelOverride = "all",
        administrator_test: bool = False,
    ) -> ShareOutcome:
        """Execute 3-channel (QQ × Douyin DM × Bilibili DM) share routing from one cached VideoDigest."""
        eff_channel = (channel_override or "all").strip().lower()
        if eff_channel not in ("all", "qq", "douyin", "bilibili"):
            eff_channel = "all"

        want_douyin = eff_channel in ("all", "douyin") and self.proactive_config.douyin_share_mode != "off"
        want_bili = eff_channel in ("all", "bilibili") and self.proactive_config.bilibili_share_mode != "off"
        want_qq = eff_channel in ("all", "qq") and self.proactive_config.qq_share_mode != "off"

        if not want_douyin and not want_bili and not want_qq:
            return ShareOutcome(
                accepted=False,
                channel="none",
                reason="all_share_channels_off",
            )

        canonical_url = _digest_canonical_url(digest)
        digest_plat = _digest_platform(digest)
        digest_mid = _digest_media_id(digest)

        combined_outcomes: list[ShareTargetOutcome] = []
        total_delivered = 0
        total_skipped = 0
        total_failed = 0
        active_channels: list[str] = []

        # ------------------------------------------------------------------
        # Step 1: Douyin DM Channel
        # ------------------------------------------------------------------
        douyin_card_sent = False
        if want_douyin:
            active_channels.append("douyin")
            dy_mode = self.proactive_config.douyin_share_mode
            friend_name = self._resolve_douyin_friend_name()
            douyin_targets_override = (
                [self.proactive_config.douyin_target_user_id]
                if self.proactive_config.douyin_target_user_id
                else None
            )

            if dy_mode in ("card_only", "card_and_message"):
                card_ok = False
                fallback_recommended = True
                browser_blocked, block_note = await self._browser_circuit_status()

                if browser_blocked:
                    fallback_recommended = False
                    total_skipped += 1
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin_friend",
                            channel="douyin_card",
                            accepted=False,
                            skipped=True,
                            reason=f"circuit_open:{block_note}",
                        )
                    )
                elif digest_plat != "douyin":
                    # Native Douyin hover-share only applies to Douyin aweme_id; cleanly fall back to link
                    fallback_recommended = True
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin_friend",
                            channel="douyin_card",
                            accepted=False,
                            skipped=True,
                            reason="cross_platform_native_card_unsupported",
                        )
                    )
                    total_skipped += 1
                elif self.dm_client is None or not friend_name:
                    total_failed += 1
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin_friend",
                            channel="douyin_card",
                            accepted=False,
                            reason="dm_client_or_friend_unconfigured",
                        )
                    )
                else:
                    try:
                        card_res = await self.dm_client.share_video_card(digest_mid, friend_name)
                        card_ok = bool(card_res.ok)
                        fallback_recommended = bool(card_res.fallback_recommended)
                        if card_ok:
                            douyin_card_sent = True
                            total_delivered += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_card",
                                    accepted=True,
                                    reason="native_card_sent",
                                )
                            )
                        else:
                            total_failed += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_card",
                                    accepted=False,
                                    reason=str(card_res.error or "card_share_failed"),
                                )
                            )
                    except CaptchaError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BROWSER_CAPTCHA,
                            str(exc),
                            cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                        )
                        fallback_recommended = False
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=f"captcha_tripped:{exc}",
                            )
                        )
                    except LoginWallError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BROWSER_LOGIN_WALL,
                            str(exc),
                            cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                        )
                        fallback_recommended = False
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=f"login_wall:{exc}",
                            )
                        )
                    except Exception as exc:
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=f"card_exception:{type(exc).__name__}",
                            )
                        )

                if (
                    dy_mode == "card_only"
                    and not card_ok
                    and fallback_recommended
                    and self.proactive_config.douyin_card_fallback_to_link
                    and self.dm_client is not None
                    and friend_name
                ):
                    try:
                        title_prefix = (digest.title_or_desc or "").strip()[:80]
                        link_msg = f"{title_prefix}\n{canonical_url}".strip()
                        sent_link = await self.dm_client.send_text(friend_name, link_msg)
                        if sent_link:
                            total_delivered += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_link_fallback",
                                    accepted=True,
                                    reason="card_fallback_link_sent",
                                )
                            )
                    except Exception as exc:
                        logger.warning("Douyin card_only link fallback failed: %s", exc)

            if dy_mode in ("message_only", "card_and_message"):
                include_dy_url = True if dy_mode == "message_only" else (
                    not douyin_card_sent and self.proactive_config.douyin_card_fallback_to_link
                )
                dy_note = (
                    "我刚在抖音把这条视频卡片分享给了对方"
                    if (dy_mode == "card_and_message" and douyin_card_sent)
                    else ""
                )
                dy_msg_out = await self.bridge.submit_proactive_share(
                    digest,
                    reason=reason,
                    target_user_ids_override=douyin_targets_override,
                    platform_filter="douyin",
                    include_url=include_dy_url,
                    extra_context_note=dy_note,
                    administrator_test=administrator_test,
                )
                total_delivered += dy_msg_out.delivered_count
                total_skipped += dy_msg_out.skipped_count
                total_failed += dy_msg_out.failed_count
                if dy_msg_out.outcomes:
                    for item in dy_msg_out.outcomes:
                        item.channel = f"douyin:{item.channel}"
                        combined_outcomes.append(item)
                else:
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin",
                            channel=f"douyin:{dy_msg_out.channel}",
                            accepted=dy_msg_out.accepted,
                            skipped=not dy_msg_out.accepted and dy_msg_out.failed_count == 0,
                            reason=dy_msg_out.reason,
                        )
                    )

        # ------------------------------------------------------------------
        # Step 2: Bilibili DM Channel (pure HTTP native `msg_type=7` card!)
        # ------------------------------------------------------------------
        bili_card_sent = False
        if want_bili:
            active_channels.append("bilibili")
            bi_mode = self.proactive_config.bilibili_share_mode
            bili_uid = self._resolve_bili_target_uid()
            bili_targets_override = [bili_uid] if bili_uid else None

            if bi_mode in ("card_only", "card_and_message"):
                card_ok = False
                fallback_recommended = True
                bili_blocked, bili_block_note = await self._bili_circuit_status()

                if bili_blocked:
                    fallback_recommended = False
                    total_skipped += 1
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(bili_uid) or "bili_friend",
                            channel="bilibili_card",
                            accepted=False,
                            skipped=True,
                            reason=f"circuit_open:{bili_block_note}",
                        )
                    )
                elif self.bili_dm_client is None or not bili_uid:
                    total_failed += 1
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(bili_uid) or "bili_friend",
                            channel="bilibili_card",
                            accepted=False,
                            reason="bili_dm_client_or_uid_unconfigured",
                        )
                    )
                elif digest_plat != "bilibili":
                    fallback_recommended = True
                    total_skipped += 1
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(bili_uid),
                            channel="bilibili_card",
                            accepted=False,
                            skipped=True,
                            reason="cross_platform_native_card_unsupported",
                        )
                    )
                else:
                    try:
                        target_media = media if (media is not None and media.platform == "bilibili") else digest_mid
                        card_res = await self.bili_dm_client.share_video_card(
                            bili_uid,
                            target_media,
                            title=digest.title_or_desc,
                            author=digest.author_name,
                        )
                        card_ok = bool(card_res.ok)
                        fallback_recommended = bool(card_res.fallback_recommended)
                        if card_ok:
                            bili_card_sent = True
                            total_delivered += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(bili_uid),
                                    channel="bilibili_card",
                                    accepted=True,
                                    reason="native_bili_card_sent",
                                )
                            )
                        else:
                            total_failed += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(bili_uid),
                                    channel="bilibili_card",
                                    accepted=False,
                                    reason=str(card_res.error or "bili_card_share_failed"),
                                )
                            )
                    except RateLimitError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BILI_RATE_LIMIT,
                            str(exc),
                            cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                        )
                        fallback_recommended = False
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(bili_uid),
                                channel="bilibili_card",
                                accepted=False,
                                reason=f"bili_rate_limited:{exc}",
                            )
                        )
                    except AuthExpiredError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BILI_AUTH_EXPIRED,
                            str(exc),
                            cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                        )
                        fallback_recommended = False
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(bili_uid),
                                channel="bilibili_card",
                                accepted=False,
                                reason=f"bili_auth_expired:{exc}",
                            )
                        )
                    except Exception as exc:
                        total_failed += 1
                        combined_outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(bili_uid),
                                channel="bilibili_card",
                                accepted=False,
                                reason=f"bili_card_exception:{type(exc).__name__}",
                            )
                        )

                if (
                    bi_mode == "card_only"
                    and not card_ok
                    and fallback_recommended
                    and self.proactive_config.bilibili_card_fallback_to_link
                    and self.bili_dm_client is not None
                    and bili_uid
                ):
                    try:
                        title_prefix = (digest.title_or_desc or "").strip()[:80]
                        link_msg = f"{title_prefix}\n{canonical_url}".strip()
                        keys = await self.bili_dm_client.send_text(bili_uid, link_msg)
                        if keys:
                            total_delivered += 1
                            combined_outcomes.append(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(bili_uid),
                                    channel="bilibili_link_fallback",
                                    accepted=True,
                                    reason="card_fallback_link_sent",
                                )
                            )
                    except Exception as exc:
                        logger.warning("Bilibili card_only link fallback failed: %s", exc)

            if bi_mode in ("message_only", "card_and_message"):
                include_bi_url = True if bi_mode == "message_only" else (
                    not bili_card_sent and self.proactive_config.bilibili_card_fallback_to_link
                )
                bi_note = (
                    "我刚在B站私信里把这条视频卡片分享给了对方"
                    if (bi_mode == "card_and_message" and bili_card_sent)
                    else ""
                )
                bi_msg_out = await self.bridge.submit_proactive_share(
                    digest,
                    reason=reason,
                    target_user_ids_override=bili_targets_override,
                    platform_filter="bilibili",
                    include_url=include_bi_url,
                    extra_context_note=bi_note,
                    administrator_test=administrator_test,
                )
                total_delivered += bi_msg_out.delivered_count
                total_skipped += bi_msg_out.skipped_count
                total_failed += bi_msg_out.failed_count
                if bi_msg_out.outcomes:
                    for item in bi_msg_out.outcomes:
                        item.channel = f"bilibili:{item.channel}"
                        combined_outcomes.append(item)
                else:
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(bili_uid) or "bilibili",
                            channel=f"bilibili:{bi_msg_out.channel}",
                            accepted=bi_msg_out.accepted,
                            skipped=not bi_msg_out.accepted and bi_msg_out.failed_count == 0,
                            reason=bi_msg_out.reason,
                        )
                    )

        # ------------------------------------------------------------------
        # Step 3: QQ Channel (media download always cleaned up in finally!)
        # ------------------------------------------------------------------
        if want_qq:
            active_channels.append("qq")
            qq_mode = self.proactive_config.qq_share_mode
            qq_media_sent = False

            if qq_mode in ("video_only", "video_and_message"):
                qq_media_out = await self._send_qq_media_with_cleanup(digest=digest, media=media)
                qq_media_sent = qq_media_out.accepted
                total_delivered += qq_media_out.delivered_count
                total_skipped += qq_media_out.skipped_count
                total_failed += qq_media_out.failed_count
                if qq_media_out.outcomes:
                    combined_outcomes.extend(qq_media_out.outcomes)
                else:
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted="qq",
                            channel="qq_media",
                            accepted=False,
                            reason=qq_media_out.reason,
                        )
                    )

            if qq_mode in ("message_only", "video_and_message"):
                context_bits: list[str] = []
                plat_cn = _platform_cn_name(digest_plat)
                if qq_mode == "video_and_message" and qq_media_sent:
                    context_bits.append(f"我刚把这条{plat_cn}视频直接发到了QQ聊天里")
                if douyin_card_sent and self.proactive_config.cross_channel_context_hint:
                    context_bits.append("我刚在抖音私信里把这条视频卡片分享给了对方")
                if bili_card_sent and self.proactive_config.cross_channel_context_hint:
                    context_bits.append("我刚在B站私信里把这条视频卡片分享给了对方")
                qq_note = "；".join(context_bits)

                qq_msg_out = await self.bridge.submit_proactive_share(
                    digest,
                    reason=reason,
                    platform_filter="aiocqhttp",
                    include_url=self.proactive_config.qq_message_include_url,
                    extra_context_note=qq_note,
                    administrator_test=administrator_test,
                )
                total_delivered += qq_msg_out.delivered_count
                total_skipped += qq_msg_out.skipped_count
                total_failed += qq_msg_out.failed_count
                if qq_msg_out.outcomes:
                    for item in qq_msg_out.outcomes:
                        item.channel = f"qq:{item.channel}"
                        combined_outcomes.append(item)
                else:
                    combined_outcomes.append(
                        ShareTargetOutcome(
                            target_redacted="qq",
                            channel=f"qq:{qq_msg_out.channel}",
                            accepted=qq_msg_out.accepted,
                            skipped=not qq_msg_out.accepted and qq_msg_out.failed_count == 0,
                            reason=qq_msg_out.reason,
                        )
                    )

        channel_label = "+".join(active_channels) if active_channels else "none"
        if total_delivered > 0:
            overall_reason = "ok"
        elif total_skipped > 0 and total_failed == 0:
            overall_reason = (
                combined_outcomes[0].reason if len(combined_outcomes) == 1 else "all_targets_skipped"
            )
        else:
            overall_reason = (
                combined_outcomes[0].reason if len(combined_outcomes) == 1 else "delivery_failed"
            )

        return ShareOutcome(
            accepted=total_delivered > 0,
            channel=channel_label,
            reason=overall_reason,
            delivered_count=total_delivered,
            skipped_count=total_skipped,
            failed_count=total_failed,
            outcomes=combined_outcomes,
        )

    async def _send_qq_media_with_cleanup(
        self,
        *,
        digest: VideoDigest,
        media: VideoMedia | None,
    ) -> ShareOutcome:
        """Download Douyin or Bilibili video/note/cover into an auto-cleaned workdir and send to QQ."""
        max_mb = max(1, int(self.proactive_config.qq_video_max_mb))
        max_bytes = max_mb * 1_000_000
        digest_plat = _digest_platform(digest)
        digest_mid = _digest_media_id(digest)
        provider: Any = self.bili_http_client if digest_plat == "bilibili" else self.http_transport

        async with async_media_workdir(self.watch_config.temp_dir or None) as workdir:
            resolved_media = media
            if resolved_media is None and provider is not None and hasattr(provider, "fetch_media"):
                try:
                    if digest_plat == "bilibili":
                        resolved_media = await provider.fetch_media(
                            digest_mid,
                            include_comments=False,
                            include_subtitles=False,
                            include_danmaku=False,
                        )
                    else:
                        resolved_media = await provider.fetch_media(
                            digest_mid,
                            include_comments=False,
                            comment_count=0,
                        )
                except Exception as exc:
                    logger.warning("QQ media metadata refetch failed for %s: %s", digest_mid, exc)
                    resolved_media = None

            video_path: Path | None = None
            note_paths: list[Path] | None = None
            cover_path: Path | None = None

            if resolved_media is not None and provider is not None:
                if resolved_media.media_type == "note" and hasattr(provider, "download_note_images"):
                    try:
                        note_paths = await provider.download_note_images(
                            resolved_media,
                            workdir / "qq_note",
                            max_images=min(6, self.watch_config.max_note_images),
                        )
                    except Exception as exc:
                        logger.warning("QQ note image download failed for %s: %s", digest_mid, exc)
                elif hasattr(provider, "download_video"):
                    try:
                        video_path = await provider.download_video(
                            resolved_media,
                            workdir / f"qq_{digest_plat}_{digest_mid}.mp4",
                            max_bytes=max_bytes,
                            prefer_lowbr=self.watch_config.prefer_lowbr,
                        )
                    except MediaTooLargeError as exc:
                        logger.info(
                            "Video %s exceeds QQ max_mb=%dMB (%s); degrading to cover+link.",
                            digest_mid,
                            max_mb,
                            exc,
                        )
                    except Exception as exc:
                        logger.warning("QQ video download failed for %s: %s", digest_mid, exc)

                if video_path is None and not note_paths and resolved_media.cover_url:
                    cover_dst = workdir / f"qq_cover_{digest_plat}_{digest_mid}.jpg"
                    try:
                        if digest_plat == "bilibili" and hasattr(provider, "_stream_cdn_file"):
                            await provider._stream_cdn_file([resolved_media.cover_url], cover_dst, max_bytes=4_000_000)
                            cover_path = cover_dst
                        elif hasattr(provider, "_stream_download_file"):
                            cover_path = await provider._stream_download_file(
                                resolved_media.cover_url,
                                cover_dst,
                                max_bytes=4_000_000,
                                min_bytes=256,
                            )
                    except Exception:
                        cover_path = None

            return await self.bridge.send_qq_video_media(
                digest,
                media_file_path=video_path,
                note_image_paths=note_paths,
                cover_image_path=cover_path,
                max_mb=max_mb,
            )

    async def _discover_candidates(
        self,
        *,
        keyword: str,
        limit: int,
    ) -> tuple[list[BrowseCandidate], list[HotTopic], list[str]]:
        candidates: list[BrowseCandidate] = []
        hot_topics: list[HotTopic] = []
        notes: list[str] = []

        enabled_platforms = set(self.proactive_config.browse_platforms or ("douyin", "bilibili"))
        want_dy = "douyin" in enabled_platforms
        want_bi = "bilibili" in enabled_platforms and self.bili_http_client is not None

        browser_blocked, block_note = await self._browser_circuit_status()
        if want_dy and browser_blocked:
            notes.append(block_note)

        bili_blocked, bili_note = await self._bili_circuit_status()
        if want_bi and bili_blocked:
            notes.append(bili_note)
            want_bi = False

        can_browser = (
            want_dy
            and self.browser_transport is not None
            and self.watch_config.browser_enabled
            and not browser_blocked
        )

        async def _safe_douyin_search(kw: str, n: int) -> list[BrowseCandidate]:
            nonlocal browser_blocked, can_browser
            if not can_browser or self.browser_transport is None:
                return []
            try:
                return await self.browser_transport.search_videos(kw, limit=n)
            except CaptchaError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_CAPTCHA,
                    str(exc),
                    cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"抖音触发验证码熔断，已暂停浏览器采集（{exc}）")
                return []
            except LoginWallError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_LOGIN_WALL,
                    str(exc),
                    cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"抖音触发登录墙熔断，已暂停浏览器采集（{exc}）")
                return []
            except (BrowserUnavailableError, VideoTransportError) as exc:
                notes.append(f"抖音搜索不可用：{exc}")
                return []

        async def _safe_bili_search(kw: str, n: int) -> list[BrowseCandidate]:
            nonlocal want_bi
            if not want_bi or self.bili_http_client is None:
                return []
            try:
                return await self.bili_http_client.search_videos(kw, limit=n)
            except RateLimitError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BILI_RATE_LIMIT,
                    str(exc),
                    cooldown_seconds=min(1800, self.proactive_config.captcha_cooldown_s),
                )
                want_bi = False
                notes.append(f"B站触发风控冷却（{exc}）")
                return []
            except Exception as exc:
                notes.append(f"B站搜索不可用：{exc}")
                return []

        if keyword.strip():
            kw = keyword.strip()
            if want_bi:
                candidates.extend(await _safe_bili_search(kw, limit))
            if can_browser:
                candidates.extend(await _safe_douyin_search(kw, limit))
            return candidates, hot_topics, notes

        sources = list(self.proactive_config.browse_sources)

        if "hot_search" in sources:
            if want_dy:
                try:
                    hot_topics.extend(await self.http_transport.fetch_hot_search(limit=10))
                except Exception as exc:
                    notes.append(f"抖音热榜拉取失败：{exc}")
            if want_bi and self.bili_http_client is not None:
                try:
                    hot_topics.extend(await self.bili_http_client.fetch_hot_search(limit=10))
                except Exception as exc:
                    notes.append(f"B站热搜拉取失败：{exc}")

        if "popular" in sources and want_bi and self.bili_http_client is not None:
            try:
                candidates.extend(await self.bili_http_client.fetch_popular(limit=limit))
            except RateLimitError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BILI_RATE_LIMIT,
                    str(exc),
                    cooldown_seconds=min(1800, self.proactive_config.captcha_cooldown_s),
                )
                want_bi = False
                notes.append(f"B站热门榜触发风控冷却（{exc}）")
            except Exception as exc:
                notes.append(f"B站热门榜拉取失败：{exc}")

        if "feed" in sources and can_browser and self.browser_transport is not None:
            try:
                candidates.extend(await self.browser_transport.browse_feed(limit=limit))
            except CaptchaError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_CAPTCHA,
                    str(exc),
                    cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"抖音推荐流触发验证码熔断（{exc}）")
            except LoginWallError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_LOGIN_WALL,
                    str(exc),
                    cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"抖音推荐流触发登录墙熔断（{exc}）")
            except (BrowserUnavailableError, VideoTransportError) as exc:
                notes.append(f"抖音推荐流不可用：{exc}")

        if "interest_search" in sources and self.proactive_config.interests:
            kw = self.proactive_config.interests[
                self._interest_cursor % len(self.proactive_config.interests)
            ]
            self._interest_cursor += 1
            if want_bi:
                candidates.extend(await _safe_bili_search(kw, limit))
            if can_browser:
                candidates.extend(await _safe_douyin_search(kw, limit))
        elif not candidates and hot_topics:
            top_word = hot_topics[0].word
            if top_word:
                if want_bi:
                    candidates.extend(await _safe_bili_search(top_word, limit))
                if can_browser:
                    candidates.extend(await _safe_douyin_search(top_word, limit))

        return candidates, hot_topics, notes

    async def run_once(
        self,
        *,
        keyword: str = "",
        dry_run: bool | None = None,
        respect_min_gap: bool = False,
        channel_override: ChannelOverride = "all",
    ) -> BrowseRunResult:
        """Execute a single browse -> Stage 0 triage -> watch -> 3-channel share cycle."""
        eff_dry_run = self.proactive_config.dry_run if dry_run is None else bool(dry_run)

        async with self._run_lock:
            now_mono = self._clock()
            if respect_min_gap and self._last_run_mono > 0:
                gap = now_mono - self._last_run_mono
                if gap < self.proactive_config.min_gap_seconds:
                    self._last_status = "min_gap_throttled"
                    return BrowseRunResult(
                        status="min_gap_throttled",
                        keyword=keyword,
                        dry_run=eff_dry_run,
                        notes=[f"距离上次刷片不足 {self.proactive_config.min_gap_seconds} 秒"],
                    )
            self._last_run_mono = now_mono

            usage = await self.store.get_daily_usage()
            if usage["watches"] >= self.proactive_config.daily_watch_limit:
                self._last_status = "watch_cap_reached"
                return BrowseRunResult(
                    status="watch_cap_reached",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    notes=[
                        f"今日观看次数已达上限（{usage['watches']}/{self.proactive_config.daily_watch_limit}）"
                    ],
                )

            raw_candidates, hot_topics, notes = await self._discover_candidates(
                keyword=keyword,
                limit=self.proactive_config.max_candidates_per_run,
            )

            seen_keys: set[str] = set()
            triaged: list[tuple[float, str, BrowseCandidate]] = []
            for cand in raw_candidates:
                mkey = cand.media_key
                if not cand.media_id or mkey in seen_keys:
                    continue
                seen_keys.add(mkey)

                chash = make_content_hash(cand.author_name, cand.title or cand.desc)
                is_dup, _dup_reason = await self.store.is_duplicate(
                    mkey,
                    content_hash=chash,
                )
                if is_dup:
                    continue

                ok, score, score_reason = score_browse_candidate(
                    cand,
                    interests=self.proactive_config.interests,
                    max_duration_s=self.watch_config.max_video_duration_s,
                )
                if not ok:
                    await self.store.mark_skipped(
                        mkey,
                        platform=cand.platform,
                        reason=score_reason,
                        media_type=cand.media_type,
                        source_channel=cand.source_channel,
                        content_hash=chash,
                        desc=cand.title or cand.desc,
                    )
                    continue

                cand.triage_score = score
                triaged.append((score, score_reason, cand))

            triaged.sort(key=lambda item: item[0], reverse=True)

            if not triaged:
                self._last_status = "no_new_candidates"
                return BrowseRunResult(
                    status="no_new_candidates",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    hot_topics=hot_topics,
                    candidates_discovered=len(raw_candidates),
                    candidates_after_triage=0,
                    notes=notes or ["暂无新的未看过候选作品"],
                )

            best_score, best_reason, best = triaged[0]
            await self.store.record_discovered(
                best.media_key,
                platform=best.platform,
                media_type=best.media_type,
                source_channel=best.source_channel,
                content_hash=make_content_hash(best.author_name, best.title or best.desc),
                author_name=best.author_name,
                title=best.title,
                desc=best.desc,
                share_url=best.share_url,
            )

            try:
                if best.media is not None:
                    watch_res = await self.watch_service.watch_media(
                        best.media,
                        source_channel=f"proactive_{best.platform}",
                        collect_thumbs=False,
                    )
                else:
                    target_ref = best.share_url or best.media_id
                    watch_res = await self.watch_service.watch_ref(
                        target_ref,
                        source_channel=f"proactive_{best.platform}",
                        collect_thumbs=False,
                    )
            except Exception as exc:
                await self.store.mark_failed(
                    best.media_key,
                    platform=best.platform,
                    error=str(exc),
                    media_type=best.media_type,
                    source_channel=best.source_channel,
                )
                self._last_status = "watch_failed"
                notes.append(f"观看候选 {best.media_key} 失败：{exc}")
                return BrowseRunResult(
                    status="watch_failed",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    hot_topics=hot_topics,
                    candidates_discovered=len(raw_candidates),
                    candidates_after_triage=len(triaged),
                    selected_candidate=best,
                    notes=notes,
                )

            if eff_dry_run:
                self._last_status = "watched_dry_run"
                return BrowseRunResult(
                    status="watched_dry_run",
                    keyword=keyword,
                    dry_run=True,
                    hot_topics=hot_topics,
                    candidates_discovered=len(raw_candidates),
                    candidates_after_triage=len(triaged),
                    selected_candidate=best,
                    digest=watch_res.digest,
                    notes=notes,
                )

            usage_after = await self.store.get_daily_usage()
            if (
                self.proactive_config.daily_share_limit <= 0
                or usage_after["shares"] >= self.proactive_config.daily_share_limit
            ):
                self._last_status = "watched_share_capped"
                notes.append(
                    f"今日分享次数已达上限（{usage_after['shares']}/{self.proactive_config.daily_share_limit}），仅完成观看"
                )
                return BrowseRunResult(
                    status="watched_share_capped",
                    keyword=keyword,
                    dry_run=False,
                    hot_topics=hot_topics,
                    candidates_discovered=len(raw_candidates),
                    candidates_after_triage=len(triaged),
                    selected_candidate=best,
                    digest=watch_res.digest,
                    notes=notes,
                )

            share_reason = f"初筛评分 {best_score}（{best_reason}）"
            share_out = await self.deliver_cross_channel_share(
                watch_res.digest,
                media=watch_res.media,
                reason=share_reason,
                channel_override=channel_override,
            )

            if share_out.accepted:
                await self.store.mark_shared(
                    best.media_key,
                    platform=best.platform,
                    digest=watch_res.digest,
                    content_hash=make_content_hash(
                        watch_res.digest.author_name,
                        watch_res.digest.title_or_desc,
                    ),
                )
                await self.store.increment_usage(shares=1)
                self._last_status = "shared"
            else:
                self._last_status = f"share_{share_out.reason}"

            return BrowseRunResult(
                status=self._last_status,
                keyword=keyword,
                dry_run=False,
                hot_topics=hot_topics,
                candidates_discovered=len(raw_candidates),
                candidates_after_triage=len(triaged),
                selected_candidate=best,
                digest=watch_res.digest,
                share_outcome=share_out,
                notes=notes,
            )

    async def share_url_or_keyword(
        self,
        target: str,
        *,
        channel_override: ChannelOverride = "all",
        administrator_test: bool = False,
    ) -> BrowseRunResult:
        """Manual `/video share <url|bvid|id|keyword> [all|qq|douyin|bilibili]` entry point."""
        cleaned = (target or "").strip()
        if not cleaned:
            return BrowseRunResult(status="invalid_target", notes=["请提供抖音/B站链接、BV号、作品ID或关键词"])

        is_direct = (
            is_valid_aweme_id(cleaned)
            or is_valid_bvid(cleaned)
            or is_valid_avid(cleaned)
            or bool(extract_media_refs_from_text(cleaned))
        )
        if not is_direct:
            return await self.run_once(
                keyword=cleaned,
                dry_run=False,
                respect_min_gap=False,
                channel_override=channel_override,
            )

        watch_res = await self.watch_service.watch_ref(
            cleaned,
            source_channel="manual_share",
            collect_thumbs=False,
        )
        share_out = await self.deliver_cross_channel_share(
            watch_res.digest,
            media=watch_res.media,
            reason="手动测试分享",
            channel_override=channel_override,
            administrator_test=administrator_test,
        )
        if share_out.accepted:
            await self.store.mark_shared(
                watch_res.digest.media_key,
                platform=watch_res.digest.platform,
                digest=watch_res.digest,
            )
            await self.store.increment_usage(shares=1)

        return BrowseRunResult(
            status="shared" if share_out.accepted else f"share_{share_out.reason}",
            dry_run=False,
            candidates_discovered=1,
            candidates_after_triage=1,
            digest=watch_res.digest,
            share_outcome=share_out,
        )

    def status(self) -> dict[str, Any]:
        return {
            "auto_browse_enabled": self.proactive_config.auto_browse_enabled,
            "loop_running": self.is_running,
            "interval_minutes": self.proactive_config.interval_minutes,
            "jitter_minutes": self.proactive_config.jitter_minutes,
            "browse_platforms": list(self.proactive_config.browse_platforms),
            "browse_sources": list(self.proactive_config.browse_sources),
            "daily_watch_limit": self.proactive_config.daily_watch_limit,
            "daily_share_limit": self.proactive_config.daily_share_limit,
            "dry_run": self.proactive_config.dry_run,
            "qq_share_mode": self.proactive_config.qq_share_mode,
            "qq_video_max_mb": self.proactive_config.qq_video_max_mb,
            "qq_message_include_url": self.proactive_config.qq_message_include_url,
            "douyin_share_mode": self.proactive_config.douyin_share_mode,
            "douyin_card_fallback_to_link": self.proactive_config.douyin_card_fallback_to_link,
            "bilibili_share_mode": self.proactive_config.bilibili_share_mode,
            "bilibili_card_fallback_to_link": self.proactive_config.bilibili_card_fallback_to_link,
            "cross_channel_context_hint": self.proactive_config.cross_channel_context_hint,
            "last_status": self._last_status,
        }
