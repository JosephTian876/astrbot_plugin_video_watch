"""v1.2.0 tests for models, WatchStore (watchlist/taste/relevance/cache guard), reactive, bridge Promotion Gate & RoleBrowseGate."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import types
from typing import Any

import pytest

from video_watch.companion.bridge import (
    CompanionBridge,
    CompanionBridgeConfig,
    should_promote_to_companion_life,
)
from video_watch.companion.reactive import (
    SELF_HEADER,
    SHARE_HEADER,
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
    build_reactive_failure_block,
    build_reactive_override_block,
    build_recent_browse_hint,
)
from video_watch.companion.role_gate import (
    RoleBrowseGate,
    RoleGateConfig,
    build_role_gate_prompts,
)
from video_watch.models import (
    BrowseCandidate,
    MediaRef,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    WatchConfig,
    WatchlistItem,
)
from video_watch.providers.base import NotFoundError, RateLimitError
from video_watch.store import WatchStore, compute_text_relevance
from tests.test_role_gate import (
    _FakeCompanionHarness,
    _FakeLLMContext,
    _install_fake_v2_modules,
)


def _make_digest(
    platform: str = "bilibili",
    media_id: str = "BV1xx411c7mD",
    *,
    title: str = "深夜日式豚骨拉面探店",
    summary: str = "探店一家开了二十年的老字号豚骨拉面馆，汤底浓厚叉烧软烂。",
    confidence: str = "high",
    self_score: float | None = 8.2,
    tname: str = "美食",
    up_mid: str = "u_creator_1",
    source_tag: str = "rcmd",
    cacheable: bool = True,
    is_pure_ad: bool = False,
    audio_status: str = "speech",
    impression: str = "画面烟火气很足，看完有点馋。",
    timeline: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (
        {"at": 15, "text": "老板从大骨锅里捞出熬了十小时的浓汤"},
        {"at": 72, "text": "厚切叉烧炙烤后铺满碗面"},
    ),
) -> VideoDigest:
    return VideoDigest(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        media_type="video",
        author_name="测试美食UP",
        title_or_desc=title,
        share_url=(
            f"https://www.bilibili.com/video/{media_id}"
            if platform == "bilibili"
            else f"https://www.douyin.com/video/{media_id}"
        ),
        duration_s=135.0,
        summary=summary,
        tags=["拉面", "探店"],
        confidence=confidence,  # type: ignore[arg-type]
        mode_used="native_video",
        timeline=tuple(timeline),
        audio_status=audio_status,
        impression=impression,
        self_score=self_score,
        tname=tname,
        up_mid=up_mid,
        source_tag=source_tag,
        cacheable=cacheable,
        is_pure_ad=is_pure_ad,
    )


# ---------------------------------------------------------------------------
# 1. Models v1.2.0 Round-Trip & Config Mapping
# ---------------------------------------------------------------------------


def test_models_v1_2_0_digest_watchlist_and_watch_config() -> None:
    d = _make_digest(
        self_score=11.5,  # should clamp to 10.0
        timeline=[
            {"at": 90, "text": "最后试吃一口面条"},
            {"at": 12, "text": "进店拍到后厨大锅"},
        ],
    )
    assert d.self_score == 10.0
    assert d.timeline == (
        {"at": 12, "text": "进店拍到后厨大锅"},
        {"at": 90, "text": "最后试吃一口面条"},
    )

    restored = VideoDigest.from_json(d.to_json())
    assert restored.timeline == d.timeline
    assert restored.audio_status == "speech"
    assert restored.impression == d.impression
    assert restored.self_score == 10.0
    assert restored.tname == "美食"
    assert restored.up_mid == "u_creator_1"
    assert restored.source_tag == "rcmd"
    assert restored.cacheable is True
    assert restored.is_pure_ad is False

    prompt_block = restored.to_prompt_block()
    assert "分区：美食" in prompt_block
    assert "[00:12] 进店拍到后厨大锅" in prompt_block
    assert "[01:30] 最后试吃一口面条" in prompt_block
    assert "观感印象：" in prompt_block
    for forbidden in ("严禁", "请勿", "切勿"):
        assert forbidden not in prompt_block

    # Metadata-only + inaudible renders calmly without imperative prohibitions
    meta_only = _make_digest(confidence="metadata_only", audio_status="inaudible")
    meta_block = meta_only.to_prompt_block()
    assert "未能听到音频" in meta_block
    assert "未实际看到画面" in meta_block
    assert "请勿" not in meta_block

    # BrowseCandidate carries tname and up_mid from VideoMedia
    media = VideoMedia(
        platform="bilibili",
        media_id="BV1cand12345",
        title="科普视频",
        tname="科技",
        author=VideoAuthor(uid="998877", nickname="科普君"),
    )
    cand = BrowseCandidate.from_media(media, source_channel="rcmd")
    assert cand.tname == "科技"
    assert cand.up_mid == "998877"
    assert cand.to_dict()["tname"] == "科技"
    assert cand.to_dict()["up_mid"] == "998877"

    # WatchConfig maps v1.2.0 flags including understanding.use_stt_fallback (#165)
    wcfg = WatchConfig.from_mapping(
        {
            "understanding": {
                "enable_ad_filter": False,
                "enable_scene_keyframes": False,
                "use_stt_fallback": False,
            },
            "proactive": {
                "enable_watch_heartbeat": True,
            },
        }
    )
    assert wcfg.enable_ad_filter is False
    assert wcfg.enable_scene_keyframes is False
    assert wcfg.use_stt_fallback is False
    assert wcfg.enable_watch_heartbeat is True

    # WatchlistItem round-trip
    item = WatchlistItem(
        id=7,
        platform="bilibili",
        media_key="bilibili:BV1wl1234567",
        target_ref="https://www.bilibili.com/video/BV1wl1234567",
        title_hint="手冲咖啡入门",
        note="晚上有空看",
        recommender="friend",
        state="pending",
    )
    item2 = WatchlistItem.from_dict(item.to_dict())
    assert item2.id == 7
    assert item2.media_key == "bilibili:BV1wl1234567"
    assert item2.note == "晚上有空看"


# ---------------------------------------------------------------------------
# 2. Store: Additive Migration, Cache Guard (save_digest), Refund
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_save_digest_refuses_non_cacheable_and_pure_ad_and_additive_migration(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v1_1.sqlite3"
    # Pre-seed an existing v1.1.0 DB without watchlist / watch_taste tables
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE videos (
            media_key TEXT PRIMARY KEY,
            platform TEXT NOT NULL DEFAULT 'douyin',
            media_id TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('discovered','watched','shared','skipped','failed')),
            media_type TEXT NOT NULL DEFAULT 'video',
            source_channel TEXT NOT NULL DEFAULT '',
            content_hash TEXT NOT NULL DEFAULT '',
            author_id TEXT NOT NULL DEFAULT '',
            author_name TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            desc TEXT NOT NULL DEFAULT '',
            share_url TEXT NOT NULL DEFAULT '',
            mode_used TEXT NOT NULL DEFAULT '',
            digest_json TEXT,
            last_error TEXT NOT NULL DEFAULT '',
            attempts INTEGER NOT NULL DEFAULT 0,
            next_retry_at REAL,
            shared_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE daily_usage (
            date TEXT PRIMARY KEY,
            watches INTEGER NOT NULL DEFAULT 0,
            shares INTEGER NOT NULL DEFAULT 0,
            tokens_est INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE circuit_breaker (
            key TEXT PRIMARY KEY,
            reason TEXT NOT NULL DEFAULT '',
            opened_at REAL NOT NULL,
            cooldown_until REAL NOT NULL
        );
        INSERT INTO daily_usage VALUES ('2026-06-15', 2, 1, 500);
        """
    )
    conn.commit()
    conn.close()

    store = WatchStore(db_path, date_fn=lambda: "2026-06-15")
    await store.initialize()
    try:
        # Existing daily_usage row preserved; refund_usage safely clamps >= 0
        assert (await store.get_daily_usage())["watches"] == 2
        after_refund = await store.refund_usage(watches=1)
        assert after_refund["watches"] == 1
        after_over_refund = await store.refund_usage(watches=10)
        assert after_over_refund["watches"] == 0

        # Non-cacheable digest is refused
        d_nocache = _make_digest(media_id="BV1nocache01", cacheable=False)
        assert await store.save_digest(d_nocache) is False
        assert await store.get_cached_digest(d_nocache.media_key) is None

        # Pure-ad digest is refused
        d_ad = _make_digest(media_id="BV1puread001", is_pure_ad=True)
        assert await store.save_digest(d_ad.media_key, d_ad) is False
        assert await store.get_cached_digest(d_ad.media_key) is None

        # Normal digest persists cleanly
        d_ok = _make_digest(media_id="BV1good00001", cacheable=True, is_pure_ad=False)
        assert await store.save_digest(d_ok) is True
        cached = await store.get_cached_digest(d_ok.media_key)
        assert cached is not None
        assert cached.media_id == "BV1good00001"
        assert cached.self_score == 8.2
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Store: Watchlist Dedupe, 20-Item Cap Eviction, 3-Day TTL & Transitions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_watchlist_dedupe_cap_eviction_ttl_and_state_transitions(
    tmp_path: Path,
) -> None:
    clock = [1_750_000_000.0]
    store = WatchStore(tmp_path / "wl.sqlite3", clock=lambda: clock[0])
    await store.initialize()
    try:
        # Add + dedupe by extracted BV media_key
        w1 = await store.add_watchlist_item(
            "https://www.bilibili.com/video/BV1dedup0001",
            note="初版备注",
            recommender="friend",
        )
        assert w1.platform == "bilibili"
        assert w1.media_key == "bilibili:BV1dedup0001"

        clock[0] += 60.0
        w1_dup = await store.add_watchlist_item(
            "BV1dedup0001",
            note="更新后的备注",
        )
        assert w1_dup.id == w1.id
        assert w1_dup.note == "更新后的备注"
        assert len(await store.list_watchlist("pending")) == 1

        # Fill past cap=20 -> oldest pending evicted so pending stays at 20
        for idx in range(2, 24):
            clock[0] += 10.0
            await store.add_watchlist_item(f"https://www.bilibili.com/video/BV1cap{idx:06d}")
        pending = await store.list_watchlist("pending")
        assert len(pending) == 20
        assert all(item.media_key != "bilibili:BV1dedup0001" for item in pending)
        assert pending[0].media_key == "bilibili:BV1cap000004"

        # Pop oldest pending, mark done, then delete next
        nxt = await store.pop_next_watchlist_item()
        assert nxt is not None
        assert nxt.media_key == "bilibili:BV1cap000004"
        assert await store.mark_watchlist_state(nxt.id, "done", reason="watched") is True
        nxt2 = await store.pop_next_watchlist_item()
        assert nxt2 is not None
        assert nxt2.media_key == "bilibili:BV1cap000005"
        assert await store.delete_watchlist_item(nxt2.id) is True

        # Advance clock past 3-day TTL -> all remaining pending expire
        clock[0] += 3 * 86_400 + 100.0
        expired_count = await store.expire_stale_watchlist()
        assert expired_count == 18
        assert await store.list_watchlist("pending") == []
        assert len(await store.list_watchlist("expired", include_expired=True)) == 18
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4. Store: Watch Taste Summary, Low-Score UP Skip Filter & 24h Counts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_watch_taste_summary_skipped_ups_and_24h_counts(tmp_path: Path) -> None:
    clock = [1_750_000_000.0]
    store = WatchStore(tmp_path / "taste.sqlite3", clock=lambda: clock[0])
    await store.initialize()
    try:
        # High-score zone ("动物圈")
        await store.record_watch_taste(
            "bilibili:BV1cat0000001",
            tname="动物圈",
            up_mid="up_cat",
            up_name="猫猫日记",
            title="橘猫伸懒腰",
            self_score=8.8,
            source_tag="rcmd",
        )
        await store.record_watch_taste(
            "bilibili:BV1cat0000002",
            tname="动物圈",
            up_mid="up_cat",
            up_name="猫猫日记",
            title="三花晒太阳",
            self_score=8.4,
            source_tag="popular",
        )

        # Low-score UP from self-browsed sources (3 videos avg 3.0 <= 4.0) -> MUST be skipped
        for i, src in enumerate(("rcmd", "zone:汽车", "search:新车"), start=1):
            await store.record_watch_taste(
                f"bilibili:BV1bad000000{i}",
                tname="汽车",
                up_mid="up_boring",
                up_name="水时长车评",
                title=f"水视频{i}",
                self_score=3.0,
                source_tag=src,
            )

        # Low-score UP ONLY from exempt sources (watchlist / reactive / frequent_up / manual) -> NEVER skipped!
        for i, src in enumerate(("watchlist", "reactive", "frequent_up", "manual"), start=1):
            await store.record_watch_taste(
                f"bilibili:BV1exm000000{i}",
                tname="科技",
                up_mid="up_exempt",
                up_name="好友常推UP",
                title=f"推荐视频{i}",
                self_score=2.5,
                source_tag=src,
            )

        summary = await store.get_recent_taste_summary(days=7)
        assert summary["total_count"] == 9
        assert "动物圈" in summary["liked"]
        assert "汽车" in summary["disliked"]
        assert "动物圈" in summary["summary_text"]
        assert "汽车" in summary["summary_text"]

        skipped = await store.get_skipped_ups(window_days=14, min_videos=3, max_avg=4.0, skip_days=30)
        assert "up_boring" in skipped
        assert skipped["up_boring"]["count"] == 3
        assert skipped["up_boring"]["avg_score"] == 3.0
        assert "up_exempt" not in skipped
        assert "up_cat" not in skipped

        counts_24h = await store.get_recent_up_counts(hours=24)
        assert counts_24h["up_cat"] == 2
        assert counts_24h["up_boring"] == 3

        # Advance 31 days -> skip expires and 24h counts clear
        clock[0] += 31 * 86_400
        assert await store.get_skipped_ups() == {}
        assert await store.get_recent_up_counts(hours=24) == {}
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 5. Store: Relevance-Gated Recall (CJK 2-gram + Word Overlap)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_query_relevant_watches_cjk_and_english_overlap(tmp_path: Path) -> None:
    clock = [1_750_000_000.0]
    store = WatchStore(tmp_path / "rel.sqlite3", clock=lambda: clock[0])
    await store.initialize()
    try:
        d_ramen = _make_digest(
            media_id="BV1ramen00001",
            title="深夜日式豚骨拉面探店",
            summary="熬了十小时的浓厚豚骨汤和炙烤叉烧。",
            tname="美食",
        )
        d_py = _make_digest(
            media_id="BV1python0001",
            title="Python asyncio 协程并发入门",
            summary="用 asyncio 写高并发爬虫和任务调度的实用技巧。",
            tname="科技",
        )
        d_reactive = _make_digest(
            media_id="BV1ramen00002",
            title="豚骨拉面做法教学",
            summary="在家自己熬豚骨拉面汤底。",
            tname="美食",
        )
        await store.mark_watched(d_ramen.media_key, d_ramen, source_channel="proactive_bilibili")
        await store.mark_watched(d_py.media_key, d_py, source_channel="rcmd")
        await store.mark_watched(d_reactive.media_key, d_reactive, source_channel="reactive")

        # 2 hours later
        clock[0] += 7200.0

        assert compute_text_relevance("晚上早点睡觉", "深夜日式豚骨拉面探店") < 0.28

        ramen_hits = await store.query_relevant_watches(
            "你最近看过日式豚骨拉面探店吗",
            hours=72,
            min_score=0.28,
            limit=2,
            min_age_seconds=1800.0,
        )
        assert len(ramen_hits) == 1
        assert ramen_hits[0]["media_key"] == d_ramen.media_key  # reactive excluded!

        py_hits = await store.query_relevant_watches(
            "聊聊 python asyncio 协程",
            hours=72,
            min_score=0.28,
            limit=2,
        )
        assert len(py_hits) == 1
        assert py_hits[0]["media_key"] == d_py.media_key

        unrelated = await store.query_relevant_watches(
            "明天天气好像要下雨，记得带伞",
            hours=72,
            min_score=0.28,
            limit=2,
        )
        assert unrelated == []
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 6. Reactive: De-Instructional Headers + Honest Failure Injection + Fresh/Relevant Split
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reactive_deinstructional_headers_and_honest_failure_injection(
    tmp_path: Path,
) -> None:
    d_ok = _make_digest(media_id="BV1clean00001")
    override = build_reactive_override_block([WatchResult(digest=d_ok)])
    assert override.startswith(SHARE_HEADER)
    assert "对方刚发来一个视频" in override
    assert "[00:15]" in override
    for forbidden in ("严禁", "请完全忽略", "请勿臆测", "勿主动"):
        assert forbidden not in override

    self_hint = build_recent_browse_hint(
        [
            {
                "media_key": d_ok.media_key,
                "platform": "bilibili",
                "state": "watched",
                "source_channel": "proactive_bilibili",
                "title": d_ok.title_or_desc,
                "summary": d_ok.summary,
                "updated_at": 1_750_000_000.0,
            }
        ],
        now_ts=1_750_000_600.0,
    )
    assert self_hint.startswith(SELF_HEADER)
    assert "不是对方发的" in self_hint
    for forbidden in ("勿主动", "不要", "严禁", "请勿"):
        assert forbidden not in self_hint

    # Honest failure injection when watching fails (RateLimit / NotFound / pure ad)
    store = WatchStore(tmp_path / "fail.sqlite3")
    await store.initialize()
    try:
        class _FailingBili:
            async def resolve_ref(self, ref: MediaRef) -> MediaRef:
                return ref

            async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
                if ref.media_id == "BV1ab411c7mD":
                    raise NotFoundError("video deleted 404")
                raise RateLimitError("HTTP 412 风控")

        svc = VideoWatchService(
            context=None,
            http_transport=None,  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_FailingBili(),  # type: ignore[arg-type]
            understand_engine=None,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(inject_recent_browse_memory=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        ev = types.SimpleNamespace(
            message_str="帮我看看 https://www.bilibili.com/video/BV1ab411c7mD",
            unified_msg_origin="default:FriendMessage:u_test_1",
            get_group_id=lambda: None,
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req = types.SimpleNamespace(extra_user_content_parts=[])
        res = await svc.handle_llm_request(ev, req)
        assert res == []
        assert len(req.extra_user_content_parts) == 1
        txt = (
            req.extra_user_content_parts[0]["text"]
            if isinstance(req.extra_user_content_parts[0], dict)
            else req.extra_user_content_parts[0].text
        )
        assert "对方刚发来了一条B站视频（是视频/卡片，不是图片），你这次点开没看成" in txt
        assert "已删除" in txt

        # Direct failure block helper check for pure-ad / timeout
        fb = build_reactive_failure_block(
            [
                (
                    MediaRef(
                        platform="douyin",
                        raw_url="https://www.douyin.com/video/7123456789012345678",
                        media_id="7123456789012345678",
                        title_hint="某推广视频",
                    ),
                    "内容主要是推广广告",
                )
            ]
        )
        assert "对方刚发来了一条抖音视频（是视频/卡片，不是图片），你这次点开没看成（内容主要是推广广告）。" in fb
        assert "某推广视频" in fb
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reactive_freshness_30m_vs_relevance_72h_split(tmp_path: Path) -> None:
    clock = [1_750_000_000.0]
    store = WatchStore(tmp_path / "split.sqlite3", clock=lambda: clock[0])
    await store.initialize()
    try:
        d_ramen = _make_digest(
            media_id="BV1split00001",
            title="深夜日式豚骨拉面探店",
            summary="浓厚豚骨拉面和叉烧。",
        )
        await store.mark_watched(d_ramen.media_key, d_ramen, source_channel="proactive_bilibili")

        svc = VideoWatchService(
            context=None,
            http_transport=None,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=None,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(
                inject_recent_browse_memory=True,
                recent_browse_fresh_minutes=30,
                recent_browse_memory_hours=72,
                recent_browse_min_relevance=0.28,
                recent_browse_memory_max_chars=300,
            ),
            thumb_cache_dir=tmp_path / "thumbs",
        )

        # 10 minutes later (<=30m fresh) -> surfaces directly even on unrelated message
        clock[0] += 600.0
        ev_unrelated = types.SimpleNamespace(
            message_str="你今天下午在忙什么呀",
            unified_msg_origin="default:FriendMessage:u_test_1",
            get_group_id=lambda: None,
        )
        req_fresh = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_unrelated, req_fresh)
        assert len(req_fresh.extra_user_content_parts) == 1
        fresh_txt = (
            req_fresh.extra_user_content_parts[0]["text"]
            if isinstance(req_fresh.extra_user_content_parts[0], dict)
            else req_fresh.extra_user_content_parts[0].text
        )
        assert SELF_HEADER in fresh_txt
        assert "豚骨拉面" in fresh_txt
        assert len(fresh_txt) <= 300

        # 3 hours later (>30m, <=72h) -> unrelated message injects NOTHING
        clock[0] += 3 * 3600.0
        req_miss = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_unrelated, req_miss)
        assert req_miss.extra_user_content_parts == []

        # Same 3h mark -> relevant topic message DOES recall the watch (<=300 chars)
        ev_topic = types.SimpleNamespace(
            message_str="好想吃日式豚骨拉面啊",
            unified_msg_origin="default:FriendMessage:u_test_1",
            get_group_id=lambda: None,
        )
        req_hit = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_topic, req_hit)
        assert len(req_hit.extra_user_content_parts) == 1
        hit_txt = (
            req_hit.extra_user_content_parts[0]["text"]
            if isinstance(req_hit.extra_user_content_parts[0], dict)
            else req_hit.extra_user_content_parts[0].text
        )
        assert SELF_HEADER in hit_txt
        assert "豚骨拉面" in hit_txt
        assert len(hit_txt) <= 300
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 7. Bridge Promotion Gate (W2/W3 Guard) & RoleGate Taste + Watchlist Context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_promotion_gate_blocks_low_score_ad_non_cacheable_and_low_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct policy checks
    ok_ad, r_ad = should_promote_to_companion_life(_make_digest(is_pure_ad=True), shared=True)
    assert ok_ad is False and r_ad == "pure_ad"

    ok_nc, r_nc = should_promote_to_companion_life(_make_digest(cacheable=False), shared=True)
    assert ok_nc is False and r_nc == "not_cacheable"

    ok_lc, r_lc = should_promote_to_companion_life(_make_digest(confidence="low"), shared=True)
    assert ok_lc is False and r_lc == "low_confidence"

    ok_low_silent, r_low = should_promote_to_companion_life(
        _make_digest(self_score=5.2), shared=False, min_score=6.5
    )
    assert ok_low_silent is False and "score_below_threshold" in r_low

    ok_low_shared, _ = should_promote_to_companion_life(
        _make_digest(self_score=5.2), shared=True, min_score=6.5
    )
    assert ok_low_shared is True

    # End-to-end check inside bridge.record_watch_to_companion
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)
    bridge = CompanionBridge(_FakeLLMContext([]), CompanionBridgeConfig())

    d_low = _make_digest(media_id="BV1low0000001", self_score=4.5)
    res_blocked = await bridge.record_watch_to_companion(
        d_low, silent=True, min_promote_score=6.5, daily_activity_cap=2
    )
    assert res_blocked["promoted"] is False
    assert res_blocked["w2_pushed"] is False
    assert res_blocked["w3_recorded"] is False
    assert "promotion_blocked" in res_blocked["w3_status"]
    assert len(harness.memory_push.records) == 0
    assert len(harness.role_life.activities) == 0

    d_good = _make_digest(media_id="BV1good000002", self_score=8.1)
    res_ok = await bridge.record_watch_to_companion(
        d_good, silent=True, min_promote_score=6.5, daily_activity_cap=2
    )
    assert res_ok["promoted"] is True
    assert res_ok["w2_pushed"] is True
    assert res_ok["w3_recorded"] is True
    assert len(harness.memory_push.records) == 1
    assert len(harness.role_life.activities) == 1
    harness.runtime.close()


@pytest.mark.asyncio
async def test_role_gate_accepts_taste_summary_and_pending_watchlist_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    now = datetime(2026, 6, 15, 7, 30, tzinfo=timezone.utc)
    harness = _FakeCompanionHarness(now_utc=now)
    harness.mount(monkeypatch)

    ctx = _FakeLLMContext(
        [
            '{"allow_browse": true, "allow_share": true, "share_count_hint": 1, '
            '"reason": "有空先看好友推荐的待看清单", "suggested_recheck_minutes": 90, '
            '"mood_keywords": ["美食", "猫猫"], "platform_preference": "bilibili"}',
            '{"allow_browse": true, "allow_share": true, "share_count_hint": 1, '
            '"reason": "随便刷点美食", "suggested_recheck_minutes": 90, '
            '"mood_keywords": ["拉面"], "platform_preference": "bilibili"}',
        ]
    )
    cfg = RoleGateConfig.from_plugin_config({"role_gate": {"min_promote_score": 7.0}})
    assert cfg.min_promote_score == 7.0

    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge, context=ctx, config=cfg)
    assert gate.status()["min_promote_score"] == 7.0

    dec1 = await gate.evaluate(
        now=now,
        taste_summary="近7天看过5条（均分8.2）；偏爱：美食(8.6分/3条)",
        pending_watchlist_count=2,
    )
    assert dec1.allow_browse is True
    assert dec1.snapshot_summary["pending_watchlist_count"] == 2
    assert "美食" in dec1.snapshot_summary["recent_watch_taste"]
    assert len(ctx.calls) == 1
    assert "pending_watchlist_count" in ctx.calls[0]["prompt"]
    assert "recent_watch_taste" in ctx.calls[0]["prompt"]
    assert "待看清单" in ctx.calls[0]["system_prompt"]

    # Changing pending_watchlist_count invalidates cached fingerprint
    dec2 = await gate.evaluate(
        now=now,
        taste_summary="近7天看过5条（均分8.2）",
        pending_watchlist_count=0,
    )
    assert dec2.cached is False
    assert len(ctx.calls) == 2

    # Direct build_role_gate_prompts smoke test
    snap = await bridge.collect_role_context_snapshot(now=now)
    assert snap is not None
    sys_p, usr_p = build_role_gate_prompts(
        snap, cfg, taste_summary="偏爱动物圈", pending_watchlist_count=1
    )
    assert "pending_watchlist_count" in usr_p
    assert "偏爱动物圈" in usr_p
    assert "待看清单" in sys_p
    harness.runtime.close()


def test_reactive_boundary_clipping_prefers_sentence_and_clause_breaks() -> None:
    from video_watch.companion.reactive import _clip_at_boundary

    # Prefers complete sentence boundary (`。`) over mid-word cut
    sentence_text = "第一句讲了拉面汤底熬制了十小时。第二句开始详细介绍叉烧炙烤手法以及配菜细节非常长"
    clipped_sent = _clip_at_boundary(sentence_text, 24)
    assert clipped_sent == "第一句讲了拉面汤底熬制了十小时。"
    assert len(clipped_sent) <= 24

    # Falls back to clause boundary (`，`) when no sentence boundary fits
    clause_text = "一只圆滚滚的橘猫趴在窗台晒太阳，伸了个大懒腰翻起肚皮打哈欠特别治愈"
    clipped_clause = _clip_at_boundary(clause_text, 22)
    assert clipped_clause == "一只圆滚滚的橘猫趴在窗台晒太阳…"
    assert len(clipped_clause) <= 22
