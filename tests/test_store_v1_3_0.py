# -*- coding: utf-8 -*-
"""Comprehensive unit tests for v1.3.0 WatchStore & Models (Issues #1-#8, migrations, FTS5, ranking, archiving)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from video_watch.models import VideoDigest, WatchConfig, WatchlistItem
from video_watch.store import (
    CONTENT_HASH_COLLISION_SQL,
    WatchStore,
    compute_video_importance,
    cosine_similarity,
    make_content_hash,
    pack_embedding,
    unpack_embedding,
)


def _digest(
    media_id: str,
    *,
    platform: str = "bilibili",
    title: str = "测试视频标题",
    author: str = "测试UP",
    up_mid: str = "10001",
    summary: str = "清晰演示核心过程。",
    tags: list[str] | None = None,
    comments: list[str] | None = None,
    self_score: float | None = 7.5,
    taste_reason: str = "",
    mode_used: str = "keyframes_audio",
    confidence: str = "high",
    cacheable: bool = True,
    is_pure_ad: bool = False,
) -> VideoDigest:
    return VideoDigest(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        title_or_desc=title,
        author_name=author,
        up_mid=up_mid,
        share_url=(
            f"https://www.bilibili.com/video/{media_id}"
            if platform == "bilibili"
            else f"https://www.douyin.com/video/{media_id}"
        ),
        summary=summary,
        tags=list(tags or ()),
        notable_comments=list(comments or ()),
        self_score=self_score,
        taste_reason=taste_reason,
        mode_used=mode_used,
        confidence=confidence,  # type: ignore[arg-type]
        cacheable=cacheable,
        is_pure_ad=is_pure_ad,
    )


# ---------------------------------------------------------------------------
# Models & Config v1.3.0 contract checks
# ---------------------------------------------------------------------------


def test_models_v1_3_0_fields_clamping_and_config_mapping() -> None:
    long_reason = "  画面构图非常舒服\n节奏轻快且科普逻辑清晰  " + ("很棒" * 80)
    d = _digest("BV1m30000001", taste_reason=long_reason)
    assert len(d.taste_reason) == 120
    assert "\n" not in d.taste_reason
    assert d.digest_version == 1
    assert d.digest_checked_at is None

    roundtrip = VideoDigest.from_json(d.to_json())
    assert roundtrip.taste_reason == d.taste_reason
    assert roundtrip.digest_version == 1

    wl = WatchlistItem.from_dict(
        {
            "id": 7,
            "target_ref": "BV1m30000001",
            "nudge_sent": True,
            "nudge_sent_at": 1_700_000_123.5,
        }
    )
    assert wl.nudge_sent is True
    assert wl.nudge_sent_at == pytest.approx(1_700_000_123.5)

    wcfg = WatchConfig.from_mapping(
        {
            "memory": {
                "keep_rejected_digests": True,
                "enable_embedding_search": True,
                "enable_digest_refresh": True,
                "digest_refresh_ttl_hours": 48,
                "refresh_candidate_min_age_days": 14,
                "enable_topic_digest": True,
                "topic_digest_every_n": 15,
                "enable_video_archive": True,
                "archive_after_days": 90,
                "archive_max_importance": 0.55,
            },
            "role_gate": {"promote_score_soft_mode": True},
            "proactive": {
                "watchlist_ttl_hours": 0,
                "watchlist_nudge_lead_hours": 12,
                "watchlist_soft_demote_expired": True,
            },
        }
    )
    assert wcfg.keep_rejected_digests is True
    assert wcfg.enable_embedding_search is True
    assert wcfg.enable_digest_refresh is True
    assert wcfg.digest_refresh_ttl_hours == 48
    assert wcfg.refresh_candidate_min_age_days == 14
    assert wcfg.enable_topic_digest is True
    assert wcfg.topic_digest_every_n == 15
    assert wcfg.enable_video_archive is True
    assert wcfg.archive_after_days == 90
    assert wcfg.archive_max_importance == pytest.approx(0.55)
    assert wcfg.promote_score_soft_mode is True
    assert wcfg.watchlist_ttl_hours == 0
    assert wcfg.watchlist_nudge_lead_hours == 12
    assert wcfg.watchlist_soft_demote_expired is True


# ---------------------------------------------------------------------------
# Real pre-v1.3.0 DB upgrade migration (4-phase ordering + FTS5 backfill)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_v1_3_0_db_lazy_migration_and_fts_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1_2_1.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE videos (
            media_key TEXT PRIMARY KEY,
            platform TEXT NOT NULL DEFAULT 'douyin',
            media_id TEXT NOT NULL,
            state TEXT NOT NULL,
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
        CREATE TABLE watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT NOT NULL DEFAULT 'bilibili',
            media_key TEXT NOT NULL DEFAULT '',
            target_ref TEXT NOT NULL,
            title_hint TEXT NOT NULL DEFAULT '',
            note TEXT NOT NULL DEFAULT '',
            recommender TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'pending',
            reason TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE watch_taste (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_key TEXT NOT NULL,
            platform TEXT NOT NULL DEFAULT 'bilibili',
            tname TEXT NOT NULL DEFAULT '',
            up_mid TEXT NOT NULL DEFAULT '',
            up_name TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            self_score REAL,
            source_tag TEXT NOT NULL DEFAULT '',
            watched_at REAL NOT NULL
        );
        """
    )
    legacy_d = _digest(
        "BV1LEG000001",
        title="量子力学入门教程与双缝实验",
        summary="通俗讲清楚波粒二象性",
        self_score=8.5,
    ).to_json()
    conn.execute(
        """
        INSERT INTO videos VALUES (
            'bilibili:BV1LEG000001', 'bilibili', 'BV1LEG000001', 'shared', 'video',
            'rcmd', 'h1', '501', '物理UP', '量子力学入门教程与双缝实验',
            '量子力学入门教程与双缝实验', 'https://www.bilibili.com/video/BV1LEG000001',
            'keyframes_audio', ?, '', 0, NULL, 1000.0, 900.0, 1000.0
        )
        """,
        (legacy_d,),
    )
    conn.execute(
        """
        INSERT INTO watchlist (
            platform, media_key, target_ref, title_hint, note, recommender,
            state, reason, created_at, expires_at, updated_at
        ) VALUES ('bilibili', 'bilibili:BV1WL0000001', 'BV1WL0000001', '旧待看', '', 'user', 'pending', '', 900.0, 9999999999.0, 900.0)
        """
    )
    conn.execute(
        """
        INSERT INTO watch_taste (
            media_key, platform, tname, up_mid, up_name, title, self_score, source_tag, watched_at
        ) VALUES ('bilibili:BV1LEG000001', 'bilibili', '知识', '501', '物理UP', '量子力学入门教程与双缝实验', 8.5, 'rcmd', 1000.0)
        """
    )
    conn.commit()
    conn.close()

    # Open with v1.3.0 WatchStore -> all 4 phases succeed cleanly
    async with WatchStore(db_path, clock=lambda: 2000.0) as store:
        row = await store.get_video("bilibili:BV1LEG000001")
        assert row is not None
        # share_count backfilled to 1 for pre-existing shared row; importance backfilled > 0
        assert int(row["share_count"]) == 1
        assert float(row["importance"]) == pytest.approx(
            compute_video_importance(self_score=8.5, share_count=1, pinned=False, state="shared")
        )
        assert int(row["digest_version"]) == 1
        assert int(row["pinned"]) == 0

        # FTS5 backfilled legacy watched/shared row -> Chinese substring searchable immediately!
        hits = await store.search_watched("量子", top_k=5)
        assert len(hits) == 1
        assert hits[0]["media_key"] == "bilibili:BV1LEG000001"
        assert hits[0]["match_backend"] == "fts5"

        # Migrated watchlist & watch_taste rows readable cleanly
        wl = await store.list_watchlist(state="pending")
        assert len(wl) == 1 and wl[0].nudge_sent is False
        taste = await store.get_recent_taste_summary(days=7)
        assert taste["total_count"] == 1
        assert taste["recent_items"][0]["taste_reason"] == ""

    # Re-opening is completely idempotent
    async with WatchStore(db_path, clock=lambda: 2000.0) as store2:
        row2 = await store2.get_video("bilibili:BV1LEG000001")
        assert row2 is not None and int(row2["share_count"]) == 1


# ---------------------------------------------------------------------------
# Issue #1: content_hash author_id, empty desc, same-platform Layer-2, collision SQL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue1_content_hash_dedup_and_collision_diagnostic(tmp_path: Path) -> None:
    # Empty desc MUST return "" (never merge distinct empty-desc videos!)
    assert make_content_hash("同作者", "") == ""
    assert make_content_hash("同作者", "   ", author_id="uid123") == ""

    # author_id takes precedence over mutable nickname
    h_id_a = make_content_hash("旧昵称", "猫猫跳跃合集", author_id="999001")
    h_id_b = make_content_hash("新昵称", "猫猫跳跃合集", author_id="999001")
    h_id_other = make_content_hash("旧昵称", "猫猫跳跃合集", author_id="999002")
    assert h_id_a and h_id_a == h_id_b
    assert h_id_a != h_id_other

    # Legacy 2-arg call without author_id stays deterministic
    h_legacy = make_content_hash("测试UP", "同样标题")
    assert len(h_legacy) == 24

    async with WatchStore(tmp_path / "dedup.sqlite3") as store:
        # Empty-desc videos do NOT collide across media_keys
        d_empty1 = _digest("BV1EM0000001", title="", author="无标题UP")
        d_empty2 = _digest("BV1EM0000002", title="", author="无标题UP")
        await store.mark_watched(d_empty1.media_key, d_empty1)
        dup_empty, _ = await store.is_duplicate(
            d_empty2.media_key, content_hash=make_content_hash("无标题UP", "")
        )
        assert dup_empty is False

        # Same content_hash on DIFFERENT platform does NOT falsely block Layer 2
        d_bili = _digest("BV1PL0000001", platform="bilibili", title="跨平台搬运标题", author="搬运君", up_mid="111")
        shared_hash = make_content_hash("搬运君", "跨平台搬运标题", author_id="111")
        await store.mark_watched(d_bili.media_key, d_bili, content_hash=shared_hash)
        dup_cross, _ = await store.is_duplicate(
            "douyin:7123456789012345678", content_hash=shared_hash
        )
        assert dup_cross is False
        dup_same, reason_same = await store.is_duplicate(
            "bilibili:BV1PL0000002", content_hash=shared_hash
        )
        assert dup_same is True and reason_same == "layer2_content_hash:bilibili:BV1PL0000001"

        # Inject a second row with identical (platform, content_hash) -> collision diagnostic finds it!
        d_bili2 = _digest("BV1PL0000002", platform="bilibili", title="跨平台搬运标题", author="搬运君", up_mid="111")
        await store.mark_watched(d_bili2.media_key, d_bili2, content_hash=shared_hash)
        assert "HAVING COUNT(*) > 1" in CONTENT_HASH_COLLISION_SQL
        collisions = await store.find_content_hash_collisions()
        assert len(collisions) == 1
        assert collisions[0]["platform"] == "bilibili"
        assert collisions[0]["count"] == 2
        assert set(collisions[0]["media_keys"]) == {
            "bilibili:BV1PL0000001",
            "bilibili:BV1PL0000002",
        }


# ---------------------------------------------------------------------------
# Issue #2: dual-gate audit, keep_rejected toggle & restore_rejected_video
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue2_gate_audit_keep_rejected_and_restore(tmp_path: Path) -> None:
    async with WatchStore(tmp_path / "gate.sqlite3") as store:
        # 1. Default keep_rejected=False: rejected digest NOT inserted into videos, ALWAYS logged to gate_audit
        d_rej1 = _digest(
            "BV1RJ0000001",
            title="误判为广子的科技评测",
            summary="深度拆解声学结构",
            cacheable=False,
            mode_used="metadata_only",
        )
        ok1 = await store.save_digest(d_rej1)
        assert ok1 is False
        assert await store.get_video(d_rej1.media_key) is None
        audits1 = await store.list_gate_audit(media_key=d_rej1.media_key)
        assert len(audits1) == 1
        assert audits1[0]["gate"] == "store_write"
        assert audits1[0]["decision"] == "rejected"
        assert audits1[0]["inputs"]["keep_rejected"] is False

        # 2. keep_rejected=True: returns False, retains skipped row, excluded from cache & FTS, visible in list_rejected_videos
        d_rej2 = _digest(
            "BV1RJ0000002",
            title="可恢复的降噪耳机实测",
            summary="测试主动降噪与通透模式",
            self_score=7.8,
            is_pure_ad=True,
            cacheable=False,
        )
        ok2 = await store.save_digest(d_rej2, keep_rejected=True, reject_reason="false_positive_ad")
        assert ok2 is False
        assert await store.get_cached_digest(d_rej2.media_key) is None
        assert await store.search_watched("降噪耳机") == []

        rejected = await store.list_rejected_videos()
        assert len(rejected) == 1
        assert rejected[0]["media_key"] == d_rej2.media_key
        assert rejected[0]["reject_reason"] == "false_positive_ad"

        # 3. restore_rejected_video -> state='watched', cacheable=True, FTS5 indexed, audit logged!
        restored = await store.restore_rejected_video(d_rej2.media_key)
        assert restored is not None
        assert restored["state"] == "watched"
        assert restored["last_error"] == ""
        assert float(restored["importance"]) > 0.0
        cached = await store.get_cached_digest(d_rej2.media_key)
        assert cached is not None and cached.cacheable is True and cached.is_pure_ad is False
        fts_hits = await store.search_watched("降噪耳机")
        assert len(fts_hits) == 1 and fts_hits[0]["media_key"] == d_rej2.media_key
        assert await store.list_rejected_videos() == []

        audits2 = await store.list_gate_audit(media_key=d_rej2.media_key)
        assert [a["decision"] for a in audits2] == ["restored", "rejected"]


# ---------------------------------------------------------------------------
# Issue #3: FTS5 CJK search (1/2/multi-char + operators) + fallback + embedding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue3_fts5_cjk_search_fallback_and_embedding_blend(tmp_path: Path) -> None:
    # Embedding pack/unpack & cosine checks
    vec_a = [1.0, 0.0, 0.0]
    vec_b = [0.8, 0.6, 0.0]
    blob = pack_embedding(vec_a)
    assert len(blob) == 12
    assert unpack_embedding(blob) == pytest.approx(vec_a)
    assert pack_embedding([float("nan")]) == b""
    assert cosine_similarity(vec_a, vec_b) == pytest.approx(0.8)
    assert cosine_similarity(vec_a, [1.0, 0.0]) == 0.0

    async with WatchStore(tmp_path / "search.sqlite3") as store:
        await store.mark_watched(
            "bilibili:BV1FT0000001",
            _digest(
                "BV1FT0000001",
                title="降噪耳机横评对比测试",
                summary="对比了四款旗舰头戴式蓝牙耳机的低频降噪表现",
                tags=["数码", "音频"],
                comments=["索尼和BOSE差距很小"],
                self_score=8.8,
            ),
        )
        await store.mark_watched(
            "douyin:7582910482910482002",
            _digest(
                "7582910482910482002",
                platform="douyin",
                title="一只橘猫在阳台晒太阳打呼噜",
                summary="超治愈的猫咪午睡慢动作",
                tags=["萌宠"],
                self_score=8.2,
            ),
        )
        await store.mark_watched(
            "bilibili:BV1FT0000003",
            _digest(
                "BV1FT0000003",
                title="Python AsyncIO Deep Dive",
                summary="手写协程调度器与事件循环原理",
                tags=["编程", "Python"],
                self_score=9.0,
            ),
        )

        # 2-char CJK
        r_2char = await store.search_watched("降噪")
        assert r_2char and r_2char[0]["media_key"] == "bilibili:BV1FT0000001"
        assert r_2char[0]["match_backend"] == "fts5"

        # 1-char CJK
        r_1char = await store.search_watched("猫")
        assert r_1char and r_1char[0]["media_key"] == "douyin:7582910482910482002"

        # Multi-char CJK + ASCII + FTS5 operator injection safety
        r_py = await store.search_watched('Python "OR" -NOT * (协程)')
        assert r_py and r_py[0]["media_key"] == "bilibili:BV1FT0000003"

        # Platform filter
        assert await store.search_watched("橘猫", platform="bilibili") == []
        assert len(await store.search_watched("橘猫", platform="douyin")) == 1

        # Fail-open fallback when FTS5 disabled
        store._fts5_enabled = False
        r_fb = await store.search_watched("降噪耳机")
        assert r_fb and r_fb[0]["media_key"] == "bilibili:BV1FT0000001"
        assert r_fb[0]["match_backend"] == "fallback_like"
        store._fts5_enabled = True

        # Optional embedding semantic recall + fail-open when embed_fn raises
        assert await store.save_video_embedding("bilibili:BV1FT0000001", [0.95, 0.31, 0.0]) is True
        assert await store.save_video_embedding("bilibili:BV1FT0000003", [0.0, 0.0, 1.0]) is True

        async def _fake_embed(_q: str) -> list[float]:
            return [1.0, 0.2, 0.0]

        # Query has zero lexical overlap with headphones, yet embedding surfaces BV1FT0000001!
        r_sem = await store.search_watched(
            "静音聆听体验", use_embedding=True, embed_fn=_fake_embed
        )
        assert r_sem and r_sem[0]["media_key"] == "bilibili:BV1FT0000001"
        assert "embedding" in r_sem[0]["match_backend"]

        # Failing embed_fn MUST fail-open back to FTS5 without raising!
        async def _boom_embed(_q: str) -> list[float]:
            raise RuntimeError("embedding server down")

        r_safe = await store.search_watched(
            "降噪", use_embedding=True, embed_fn=_boom_embed
        )
        assert r_safe and r_safe[0]["media_key"] == "bilibili:BV1FT0000001"
        assert r_safe[0]["match_backend"] == "fts5"


# ---------------------------------------------------------------------------
# Issue #4: Refresh candidates & save_refreshed_digest fail-open
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue4_digest_refresh_candidates_and_versioning(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    async with WatchStore(tmp_path / "refresh.sqlite3", clock=lambda: now[0]) as store:
        # Old metadata_only row (forced cacheable=True to simulate legacy low-quality cached entry)
        d_old = _digest(
            "BV1RF0000001",
            title="旧版仅元信息视频",
            summary="旧标题猜测",
            mode_used="metadata_only",
            confidence="low",
            cacheable=True,
        )
        await store.mark_watched(d_old.media_key, d_old)
        await store.set_video_pinned(d_old.media_key, True)
        orig_created = float((await store.get_video(d_old.media_key))["created_at"])  # type: ignore[index]

        # High-confidence row -> should NOT appear in refresh candidates
        await store.mark_watched(
            "bilibili:BV1RF0000002",
            _digest("BV1RF0000002", mode_used="native_video_gemini", confidence="high"),
        )

        # Before 7 days -> 0 candidates
        assert await store.list_refresh_candidates(min_age_days=7) == []

        # Advance 10 days -> BV1RF0000001 appears
        now[0] += 10 * 86_400.0
        cands = await store.list_refresh_candidates(min_age_days=7)
        assert [c["media_key"] for c in cands] == ["bilibili:BV1RF0000001"]

        # Fail-open: rejected refresh leaves old digest intact!
        bad_new = _digest("BV1RF0000001", summary="广告误判", cacheable=False, is_pure_ad=True)
        res_bad = await store.save_refreshed_digest(d_old.media_key, bad_new)
        assert res_bad["updated"] is False
        row_after_bad = await store.get_video(d_old.media_key)
        assert row_after_bad is not None and int(row_after_bad["digest_version"]) == 1

        # Successful refresh preserves created_at & pinned, bumps digest_version -> 2, updates FTS5!
        good_new = _digest(
            "BV1RF0000001",
            title="旧版仅元信息视频",
            summary="升级后完整看清了手冲咖啡萃取细节",
            mode_used="keyframes_audio",
            confidence="high",
            self_score=8.6,
        )
        res_ok = await store.save_refreshed_digest(d_old.media_key, good_new)
        assert res_ok["updated"] is True
        assert res_ok["digest_version"] == 2
        assert res_ok["digest_checked_at"] == pytest.approx(now[0])

        row_after_ok = await store.get_video(d_old.media_key)
        assert row_after_ok is not None
        assert float(row_after_ok["created_at"]) == pytest.approx(orig_created)
        assert int(row_after_ok["pinned"]) == 1
        assert int(row_after_ok["digest_version"]) == 2
        assert await store.list_refresh_candidates(min_age_days=7) == []
        fts_hits = await store.search_watched("手冲咖啡")
        assert len(fts_hits) == 1 and fts_hits[0]["digest_version"] == 2


# ---------------------------------------------------------------------------
# Issue #5: Topic digest CRUD & count_videos_since
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue5_topic_digest_crud_and_counter(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    async with WatchStore(tmp_path / "topics.sqlite3", clock=lambda: now[0]) as store:
        await store.mark_watched("bilibili:BV1TP0000001", _digest("BV1TP0000001"))
        t_mark = now[0]
        now[0] += 10.0
        await store.mark_watched("bilibili:BV1TP0000002", _digest("BV1TP0000002"))
        await store.mark_watched("bilibili:BV1TP0000003", _digest("BV1TP0000003"))

        assert await store.count_videos_since(0.0) == 3
        assert await store.count_videos_since(t_mark) == 2

        saved = await store.upsert_topic_digest(
            "数码测评",
            media_keys=["bilibili:BV1TP0000001", "bilibili:BV1TP0000002", "bilibili:BV1TP0000001"],
            summary="近期两期数码视频均强调续航与散热平衡。",
            bullets=["共识：能效比优先", "分歧：屏幕刷新率策略不同"],
        )
        assert saved["topic"] == "数码测评"
        assert saved["source_count"] == 2
        assert len(saved["bullets"]) == 2

        fetched = await store.get_topic_digest("数码测评")
        assert fetched is not None and fetched["summary"] == saved["summary"]
        assert len(await store.list_topic_digests()) == 1
        assert await store.delete_topic_digest("数码测评") is True
        assert await store.get_topic_digest("数码测评") is None


# ---------------------------------------------------------------------------
# Issue #6 & #7: Watchlist TTL=0 / 60s nudge & soft-demote + watch_taste.taste_reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue6_watchlist_never_expire_nudge_demote_and_issue7_taste_reason(
    tmp_path: Path,
) -> None:
    now = [1_700_000_000.0]
    async with WatchStore(tmp_path / "wl_taste.sqlite3", clock=lambda: now[0]) as store:
        # ttl_seconds=0 -> never expire
        wl_forever = await store.add_watchlist_item("BV1EV0000001", ttl_seconds=0)
        assert wl_forever.expires_at == 0.0

        # ttl_seconds=60 -> approaches expiry at +40s, expires at +61s
        wl_short = await store.add_watchlist_item("BV1SH0000002", ttl_seconds=60)
        assert wl_short.expires_at == pytest.approx(now[0] + 60.0)

        # At +40s: 20s remaining -> inside lead_seconds=30 window!
        now[0] += 40.0
        expiring = await store.list_expiring_watchlist_candidates(lead_seconds=30)
        assert [it.id for it in expiring] == [wl_short.id]

        # Mark nudged -> will NOT be nudged a second time
        assert await store.mark_watchlist_nudged(wl_short.id) is True
        assert await store.list_expiring_watchlist_candidates(lead_seconds=30) == []

        # Advance past 60s (+25s -> +65s total): wl_short expires, wl_forever stays pending!
        now[0] += 25.0
        pending_strict = await store.list_watchlist(state="pending")
        assert [it.id for it in pending_strict] == [wl_forever.id]

        # Soft-demote mode keeps expired after pending
        with_demoted = await store.list_watchlist(state="pending", include_demoted_expired=True)
        assert [it.id for it in with_demoted] == [wl_forever.id, wl_short.id]
        assert [it.state for it in with_demoted] == ["pending", "expired"]

        # Even +365 days later, ttl=0 item stays pending!
        now[0] += 365 * 86_400.0
        assert [it.id for it in await store.list_watchlist(state="pending")] == [wl_forever.id]

        # Issue #7: taste_reason clamped <= 120 chars & exposed in summary
        await store.record_watch_taste(
            "bilibili:BV1TR0000001",
            tname="手工",
            up_mid="701",
            up_name="木作师",
            title="榫卯机关盒",
            self_score=9.1,
            source_tag="rcmd",
            taste_reason="细节镜头很解压，过程一点都不水" + ("！" * 150),
        )
        summary = await store.get_recent_taste_summary(days=7)
        assert len(summary["recent_items"][0]["taste_reason"]) == 120
        assert len(summary["recent_reasons"]) == 1
        assert summary["recent_reasons"][0].startswith("细节镜头很解压")


# ---------------------------------------------------------------------------
# Issue #8: 100-row ranking, pin, share_count & opt-in videos_archive aging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue8_100_row_ranking_pin_share_count_and_archive(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    async with WatchStore(tmp_path / "rank_arch.sqlite3", clock=lambda: now[0]) as store:
        # Insert 100 videos: 60 low-score (3.0 -> importance=0.3), 35 mid-score (7.5 -> 0.75), 5 high-score (9.5 -> 0.95)
        for i in range(100):
            bvid = f"BV1RK{i:07d}"
            sc = 3.0 if i < 60 else (7.5 if i < 95 else 9.5)
            await store.mark_watched(
                f"bilibili:{bvid}",
                _digest(
                    bvid,
                    title=f"第{i}号测试视频",
                    summary="独特冰川冷归档样本" if i == 0 else f"常规内容记录{i}",
                    self_score=sc,
                ),
            )
            now[0] += 1.0

        # Pin one low-score video (#5) & share one mid-score video (#70) twice at strictly newer timestamps
        now[0] += 1.0
        pinned_row = await store.set_video_pinned("bilibili:BV1RK0000005", True)
        assert pinned_row is not None and int(pinned_row["pinned"]) == 1

        now[0] += 1.0
        await store.mark_shared("bilibili:BV1RK0000070", digest=_digest("BV1RK0000070", self_score=7.5))
        now[0] += 1.0
        await store.mark_shared("bilibili:BV1RK0000070", digest=_digest("BV1RK0000070", self_score=7.5))
        shared_row = await store.get_video("bilibili:BV1RK0000070")
        assert shared_row is not None and int(shared_row["share_count"]) == 2
        assert float(shared_row["importance"]) == pytest.approx(0.75 + 0.30)  # 1.05 > 0.95!

        # Default ranked query puts pinned FIRST, then shared (#70 imp=1.05), then 9.5-score rows!
        ranked = await store.list_videos(limit=10, order_by="ranked")
        assert ranked[0]["media_key"] == "bilibili:BV1RK0000005"
        assert ranked[1]["media_key"] == "bilibili:BV1RK0000070"
        assert float(ranked[2]["importance"]) == pytest.approx(0.95)

        # Recent query puts most recently updated (#70 from mark_shared, then #5 from set_video_pinned, then #99)
        recent = await store.list_videos(limit=5, order_by="recent")
        assert recent[0]["media_key"] == "bilibili:BV1RK0000070"

        # Advance 200 days; touch one low-score video (#10) via get_cached_digest -> refreshes last_accessed_at!
        now[0] += 200 * 86_400.0
        touched = await store.get_cached_digest("bilibili:BV1RK0000010", ttl_seconds=0)
        assert touched is not None

        # Dry run reports exactly 58 low-score rows (60 minus pinned #5 minus recently accessed #10)
        dry = await store.archive_old_videos(max_age_days=180, max_importance=0.6, dry_run=True)
        assert dry["dry_run"] is True
        assert dry["candidate_count"] == 58
        assert dry["archived_count"] == 0

        # Real archive moves those 58 rows to videos_archive & deletes them from videos + videos_fts
        arch = await store.archive_old_videos(max_age_days=180, max_importance=0.6, dry_run=False)
        assert arch["archived_count"] == 58
        assert "bilibili:BV1RK0000005" not in arch["media_keys"]  # pinned protected!
        assert "bilibili:BV1RK0000010" not in arch["media_keys"]  # recently accessed protected!
        assert "bilibili:BV1RK0000070" not in arch["media_keys"]  # high-importance protected!

        remaining = await store.list_videos(limit=200)
        assert len(remaining) == 42
        archived_rows = await store.list_archived_videos(limit=100)
        assert len(archived_rows) == 58
        # Trigger removed archived row from videos_fts!
        assert await store.search_watched("独特冰川冷归档") == []
