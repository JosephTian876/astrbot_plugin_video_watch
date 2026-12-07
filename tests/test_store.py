"""Unit tests for unified WatchStore (SQLite WAL, composite keys, history, caps, breakers, legacy migration)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from video_watch.models import VideoDigest, WatchConfig
from video_watch.store import (
    RETRY_BACKOFF_SECONDS,
    WatchStore,
    make_content_hash,
    migrate_legacy_douyin_data,
)


@pytest.mark.asyncio
async def test_store_composite_keys_history_and_cache(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    db_path = tmp_path / "video_watch.sqlite3"
    async with WatchStore(db_path, clock=lambda: now[0], date_fn=lambda: "2026-12-08") as store:
        dy_digest = VideoDigest(
            platform="douyin",
            media_id="7582910482910482910",
            title_or_desc="抖音猫猫日常",
            author_name="猫猫博主",
            summary="一只橘猫在晒太阳",
            mode_used="native_video_gemini",
            confidence="high",
        )
        bili_digest = VideoDigest(
            platform="bilibili",
            media_id="BV1xx411c7mD",
            title_or_desc="B站编程教程",
            author_name="技术UP主",
            summary="演示 Python 异步队列",
            mode_used="keyframes_only",
            confidence="high",
        )

        await store.mark_watched(dy_digest.media_key, dy_digest, source_channel="reactive")
        now[0] += 5.0
        await store.mark_watched(bili_digest.media_key, bili_digest, source_channel="web_sandbox")

        cached_dy = await store.get_cached_digest("douyin:7582910482910482910", ttl_seconds=3600)
        cached_bili = await store.get_cached_digest("BV1xx411c7mD", platform="bilibili", ttl_seconds=3600)
        assert cached_dy is not None and cached_dy.media_key == "douyin:7582910482910482910"
        assert cached_bili is not None and cached_bili.media_key == "bilibili:BV1xx411c7mD"

        # TTL expiration
        now[0] += 4000.0
        assert await store.get_cached_digest("bilibili:BV1xx411c7mD", ttl_seconds=3600) is None

        # Platform-filtered WebUI history
        all_hist = await store.list_history(limit=10)
        assert len(all_hist) == 2
        assert all_hist[0]["platform"] == "bilibili"
        assert all_hist[1]["platform"] == "douyin"

        bili_only = await store.list_history(platform="bilibili", limit=10)
        assert len(bili_only) == 1
        assert bili_only[0]["media_id"] == "BV1xx411c7mD"


@pytest.mark.asyncio
async def test_store_dedup_retry_backoff_budget_and_breakers(tmp_path: Path) -> None:
    now = [1000.0]
    async with WatchStore(tmp_path / "vw.sqlite3", clock=lambda: now[0], date_fn=lambda: "2026-12-08") as store:
        await store.mark_discovered(
            "bilibili:BV1zz411c7mD",
            platform="bilibili",
            media_type="video",
            source_channel="popular",
            author_name="发现作者",
            title="发现标题",
            desc="发现简介",
            share_url="https://www.bilibili.com/video/BV1zz411c7mD",
        )
        disc_row = await store.get_video("bilibili:BV1zz411c7mD")
        assert disc_row is not None and disc_row["state"] == "discovered"

        # Layer-2 content hash dedup across media keys
        h = make_content_hash("同作者", "同样的标题文案")
        d = VideoDigest(
            platform="bilibili",
            media_id="BV1xx411c7mD",
            title_or_desc="同样的标题文案",
            author_name="同作者",
            summary="ok",
        )
        await store.mark_watched(d.media_key, d, content_hash=h)
        is_dup, reason = await store.is_duplicate("bilibili:BV1yy411c7mD", content_hash=h)
        assert is_dup and reason.startswith("layer2_content_hash:")

        # Tiered retry backoff (1h -> 6h -> exhausted at 3)
        a1, next1, ex1 = await store.mark_failed("douyin:7582910482910482111", error="net1")
        assert a1 == 1 and not ex1 and next1 == pytest.approx(1000.0 + RETRY_BACKOFF_SECONDS[0])
        dup_fail, r_fail = await store.is_duplicate("douyin:7582910482910482111")
        assert dup_fail and r_fail == "layer1_failed_backoff"

        a2, next2, ex2 = await store.mark_failed("douyin:7582910482910482111", error="net2")
        assert a2 == 2 and not ex2 and next2 == pytest.approx(1000.0 + RETRY_BACKOFF_SECONDS[1])

        a3, next3, ex3 = await store.mark_failed("douyin:7582910482910482111", error="net3")
        assert a3 == 3 and ex3 and next3 is None

        # daily_share_cap == 0 MUST block proactive shares (regression guard!)
        cfg_zero_share = WatchConfig(daily_share_cap=0, daily_watch_soft_cap=5, daily_watch_hard_cap=10)
        b_watch = await store.check_daily_budget(cfg_zero_share, for_share=False)
        assert b_watch.allowed is True
        b_share = await store.check_daily_budget(cfg_zero_share, for_share=True)
        assert b_share.allowed is False
        assert "shares_cap(0/0)" in b_share.reason

        # Circuit breakers
        await store.open_circuit("bilibili_rate_limit", "HTTP 412", cooldown_seconds=120)
        await store.open_circuit("browser_captcha", "slider", cooldown_seconds=300)
        is_open, why, rem = await store.is_circuit_open("bilibili_rate_limit")
        assert is_open and why == "HTTP 412" and rem > 0
        assert len(await store.list_open_circuits()) == 2
        await store.reset_all_circuits()
        assert await store.list_open_circuits() == []


@pytest.mark.asyncio
async def test_migrate_legacy_douyin_data_idempotent(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "astrbot_plugin_douyin_watch"
    new_dir = tmp_path / "astrbot_plugin_video_watch"
    (legacy_dir / "browser_profile" / "Default").mkdir(parents=True)
    (legacy_dir / "browser_profile" / "Default" / "Preferences").write_text(
        '{"ok":true}', encoding="utf-8"
    )
    (legacy_dir / "dm_peer_map.json").write_text(
        json.dumps({"uid_1": "测试好友"}, ensure_ascii=False), encoding="utf-8"
    )

    # Create legacy SQLite DB with old schema (`aweme_id` primary key)
    legacy_db = legacy_dir / "douyin_watch.sqlite3"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE videos (
            aweme_id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            media_type TEXT NOT NULL,
            source_channel TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            author_id TEXT NOT NULL,
            desc TEXT NOT NULL,
            digest_json TEXT,
            last_error TEXT NOT NULL,
            attempts INTEGER NOT NULL,
            next_retry_at REAL,
            shared_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE daily_usage (
            date TEXT PRIMARY KEY,
            watches INTEGER NOT NULL,
            shares INTEGER NOT NULL,
            tokens_est INTEGER NOT NULL
        );
        CREATE TABLE circuit_breaker (
            key TEXT PRIMARY KEY,
            reason TEXT NOT NULL,
            opened_at REAL NOT NULL,
            cooldown_until REAL NOT NULL
        );
        """
    )
    legacy_digest = json.dumps(
        {
            "aweme_id": "7582910482910482910",
            "media_type": "video",
            "title_or_desc": "旧库抖音视频",
            "author_name": "旧作者",
            "share_url": "https://www.douyin.com/video/7582910482910482910",
            "summary": "迁移测试摘要",
            "mode_used": "keyframes_only",
        },
        ensure_ascii=False,
    )
    conn.execute(
        """
        INSERT INTO videos VALUES (
            '7582910482910482910', 'watched', 'video', 'reactive', 'abc123',
            'u1', '旧库抖音视频', ?, '', 0, NULL, NULL, 100.0, 200.0
        )
        """,
        (legacy_digest,),
    )
    conn.execute("INSERT INTO daily_usage VALUES ('2026-12-08', 3, 1, 4500)")
    conn.commit()
    conn.close()

    res1 = migrate_legacy_douyin_data(legacy_dir, new_dir)
    assert res1["migrated"] is True
    assert res1["browser_profile_copied"] is True
    assert res1["peer_map_copied"] is True
    assert res1["videos_imported"] == 1
    assert res1["usage_imported"] == 1
    assert (new_dir / "browser_profile" / "Default" / "Preferences").is_file()
    assert (new_dir / "dm_peer_map.json").is_file()

    # Second run MUST be a fast idempotent no-op!
    res2 = migrate_legacy_douyin_data(legacy_dir, new_dir)
    assert res2["already_migrated"] is True
    assert res2["videos_imported"] == 0

    # Verify migrated row works cleanly inside WatchStore
    async with WatchStore(new_dir / "video_watch.sqlite3", date_fn=lambda: "2026-12-08") as store:
        row = await store.get_video("douyin:7582910482910482910")
        assert row is not None
        assert row["platform"] == "douyin"
        assert row["media_id"] == "7582910482910482910"
        usage = await store.get_daily_usage("2026-12-08")
        assert usage == {"watches": 3, "shares": 1, "tokens_est": 4500}
