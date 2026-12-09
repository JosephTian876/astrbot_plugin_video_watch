"""Unit tests for v1.3.1 foundation: models, _conf_schema.json, and WatchStore migrations/taste/comments."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from video_watch.models import (
    VALID_PERSONA_AFFINITIES,
    VideoDigest,
    WatchConfig,
    normalize_persona_affinity,
)
from video_watch.store import WatchStore

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def test_models_v1_3_1_persona_affinity_and_llm_slots() -> None:
    assert VALID_PERSONA_AFFINITIES == frozenset(("", "love", "like", "neutral", "dislike"))
    assert normalize_persona_affinity("LOVE") == "love"
    assert normalize_persona_affinity("  like ") == "like"
    assert normalize_persona_affinity("Neutral") == "neutral"
    assert normalize_persona_affinity("dislike") == "dislike"
    assert normalize_persona_affinity("超爱") == "love"
    assert normalize_persona_affinity("很喜欢") == "love"
    assert normalize_persona_affinity("合胃口") == "like"
    assert normalize_persona_affinity("一般") == "neutral"
    assert normalize_persona_affinity("不感冒") == "dislike"
    assert normalize_persona_affinity("劝退") == "dislike"
    assert normalize_persona_affinity("unknown") == ""
    assert normalize_persona_affinity(None) == ""
    assert normalize_persona_affinity(True) == ""

    digest = VideoDigest(
        platform="bilibili",
        media_id="BV1xx411c7mD",
        title_or_desc="手工陶艺制作",
        summary="展示了拉坯与上釉过程。",
        self_score=8.5,
        taste_reason="过程很治愈",
        persona_affinity="超爱",  # type: ignore[arg-type]
    )
    assert digest.persona_affinity == "love"
    d_dict = digest.to_dict()
    assert d_dict["persona_affinity"] == "love"
    restored = VideoDigest.from_json(digest.to_json())
    assert restored.persona_affinity == "love"
    assert restored.taste_reason == "过程很治愈"

    default_cfg = WatchConfig.from_mapping({})
    assert default_cfg.taste_provider_id == ""
    assert default_cfg.topic_digest_provider_id == ""
    assert default_cfg.pick_provider_id == ""
    assert default_cfg.share_copy_provider_id == ""

    mapped_cfg = WatchConfig.from_mapping(
        {
            "understanding": {"taste_provider_id": "__chat__"},
            "memory": {"topic_digest_provider_id": "custom/topic-llm"},
            "proactive": {
                "pick_provider_id": "custom/pick-llm",
                "share_copy_provider_id": "__chat__",
            },
        }
    )
    assert mapped_cfg.taste_provider_id == "__chat__"
    assert mapped_cfg.topic_digest_provider_id == "custom/topic-llm"
    assert mapped_cfg.pick_provider_id == "custom/pick-llm"
    assert mapped_cfg.share_copy_provider_id == "__chat__"


def test_conf_schema_v1_3_1_six_new_keys_and_no_forbidden_tokens() -> None:
    schema_path = PLUGIN_ROOT / "_conf_schema.json"
    raw_bytes = schema_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "_conf_schema.json must be UTF-8 no-BOM"
    schema_text = raw_bytes.decode("utf-8")
    for forbidden in ("SESSDATA", "bili_jct", "DedeUserID", "gemini-3.8-flash"):
        assert forbidden not in schema_text

    schema = json.loads(schema_text)
    for sec, key in (
        ("understanding", "taste_provider_id"),
        ("memory", "topic_digest_provider_id"),
        ("comment_interact", "reply_provider_id"),
        ("proactive", "pick_provider_id"),
        ("proactive", "share_copy_provider_id"),
    ):
        entry = schema[sec]["items"][key]
        assert entry["type"] == "string"
        assert entry["default"] == ""
        assert entry["_special"] == "select_provider"

    wb = schema["comment_interact"]["items"]["whitelist_bindings"]
    assert wb["type"] == "list"
    assert wb["items"]["type"] == "string"
    assert wb["default"] == []


@pytest.mark.asyncio
async def test_lazy_migration_pre_v1_3_1_db_watch_taste_and_replied_comments(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_pre_v131.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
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
            CREATE TABLE replied_comments (
                rpid INTEGER PRIMARY KEY,
                feed_kind TEXT NOT NULL DEFAULT 'at',
                oid INTEGER NOT NULL DEFAULT 0,
                bvid TEXT NOT NULL DEFAULT '',
                sender_mid TEXT NOT NULL DEFAULT '',
                sender_name TEXT NOT NULL DEFAULT '',
                incoming_text TEXT NOT NULL DEFAULT '',
                reply_text TEXT NOT NULL DEFAULT '',
                decision TEXT NOT NULL DEFAULT 'reply',
                reason TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );
            INSERT INTO watch_taste (
                media_key, platform, tname, up_mid, up_name, title, self_score, source_tag, watched_at
            ) VALUES ('bilibili:BV1xx411c7mD', 'bilibili', '手工', '1001', '老木匠', '旧版记录', 8.2, 'rcmd', 1000.0);
            INSERT INTO replied_comments (
                rpid, feed_kind, oid, bvid, sender_mid, sender_name, incoming_text, reply_text, decision, reason, created_at
            ) VALUES (90001, 'at', 12345, 'BV1xx411c7mD', '2001', '路人甲', '@bot 好看', '旧版回复', 'reply', 'ok', 1000.0);
            """
        )
        conn.commit()
    finally:
        conn.close()

    # First initialize performs lazy ALTER TABLE migration
    store = WatchStore(db_path, clock=lambda: 2000.0)
    await store.initialize()
    try:
        # Verify columns added cleanly
        assert store._conn is not None
        cur_wt = await store._conn.execute("PRAGMA table_info(watch_taste)")
        wt_cols = {str(r["name"]) for r in await cur_wt.fetchall()}
        assert "taste_reason" in wt_cols
        assert "persona_affinity" in wt_cols

        cur_rc = await store._conn.execute("PRAGMA table_info(replied_comments)")
        rc_cols = {str(r["name"]) for r in await cur_rc.fetchall()}
        assert {"companion_umo", "bound_user_label", "provider_used"}.issubset(rc_cols)

        # Legacy rows remain intact with empty defaults
        taste = await store.get_recent_taste_summary(days=7)
        assert taste["total_count"] == 1
        assert taste["recent_items"][0]["persona_affinity"] == ""
        assert taste["liked"] == ["手工"]

        comments = await store.list_replied_comments(limit=10)
        assert len(comments) == 1
        assert comments[0]["rpid"] == 90001
        assert comments[0]["companion_umo"] == ""
        assert comments[0]["bound_user_label"] == ""
        assert comments[0]["provider_used"] == ""
    finally:
        await store.close()

    # Re-opening verifies idempotent migration (no duplicate-column errors)
    store2 = WatchStore(db_path, clock=lambda: 2100.0)
    await store2.initialize()
    try:
        await store2.record_watch_taste(
            "bilibili:BV1ab411c7mE",
            tname="手工",
            up_mid="1001",
            up_name="老木匠",
            title="新版记录",
            self_score=7.0,
            source_tag="rcmd",
            taste_reason="配色很温柔",
            persona_affinity="love",
        )
        taste2 = await store2.get_recent_taste_summary(days=7)
        assert taste2["total_count"] == 2
        assert taste2["persona_aligned_count"] == 1
        assert taste2["affinity_counts"]["love"] == 1
    finally:
        await store2.close()


@pytest.mark.asyncio
async def test_taste_summary_persona_affinity_zones_and_legacy_score_compat(
    tmp_path: Path,
) -> None:
    now = [100_000.0]
    store = WatchStore(tmp_path / "taste.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        # 1. Persona loves a niche zone even with moderate numeric score (6.6 < 7.5)
        await store.record_watch_taste(
            "bilibili:BV1xx411c7mD",
            tname="手工",
            up_mid="3001",
            title="榫卯微缩模型",
            self_score=6.6,
            source_tag="rcmd",
            taste_reason="小巧精致很戳我",
            persona_affinity="love",
        )
        now[0] += 10.0
        # 2. Persona loves a zone with None numeric score (checks summary_text None guard!)
        await store.record_watch_taste(
            "bilibili:BV1ab411c7mE",
            tname="美食",
            up_mid="3002",
            title="深夜关东煮",
            self_score=None,
            source_tag="rcmd",
            taste_reason="冬天看太暖和了",
            persona_affinity="超爱",
        )
        now[0] += 10.0
        # 3. Persona dislikes a high-production zone (score 5.8 > 4.5, still disliked!)
        await store.record_watch_taste(
            "bilibili:BV1cd411c7mF",
            tname="硬核跑分",
            up_mid="3003",
            title="处理器参数对比",
            self_score=5.8,
            source_tag="popular",
            taste_reason="全是枯燥参数不太感冒",
            persona_affinity="dislike",
        )
        now[0] += 10.0
        # 4. Neutral affinity row (neither liked nor disliked)
        await store.record_watch_taste(
            "bilibili:BV1ef411c7mG",
            tname="日常",
            up_mid="3004",
            title="普通街拍",
            self_score=6.2,
            source_tag="rcmd",
            persona_affinity="neutral",
        )
        now[0] += 10.0
        # 5. Legacy score-only high zone (persona_affinity == "")
        await store.record_watch_taste(
            "bilibili:BV1gh411c7mH",
            tname="音乐",
            up_mid="3005",
            title="钢琴即兴演奏",
            self_score=8.6,
            source_tag="popular",
            persona_affinity="",
        )
        now[0] += 10.0
        # 6. Legacy score-only low zone (persona_affinity == "")
        await store.record_watch_taste(
            "bilibili:BV1jk411c7mJ",
            tname="水文搬运",
            up_mid="3006",
            title="营销号剪辑",
            self_score=3.2,
            source_tag="popular",
            persona_affinity="",
        )

        summary = await store.get_recent_taste_summary(days=7)
        assert summary["total_count"] == 6
        assert summary["persona_aligned_count"] == 4
        assert summary["affinity_counts"] == {
            "love": 2,
            "like": 0,
            "neutral": 1,
            "dislike": 1,
        }
        assert set(summary["liked"]) == {"手工", "美食", "音乐"}
        assert set(summary["liked_zones"]) == {"手工", "美食", "音乐"}
        assert set(summary["disliked"]) == {"硬核跑分", "水文搬运"}
        assert set(summary["disliked_zones"]) == {"硬核跑分", "水文搬运"}
        assert "偏爱：" in summary["summary_text"]
        assert "兴致偏低：" in summary["summary_text"]

        by_key = {item["media_key"]: item for item in summary["recent_items"]}
        assert by_key["bilibili:BV1xx411c7mD"]["persona_affinity"] == "love"
        assert by_key["bilibili:BV1ab411c7mE"]["persona_affinity"] == "love"
        assert by_key["bilibili:BV1cd411c7mF"]["persona_affinity"] == "dislike"
        assert by_key["bilibili:BV1ef411c7mG"]["persona_affinity"] == "neutral"
        assert by_key["bilibili:BV1gh411c7mH"]["persona_affinity"] == ""
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_get_skipped_ups_dislike_ratio_and_exempt_sources(tmp_path: Path) -> None:
    now = [200_000.0]
    store = WatchStore(tmp_path / "skip_ups.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        # 1. Autonomous UP with middling score (6.0 > 4.0) but 2/3 persona dislike -> MUST skip!
        for idx, aff in enumerate(("dislike", "dislike", "neutral")):
            now[0] += 60.0
            await store.record_watch_taste(
                f"bilibili:BV1da411c7m{idx}",
                up_mid="up_dislike",
                up_name="话痨评测",
                self_score=6.0,
                source_tag="rcmd",
                persona_affinity=aff,
            )

        # 2. Autonomous UP with middling score (6.0) and only 1/3 dislike -> must NOT skip
        for idx, aff in enumerate(("dislike", "neutral", "like")):
            now[0] += 60.0
            await store.record_watch_taste(
                f"bilibili:BV1ok411c7m{idx}",
                up_mid="up_ok",
                up_name="还不错UP",
                self_score=6.0,
                source_tag="rcmd",
                persona_affinity=aff,
            )

        # 3. User-recommended watchlist UP with 3/3 dislike -> EXEMPT (must NOT skip!)
        for idx in range(3):
            now[0] += 60.0
            await store.record_watch_taste(
                f"bilibili:BV1wl411c7m{idx}",
                up_mid="up_watchlist",
                up_name="朋友安利UP",
                self_score=3.5,
                source_tag="watchlist",
                persona_affinity="dislike",
            )

        # 4. Legacy low-score UP without persona_affinity -> still skips via score!
        for idx in range(3):
            now[0] += 60.0
            await store.record_watch_taste(
                f"bilibili:BV1lo411c7m{idx}",
                up_mid="up_low_legacy",
                up_name="水军UP",
                self_score=3.2,
                source_tag="popular",
                persona_affinity="",
            )

        skipped = await store.get_skipped_ups(window_days=14, min_videos=3, max_avg=4.0, skip_days=30)
        assert "up_dislike" in skipped
        assert skipped["up_dislike"]["skip_reason"] == "persona_dislike"
        assert skipped["up_dislike"]["dislike_count"] == 2
        assert skipped["up_dislike"]["dislike_ratio"] == pytest.approx(2.0 / 3.0, abs=1e-3)
        assert skipped["up_dislike"]["avg_score"] == pytest.approx(6.0)

        assert "up_low_legacy" in skipped
        assert skipped["up_low_legacy"]["skip_reason"] == "low_score"

        assert "up_ok" not in skipped
        assert "up_watchlist" not in skipped
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_record_and_list_replied_comments_roundtrip_and_upsert(tmp_path: Path) -> None:
    now = [300_000.0]
    store = WatchStore(tmp_path / "comments.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        ok1 = await store.record_replied_comment(
            88001,
            feed_kind="at",
            oid=54321,
            bvid="BV1xx411c7mD",
            sender_mid="10001",
            sender_name="阿泽B站",
            incoming_text="@小助手 好看",
            reply_text="哈哈这镜头配乐绝了，我也觉得很棒！",
            decision="reply",
            reason="bound_companion_user",
            companion_umo="default:FriendMessage:10001",
            bound_user_label="阿泽",
            provider_used="chat/default-llm",
        )
        assert ok1 is True

        now[0] += 30.0
        ok2 = await store.record_comment_interaction(
            88002,
            feed_kind="reply",
            oid=54321,
            bvid="BV1xx411c7mD",
            sender_mid="20002",
            sender_name="路人观众",
            incoming_text="同感",
            reply_text="谢谢共鸣呀",
            decision="reply",
            reason="public_reply",
            provider_used="chat/default-llm",
        )
        assert ok2 is True

        rows = await store.list_replied_comments(limit=10)
        assert len(rows) == 2
        # Newest first
        assert rows[0]["rpid"] == 88002
        assert rows[0]["companion_umo"] == ""
        assert rows[0]["bound_user_label"] == ""
        assert rows[0]["provider_used"] == "chat/default-llm"

        assert rows[1]["rpid"] == 88001
        assert rows[1]["companion_umo"] == "default:FriendMessage:10001"
        assert rows[1]["bound_user_label"] == "阿泽"
        assert rows[1]["provider_used"] == "chat/default-llm"

        # Upsert with blank metadata preserves existing companion_umo/bound_user_label/provider_used
        await store.record_replied_comment(
            88001,
            decision="reply",
            reason="updated_reason",
        )
        rows_after = await store.list_comment_interactions(limit=10)
        rec = next(r for r in rows_after if r["rpid"] == 88001)
        assert rec["reason"] == "updated_reason"
        assert rec["companion_umo"] == "default:FriendMessage:10001"
        assert rec["bound_user_label"] == "阿泽"
        assert rec["provider_used"] == "chat/default-llm"
    finally:
        await store.close()
