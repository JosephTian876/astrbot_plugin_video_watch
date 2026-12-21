"""Unit tests for Issues #46 & #47: store Bilibili comment-@ helpers & main.py owner LLM tools."""

from __future__ import annotations

import json
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from video_watch.models import VideoDigest
from video_watch.store import (
    BILI_COMMENT_AT_PENDING_PREF_KEY,
    WatchStore,
    normalize_bili_base_bvid,
)

TZ_SHANGHAI = timezone(timedelta(hours=8))


def _make_bili_digest(
    bvid_or_id: str,
    *,
    title: str = "测试B站视频",
    author: str = "测试UP",
    self_score: float | None = 8.8,
    mode_used: str = "keyframes_audio",
    confidence: str = "high",
    summary: str = "完整看完后的真实视频摘要内容。",
    visual_highlights: list[str] | None = None,
    spoken_points: list[str] | None = None,
    is_pure_ad: bool = False,
    cacheable: bool = True,
) -> VideoDigest:
    base = normalize_bili_base_bvid(bvid_or_id)
    return VideoDigest(
        media_id=bvid_or_id,
        platform="bilibili",
        media_type="video",
        author_name=author,
        title_or_desc=title,
        share_url=f"https://www.bilibili.com/video/{base}",
        summary=summary,
        visual_highlights=list(visual_highlights) if visual_highlights is not None else ["画面清晰生动"],
        spoken_points=list(spoken_points) if spoken_points is not None else ["讲解很细致"],
        confidence=confidence,  # type: ignore[arg-type]
        mode_used=mode_used,
        self_score=self_score,
        is_pure_ad=is_pure_ad,
        cacheable=cacheable,
    )


class _MutableClock:
    def __init__(self, ts: float) -> None:
        self.ts = ts

    def __call__(self) -> float:
        return self.ts


# ---------------------------------------------------------------------------
# 1. Store helpers: normalize, index, pending_reconcile, count, status, candidates, find
# ---------------------------------------------------------------------------


def test_normalize_bili_base_bvid_variants() -> None:
    assert normalize_bili_base_bvid("BV1Ab411c7mD") == "BV1Ab411c7mD"
    assert normalize_bili_base_bvid("bilibili:BV1Ab411c7mD") == "BV1Ab411c7mD"
    assert normalize_bili_base_bvid("bilibili:BV1Ab411c7mD:p2") == "BV1Ab411c7mD"
    assert normalize_bili_base_bvid("bv1Ab411c7mD:P12") == "BV1Ab411c7mD"
    assert (
        normalize_bili_base_bvid("https://www.bilibili.com/video/BV1Ab411c7mD/?p=3&spm=abc")
        == "BV1Ab411c7mD"
    )
    assert normalize_bili_base_bvid("【安利】BV1Ab411c7mD 超好看") == "BV1Ab411c7mD"
    assert normalize_bili_base_bvid("bilibili:av170001:p2") == "av170001"
    assert normalize_bili_base_bvid("   ") == ""


@pytest.mark.asyncio
async def test_comment_verifications_bvid_index_exists(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "watch.sqlite3")
    await store.initialize()
    try:
        conn = store._require_conn()
        async with conn.execute("PRAGMA index_list(comment_verifications)") as cur:
            rows = await cur.fetchall()
        index_names = {str(r["name"]) for r in rows}
        assert "idx_comment_verifications_bvid" in index_names
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_pending_reconcile_atomic_record_ttl_prune_and_clear(tmp_path: Path) -> None:
    clock = _MutableClock(datetime(2026, 12, 22, 10, 0, 0, tzinfo=TZ_SHANGHAI).timestamp())
    store = WatchStore(tmp_path / "watch.sqlite3", clock=clock)
    await store.initialize()
    try:
        entry = await store.record_bili_comment_at_pending_reconcile(
            bvid="bilibili:BV1Ab411c7m1:p2",
            oid=123456,
            owner_mid="90001",
            comment_prefix="这个转场太帅了",
            reason="http_timeout",
        )
        assert entry["bvid"] == "BV1Ab411c7m1"
        assert entry["oid"] == 123456
        assert entry["owner_mid"] == "90001"
        assert entry["status"] == "pending_reconcile"
        first_created = entry["created_at"]

        # Re-recording preserves original created_at while updating updated_at.
        clock.ts += 600.0
        entry2 = await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m1",
            reason="second_check",
        )
        assert entry2["created_at"] == first_created
        assert entry2["updated_at"] == clock.ts

        active = await store.get_bili_comment_at_pending_reconcile_map()
        assert "bv1ab411c7m1" in active
        assert active["bv1ab411c7m1"]["oid"] == 123456
        assert await store.get_ui_pref(BILI_COMMENT_AT_PENDING_PREF_KEY, "") != ""

        # Clearing removes entry and returns True; clearing again returns False.
        assert await store.clear_bili_comment_at_pending_reconcile("bilibili:BV1Ab411c7m1:p3") is True
        assert await store.clear_bili_comment_at_pending_reconcile("BV1Ab411c7m1") is False
        assert await store.get_bili_comment_at_pending_reconcile_map() == {}

        # TTL expiration auto-prunes and commits cleanly.
        await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m2",
            owner_mid="90001",
            ttl_seconds=3600.0,
        )
        clock.ts += 3605.0
        assert await store.get_bili_comment_at_pending_reconcile_map(ttl_seconds=3600.0) == {}
        raw_after = await store.get_ui_pref(BILI_COMMENT_AT_PENDING_PREF_KEY, "")
        assert json.loads(raw_after) == {}
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_count_bili_comment_at_today_local_midnight_and_dedup(tmp_path: Path) -> None:
    t_yesterday_late = datetime(2026, 12, 21, 23, 50, 0, tzinfo=TZ_SHANGHAI).timestamp()
    t_today_early = datetime(2026, 12, 22, 0, 20, 0, tzinfo=TZ_SHANGHAI).timestamp()
    clock = _MutableClock(t_yesterday_late)
    store = WatchStore(tmp_path / "watch.sqlite3", clock=clock)
    await store.initialize()
    try:
        # Yesterday 23:50 local: verified + pending_reconcile (both should NOT count today).
        await store.upsert_comment_verification(
            {
                "rpid": 1001,
                "oid": 11,
                "bvid": "BV1Ab411c7m0",
                "owner_mid": "90001",
                "status": "visible",
                "created_at": t_yesterday_late,
                "updated_at": t_yesterday_late,
            }
        )
        await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m9",
            owner_mid="90001",
        )

        # Advance to today 00:20 local (only 30 min later, still within rolling 24h!).
        clock.ts = t_today_early
        assert await store.count_comment_verifications_today() == 1  # legacy rolling 24h preserved
        assert await store.count_bili_comment_at_today(tz_name="Asia/Shanghai") == 0

        # Today: verified BV1, duplicate pending BV1 (must not double-count), failed BV2 (excluded),
        # and distinct pending BV3 (included when include_pending_reconcile=True).
        await store.upsert_comment_verification(
            {
                "rpid": 2001,
                "oid": 21,
                "bvid": "BV1Ab411c7m1",
                "owner_mid": "90001",
                "status": "visible",
                "created_at": t_today_early,
                "updated_at": t_today_early,
            }
        )
        await store.upsert_comment_verification(
            {
                "rpid": 2002,
                "oid": 22,
                "bvid": "BV1Ab411c7m2",
                "owner_mid": "90001",
                "status": "failed",
                "created_at": t_today_early,
                "updated_at": t_today_early,
            }
        )
        await store.record_bili_comment_at_pending_reconcile(
            bvid="bilibili:BV1Ab411c7m1:p2",
            owner_mid="90001",
        )
        await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m3",
            owner_mid="90001",
        )

        assert await store.count_bili_comment_at_today(tz_name="Asia/Shanghai") == 2
        assert (
            await store.count_bili_comment_at_today(
                tz_name="Asia/Shanghai", include_pending_reconcile=False
            )
            == 1
        )
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_get_bili_comment_at_status_three_layers_and_multipage(tmp_path: Path) -> None:
    clock = _MutableClock(datetime(2026, 12, 22, 12, 0, 0, tzinfo=TZ_SHANGHAI).timestamp())
    store = WatchStore(tmp_path / "watch.sqlite3", clock=clock)
    await store.initialize()
    try:
        # Clean video has all flags False.
        clean = await store.get_bili_comment_at_status("bilibili:BV1Ab411c7m1:p2")
        assert set(clean.keys()) == {
            "base_bvid",
            "already_commented",
            "pending_reconcile",
            "already_shared",
            "rpid",
            "verification_status",
            "shared_at",
            "share_count",
        }
        assert clean["base_bvid"] == "BV1Ab411c7m1"
        assert clean["already_commented"] is False
        assert clean["pending_reconcile"] is False
        assert clean["already_shared"] is False

        # Layer 1: failed verification does NOT count as already_commented.
        await store.upsert_comment_verification(
            {
                "rpid": 3001,
                "oid": 31,
                "bvid": "BV1Ab411c7m1",
                "owner_mid": "90001",
                "status": "failed",
            }
        )
        st_fail = await store.get_bili_comment_at_status("BV1Ab411c7m1", owner_mid="90001")
        assert st_fail["already_commented"] is False

        # Non-failed verification marks already_commented across :pN.
        await store.upsert_comment_verification(
            {
                "rpid": 3002,
                "oid": 31,
                "bvid": "BV1Ab411c7m1",
                "owner_mid": "90001",
                "status": "visible",
            }
        )
        st_cv = await store.get_bili_comment_at_status("bilibili:BV1Ab411c7m1:p3", owner_mid="90001")
        assert st_cv["already_commented"] is True
        assert st_cv["rpid"] == 3002
        assert st_cv["verification_status"] == "visible"

        # Layer 2: pending_reconcile detected across :pN.
        await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m2",
            owner_mid="90001",
        )
        st_pend = await store.get_bili_comment_at_status("bilibili:BV1Ab411c7m2:p2", owner_mid="90001")
        assert st_pend["pending_reconcile"] is True
        assert st_pend["already_commented"] is False
        assert st_pend["verification_status"] == "pending_reconcile"

        # Layer 3: sharing P1 marks already_shared when checking P2 or base BVID.
        d_p1 = _make_bili_digest("BV1Ab411c7m3:p1", title="分P合集P1", self_score=9.0)
        await store.mark_watched("bilibili:BV1Ab411c7m3:p1", d_p1, platform="bilibili")
        await store.mark_shared("bilibili:BV1Ab411c7m3:p1", platform="bilibili", digest=d_p1)
        st_shared = await store.get_bili_comment_at_status("bilibili:BV1Ab411c7m3:p2")
        assert st_shared["already_shared"] is True
        assert st_shared["share_count"] == 1
        assert st_shared["shared_at"] is not None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_list_bili_comment_at_candidates_filters_merges_and_orders(tmp_path: Path) -> None:
    t_yesterday = datetime(2026, 12, 21, 23, 50, 0, tzinfo=TZ_SHANGHAI).timestamp()
    t_today_1 = datetime(2026, 12, 22, 9, 0, 0, tzinfo=TZ_SHANGHAI).timestamp()
    t_today_2 = datetime(2026, 12, 22, 11, 0, 0, tzinfo=TZ_SHANGHAI).timestamp()
    t_today_3 = datetime(2026, 12, 22, 13, 0, 0, tzinfo=TZ_SHANGHAI).timestamp()

    clock = _MutableClock(t_yesterday)
    store = WatchStore(tmp_path / "watch.sqlite3", clock=clock)
    await store.initialize()
    try:
        # 1. Yesterday high-score video (excluded for recent_days=1, included for recent_days=2).
        await store.mark_watched(
            "bilibili:BV1Ab411c7m0",
            _make_bili_digest("BV1Ab411c7m0", title="昨天的宝藏视频", self_score=9.5),
            platform="bilibili",
        )

        # 2. Cross-page shared exclusion: P1 shared yesterday, P2 watched today.
        d_cross_p1 = _make_bili_digest("BV1Ab411c7m6:p1", title="跨页已分享P1", self_score=8.5)
        await store.mark_watched("bilibili:BV1Ab411c7m6:p1", d_cross_p1, platform="bilibili")
        await store.mark_shared("bilibili:BV1Ab411c7m6:p1", platform="bilibili", digest=d_cross_p1)

        # Move to today.
        clock.ts = t_today_1
        # P2 of already-shared BV1Ab411c7m6 -> must still be excluded when exclude_shared=True!
        await store.mark_watched(
            "bilibili:BV1Ab411c7m6:p2",
            _make_bili_digest("BV1Ab411c7m6:p2", title="跨页已分享P2", self_score=9.4),
            platform="bilibili",
        )

        # Multi-page unshared BV1Ab411c7m1: P1 (7.8) and P2 (9.2) -> merge to P2 (9.2).
        await store.mark_watched(
            "bilibili:BV1Ab411c7m1:p1",
            _make_bili_digest("BV1Ab411c7m1:p1", title="多P视频P1", self_score=7.8),
            platform="bilibili",
        )
        await store.mark_watched(
            "bilibili:BV1Ab411c7m1:p2",
            _make_bili_digest("BV1Ab411c7m1:p2", title="多P视频P2", self_score=9.2),
            platform="bilibili",
        )

        # Pure metadata_only video -> excluded.
        await store.mark_watched(
            "bilibili:BV1Ab411c7m2",
            _make_bili_digest(
                "BV1Ab411c7m2",
                title="纯元数据退化",
                self_score=9.9,
                mode_used="metadata_only",
                confidence="metadata_only",
            ),
            platform="bilibili",
        )

        # Empty-substance digest -> excluded.
        await store.mark_watched(
            "bilibili:BV1Ab411c7m3",
            _make_bili_digest(
                "BV1Ab411c7m3",
                title="空摘要记录",
                self_score=9.8,
                summary="",
                visual_highlights=[],
                spoken_points=[],
            ),
            platform="bilibili",
        )

        # Already verified comment on BV1Ab411c7m4 -> excluded.
        await store.mark_watched(
            "bilibili:BV1Ab411c7m4",
            _make_bili_digest("BV1Ab411c7m4", title="已发评视频", self_score=9.7),
            platform="bilibili",
        )
        await store.upsert_comment_verification(
            {
                "rpid": 4001,
                "oid": 41,
                "bvid": "BV1Ab411c7m4",
                "owner_mid": "90001",
                "status": "visible",
            }
        )

        # Pending reconcile on BV1Ab411c7m5 -> excluded.
        await store.mark_watched(
            "bilibili:BV1Ab411c7m5",
            _make_bili_digest("BV1Ab411c7m5", title="待对账视频", self_score=9.6),
            platform="bilibili",
        )
        await store.record_bili_comment_at_pending_reconcile(
            bvid="BV1Ab411c7m5",
            owner_mid="90001",
        )

        # Digest without self_score, backed by watch_taste.self_score = 8.4 -> included!
        clock.ts = t_today_2
        await store.mark_watched(
            "bilibili:BV1Ab411c7m7",
            _make_bili_digest("BV1Ab411c7m7", title="口味表补分视频", self_score=None),
            platform="bilibili",
        )
        await store.record_watch_taste(
            media_key="bilibili:BV1Ab411c7m7",
            platform="bilibili",
            title="口味表补分视频",
            self_score=8.4,
        )

        # Low-score video (5.5) -> excluded by min_score=6.5.
        clock.ts = t_today_3
        await store.mark_watched(
            "bilibili:BV1Ab411c7m8",
            _make_bili_digest("BV1Ab411c7m8", title="低分视频", self_score=5.5),
            platform="bilibili",
        )

        # Non-Bilibili (Douyin) video -> excluded.
        await store.mark_watched(
            "douyin:7441122334455667788",
            VideoDigest(
                media_id="7441122334455667788",
                platform="douyin",
                media_type="video",
                author_name="抖音作者",
                title_or_desc="抖音高分视频",
                summary="抖音摘要",
                visual_highlights=["画面"],
                confidence="high",
                mode_used="keyframes_audio",
                self_score=9.9,
            ),
            platform="douyin",
        )

        today_cands = await store.list_bili_comment_at_candidates(
            recent_days=1,
            min_score=6.5,
            limit=10,
            tz_name="Asia/Shanghai",
            owner_mid="90001",
        )
        assert [c["base_bvid"] for c in today_cands] == ["BV1Ab411c7m1", "BV1Ab411c7m7"]
        assert today_cands[0]["media_key"] == "bilibili:BV1Ab411c7m1:p2"
        assert today_cands[0]["self_score"] == pytest.approx(9.2)
        assert today_cands[1]["self_score"] == pytest.approx(8.4)
        assert today_cands[1]["digest_dict"]["self_score"] == pytest.approx(8.4)
        assert set(today_cands[0].keys()) == {
            "media_key",
            "media_id",
            "base_bvid",
            "title",
            "author_name",
            "share_url",
            "self_score",
            "mode_used",
            "digest_dict",
            "watched_at",
            "updated_at",
            "share_count",
            "shared_at",
        }

        # recent_days=2 brings in yesterday's 9.5 video at index 0.
        two_day_cands = await store.list_bili_comment_at_candidates(
            recent_days=2,
            min_score=6.5,
            limit=10,
            tz_name="Asia/Shanghai",
            owner_mid="90001",
        )
        assert [c["base_bvid"] for c in two_day_cands] == [
            "BV1Ab411c7m0",
            "BV1Ab411c7m1",
            "BV1Ab411c7m7",
        ]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_find_watched_bili_video_exact_bvid_metadata_and_title(tmp_path: Path) -> None:
    clock = _MutableClock(datetime(2026, 12, 22, 15, 0, 0, tzinfo=TZ_SHANGHAI).timestamp())
    store = WatchStore(tmp_path / "watch.sqlite3", clock=clock)
    await store.initialize()
    try:
        await store.mark_watched(
            "bilibili:BV1Ab411c7m1:p1",
            _make_bili_digest("BV1Ab411c7m1:p1", title="猫咪烘焙100%教程_第一期", self_score=7.5),
            platform="bilibili",
        )
        clock.ts += 60.0
        await store.mark_watched(
            "bilibili:BV1Ab411c7m1:p2",
            _make_bili_digest("BV1Ab411c7m1:p2", title="猫咪烘焙100%教程_第二期", self_score=9.1),
            platform="bilibili",
        )
        clock.ts += 60.0
        await store.mark_watched(
            "bilibili:BV1Ab411c7m2",
            _make_bili_digest(
                "BV1Ab411c7m2",
                title="仅元数据视频",
                self_score=8.0,
                mode_used="metadata_only",
                confidence="metadata_only",
            ),
            platform="bilibili",
        )

        # Exact media_key keeps requested page.
        hit_p1 = await store.find_watched_bili_video("bilibili:BV1Ab411c7m1:p1")
        assert hit_p1 is not None
        assert hit_p1["media_key"] == "bilibili:BV1Ab411c7m1:p1"
        assert hit_p1["state"] == "watched"

        # Base BVID / URL prefers highest score page (:p2).
        hit_url = await store.find_watched_bili_video("https://www.bilibili.com/video/BV1Ab411c7m1/")
        assert hit_url is not None
        assert hit_url["media_key"] == "bilibili:BV1Ab411c7m1:p2"
        assert hit_url["base_bvid"] == "BV1Ab411c7m1"

        # metadata_only row is returned intact so caller can emit metadata_only_not_supported.
        hit_meta = await store.find_watched_bili_video("BV1Ab411c7m2")
        assert hit_meta is not None
        assert hit_meta["mode_used"] == "metadata_only"

        # Title substring match escapes SQL LIKE wildcards (% / _) and picks newest match.
        hit_title = await store.find_watched_bili_video("100%教程_")
        assert hit_title is not None
        assert hit_title["media_key"] == "bilibili:BV1Ab411c7m1:p2"

        # Unwatched video returns None.
        assert await store.find_watched_bili_video("BV1Ab411c7mZ") is None
        assert await store.find_watched_bili_video("不存在的标题") is None
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 2. main.py strict private-chat check & Tools #7/#8 contracts
# ---------------------------------------------------------------------------


def _make_event(
    *,
    sender_id: str = "10001",
    umo: str = "aiocqhttp:FriendMessage:10001",
    is_private: bool | None = True,
    group_id: str = "",
    is_admin: bool = False,
    msg_group_id: str = "",
) -> Any:
    evt = types.SimpleNamespace(
        unified_msg_origin=umo,
        message_obj=types.SimpleNamespace(
            group_id=msg_group_id,
            sender=types.SimpleNamespace(user_id=sender_id),
        ),
        get_sender_id=lambda: sender_id,
        get_group_id=lambda: group_id,
        is_admin=lambda: is_admin,
    )
    if is_private is not None:
        evt.is_private_chat = lambda: is_private
    return evt


def test_is_strict_private_chat_fail_closed_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)
    check = plugin_main._is_strict_private_chat

    # Positive private chat
    assert check(_make_event(is_private=True, umo="aiocqhttp:FriendMessage:10001")) is True
    assert check(_make_event(is_private=None, umo="aiocqhttp:FriendMessage:10001")) is True
    assert check(_make_event(is_private=None, umo="telegram:PrivateMessage:10001")) is True

    # Negative group/guild/channel signals always win even if is_private_chat() claims True
    assert check(_make_event(is_private=True, group_id="88888", umo="aiocqhttp:FriendMessage:10001")) is False
    assert check(_make_event(is_private=True, msg_group_id="88888", umo="aiocqhttp:FriendMessage:10001")) is False
    assert check(_make_event(is_private=True, umo="aiocqhttp:GroupMessage:88888")) is False
    assert check(_make_event(is_private=True, umo="discord:GuildMessage:777")) is False
    assert check(_make_event(is_private=False, umo="aiocqhttp:FriendMessage:10001")) is False

    # Fail-closed on ambiguous events lacking is_private_chat & lacking private UMO marker
    assert check(_make_event(is_private=None, umo="")) is False
    assert check(_make_event(is_private=None, umo="custom:room:my_private_group")) is False


def _make_stub_plugin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    bridge: Any,
    proactive: Any,
) -> Any:
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)
    plugin = plugin_main.VideoWatchPlugin.__new__(plugin_main.VideoWatchPlugin)

    async def _noop_init() -> None:
        return None

    plugin._ensure_initialized = _noop_init
    plugin.bridge = bridge
    plugin.proactive = proactive
    return plugin


@pytest.mark.asyncio
async def test_video_comment_at_owner_auth_args_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeBridge:
        def __init__(self, result: tuple[bool, str]) -> None:
            self.result = result
            self.seen: list[dict[str, Any]] = []

        def verify_private_owner_access(self, **kwargs: Any) -> tuple[bool, str]:
            self.seen.append(kwargs)
            return self.result

    class _FakeProactive:
        def __init__(self, *, should_raise: bool = False) -> None:
            self.should_raise = should_raise

        async def comment_at_owner_from_chat(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            if self.should_raise:
                raise RuntimeError("boom_comment")
            return {
                "ok": True,
                "status": "sent",
                "reason": "ok",
                "bvid": "BV1Ab411c7m1",
                "media_key": "bilibili:BV1Ab411c7m1",
                "title": "好片测试",
                "share_url": "https://www.bilibili.com/video/BV1Ab411c7m1",
                "self_score": 9.1,
                "comment_text": "这个镜头太绝了 @主人",
                "rpid": 556677,
                "verification_status": "visible",
                "pending_reconcile": False,
                "dry_run": kwargs["dry_run"],
                "candidates_checked": 3,
                "remaining_daily_quota": 2,
            }

    # 1. Group chat denied without calling proactive
    bridge_ok = _FakeBridge((True, "core_owner"))
    plugin = _make_stub_plugin(monkeypatch, tmp_path, bridge=bridge_ok, proactive=_FakeProactive())
    grp_evt = _make_event(is_private=False, group_id="99999", umo="aiocqhttp:GroupMessage:99999")
    raw_grp = await plugin.video_comment_at_owner(grp_evt)
    parsed_grp = json.loads(raw_grp)
    assert parsed_grp["ok"] is False
    assert parsed_grp["status"] == "denied"
    assert parsed_grp["reason"] == "private_chat_required"
    assert calls == []

    # 2. Unauthorized private stranger denied without calling proactive
    bridge_deny = _FakeBridge((False, "not_authorized_owner"))
    plugin.bridge = bridge_deny
    stranger_evt = _make_event(sender_id="20002", is_private=True, umo="aiocqhttp:FriendMessage:20002")
    raw_stranger = await plugin.video_comment_at_owner(stranger_evt)
    parsed_stranger = json.loads(raw_stranger)
    assert parsed_stranger["ok"] is False
    assert parsed_stranger["status"] == "denied"
    assert parsed_stranger["reason"] == "not_authorized_owner"
    assert len(bridge_deny.seen) == 1
    assert bridge_deny.seen[0]["sender_id"] == "20002"
    assert bridge_deny.seen[0]["is_private"] is True
    assert calls == []

    # 3. Authorized owner private chat forwards exact normalized kwargs
    plugin.bridge = bridge_ok
    owner_evt = _make_event(sender_id="10001", is_private=True, umo="aiocqhttp:FriendMessage:10001")
    raw_ok = await plugin.video_comment_at_owner(
        owner_evt,
        video="  BV1Ab411c7m1  ",
        recent_days=99,
        min_score=0.0,
        comment="  太喜欢这段配乐了  ",
        dry_run="true",  # type: ignore[arg-type]
    )
    parsed_ok = json.loads(raw_ok)
    assert parsed_ok["ok"] is True
    assert parsed_ok["status"] == "sent"
    assert parsed_ok["bvid"] == "BV1Ab411c7m1"
    assert calls[-1] == {
        "video": "BV1Ab411c7m1",
        "recent_days": 30,
        "min_score": None,
        "comment": "太喜欢这段配乐了",
        "dry_run": True,
        "ignore_foreground_busy": True,
    }

    # 4. Positive min_score passes through cleanly
    await plugin.video_comment_at_owner(owner_evt, recent_days=3, min_score=8.5)
    assert calls[-1]["recent_days"] == 3
    assert calls[-1]["min_score"] == pytest.approx(8.5)
    assert calls[-1]["dry_run"] is False

    # 5. Exception returns structured error JSON
    plugin.proactive = _FakeProactive(should_raise=True)
    raw_err = await plugin.video_comment_at_owner(owner_evt)
    parsed_err = json.loads(raw_err)
    assert parsed_err["ok"] is False
    assert parsed_err["status"] == "error"
    assert parsed_err["reason"] == "tool_exception"
    assert "boom_comment" in parsed_err["message"]


@pytest.mark.asyncio
async def test_video_proactive_browse_auth_validation_and_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeBridge:
        def __init__(self, result: tuple[bool, str]) -> None:
            self.result = result

        def verify_private_owner_access(self, **_kwargs: Any) -> tuple[bool, str]:
            return self.result

    class _FakeRunResult:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def to_tool_dict(self) -> dict[str, Any]:
            return dict(self._payload)

    class _FakeProactive:
        def __init__(self, payload: dict[str, Any] | None = None, *, should_raise: bool = False) -> None:
            self.payload = payload or {}
            self.should_raise = should_raise

        async def run_once(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if self.should_raise:
                raise RuntimeError("boom_browse")
            return _FakeRunResult(self.payload)

    plugin = _make_stub_plugin(
        monkeypatch,
        tmp_path,
        bridge=_FakeBridge((True, "core_owner")),
        proactive=_FakeProactive(
            {
                "ok": True,
                "status": "watched_silent",
                "reason": "channel_none",
                "retry_after_seconds": 0,
                "watched_count": 1,
                "shared_count": 0,
                "items": [
                    {
                        "platform": "bilibili",
                        "media_key": "bilibili:BV1Ab411c7m1",
                        "title": "手工木作记录",
                        "author_name": "匠人UP",
                        "share_url": "https://www.bilibili.com/video/BV1Ab411c7m1",
                        "self_score": 8.9,
                        "taste_reason": "节奏舒缓治愈",
                        "impression": "看完心情很平静",
                        "shared_channels": [],
                    }
                ],
                "share_outcome": {},
                "role_decision": {"allow_share": True},
                "notes": ["仅看片不外发"],
            }
        ),
    )

    # 1. Group chat denied
    grp_evt = _make_event(is_private=False, group_id="77777", umo="aiocqhttp:GroupMessage:77777")
    parsed_grp = json.loads(await plugin.video_proactive_browse(grp_evt))
    assert parsed_grp["ok"] is False
    assert parsed_grp["status"] == "denied"
    assert parsed_grp["reason"] == "private_chat_required"
    assert calls == []

    # 2. Invalid platform & invalid channel rejected cleanly before run_once
    owner_evt = _make_event(sender_id="10001", is_private=True, umo="aiocqhttp:FriendMessage:10001")
    bad_plat = json.loads(await plugin.video_proactive_browse(owner_evt, platform="youtube"))
    assert bad_plat["ok"] is False
    assert bad_plat["status"] == "invalid_argument"
    assert bad_plat["reason"] == "invalid_platform"

    bad_chan = json.loads(await plugin.video_proactive_browse(owner_evt, channel="wechat"))
    assert bad_chan["ok"] is False
    assert bad_chan["status"] == "invalid_argument"
    assert bad_chan["reason"] == "invalid_channel"
    assert calls == []

    # 3. Authorized owner call passes exact locked kwargs and returns to_tool_dict JSON
    raw_ok = await plugin.video_proactive_browse(
        owner_evt,
        keyword="  手工木作  ",
        platform="BILIBILI",
        channel="NONE",
        dry_run=False,
    )
    parsed_ok = json.loads(raw_ok)
    assert parsed_ok["ok"] is True
    assert parsed_ok["status"] == "watched_silent"
    assert parsed_ok["platform"] == "bilibili"
    assert parsed_ok["channel"] == "none"
    assert parsed_ok["keyword"] == "手工木作"
    assert parsed_ok["watched_count"] == 1
    assert parsed_ok["items"][0]["media_key"] == "bilibili:BV1Ab411c7m1"
    assert calls[-1] == {
        "keyword": "手工木作",
        "platform_filter": "bilibili",
        "channel_override": "none",
        "dry_run": False,
        "respect_min_gap": True,
        "fail_fast_if_busy": True,
        "bypass_browse_gate": True,
        "ignore_foreground_busy": True,
        "bypass_role_gate": False,
        "is_background": False,
    }

    # 4. Busy / exception handling returns structured JSON
    plugin.proactive = _FakeProactive(should_raise=True)
    parsed_err = json.loads(await plugin.video_proactive_browse(owner_evt))
    assert parsed_err["ok"] is False
    assert parsed_err["status"] == "error"
    assert parsed_err["reason"] == "tool_exception"
    assert "boom_browse" in parsed_err["message"]
