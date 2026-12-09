"""v1.2.1 regression tests for role_gate, bridge, reactive, store, and comment_client bugfixes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import types
from typing import Any

import pytest

from video_watch.companion.bridge import (
    CompanionBridge,
    CompanionBridgeConfig,
    ShareTargetOutcome,
)
from video_watch.companion.reactive import (
    SESSION_SHARE_FOLLOWUP_HEADER,
    ReactiveConfig,
    VideoWatchService,
)
from video_watch.companion.role_gate import (
    DEFAULT_JUDGE_TIMEOUT_S,
    RoleBrowseGate,
    RoleGateConfig,
)
from video_watch.models import MediaRef, VideoAuthor, VideoDigest, VideoMedia, WatchConfig
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.comment_client import (
    BilibiliCommentClient,
    CommentInboxItem,
)
from video_watch.store import WatchStore, _local_tzinfo
from tests.test_role_gate import (
    _FakeCompanionHarness,
    _FakeLLMContext,
    _install_fake_v2_modules,
    _sample_digest,
)


# ---------------------------------------------------------------------------
# 1. RoleGate: Fail-Closed When Companion Loaded + Timeout Default & Logging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_gate_fail_closed_when_companion_installed_but_snapshot_fails_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_JUDGE_TIMEOUT_S == 25.0
    assert RoleGateConfig().judge_timeout_s == 25.0

    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)

    ctx = _FakeLLMContext([])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())

    async def _boom_snapshot(**_kw: Any) -> Any:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(bridge, "collect_role_context_snapshot", _boom_snapshot)
    gate = RoleBrowseGate(
        bridge,
        context=ctx,
        config=RoleGateConfig(fail_closed_when_companion_connected=True),
    )

    # Browse gate MUST fail-closed (never standalone fail-open!) when companion IS installed
    dec_browse = await gate.evaluate()
    assert dec_browse.tier == "fallback_closed"
    assert dec_browse.allow_browse is False
    assert dec_browse.allow_share is False
    assert dec_browse.share_count_hint == 0

    # Comment gate MUST also fail-closed when snapshot returns None while companion IS installed
    async def _none_snapshot(**_kw: Any) -> Any:
        return None

    monkeypatch.setattr(bridge, "collect_role_context_snapshot", _none_snapshot)
    dec_comment = await gate.evaluate_comment_interaction(pending_count=2)
    assert dec_comment.tier == "fallback_closed"
    assert dec_comment.allow_reply is False
    assert dec_comment.max_replies_this_round == 0

    # When companion is truly NOT installed -> standalone fail-open still works
    monkeypatch.setattr(bridge, "discover_api", lambda: (None, "none", ""))
    dec_standalone_browse = await gate.evaluate()
    assert dec_standalone_browse.tier == "standalone"
    assert dec_standalone_browse.allow_browse is True
    dec_standalone_comment = await gate.evaluate_comment_interaction(pending_count=1)
    assert dec_standalone_comment.tier == "standalone"
    assert dec_standalone_comment.allow_reply is True

    # TimeoutError (which has empty str()) logs exception class name explicitly
    from video_watch.companion import role_gate as role_gate_mod

    harness.mount(monkeypatch)
    bridge2 = CompanionBridge(_FakeLLMContext([asyncio.TimeoutError()]), CompanionBridgeConfig())
    gate2 = RoleBrowseGate(bridge2, context=bridge2.context, config=RoleGateConfig())
    warnings_logged: list[str] = []

    def _capture_warning(msg: Any, *args: Any, **_kw: Any) -> None:
        warnings_logged.append((str(msg) % args) if args else str(msg))

    monkeypatch.setattr(role_gate_mod.logger, "warning", _capture_warning)
    dec_to = await gate2.evaluate(force_fresh=True)
    assert dec_to.tier == "fallback_closed"
    assert any("TimeoutError" in entry for entry in warnings_logged)
    harness.runtime.close()


# ---------------------------------------------------------------------------
# 2. Bridge: Unified W2+W3 Daily Cap, Combined Watch+Comment Pool, Safe Int & Redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_unified_w2_w3_daily_cap_combined_pools_cap_zero_and_activities_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)
    bridge = CompanionBridge(None, CompanionBridgeConfig())

    d1 = _sample_digest("bilibili", "BV1cap0000001", "第一条视频")
    d2 = _sample_digest("bilibili", "BV1cap0000002", "第二条视频")
    c1 = CommentInboxItem(
        feed_kind="at",
        rpid=888001,
        oid=777001,
        reply_type=1,
        root_id=0,
        parent_id=0,
        business_id=1,
        bvid="BV1cap0000001",
        title="第一条视频",
        sender_mid="200002",
        sender_name="好友",
        content="@小汐 好看！",
    )
    c2 = CommentInboxItem(
        feed_kind="reply",
        rpid=888002,
        oid=777002,
        reply_type=1,
        root_id=0,
        parent_id=0,
        business_id=1,
        bvid="BV1cap0000002",
        title="第二条视频",
        sender_mid="200002",
        sender_name="好友",
        content="我也喜欢！",
    )

    # cap=0 disables BOTH W2 and W3 cleanly
    r_zero_w = await bridge.record_watch_to_companion(d1, silent=True, daily_activity_cap=0)
    assert r_zero_w["w2_pushed"] is False
    assert r_zero_w["w3_recorded"] is False
    assert r_zero_w["w3_status"] == "cap_disabled"
    r_zero_c = await bridge.record_comment_interaction_to_companion(c1, "谢谢呀", daily_activity_cap=0)
    assert r_zero_c["w2_pushed"] is False
    assert r_zero_c["w3_recorded"] is False
    assert r_zero_c["w3_status"] == "cap_disabled"
    assert len(harness.memory_push.records) == 0

    # Combined watch + comment pool with cap=2: 1 watch + 1 comment = 2/2, then 3rd blocked!
    r_w1 = await bridge.record_watch_to_companion(d1, silent=True, daily_activity_cap=2)
    assert r_w1["w2_pushed"] is True and r_w1["w3_recorded"] is True
    r_c1 = await bridge.record_comment_interaction_to_companion(c1, "谢谢呀", daily_activity_cap=2)
    assert r_c1["w2_pushed"] is True and r_c1["w3_recorded"] is True
    assert len(harness.memory_push.records) == 2
    assert len(harness.role_life.activities) == 2

    # Both a 2nd watch AND a 2nd comment now hit the unified cap=2 (neither pushes W2 or W3!)
    r_w2 = await bridge.record_watch_to_companion(d2, silent=True, daily_activity_cap=2)
    assert r_w2["w2_pushed"] is False
    assert r_w2["w3_recorded"] is False
    assert r_w2["w3_status"] == "daily_cap_reached"
    r_c2 = await bridge.record_comment_interaction_to_companion(c2, "同感！", daily_activity_cap=2)
    assert r_c2["w2_pushed"] is False
    assert r_c2["w3_recorded"] is False
    assert r_c2["w3_status"] == "daily_cap_reached"
    assert len(harness.memory_push.records) == 2

    # Fallback when role_life ONLY provides `activities_for_role` (no `recent_activities_for_role`)
    # on a fresh bridge instance (testing persistent fallback counting)
    class _LegacyRoleLife:
        def __init__(self, acts: dict[str, Any]) -> None:
            self._acts = acts

        def activities_for_role(self, _owner: Any, *, state: Any = None, limit: int = 100) -> list[Any]:
            return list(self._acts.values())[:limit]

    harness.application.role_life = _LegacyRoleLife(harness.role_life.activities)
    bridge_fresh = CompanionBridge(None, CompanionBridgeConfig())
    r_c2_legacy = await bridge_fresh.record_comment_interaction_to_companion(
        c2, "测试兜底计数", daily_activity_cap=2
    )
    assert r_c2_legacy["w2_pushed"] is False
    assert r_c2_legacy["w3_status"] == "daily_cap_reached"

    # W2-only host (role_life=None) still enforces in-process daily cap=1
    harness.application.role_life = None
    harness.memory_push.records.clear()
    bridge_w2_only = CompanionBridge(None, CompanionBridgeConfig())
    rw_a = await bridge_w2_only.record_watch_to_companion(d1, silent=True, daily_activity_cap=1)
    rw_b = await bridge_w2_only.record_watch_to_companion(d2, silent=True, daily_activity_cap=1)
    assert rw_a["w2_pushed"] is True
    assert rw_b["w2_pushed"] is False
    assert rw_b["w3_status"] == "daily_cap_reached"
    assert len(harness.memory_push.records) == 1
    harness.runtime.close()


def test_bridge_official_snapshot_safe_int_and_share_target_user_id_redaction() -> None:
    bridge = CompanionBridge(None, CompanionBridgeConfig())
    adapted = bridge._adapt_official_role_context_snapshot(
        {
            "schema": "companion.role-context-snapshot.v1",
            "captured_at": "2026-06-15T07:30:00Z",
            "timezone": "Asia/Shanghai",
            "role_state": {"state": "saved", "energy": 80},
            "proactive_status": {
                "daily_used": "not_an_int",
                "daily_limit": "NaN",
                "unanswered_proactive_count": "oops",
                "share_channel_available": True,
            },
        },
        chosen_uid="u_test_1",
        version="7.6.0",
    )
    assert adapted is not None
    assert adapted.chat_context["companion_daily_used"] == 0
    assert adapted.chat_context["companion_daily_limit"] == 0
    assert adapted.chat_context["unanswered_proactive_count"] == 0

    outcome = ShareTargetOutcome(
        target_redacted="u_***1",
        channel="private_companion",
        accepted=True,
        contact_id="ct-123",
        target_user_id="raw_secret_uid_999",
    )
    assert outcome.target_user_id == "raw_secret_uid_999"
    serialized = outcome.to_dict()
    assert "target_user_id" not in serialized
    assert "raw_secret_uid_999" not in str(serialized)


# ---------------------------------------------------------------------------
# 3. Reactive: Post-Resolution Dedup & Turn-2+ Per-Session Follow-Up Continuity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reactive_post_resolution_dedup_and_turn2_session_share_followup(
    tmp_path: Path,
) -> None:
    clock = [1_750_000_000.0]
    store = WatchStore(tmp_path / "reac_v121.sqlite3", clock=lambda: clock[0])
    await store.initialize()

    try:
        class _DualRefBiliHttp:
            def __init__(self) -> None:
                self.fail_next = False

            async def resolve_ref(self, ref: MediaRef | str) -> MediaRef:
                raw = ref.raw_url if isinstance(ref, MediaRef) else str(ref)
                # Both b23.tv shortlink and direct BV resolve to the exact same BV1GJ411x7h7!
                return MediaRef(
                    platform="bilibili",
                    raw_url=raw,
                    media_id="BV1GJ411x7h7",
                    media_hint="video",
                )

            async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
                if self.fail_next:
                    raise RuntimeError("temporary network glitch")
                return VideoMedia(
                    platform="bilibili",
                    media_id="BV1GJ411x7h7",
                    bvid="BV1GJ411x7h7",
                    title="橘猫窗台伸懒腰",
                    author=VideoAuthor(uid="u_cat", nickname="橘猫日记"),
                    video_urls=["https://example.invalid/cat.mp4"],
                )

            async def download_video(self, _media: VideoMedia, dst: Path, **_kw: Any) -> Path:
                dst.write_bytes(b"fake-mp4")
                return dst

        class _StubUnderstand:
            async def understand(self, media: VideoMedia, **_kw: Any) -> VideoDigest:
                return VideoDigest(
                    platform="bilibili",
                    media_id=media.media_id,
                    author_name=media.author.nickname,
                    title_or_desc=media.title,
                    share_url=f"https://www.bilibili.com/video/{media.media_id}",
                    summary="一只胖橘猫在阳台打哈欠翻肚皮。",
                    impression="特别治愈可爱。",
                    confidence="high",
                    mode_used="native_video",
                )

        bili_http = _DualRefBiliHttp()
        svc = VideoWatchService(
            context=None,
            http_transport=None,  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili_http,  # type: ignore[arg-type]
            understand_engine=_StubUnderstand(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "work")),
            reactive_config=ReactiveConfig(
                inject_keyframes_to_chat=False,
                inject_recent_browse_memory=False,
            ),
            thumb_cache_dir=tmp_path / "thumbs",
        )

        # Turn 0: Failed watch gets recorded in session memory
        bili_http.fail_next = True
        ev_fail = types.SimpleNamespace(
            message_str="看看这个 https://b23.tv/mockcat1",
            unified_msg_origin="default:FriendMessage:u_sess_1",
            get_group_id=lambda: None,
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req_fail = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_fail, req_fail)
        assert len(req_fail.extra_user_content_parts) == 1

        # Turn 1: Same user sends BOTH shortlink + direct BV in one message -> post-resolution dedup yields 1 result!
        bili_http.fail_next = False
        clock[0] += 30.0
        ev_t1 = types.SimpleNamespace(
            message_str="重发一下 https://b23.tv/mockcat1 和 https://www.bilibili.com/video/BV1GJ411x7h7",
            unified_msg_origin="default:FriendMessage:u_sess_1",
            get_group_id=lambda: None,
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req_t1 = types.SimpleNamespace(extra_user_content_parts=[])
        res_t1 = await svc.handle_llm_request(ev_t1, req_t1)
        assert len(res_t1) == 1
        t1_text = (
            req_t1.extra_user_content_parts[0]["text"]
            if isinstance(req_t1.extra_user_content_parts[0], dict)
            else req_t1.extra_user_content_parts[0].text
        )
        assert "--- 作品 1" in t1_text
        assert "--- 作品 2" not in t1_text

        # Turn 2 (2 min later, no URL): injects session follow-up reminder (superseding earlier failure!)
        clock[0] += 120.0
        ev_t2 = types.SimpleNamespace(
            message_str="你觉得它第10秒那个动作可爱吗？",
            unified_msg_origin="default:FriendMessage:u_sess_1",
            get_group_id=lambda: None,
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req_t2 = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_t2, req_t2)
        assert len(req_t2.extra_user_content_parts) == 1
        t2_text = (
            req_t2.extra_user_content_parts[0]["text"]
            if isinstance(req_t2.extra_user_content_parts[0], dict)
            else req_t2.extra_user_content_parts[0].text
        )
        assert SESSION_SHARE_FOLLOWUP_HEADER in t2_text
        assert "BV1GJ411x7h7" in t2_text
        assert "橘猫窗台伸懒腰" in t2_text
        assert "没看成" not in t2_text  # earlier failure superseded by success!

        # Different UMO session must NOT leak u_sess_1's video!
        ev_other = types.SimpleNamespace(
            message_str="你觉得那个视频怎么样？",
            unified_msg_origin="default:FriendMessage:u_sess_other",
            get_group_id=lambda: None,
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req_other = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_other, req_other)
        assert req_other.extra_user_content_parts == []

        # After 16 minutes (>15m TTL) -> expires cleanly
        clock[0] += 960.0
        req_expired = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(ev_t2, req_expired)
        assert req_expired.extra_user_content_parts == []
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4. Store: Local Midnight Rollover & Unconditional Watchlist Expiry + CommentClient Cooldown Clear
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_local_midnight_rollover_and_unconditional_watchlist_expiry(
    tmp_path: Path,
) -> None:
    tz = _local_tzinfo("Asia/Shanghai")
    # 2026-06-14 23:55+08:00 vs 2026-06-15 00:05+08:00 (both fall in 2026-06-14 UTC, different CST days!)
    ts_june14_late = datetime(2026, 6, 14, 23, 55, tzinfo=tz).timestamp()
    ts_june15_early = datetime(2026, 6, 15, 0, 5, tzinfo=tz).timestamp()

    clock = [ts_june15_early]
    store = WatchStore(tmp_path / "tz_rollover.sqlite3", clock=lambda: clock[0])
    await store.initialize()
    try:
        await store.record_comment_interaction(
            1001, decision="reply", reply_text="前一天夜里回的", created_at=ts_june14_late
        )
        await store.record_comment_interaction(
            1002, decision="reply", reply_text="凌晨刚回的", created_at=ts_june15_early
        )
        assert await store.count_comment_replies_today(date_str="2026-06-14") == 1
        assert await store.count_comment_replies_today(date_str="2026-06-15") == 1

        # Add watchlist item with short TTL, advance past expiry, verify list_watchlist(include_expired=True)
        # STILL marks it `expired` unconditionally!
        item = await store.add_watchlist_item(
            "https://www.bilibili.com/video/BV1ab411c7mD", ttl_seconds=60
        )
        assert item.state == "pending"
        clock[0] += 120.0
        all_items = await store.list_watchlist(state="all", include_expired=True)
        assert len(all_items) == 1
        assert all_items[0].state == "expired"
        exp_items = await store.list_watchlist(state="expired", include_expired=True)
        assert len(exp_items) == 1
        assert exp_items[0].id == item.id
    finally:
        await store.close()


def test_comment_client_clear_cooldowns(tmp_path: Path) -> None:
    auth = BilibiliAuthManager(tmp_path)
    client = BilibiliCommentClient(auth, WatchConfig())
    client._trip_backoff("reply_add", "captcha_12015", fixed_seconds=1800.0)
    assert "reply_add" in client.status()["active_cooldowns"]
    client.clear_cooldowns()
    assert client.status()["active_cooldowns"] == {}
