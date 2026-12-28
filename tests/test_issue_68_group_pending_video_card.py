# -*- coding: utf-8 -*-
"""Regression tests for Issue #68: group standalone QQ video share card pending follow-up cache."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs
from video_watch.companion.reactive import (
    PENDING_GROUP_CARD_MAX_ENTRIES,
    PENDING_GROUP_CARD_TTL_SECONDS,
    SHARE_HEADER,
    PendingGroupCardCache,
    WatchResult,
)
from video_watch.models import MediaRef, VideoDigest


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class _FakeJsonComp:
    def __init__(self, data: dict[str, Any] | str) -> None:
        self.type = "ComponentType.Json"
        self.data = data


_FakeJsonComp.__name__ = "Json"


class _FakeAtComp:
    def __init__(self, qq: str) -> None:
        self.type = "ComponentType.At"
        self.qq = qq


_FakeAtComp.__name__ = "At"


class _FakeReplyComp:
    def __init__(
        self,
        *,
        id: str | int = "",
        chain: list[Any] | None = None,
        message_str: str = "",
    ) -> None:
        self.type = "ComponentType.Reply"
        self.id = id
        self.chain = list(chain or [])
        self.message_str = message_str


_FakeReplyComp.__name__ = "Reply"


class _FakeGroupEvent:
    def __init__(
        self,
        *,
        message_str: str = "",
        segments: list[Any] | None = None,
        is_private: bool = False,
        platform_id: str = "aiocqhttp",
        group_id: str = "888001",
        sender_id: str = "10001",
        message_id: str = "",
        is_wake: bool = False,
        is_at_or_wake_command: bool = False,
        raw_message: Any = None,
        umo_override: str | None = None,
    ) -> None:
        self.message_str = message_str
        self._is_private = is_private
        self._platform_id = platform_id
        self._group_id = "" if is_private else group_id
        self._sender_id = sender_id
        self.is_wake = is_wake
        self.is_at_or_wake_command = is_at_or_wake_command
        if umo_override is not None:
            self.unified_msg_origin = umo_override
        elif is_private:
            self.unified_msg_origin = f"{platform_id}:FriendMessage:{sender_id or '10001'}"
        else:
            self.unified_msg_origin = f"{platform_id}:GroupMessage:{group_id}"
        self.message_obj = types.SimpleNamespace(
            message=list(segments or []),
            message_str=message_str,
            group_id=(None if is_private else (group_id or None)),
            message_id=message_id,
            sender=types.SimpleNamespace(user_id=sender_id) if sender_id else None,
            raw_message=raw_message,
            type="FriendMessage" if is_private else "GroupMessage",
        )
        self._extras: dict[str, Any] = {}
        self.stop_called = False
        self.request_llm_called = False

    def is_private_chat(self) -> bool:
        return self._is_private

    def get_platform_id(self) -> str:
        return self._platform_id

    def get_group_id(self) -> str:
        return self._group_id

    def get_sender_id(self) -> str:
        return self._sender_id

    def get_messages(self) -> list[Any]:
        return self.message_obj.message

    def get_extra(self, key: str, default: Any = None) -> Any:
        return self._extras.get(key, default)

    def set_extra(self, key: str, value: Any) -> None:
        self._extras[key] = value

    def stop_event(self) -> None:
        self.stop_called = True

    def request_llm(self, *_a: Any, **_kw: Any) -> Any:
        self.request_llm_called = True
        raise AssertionError("hydration hook must never call request_llm()")


def _bili_card(
    *,
    bvid: str = "BV1GJ411x7h7",
    desc: str = "手冲咖啡全流程详解",
    qqdocurl: str = "https://b23.tv/AbCd123?share_medium=android",
) -> _FakeJsonComp:
    return _FakeJsonComp(
        {
            "app": "com.tencent.miniapp_01",
            "prompt": "[QQ小程序]哔哩哔哩",
            "meta": {
                "detail_1": {
                    "appid": "1109937557",
                    "title": "哔哩哔哩",
                    "desc": desc,
                    "qqdocurl": qqdocurl,
                    "url": f"pages/video/video?bvid={bvid}",
                }
            },
        }
    )


def _douyin_card(
    *,
    aweme_id: str = "7345678901234567890",
    desc: str = "街头猫咪打架合集",
) -> _FakeJsonComp:
    return _FakeJsonComp(
        {
            "app": "com.tencent.structmsg",
            "prompt": "[分享]抖音",
            "meta": {
                "news": {
                    "title": "抖音",
                    "desc": desc,
                    "jumpUrl": f"https://www.douyin.com/video/{aweme_id}",
                }
            },
        }
    )


def _make_watch_result(ref: MediaRef, *, title: str = "", summary: str = "实测内容摘要") -> WatchResult:
    mid = ref.media_id or "BV1GJ411x7h7"
    share_url = (
        f"https://www.bilibili.com/video/{mid}"
        if ref.platform == "bilibili"
        else f"https://www.douyin.com/video/{mid}"
    )
    return WatchResult(
        digest=VideoDigest(
            platform=ref.platform,
            media_id=mid,
            title_or_desc=title or ref.title_hint or "视频标题",
            author_name="测试UP主",
            share_url=share_url,
            summary=summary,
            visual_highlights=["[画面] 关键画面"],
            confidence="high",
            mode_used="keyframes_audio",
        ),
        from_cache=False,
        ref=ref,
    )


def _make_req(prompt: str, *, with_companion_scene: bool = False) -> Any:
    parts: list[Any] = []
    if with_companion_scene:
        parts.append({"type": "text", "text": "<companion_scene>[场景] 群聊日常</companion_scene>", "_no_save": True})
    return types.SimpleNamespace(
        prompt=prompt,
        system_prompt="base-system-prompt",
        contexts=[{"role": "user", "content": "prior-turn"}],
        extra_user_content_parts=parts,
    )


async def _init_plugin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    reactive_cfg: dict[str, Any] | None = None,
    clock: _FakeClock | None = None,
) -> tuple[Any, list[str]]:
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path)
    cfg = {
        "reactive": {
            "enable": True,
            "auto_inject_on_link": True,
            "ignore_groups": False,
            "inject_keyframes_to_chat": False,
            **(reactive_cfg or {}),
        }
    }
    plugin = main_mod.VideoWatchPlugin(
        types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
        cfg,
    )
    await plugin.initialize()
    assert plugin.reactive is not None
    if clock is not None:
        plugin.reactive.pending_group_cards = PendingGroupCardCache(
            ttl_seconds=PENDING_GROUP_CARD_TTL_SECONDS,
            max_entries=PENDING_GROUP_CARD_MAX_ENTRIES,
            clock=clock,
        )

    watch_calls: list[str] = []

    async def _fake_watch_ref(ref: MediaRef, **_kw: Any) -> WatchResult:
        watch_calls.append(ref.canonical_key)
        return _make_watch_result(ref)

    monkeypatch.setattr(plugin.reactive, "watch_ref", _fake_watch_ref)
    return plugin, watch_calls


# ---------------------------------------------------------------------------
# 1. Core End-to-End Flow, One-Shot Consumption, KV-Cache & Douyin/Shortlink
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_standalone_card_then_followup_watches_once_and_preserves_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Standalone group video card -> follow-up @bot within TTL triggers single watch & clean injection."""
    clock = _FakeClock(1000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "e2e", clock=clock)
    try:
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="手冲咖啡全流程详解")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_100",
            is_wake=False,
        )
        await plugin.on_message_hydrate_video_card(card_ev)
        assert card_ev.stop_called is False
        assert card_ev.request_llm_called is False
        assert card_ev.is_wake is False
        assert "手冲咖啡全流程详解" in card_ev.message_str
        assert len(plugin.reactive.pending_group_cards) == 1

        # 45 seconds later: same sender follows up with @bot (no URL in follow-up)
        clock.advance(45.0)
        followup_ev = _FakeGroupEvent(
            message_str="视频里是什么内容",
            segments=[_FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_101",
            is_wake=True,
            is_at_or_wake_command=True,
        )
        await plugin.on_message_hydrate_video_card(followup_ev)
        req1 = _make_req("视频里是什么内容", with_companion_scene=True)
        await plugin.on_llm_request_video(followup_ev, req1)

        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
        assert len(plugin.reactive.pending_group_cards) == 0
        # Preserves private_companion scene part & KV-cache invariants
        assert req1.system_prompt == "base-system-prompt"
        assert req1.contexts == [{"role": "user", "content": "prior-turn"}]
        assert req1.prompt == "视频里是什么内容"
        assert len(req1.extra_user_content_parts) == 2
        assert "<companion_scene>" in str(req1.extra_user_content_parts[0]["text"])
        injected_part = req1.extra_user_content_parts[1]
        injected_text = str(getattr(injected_part, "text", injected_part))
        assert SHARE_HEADER in injected_text
        assert "手冲咖啡全流程详解" in injected_text
        assert (
            injected_part.get("_no_save") is True
            if isinstance(injected_part, dict)
            else getattr(injected_part, "_no_save", False) is True
        )

        # Turn 2: second follow-up by same sender MUST NOT re-watch
        clock.advance(20.0)
        followup_ev2 = _FakeGroupEvent(
            message_str="还有别的细节吗",
            segments=[_FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_102",
            is_wake=True,
        )
        req2 = _make_req("还有别的细节吗")
        await plugin.on_llm_request_video(followup_ev2, req2)
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
        assert not any(
            SHARE_HEADER in str(getattr(p, "text", p)) for p in req2.extra_user_content_parts
        )
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_group_standalone_douyin_and_shortlink_cards_and_concurrent_followups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Douyin cards, shortlink-only cards, and concurrent follow-ups from the same sender watch once."""
    clock = _FakeClock(2000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "douyin_concurrent", clock=clock)
    try:
        # 1. Douyin card + concurrent follow-ups from same user -> atomic consume watches once
        dy_ev = _FakeGroupEvent(
            message_str="",
            segments=[_douyin_card(aweme_id="7345678901234567890", desc="街头猫咪打架合集")],
            group_id="888001",
            sender_id="20001",
            message_id="msg_200",
        )
        await plugin.on_message_hydrate_video_card(dy_ev)

        slow_calls: list[str] = []

        async def _slow_watch(ref: MediaRef, **_kw: Any) -> WatchResult:
            slow_calls.append(ref.canonical_key)
            await asyncio.sleep(0.02)
            return _make_watch_result(ref)

        monkeypatch.setattr(plugin.reactive, "watch_ref", _slow_watch)
        ev_a = _FakeGroupEvent(message_str="看看这个", group_id="888001", sender_id="20001", message_id="msg_201")
        ev_b = _FakeGroupEvent(message_str="快看看", group_id="888001", sender_id="20001", message_id="msg_202")
        await asyncio.gather(
            plugin.on_llm_request_video(ev_a, _make_req("看看这个")),
            plugin.on_llm_request_video(ev_b, _make_req("快看看")),
        )
        assert slow_calls == ["douyin:7345678901234567890"]

        # 2. Shortlink-only Bilibili card (no BV in miniapp route)
        short_card = _FakeJsonComp(
            {
                "app": "com.tencent.structmsg",
                "meta": {
                    "news": {
                        "desc": "短链测试视频",
                        "jumpUrl": "https://b23.tv/ShortOnly99",
                    }
                },
            }
        )
        short_ev = _FakeGroupEvent(
            message_str="",
            segments=[short_card],
            group_id="888001",
            sender_id="20002",
            message_id="msg_210",
        )
        await plugin.on_message_hydrate_video_card(short_ev)
        ev_short_q = _FakeGroupEvent(message_str="讲了啥", group_id="888001", sender_id="20002")
        await plugin.on_llm_request_video(ev_short_q, _make_req("讲了啥"))
        assert slow_calls == ["douyin:7345678901234567890", "bilibili:url:https://b23.tv/ShortOnly99"]
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 2. TTL Expiration & Strict Isolation (Group / Platform / Sender / Private)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ttl_expiration_and_strict_cross_group_platform_sender_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Expired cards (>180s), other groups, other platforms, and unquoted other senders never leak."""
    clock = _FakeClock(3000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "isolation", clock=clock)
    try:
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="隔离测试视频")],
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
            message_id="msg_300",
        )
        await plugin.on_message_hydrate_video_card(card_ev)

        # Different group, same sender -> MISS (and original entry preserved)
        ev_other_group = _FakeGroupEvent(
            message_str="看看视频",
            platform_id="aiocqhttp",
            group_id="888002",
            sender_id="10001",
        )
        await plugin.on_llm_request_video(ev_other_group, _make_req("看看视频"))
        assert watch_calls == []

        # Different platform, same group & sender -> MISS
        ev_other_plat = _FakeGroupEvent(
            message_str="看看视频",
            platform_id="qq_official",
            group_id="888001",
            sender_id="10001",
        )
        await plugin.on_llm_request_video(ev_other_plat, _make_req("看看视频"))
        assert watch_calls == []

        # Different sender unquoted, same group & platform -> MISS
        ev_other_sender = _FakeGroupEvent(
            message_str="看看视频",
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10002",
        )
        await plugin.on_llm_request_video(ev_other_sender, _make_req("看看视频"))
        assert watch_calls == []

        # Private chat by same sender -> MISS (never leaks across group -> private)
        ev_private = _FakeGroupEvent(
            message_str="看看视频",
            is_private=True,
            platform_id="aiocqhttp",
            sender_id="10001",
        )
        await plugin.on_llm_request_video(ev_private, _make_req("看看视频"))
        assert watch_calls == []
        assert len(plugin.reactive.pending_group_cards) == 1

        # Advance past 180s TTL -> expired, MUST NOT trigger
        clock.advance(180.5)
        ev_expired = _FakeGroupEvent(
            message_str="怎么评价",
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
        )
        await plugin.on_llm_request_video(ev_expired, _make_req("怎么评价"))
        assert watch_calls == []
        assert len(plugin.reactive.pending_group_cards) == 0

        # Boundary check: 179.9s is still valid
        card_ev2 = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1xx411c7mD", desc="边界有效视频")],
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
            message_id="msg_301",
            umo_override="aiocqhttp:GroupMessage:888001_10001",  # unique_session=True UMO
        )
        await plugin.on_message_hydrate_video_card(card_ev2)
        clock.advance(179.9)
        ev_boundary = _FakeGroupEvent(
            message_str="讲的啥",
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
            umo_override="aiocqhttp:GroupMessage:888001_10001",
        )
        await plugin.on_llm_request_video(ev_boundary, _make_req("讲的啥"))
        assert watch_calls == ["bilibili:BV1xx411c7mD"]
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 3. Deterministic Reply(id=...) Quote Recovery (Same Group vs Cross Group)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_quote_recovery_same_group_and_cross_group_blocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Quoting Reply(id=...) recovers card for any member in the same group; cross-group blocked."""
    clock = _FakeClock(4000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "reply_quote", clock=clock)
    try:
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="被群友引用的视频")],
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
            message_id="msg_400",
        )
        await plugin.on_message_hydrate_video_card(card_ev)

        # Cross-group quote with same message_id -> BLOCKED
        ev_cross_group = _FakeGroupEvent(
            message_str="看看这个",
            segments=[_FakeReplyComp(id="msg_400", chain=[]), _FakeAtComp("99999")],
            platform_id="aiocqhttp",
            group_id="888002",
            sender_id="10002",
        )
        await plugin.on_llm_request_video(ev_cross_group, _make_req("看看这个"))
        assert watch_calls == []

        # Cross-platform quote with same group_id & message_id -> BLOCKED
        ev_cross_plat = _FakeGroupEvent(
            message_str="看看这个",
            segments=[_FakeReplyComp(id="msg_400", chain=[]), _FakeAtComp("99999")],
            platform_id="qq_official",
            group_id="888001",
            sender_id="10002",
        )
        await plugin.on_llm_request_video(ev_cross_plat, _make_req("看看这个"))
        assert watch_calls == []
        assert len(plugin.reactive.pending_group_cards) == 1

        # Same group, DIFFERENT user quotes bare Reply(id="msg_400") -> RECOVERED & CONSUMED!
        ev_same_group_reply = _FakeGroupEvent(
            message_str="这视频讲了啥",
            segments=[_FakeReplyComp(id="msg_400", chain=[]), _FakeAtComp("99999")],
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10002",
            message_id="msg_401",
        )
        req_b = _make_req("这视频讲了啥")
        await plugin.on_llm_request_video(ev_same_group_reply, req_b)
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
        assert any("被群友引用的视频" in str(getattr(p, "text", p)) for p in req_b.extra_user_content_parts)

        # Original sender follow-up later does NOT re-watch the already-consumed card
        ev_sender_later = _FakeGroupEvent(
            message_str="晚饭吃啥",
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
        )
        await plugin.on_llm_request_video(ev_sender_later, _make_req("晚饭吃啥"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]

        # Raw OneBot CQ reply string also works cleanly
        card_ev2 = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1xx411c7mD", desc="CQ引用测试")],
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10001",
            message_id="msg_410",
        )
        await plugin.on_message_hydrate_video_card(card_ev2)
        ev_cq_reply = _FakeGroupEvent(
            message_str="帮看下",
            platform_id="aiocqhttp",
            group_id="888001",
            sender_id="10003",
            raw_message={"raw_message": "[CQ:reply,id=msg_410][CQ:at,qq=99999] 帮看下"},
        )
        await plugin.on_llm_request_video(ev_cq_reply, _make_req("帮看下"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7", "bilibili:BV1xx411c7mD"]
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_reply_with_populated_chain_watches_once_and_discards_pending(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If Reply.chain already carries the Json card, watch once and clear pending card."""
    clock = _FakeClock(4500.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "reply_populated", clock=clock)
    try:
        card_payload = _bili_card(bvid="BV1GJ411x7h7", desc="带链引用卡片")
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[card_payload],
            group_id="888001",
            sender_id="10001",
            message_id="msg_450",
        )
        await plugin.on_message_hydrate_video_card(card_ev)

        ev_reply_chain = _FakeGroupEvent(
            message_str="这个讲了啥",
            segments=[_FakeReplyComp(id="msg_450", chain=[card_payload])],
            group_id="888001",
            sender_id="10002",
        )
        await plugin.on_llm_request_video(ev_reply_chain, _make_req("这个讲了啥"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
        assert len(plugin.reactive.pending_group_cards) == 0

        # Subsequent unquoted message from sender 10001 does NOT re-watch
        ev_next = _FakeGroupEvent(message_str="哈哈哈", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_next, _make_req("哈哈哈"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 4. Anti-Duplicate (Card + @bot Same Event), Latest-Wins, Direct New URL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_card_with_at_in_same_event_never_double_watches_next_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Card + @bot in the same event discards pending entry (both with and without message_id)."""
    clock = _FakeClock(5000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "same_event", clock=clock)
    try:
        for idx, mid in enumerate(("msg_500", ""), start=1):
            bvid = "BV1GJ411x7h7" if idx == 1 else "BV1xx411c7mD"
            ev_same = _FakeGroupEvent(
                message_str="",
                segments=[_FakeAtComp("99999"), _bili_card(bvid=bvid, desc=f"同消息卡片{idx}")],
                group_id="888001",
                sender_id="10001",
                message_id=mid,
                is_wake=True,
                is_at_or_wake_command=True,
            )
            await plugin.on_message_hydrate_video_card(ev_same)
            await plugin.on_llm_request_video(ev_same, _make_req(ev_same.message_str))
            assert len(plugin.reactive.pending_group_cards) == 0

            ev_next = _FakeGroupEvent(
                message_str="你觉得怎么样",
                segments=[_FakeAtComp("99999")],
                group_id="888001",
                sender_id="10001",
                is_wake=True,
            )
            await plugin.on_llm_request_video(ev_next, _make_req("你觉得怎么样"))

        assert watch_calls == ["bilibili:BV1GJ411x7h7", "bilibili:BV1xx411c7mD"]
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_same_sender_multiple_cards_latest_wins_and_explicit_reply_still_picks_older(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Card 1 then Card 2 from same sender: unquoted uses Card 2; Reply(id=Card 1) picks Card 1."""
    clock = _FakeClock(6000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "latest_wins", clock=clock)
    try:
        ev_c1 = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="第一张卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_601",
        )
        ev_c2 = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1xx411c7mD", desc="第二张卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_602",
        )
        await plugin.on_message_hydrate_video_card(ev_c1)
        clock.advance(5.0)
        await plugin.on_message_hydrate_video_card(ev_c2)

        # Unquoted follow-up by sender 10001 -> Card 2 wins!
        ev_q = _FakeGroupEvent(message_str="如何评价", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_q, _make_req("如何评价"))
        assert watch_calls == ["bilibili:BV1xx411c7mD"]

        # Second unquoted follow-up -> does NOT fall back to Card 1!
        ev_q2 = _FakeGroupEvent(message_str="再聊聊", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_q2, _make_req("再聊聊"))
        assert watch_calls == ["bilibili:BV1xx411c7mD"]

        # Explicit Reply(id="msg_601") -> deterministically recovers Card 1!
        ev_reply_c1 = _FakeGroupEvent(
            message_str="前面那个呢",
            segments=[_FakeReplyComp(id="msg_601", chain=[])],
            group_id="888001",
            sender_id="10002",
        )
        await plugin.on_llm_request_video(ev_reply_c1, _make_req("前面那个呢"))
        assert watch_calls == ["bilibili:BV1xx411c7mD", "bilibili:BV1GJ411x7h7"]
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_followup_with_new_direct_url_uses_new_url_and_clears_stale_pending(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Follow-up containing a new direct URL watches only the new URL and clears sender's stale card."""
    clock = _FakeClock(7000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "new_url", clock=clock)
    try:
        ev_old = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="旧卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_701",
        )
        await plugin.on_message_hydrate_video_card(ev_old)

        # Follow-up with a different direct video URL
        ev_new = _FakeGroupEvent(
            message_str="看这个 https://www.bilibili.com/video/BV1xx411c7mD",
            group_id="888001",
            sender_id="10001",
            message_id="msg_702",
        )
        await plugin.on_llm_request_video(ev_new, _make_req(ev_new.message_str))
        assert watch_calls == ["bilibili:BV1xx411c7mD"]

        # Turn 3 (no URL) MUST NOT be ambushed by the stale old card
        ev_turn3 = _FakeGroupEvent(
            message_str="今天天气不错",
            group_id="888001",
            sender_id="10001",
            message_id="msg_703",
        )
        await plugin.on_llm_request_video(ev_turn3, _make_req("今天天气不错"))
        assert watch_calls == ["bilibili:BV1xx411c7mD"]
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 5. Bounded LRU Capacity, Switches, Private Chat & Defensive Edge Cases
# ---------------------------------------------------------------------------


def test_pending_group_card_cache_bounded_lru_and_defensive_inputs() -> None:
    """Verify strict max_entries LRU bound, orphan pruning, and missing-id safe no-ops."""
    clock = _FakeClock(8000.0)
    cache = PendingGroupCardCache(ttl_seconds=180.0, max_entries=3, clock=clock)

    def _ref(idx: int) -> MediaRef:
        return MediaRef(
            platform="bilibili",
            raw_url=f"https://www.bilibili.com/video/BV1GJ411x7h{idx}",
            media_id=f"BV1GJ411x7h{idx}",
        )

    # Missing platform / group / sender / refs -> safe no-op
    assert cache.record(platform="", group_scope="g1", sender_id="u1", refs=[_ref(1)]) is None
    assert cache.record(platform="qq", group_scope="", sender_id="u1", refs=[_ref(1)]) is None
    assert cache.record(platform="qq", group_scope="g1", sender_id="", refs=[_ref(1)]) is None
    assert cache.record(platform="qq", group_scope="g1", sender_id="u1", refs=[]) is None
    assert len(cache) == 0

    # Insert 4 distinct senders with max_entries=3 -> oldest (u1 / m1) evicted
    for i in range(1, 5):
        clock.advance(1.0)
        cache.record(
            platform="aiocqhttp",
            group_scope="g1",
            sender_id=f"u{i}",
            message_id=f"m{i}",
            refs=[_ref(i)],
            card_title=f"标题{i}",
        )
    assert len(cache) == 3
    assert cache.consume(platform="aiocqhttp", group_scope="g1", reply_ids=["m1"]) == (None, "")
    assert cache.consume(platform="aiocqhttp", group_scope="g1", sender_id="u1") == (None, "")

    # Remaining entries u2..u4 still intact and title_hint enriched
    e2, kind2 = cache.consume(platform="aiocqhttp", group_scope="g1", sender_id="u2")
    assert kind2 == "sender"
    assert e2 is not None and e2.refs[0].title_hint == "标题2"
    assert len(cache) == 2

    # Mixed empty message_id + same-sender overwrite never exceeds max_entries or leaks orphans
    cache.clear()
    cache.record(platform="aiocqhttp", group_scope="g1", sender_id="u1", message_id="m1", refs=[_ref(1)])
    cache.record(platform="aiocqhttp", group_scope="g1", sender_id="u1", message_id="", refs=[_ref(2)])
    cache.record(platform="aiocqhttp", group_scope="g1", sender_id="u1", message_id="", refs=[_ref(3)])
    cache.record(platform="aiocqhttp", group_scope="g1", sender_id="u2", message_id="", refs=[_ref(4)])
    cache.record(platform="aiocqhttp", group_scope="g1", sender_id="u3", message_id="", refs=[_ref(5)])
    assert len(cache) <= 3
    assert cache.consume(platform="aiocqhttp", group_scope="g1", reply_ids=["m1"]) == (None, "")


@pytest.mark.asyncio
async def test_switches_ignore_groups_disabled_private_and_missing_ids(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ignore_groups / disabled switches, private chat, non-video cards, and missing IDs behave safely."""
    clock = _FakeClock(9000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "switches", clock=clock)
    try:
        # 1. Private chat pure card NEVER enters pending_group_cards
        ev_priv = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="私聊卡片")],
            is_private=True,
            sender_id="10001",
            message_id="msg_p1",
        )
        await plugin.on_message_hydrate_video_card(ev_priv)
        assert "私聊卡片" in ev_priv.message_str
        assert len(plugin.reactive.pending_group_cards) == 0

        # 2. Missing sender_id / group_id -> hydrates safely, pending cache stays empty
        ev_no_sender = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="无发送者")],
            group_id="888001",
            sender_id="",
            message_id="msg_ns",
        )
        await plugin.on_message_hydrate_video_card(ev_no_sender)
        assert len(plugin.reactive.pending_group_cards) == 0

        # 3. Empty message_id with valid group_id & sender_id -> still works via sender key!
        ev_no_mid = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="无消息ID卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="",
        )
        await plugin.on_message_hydrate_video_card(ev_no_mid)
        assert len(plugin.reactive.pending_group_cards) == 1
        ev_no_mid_q = _FakeGroupEvent(message_str="看看", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_no_mid_q, _make_req("看看"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]

        # 4. reactive.ignore_groups=True -> skips caching & watching
        plugin.reactive_config.ignore_groups = True
        ev_ign = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1xx411c7mD", desc="被忽略群卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_ign",
        )
        await plugin.on_message_hydrate_video_card(ev_ign)
        assert ev_ign.message_str == ""
        assert len(plugin.reactive.pending_group_cards) == 0

        # 5. Cache recorded while enabled, then reactive.ignore_groups flipped True -> NOT watched!
        plugin.reactive_config.ignore_groups = False
        ev_pre = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1xx411c7mD", desc="热切换前卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_pre",
        )
        await plugin.on_message_hydrate_video_card(ev_pre)
        assert len(plugin.reactive.pending_group_cards) == 1
        plugin.reactive_config.ignore_groups = True
        ev_post = _FakeGroupEvent(message_str="看看", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_post, _make_req("看看"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]

        # 6. reactive.enable=False -> skips both hydration and consumption
        plugin.reactive_config.ignore_groups = False
        plugin.reactive_config.enable = False
        await plugin.on_llm_request_video(ev_post, _make_req("看看"))
        assert watch_calls == ["bilibili:BV1GJ411x7h7"]

        # 7. apply_config_update with ignore_groups=True clears cached entries
        plugin.config["reactive"] = {
            "enable": True,
            "auto_inject_on_link": True,
            "ignore_groups": True,
        }
        await plugin.apply_config_update()
        assert len(plugin.reactive.pending_group_cards) == 0
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_recovered_card_failure_injects_title_and_consumes_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When watching a recovered pending card fails, failure note includes card title and does not retry."""
    clock = _FakeClock(10000.0)
    plugin, _watch_calls = await _init_plugin(monkeypatch, tmp_path / "fail_path", clock=clock)
    try:
        ev_card = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1GJ411x7h7", desc="打不开的卡片标题")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_f1",
        )
        await plugin.on_message_hydrate_video_card(ev_card)

        fail_attempts = 0

        async def _boom(_ref: MediaRef, **_kw: Any) -> WatchResult:
            nonlocal fail_attempts
            fail_attempts += 1
            raise RuntimeError("404 not found")

        monkeypatch.setattr(plugin.reactive, "watch_ref", _boom)
        ev_q1 = _FakeGroupEvent(message_str="什么内容", group_id="888001", sender_id="10001")
        req1 = _make_req("什么内容")
        await plugin.on_llm_request_video(ev_q1, req1)
        assert fail_attempts == 1
        assert any(
            "打不开的卡片标题" in str(getattr(p, "text", p))
            and "没看成" in str(getattr(p, "text", p))
            for p in req1.extra_user_content_parts
        )

        # Next turn does NOT retry the already-consumed failed card
        ev_q2 = _FakeGroupEvent(message_str="算了聊别的", group_id="888001", sender_id="10001")
        await plugin.on_llm_request_video(ev_q2, _make_req("算了聊别的"))
        assert fail_attempts == 1
    finally:
        await plugin.terminate()
