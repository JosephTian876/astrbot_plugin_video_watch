# -*- coding: utf-8 -*-
"""Regression tests for Stage 2 follow-up hardening of PR #67, PR #69, and PR #70."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_issue_68_group_pending_video_card import (
    _FakeAtComp,
    _FakeClock,
    _FakeGroupEvent,
    _FakeReplyComp,
    _bili_card,
    _init_plugin,
    _make_req,
)
from video_watch.companion.proactive import ProactiveBrowseOrchestrator
from video_watch.companion.reactive import PendingGroupCardCache
from video_watch.models import MediaRef


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ref(bvid: str = "BV1Ab411c7m1") -> MediaRef:
    return MediaRef(
        platform="bilibili",
        raw_url=f"https://www.bilibili.com/video/{bvid}",
        media_id=bvid,
    )


# ---------------------------------------------------------------------------
# 1. PR #69 P2 #1: PendingGroupCardCache.consume() explicit-reply mismatch guard
# ---------------------------------------------------------------------------


def test_pending_cache_explicit_reply_mismatch_does_not_misconsume_or_evict_card() -> None:
    """Explicit reply to unrelated msg_999 must not consume cached msg_100 and must keep it intact."""
    clock = _FakeClock(1000.0)
    cache = PendingGroupCardCache(ttl_seconds=180.0, max_entries=16, clock=clock)

    cache.record(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        message_id="msg_100",
        refs=[_make_ref("BV1Ab411c7m1")],
        card_title="旧视频卡片",
    )

    # Reply to an unrelated message -> MISS, and msg_100 remains cached!
    entry, kind = cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        reply_ids=["msg_999"],
    )
    assert (entry, kind) == (None, "")
    assert len(cache) == 1

    # Subsequent unquoted follow-up by the same sender still recovers msg_100 via sender fallback
    entry2, kind2 = cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        reply_ids=(),
    )
    assert kind2 == "sender"
    assert entry2 is not None
    assert entry2.message_id == "msg_100"
    assert entry2.refs[0].media_id == "BV1Ab411c7m1"
    assert len(cache) == 0


def test_pending_cache_reply_hit_blank_reply_ids_and_empty_card_message_id_fallback() -> None:
    """Verify exact reply hit, blank reply_ids fallback, empty card message_id fallback, and expiry."""
    clock = _FakeClock(2000.0)
    cache = PendingGroupCardCache(ttl_seconds=180.0, max_entries=16, clock=clock)

    # 1. Multi-id reply containing exact message_id hits "reply"
    cache.record(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        message_id="msg_100",
        refs=[_make_ref("BV1Ab411c7m1")],
    )
    entry_hit, kind_hit = cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        reply_ids=["msg_888", "msg_100"],
    )
    assert kind_hit == "reply"
    assert entry_hit is not None and entry_hit.message_id == "msg_100"

    # 2. Whitespace/empty reply_ids behave like no reply -> sender fallback works
    cache.record(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        message_id="msg_101",
        refs=[_make_ref("BV1Cd411c7m2")],
    )
    entry_blank, kind_blank = cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10001",
        reply_ids=["", "   "],
    )
    assert kind_blank == "sender"
    assert entry_blank is not None and entry_blank.message_id == "msg_101"

    # 3. Card recorded without message_id still allows sender fallback even when reply_ids is non-empty
    cache.record(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10002",
        message_id="",
        refs=[_make_ref("BV1Ab411c7m1")],
    )
    entry_no_mid, kind_no_mid = cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10002",
        reply_ids=["msg_999"],
    )
    assert kind_no_mid == "sender"
    assert entry_no_mid is not None and entry_no_mid.message_id == ""

    # 4. Expired card is evicted cleanly even when reply_ids mismatches
    cache.record(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10003",
        message_id="msg_103",
        refs=[_make_ref("BV1Ab411c7m1")],
    )
    clock.advance(181.0)
    assert cache.consume(
        platform="aiocqhttp",
        group_scope="888001",
        sender_id="10003",
        reply_ids=["msg_999"],
    ) == (None, "")
    assert len(cache) == 0


@pytest.mark.asyncio
async def test_e2e_reply_to_unrelated_message_preserves_pending_video_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end: quoting unrelated msg_999 does not watch msg_100; later follow-up still watches msg_100."""
    clock = _FakeClock(3000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "reply_mismatch", clock=clock)
    try:
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1Ab411c7m1", desc="待看测试视频")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_100",
        )
        await plugin.on_message_hydrate_video_card(card_ev)
        assert len(plugin.reactive.pending_group_cards) == 1

        # Same sender replies to an unrelated group message msg_999 and @bots
        clock.advance(10.0)
        unrelated_reply_ev = _FakeGroupEvent(
            message_str="这条说的有道理",
            segments=[_FakeReplyComp(id="msg_999", chain=[]), _FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_101",
            is_wake=True,
        )
        req_unrelated = _make_req("这条说的有道理")
        await plugin.on_llm_request_video(unrelated_reply_ev, req_unrelated)
        assert watch_calls == []
        assert req_unrelated.extra_user_content_parts == []
        assert len(plugin.reactive.pending_group_cards) == 1

        # Later explicit reply to msg_100 still deterministically recovers and watches the card once
        clock.advance(10.0)
        real_reply_ev = _FakeGroupEvent(
            message_str="帮我看下这个视频",
            segments=[_FakeReplyComp(id="msg_100", chain=[]), _FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_102",
            is_wake=True,
        )
        req_real = _make_req("帮我看下这个视频")
        await plugin.on_llm_request_video(real_reply_ev, req_real)
        assert watch_calls == ["bilibili:BV1Ab411c7m1"]
        assert len(plugin.reactive.pending_group_cards) == 0
        assert any("待看测试视频" in str(getattr(p, "text", p)) for p in req_real.extra_user_content_parts)
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 2. PR #69 P2 #2: watch_config.enabled=False clears & blocks pending consumption
# ---------------------------------------------------------------------------


class _DisabledWatchConfigProxy:
    """Delegate all slotted `WatchConfig` attributes while exposing `enabled=False`."""

    def __init__(self, inner: Any, *, enabled: bool = False) -> None:
        self._inner = inner
        self.enabled = enabled

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@pytest.mark.asyncio
async def test_watch_config_disabled_blocks_handle_llm_request_and_clears_cache_on_update(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When watch_config.enabled is False, handle_llm_request never consumes pending cards and apply_config_update clears them."""
    clock = _FakeClock(4000.0)
    plugin, watch_calls = await _init_plugin(monkeypatch, tmp_path / "watch_disabled", clock=clock)
    try:
        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1Ab411c7m1", desc="关闭总开关前卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_200",
        )
        await plugin.on_message_hydrate_video_card(card_ev)
        assert len(plugin.reactive.pending_group_cards) == 1

        # Flip top-level watch_config.enabled=False while reactive.enable remains True
        disabled_cfg = _DisabledWatchConfigProxy(plugin.watch_config, enabled=False)
        plugin.watch_config = disabled_cfg
        plugin.reactive.watch_config = disabled_cfg
        followup_ev = _FakeGroupEvent(
            message_str="这个视频讲了啥",
            segments=[_FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_201",
            is_wake=True,
        )
        req = _make_req("这个视频讲了啥")
        res = await plugin.reactive.handle_llm_request(followup_ev, req)
        assert res == []
        assert watch_calls == []
        assert req.extra_user_content_parts == []
        # Card must NOT have been consumed while disabled
        assert len(plugin.reactive.pending_group_cards) == 1
        assert plugin.reactive._consume_pending_group_card_for_event(followup_ev) == (None, "")

        # Direct link event is also skipped when watch_config.enabled is False
        direct_ev = _FakeGroupEvent(
            message_str="看看 https://www.bilibili.com/video/BV1Cd411c7m2",
            group_id="888001",
            sender_id="10001",
            message_id="msg_202",
        )
        assert await plugin.reactive.handle_llm_request(direct_ev, _make_req(direct_ev.message_str)) == []
        assert watch_calls == []

        # apply_config_update() clears pending_group_cards when rebuilt watch_config has enabled=False
        fn_globals = plugin.apply_config_update.__globals__
        orig_build = fn_globals["build_watch_config"]

        def _disabled_build_watch_config(cfg: Any, *, data_dir: Path) -> Any:
            wc = orig_build(cfg, data_dir=data_dir)
            return _DisabledWatchConfigProxy(wc, enabled=False)

        monkeypatch.setitem(fn_globals, "build_watch_config", _disabled_build_watch_config)
        # Keep reactive flags all enabled so only watch_config.enabled=False triggers the clear
        plugin.config["reactive"] = {
            "enable": True,
            "auto_inject_on_link": True,
            "ignore_groups": False,
        }
        await plugin.apply_config_update()
        assert len(plugin.reactive.pending_group_cards) == 0
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 3. PR #70 P3 & PR #67 P3: schema hint wording & proactive docstring cleanup
# ---------------------------------------------------------------------------


def test_conf_schema_understanding_timeout_hint_matches_600s_ceiling() -> None:
    """_conf_schema.json understanding_timeout_s hint must document 10～600 秒 ceiling."""
    schema = json.loads((REPO_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
    hint = str(schema["understanding"]["items"]["understanding_timeout_s"]["hint"])
    assert "10～600 秒" in hint
    assert "10～300 秒" not in hint


def test_proactive_resolve_channel_flags_docstring_method_name() -> None:
    """PR #67 P3: docstring references `deliver_cross_channel_share` without leading underscore."""
    doc = ProactiveBrowseOrchestrator._resolve_channel_flags.__doc__ or ""
    assert "deliver_cross_channel_share" in doc
    assert "_deliver_cross_channel_share" not in doc
    assert hasattr(ProactiveBrowseOrchestrator, "deliver_cross_channel_share")
