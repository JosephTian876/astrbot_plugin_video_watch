# -*- coding: utf-8 -*-
"""Regression tests for Issue #38: pure QQ mini-program / JSON / XML video share card hydration."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
)
from video_watch.models import VideoDigest, WatchConfig
from video_watch.store import WatchStore
from video_watch.url_parser import (
    extract_card_title_from_event,
    extract_media_refs_from_event,
    extract_media_refs_from_text,
)


class _FakeJsonComp:
    def __init__(self, data: dict[str, Any] | str) -> None:
        self.type = "ComponentType.Json"
        self.data = data


_FakeJsonComp.__name__ = "Json"


class _FakeReplyComp:
    def __init__(
        self,
        *,
        chain: list[Any] | None = None,
        message_str: str = "",
        raw: Any = None,
    ) -> None:
        self.type = "ComponentType.Reply"
        self.chain = chain or []
        self.message_str = message_str
        self.raw = raw


_FakeReplyComp.__name__ = "Reply"


class _FakeAtComp:
    def __init__(self, qq: str) -> None:
        self.type = "ComponentType.At"
        self.qq = qq


_FakeAtComp.__name__ = "At"


class _FakeMessageEvent:
    def __init__(
        self,
        *,
        message_str: str = "",
        segments: list[Any] | None = None,
        is_private: bool = True,
        group_id: str = "",
        is_wake: bool = True,
        is_at_or_wake_command: bool = True,
        raw_message: Any = None,
    ) -> None:
        self.message_str = message_str
        self._is_private = is_private
        self._group_id = group_id
        self.is_wake = is_wake
        self.is_at_or_wake_command = is_at_or_wake_command
        self.unified_msg_origin = (
            "aiocqhttp:FriendMessage:10001"
            if is_private
            else f"aiocqhttp:GroupMessage:{group_id or '20002'}"
        )
        self.message_obj = types.SimpleNamespace(
            message=list(segments or []),
            message_str=message_str,
            group_id=group_id or None,
            raw_message=raw_message,
        )
        self._extras: dict[str, Any] = {}
        self.stop_called = False
        self.request_llm_called = False

    def is_private_chat(self) -> bool:
        return self._is_private

    def get_group_id(self) -> str:
        return self._group_id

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


def _bili_miniapp_payload(
    *,
    bvid: str = "BV1GJ411x7h7",
    desc: str = "手冲咖啡全流程详解",
    qqdocurl: str = "https://b23.tv/AbCd123?share_medium=android",
) -> dict[str, Any]:
    return {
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


def _non_video_music_card_payload() -> dict[str, Any]:
    return {
        "app": "com.tencent.structmsg",
        "prompt": "[分享]晴天",
        "meta": {
            "music": {
                "title": "晴天",
                "desc": "周杰伦",
                "jumpUrl": "https://music.163.com/#/song?id=186016",
            }
        },
    }


@pytest.mark.asyncio
async def test_private_pure_bili_json_card_hydrates_and_flows_to_on_llm_request_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Private pure QQ miniapp JSON card gets hydrated cleanly and triggers a single watch."""
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "private_card")
    plugin = main_mod.VideoWatchPlugin(
        types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
        {"reactive": {"enable": True, "auto_inject_on_link": True, "ignore_groups": False}},
    )
    await plugin.initialize()
    try:
        ev = _FakeMessageEvent(
            message_str="",
            segments=[_FakeJsonComp(_bili_miniapp_payload())],
            is_private=True,
        )

        # 1. Inbound hydration populates message_str + message_obj.message_str + Plain without blocking
        await plugin.on_message_hydrate_video_card(ev)
        assert ev.stop_called is False
        assert ev.request_llm_called is False
        assert ev.get_extra("_vw_card_hydrated") is True
        assert "手冲咖啡全流程详解" in ev.message_str
        assert "BV1GJ411x7h7" in ev.message_str
        assert ev.message_obj.message_str == ev.message_str
        assert len(ev.message_obj.message) == 2
        assert getattr(ev.message_obj.message[-1], "text", "") == ev.message_str

        # 2. Strictly idempotent on repeated invocation
        before_str = ev.message_str
        await plugin.on_message_hydrate_video_card(ev)
        assert ev.message_str == before_str
        assert len(ev.message_obj.message) == 2

        # 3. Flows naturally into on_llm_request_video and watches once
        watch_calls: list[str] = []

        async def _fake_watch_ref(ref: Any, **_kw: Any) -> WatchResult:
            watch_calls.append(f"{ref.platform}:{ref.media_id}")
            return WatchResult(
                digest=VideoDigest(
                    platform="bilibili",
                    media_id="BV1GJ411x7h7",
                    title_or_desc="手冲咖啡全流程详解",
                    author_name="咖啡实验室",
                    share_url="https://www.bilibili.com/video/BV1GJ411x7h7",
                    summary="详细演示了水温、研磨度与注水节奏。",
                    visual_highlights=["[画面] 手冲壶细水流绕圈注水"],
                    confidence="high",
                    mode_used="keyframes_audio",
                ),
                from_cache=False,
                ref=ref,
            )

        assert plugin.reactive is not None
        monkeypatch.setattr(plugin.reactive, "watch_ref", _fake_watch_ref)
        req = types.SimpleNamespace(prompt=ev.message_str, extra_user_content_parts=[])
        await plugin.on_llm_request_video(ev, req)

        assert watch_calls == ["bilibili:BV1GJ411x7h7"]
        assert any("手冲咖啡全流程详解" in str(getattr(p, "text", p)) for p in req.extra_user_content_parts)
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_group_card_hydration_respects_ignore_groups_and_never_forces_wake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Group @bot + pure card hydrates; ignore_groups skips; unwoken group is_wake stays False."""
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "group_card")
    plugin = main_mod.VideoWatchPlugin(
        types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
        {"reactive": {"enable": True, "auto_inject_on_link": True, "ignore_groups": False}},
    )
    await plugin.initialize()
    try:
        # 1. Group @bot + pure video card -> hydrates message_str & Plain
        ev_at = _FakeMessageEvent(
            message_str="",
            segments=[_FakeAtComp("99999"), _FakeJsonComp(_bili_miniapp_payload())],
            is_private=False,
            group_id="888001",
            is_wake=True,
            is_at_or_wake_command=True,
        )
        await plugin.on_message_hydrate_video_card(ev_at)
        assert "BV1GJ411x7h7" in ev_at.message_str
        assert ev_at.stop_called is False

        # 2. Unwoken group message -> NEVER forces is_wake or is_at_or_wake_command to True
        ev_unwoken = _FakeMessageEvent(
            message_str="",
            segments=[_FakeJsonComp(_bili_miniapp_payload())],
            is_private=False,
            group_id="888001",
            is_wake=False,
            is_at_or_wake_command=False,
        )
        await plugin.on_message_hydrate_video_card(ev_unwoken)
        assert ev_unwoken.is_wake is False
        assert ev_unwoken.is_at_or_wake_command is False

        # 3. ignore_groups=True -> skips completely
        assert plugin.reactive_config is not None
        plugin.reactive_config.ignore_groups = True
        ev_ignored = _FakeMessageEvent(
            message_str="",
            segments=[_FakeAtComp("99999"), _FakeJsonComp(_bili_miniapp_payload())],
            is_private=False,
            group_id="888001",
            is_wake=True,
            is_at_or_wake_command=True,
        )
        await plugin.on_message_hydrate_video_card(ev_ignored)
        assert ev_ignored.message_str == ""
        assert ev_ignored.get_extra("_vw_card_hydrated") is None
        assert len(ev_ignored.message_obj.message) == 2

        # 4. auto_inject_on_link=False -> skips private card too
        plugin.reactive_config.ignore_groups = False
        plugin.reactive_config.auto_inject_on_link = False
        ev_disabled = _FakeMessageEvent(
            message_str="",
            segments=[_FakeJsonComp(_bili_miniapp_payload())],
            is_private=True,
        )
        await plugin.on_message_hydrate_video_card(ev_disabled)
        assert ev_disabled.message_str == ""
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_non_video_qq_json_cards_are_never_touched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Non-video JSON cards (music, red packet, check-in) must leave event.message_str untouched."""
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "non_video")
    plugin = main_mod.VideoWatchPlugin(
        types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
        {"reactive": {"enable": True, "auto_inject_on_link": True}},
    )
    await plugin.initialize()
    try:
        for payload in (
            _non_video_music_card_payload(),
            {"app": "com.tencent.mobileqq.reading", "prompt": "[签到]连续签到7天", "meta": {}},
            {"app": "com.tencent.hongbao", "prompt": "[QQ红包]恭喜发财", "meta": {}},
        ):
            ev = _FakeMessageEvent(
                message_str="",
                segments=[_FakeJsonComp(payload)],
                is_private=True,
            )
            await plugin.on_message_hydrate_video_card(ev)
            assert ev.message_str == ""
            assert ev.message_obj.message_str == ""
            assert len(ev.message_obj.message) == 1
            assert ev.get_extra("_vw_card_hydrated") is None
            assert ev.stop_called is False
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_reply_nested_json_card_handles_both_bare_at_and_text_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Quoted Reply.chain containing Comp.Json works for both pure @bot and text + reply."""
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "reply_card")
    plugin = main_mod.VideoWatchPlugin(
        types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
        {"reactive": {"enable": True, "auto_inject_on_link": True, "ignore_groups": False}},
    )
    await plugin.initialize()
    try:
        reply_comp = _FakeReplyComp(
            chain=[_FakeJsonComp(_bili_miniapp_payload(bvid="BV1xx411c7mD", desc="引用的B站视频"))],
            message_str="",  # Upstream AstrBot #9565: Reply.message_str is empty for pure JSON card
        )

        # 1. Pure @bot quoting a video card -> hydrated!
        ev_bare_reply = _FakeMessageEvent(
            message_str="",
            segments=[reply_comp, _FakeAtComp("99999")],
            is_private=False,
            group_id="888002",
        )
        await plugin.on_message_hydrate_video_card(ev_bare_reply)
        assert "引用的B站视频" in ev_bare_reply.message_str
        assert "BV1xx411c7mD" in ev_bare_reply.message_str
        assert ev_bare_reply.get_extra("_vw_card_hydrated") is True

        # 2. User text + Reply quoting a video card -> preserves user text AND still extracts ref!
        ev_text_reply = _FakeMessageEvent(
            message_str="帮我看看这个视频讲了啥",
            segments=[reply_comp],
            is_private=True,
        )
        await plugin.on_message_hydrate_video_card(ev_text_reply)
        assert ev_text_reply.message_str == "帮我看看这个视频讲了啥"
        assert ev_text_reply.get_extra("_vw_card_hydrated") is None
        refs = extract_media_refs_from_event(ev_text_reply)
        assert len(refs) == 1
        assert refs[0].platform == "bilibili"
        assert refs[0].media_id == "BV1xx411c7mD"
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_url_parser_pfurl_html_route_raw_xml_and_empty_req_prompt_fallback(
    tmp_path: Path,
) -> None:
    """Verify pfurl unquote, .html?avid= route, raw_message XML/JSON fallback, and empty req.prompt."""
    # 1. QQ redirect wrapper with percent-encoded Douyin URL (and double-encoded Bilibili URL)
    pfurl_card = _FakeJsonComp(
        {
            "app": "com.tencent.structmsg",
            "meta": {
                "news": {
                    "desc": "跳转封装抖音测试",
                    "jumpUrl": "https://c.pc.qq.com/middlem.html?pfurl=https%3A%2F%2Fv.douyin.com%2FiRNBho6u%2F",
                }
            },
        }
    )
    ev_pf = _FakeMessageEvent(message_str="", segments=[pfurl_card])
    refs_pf = extract_media_refs_from_event(ev_pf)
    assert len(refs_pf) == 1
    assert refs_pf[0].platform == "douyin"
    assert refs_pf[0].raw_url == "https://v.douyin.com/iRNBho6u/"
    assert extract_card_title_from_event(ev_pf) == "跳转封装抖音测试"

    # Bounded recursion check on malformed/cyclic nested query URL
    cyclic = "https://example.com/?url=https%3A%2F%2Fexample.com%2F%3Furl%3Dhttps%253A%252F%252Fb23.tv%252FAbCd1234"
    refs_cyclic = extract_media_refs_from_text(cyclic)
    assert any(r.platform == "bilibili" and "b23.tv/AbCd1234" in r.raw_url for r in refs_cyclic)

    # 2. Miniapp `.html?avid=...` route (previously missed without bare BV)
    html_avid_card = _FakeJsonComp(
        {
            "app": "com.tencent.miniapp_01",
            "meta": {
                "detail_1": {
                    "desc": "老番AV号测试",
                    "url": "pages/video/video.html?avid=170001&p=2",
                }
            },
        }
    )
    ev_avid = _FakeMessageEvent(message_str="", segments=[html_avid_card])
    refs_avid = extract_media_refs_from_event(ev_avid)
    assert len(refs_avid) == 1
    assert refs_avid[0].platform == "bilibili"
    assert refs_avid[0].media_id == "av170001"
    assert refs_avid[0].aid == 170001
    assert refs_avid[0].page_num == 2

    # 3. Raw OneBot11 XML segment dropped by aiocqhttp adapter (`message == []`, present in `raw_message`)
    raw_ob11 = {
        "message": [
            {
                "type": "xml",
                "data": {
                    "data": (
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<msg serviceID="1" url="https://b23.tv/XyZ9876?share=1&amp;from=qq">'
                        "<item><title>XML卡片视频标题</title></item></msg>"
                    )
                },
            }
        ],
        "raw_message": "",
    }
    ev_xml = _FakeMessageEvent(message_str="", segments=[], raw_message=raw_ob11)
    refs_xml = extract_media_refs_from_event(ev_xml)
    assert len(refs_xml) == 1
    assert refs_xml[0].platform == "bilibili"
    assert "b23.tv/XyZ9876" in refs_xml[0].raw_url
    assert extract_card_title_from_event(ev_xml) == "XML卡片视频标题"

    # Raw OneBot11 CQ:xml string fallback
    cq_xml_text = (
        '[CQ:xml,data=<?xml version="1.0"?><msg url="https://v.douyin.com/kLmNoPq/&#44;test">'
        "<item><title>CQXML抖音</title></item></msg>]"
    )
    refs_cq_xml = extract_media_refs_from_text(cq_xml_text)
    assert any(r.platform == "douyin" and "v.douyin.com/kLmNoPq" in r.raw_url for r in refs_cq_xml)

    # 4. Reactive `_inject_into_request` fills natural placeholder when `req.prompt` is empty
    store = WatchStore(tmp_path / "reactive_prompt.sqlite3")
    await store.initialize()
    try:
        svc = VideoWatchService(
            context=types.SimpleNamespace(get_all_providers=lambda: []),
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=None,
            understand_engine=types.SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        res = WatchResult(
            digest=VideoDigest(
                platform="bilibili",
                media_id="BV1GJ411x7h7",
                title_or_desc="测试视频",
                summary="测试摘要",
                confidence="high",
                mode_used="keyframes_audio",
            )
        )
        req_empty = types.SimpleNamespace(prompt="", extra_user_content_parts=[])
        svc._inject_into_request(ev_xml, req_empty, [res])
        assert req_empty.prompt == "[用户分享了视频卡片]"
        assert len(req_empty.extra_user_content_parts) == 1

        # Existing non-empty prompt must NOT be overwritten
        req_nonempty = types.SimpleNamespace(prompt="帮我看看", extra_user_content_parts=[])
        svc._inject_into_request(ev_xml, req_nonempty, [res])
        assert req_nonempty.prompt == "帮我看看"
    finally:
        await store.close()


def test_on_message_all_hook_registers_priority_300000_when_host_exposes_event_message_type(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `_on_message_all_hook(priority=300000)` wires real AstrBot filter cleanly."""
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "hook_reg")
    recorded: list[tuple[Any, int]] = []

    class _HostFilter:
        class EventMessageType:
            ALL = "ALL_SENTINEL"

        @staticmethod
        def event_message_type(msg_type: Any, *, priority: int = 0) -> Any:
            recorded.append((msg_type, priority))
            return lambda fn: fn

    monkeypatch.setattr(main_mod, "filter", _HostFilter)
    dec = main_mod._on_message_all_hook(priority=300000)

    async def _dummy(_ev: Any) -> None:
        return None

    assert dec(_dummy) is _dummy
    assert recorded == [("ALL_SENTINEL", 300000)]
