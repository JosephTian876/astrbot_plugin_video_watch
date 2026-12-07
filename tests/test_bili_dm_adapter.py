"""Tests for BilibiliPlatformAdapter (pure HTTP) and DouyinPlatformAdapter parity."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

import pytest

from video_watch.models import DmMessage, WatchConfig
from video_watch.providers.base import AuthExpiredError, BilibiliTransportError, DouyinTransportError, RateLimitError
from video_watch.providers.bilibili.dm_adapter import (
    BilibiliMessageEvent,
    BilibiliPlatformAdapter,
    Image,
    MessageChain,
    Plain,
    bind_bilibili_runtime,
    build_astrbot_message_from_bili_dm,
    unbind_bilibili_runtime,
)
from video_watch.providers.douyin.dm_adapter import (
    DouyinPlatformAdapter,
    bind_shared_runtime,
    build_astrbot_message_from_dm,
    extract_peer_uid_from_conv_id,
    unbind_shared_runtime,
)
from video_watch.url_parser import extract_media_refs_from_event


class _FakeBiliAuth:
    def __init__(self, *, logged_in: bool = True, self_mid: int = 11111) -> None:
        self._logged = logged_in
        self.self_mid = self_mid

    def is_logged_in(self) -> bool:
        return self._logged


class _FakeBiliDmClient:
    def __init__(self, batches: list[list[DmMessage]] | None = None) -> None:
        self.batches = list(batches or [])
        self.poll_include_self_flags: list[bool] = []
        self.sent_texts: list[tuple[str, str]] = []
        self.sent_images: list[tuple[str, Any]] = []
        self.fail_send_text = False
        self.raise_on_send: Exception | None = None

    async def poll_conversation(
        self,
        talker_uid: int | str,
        *,
        begin_seqno: int = 0,
        sender_nickname: str = "",
        include_self: bool = False,
        **_kwargs: Any,
    ) -> list[DmMessage]:
        self.poll_include_self_flags.append(bool(include_self))
        if not self.batches:
            return []
        return self.batches.pop(0)

    async def send_text(self, receiver_uid: int | str, text: str, **_kwargs: Any) -> list[int]:
        if self.raise_on_send is not None:
            raise self.raise_on_send
        if self.fail_send_text:
            return []
        self.sent_texts.append((str(receiver_uid), text))
        return [9001]

    async def send_image(self, receiver_uid: int | str, payload: Any) -> int:
        if self.raise_on_send is not None:
            raise self.raise_on_send
        self.sent_images.append((str(receiver_uid), payload))
        return 9002


@pytest.mark.asyncio
async def test_bili_adapter_contract_bootstrap_card_and_peer_persistence(tmp_path: Path) -> None:
    auth = _FakeBiliAuth(logged_in=True, self_mid=11111)
    boot_msg = DmMessage(
        platform="bilibili",
        server_id=1001,
        seqno=10,
        conv_id="22222",
        sender_uid="22222",
        sender_nickname="小哔",
        type_code=1,
        text="历史消息不应重放",
    )
    boot_self_msg = DmMessage(
        platform="bilibili",
        server_id=10015,
        seqno=12,
        conv_id="22222",
        sender_uid="11111",
        sender_nickname="我自己",
        type_code=1,
        text="我刚发出的历史消息",
    )
    card_msg = DmMessage(
        platform="bilibili",
        server_id=1002,
        seqno=13,
        conv_id="22222",
        sender_uid="22222",
        sender_nickname="小哔",
        type_code=7,
        text="[分享了B站视频《高能剪辑》] https://www.bilibili.com/video/BV1GJ411x7h7",
        shared_media_id="BV1GJ411x7h7",
        shared_platform="bilibili",
        shared_media_hint="video",
        shared_title="高能剪辑",
        shared_author="测试UP",
    )
    dm_client = _FakeBiliDmClient(batches=[[boot_msg, boot_self_msg], [card_msg]])
    peer_map = tmp_path / "bili_peer_map.json"
    bind_bilibili_runtime(
        auth,  # type: ignore[arg-type]
        dm_client,  # type: ignore[arg-type]
        watch_config=WatchConfig(bili_inter_bubble_delay_min_s=0.0, bili_inter_bubble_delay_max_s=0.0),
        temp_dir=tmp_path / "tmp",
        peer_map_path=peer_map,
    )
    try:
        queue: asyncio.Queue[Any] = asyncio.Queue()
        adapter = BilibiliPlatformAdapter(
            {"id": "bilibili_main", "type": "bilibili", "enable": True, "watched_uids": ["22222"]},
            {},
            queue,
        )
        # Verify exact AstrBot + private_companion contract
        meta = adapter.meta()
        assert meta.name == "bilibili"
        assert meta.id == "bilibili_main"
        assert meta.support_streaming_message is False
        assert meta.support_proactive_message is True
        assert adapter.appid == "bilibili_main"
        assert adapter.app_id == "bilibili_main"

        client1 = adapter.get_client()
        client2 = adapter.get_client()
        assert client1 is not None and client1 is client2
        assert client1.is_shutting_down is False
        assert client1.is_closed() is False

        # Poll 1: bootstrap passes include_self=True, captures self-sent seqno=12, preserves peer nickname="小哔"
        assert await adapter.poll_once() == 0
        assert dm_client.poll_include_self_flags == [True]
        assert adapter._high_water_seqnos["22222"] == 12
        assert adapter._peer_nicknames["22222"] == "小哔"
        assert queue.empty()
        assert peer_map.is_file()

        # Poll 2: subsequent poll uses include_self=False and commits BilibiliMessageEvent
        assert await adapter.poll_once() == 1
        assert dm_client.poll_include_self_flags == [True, False]
        ev = queue.get_nowait()
        assert isinstance(ev, BilibiliMessageEvent)
        assert ev.bot is client1
        assert ev.adapter is adapter
        assert ev.session_id == "22222"
        assert ev.message_str.count("https://www.bilibili.com/video/BV1GJ411x7h7") == 1
        refs = extract_media_refs_from_event(ev)
        assert len(refs) == 1
        assert refs[0].platform == "bilibili"
        assert refs[0].media_id == "BV1GJ411x7h7"

        # Restart adapter -> loads persisted peer nickname from bili_peer_map.json
        adapter2 = BilibiliPlatformAdapter(
            {"id": "bilibili_main", "type": "bilibili", "enable": True, "watched_uids": ["22222"]},
            {},
            asyncio.Queue(),
        )
        assert adapter2._peer_nicknames.get("22222") == "小哔"
        await adapter2.terminate()
        await adapter.terminate()
        assert adapter.get_client() is None
        assert client1.is_closed() is True
    finally:
        unbind_bilibili_runtime()


@pytest.mark.asyncio
async def test_bili_adapter_outbound_send_streaming_and_fail_loud(tmp_path: Path) -> None:
    auth = _FakeBiliAuth(logged_in=True, self_mid=11111)
    dm_client = _FakeBiliDmClient()
    bind_bilibili_runtime(
        auth,  # type: ignore[arg-type]
        dm_client,  # type: ignore[arg-type]
        watch_config=WatchConfig(bili_inter_bubble_delay_min_s=0.0, bili_inter_bubble_delay_max_s=0.0),
    )
    try:
        adapter = BilibiliPlatformAdapter(
            {"id": "bilibili_main", "type": "bilibili", "enable": True, "watched_uids": ["22222"]},
            {},
            asyncio.Queue(),
        )
        img_file = tmp_path / "pic.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        # 1. Text + Image + droppable Record/Poke
        record_comp = types.SimpleNamespace(type="Record", file="voice.wav")
        poke_comp = types.SimpleNamespace(type="Poke")
        chain = MessageChain([Plain("你好呀"), record_comp, poke_comp, Image.fromFileSystem(str(img_file))])
        session = types.SimpleNamespace(session_id="22222")
        await adapter.send_by_session(session, chain)
        assert dm_client.sent_texts == [("22222", "你好呀")]
        assert len(dm_client.sent_images) == 1

        # 2. Streaming chunk collection via BilibiliMessageEvent.send_streaming
        abm = build_astrbot_message_from_bili_dm(
            DmMessage(platform="bilibili", server_id=5, seqno=5, conv_id="22222", sender_uid="22222", text="hi"),
            peer_nickname="小哔",
            self_id="11111",
        )
        ev = BilibiliMessageEvent(
            "hi", abm, adapter.meta(), "22222", adapter=adapter, client=adapter.get_client()
        )

        async def _gen():
            yield MessageChain([Plain("第一段")])
            yield MessageChain([Plain("第二段")])

        await ev.send_streaming(_gen())
        assert dm_client.sent_texts[-1] == ("22222", "第一段第二段")

        # 3. Fail-loud on non-numeric session_id
        with pytest.raises(BilibiliTransportError):
            await adapter.send_by_session(types.SimpleNamespace(session_id="not_a_uid"), MessageChain([Plain("hi")]))

        # 4. Fail-loud on empty send_text return
        dm_client.fail_send_text = True
        with pytest.raises(BilibiliTransportError):
            await adapter.send_by_session(session, MessageChain([Plain("hi")]))
        dm_client.fail_send_text = False

        # 5. AuthExpiredError flips get_client() -> None
        dm_client.raise_on_send = AuthExpiredError("expired")
        with pytest.raises(AuthExpiredError):
            await adapter.send_by_session(session, MessageChain([Plain("hi")]))
        assert adapter.get_client() is None

        # 6. RateLimitError marks rate-limited & get_client() -> None until cleared
        adapter.clear_rate_limit()
        assert adapter.get_client() is not None
        dm_client.raise_on_send = RateLimitError("21046")
        with pytest.raises(RateLimitError):
            await adapter.send_by_session(session, MessageChain([Plain("hi")]))
        assert adapter.is_rate_limited() is True
        assert adapter.get_client() is None
        adapter.clear_rate_limit()
        assert adapter.get_client() is not None
        await adapter.terminate()
    finally:
        unbind_bilibili_runtime()


@pytest.mark.asyncio
async def test_douyin_adapter_regression_parity(tmp_path: Path) -> None:
    assert extract_peer_uid_from_conv_id("0:1:100:200", "100") == "200"
    msg = DmMessage(
        platform="douyin",
        server_id=103,
        conv_id="0:1:100:200",
        sender_uid="200",
        shared_media_id="7660875690212492466",
        shared_platform="douyin",
        shared_media_hint="video",
        text="[转发视频] https://www.douyin.com/video/7660875690212492466",
        image_bytes_list=[(b"\xff\xd8\xff\xe0JPEG", ".jpg")],
    )
    abm = build_astrbot_message_from_dm(
        msg, friend_name="小明", self_id="100", inbound_image_dir=tmp_path / "imgs"
    )
    assert abm.message_str.count("https://www.douyin.com/video/7660875690212492466") == 1
    assert (tmp_path / "imgs" / "dm_103_01.jpg").is_file()

    # Fail-loud when unhealthy
    unbind_shared_runtime()
    dy_adapter = DouyinPlatformAdapter({"id": "douyin_main", "type": "douyin"}, {}, asyncio.Queue())
    with pytest.raises(DouyinTransportError):
        await dy_adapter.send_by_session(types.SimpleNamespace(session_id="200"), MessageChain([Plain("hi")]))
    await dy_adapter.terminate()
