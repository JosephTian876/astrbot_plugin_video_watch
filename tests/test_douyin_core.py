"""Unit tests for Douyin core: http_fast, SharedBrowserManager, imapi_proto, and DouyinDmClient."""

from __future__ import annotations

import base64
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from video_watch.models import MediaRef, WatchConfig
from video_watch.providers.douyin.dm_client import (
    DouyinDmClient,
    clean_conversation_title,
    match_conversation_title,
)
from video_watch.providers.douyin.http_fast import HttpFastTransport
from video_watch.providers.douyin.imapi_proto import (
    build_get_by_conversation_request,
    decode_get_by_conversation_response,
    decrypt_dm_image_bytes,
    encode_field_bytes,
    encode_field_string,
    encode_field_varint,
    parse_conv_request_body,
    parse_dm_message,
)
from video_watch.providers.douyin.shared_browser import SharedBrowserManager


@pytest.mark.asyncio
async def test_douyin_http_fast_slidesinfo_without_request_source_first() -> None:
    calls: list[str] = []
    aweme_id = "7582910482910482910"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "slidesinfo" in url:
            assert "request_source=200" not in url
            return httpx.Response(
                200,
                json={
                    "aweme_details": [
                        {
                            "aweme_id": aweme_id,
                            "desc": "测试抖音短视频 #猫猫",
                            "author": {"uid": "1001", "nickname": "测试作者"},
                            "statistics": {"digg_count": 42, "comment_count": 3},
                            "video": {
                                "duration": 12000,
                                "play_addr_lowbr": {
                                    "url_list": ["https://cdn.example.test/lowbr/playwm/?id=1"]
                                },
                            },
                        }
                    ]
                },
            )
        if "comment/list" in url:
            return httpx.Response(
                200,
                json={
                    "comments": [
                        {
                            "cid": "c1",
                            "text": "太可爱了",
                            "digg_count": 9,
                            "user": {"nickname": "路人甲"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tr = HttpFastTransport(WatchConfig(), client=client)
        media = await tr.fetch_media(
            MediaRef(platform="douyin", raw_url=f"https://www.douyin.com/video/{aweme_id}", media_id=aweme_id)
        )
        assert media.platform == "douyin"
        assert media.media_id == aweme_id
        assert media.media_key == f"douyin:{aweme_id}"
        assert media.lowbr_video_urls == ["https://cdn.example.test/lowbr/play/?id=1"]
        assert len(media.comments) == 1 and media.comments[0].text == "太可爱了"
        assert len(calls) == 2


def test_imapi_proto_roundtrip_and_aes_gcm_image_decrypt() -> None:
    req = build_get_by_conversation_request("0:1:100:200", 987654321, limit=25)
    parsed = parse_conv_request_body(req)
    assert parsed == ("0:1:100:200", 987654321)

    # Encode a protobuf response with a video card + text message
    card_json = json.dumps(
        {
            "aweType": 800,
            "itemId": "7582910482910482910",
            "content_title": "猫咪打翻水杯",
            "content_name": "萌宠日常",
        },
        ensure_ascii=False,
    )
    msg_body = b"".join(
        (
            encode_field_string(1, "0:1:100:200"),
            encode_field_varint(3, 555001),
            encode_field_varint(4, 1_700_000_000_000_000),
            encode_field_varint(6, 8),
            encode_field_varint(7, 200),
            encode_field_string(8, card_json),
            encode_field_varint(11, 0),
        )
    )
    inner = encode_field_bytes(1, msg_body) + encode_field_varint(2, 12345) + encode_field_varint(3, 0)
    resp = encode_field_bytes(6, encode_field_bytes(301, inner))

    raw_msgs, next_ts, has_more = decode_get_by_conversation_response(resp)
    assert len(raw_msgs) == 1 and next_ts == 12345 and not has_more

    dm = parse_dm_message(raw_msgs[0], expected_conv_id="0:1:100:200", self_uid="100")
    assert dm is not None
    assert dm.platform == "douyin"
    assert dm.shared_platform == "douyin"
    assert dm.shared_media_id == "7582910482910482910"
    assert dm.shared_aweme_id == "7582910482910482910"
    assert "猫咪打翻水杯" in dm.text

    # AES-256-GCM decrypt check
    key = os.urandom(32)
    nonce = os.urandom(12)
    png_plain = b"\x89PNG\r\n\x1a\n" + b"payload"
    cipher = nonce + AESGCM(key).encrypt(nonce, png_plain, None)
    out_bytes, ext = decrypt_dm_image_bytes(cipher, key.hex())
    assert out_bytes == png_plain and ext == ".png"


class _FakeLocator:
    def __init__(self, png_bytes: bytes = b"\x89PNG\r\n\x1a\nfakeqr") -> None:
        self._png = png_bytes
        self.first = self

    async def count(self) -> int:
        return 1

    async def is_visible(self) -> bool:
        return True

    async def screenshot(self, path: str | None = None) -> bytes:
        if path:
            Path(path).write_bytes(self._png)
        return self._png


class _FakePage:
    def __init__(self, *, url: str = "https://www.douyin.com/chat") -> None:
        self.url = url
        self.closed = False
        self.eval_responses: list[Any] = []

    def is_closed(self) -> bool:
        return self.closed

    async def goto(self, url: str, **_kwargs: Any) -> None:
        self.url = url

    async def close(self) -> None:
        self.closed = True

    def locator(self, sel: str) -> _FakeLocator:
        if "captcha" in sel or "verify" in sel:
            loc = _FakeLocator(b"")
            loc.count = self._zero_count  # type: ignore[method-assign]
            return loc
        return _FakeLocator()

    async def _zero_count(self) -> int:
        return 0

    async def screenshot(self, path: str | None = None) -> bytes:
        data = b"\x89PNG\r\n\x1a\npageqr"
        if path:
            Path(path).write_bytes(data)
        return data

    async def evaluate(self, _script: str, *_args: Any) -> Any:
        if self.eval_responses:
            return self.eval_responses.pop(0)
        return {}


class _FakeContext:
    def __init__(self, cookies: list[dict[str, Any]]) -> None:
        self._cookies = list(cookies)
        self.pages: list[_FakePage] = []
        self.cleared = False

    async def cookies(self, _url: str = "") -> list[dict[str, Any]]:
        return list(self._cookies)

    async def add_cookies(self, items: list[dict[str, Any]]) -> None:
        self._cookies.extend(items)

    async def clear_cookies(self) -> None:
        self._cookies.clear()
        self.cleared = True

    async def new_page(self) -> _FakePage:
        p = _FakePage()
        self.pages.append(p)
        return p

    async def close(self) -> None:
        for p in self.pages:
            p.closed = True


@pytest.mark.asyncio
async def test_shared_browser_qr_bytes_and_logout(tmp_path: Path) -> None:
    cfg = WatchConfig(browser_user_data_dir=str(tmp_path / "profile"), browser_enabled=True)
    mgr = SharedBrowserManager(cfg)
    fake_ctx = _FakeContext(cookies=[])
    mgr._context = fake_ctx  # type: ignore[assignment]

    png, res = await mgr.capture_login_qr_bytes()
    assert res.ok and res.reason == "qr_captured"
    assert png is not None and png.startswith(b"\x89PNG")

    # Simulate user scanning -> sessionid cookie appears
    fake_ctx._cookies.append({"name": "sessionid", "value": "mock_session_val"})
    poll_res = await mgr.poll_login_once()
    assert poll_res.ok and poll_res.reason == "logged_in"
    assert mgr.is_logged_in is True

    # Logout must clear cookies and reset state
    await mgr.logout()
    assert fake_ctx.cleared is True
    assert mgr.is_logged_in is False
    assert mgr.self_uid == ""


@pytest.mark.asyncio
async def test_douyin_dm_list_recent_conversations_and_empty_uid_fail_closed(tmp_path: Path) -> None:
    cfg = WatchConfig(browser_user_data_dir=str(tmp_path / "profile"))
    mgr = SharedBrowserManager(cfg)
    fake_page = _FakePage(url="https://www.douyin.com/chat")
    fake_ctx = _FakeContext(cookies=[{"name": "sessionid", "value": "sess_ok"}])
    mgr._context = fake_ctx  # type: ignore[assignment]
    mgr._chat_page = fake_page  # type: ignore[assignment]

    client = DouyinDmClient(mgr, cfg)
    fake_page.eval_responses = [
        [
            {
                "title": "阿明\n12:30\n2",
                "subtitle": "这个视频太好笑了",
                "full_text": "阿明\n这个视频太好笑了\n12:30",
                "avatar": "https://img.example.test/a.jpg",
            },
            {
                "title": "阿明\n12:30",
                "subtitle": "重复条目应去重",
                "full_text": "阿明",
                "avatar": "",
            },
            {
                "title": "小红",
                "subtitle": "",
                "full_text": "小红\n刚刚发了条语音\n昨天",
                "avatar": "https://img.example.test/b.jpg",
            },
        ]
    ]
    contacts = await client.list_recent_conversations(limit=10)
    assert len(contacts) == 2
    assert contacts[0].platform == "douyin"
    assert contacts[0].nickname == "阿明"
    assert contacts[0].avatar == "https://img.example.test/a.jpg"
    assert contacts[0].subtitle == "这个视频太好笑了"
    assert contacts[1].nickname == "小红" and contacts[1].subtitle == "刚刚发了条语音"

    # Fail-closed guard when self_uid stays empty during poll_conversation
    client.conv_cache["阿明"] = ("0:1:100:200", 123456)
    msg_body = (
        encode_field_string(1, "0:1:100:200")
        + encode_field_varint(3, 999)
        + encode_field_varint(4, 1_700_000_000_000_000)
        + encode_field_varint(6, 7)
        + encode_field_varint(7, 200)
        + encode_field_string(8, '{"text":"hello"}')
    )
    resp_proto = encode_field_bytes(6, encode_field_bytes(301, encode_field_bytes(1, msg_body)))
    resp_b64 = base64.b64encode(resp_proto).decode("ascii")

    @asynccontextmanager
    async def _fast_chat_tab(ensure_url: bool = True):
        yield fake_page

    mgr.chat_tab = _fast_chat_tab  # type: ignore[method-assign]

    async def _empty_self(_page: Any) -> tuple[str, str]:
        return "", ""

    mgr._read_self_user_info = _empty_self  # type: ignore[method-assign]
    fake_page.eval_responses = [resp_b64, {}]
    # Use very short self_uid hydration wait via monkeypatched method
    async def _fast_hydrate(page: Any, **_kw: Any) -> tuple[str, str]:
        return "", ""

    client._hydrate_self_user_info_locked = _fast_hydrate  # type: ignore[method-assign]
    polled = await client.poll_conversation("阿明", decrypt_images=False)
    assert polled == []

    assert clean_conversation_title("小明\n昨天\n3+") == "小明"
    assert match_conversation_title(["大明", "小明\n10:00"], "小明") == 1
