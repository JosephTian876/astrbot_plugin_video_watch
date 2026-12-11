"""Unit tests for Bilibili core: WBI signing, QR auth, buvid anti-412, HTTP media/subtitles/danmaku, and Web DM."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from video_watch.models import MediaRef, VideoMedia, WatchConfig
from video_watch.providers.base import (
    AuthExpiredError,
    BilibiliTransportError,
    MediaTooLargeError,
    RateLimitError,
)
from video_watch.providers.bilibili.auth import (
    BilibiliAuthManager,
    extract_auth_cookies_from_poll,
)
from video_watch.providers.bilibili.dm_client import (
    BilibiliDmClient,
    chunk_bili_dm_text,
    convert_image_for_bili_dm,
    parse_bili_dm_message,
)
from video_watch.providers.bilibili.http_client import (
    BilibiliHttpClient,
    is_valid_ai_subtitle_url,
    parse_danmaku_xml,
    strip_html_tags,
)
from video_watch.providers.bilibili.wbi import (
    WbiSigner,
    derive_mixin_key,
    sign_wbi_params,
)


def test_wbi_signing_known_vector_and_sanitization() -> None:
    img_key = "7cd084941338484aae1ad9425b84077c"
    sub_key = "4932caff0ff746eab6f01bf08b70ac45"
    mixin = derive_mixin_key(img_key, sub_key)
    assert mixin == "ea1db124af3c7062474693fa704f4ff8"

    signed = sign_wbi_params(
        {"foo": "114", "bar": "514", "baz": "hello world!'()*"},
        img_key,
        sub_key,
        wts=1702204169,
    )
    assert signed["baz"] == "hello world"
    assert signed["wts"] == "1702204169"
    expected_q = urllib.parse.urlencode(
        {"bar": "514", "baz": "hello world", "foo": "114", "wts": "1702204169"},
        quote_via=urllib.parse.quote,
    )
    assert "%20" in expected_q
    expected_rid = hashlib.md5((expected_q + mixin).encode("utf-8")).hexdigest()
    assert signed["w_rid"] == expected_rid


@pytest.mark.asyncio
async def test_bili_auth_buvid_qr_set_cookie_health_and_logout(tmp_path: Path) -> None:
    poll_stage = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": "MOCK_BUVID3_VAL", "b_4": "MOCK_BUVID4_VAL"}},
            )
        if "/qrcode/generate" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "url": "https://passport.bilibili.com/h5-app/passport/login/scan?navhide=1&qrcode_key=qk123",
                        "qrcode_key": "qk123",
                    },
                },
            )
        if "/qrcode/poll" in url:
            stage = poll_stage[0]
            poll_stage[0] += 1
            if stage == 0:
                return httpx.Response(200, json={"code": 0, "data": {"code": 86101, "message": "未扫码"}})
            if stage == 1:
                return httpx.Response(200, json={"code": 0, "data": {"code": 86090, "message": "已扫码"}})
            if stage == 2:
                return httpx.Response(200, json={"code": 0, "data": {"code": 86038, "message": "已失效"}})
            # Stage 3: 2026 live behavior — data.url is empty, cookies delivered via Set-Cookie headers!
            return httpx.Response(
                200,
                headers=[
                    ("set-cookie", "SESSDATA=mock_sess_token_abc; Path=/; HttpOnly"),
                    ("set-cookie", "bili_jct=mock_csrf_xyz; Path=/"),
                    ("set-cookie", "DedeUserID=424242; Path=/"),
                    ("set-cookie", "DedeUserID__ckMd5=mockmd5; Path=/"),
                    ("set-cookie", "sid=mocksid; Path=/"),
                ],
                json={"code": 0, "data": {"code": 0, "url": "", "refresh_token": "mock_rt_1"}},
            )
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "mid": 424242,
                        "uname": "测试小号",
                        "face": "https://i0.hdslb.com/bfs/face/test.jpg",
                        "level_info": {"current_level": 5},
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        },
                    },
                },
            )
        if "/cookie/info" in url:
            return httpx.Response(200, json={"code": 0, "data": {"refresh": True, "timestamp": 1700000000}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        qr = await auth.start_qr_login()
        assert qr["qrcode_key"] == "qk123"
        assert bytes(qr["qr_png_bytes"]).startswith(b"\x89PNG")
        assert auth.buvid3 == "MOCK_BUVID3_VAL" and auth.buvid4 == "MOCK_BUVID4_VAL"

        assert (await auth.poll_qr_login("qk123"))["status"] == "waiting"
        assert (await auth.poll_qr_login("qk123"))["status"] == "scanned"
        assert (await auth.poll_qr_login("qk123"))["status"] == "expired"

        ok_res = await auth.poll_qr_login("qk123")
        assert ok_res["status"] == "logged_in"
        assert auth.is_logged_in() is True

        info = auth.get_account_info()
        assert info.is_logged_in is True
        assert info.mid == 424242
        assert info.uname == "测试小号"
        assert info.level == 5
        # Ensure SESSDATA/bili_jct never leak in account_info dict!
        dumped = json.dumps(info.to_dict(), ensure_ascii=False)
        assert "mock_sess_token_abc" not in dumped
        assert "mock_csrf_xyz" not in dumped

        health = await auth.check_cookie_health()
        assert health["ok"] is True and health["need_refresh"] is True

        # Persistence reload check
        auth_reloaded = BilibiliAuthManager(tmp_path, http_client=client)
        assert auth_reloaded.is_logged_in() is True
        assert auth_reloaded.self_mid == 424242

        # Logout clears auth secrets while keeping buvid3/buvid4
        await auth.logout()
        assert auth.is_logged_in() is False
        assert auth.buvid3 == "MOCK_BUVID3_VAL"
        assert auth.buvid4 == "MOCK_BUVID4_VAL"
        assert "SESSDATA" not in auth.get_cookies_dict(include_auth=True)


def test_extract_auth_cookies_url_fallback() -> None:
    resp = httpx.Response(200)
    cookies = extract_auth_cookies_from_poll(
        resp,
        {
            "url": "https://www.bilibili.com/?DedeUserID=12345&SESSDATA=url_sess&bili_jct=url_csrf"
        },
    )
    assert cookies["SESSDATA"] == "url_sess"
    assert cookies["bili_jct"] == "url_csrf"
    assert cookies["DedeUserID"] == "12345"


def test_ai_subtitle_validation_danmaku_deflate_and_html_strip() -> None:
    # Mismatched long stem (>32 chars) must be rejected
    bad_url = "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/999999888888abcdef0123456789abcdef0123.json"
    good_url = "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001279786abcdef0123456789abcdef0123.json"
    assert is_valid_ai_subtitle_url(bad_url, aid=170001, cid=279786) is False
    assert is_valid_ai_subtitle_url(good_url, aid=170001, cid=279786) is True

    # Raw deflate danmaku XML decompression + even sampling
    xml_items = "".join(
        f'<d p="{i * 5}.0,1,25,16777215,1700000000,0,abcd,{i}">弹幕第{i}条</d>'
        for i in range(1, 41)
    )
    xml_raw = f"<i>{xml_items}</i>".encode("utf-8")
    comp = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
    deflated = comp.compress(xml_raw) + comp.flush()
    sampled = parse_danmaku_xml(deflated, max_items=15)
    assert len(sampled) == 15
    assert "弹幕第1条" in sampled[0]
    assert "弹幕第40条" in sampled[-1]

    assert strip_html_tags('<em class="keyword">猫猫</em> &amp; 狗狗') == "猫猫 & 狗狗"


@pytest.mark.asyncio
async def test_bili_http_client_fetch_subtitles_danmaku_and_cdn_no_sessdata(tmp_path: Path) -> None:
    cdn_request_headers: list[dict[str, str]] = []
    view_attempts = [0]

    xml_body = '<i><d p="3.2,1,25,16777215,1,0,aa,1">前方高能</d><d p="12.5,1,25,16777215,1,0,bb,2">太强了</d></i>'
    comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    deflated_dm = comp.compress(xml_body.encode("utf-8")) + comp.flush()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "b23.tv/shortBV" in url:
            return httpx.Response(
                302,
                headers={"location": "https://www.bilibili.com/video/BV1xx411c7mD?p=2"},
            )
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3_TEST", "b_4": "B4_TEST"}})
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if "/x/web-interface/view" in url:
            # Verify buvid3/buvid4 are attached on every API call
            assert "buvid3=B3_TEST" in request.headers.get("cookie", "")
            view_attempts[0] += 1
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1xx411c7mD",
                        "aid": 170001,
                        "cid": 111111,
                        "title": "经典多P测试视频",
                        "desc": "视频简介内容",
                        "duration": 65,
                        "tname": "科技",
                        "pic": "//i0.hdslb.com/bfs/archive/cover.jpg",
                        "owner": {"mid": 888, "name": "示例UP主", "face": "//i0.hdslb.com/f.jpg"},
                        "stat": {"view": 10000, "like": 500, "coin": 120, "favorite": 80, "danmaku": 45, "reply": 20},
                        "pages": [
                            {"page": 1, "cid": 111111, "part": "第一集", "duration": 65},
                            {"page": 2, "cid": 222222, "part": "第二集", "duration": 48},
                        ],
                    },
                },
            )
        if "/x/tag/archive/tags" in url:
            return httpx.Response(200, json={"code": 0, "data": [{"tag_name": "Python"}, {"tag_name": "编程"}]})
        if "/x/v2/reply/wbi/main" in url:
            assert "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "replies": [
                            {
                                "rpid": 1,
                                "like": 99,
                                "member": {"uname": "热评观众"},
                                "content": {"message": "讲得非常清楚！"},
                            }
                        ]
                    },
                },
            )
        if "/x/player/wbi/v2" in url:
            assert "cid=222222" in url and "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "subtitle": {
                            "subtitles": [
                                {
                                    "lan": "ai-zh",
                                    "subtitle_url": "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/999999999999abcdef0123456789abcdef0123.json",
                                },
                                {
                                    "lan": "ai-zh",
                                    "subtitle_url": "//aisubtitle.hdslb.com/bfs/ai_subtitle/prod/170001222222abcdef0123456789abcdef0123.json",
                                },
                            ]
                        }
                    },
                },
            )
        if "aisubtitle.hdslb.com" in url:
            assert "170001222222" in url
            assert "SESSDATA" not in request.headers.get("cookie", "")
            return httpx.Response(
                200,
                json={
                    "body": [
                        {"from": 1.0, "to": 4.0, "content": "大家好欢迎来到第二集"},
                        {"from": 5.0, "to": 9.0, "content": "今天演示异步编程"},
                    ]
                },
            )
        if "comment.bilibili.com/222222.xml" in url:
            return httpx.Response(200, content=deflated_dm)
        if "/x/player/wbi/playurl" in url:
            assert "fnval=1" in url and "platform=html5" in url and "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "durl": [{"url": "https://upos-sz-mirror.bilivideo.com/test_480p.mp4"}]
                    },
                },
            )
        if "bilivideo.com/test_480p.mp4" in url:
            cdn_request_headers.append(dict(request.headers))
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"x" * 2048)
        if "/x/web-interface/wbi/search/type" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "result": [
                            {
                                "bvid": "BV1AB4y1k7Zx",
                                "title": '<em class="keyword">猫猫</em>跳水',
                                "description": "超可爱",
                                "author": "萌宠UP",
                                "duration": "2:15",
                                "play": 5500,
                                "like": 300,
                                "tag": "宠物,搞笑",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        # Simulate logged-in cookies so we can verify SESSDATA is NEVER sent to CDN!
        auth._sessdata = "SECRET_SESSDATA_MUST_NOT_LEAK_TO_CDN"
        auth._bili_jct = "SECRET_CSRF"

        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)
        media = await bili.fetch_media(
            MediaRef(platform="bilibili", raw_url="https://b23.tv/shortBV")
        )
        assert media.platform == "bilibili"
        assert media.media_id == "BV1xx411c7mD"
        assert media.aid == 170001 and media.cid == 222222 and media.page_num == 2
        assert "[P2: 第二集]" in media.title
        assert media.tags == ["Python", "编程"]
        assert len(media.comments) == 1 and "讲得非常清楚" in media.comments[0].text
        assert len(media.subtitles) == 2 and "大家好欢迎来到第二集" in media.subtitles[0]
        assert len(media.danmaku) == 2 and "前方高能" in media.danmaku[0]
        assert media.lowbr_video_urls == ["https://upos-sz-mirror.bilivideo.com/test_480p.mp4"]

        # Download MP4 and assert SESSDATA was NOT sent to bilivideo.com!
        saved = await bili.download_video(media, tmp_path / "out.mp4")
        assert saved.is_file() and saved.stat().st_size > 1000
        assert len(cdn_request_headers) == 1
        assert "cookie" not in {k.lower() for k in cdn_request_headers[0]}
        assert cdn_request_headers[0].get("referer") == "https://www.bilibili.com/"

        # Search strips HTML tags
        results = await bili.search_videos("猫猫", limit=5)
        assert len(results) == 1
        assert results[0].title == "猫猫跳水"
        assert results[0].duration_s == 135.0


@pytest.mark.asyncio
async def test_bili_http_412_wbi_retry_and_rate_limit(tmp_path: Path) -> None:
    hits = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        }
                    },
                },
            )
        if "/x/web-interface/wbi/search/type" in url:
            hits[0] += 1
            return httpx.Response(200, json={"code": -352, "message": "风控校验失败"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)
        with pytest.raises(RateLimitError):
            await bili.search_videos("测试")
        # Retried exactly once after invalidating WBI keys
        assert hits[0] == 2


@pytest.mark.asyncio
async def test_bili_dm_client_friends_poll_send_image_card_and_errors(tmp_path: Path) -> None:
    sent_posts: list[dict[str, Any]] = []
    send_behavior = ["ok"]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "mid": 10001,
                        "uname": "机器人小号",
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        },
                    },
                },
            )
        if "/get_sessions" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "session_list": [
                            {
                                "talker_id": 20002,
                                "session_type": 1,
                                "last_msg": {"msg_type": 1, "content": '{"content":"晚上好"}'},
                            },
                            {
                                "talker_id": 30003,
                                "session_type": 1,
                                "last_msg": {"msg_type": 7, "content": '{"title":"可爱猫咪"}'},
                            },
                        ]
                    },
                },
            )
        if "/account/v1/user/cards" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": [{"mid": 20002, "name": "好友小蓝", "face": "//i0.hdslb.com/u2.jpg"}],
                },
            )
        if "/x/web-interface/card" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {"card": {"mid": "30003", "name": "好友小红", "face": "//i0.hdslb.com/u3.jpg"}},
                },
            )
        if "/fetch_session_msgs" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "messages": [
                            {
                                "msg_key": 101,
                                "msg_seqno": 10,
                                "sender_uid": 10001,
                                "msg_type": 1,
                                "msg_status": 0,
                                "timestamp": 1700000001,
                                "content": '{"content":"我自己发的消息应跳过"}',
                            },
                            {
                                "msg_key": 102,
                                "msg_seqno": 11,
                                "sender_uid": 20002,
                                "msg_type": 5,
                                "msg_status": 0,
                                "timestamp": 1700000002,
                                "content": '{"content":"撤回消息应跳过"}',
                            },
                            {
                                "msg_key": 103,
                                "msg_seqno": 12,
                                "sender_uid": 20002,
                                "msg_type": 1,
                                "msg_status": 0,
                                "timestamp": 1700000003,
                                "content": '{"content":"你好呀"}',
                            },
                            {
                                "msg_key": 104,
                                "msg_seqno": 13,
                                "sender_uid": 20002,
                                "msg_type": 7,
                                "msg_status": 0,
                                "timestamp": 1700000004,
                                "content": json.dumps(
                                    {
                                        "bvid": "BV1xx411c7mD",
                                        "id": 170001,
                                        "title": "猫猫视频",
                                        "author": "萌宠君",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        ]
                    },
                },
            )
        if "/upload_bfs" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "image_url": "https://i0.hdslb.com/bfs/new_dyn/uploaded.png",
                        "image_width": 32,
                        "image_height": 32,
                    },
                },
            )
        if "/web_im/v1/web_im/send_msg" in url:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            form = urllib.parse.parse_qs(request.content.decode("utf-8"))
            sent_posts.append({"qs": qs, "form": form})
            mode = send_behavior[0]
            if mode == "timeout":
                raise httpx.ReadTimeout("simulated timeout")
            if mode == "auth_expired":
                return httpx.Response(200, json={"code": -101, "message": "未登录"})
            if mode == "rate_limit":
                return httpx.Response(200, json={"code": 21046, "message": "频控限制"})
            return httpx.Response(200, json={"code": 0, "data": {"msg_key": 777001}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        auth._sessdata = "mock_sess"
        auth._bili_jct = "mock_csrf"
        auth._mid = 10001
        auth.buvid3 = "B3"
        auth.buvid4 = "B4"
        auth.buvid_fetched_at = 9_999_999_999.0

        dm = BilibiliDmClient(
            auth,
            WatchConfig(bili_inter_bubble_delay_min_s=0.0, bili_inter_bubble_delay_max_s=0.0),
            raw_http_client=client,
        )

        # 1. Recent friends with user/cards + web-interface/card fallback
        friends = await dm.list_recent_friends(limit=10)
        assert len(friends) == 2
        assert friends[0].id == "20002" and friends[0].nickname == "好友小蓝" and friends[0].subtitle == "晚上好"
        assert friends[1].id == "30003" and friends[1].nickname == "好友小红" and "可爱猫咪" in friends[1].subtitle

        # 2. Poll conversation: skips self + recalled, decodes text + msg_type=7 video card
        msgs = await dm.poll_conversation(20002, begin_seqno=5, sender_nickname="好友小蓝")
        assert len(msgs) == 2
        assert msgs[0].text == "你好呀" and msgs[0].seqno == 12
        assert msgs[1].shared_platform == "bilibili"
        assert msgs[1].shared_media_id == "BV1xx411c7mD"
        assert msgs[1].shared_canonical_url == "https://www.bilibili.com/video/BV1xx411c7mD"

        # 2b. Bootstrap poll with include_self=True captures self-sent seqnos too
        boot_msgs = await dm.poll_conversation(
            20002, begin_seqno=0, sender_nickname="好友小蓝", include_self=True
        )
        assert [m.seqno for m in boot_msgs] == [10, 12, 13]
        assert boot_msgs[0].sender_uid == "10001"

        # 3. Send text verifies WBI params (w_sender_uid, w_receiver_id, w_dev_id) & matching msg[dev_id]
        keys = await dm.send_text(20002, "测试回复一条消息", inter_bubble_sleep=False)
        assert keys == [777001]
        last = sent_posts[-1]
        assert "w_rid" in last["qs"] and "wts" in last["qs"]
        assert last["qs"]["w_dev_id"][0] == last["form"]["msg[dev_id]"][0]
        assert last["form"]["csrf"][0] == "mock_csrf"
        assert json.loads(last["form"]["msg[content]"][0]) == {"content": "测试回复一条消息"}

        # 4. WEBP -> PNG conversion + upload_bfs + msg_type=2 send
        webp_buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(20, 120, 220)).save(webp_buf, format="WEBP")
        out_bytes, fname, mime, w, h, img_type = convert_image_for_bili_dm(webp_buf.getvalue())
        assert fname == "image.png" and mime == "image/png" and img_type == "png" and (w, h) == (32, 32)
        assert out_bytes.startswith(b"\x89PNG")

        img_key = await dm.send_image(20002, webp_buf.getvalue())
        assert img_key == 777001
        assert sent_posts[-1]["form"]["msg[msg_type]"][0] == "2"

        # 5. Native video card share (msg_type=7)
        bili_media = VideoMedia(
            platform="bilibili",
            media_id="BV1xx411c7mD",
            bvid="BV1xx411c7mD",
            aid=170001,
            title="经典视频",
            cover_url="https://i0.hdslb.com/cover.jpg",
        )
        card_res = await dm.share_video_card(20002, bili_media)
        assert card_res.ok and card_res.platform == "bilibili" and card_res.msg_key == 777001
        card_json = json.loads(sent_posts[-1]["form"]["msg[content]"][0])
        assert card_json["bvid"] == "BV1xx411c7mD" and card_json["id"] == 170001 and card_json["source"] == 5

        # 6. NEVER auto-retry send_msg on network timeout!
        before_count = len(sent_posts)
        send_behavior[0] = "timeout"
        with pytest.raises(BilibiliTransportError):
            await dm.send_text(20002, "超时不重试", inter_bubble_sleep=False)
        assert len(sent_posts) == before_count + 1

        # 7. Exact error code mapping (-101 -> AuthExpiredError, 21046 -> RateLimitError)
        send_behavior[0] = "auth_expired"
        with pytest.raises(AuthExpiredError):
            await dm.send_text(20002, "expired", inter_bubble_sleep=False)

        send_behavior[0] = "rate_limit"
        with pytest.raises(RateLimitError):
            await dm.send_text(20002, "rate", inter_bubble_sleep=False)

        # 8. Text chunking <= 500 chars & msg_type=2 parsing
        long_chunks = chunk_bili_dm_text("测试" * 400, max_chars=500)
        assert len(long_chunks) >= 2 and all(len(c) <= 500 for c in long_chunks)
        img_msg = parse_bili_dm_message(
            {
                "msg_key": 200,
                "msg_seqno": 20,
                "sender_uid": 20002,
                "msg_type": 2,
                "msg_status": 0,
                "content": '{"url":"//i0.hdslb.com/bfs/dm.jpg"}',
            },
            talker_uid=20002,
            self_mid=10001,
        )
        assert img_msg is not None and img_msg.image_urls == ["https://i0.hdslb.com/bfs/dm.jpg"]


@pytest.mark.asyncio
async def test_bilibili_fetch_following_videos_parsing_age_filter_and_logged_out_skip(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    fixed_now = 1_750_000_000

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(
            {
                "url": url,
                "cookie": request.headers.get("cookie", ""),
                "referer": request.headers.get("referer", ""),
            }
        )
        if "/x/polymer/web-dynamic/v1/feed/all" in url:
            assert "type=video" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "items": [
                            {
                                "type": "DYNAMIC_TYPE_DRAW",
                                "modules": {
                                    "module_author": {"mid": 9001, "name": "画师A", "pub_ts": fixed_now - 300},
                                    "module_dynamic": {"major": {"draw": {}}},
                                },
                            },
                            {
                                "type": "DYNAMIC_TYPE_AV",
                                "modules": {
                                    "module_author": {"mid": 50001, "name": "科技阿杰", "pub_ts": fixed_now - 3600},
                                    "module_dynamic": {
                                        "major": {
                                            "archive": {
                                                "bvid": "BV1xx411c7mD",
                                                "title": "开源显卡实测",
                                                "desc": "实测帧率与功耗对比",
                                                "duration_text": "12:34",
                                                "cover": "//i0.hdslb.com/bfs/cover1.jpg",
                                                "stat": {"play": "1.2万", "danmaku": "420"},
                                            }
                                        }
                                    },
                                },
                            },
                            {
                                "type": "DYNAMIC_TYPE_AV",
                                "modules": {
                                    "module_author": {"mid": 50002, "name": "长片实验室", "pub_ts": fixed_now - 86_400 * 2},
                                    "module_dynamic": {
                                        "major": {
                                            "archive": {
                                                "bvid": "BV1ab411c7mE",
                                                "title": "一小时完整纪录片",
                                                "desc": "",
                                                "duration_text": "1:02:05",
                                                "cover": "https://i0.hdslb.com/bfs/cover2.jpg",
                                                "stat": {"play": "8500", "danmaku": "120"},
                                            }
                                        }
                                    },
                                },
                            },
                            {
                                "type": "DYNAMIC_TYPE_AV",
                                "modules": {
                                    "module_author": {"mid": 50003, "name": "太久前的UP", "pub_ts": fixed_now - 86_400 * 10},
                                    "module_dynamic": {
                                        "major": {
                                            "archive": {
                                                "bvid": "BV1cd411c7mF",
                                                "title": "十天前的旧视频应过滤",
                                                "desc": "old",
                                                "duration_text": "03:00",
                                            }
                                        }
                                    },
                                },
                            },
                            {
                                "type": "DYNAMIC_TYPE_AV",
                                "modules": {
                                    "module_author": {"mid": 50004, "name": "新视频3", "pub_ts": fixed_now - 600},
                                    "module_dynamic": {
                                        "major": {
                                            "archive": {
                                                "bvid": "BV1ef411c7mG",
                                                "title": "超出 limit 截断",
                                                "desc": "third",
                                                "duration_text": "04:10",
                                            }
                                        }
                                    },
                                },
                            },
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 1. Logged-out auth MUST return [] without making any HTTP request
        auth_out = BilibiliAuthManager(tmp_path / "out", http_client=client)
        bili_out = BilibiliHttpClient(auth_out, WatchConfig(), http_client=client)
        assert await bili_out.fetch_following_videos(max_age_days=7, limit=10, now_ts=fixed_now) == []
        assert len(calls) == 0

        # 2. Logged-in auth fetches following feed, parses MM:SS & H:MM:SS, filters age > 7d, enforces limit & media=None
        auth_in = BilibiliAuthManager(tmp_path / "in", http_client=client)
        auth_in._sessdata = "mock_sess_follow"
        auth_in._bili_jct = "mock_csrf_follow"
        auth_in._mid = 10001
        auth_in.buvid3 = "B3"
        auth_in.buvid4 = "B4"
        auth_in.buvid_fetched_at = 9_999_999_999.0

        bili_in = BilibiliHttpClient(auth_in, WatchConfig(), http_client=client)
        cands = await bili_in.fetch_following_videos(max_age_days=7, limit=2, now_ts=fixed_now)
        assert len(calls) == 1
        assert "SESSDATA=mock_sess_follow" in calls[0]["cookie"]
        assert calls[0]["referer"] == "https://t.bilibili.com/"
        assert len(cands) == 2

        assert cands[0].platform == "bilibili"
        assert cands[0].media_id == "BV1xx411c7mD"
        assert cands[0].source_channel == "following"
        assert cands[0].media is None
        assert cands[0].up_mid == "50001"
        assert cands[0].author_name == "科技阿杰"
        assert cands[0].duration_s == pytest.approx(12 * 60 + 34)
        assert cands[0].stats.play_count == 12_000
        assert cands[0].stats.danmaku_count == 420

        assert cands[1].media_id == "BV1ab411c7mE"
        assert cands[1].source_channel == "following"
        assert cands[1].media is None
        assert cands[1].duration_s == pytest.approx(3600 + 120 + 5)
        assert cands[1].up_mid == "50002"
