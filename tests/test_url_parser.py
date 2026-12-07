"""Unit tests for unified Douyin + Bilibili URL, share copy, BV/av, and QQ card extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from video_watch.url_parser import (
    UrlDebounceCache,
    extract_video_refs_from_event,
    extract_video_refs_from_text,
    is_valid_avid,
    is_valid_aweme_id,
    is_valid_bvid,
    parse_single_url,
)


@dataclass
class FakeJsonSeg:
    data: Any
    type: str = "json"


@dataclass
class FakeShareSeg:
    url: str
    title: str = ""
    type: str = "share"


@dataclass
class FakePlainSeg:
    text: str
    type: str = "plain"


@dataclass
class FakeReplySeg:
    message_str: str = ""
    chain: list[Any] = field(default_factory=list)
    type: str = "reply"


@dataclass
class FakeMsgObj:
    message: list[Any] = field(default_factory=list)


@dataclass
class FakeEvent:
    message_str: str = ""
    message_obj: FakeMsgObj | None = None


def test_id_validators() -> None:
    assert is_valid_aweme_id("7582910482910482910")
    assert not is_valid_aweme_id("12345")
    assert not is_valid_aweme_id("abc123456789012345")

    assert is_valid_bvid("BV1xx411c7mD")
    assert is_valid_bvid("BV1AB4y1k7Zx")
    assert not is_valid_bvid("BV1short")
    assert not is_valid_bvid("av170001")

    assert is_valid_avid("av170001")
    assert is_valid_avid("AV170001")
    assert is_valid_avid(170001)
    assert not is_valid_avid("av0abc")


def test_extract_douyin_urls_and_share_copy() -> None:
    text = (
        "快看这个 3.18 复制打开抖音 https://v.douyin.com/iRNBho6u/ 很好笑！\n"
        "还有 https://www.douyin.com/video/7582910482910482910 和 "
        "https://www.iesdouyin.com/share/slides/7582910482910482999/?foo=1 "
        "以及 https://www.douyin.com/discover?modal_id=7582910482910482888"
    )
    refs = extract_video_refs_from_text(text)
    assert len(refs) == 4
    assert all(r.platform == "douyin" for r in refs)
    assert refs[0].is_short_link and "v.douyin.com" in refs[0].raw_url
    assert refs[1].media_id == "7582910482910482910" and refs[1].media_hint == "video"
    assert refs[2].media_id == "7582910482910482999" and refs[2].media_hint == "note"
    assert refs[3].media_id == "7582910482910482888"


def test_extract_bilibili_urls_bv_av_pages_opus_and_short_links() -> None:
    text = (
        "先看 https://b23.tv/abcXYZ12 ，再看 "
        "https://www.bilibili.com/video/BV1xx411c7mD?p=3&vd_source=test ，"
        "老视频 https://m.bilibili.com/video/av170001?p=2 ，"
        "图文动态 https://www.bilibili.com/opus/987654321012345678 ，"
        "还有 t 站 https://t.bilibili.com/887654321012345678 ，"
        "顺便直接发一个 BV1AB4y1k7Zx 给你！"
    )
    refs = extract_video_refs_from_text(text)
    assert len(refs) == 6
    assert all(r.platform == "bilibili" for r in refs)

    assert refs[0].is_short_link and "b23.tv/abcXYZ12" in refs[0].raw_url
    assert refs[1].media_id == "BV1xx411c7mD" and refs[1].page_num == 3
    assert refs[1].canonical_url == "https://www.bilibili.com/video/BV1xx411c7mD?p=3"

    assert refs[2].aid == 170001 and refs[2].page_num == 2 and refs[2].media_id == "av170001"
    assert refs[3].media_id == "987654321012345678" and refs[3].media_hint == "opus"
    assert refs[4].media_id == "887654321012345678" and refs[4].media_hint == "opus"
    assert refs[5].media_id == "BV1AB4y1k7Zx" and refs[5].media_hint == "video"


def test_parse_single_url_mixed_platforms() -> None:
    b_ref = parse_single_url("https://bili2233.cn/XyZ123")
    assert b_ref is not None
    assert b_ref.platform == "bilibili" and b_ref.is_short_link

    d_ref = parse_single_url("https://www.douyin.com/note/7582910482910482911")
    assert d_ref is not None
    assert d_ref.platform == "douyin" and d_ref.media_hint == "note"

    assert parse_single_url("https://example.com/not-a-video") is None


def test_extract_qq_miniprogram_json_and_share_cards_for_both_platforms() -> None:
    bili_card = json.dumps(
        {
            "app": "com.tencent.miniapp_01",
            "meta": {
                "detail_1": {
                    "title": "哔哩哔哩",
                    "desc": "【猫猫搞笑合集】绝了",
                    "qqdocurl": "https://b23.tv/MockCard123?share_source=qq",
                }
            },
        },
        ensure_ascii=False,
    )
    douyin_card = json.dumps(
        {
            "app": "com.tencent.structmsg",
            "meta": {
                "news": {
                    "title": "抖音推荐",
                    "desc": "海边日落慢镜头",
                    "jumpUrl": "https://www.douyin.com/video/7582910482910482777",
                }
            },
        },
        ensure_ascii=False,
    )
    event = FakeEvent(
        message_str="",
        message_obj=FakeMsgObj(
            message=[
                FakeJsonSeg(data=bili_card),
                FakeJsonSeg(data=douyin_card),
                FakeShareSeg(
                    url="https://www.bilibili.com/video/BV1xx411c7mD",
                    title="测试分享卡片",
                ),
                FakeReplySeg(
                    chain=[FakePlainSeg(text="回复里的 BV1CD4y1k7Zy 看看")]
                ),
            ]
        ),
    )

    refs = extract_video_refs_from_event(event)
    platforms_and_ids = [(r.platform, r.media_id or r.raw_url) for r in refs]
    assert len(refs) == 4
    assert refs[0].platform == "bilibili" and "b23.tv/MockCard123" in refs[0].raw_url
    assert refs[0].source == "qq_json"
    assert refs[1].platform == "douyin" and refs[1].media_id == "7582910482910482777"
    assert refs[2].platform == "bilibili" and refs[2].media_id == "BV1xx411c7mD"
    assert refs[3].platform == "bilibili" and refs[3].media_id == "BV1CD4y1k7Zy"
    assert len(platforms_and_ids) == 4


def test_cq_json_inline_string_extraction() -> None:
    card = json.dumps(
        {"meta": {"detail_1": {"qqdocurl": "https://www.bilibili.com/video/BV1xx411c7mD"}}}
    )
    escaped = card.replace(",", "&#44;").replace("[", "&#91;").replace("]", "&#93;")
    refs = extract_video_refs_from_text(f"[CQ:json,data={escaped}]")
    assert len(refs) == 1
    assert refs[0].platform == "bilibili"
    assert refs[0].media_id == "BV1xx411c7mD"


def test_debounce_cache_expiry() -> None:
    now = [100.0]
    cache = UrlDebounceCache(ttl_seconds=10.0, clock=lambda: now[0])
    assert cache.check_and_mark("bilibili:BV1xx411c7mD") is False
    assert cache.check_and_mark("bilibili:BV1xx411c7mD") is True
    now[0] += 11.0
    assert cache.check_and_mark("bilibili:BV1xx411c7mD") is False
