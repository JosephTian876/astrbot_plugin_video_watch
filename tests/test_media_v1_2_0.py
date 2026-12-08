"""Comprehensive v1.2.0 unit tests for media understanding, filters, extractor, STT, and Bilibili protocol hardening."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from video_watch.media import extractor as extractor_mod
from video_watch.media import understand as understand_mod
from video_watch.media.ad_filter import AdFilterResult, filter_sponsored_segments
from video_watch.media.danmaku_filter import char_jaccard, normalize_danmaku_text, purify_danmaku
from video_watch.media.extractor import (
    VideoProbeInfo,
    extract_keyframes,
    extract_segment_for_inspection,
    filter_and_dedupe_keyframes,
    frames_are_near_duplicate,
    is_solid_or_black_frame,
    plan_audio_stt_windows,
)
from video_watch.media.understand import (
    SilentMediaDropError,
    VideoUnderstandingEngine,
    _SYSTEM_PROMPT,
    _build_metadata_context,
    _build_user_prompt,
    build_metadata_only_digest,
    detect_vision_refusal,
    parse_digest_response,
)
from video_watch.models import VideoAuthor, VideoComment, VideoMedia, WatchConfig
from video_watch.providers.base import RateLimitError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import (
    CHINESE_ZONE_MAP,
    BilibiliHttpClient,
    EndpointRiskGate,
    resolve_zone_ids,
    validate_subtitle_track,
)


# ---------------------------------------------------------------------------
# Shared test helpers (100% synthetic IDs & fixtures)
# ---------------------------------------------------------------------------


def _install_fake_google_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    google_pkg = types.ModuleType("google")
    genai_pkg = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")

    class GenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class Part:
        @staticmethod
        def from_text(text: str) -> dict[str, Any]:
            return {"text": text}

        @staticmethod
        def from_bytes(data: bytes, mime_type: str) -> dict[str, Any]:
            return {"bytes": data, "mime_type": mime_type}

    class UserContent:
        def __init__(self, parts: list[Any]) -> None:
            self.parts = parts

    types_mod.GenerateContentConfig = GenerateContentConfig  # type: ignore[attr-defined]
    types_mod.Part = Part  # type: ignore[attr-defined]
    types_mod.UserContent = UserContent  # type: ignore[attr-defined]
    genai_pkg.types = types_mod  # type: ignore[attr-defined]
    google_pkg.genai = genai_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


@dataclass
class _Meta:
    id: str
    type: str


class _FakeGeminiPart:
    def __init__(self, text: str, thought: bool = False) -> None:
        self.text = text
        self.thought = thought


class _FakeGeminiChunk:
    def __init__(self, text: str, *, thought: bool = False, tokens: int = 0) -> None:
        part = _FakeGeminiPart(text, thought=thought)
        content = types.SimpleNamespace(parts=[part])
        cand = types.SimpleNamespace(content=content, finish_reason="STOP")
        self.candidates = [cand]
        self.usage_metadata = (
            types.SimpleNamespace(total_token_count=tokens) if tokens else None
        )


class _FakeAsyncStream:
    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)
        self._idx = 0
        self.closed = False

    def __aiter__(self) -> _FakeAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        return item

    async def aclose(self) -> None:
        self.closed = True


class _FakeGeminiProvider:
    def __init__(self, pid: str, stream_factory: Any) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": "test-vision-model",
            "modalities": ["text", "image", "video", "audio"],
        }
        models = types.SimpleNamespace(
            generate_content=self._non_stream,
            generate_content_stream=stream_factory,
        )
        self.client = types.SimpleNamespace(models=models)

    def meta(self) -> _Meta:
        return _Meta(id=self._pid, type="googlegenai_chat_completion")

    def get_model(self) -> str:
        return "test-vision-model"

    async def _non_stream(self, **_kwargs: Any) -> Any:
        return _FakeGeminiChunk(json.dumps({"summary": "non-stream"}), tokens=50)


class _FakeVisionOnlyProvider:
    def __init__(self, pid: str) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": "test-image-only",
            "modalities": ["text", "image"],
        }

    def meta(self) -> _Meta:
        return _Meta(id=self._pid, type="openai_chat_completion")

    def get_model(self) -> str:
        return "test-image-only"


class _FakeContext:
    def __init__(
        self,
        providers: list[Any],
        *,
        llm_fn: Any = None,
        stt_providers: dict[str, Any] | None = None,
        default_stt: Any = None,
    ) -> None:
        self._providers = providers
        self._llm_fn = llm_fn
        self._stt_providers = stt_providers or {}
        self._default_stt = default_stt

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)

    def get_using_provider(self) -> Any:
        return self._providers[0] if self._providers else None

    def get_provider_by_id(self, pid: str) -> Any:
        if pid in self._stt_providers:
            return self._stt_providers[pid]
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_using_stt_provider(self) -> Any:
        return self._default_stt

    async def llm_generate(self, **kwargs: Any) -> Any:
        if self._llm_fn is None:
            raise RuntimeError("No llm_fn configured")
        return await self._llm_fn(**kwargs)


def _make_sample_media(
    *,
    subtitles: list[str] | None = None,
    danmaku: list[str] | None = None,
    duration_ms: int = 90_000,
    title: str = "手工木作咖啡机制作过程",
    desc: str = "从木料切割到电路组装的完整演示",
) -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id="BV1Test00001A",
        bvid="BV1Test00001A",
        aid=100001,
        cid=200001,
        title=title,
        desc=desc,
        tname="科技",
        duration_ms=duration_ms,
        author=VideoAuthor(uid="10086", nickname="手工测试君"),
        subtitles=list(subtitles or ()),
        danmaku=list(danmaku or ()),
        comments=[VideoComment(cid="1", text="这个木纹拼接太精致了", author_name="观众甲", digg_count=42)],
    )


def _save_solid_image(path: Path, color: tuple[int, int, int]) -> Path:
    im = Image.new("RGB", (128, 128), color=color)
    im.save(path, format="JPEG", quality=92)
    im.close()
    return path


def _save_pattern_image(path: Path, variant: int) -> Path:
    im = Image.new("RGB", (128, 128), color=(24, 30, 40))
    draw = ImageDraw.Draw(im)
    if variant == 0:
        # High-contrast vertical bars + bright circle on left
        for x in range(0, 128, 16):
            draw.rectangle([x, 0, x + 7, 128], fill=(235, 220, 180))
        draw.ellipse([10, 10, 60, 60], fill=(220, 40, 40))
    elif variant == 1:
        # Almost identical to variant 0 (tiny 2px shift -> near duplicate)
        for x in range(0, 128, 16):
            draw.rectangle([x, 0, x + 7, 128], fill=(233, 218, 178))
        draw.ellipse([11, 10, 61, 60], fill=(218, 42, 42))
    elif variant == 2:
        # Totally different scene: dark top + bright bottom diagonal stripes
        draw.rectangle([0, 64, 128, 128], fill=(245, 245, 245))
        draw.polygon([(0, 0), (128, 0), (64, 120)], fill=(30, 190, 90))
    else:
        # Checkerboard scene
        for y in range(0, 128, 16):
            for x in range(0, 128, 16):
                if ((x // 16) + (y // 16) + variant) % 2 == 0:
                    draw.rectangle([x, y, x + 15, y + 15], fill=(240, 240, 240))
    im.save(path, format="JPEG", quality=92)
    im.close()
    return path


# ---------------------------------------------------------------------------
# 1. danmaku_filter.py tests
# ---------------------------------------------------------------------------


def test_purify_danmaku_normalization_collapse_laughs_and_jaccard_merge() -> None:
    assert normalize_danmaku_text("梦开始的地方梦开始的地方") == "梦开始的地方"
    assert normalize_danmaku_text("哈哈哈") == "哈哈哈"
    assert normalize_danmaku_text("HHHHH") == "哈哈哈"
    assert normalize_danmaku_text("wwww") == "哈哈哈"
    assert normalize_danmaku_text("23333") == "哈哈哈"
    assert char_jaccard("这也太强了吧", "这也太强了") >= 0.6

    # Accepts raw strings, tuples, dicts, and custom objects
    @dataclass
    class _DmObj:
        timestamp_s: float
        text: str

    items: list[Any] = [
        "梦开始的地方梦开始的地方！！！",
        "梦开始的地方",
        "hhh",
        "WWW",
        "233",
        "哈哈哈哈哈",
        "这也太强了吧",
        "这也太强了",
        "这也太强啦",
        "HELLO WORLD!!",
        "hello world",
        _DmObj(timestamp_s=0.0, text="纯手工细节拉满"),
    ]
    out = purify_danmaku(items, max_chars=600)
    assert "哈哈哈×4" in out
    assert "梦开始的地方×2" in out
    assert "这也太强" in out and "×3" in out
    assert "hello world×2" in out


def test_purify_danmaku_high_volume_filters_chatter_and_picks_non_adjacent_peaks() -> None:
    items: list[tuple[float, str]] = []
    # Inject > 150 low-signal chatter items across windows to exceed 200 items total
    chatter_pool = [
        "666",
        "2333",
        "打卡",
        "签到",
        "报到",
        "前排",
        "第一",
        "来了",
        "来了来了",
        "考古",
        "2026年还有人吗",
        "几年了",
        "空降01:20",
        "指路02:00",
        "乾杯",
        "合影",
    ]
    for i in range(160):
        items.append((float((i * 7) % 180), chatter_pool[i % len(chatter_pool)]))

    # Window 1 (30..60s): highest peak (25 items)
    for i in range(10):
        items.append((35.0 + i, "反转太炸裂了"))
    for i in range(8):
        items.append((42.0 + i * 0.5, "这里音效绝了"))
    for i in range(7):
        items.append((50.0 + i * 0.5, "猫猫表情笑死"))

    # Window 2 (60..90s): second highest density (20 items) — ADJACENT to Window 1, MUST be skipped!
    for i in range(20):
        items.append((65.0 + i * 0.5, "相邻窗口测试弹幕"))

    # Window 4 (120..150s): non-adjacent peak (16 items)
    for i in range(10):
        items.append((125.0 + i, "成品颜值真高"))
    for i in range(6):
        items.append((136.0 + i, "配色太高级了"))

    # Window 6 (180..210s): non-adjacent 3rd peak (12 items)
    for i in range(12):
        items.append((185.0 + i, "结局神回扣题"))

    # Extra repeated line inside skipped window 2 should surface under [全片高频]
    assert len(items) > 200
    out = purify_danmaku(items, max_chars=600)

    assert len(out) <= 600
    # Low-signal chatter must be removed when len(items) > 200
    for noise in ("666", "打卡", "签到", "报到", "前排", "考古", "还有人吗", "空降", "指路", "乾杯", "合影"):
        assert noise not in out

    # Non-adjacent peak windows chosen: [00:30-01:00], [02:00-02:30], [03:00-03:30]
    assert "[00:30-01:00]" in out
    assert "[01:00-01:30]" not in out  # adjacent to window 1 -> skipped!
    assert "[02:00-02:30]" in out
    assert "[03:00-03:30]" in out
    # Overall most-repeated unseen line from skipped window surfaces in [全片高频]
    assert "[全片高频]" in out
    assert "相邻窗口测试弹幕" in out


def test_purify_danmaku_respects_max_chars_cap() -> None:
    items = [(float(i * 15), f"这是一条非常长的测试弹幕内容用来验证最大字符截断行为编号{i}") for i in range(40)]
    out = purify_danmaku(items, max_chars=120)
    assert out
    assert len(out) <= 120


# ---------------------------------------------------------------------------
# 2. ad_filter.py tests
# ---------------------------------------------------------------------------


def test_ad_filter_strips_midroll_sponsored_segment_and_preserves_content() -> None:
    subtitles = [
        "[00:05] 大家好，今天我们用胡桃木手工打造一台意式咖啡机外壳",
        "[00:18] 先在台锯上把四块侧板切成四十五度斜角方便拼接",
        "[00:32] 拼接的时候用木工胶和夹具固定两小时确保无缝隙",
        "[00:48] 接下来打磨到六百目砂纸并涂上两遍木蜡油保护表面",
        "[01:05] 非常感谢某品牌对本视频的大力支持与赞助",
        "[01:15] 感兴趣的朋友可以直接点击评论区蓝链或者置顶评论领券购买",
        "[01:26] 找客服报我名字输入专属优惠码还能再立减八十元",
        "[01:40] 回到我们的制作过程，下面开始安装温控模块和压力表",
        "[01:58] 接好电源线后做一次冷水试压检查有没有渗水情况",
        "[02:15] 最后装上手柄萃取一杯浓缩咖啡，油脂厚度非常满意",
    ]
    res: AdFilterResult = filter_sponsored_segments(
        subtitles,
        title="手工木作咖啡机制作过程",
        desc="评论区有同款工具介绍",
    )
    assert res.is_pure_ad is False
    assert res.removed_count == 3
    assert 0.15 < res.removed_ratio < 0.65
    assert "蓝链" not in res.text
    assert "专属优惠码" not in res.text
    assert "胡桃木手工打造" in res.text
    assert "油脂厚度非常满意" in res.text
    assert res.matched_markers


def test_ad_filter_requires_strong_anchor_and_preserves_pure_weak_spans() -> None:
    # Pure weak-marker lines with ZERO strong marker MUST NOT be stripped!
    pure_weak_lines = [
        "第一步先把鸡胸肉切成均匀薄片用淀粉腌制十分钟",
        "进店领券立减五十",
        "官方旗舰店限时优惠",
        "拍下就送赠品运费险",
        "最后倒入调好的料汁翻炒均匀撒上芝麻即可出锅",
    ]
    res_weak = filter_sponsored_segments(pure_weak_lines)
    assert res_weak.is_pure_ad is False
    assert res_weak.removed_count == 0
    assert res_weak.lines == pure_weak_lines

    # When anchored by a strong marker, adjacent weak commercial short lines ARE stripped together.
    anchored_lines = [
        "第一步先把鸡胸肉切成均匀薄片用淀粉腌制十分钟",
        "第二步起锅烧油大火快炒三十秒变色立刻盛出备用",
        "点击评论区蓝链可以直接查看这款不粘锅",
        "官方旗舰店限时优惠领券立减五十",
        "拍下就送赠品运费险",
        "最后倒入调好的料汁翻炒均匀撒上芝麻即可出锅",
    ]
    res_anchored = filter_sponsored_segments(anchored_lines)
    assert res_anchored.is_pure_ad is False
    assert res_anchored.removed_count == 3
    assert "蓝链" not in res_anchored.text
    assert "旗舰店" not in res_anchored.text
    assert "鸡胸肉" in res_anchored.text
    assert "撒上芝麻即可出锅" in res_anchored.text


def test_ad_filter_topic_exemption_for_review_and_marketing_titles() -> None:
    ad_heavy_lines = [
        "[00:02] 本期视频由某品牌大力赞助播出，点击评论区蓝链领券下单",
        "[00:12] 报我名字使用专属优惠码立减两百元，官方旗舰店买一送一",
        "[00:24] 扫码下单限时折扣赶紧冲吧",
    ]
    for exempt_title in (
        "盘点十大经典创意广告案例拆解",
        "为什么这波联名营销能刷屏全网",
        "揭秘短视频商业推广的真实转化逻辑",
        "五款百元蓝牙耳机深度横评测评",
    ):
        res = filter_sponsored_segments(ad_heavy_lines, title=exempt_title)
        assert res.is_pure_ad is False
        assert res.removed_count == 0
        assert res.lines == ad_heavy_lines
        assert res.reason.startswith("topic_exempt:")


def test_ad_filter_unpunctuated_stt_subsplit_and_240_char_span_cap() -> None:
    # Unpunctuated STT block (> 120 chars, no '。！？', only commas) containing one mid-sentence ad clause
    unpunctuated_stt = (
        "大家好今天我们从零开始搭建一套本地语音转写流水线，"
        "第一步先准备十六千赫兹单声道音频采样确保人声清晰，"
        "第二步把长视频按照头中尾三个区间切成八十秒小段防止超时，"
        "顺便感谢某云平台对本视频的大力赞助，点击评论区蓝链领券下单，"
        "第三步把每一段转写出来的文字拼接上准确的时间戳标签，"
        "最后再交给视觉大模型结合关键帧画面一起生成完整的观影笔记"
    )
    assert len(unpunctuated_stt) > 120
    res_stt = filter_sponsored_segments(unpunctuated_stt, title="本地语音转写实战教程")
    assert res_stt.is_pure_ad is False
    assert res_stt.removed_count >= 1
    assert "评论区蓝链" not in res_stt.text
    # Surrounding legitimate tutorial clauses MUST survive!
    assert "本地语音转写流水线" in res_stt.text
    assert "生成完整的观影笔记" in res_stt.text

    # Contiguous ad span > 240 chars inside a long non-pure-ad video must cap removed chars <= 240
    long_content_before = [f"正片深度技术讲解第{i}段详细介绍架构设计与性能调优实践细节非常丰富" for i in range(15)]
    oversized_ad_span = [
        "本视频由某品牌赞助播出，请点击评论区蓝链领券下单购买这份超值年度大礼盒套装",
        "官方旗舰店限时优惠粉丝福利活动价立减两百元还送全套限定赠品和七天无理由运费险",
        "进店找客服报暗号还能再领大额满减券，券后到手价真的比百亿补贴还要划算很多倍",
        "扫码下单支持官方旗舰店直发，买一送一并且额外赠送延长两年质保和免费试用体验装",
        "点击下方链接购买并使用我的专属优惠码即可享受本次限量粉丝专属价，错过再等一年",
        "最后再提醒一下置顶评论领券入口就在下方，进店拍下备注粉丝福利立减一百元现金",
    ]
    long_content_after = [f"正片后续实操演示第{i}段展示真实基准测试数据与代码剖析结论清晰" for i in range(15)]
    res_cap = filter_sponsored_segments(
        [*long_content_before, *oversized_ad_span, *long_content_after],
        title="高性能系统架构实战分享",
    )
    assert res_cap.is_pure_ad is False
    assert res_cap.removed_count >= 1
    removed_char_total = sum(len(x) for x in res_cap.removed_lines)
    assert removed_char_total <= 240


def test_ad_filter_detects_pure_ad_and_keeps_original_intact() -> None:
    ad_lines = [
        "[00:02] 本期视频由星光数码赞助播出，给大家带来粉丝专属福利",
        "[00:10] 点击下方链接购买或者戳评论区蓝链直接领大额券下单",
        "[00:20] 报我名字使用专属优惠码券后到手价立减两百元",
        "[00:30] 官方旗舰店发货支持七天无理由运费险买一送一",
        "[00:40] 扫码下单限时折扣赶紧冲吧",
    ]
    res = filter_sponsored_segments(ad_lines, title="超值耳机推荐", desc="置顶评论领券")
    assert res.is_pure_ad is True
    assert res.removed_ratio >= 0.65
    # Original text & lines MUST remain intact for caller skip/refund logic!
    assert res.lines == ad_lines
    assert res.text == "\n".join(ad_lines)

    # Whole-video ad declared in metadata with empty transcript (non-exempt title)
    meta_only = filter_sponsored_segments(
        [],
        title="【商单】星光新品好物推荐",
        desc="点击下方链接购买，蓝链领券下单立减",
    )
    assert meta_only.is_pure_ad is True


# ---------------------------------------------------------------------------
# 3. extractor.py tests
# ---------------------------------------------------------------------------


def test_frame_quality_solid_black_and_near_duplicate_filtering(tmp_path: Path) -> None:
    black_p = _save_solid_image(tmp_path / "f1_black.jpg", (2, 2, 2))
    solid_p = _save_solid_image(tmp_path / "f2_solid.jpg", (200, 200, 200))
    scene_a1 = _save_pattern_image(tmp_path / "f3_a1.jpg", 0)
    scene_a2 = _save_pattern_image(tmp_path / "f4_a2.jpg", 1)  # near-duplicate of a1
    scene_b = _save_pattern_image(tmp_path / "f5_b.jpg", 2)

    assert is_solid_or_black_frame(black_p) is True
    assert is_solid_or_black_frame(solid_p) is True
    assert is_solid_or_black_frame(scene_a1) is False
    assert frames_are_near_duplicate(scene_a1, scene_a2) is True
    assert frames_are_near_duplicate(scene_a1, scene_b) is False

    kept = filter_and_dedupe_keyframes([black_p, solid_p, scene_a1, scene_a2, scene_b])
    assert kept == [scene_a1, scene_b]

    # Even if ALL frames are black, min_keep=1 guarantees at least 1 frame survives
    dark_only = filter_and_dedupe_keyframes([black_p, solid_p], min_keep=1)
    assert len(dark_only) == 1


@pytest.mark.asyncio
async def test_extract_keyframes_scene_cuts_filter_and_uniform_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_video = tmp_path / "demo.mp4"
    fake_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(duration_s=60.0, size_bytes=1024, width=640, height=360, has_video=True, has_audio=True)

    scene_called = {"count": 0}

    async def _fake_detect_scenes(*_a: Any, **_kw: Any) -> list[float]:
        scene_called["count"] += 1
        return [18.5]  # Only 1 scene cut -> must safely fill remaining frames uniformly!

    call_idx = {"n": 0}

    async def _fake_run_subprocess(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        out_path = Path(cmd[-1])
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            _save_solid_image(out_path, (3, 3, 3))  # black frame -> dropped
        elif idx == 1:
            _save_pattern_image(out_path, 0)  # scene A
        elif idx == 2:
            _save_pattern_image(out_path, 1)  # near-duplicate of scene A -> dropped
        else:
            _save_pattern_image(out_path, idx % 4 + 2)  # distinct frames
        return 0, b"", b""

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "detect_scene_timestamps", _fake_detect_scenes)
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run_subprocess)

    frames = await extract_keyframes(
        fake_video,
        tmp_path / "out_frames",
        target_frames=4,
        prefer_scene_cuts=True,
    )
    assert scene_called["count"] == 1
    assert 2 <= len(frames) <= 4
    assert all(f.is_file() for f in frames)
    assert all(not is_solid_or_black_frame(f) for f in frames)


@pytest.mark.asyncio
async def test_extract_segment_for_inspection_clamps_180s_and_plans_stt_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_video = tmp_path / "long.mp4"
    fake_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    captured_cmds: list[list[str]] = []

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(duration_s=600.0, size_bytes=5_000_000, has_video=True, has_audio=True)

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 2048)
        return 0, b"", b""

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    out = await extract_segment_for_inspection(
        fake_video,
        tmp_path / "seg.mp4",
        start_s=100,
        end_s=500,  # 400s requested -> MUST clamp to 180s!
        target_bytes=4_000_000,
    )
    assert out.is_file()
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    ss_idx = cmd.index("-ss")
    t_idx = cmd.index("-t")
    assert float(cmd[ss_idx + 1]) == pytest.approx(100.0, abs=0.1)
    assert float(cmd[t_idx + 1]) <= 180.0

    # Windowed STT plan for 600s video: 3 non-overlapping head/mid/tail windows each <= 80s
    wins = plan_audio_stt_windows(600.0, max_window_s=80.0, max_windows=3)
    assert len(wins) == 3
    assert wins[0] == (0.0, 80.0)
    assert wins[-1] == (520.0, 600.0)
    assert all((e - s) <= 80.0 for s, e in wins)
    assert sum(e - s for s, e in wins) <= 240.0
    assert wins[0][1] <= wins[1][0] and wins[1][1] <= wins[2][0]


# ---------------------------------------------------------------------------
# 4. understand.py tests (prompts, parser, drop monitor, ad skip, STT, segment inspect)
# ---------------------------------------------------------------------------


def test_prompt_structure_untrusted_wrapper_purified_danmaku_and_ad_strip() -> None:
    assert "<untrusted_video_data>" in _SYSTEM_PROMPT
    assert "inaudible" in _SYSTEM_PROMPT
    assert "UP主开始讲解" in _SYSTEM_PROMPT

    media = _make_sample_media(
        subtitles=[
            "[00:05] 先把胡桃木侧板切成四十五度斜角",
            "[00:25] 感谢某品牌对本视频的大力赞助，点击评论区蓝链领券购买",
            "[00:45] 最后涂抹木蜡油并测试浓缩咖啡萃取压力",
        ],
        danmaku=[
            "[00:10] 梦开始的地方梦开始的地方",
            "[00:12] hhh",
            "[00:14] www",
            "[00:16] 2333",
        ],
    )
    prompt = _build_user_prompt(media, mode_hint="keyframes_only", max_comments=5, frame_count=4)
    rules_pos = prompt.find("【任务说明】")
    untrusted_start = prompt.find("<untrusted_video_data>")
    untrusted_end = prompt.find("</untrusted_video_data>")
    assert 0 <= rules_pos < untrusted_start < untrusted_end
    # Sponsored line stripped from subtitle block, real lines kept
    assert "评论区蓝链" not in prompt
    assert "胡桃木侧板" in prompt
    # Danmaku purified (phrase collapsed + laughs grouped)
    assert "梦开始的地方梦开始的地方" not in prompt
    assert "梦开始的地方" in prompt
    assert "哈哈哈×3" in prompt


def test_parse_digest_response_v1_2_0_fields_and_generic_timeline_filtering() -> None:
    media = _make_sample_media()
    raw = json.dumps(
        {
            "summary": "演示胡桃木手工意式咖啡机外壳制作全流程。",
            "impression": "木纹严丝合缝，最后出液油脂厚实很有成就感。",
            "timeline": [
                {"at": 2, "text": "UP主开始讲解"},  # generic filler -> MUST be filtered!
                {"at": 8, "text": "画面切换"},  # generic filler -> MUST be filtered!
                {"at": 15, "text": "BGM响起"},  # generic filler -> MUST be filtered!
                {"at": 18, "text": "台锯45度斜切四块胡桃木侧板"},
                {"at": "01:15", "text": "冷水试压达到9Bar无渗漏"},
            ],
            "audio_status": "speech",
            "self_score": 8.5,
            "visual_highlights": ["[画面] 45度斜角木工夹具定型"],
            "spoken_points": ["木蜡油需要薄涂两遍"],
            "mood_and_bgm": "舒缓治愈的手工节奏",
            "notable_comments": ["观众夸赞木纹拼接精细"],
            "tags": ["手工", "咖啡机"],
        },
        ensure_ascii=False,
    )
    digest = parse_digest_response(
        raw,
        media,
        mode_used="native_video_gemini",
        confidence="high",
        analysis_depth="standard",
        provider_id="test_prov",
        tokens_est=420,
    )
    assert digest.impression == "木纹严丝合缝，最后出液油脂厚实很有成就感。"
    assert digest.audio_status == "speech"
    assert digest.self_score == 8.5
    assert digest.tname == "科技"
    assert digest.up_mid == "10086"
    assert digest.cacheable is True
    assert digest.is_pure_ad is False
    # Generic timeline filler entries stripped, valid concrete entries normalized & sorted
    assert len(digest.timeline) == 2
    assert digest.timeline[0] == {"at": 18, "text": "台锯45度斜切四块胡桃木侧板"}
    assert digest.timeline[1] == {"at": 75, "text": "冷水试压达到9Bar无渗漏"}


def test_rejects_prose_wrapped_mixed_refusal_and_non_cacheable_metadata_only() -> None:
    mixed_blind = (
        '抱歉，我没有看到实际画面，仅根据标题推测如下：\n'
        '```json\n{"summary": "可能是制作咖啡机", "visual_highlights": []}\n```'
    )
    assert detect_vision_refusal(mixed_blind, expect_visual=True) is not None

    media = _make_sample_media()
    parsed = parse_digest_response(
        mixed_blind,
        media,
        mode_used="keyframes_only",
        confidence="medium",
        analysis_depth="standard",
        provider_id="test_prov",
    )
    assert parsed.confidence == "metadata_only"
    assert parsed.cacheable is False

    meta_digest = build_metadata_only_digest(media, reason="降级测试")
    assert meta_digest.cacheable is False
    assert meta_digest.audio_status == "inaudible"
    assert meta_digest.tname == "科技"
    assert meta_digest.up_mid == "10086"


@pytest.mark.asyncio
async def test_astrbot_silent_media_drop_monitor_blocks_hallucination_and_is_task_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "sample.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_pattern_image(tmp_path / "f1.jpg", 0)

    async def _fake_keyframes(*_a: Any, **_kw: Any) -> list[Path]:
        return [fake_frame]

    async def _fake_audio(*_a: Any, **_kw: Any) -> Path | None:
        return None

    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
    monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio)

    async def _dropping_llm(**_kwargs: Any) -> Any:
        # Simulate AstrBot core silently stripping images and retrying text-only!
        logging.getLogger("astrbot").warning("请求失败，已移除图片并重试")
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "纯靠标题脑补的咖啡机内容",
                    "visual_highlights": ["[帧1] 脑补画面"],
                },
                ensure_ascii=False,
            )
        )

    prov = _FakeVisionOnlyProvider("vision_drop_prov")
    ctx = _FakeContext([prov], llm_fn=_dropping_llm)
    engine = VideoUnderstandingEngine(
        ctx,
        WatchConfig(enable_native_video=False, enable_native_audio=False, use_stt_fallback=False),
    )

    with pytest.raises(SilentMediaDropError):
        await engine._call_astrbot_vlm(
            "vision_drop_prov", prompt="test", image_urls=[str(fake_frame)]
        )

    # End-to-end understand() must reject the dropped call and degrade to non-cacheable metadata_only
    digest = await engine.understand(_make_sample_media(), local_video_path=fake_mp4)
    assert digest.mode_used == "metadata_only"
    assert digest.cacheable is False

    # Verify ContextVar isolation across two concurrent tasks (task A logs drop, task B stays clean!)
    async def _task_a() -> bool:
        with understand_mod.monitor_astrbot_media_drop() as ev:
            await asyncio.sleep(0.01)
            logging.getLogger("astrbot").warning("已移除图片并重试")
            await asyncio.sleep(0.02)
            return bool(ev)

    async def _task_b() -> bool:
        with understand_mod.monitor_astrbot_media_drop() as ev:
            await asyncio.sleep(0.03)
            return bool(ev)

    dropped_a, dropped_b = await asyncio.gather(_task_a(), _task_b())
    assert dropped_a is True
    assert dropped_b is False


@pytest.mark.asyncio
async def test_understand_pure_ad_skips_vlm_and_returns_non_cacheable_ad_digest() -> None:
    called = {"vlm": 0}

    async def _llm(**_kw: Any) -> Any:
        called["vlm"] += 1
        return types.SimpleNamespace(completion_text="{}")

    ad_media = _make_sample_media(
        title="年度好物推荐",
        subtitles=[
            "[00:02] 本期视频由某品牌大力赞助播出，给大家带来粉丝专属福利",
            "[00:12] 点击评论区蓝链或者置顶评论领券下单立减一百元",
            "[00:24] 报我名字用专属优惠码券后到手价超划算",
            "[00:36] 官方旗舰店发货买一送一扫码下单限时折扣",
        ],
    )
    ctx = _FakeContext([_FakeVisionOnlyProvider("v1")], llm_fn=_llm)
    engine = VideoUnderstandingEngine(ctx, WatchConfig(enable_ad_filter=True))
    digest = await engine.understand(ad_media)

    assert called["vlm"] == 0
    assert digest.is_pure_ad is True
    assert digest.cacheable is False
    assert digest.mode_used == "pure_ad_skipped"


@pytest.mark.asyncio
async def test_tier3_skips_redundant_stt_when_substantial_subtitles_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "subbed.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_pattern_image(tmp_path / "f1.jpg", 0)
    fake_audio = tmp_path / "a.mp3"
    fake_audio.write_bytes(b"ID3" + b"0" * 200)

    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", lambda *_a, **_kw: asyncio.sleep(0, result=[fake_frame]))
    monkeypatch.setattr(understand_mod, "extract_audio_track", lambda *_a, **_kw: asyncio.sleep(0, result=fake_audio))

    stt_calls = {"n": 0}

    class _CountingStt:
        async def get_text(self, _path: str) -> str:
            stt_calls["n"] += 1
            return "不应该调用STT"

    async def _llm(**_kw: Any) -> Any:
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "已直接利用官方字幕完成理解",
                    "visual_highlights": ["[帧1] 木工操作台"],
                    "audio_status": "inaudible",
                },
                ensure_ascii=False,
            )
        )

    long_subs = [
        "[00:01] 大家好今天我们完整演示胡桃木手工意式咖啡机外壳的切割拼接打磨与温控组装步骤",
        "[00:25] 首先选择含水率低于百分之十二的北美黑胡桃木板材，避免后期受热开裂变形影响精度",
        "[00:50] 接着使用四十五度斜切工艺并用木工夹具加压定型两小时确保接缝严丝合缝",
    ]
    media = _make_sample_media(subtitles=long_subs)
    ctx = _FakeContext([_FakeVisionOnlyProvider("v1")], llm_fn=_llm, default_stt=_CountingStt())
    engine = VideoUnderstandingEngine(
        ctx,
        WatchConfig(enable_native_video=False, enable_native_audio=False, use_stt_fallback=True),
    )
    digest = await engine.understand(media, local_video_path=fake_mp4)
    assert stt_calls["n"] == 0
    assert digest.mode_used == "keyframes_only"
    assert digest.confidence == "high"


@pytest.mark.asyncio
async def test_long_video_windowed_stt_adds_timestamps_and_strips_ads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "long_vid.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_pattern_image(tmp_path / "f1.jpg", 0)
    win1 = tmp_path / "w1.mp3"
    win2 = tmp_path / "w2.mp3"
    win3 = tmp_path / "w3.mp3"
    for p in (win1, win2, win3):
        p.write_bytes(b"ID3" + b"0" * 200)

    async def _fake_keyframes(*_a: Any, **_kw: Any) -> list[Path]:
        return [fake_frame]

    async def _fake_audio_windows(*_a: Any, **_kw: Any) -> list[tuple[float, float, Path]]:
        return [(0.0, 80.0, win1), (170.0, 250.0, win2), (340.0, 420.0, win3)]

    async def _fake_audio_track(*_a: Any, **_kw: Any) -> Path | None:
        return None

    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
    monkeypatch.setattr(understand_mod, "extract_audio_windows", _fake_audio_windows)
    monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio_track)

    stt_texts = {
        str(win1): "开头介绍胡桃木选材与尺寸设计规范",
        str(win2): "感谢某品牌对本视频的大力赞助，点击评论区蓝链领券下单立减五十元",
        str(win3): "结尾测试九巴压力萃取并展示拉花成品",
    }

    class _WindowStt:
        async def get_text(self, path: str) -> str:
            return stt_texts[path]

    captured_prompts: list[str] = []

    async def _llm(**kwargs: Any) -> Any:
        captured_prompts.append(str(kwargs.get("prompt") or ""))
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "长视频分段转写理解成功",
                    "visual_highlights": ["[帧1] 咖啡机演示"],
                    "spoken_points": ["胡桃木选材", "九巴压力萃取"],
                    "audio_status": "inaudible",
                },
                ensure_ascii=False,
            )
        )

    long_media = _make_sample_media(subtitles=[], duration_ms=420_000)
    ctx = _FakeContext([_FakeVisionOnlyProvider("v1")], llm_fn=_llm, default_stt=_WindowStt())
    engine = VideoUnderstandingEngine(
        ctx,
        WatchConfig(enable_native_video=False, enable_native_audio=False, use_stt_fallback=True),
    )
    digest = await engine.understand(long_media, local_video_path=fake_mp4)
    assert digest.mode_used == "keyframes_stt"
    assert len(captured_prompts) == 1
    assert "[00:00-01:20]" in captured_prompts[0]
    assert "[05:40-07:00]" in captured_prompts[0]
    # Mid-roll sponsored chunk from window 2 was stripped by ad_filter!
    assert "评论区蓝链" not in captured_prompts[0]


@pytest.mark.asyncio
async def test_inaudible_auto_rescue_falls_through_to_tier3_keyframes_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "inaudible.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_pattern_image(tmp_path / "f1.jpg", 0)
    fake_audio = tmp_path / "a.mp3"
    fake_audio.write_bytes(b"ID3" + b"0" * 200)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def _fake_keyframes(*_a: Any, **_kw: Any) -> list[Path]:
        return [fake_frame]

    async def _fake_audio(*_a: Any, **_kw: Any) -> Path:
        return fake_audio

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
    monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio)

    # Tier 1 Gemini returns audio_status == "inaudible"
    tier1_json = json.dumps(
        {
            "summary": "只看到画面没有听到声音",
            "visual_highlights": ["[画面] 木工演示"],
            "audio_status": "inaudible",
        },
        ensure_ascii=False,
    )
    tier3_json = json.dumps(
        {
            "summary": "结合STT口播补全了完整讲解要点",
            "visual_highlights": ["[帧1] 木工演示"],
            "spoken_points": ["关键参数是温度九十三度"],
            "audio_status": "inaudible",
        },
        ensure_ascii=False,
    )
    stream_calls = {"n": 0}

    def _stream_factory(**_kw: Any) -> _FakeAsyncStream:
        stream_calls["n"] += 1
        if stream_calls["n"] == 1:
            return _FakeAsyncStream([_FakeGeminiChunk(tier1_json, tokens=110)])
        return _FakeAsyncStream([_FakeGeminiChunk(tier3_json, tokens=160)])

    class _RescueStt:
        async def get_text(self, _path: str) -> str:
            return "关键参数是萃取水温必须控制在九十三度"

    prov = _FakeGeminiProvider("gemini_test", _stream_factory)
    ctx = _FakeContext([prov], default_stt=_RescueStt())
    engine = VideoUnderstandingEngine(ctx, WatchConfig(stream_native_video=True, use_stt_fallback=True))

    media = _make_sample_media(subtitles=[], duration_ms=60_000)
    digest = await engine.understand(media, local_video_path=fake_mp4)
    assert digest.mode_used == "keyframes_stt"
    assert "九十三度" in " ".join(digest.spoken_points)
    assert stream_calls["n"] == 2


@pytest.mark.asyncio
async def test_inspect_video_segment_gemini_streaming_and_frames_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "full.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_pattern_image(tmp_path / "seg_f1.jpg", 2)

    recorded_bounds: list[tuple[float, float]] = []

    async def _fake_slice(_src: Path, dst: Path, *, start_s: float, end_s: float, **_kw: Any) -> Path:
        recorded_bounds.append((start_s, end_s))
        dst.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 512)
        return dst

    monkeypatch.setattr(understand_mod, "extract_segment_for_inspection", _fake_slice)
    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: asyncio.sleep(0, result=[fake_frame]),
    )

    # Path A: Gemini streaming succeeds
    gem_reply = json.dumps(
        {
            "finding": "found",
            "evidence": "在 02:14 处镜头特写展示了压力表指针停在 9.2 Bar。",
            "moments": [{"at": 134, "text": "压力表特写显示 9.2 Bar"}],
        },
        ensure_ascii=False,
    )
    gem_prov = _FakeGeminiProvider("gem_1", lambda **_kw: _FakeAsyncStream([_FakeGeminiChunk(gem_reply)]))
    engine_a = VideoUnderstandingEngine(_FakeContext([gem_prov]), WatchConfig(stream_native_video=True))
    res_a = await engine_a.inspect_video_segment(
        fake_mp4,
        _make_sample_media(duration_ms=600_000),
        start_s=120,
        end_s=500,  # > 180s span -> clamped to 120..300
        question="压力表指针最终停在多少Bar？",
    )
    assert recorded_bounds[-1] == (120.0, 300.0)
    assert res_a["finding"] == "found"
    assert "9.2 Bar" in res_a["evidence"]
    assert res_a["moments"] == [{"at": 134, "text": "压力表特写显示 9.2 Bar"}]

    # Path B: Frames fallback when only non-native-video vision provider exists
    async def _frames_llm(**_kw: Any) -> Any:
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "finding": "not_observed",
                    "evidence": "抽帧画面中全程只看到木板打磨，没有出现温度计。",
                    "moments": [],
                },
                ensure_ascii=False,
            )
        )

    engine_b = VideoUnderstandingEngine(
        _FakeContext([_FakeVisionOnlyProvider("v_only")], llm_fn=_frames_llm),
        WatchConfig(enable_native_video=False),
    )
    res_b = await engine_b.inspect_video_segment(
        fake_mp4,
        _make_sample_media(),
        start_s=10,
        end_s=50,
        question="这段里有没有出现温度计？",
    )
    assert res_b["finding"] == "not_observed"
    assert res_b["mode_used"] == "segment_keyframes"


# ---------------------------------------------------------------------------
# 5. providers/bilibili/http_client.py tests
# ---------------------------------------------------------------------------


def test_endpoint_risk_gate_progressive_cooldown_and_isolation() -> None:
    now = [1000.0]
    gate = EndpointRiskGate(clock=lambda: now[0])

    assert gate.is_blocked("space") is False
    assert gate.record_risk_hit("space") == 30.0
    assert gate.is_blocked("space") is True
    assert gate.is_blocked("view") is False  # isolated!
    assert gate.is_blocked("popular") is False

    # Cooldown expires after 30s
    now[0] += 31.0
    assert gate.is_blocked("space") is False

    # Progressive escalation: 60 -> 120 -> 300 -> 300
    assert gate.record_risk_hit("space") == 60.0
    now[0] += 61.0
    assert gate.record_risk_hit("space") == 120.0
    now[0] += 121.0
    assert gate.record_risk_hit("space") == 300.0
    now[0] += 301.0
    assert gate.record_risk_hit("space") == 300.0

    # Success resets strike counter back to 30s
    gate.record_success("space")
    assert gate.is_blocked("space") is False
    assert gate.record_risk_hit("space") == 30.0


def test_validate_subtitle_track_overlap_timestamps_and_corruption() -> None:
    good_cues = [
        {"from": 1.0, "to": 4.0, "content": "大家好今天我们一起制作手工胡桃木咖啡机外壳"},
        {"from": 5.0, "to": 9.0, "content": "先把木板做四十五度斜切并用夹具固定"},
        {"from": 10.0, "to": 15.0, "content": "接着安装温控电路并做九巴水压测试"},
    ]
    ok, reason = validate_subtitle_track(
        good_cues,
        title="手工胡桃木咖啡机外壳制作",
        desc="斜切木板与电路组装测试",
        duration_s=60.0,
    )
    assert ok is True and reason == "ok"

    # Mismatched topic (cooking recipe on a Python programming video)
    wrong_topic = [
        {"from": 1.0, "to": 5.0, "content": "今天教大家做家常红烧肉，准备五花肉块冷水下锅焯水"},
        {"from": 6.0, "to": 11.0, "content": "加入姜片料酒去腥后放冰糖小火炒糖色"},
        {"from": 12.0, "to": 18.0, "content": "加热水小火慢炖五十分钟大火收汁即可出锅"},
    ]
    ok2, reason2 = validate_subtitle_track(
        wrong_topic,
        title="Python 异步编程 asyncio 事件循环底层原理详解",
        desc="深入解析协程调度与任务队列实现机制",
        duration_s=120.0,
    )
    assert ok2 is False
    assert reason2.startswith("low_topical_overlap")

    # Timestamp exceeds video duration wildly
    over_dur = [
        {"from": 10.0, "to": 15.0, "content": "胡桃木咖啡机制作第一部分"},
        {"from": 420.0, "to": 425.0, "content": "胡桃木咖啡机制作结束"},
    ]
    ok3, reason3 = validate_subtitle_track(over_dur, title="胡桃木咖啡机", duration_s=45.0)
    assert ok3 is False
    assert reason3.startswith("timestamp_exceeds_duration")

    # Corrupt encoding
    corrupt = [{"from": 1.0, "to": 3.0, "content": "\ufffd\ufffd\ufffd\ufffd乱码"}]
    ok4, reason4 = validate_subtitle_track(corrupt, duration_s=30.0)
    assert ok4 is False and reason4 == "corrupt_encoding"

    # Negative timestamp
    neg = [{"from": -5.0, "to": 2.0, "content": "正常内容"}]
    ok5, reason5 = validate_subtitle_track(neg, duration_s=30.0)
    assert ok5 is False and reason5 == "negative_timestamp"


def test_chinese_zone_map_and_resolve_zone_ids() -> None:
    expected_zones = {
        "科技", "知识", "生活", "美食", "鬼畜", "动画", "番剧", "游戏",
        "音乐", "影视", "动物圈", "运动", "汽车", "时尚", "资讯", "舞蹈",
    }
    assert expected_zones.issubset(set(CHINESE_ZONE_MAP.keys()))

    resolved = resolve_zone_ids(["科技", "生活", "动物", "不存在分区", "科技", "动物圈"])
    assert resolved == [(188, "科技"), (160, "生活"), (217, "动物圈")]


@pytest.mark.asyncio
async def test_bili_discovery_referer_cdn_isolation_risk_gate_and_heartbeat(
    tmp_path: Path,
) -> None:
    now_ts = int(time.time())
    captured_space_headers: list[dict[str, str]] = []
    captured_cdn_headers: list[dict[str, str]] = []
    heartbeat_forms: list[str] = []
    space_fail_mode = {"fail_412": False}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "MOCK_B3", "b_4": "MOCK_B4"}})
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "wbi_img": {
                            "img_url": f"https://i0.hdslb.com/bfs/wbi/{'a' * 32}.png",
                            "sub_url": f"https://i0.hdslb.com/bfs/wbi/{'b' * 32}.png",
                        }
                    },
                },
            )
        if "/x/web-interface/wbi/index/top/feed/rcmd" in url:
            assert "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "item": [
                            {
                                "goto": "ad",
                                "bvid": "BV1AdSkip001A",
                                "title": "信息流广告卡片",
                            },
                            {
                                "goto": "av",
                                "bvid": "BV1AdSkip002B",
                                "title": "带business_info的推广",
                                "business_info": {"ad_id": 999},
                            },
                            {
                                "goto": "av",
                                "bvid": "BV1Rcmd0001C",
                                "id": 30001,
                                "cid": 40001,
                                "title": "自然推荐科普好片",
                                "duration": 185,
                                "tid": 188,
                                "tname": "科技",
                                "pic": "//i0.hdslb.com/bfs/archive/rcmd.jpg",
                                "owner": {"mid": 50001, "name": "科普达人"},
                                "stat": {"view": 88000, "like": 4200, "danmaku": 310},
                            },
                        ]
                    },
                },
            )
        if "/x/web-interface/history/cursor" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "list": [
                            {"author_mid": 70001, "author_name": "常看UP甲", "history": {"business": "archive"}},
                            {"author_mid": 70002, "author_name": "常看UP乙", "history": {"business": "archive"}},
                            {"author_mid": 70001, "author_name": "常看UP甲", "history": {"business": "archive"}},
                            {"author_mid": 70003, "author_name": "专栏作者", "history": {"business": "article"}},
                        ]
                    },
                },
            )
        if "/x/space/wbi/arc/search" in url:
            captured_space_headers.append(dict(request.headers))
            if space_fail_mode["fail_412"]:
                return httpx.Response(412)
            assert "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "list": {
                            "vlist": [
                                {
                                    "bvid": "BV1Spac0001A",
                                    "aid": 80001,
                                    "title": "三天内新投稿",
                                    "description": "刚刚更新",
                                    "author": "常看UP甲",
                                    "mid": 70001,
                                    "length": "03:20",
                                    "created": now_ts - 3600,
                                    "typeid": 188,
                                    "play": 12000,
                                    "comment": 88,
                                    "video_review": 45,
                                },
                                {
                                    "bvid": "BV1Spac0002B",
                                    "aid": 80002,
                                    "title": "十天前旧投稿",
                                    "author": "常看UP甲",
                                    "mid": 70001,
                                    "length": "05:00",
                                    "created": now_ts - 10 * 86400,
                                    "typeid": 188,
                                },
                            ]
                        }
                    },
                },
            )
        if "/x/web-interface/newlist" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "archives": [
                            {
                                "bvid": "BV1Zone0001A",
                                "aid": 90001,
                                "cid": 90002,
                                "title": "科技分区热门新品拆解",
                                "desc": "详细主板分析",
                                "duration": 240,
                                "tname": "科技",
                                "owner": {"mid": 60001, "name": "拆解频道"},
                                "stat": {"view": 45000, "like": 2100},
                            }
                        ]
                    },
                },
            )
        if "/x/web-interface/popular" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "list": [
                            {
                                "bvid": "BV1Popu0001A",
                                "aid": 91001,
                                "title": "热门视频依然畅通",
                                "duration": 95,
                                "tname": "生活",
                                "owner": {"mid": 61001, "name": "生活UP"},
                                "stat": {"view": 99000, "like": 5000},
                            }
                        ]
                    },
                },
            )
        if "/x/click-interface/web/heartbeat" in url:
            heartbeat_forms.append(request.content.decode("utf-8", errors="replace"))
            return httpx.Response(200, json={"code": 0, "message": "0"})
        if "bilivideo.com/clean.mp4" in url:
            captured_cdn_headers.append(dict(request.headers))
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"z" * 1024)
        return httpx.Response(404)

    # Deliberately populate auth cookies into httpx.AsyncClient's own cookie jar to verify CDN isolation!
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        cookies={"SESSDATA": "JAR_SECRET_SESSDATA", "bili_jct": "JAR_SECRET_CSRF"},
    ) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        auth._sessdata = "AUTH_SECRET_SESSDATA"
        auth._bili_jct = "AUTH_SECRET_CSRF"
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)

        # 1. Home rcmd strictly keeps goto=='av', skips ads, sets source_channel='rcmd', tname & up_mid
        rcmd = await bili.fetch_home_rcmd(limit=10)
        assert len(rcmd) == 1
        assert rcmd[0].media_id == "BV1Rcmd0001C"
        assert rcmd[0].source_channel == "rcmd"
        assert rcmd[0].tname == "科技"
        assert rcmd[0].up_mid == "50001"
        assert rcmd[0].media is not None and rcmd[0].media.author.uid == "50001"

        # 2. Watch history authors ranked by frequency (non-archive skipped)
        authors = await bili.fetch_watch_history_authors(limit=8)
        assert authors == [(70001, "常看UP甲"), (70002, "常看UP乙")]

        # 3. Space recent videos uses space Referer + filters within_days=3
        up_vids = await bili.fetch_up_recent_videos(70001, within_days=3, limit=5, now_ts=float(now_ts))
        assert len(up_vids) == 1
        assert up_vids[0].media_id == "BV1Spac0001A"
        assert up_vids[0].source_channel == "frequent_up"
        assert up_vids[0].up_mid == "70001"
        assert up_vids[0].tname == "科技"
        assert captured_space_headers[-1].get("referer") == "https://space.bilibili.com/70001/"
        assert captured_space_headers[-1].get("origin") == "https://space.bilibili.com"

        # 4. Region videos by Chinese zone name
        zone_vids = await bili.fetch_region_videos(["科技"], limit=5)
        assert len(zone_vids) == 1
        assert zone_vids[0].source_channel == "zone:科技"
        assert zone_vids[0].tname == "科技"
        assert zone_vids[0].up_mid == "60001"

        # 5. Per-group 412 isolation: tripping `space` NEVER blocks `popular`!
        space_fail_mode["fail_412"] = True
        with pytest.raises(RateLimitError):
            await bili.fetch_up_recent_videos(70001, within_days=3, limit=5)
        assert bili.risk_gate.is_blocked("space") is True
        assert bili.risk_gate.is_blocked("popular") is False
        pop = await bili.fetch_popular(limit=5)
        assert len(pop) == 1 and pop[0].tname == "生活" and pop[0].up_mid == "61001"

        # 6. CDN download NEVER leaks SESSDATA/bili_jct even when client cookie jar has them!
        media_for_dl = VideoMedia(
            platform="bilibili",
            media_id="BV1Rcmd0001C",
            lowbr_video_urls=["https://upos-sz-mirror.bilivideo.com/clean.mp4"],
        )
        saved = await bili.download_video(media_for_dl, tmp_path / "dl.mp4")
        assert saved.is_file()
        assert len(captured_cdn_headers) == 1
        cdn_cookie = captured_cdn_headers[0].get("cookie", "")
        assert "SESSDATA" not in cdn_cookie and "bili_jct" not in cdn_cookie
        assert "cookie" not in {k.lower() for k in captured_cdn_headers[0]}

        # 7. Two-step opt-in heartbeat (start + progressed) & fail-open when blocked
        ok_hb = await bili.report_watch_heartbeat(30001, 40001, 100.0, bvid="BV1Rcmd0001C")
        assert ok_hb is True
        assert len(heartbeat_forms) == 2
        assert "played_time=0" in heartbeat_forms[0] and "play_type=1" in heartbeat_forms[0]
        assert "played_time=85" in heartbeat_forms[1] and "play_type=0" in heartbeat_forms[1]

        # Fail-open when history group is in cooldown
        bili.risk_gate.record_risk_hit("history")
        assert await bili.report_watch_heartbeat(30001, 40001, 100.0, bvid="BV1Rcmd0001C") is False
