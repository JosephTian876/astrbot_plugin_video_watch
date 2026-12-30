"""Unit tests for Gemini Decision 2 (GD2) multimodal wire format, 128-question chunking,
4-6 low-res keyframe taste gating, and 1-pass batched semantic ad_filter with graceful fallback.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import types
from typing import Any

from PIL import Image
import pytest

from tests.test_decision_client_and_api import (
    _FakeDecisionProvider,
    _HostBooleanAns,
    _HostChoiceAns,
    _HostScoreAns,
    _fake_runtime_types,
)
from tests.test_decision_proactive_and_taste import _sample_digest
from video_watch.decision_client import (
    AstrBotDecisionClient,
    BooleanQuestionSpec,
    is_gemini_decision_provider,
)
from video_watch.media import understand as understand_mod
from video_watch.media.ad_filter import (
    AdFilterResult,
    filter_sponsored_segments_async,
)
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    _load_existing_frame_bytes,
    calibrate_digest_with_decision_client,
)
from video_watch.models import VideoMedia, WatchConfig


def _make_colored_jpeg(rgb: tuple[int, int, int], width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_colored_png(rgb: tuple[int, int, int], width: int = 800, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. DecisionInputContent Wire Format & AstrBot DecisionService.ask(..., images=...)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_batch_emits_official_decision_input_content_and_supports_6_images() -> None:
    rtypes = _fake_runtime_types()

    def _ok_handler(questions: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        return {k: _HostBooleanAns(probability=0.81) for k in questions}

    prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_ok_handler,
    )
    assert is_gemini_decision_provider(prov) is True

    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )

    six_frames = [
        ("image/jpeg", _make_colored_jpeg((20 * i, 80, 180)))
        for i in range(6)
    ]
    res = await dc.ask_batch(
        scene="taste_and_gate",
        state={"title": "多帧视觉测试"},
        questions={"is_ad": BooleanQuestionSpec("是否为广告")},
        images=six_frames,
    )
    assert res is not None
    assert res.used_images is True
    assert res.bool_prob("is_ad") == pytest.approx(0.81)

    assert len(prov.calls) == 1
    blocks = prov.calls[0]["state"]
    assert isinstance(blocks, list)
    assert len(blocks) == 7  # 1 text block + 6 image blocks (no silent truncation at 4!)
    assert blocks[0]["type"] == "text"
    assert "多帧视觉测试" in blocks[0]["text"]
    for img_block in blocks[1:]:
        assert img_block["type"] == "image"
        assert img_block["mime_type"] == "image/jpeg"
        assert img_block["resolution"] == "low"
        assert "inline_data" not in img_block
        assert len(base64.b64decode(img_block["data"])) > 0

    # Explicit resolution="medium" honored; invalid resolution normalizes back to "low"
    await dc.ask_batch(
        scene="taste_and_gate",
        state="hi",
        questions={"ok": BooleanQuestionSpec("ok?")},
        images=[("image/png", _make_colored_png((200, 50, 50)))],
        image_resolution="medium",
    )
    assert prov.calls[1]["state"][1]["resolution"] == "medium"
    assert prov.calls[1]["state"][1]["mime_type"] == "image/png"

    await dc.ask_batch(
        scene="taste_and_gate",
        state="hi",
        questions={"ok": BooleanQuestionSpec("ok?")},
        images=[("image/jpeg", _make_colored_jpeg((10, 20, 30)))],
        image_resolution="bogus_res",
    )
    assert prov.calls[2]["state"][1]["resolution"] == "low"


@pytest.mark.asyncio
async def test_ask_batch_passes_images_to_updated_decision_service_and_compat_fallbacks() -> None:
    rtypes = _fake_runtime_types()

    def _ok_handler(questions: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        return {k: _HostBooleanAns(probability=0.72) for k in questions}

    prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_ok_handler,
    )
    pm = types.SimpleNamespace(
        decision_provider_insts=[prov],
        curr_decision_provider_inst=prov,
        curr_decision_provider_id="hajimi-gd2",
        inst_map={"hajimi-gd2": prov},
    )

    # Case A: Updated AstrBot DecisionService.ask accepts `images=` & `image_resolution=`
    service_calls: list[dict[str, Any]] = []

    class _UpdatedDecisionService:
        async def ask(
            self,
            questions: dict[str, Any],
            state: Any = None,
            *,
            provider_id: str | None = None,
            images: list[dict[str, Any]] | None = None,
            image_resolution: str | None = None,
        ) -> dict[str, Any]:
            service_calls.append(
                {
                    "questions": dict(questions),
                    "state": state,
                    "provider_id": provider_id,
                    "images": images,
                    "image_resolution": image_resolution,
                }
            )
            return {k: _HostBooleanAns(probability=0.93) for k in questions}

    ctx_updated = types.SimpleNamespace(
        provider_manager=pm,
        decision=_UpdatedDecisionService(),
    )
    dc_updated = AstrBotDecisionClient(
        ctx_updated,
        WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
    )
    res_svc = await dc_updated.ask_batch(
        scene="taste_and_gate",
        state={"title": "咖啡拉花"},
        questions={"good": BooleanQuestionSpec("好看吗")},
        images=[("image/jpeg", _make_colored_jpeg((100, 70, 40)))],
    )
    assert res_svc is not None
    assert res_svc.used_images is True
    assert res_svc.bool_prob("good") == pytest.approx(0.93)
    assert len(service_calls) == 1
    assert len(prov.calls) == 0  # went cleanly through DecisionService.ask!
    sc = service_calls[0]
    assert sc["provider_id"] == "hajimi-gd2"
    assert sc["state"] == {"title": "咖啡拉花"}  # plain state, NOT double-wrapped with images
    assert sc["image_resolution"] == "low"
    assert isinstance(sc["images"], list) and len(sc["images"]) == 1
    assert sc["images"][0]["type"] == "image"
    assert sc["images"][0]["resolution"] == "low"
    assert "inline_data" not in sc["images"][0]

    # Case B: Legacy AstrBot DecisionService.ask has NO `images` kwarg -> falls back cleanly
    legacy_svc_calls = {"count": 0}

    class _LegacyDecisionService:
        async def ask(
            self,
            questions: dict[str, Any],
            state: Any = None,
            *,
            provider_id: str | None = None,
        ) -> dict[str, Any]:
            legacy_svc_calls["count"] += 1
            return {k: _HostBooleanAns(probability=0.5) for k in questions}

    ctx_legacy = types.SimpleNamespace(
        provider_manager=pm,
        decision=_LegacyDecisionService(),
    )
    dc_legacy = AstrBotDecisionClient(
        ctx_legacy,
        WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
    )
    res_leg = await dc_legacy.ask_batch(
        scene="taste_and_gate",
        state={"title": "旧内核兼容"},
        questions={"good": BooleanQuestionSpec("好看吗")},
        images=[("image/jpeg", _make_colored_jpeg((30, 120, 210)))],
    )
    assert res_leg is not None
    assert res_leg.used_images is True
    assert res_leg.bool_prob("good") == pytest.approx(0.72)
    assert legacy_svc_calls["count"] == 0
    assert len(prov.calls) == 1
    assert prov.calls[0]["state"][0]["type"] == "text"
    assert prov.calls[0]["state"][1]["type"] == "image"
    assert prov.calls[0]["state"][1]["resolution"] == "low"

    # Case C: Direct DecisionProvider.ask accepting `images=` & `image_resolution=`
    direct_calls: list[dict[str, Any]] = []

    class _ImageKwargProvider(_FakeDecisionProvider):
        async def ask(
            self,
            questions: dict[str, Any],
            state: Any = None,
            *,
            request_max_retries: int = 0,
            images: list[dict[str, Any]] | None = None,
            image_resolution: str | None = None,
        ) -> dict[str, Any]:
            direct_calls.append(
                {
                    "state": state,
                    "images": images,
                    "image_resolution": image_resolution,
                    "request_max_retries": request_max_retries,
                }
            )
            return {k: _HostBooleanAns(probability=0.88) for k in questions}

    direct_prov = _ImageKwargProvider(
        "direct-gd2",
        ptype="gemini_decision",
        supports_multimodal=True,
    )
    dc_direct = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="direct-gd2"),
        runtime_types=rtypes,
        mock_providers=[direct_prov],
    )
    res_dir = await dc_direct.ask_batch(
        scene="taste_and_gate",
        state={"title": "直连图片参数"},
        questions={"good": BooleanQuestionSpec("好看吗")},
        images=[("image/jpeg", _make_colored_jpeg((15, 190, 90)))],
    )
    assert res_dir is not None and res_dir.bool_prob("good") == pytest.approx(0.88)
    assert len(direct_calls) == 1
    assert direct_calls[0]["state"] == {"title": "直连图片参数"}
    assert direct_calls[0]["image_resolution"] == "low"
    assert direct_calls[0]["request_max_retries"] == 1
    assert direct_calls[0]["images"][0]["type"] == "image"
    assert direct_calls[0]["images"][0]["resolution"] == "low"

    # Case D: DecisionService.ask declares `images` but raises TypeError at runtime -> falls back cleanly
    class _TypeErrorDecisionService:
        async def ask(
            self,
            questions: dict[str, Any],
            state: Any = None,
            *,
            provider_id: str | None = None,
            images: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            raise TypeError("unexpected keyword argument 'images'")

    calls_before_d = len(prov.calls)
    ctx_typeerr = types.SimpleNamespace(
        provider_manager=pm,
        decision=_TypeErrorDecisionService(),
    )
    dc_typeerr = AstrBotDecisionClient(
        ctx_typeerr,
        WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
    )
    res_te = await dc_typeerr.ask_batch(
        scene="taste_and_gate",
        state={"title": "运行时兼容回退"},
        questions={"good": BooleanQuestionSpec("好看吗")},
        images=[("image/jpeg", _make_colored_jpeg((90, 90, 90)))],
    )
    assert res_te is not None and res_te.bool_prob("good") == pytest.approx(0.72)
    assert len(prov.calls) == calls_before_d + 1
    assert prov.calls[-1]["state"][1]["type"] == "image"
    assert prov.calls[-1]["state"][1]["resolution"] == "low"


# ---------------------------------------------------------------------------
# 2. 128-Question Chunk Safety Cap (GD2) vs 16-Question Cap (SystemOne)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_decision_128_question_chunking_vs_system_one_16_cap() -> None:
    rtypes = _fake_runtime_types()

    def _make_n_questions(n: int) -> dict[str, BooleanQuestionSpec]:
        return {
            f"seg_{i}_is_ad": BooleanQuestionSpec(f"segment {i} is ad?")
            for i in range(n)
        }

    # GD2 relay rejecting > 128 questions with HTTP 400
    gd2_sizes: list[int] = []

    def _gd2_handler(q_map: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        gd2_sizes.append(len(q_map))
        if len(q_map) > 128:
            raise RuntimeError("HTTP 400 invalid_decision_request: max 128 questions")
        return {
            k: _HostBooleanAns(probability=0.9 if k.endswith("_0_is_ad") or k.endswith("_128_is_ad") else 0.05)
            for k in q_map
        }

    gd2_prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_gd2_handler,
    )
    # Even if provider advertises max_questions=256, safety cap holds at 128 for relay safety!
    gd2_prov.max_questions = 256  # type: ignore[attr-defined]

    dc_gd2 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[gd2_prov],
    )

    # Exactly 128 questions -> 1 single request!
    res_128 = await dc_gd2.ask_batch(
        scene="taste_and_gate",
        state="full transcript",
        questions=_make_n_questions(128),
    )
    assert res_128 is not None
    assert gd2_sizes == [128]
    assert len(res_128.answers) == 128
    assert res_128.bool_prob("seg_0_is_ad") == pytest.approx(0.9)

    # 129 questions -> 2 chunked requests [128, 1], all 129 answers merged!
    gd2_sizes.clear()
    res_129 = await dc_gd2.ask_batch(
        scene="taste_and_gate",
        state="full transcript",
        questions=_make_n_questions(129),
    )
    assert res_129 is not None
    assert gd2_sizes == [128, 1]
    assert len(res_129.answers) == 129
    assert res_129.bool_prob("seg_0_is_ad") == pytest.approx(0.9)
    assert res_129.bool_prob("seg_128_is_ad") == pytest.approx(0.9)
    assert res_129.bool_prob("seg_50_is_ad") == pytest.approx(0.05)

    # Smaller advertised max_questions (e.g. 64) on GD2 is also respected
    gd2_prov.max_questions = 64  # type: ignore[attr-defined]
    gd2_sizes.clear()
    res_65 = await dc_gd2.ask_batch(
        scene="taste_and_gate",
        state="full transcript",
        questions=_make_n_questions(65),
    )
    assert res_65 is not None
    assert gd2_sizes == [64, 1]

    # SystemOne keeps its strict 16-question cap (17 -> [16, 1])
    s1_sizes: list[int] = []

    def _s1_handler(q_map: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        s1_sizes.append(len(q_map))
        assert len(q_map) <= 16
        return {k: _HostBooleanAns(probability=0.1) for k in q_map}

    s1_prov = _FakeDecisionProvider(
        "starbridge-jev",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=_s1_handler,
    )
    dc_s1 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="starbridge-jev"),
        runtime_types=rtypes,
        mock_providers=[s1_prov],
    )
    res_17 = await dc_s1.ask_batch(
        scene="candidate_triage",
        state="state",
        questions=_make_n_questions(17),
    )
    assert res_17 is not None
    assert s1_sizes == [16, 1]
    assert len(res_17.answers) == 17


# ---------------------------------------------------------------------------
# 3. 4-6 Low-Res Keyframes on Multimodal GD2 vs 2 on Legacy / 0 on Text-Only
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_taste_and_gate_loads_5_low_res_keyframes_on_gd2_vs_2_on_legacy_and_0_on_text_only(
    tmp_path: Path,
) -> None:
    rtypes = _fake_runtime_types()

    # Create 8 distinct keyframes
    frame_paths: list[Path] = []
    for idx in range(8):
        fp = tmp_path / f"frame_{idx}.jpg"
        fp.write_bytes(_make_colored_jpeg((idx * 30, 100, 220 - idx * 20)))
        frame_paths.append(fp)

    # Verify _load_existing_frame_bytes uniformly samples 5 frames (including first & last)
    sampled_5 = await _load_existing_frame_bytes(frame_paths, max_frames=5)
    assert len(sampled_5) == 5
    assert sampled_5[0] == frame_paths[0].read_bytes()
    assert sampled_5[-1] == frame_paths[-1].read_bytes()

    # Verify _load_existing_frame_bytes preserves legacy 2-frame behavior (first & mid)
    sampled_2 = await _load_existing_frame_bytes(frame_paths, max_frames=2)
    assert len(sampled_2) == 2
    assert sampled_2[0] == frame_paths[0].read_bytes()
    assert sampled_2[1] == frame_paths[4].read_bytes()

    def _taste_answers(_q: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "persona_affinity": _HostChoiceAns(
                choice="love",
                probability=0.91,
                probabilities={"love": 0.91, "like": 0.07, "neutral": 0.01, "dislike": 0.01},
            ),
            "calibrated_score": _HostScoreAns(
                score=7.5, legend={}, probabilities={}
            ),
            "is_commercial_ad": _HostBooleanAns(probability=0.03),
            "should_share_qq": _HostBooleanAns(probability=0.85),
            "worth_companion_memory": _HostBooleanAns(probability=0.90),
        }

    # 1) Multimodal GD2 -> 5 frames at resolution="low" in 1 single request!
    gd2_prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_taste_answers,
    )
    dc_gd2 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[gd2_prov],
    )
    out_gd2 = await calibrate_digest_with_decision_client(
        _sample_digest(),
        decision_client=dc_gd2,
        persona_taste_profile="喜欢治愈风景与猫咪",
        keyframe_paths=frame_paths,
    )
    assert out_gd2 is not None
    assert len(gd2_prov.calls) == 1
    gd2_blocks = gd2_prov.calls[0]["state"]
    assert isinstance(gd2_blocks, list)
    assert len(gd2_blocks) == 6  # 1 text + 5 keyframes!
    assert gd2_blocks[0]["type"] == "text"
    for blk in gd2_blocks[1:]:
        assert blk["type"] == "image"
        assert blk["resolution"] == "low"
        assert "inline_data" not in blk

    # 2) Legacy non-GD2 multimodal provider -> keeps 2 keyframes!
    legacy_mm_prov = _FakeDecisionProvider(
        "legacy-mm-dec",
        ptype="custom_mm_decision",
        model="legacy-mm-1",
        supports_multimodal=True,
        handler=_taste_answers,
    )
    assert is_gemini_decision_provider(legacy_mm_prov) is False
    dc_legacy_mm = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="legacy-mm-dec"),
        runtime_types=rtypes,
        mock_providers=[legacy_mm_prov],
    )
    out_leg = await calibrate_digest_with_decision_client(
        _sample_digest(),
        decision_client=dc_legacy_mm,
        keyframe_paths=frame_paths,
    )
    assert out_leg is not None
    assert len(legacy_mm_prov.calls) == 1
    leg_blocks = legacy_mm_prov.calls[0]["state"]
    assert isinstance(leg_blocks, list)
    assert len(leg_blocks) == 3  # 1 text + 2 keyframes!

    # 3) Text-only SystemOne provider -> 0 keyframes (plain dict state)!
    s1_prov = _FakeDecisionProvider(
        "starbridge-jev",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=_taste_answers,
    )
    dc_s1 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="starbridge-jev"),
        runtime_types=rtypes,
        mock_providers=[s1_prov],
    )
    out_s1 = await calibrate_digest_with_decision_client(
        _sample_digest(),
        decision_client=dc_s1,
        keyframe_paths=frame_paths,
    )
    assert out_s1 is not None
    assert len(s1_prov.calls) == 1
    assert isinstance(s1_prov.calls[0]["state"], dict)


# ---------------------------------------------------------------------------
# 4. 1-Pass Batched GD2 Semantic Ad-Filter & Graceful Fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gd2_ad_filter_1pass_semantic_detection_false_positive_immunity_and_pure_ad() -> None:
    rtypes = _fake_runtime_types()

    # Case A: Subtle mid-roll sponsored ad with ZERO brittle regex keywords
    subtle_lines = [
        "[00:00] 大家好，今天讲一下 Python 异步事件循环如何排查卡顿问题",
        "[00:25] 说到经常熬夜写代码，我最近桌边常备这款零糖气泡饮，入口绵密还解腻，感兴趣的朋友可以去尝尝新出的青提味",
        "[00:55] 回到正题，我们可以用 asyncio 的慢回调日志定位阻塞点",
        "[01:20] 把同步文件读写丢进线程池后延迟立刻降了下来",
    ]

    def _subtle_handler(questions: dict[str, Any], state: Any, _retries: Any) -> dict[str, Any]:
        assert isinstance(state, dict)
        assert "[seg_0]" in state["transcript"] and "[seg_3]" in state["transcript"]
        assert set(questions.keys()) == {f"seg_{i}_is_ad" for i in range(4)}
        return {
            "seg_0_is_ad": _HostBooleanAns(probability=0.02),
            "seg_1_is_ad": _HostBooleanAns(probability=0.94),
            "seg_2_is_ad": _HostBooleanAns(probability=0.01),
            "seg_3_is_ad": _HostBooleanAns(probability=0.01),
        }

    prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_subtle_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )

    res: AdFilterResult = await filter_sponsored_segments_async(
        subtle_lines,
        title="Python 异步性能排查实战",
        decision_client=dc,
    )
    assert len(prov.calls) == 1  # 1 single batched GD2 call!
    assert res.source == "gd2"
    assert res.is_pure_ad is False
    assert res.removed_count == 1
    assert "零糖气泡饮" not in res.text
    assert "慢回调日志" in res.text
    assert "gd2_semantic_ad" in res.matched_markers
    assert res.reason == "gd2_sponsored_segment_stripped"

    # Case B: Anti-scam video quoting regex trigger words -> GD2 keeps ALL lines (0 false positives!)
    anti_scam_lines = [
        "[00:05] 今天教大家识别短视频里最常见的伪科普套路",
        "[00:18] 它们通常会诱导你点击评论区蓝链领券下单买高价三无产品",
        "[00:32] 遇到这种引导大家一定保持警惕直接划走",
    ]

    prov._handler = lambda q, _s, _r: {k: _HostBooleanAns(probability=0.03) for k in q}
    res_clean = await filter_sponsored_segments_async(
        anti_scam_lines,
        title="反诈科普：识破伪专家话术",
        decision_client=dc,
    )
    assert res_clean.source == "gd2"
    assert res_clean.is_pure_ad is False
    assert res_clean.removed_count == 0
    assert res_clean.lines == anti_scam_lines
    assert "评论区蓝链" in res_clean.text

    # Case C: Pure-ad transcript (>=65% chars flagged semantically) -> keeps original intact for refund!
    pure_ad_lines = [
        "[00:00] 姐妹们今天必须给你们安利这支我回购三次的保湿精华",
        "[00:15] 质地轻薄不黏腻，换季泛红涂两晚就稳住了，现在活动力度超大",
        "[00:30] 预算有限的宝子直接冲套装最划算，库存真的不多啦",
    ]
    prov._handler = lambda q, _s, _r: {k: _HostBooleanAns(probability=0.96) for k in q}
    res_pure = await filter_sponsored_segments_async(
        pure_ad_lines,
        title="换季护肤分享",
        decision_client=dc,
    )
    assert res_pure.source == "gd2"
    assert res_pure.is_pure_ad is True
    assert res_pure.removed_ratio >= 0.65
    assert res_pure.lines == pure_ad_lines  # original preserved intact!
    assert res_pure.text == "\n".join(pure_ad_lines)

    # Case D: Topic-exempt title bypasses GD2 with ZERO calls!
    calls_before = len(prov.calls)
    res_exempt = await filter_sponsored_segments_async(
        pure_ad_lines,
        title="五款秋冬保湿精华横评测评",
        decision_client=dc,
    )
    assert len(prov.calls) == calls_before
    assert res_exempt.is_pure_ad is False
    assert res_exempt.removed_count == 0
    assert res_exempt.reason == "topic_exempt:测评"


@pytest.mark.asyncio
async def test_gd2_ad_filter_merges_long_transcript_into_1_call_and_chunks_over_128() -> None:
    rtypes = _fake_runtime_types()
    call_q_counts: list[int] = []

    def _handler(questions: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        call_q_counts.append(len(questions))
        assert len(questions) <= 128
        return {
            k: _HostBooleanAns(
                probability=0.92 if k in ("seg_2_is_ad", "seg_128_is_ad") else 0.04
            )
            for k in questions
        }

    prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )

    # 1) 120 short subtitle lines -> merged into compact semantic segments -> 1 single GD2 call!
    short_subs = [f"[00:{i // 2:02d}] 第{i}句字幕内容讲解细节" for i in range(120)]
    res_merged = await filter_sponsored_segments_async(
        short_subs,
        title="十五分钟技术拆解",
        decision_client=dc,
    )
    assert res_merged.source == "gd2"
    assert len(call_q_counts) == 1
    assert call_q_counts[0] < 120
    assert res_merged.removed_count >= 1  # seg_2 window removed cleanly

    # 2) 129 unmerged segments -> transparently chunked at [128, 1] with zero HTTP 400!
    call_q_counts.clear()
    many_lines = [f"[00:00] 段落{i}详细说明具体实现步骤" for i in range(129)]
    res_chunked = await filter_sponsored_segments_async(
        many_lines,
        title="超长课程实录",
        decision_client=dc,
        unmerged_max_lines=200,
    )
    assert res_chunked.source == "gd2"
    assert call_q_counts == [128, 1]
    assert res_chunked.removed_count == 2  # seg_2 (chunk 1) and seg_128 (chunk 2)
    assert "段落2详细说明" not in res_chunked.text
    assert "段落128详细说明" not in res_chunked.text
    assert "段落50详细说明" in res_chunked.text


@pytest.mark.asyncio
async def test_gd2_ad_filter_graceful_fallback_on_none_disabled_system_one_timeout_and_cancel() -> None:
    rtypes = _fake_runtime_types()
    regex_ad_lines = [
        "[00:00] 先把鸡胸肉切丁腌制十分钟备用",
        "[00:15] 本期视频由某厨具赞助播出，点击评论区蓝链领券下单",
        "[00:30] 最后热锅快炒两分钟撒上葱花出锅",
    ]

    # 1) No decision_client -> regex fallback
    r_none = await filter_sponsored_segments_async(
        regex_ad_lines, title="家常菜教程", decision_client=None
    )
    assert r_none.source == "regex"
    assert r_none.removed_count == 1
    assert "评论区蓝链" not in r_none.text

    # 2) Active provider is SystemOne / JEV (16-q cap) -> unlocked from GD2-only lock!
    #    Uses semantic decision filtering directly (source="decision"), while paid wrapper skips to regex.
    s1_prov = _FakeDecisionProvider(
        "starbridge-jev",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=lambda q, _s, _r: {
            k: _HostBooleanAns(probability=0.92 if k == "seg_1_is_ad" else 0.02)
            for k in q
        },
    )
    dc_s1 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="starbridge-jev"),
        runtime_types=rtypes,
        mock_providers=[s1_prov],
    )
    r_s1 = await filter_sponsored_segments_async(
        regex_ad_lines, title="家常菜教程", decision_client=dc_s1
    )
    assert r_s1.source == "decision"
    assert len(s1_prov.calls) == 1
    assert r_s1.removed_count == 1
    assert "评论区蓝链" not in r_s1.text

    paid_prov = _FakeDecisionProvider(
        "paid-oai-dec",
        ptype="openai_decision",
        model="gpt-4o-mini",
        supports_multimodal=False,
        handler=lambda q, _s, _r: {k: _HostBooleanAns(probability=0.01) for k in q},
    )
    dc_paid = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="paid-oai-dec"),
        runtime_types=rtypes,
        mock_providers=[paid_prov],
    )
    r_paid = await filter_sponsored_segments_async(
        regex_ad_lines, title="家常菜教程", decision_client=dc_paid
    )
    assert r_paid.source == "regex"
    assert len(paid_prov.calls) == 0
    assert r_paid.removed_count == 1

    # 3) Scene disabled -> 0 GD2 calls, regex fallback
    gd2_prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=lambda q, _s, _r: {k: _HostBooleanAns(probability=0.01) for k in q},
    )
    dc_off = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(
            decision_provider_id="hajimi-gd2",
            decision_enabled_scenes=("role_gate",),
        ),
        runtime_types=rtypes,
        mock_providers=[gd2_prov],
    )
    r_off = await filter_sponsored_segments_async(
        regex_ad_lines, title="家常菜教程", decision_client=dc_off
    )
    assert r_off.source == "regex"
    assert len(gd2_prov.calls) == 0
    assert r_off.removed_count == 1

    # 4) Timeout / runtime exception -> clean regex fallback without raising
    async def _slow_handler(_q: Any, _s: Any, _r: Any) -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return {}

    slow_prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_slow_handler,
    )
    dc_slow = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[slow_prov],
    )
    r_timeout = await filter_sponsored_segments_async(
        regex_ad_lines,
        title="家常菜教程",
        decision_client=dc_slow,
        timeout_s=0.1,
    )
    assert r_timeout.source == "regex"
    assert r_timeout.removed_count == 1
    assert "鸡胸肉" in r_timeout.text

    # 5) CancelledError propagates untouched
    async def _cancel_handler(_q: Any, _s: Any, _r: Any) -> dict[str, Any]:
        raise asyncio.CancelledError()

    cancel_prov = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_cancel_handler,
    )
    dc_cancel = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[cancel_prov],
    )
    with pytest.raises(asyncio.CancelledError):
        await filter_sponsored_segments_async(
            regex_ad_lines, title="家常菜教程", decision_client=dc_cancel
        )


# ---------------------------------------------------------------------------
# 5. End-to-End VideoUnderstandingEngine Wiring (Subtitles + STT + No Regex Override)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_understand_engine_uses_gd2_ad_filter_for_subtitles_and_stt_without_regex_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    rtypes = _fake_runtime_types()

    # 1) Pure-ad detected semantically by GD2 (zero regex keywords) skips download & VLM!
    pure_ad_media = VideoMedia(
        platform="bilibili",
        media_id="BV1GD2AD0001",
        title="最近超爱的日常好物",
        subtitles=[
            "[00:00] 宝子们今天分享这台桌面香薰机我真的每天都在用",
            "[00:15] 雾气超级细腻而且静音，摆在书桌上幸福感直接拉满",
            "[00:30] 现在入手还有联名礼盒包装，喜欢的小伙伴趁活动赶紧冲",
        ],
    )
    gd2_pure = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=lambda q, _s, _r: {k: _HostBooleanAns(probability=0.95) for k in q},
    )
    dc_pure = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[gd2_pure],
    )
    engine_pure = VideoUnderstandingEngine(
        types.SimpleNamespace(),
        WatchConfig(enable_ad_filter=True),
        decision_client=dc_pure,
    )
    digest_pure = await engine_pure.understand(pure_ad_media)
    assert digest_pure.is_pure_ad is True
    assert digest_pure.mode_used == "pure_ad_skipped"
    assert len(gd2_pure.calls) == 1

    # 2) Anti-scam subtitles cleared by GD2 MUST survive into the VLM prompt intact
    #    (not re-stripped by sync regex in `_build_metadata_context`), with only 1 GD2 ad call!
    anti_scam_media = VideoMedia(
        platform="bilibili",
        media_id="BV1GD2OK0002",
        title="如何识破短视频带货骗局",
        subtitles=[
            "[00:00] 今天揭秘常见伪科普引流套路",
            "[00:15] 骗子常说点击评论区蓝链领券下单买高价保健品",
            "[00:30] 大家遇到这种情况直接举报不要轻信",
        ],
    )
    ad_calls = {"count": 0}

    def _mixed_handler(questions: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        if any(k.startswith("seg_") for k in questions):
            ad_calls["count"] += 1
            return {k: _HostBooleanAns(probability=0.02) for k in questions}
        return {
            "persona_affinity": _HostChoiceAns(
                choice="like", probability=0.8, probabilities={"like": 0.8, "neutral": 0.2}
            ),
            "calibrated_score": _HostScoreAns(score=7.0, legend={}, probabilities={}),
            "is_commercial_ad": _HostBooleanAns(probability=0.02),
            "should_share_qq": _HostBooleanAns(probability=0.7),
            "worth_companion_memory": _HostBooleanAns(probability=0.7),
        }

    gd2_ok = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_mixed_handler,
    )
    dc_ok = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[gd2_ok],
    )

    captured_prompts: list[str] = []

    class _FakeVlmProv:
        id = "vlm-1"
        provider_config = {"id": "vlm-1", "type": "openai_chat_completion", "model": "gpt-4o"}

        def meta(self) -> Any:
            return types.SimpleNamespace(id="vlm-1", type="openai_chat_completion", model="gpt-4o")

    engine_ok = VideoUnderstandingEngine(
        types.SimpleNamespace(),
        WatchConfig(enable_ad_filter=True, enable_native_video=False, enable_native_audio=False),
        decision_client=dc_ok,
    )
    monkeypatch.setattr(
        engine_ok,
        "select_vision_providers",
        lambda **_kw: [("vlm-1", _FakeVlmProv())],
    )

    async def _fake_call_vlm(
        _pid: str, _prov: Any, *, prompt: str, **_kw: Any
    ) -> tuple[str, int]:
        captured_prompts.append(prompt)
        return (
            json.dumps(
                {
                    "summary": "揭秘伪科普骗局的防骗讲解",
                    "visual_highlights": ["[帧1] 讲解防骗案例"],
                    "spoken_points": ["识破伪科普引流"],
                    "mood_and_bgm": "客观冷静",
                    "audio_status": "inaudible",
                },
                ensure_ascii=False,
            ),
            120,
        )

    monkeypatch.setattr(engine_ok, "_call_vlm_for_provider", _fake_call_vlm)
    monkeypatch.setattr(
        engine_ok,
        "_download_cover_image_safe",
        lambda *_a, **_kw: asyncio.sleep(0, result=None),
    )

    # Download skipped (transport=None) -> Tier-3.5 subtitles_danmaku_fallback builds VLM prompt
    digest_ok = await engine_ok.understand(anti_scam_media)
    assert digest_ok.is_pure_ad is False
    assert ad_calls["count"] == 1
    assert len(captured_prompts) == 1
    # GD2 cleared line survived intact (NOT falsely stripped by regex)!
    assert "评论区蓝链" in captured_prompts[0]
    # Caller's original VideoMedia.subtitles was not mutated
    assert type(anti_scam_media.subtitles) is list

    # 3) Tier-3 STT transcript subtle ad stripped semantically via GD2!
    stt_media = VideoMedia(
        platform="bilibili",
        media_id="BV1GD2STT003",
        title="咖啡手冲水温讲解",
        subtitles=[],
    )
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(_make_colored_jpeg((50, 90, 140)))
    stt_prompts: list[str] = []

    def _stt_gd2_handler(questions: dict[str, Any], state: Any, _r: Any) -> dict[str, Any]:
        if any(k.startswith("seg_") for k in questions):
            # Flag only the subtle mid-roll sponsor line
            out: dict[str, Any] = {}
            tr = str(state.get("transcript") or "")
            for ln in tr.splitlines():
                if ln.startswith("[seg_"):
                    idx = ln.split("]", 1)[0][5:]
                    out[f"seg_{idx}_is_ad"] = _HostBooleanAns(
                        probability=0.93 if "零糖气泡饮" in ln else 0.02
                    )
            return out
        return {}

    gd2_stt = _FakeDecisionProvider(
        "hajimi-gd2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
        handler=_stt_gd2_handler,
    )
    dc_stt = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="hajimi-gd2"),
        runtime_types=rtypes,
        mock_providers=[gd2_stt],
    )
    engine_stt = VideoUnderstandingEngine(
        types.SimpleNamespace(),
        WatchConfig(enable_ad_filter=True, use_stt_fallback=True),
        decision_client=dc_stt,
    )
    monkeypatch.setattr(
        engine_stt,
        "select_vision_providers",
        lambda **_kw: [("vlm-1", _FakeVlmProv())],
    )

    async def _fake_stt(*_a: Any, **_kw: Any) -> str:
        return (
            "[00:00] 手冲浅烘豆建议水温控制在九十二度\n"
            "[00:20] 顺便安利下我桌上这款零糖气泡饮真的很解腻快去试试吧\n"
            "[00:40] 闷蒸三十秒后再分两段注水即可"
        )

    async def _fake_vlm_stt(
        _pid: str, _prov: Any, *, prompt: str, **_kw: Any
    ) -> tuple[str, int]:
        stt_prompts.append(prompt)
        return (
            json.dumps(
                {
                    "summary": "手冲浅烘咖啡水温与注水技巧",
                    "visual_highlights": ["[帧1] 细口壶注水"],
                    "spoken_points": ["92度水温", "闷蒸30秒"],
                    "mood_and_bgm": "轻松",
                    "audio_status": "inaudible",
                },
                ensure_ascii=False,
            ),
            110,
        )

    monkeypatch.setattr(engine_stt, "_try_stt_transcribe", _fake_stt)
    monkeypatch.setattr(engine_stt, "_call_vlm_for_provider", _fake_vlm_stt)

    digest_stt = await engine_stt._try_tier3_keyframes_only(
        stt_media,
        frame_strs=[str(fake_frame)],
        audio_path=None,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
    )
    assert digest_stt is not None
    assert digest_stt.is_pure_ad is False
    assert len(gd2_stt.calls) == 1
    assert len(stt_prompts) == 1
    assert "零糖气泡饮" not in stt_prompts[0]
    assert "九十二度" in stt_prompts[0]
    assert "闷蒸三十秒" in stt_prompts[0]
