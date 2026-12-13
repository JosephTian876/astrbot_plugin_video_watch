"""Regression tests for opt-in thinking_mode ('inherit' default) and thinking-safe output ceilings."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import pytest

from main import build_watch_config
from video_watch.media.understand import (
    DEFAULT_THINKING_OUTPUT_FALLBACK_CAP,
    VideoUnderstandingEngine,
    _call_with_optional_low_reasoning,
    _clamp_gemini_thinking_for_digest,
    _resolve_thinking_safe_max_output_tokens,
    refine_digest_taste_with_llm,
)
from video_watch.models import VideoDigest, VideoMedia, WatchConfig


ROOT = Path(__file__).resolve().parents[1]


def test_schema_and_config_default_thinking_mode_to_inherit(tmp_path: Path) -> None:
    schema = json.loads((ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
    tm = schema["understanding"]["items"]["thinking_mode"]
    assert tm["default"] == "inherit"
    assert tm["options"] == ["inherit", "low", "off"]
    assert len(tm["labels"]) == 3

    cfg_default = WatchConfig.from_mapping({})
    assert cfg_default.thinking_mode == "inherit"

    cfg_low = WatchConfig.from_mapping({"understanding": {"thinking_mode": "low"}})
    assert cfg_low.thinking_mode == "low"

    cfg_off = WatchConfig.from_mapping({"understanding": {"thinking_mode": "off"}})
    assert cfg_off.thinking_mode == "off"

    cfg_invalid = WatchConfig.from_mapping({"understanding": {"thinking_mode": "turbo"}})
    assert cfg_invalid.thinking_mode == "inherit"

    built = build_watch_config({"understanding": {"thinking_mode": "low", "max_output_tokens": 12000}}, data_dir=tmp_path)
    assert built.thinking_mode == "low"
    assert built.max_output_tokens == 12000

    built_default = build_watch_config({}, data_dir=tmp_path)
    assert built_default.thinking_mode == "inherit"


def test_clamp_gemini_thinking_respects_inherit_low_and_off() -> None:
    # 1. Under inherit: HIGH thinking_level and large thinking_budget remain untouched
    cfg_inherit_level = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level="HIGH", thinking_budget=None)
    )
    _clamp_gemini_thinking_for_digest(cfg_inherit_level, thinking_mode="inherit")
    assert cfg_inherit_level.thinking_config.thinking_level == "HIGH"

    cfg_inherit_budget = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level=None, thinking_budget=16384)
    )
    _clamp_gemini_thinking_for_digest(cfg_inherit_budget, thinking_mode="inherit")
    assert cfg_inherit_budget.thinking_config.thinking_budget == 16384

    # 2. Under opt-in low: lowers HIGH -> LOW and caps budget -> 1024
    cfg_low = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level="HIGH", thinking_budget=None)
    )
    _clamp_gemini_thinking_for_digest(cfg_low, thinking_mode="low")
    lvl_str = str(
        getattr(cfg_low.thinking_config.thinking_level, "value", cfg_low.thinking_config.thinking_level)
    ).upper()
    assert lvl_str == "LOW"

    # 3. Under opt-in off: sets budget -> 0 or level -> MINIMAL/LOW
    cfg_off_budget = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level=None, thinking_budget=8192)
    )
    _clamp_gemini_thinking_for_digest(cfg_off_budget, thinking_mode="off")
    assert cfg_off_budget.thinking_config.thinking_budget == 0


def test_optional_reasoning_helper_is_noop_under_inherit_and_opt_in_for_low_and_off() -> None:
    seen: list[dict[str, Any]] = []

    async def _fake_llm(*, prompt: str, reasoning_effort: str | None = None, **extra: Any) -> str:
        seen.append({"prompt": prompt, "reasoning_effort": reasoning_effort, "extra": extra})
        return '{"persona_affinity": "like", "self_score": 8.2, "taste_reason": "节奏舒服"}'

    # Default inherit: does NOT inject reasoning_effort
    asyncio.run(
        _call_with_optional_low_reasoning(_fake_llm, timeout_s=5.0, prompt="p1")
    )
    assert seen[-1]["reasoning_effort"] is None

    # Explicit low: passes reasoning_effort="low"
    asyncio.run(
        _call_with_optional_low_reasoning(
            _fake_llm, timeout_s=5.0, thinking_mode="low", prompt="p2"
        )
    )
    assert seen[-1]["reasoning_effort"] == "low"

    # Explicit off: passes reasoning_effort="none"
    asyncio.run(
        _call_with_optional_low_reasoning(
            _fake_llm, timeout_s=5.0, thinking_mode="off", prompt="p3"
        )
    )
    assert seen[-1]["reasoning_effort"] == "none"


def test_refine_digest_taste_inherits_thinking_by_default_and_passes_low_when_opted_in() -> None:
    digest = VideoDigest(
        platform="bilibili",
        media_id="BV1test123456",
        media_key="bilibili:BV1test123456",
        media_type="video",
        title_or_desc="测试视频",
        author_name="UP",
        share_url="https://www.bilibili.com/video/BV1test123456",
        duration_s=30.0,
        summary="一个手冲咖啡教学视频",
        visual_highlights=[],
        spoken_points=[],
        mood_and_bgm="轻松",
        notable_comments=[],
        tags=["咖啡"],
        confidence="high",
        mode_used="keyframes_only",
        analysis_depth="standard",
        provider_id="vlm_1",
        tokens_est=100,
        cacheable=True,
    )
    recorded: list[dict[str, Any]] = []

    class _Ctx:
        async def llm_generate(
            self,
            *,
            chat_provider_id: str,
            prompt: str,
            system_prompt: str,
            reasoning_effort: str | None = None,
        ) -> Any:
            recorded.append({"pid": chat_provider_id, "reasoning_effort": reasoning_effort})
            return types.SimpleNamespace(
                completion_text='{"persona_affinity": "love", "self_score": 9.1, "taste_reason": "好喜欢"}'
            )

    asyncio.run(
        refine_digest_taste_with_llm(
            digest,
            persona_taste_profile="喜欢手冲咖啡",
            provider_id="taste_llm",
            context=_Ctx(),
        )
    )
    assert recorded[-1]["reasoning_effort"] is None

    asyncio.run(
        refine_digest_taste_with_llm(
            digest,
            persona_taste_profile="喜欢手冲咖啡",
            provider_id="taste_llm",
            context=_Ctx(),
            thinking_mode="low",
        )
    )
    assert recorded[-1]["reasoning_effort"] == "low"


def test_thinking_safe_output_ceiling_respects_provider_limit_and_user_override() -> None:
    # 1. Thinking model with declared provider maximum_output_tokens -> respects provider limit
    prov_with_limit = types.SimpleNamespace(
        model="gemini-4-neon",
        maximum_output_tokens=65536,
        provider_config={"model": "gemini-4-neon"},
    )
    assert (
        _resolve_thinking_safe_max_output_tokens(
            4096,
            provider=prov_with_limit,
            thinking_mode="inherit",
            config_max_output_tokens=4096,
        )
        == 65536
    )

    # 2. Thinking model without provider limit -> lifts to >= 16384 (or budget + headroom)
    prov_no_limit = types.SimpleNamespace(
        model="gemini-2.5-pro",
        provider_config={
            "model": "gemini-2.5-pro",
            "gm_thinking_config": {"thinking_budget": 24576},
        },
    )
    assert (
        _resolve_thinking_safe_max_output_tokens(
            2560,
            provider=prov_no_limit,
            thinking_mode="inherit",
            config_max_output_tokens=4096,
        )
        >= 24576 + 2560
    )

    prov_plain_thinking = types.SimpleNamespace(
        model="qwen3-vl-32b",
        provider_config={"model": "qwen3-vl-32b"},
    )
    assert (
        _resolve_thinking_safe_max_output_tokens(
            4096,
            provider=prov_plain_thinking,
            thinking_mode="inherit",
            config_max_output_tokens=4096,
        )
        == DEFAULT_THINKING_OUTPUT_FALLBACK_CAP
    )

    # 3. allow_omit=True omits artificial low cap when provider limit is missing
    assert (
        _resolve_thinking_safe_max_output_tokens(
            4096,
            provider=prov_plain_thinking,
            thinking_mode="inherit",
            config_max_output_tokens=4096,
            allow_omit=True,
        )
        is None
    )

    # 4. Explicit user override raised above 4096 is honored (not clamped to 4096!)
    assert (
        _resolve_thinking_safe_max_output_tokens(
            4096,
            provider=prov_with_limit,
            thinking_mode="inherit",
            config_max_output_tokens=12288,
        )
        == 12288
    )

    # 5. Non-thinking model OR disable-able thinking model under thinking_mode='off' keeps exact base
    non_thinking = types.SimpleNamespace(model="gpt-4o-mini", provider_config={"model": "gpt-4o-mini"})
    assert (
        _resolve_thinking_safe_max_output_tokens(
            2560,
            provider=non_thinking,
            thinking_mode="inherit",
            config_max_output_tokens=4096,
        )
        == 2560
    )
    assert (
        _resolve_thinking_safe_max_output_tokens(
            2560,
            provider=prov_plain_thinking,
            thinking_mode="off",
            config_max_output_tokens=4096,
        )
        == 2560
    )


def test_inspect_segment_does_not_hard_clamp_user_max_output_tokens_to_4096(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    seen_max_tokens: list[int] = []

    async def _fake_extract_segment(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
        return dst

    monkeypatch.setattr(
        "video_watch.media.understand.extract_segment_for_inspection",
        _fake_extract_segment,
    )

    eng = VideoUnderstandingEngine(
        context=None,
        config=WatchConfig(max_output_tokens=12000, thinking_mode="inherit"),
    )

    fake_prov = types.SimpleNamespace(model="gpt-4o", provider_config={"model": "gpt-4o"})
    monkeypatch.setattr(
        eng,
        "select_native_video_providers",
        lambda: [("p1", fake_prov, "native_video_openai")],
    )

    async def _fake_oai_video(provider: Any, mp4_bytes: bytes, prompt: str, *, max_output_tokens: int, **kw: Any):
        seen_max_tokens.append(max_output_tokens)
        return ('{"finding": "confirmed", "evidence": "ok", "moments": []}', 100)

    monkeypatch.setattr(eng, "_call_openai_compat_video", _fake_oai_video)

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1test123456",
        media_type="video",
        title="t",
        duration_ms=30_000,
    )
    res = asyncio.run(
        eng.inspect_video_segment(
            vid,
            media,
            start_s=0.0,
            end_s=10.0,
            question="画面里有什么？",
        )
    )
    assert seen_max_tokens == [12000]
    assert res["provider_id"] == "p1"
    assert res["evidence"] == "ok"
