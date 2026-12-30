"""Unit tests for universal OpenAI-compat video wire selection, fallback, and caching."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.test_multimodal_routing_budget import _FakeOAIProvider
from tests.test_understand import _FakeContext, _make_bili_media
from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    OPENAI_VIDEO_WIRE_IMAGE_URL,
    OPENAI_VIDEO_WIRE_VIDEO_URL,
    VideoUnderstandingEngine,
    is_gemini_family_model,
    is_openai_compat_video_provider,
    is_openai_video_wire_error,
    is_unsupported_video_error,
    provider_supports_video,
    resolve_default_openai_video_wire,
)
from video_watch.models import WatchConfig

_FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 128


class _HttpStatusError(RuntimeError):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _ok_completion(summary: str = "视频理解成功", tokens: int = 128) -> Any:
    return types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(
                message=types.SimpleNamespace(
                    content=json.dumps(
                        {
                            "summary": summary,
                            "visual_highlights": ["[画面] 测试画面正常"],
                            "audio_status": "speech",
                        },
                        ensure_ascii=False,
                    )
                )
            )
        ],
        usage=types.SimpleNamespace(total_tokens=tokens),
    )


def _extract_media_part(kwargs: dict[str, Any]) -> dict[str, Any]:
    messages = kwargs["messages"]
    user_parts = messages[1]["content"]
    assert len(user_parts) == 2
    assert user_parts[0]["type"] == "text"
    return dict(user_parts[1])


def test_gemini_on_openai_compat_is_video_eligible_and_defaults_to_image_url() -> None:
    gemini_cases = [
        _FakeOAIProvider(
            "oai-relay/gemini-2.5-pro",
            model="gemini-2.5-pro",
            modalities=["text", "image", "tool_use"],
        ),
        _FakeOAIProvider(
            "openrouter/gemini",
            model="google/gemini-2.5-flash",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "proxy/gemini-prefixed",
            model="[fast]gemini-2.5-flash",
            modalities=None,
        ),
        _FakeOAIProvider(
            "oneapi/gemini-nodash",
            model="gemini2.5-pro",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "deepseek-relay/gemini",
            model="gemini-2.5-flash-preview",
            modalities=None,
        ),
    ]
    for prov in gemini_cases:
        assert provider_supports_video(prov) is True, f"blocked: {prov._pid}/{prov._model}"
        assert is_openai_compat_video_provider(prov) is True
        assert is_gemini_family_model(prov._model) is True
        assert resolve_default_openai_video_wire(prov) == OPENAI_VIDEO_WIRE_IMAGE_URL

    # AstrBot-style nested `provider_config["model_config"]["model"]` without `get_model()`
    nested_prov = types.SimpleNamespace(
        provider_config={
            "id": "newapi/gemini",
            "type": "openai_chat_completion",
            "model_config": {"model": "gemini-2.5-flash"},
            "modalities": ["text", "image"],
        },
        client=types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **_kw: None))
        ),
    )
    assert provider_supports_video(nested_prov) is True
    assert is_openai_compat_video_provider(nested_prov) is True
    assert resolve_default_openai_video_wire(nested_prov) == OPENAI_VIDEO_WIRE_IMAGE_URL


def test_non_gemini_openai_compat_models_keep_video_url_primary() -> None:
    non_gemini_cases = [
        _FakeOAIProvider("dashscope/qwen-vl", model="qwen-vl-max", modalities=["text", "image"]),
        _FakeOAIProvider(
            "dashscope/qwen25-vl",
            model="Qwen/Qwen2.5-VL-72B-Instruct",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "volcengine/doubao",
            model="doubao-1-5-vision-pro-32k",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "volcengine/doubao-seed",
            model="doubao-seed-1-6-250615",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider("zhipu/glm-4v", model="glm-4v-plus", modalities=["text", "image"]),
        _FakeOAIProvider("zhipu/glm-5v", model="glm-5v", modalities=None),
        _FakeOAIProvider(
            "vllm-local",
            model="OpenGVLab/InternVL2.5-8B",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "sglang-local",
            model="openbmb/MiniCPM-V-2_6",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider(
            "openrouter/qwen",
            model="qwen/qwen2.5-vl-72b-instruct",
            modalities=["text", "image"],
        ),
        # Provider ID mentioning `gemini` must NOT override an explicit non-Gemini model name
        _FakeOAIProvider(
            "my-gemini-relay",
            model="Qwen/Qwen3-VL-30B-A3B",
            modalities=["text", "image"],
        ),
        _FakeOAIProvider("openai/gpt-4o", model="gpt-4o", modalities=["text", "image"]),
    ]
    for prov in non_gemini_cases:
        assert provider_supports_video(prov) is True, f"blocked: {prov._pid}/{prov._model}"
        assert is_openai_compat_video_provider(prov) is True
        assert is_gemini_family_model(prov._model) is False
        assert resolve_default_openai_video_wire(prov) == OPENAI_VIDEO_WIRE_VIDEO_URL


@pytest.mark.asyncio
async def test_gemini_openai_relay_sends_image_url_by_default() -> None:
    seen_parts: list[dict[str, Any]] = []

    async def _create(**kwargs: Any) -> Any:
        seen_parts.append(_extract_media_part(kwargs))
        return _ok_completion("Gemini 中转 image_url 成功")

    prov = _FakeOAIProvider(
        "oai-relay/gemini-2.5-flash",
        model="gemini-2.5-flash",
        modalities=["text", "image", "tool_use"],
        create_fn=_create,
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
    text, tokens = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "请分析视频", max_output_tokens=2048
    )

    assert "image_url 成功" in text
    assert tokens == 128
    assert len(seen_parts) == 1
    assert seen_parts[0]["type"] == "image_url"
    assert seen_parts[0]["image_url"]["url"].startswith("data:video/mp4;base64,")


@pytest.mark.asyncio
async def test_qwen_and_doubao_openai_compat_send_video_url_by_default() -> None:
    for pid, model in (
        ("dashscope/qwen-vl", "Qwen/Qwen2.5-VL-72B-Instruct"),
        ("volcengine/doubao", "doubao-1-5-vision-pro-32k"),
        ("vllm/generic", "glm-4v-plus"),
    ):
        seen_parts: list[dict[str, Any]] = []

        async def _create(**kwargs: Any) -> Any:
            seen_parts.append(_extract_media_part(kwargs))
            return _ok_completion(f"ok:{pid}")

        prov = _FakeOAIProvider(pid, model=model, modalities=["text", "image"], create_fn=_create)
        engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
        text, _ = await engine._call_openai_compat_video(
            prov, _FAKE_MP4, "请分析视频", max_output_tokens=2048
        )

        assert f"ok:{pid}" in text
        assert len(seen_parts) == 1
        assert seen_parts[0]["type"] == "video_url"
        assert seen_parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,")


@pytest.mark.asyncio
async def test_gemini_on_openrouter_rejecting_image_url_retries_video_url_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    seen_wires: list[str] = []
    seen_timeouts: list[float] = []
    orig_wait_for = asyncio.wait_for

    async def _spy_wait_for(coro: Any, timeout: float | None = None) -> Any:
        seen_timeouts.append(float(timeout or 0.0))
        return await orig_wait_for(coro, timeout=timeout)

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _spy_wait_for)

    async def _openrouter_create(**kwargs: Any) -> Any:
        part = _extract_media_part(kwargs)
        wire = part["type"]
        seen_wires.append(wire)
        if wire == "image_url":
            now[0] += 3.5
            raise _HttpStatusError(
                "Error code: 422 - invalid image_url: unsupported mime type video/mp4",
                422,
            )
        assert part["video_url"]["url"].startswith("data:video/mp4;base64,")
        return _ok_completion("OpenRouter video_url 成功")

    prov = _FakeOAIProvider(
        "openrouter/gemini",
        model="google/gemini-2.5-flash",
        modalities=["text", "image"],
        create_fn=_openrouter_create,
    )
    engine = VideoUnderstandingEngine(
        _FakeContext([prov]),
        WatchConfig(llm_timeout_s=20.0),
        clock=lambda: now[0],
    )

    # First call: tries image_url -> 422 -> retries video_url with remaining timeout (20 - 3.5 = 16.5s)
    text1, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "看视频", max_output_tokens=2048, timeout_override_s=20.0
    )
    assert "OpenRouter video_url 成功" in text1
    assert seen_wires == ["image_url", "video_url"]
    assert seen_timeouts == [20.0, 16.5]

    # Second call: hits per-(provider, model) cache and sends video_url directly in 1 round-trip
    seen_wires.clear()
    seen_timeouts.clear()
    text2, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "再看一条", max_output_tokens=2048, timeout_override_s=20.0
    )
    assert "OpenRouter video_url 成功" in text2
    assert seen_wires == ["video_url"]
    assert seen_timeouts == [20.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection_exc",
    [
        _HttpStatusError(
            "Error code: 422 - unknown variant `video_url`, expected `text` or `image_url`",
            422,
        ),
        _HttpStatusError("Error code: 400 - invalid content type: video_url", 400),
        _HttpStatusError("Error code: 400 - empty media part in user message", 400),
    ],
)
async def test_custom_relay_rejecting_video_url_retries_image_url_and_caches(
    rejection_exc: Exception,
) -> None:
    seen_wires: list[str] = []

    async def _relay_create(**kwargs: Any) -> Any:
        part = _extract_media_part(kwargs)
        wire = part["type"]
        seen_wires.append(wire)
        if wire == "video_url":
            raise rejection_exc
        assert part["image_url"]["url"].startswith("data:video/mp4;base64,")
        return _ok_completion("自定义中转 image_url 成功")

    prov = _FakeOAIProvider(
        "custom-relay",
        model="vision-proxy-v2",
        modalities=["text", "image"],
        create_fn=_relay_create,
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())

    # 1st call: defaults to video_url -> rejected -> retries image_url -> caches image_url
    text1, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "看视频", max_output_tokens=2048
    )
    assert "image_url 成功" in text1
    assert seen_wires == ["video_url", "image_url"]

    # 2nd call: goes straight to image_url with 0 extra round-trips
    seen_wires.clear()
    text2, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "看第二条", max_output_tokens=2048
    )
    assert "image_url 成功" in text2
    assert seen_wires == ["image_url"]


@pytest.mark.asyncio
async def test_wire_cache_is_keyed_by_provider_and_model_and_bounded_lru() -> None:
    engine = VideoUnderstandingEngine(
        _FakeContext([]),
        WatchConfig(),
        openai_video_wire_cache_max_entries=2,
    )
    engine._set_cached_openai_video_wire("relay_a", "model-1", OPENAI_VIDEO_WIRE_IMAGE_URL)
    engine._set_cached_openai_video_wire("relay_a", "model-2", OPENAI_VIDEO_WIRE_VIDEO_URL)
    # Touch model-1 so model-2 becomes LRU
    assert engine._get_cached_openai_video_wire("relay_a", "model-1") == OPENAI_VIDEO_WIRE_IMAGE_URL
    engine._set_cached_openai_video_wire("relay_b", "model-1", OPENAI_VIDEO_WIRE_VIDEO_URL)

    assert len(engine._openai_video_wire_cache) == 2
    assert engine._get_cached_openai_video_wire("relay_a", "model-2") is None
    assert engine._get_cached_openai_video_wire("relay_a", "model-1") == OPENAI_VIDEO_WIRE_IMAGE_URL
    assert engine._get_cached_openai_video_wire("relay_b", "model-1") == OPENAI_VIDEO_WIRE_VIDEO_URL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "non_retryable_exc",
    [
        _HttpStatusError("Error code: 401 - Unauthorized: invalid api key", 401),
        _HttpStatusError("Error code: 402 - Payment required: insufficient quota", 402),
        _HttpStatusError("Error code: 403 - Forbidden: unsupported region", 403),
        _HttpStatusError("Error code: 404 - model not found", 404),
        _HttpStatusError("Error code: 413 - Payload too large: video/mp4", 413),
        _HttpStatusError("Error code: 429 - Too Many Requests", 429),
        _HttpStatusError("Error code: 502 - Bad Gateway", 502),
        _HttpStatusError("Error code: 400 - content_policy_violation", 400),
        _HttpStatusError("Error code: 422 - temperature must be between 0 and 2", 422),
        asyncio.TimeoutError(),
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectError("All connection attempts failed"),
    ],
)
async def test_auth_quota_ratelimit_timeout_and_non_wire_errors_never_retry(
    non_retryable_exc: Exception,
) -> None:
    assert is_openai_video_wire_error(non_retryable_exc) is False
    seen_wires: list[str] = []

    async def _fail_once(**kwargs: Any) -> Any:
        seen_wires.append(_extract_media_part(kwargs)["type"])
        raise non_retryable_exc

    prov = _FakeOAIProvider(
        "oai-relay/gemini",
        model="gemini-2.5-flash",
        modalities=["text", "image"],
        create_fn=_fail_once,
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())

    with pytest.raises(type(non_retryable_exc)):
        await engine._call_openai_compat_video(
            prov, _FAKE_MP4, "看视频", max_output_tokens=2048
        )

    assert seen_wires == ["image_url"]
    assert len(engine._openai_video_wire_cache) == 0


@pytest.mark.asyncio
async def test_no_wire_retry_when_timeout_budget_exhausted() -> None:
    now = [50.0]
    seen_wires: list[str] = []

    async def _slow_422(**kwargs: Any) -> Any:
        seen_wires.append(_extract_media_part(kwargs)["type"])
        now[0] += 10.0  # exhausts full 10.0s timeout budget
        raise _HttpStatusError("Error code: 422 - unknown variant `video_url`", 422)

    prov = _FakeOAIProvider(
        "slow-relay",
        model="qwen-vl-max",
        modalities=["text", "image"],
        create_fn=_slow_422,
    )
    engine = VideoUnderstandingEngine(
        _FakeContext([prov]),
        WatchConfig(llm_timeout_s=10.0),
        clock=lambda: now[0],
    )

    with pytest.raises(asyncio.TimeoutError) as exc_info:
        await engine._call_openai_compat_video(
            prov, _FAKE_MP4, "看视频", max_output_tokens=2048, timeout_override_s=10.0
        )

    assert isinstance(exc_info.value.__cause__, _HttpStatusError)
    assert is_unsupported_video_error(exc_info.value) is False
    engine._handle_tier1_provider_error("slow-relay", exc_info.value)
    assert engine._is_provider_video_unsupported("slow-relay") is False
    assert seen_wires == ["video_url"]


@pytest.mark.asyncio
async def test_both_wires_failing_caches_unsupported_and_cascades_to_tier2_tier3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "both_fail.mp4"
    fake_mp4.write_bytes(_FAKE_MP4)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32 + b"\xff\xd9")

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def _fake_keyframes(*_a: Any, **_kw: Any) -> list[Path]:
        return [fake_frame]

    async def _fake_audio(*_a: Any, **_kw: Any) -> Path:
        audio_p = tmp_path / "audio.mp3"
        audio_p.write_bytes(b"ID3" + b"\x00" * 32)
        return audio_p

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
    monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio)

    seen_tier1_wires: list[str] = []

    async def _reject_both_wires(**kwargs: Any) -> Any:
        wire = _extract_media_part(kwargs)["type"]
        seen_tier1_wires.append(wire)
        if wire == "video_url":
            raise _HttpStatusError("Error code: 422 - unknown variant `video_url`", 422)
        raise _HttpStatusError(
            "Error code: 400 - invalid image_url: unsupported mime type video/mp4",
            400,
        )

    assert is_unsupported_video_error(
        _HttpStatusError("Error code: 400 - invalid image_url: unsupported mime type video/mp4", 400)
    ) is True

    tier2_calls: list[dict[str, Any]] = []

    async def _tier2_or_3_llm(**kwargs: Any) -> Any:
        tier2_calls.append(kwargs)
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "降级关键帧理解成功",
                    "visual_highlights": ["[帧1] 降级画面清晰"],
                    "audio_status": "speech",
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=90),
        )

    prov = _FakeOAIProvider(
        "oai_img_only",
        model="gpt-4o",
        modalities=["text", "image", "audio"],
        create_fn=_reject_both_wires,
    )
    ctx = _FakeContext([prov], llm_fn=_tier2_or_3_llm)
    engine = VideoUnderstandingEngine(ctx, WatchConfig(provider_id="oai_img_only"))

    # First video: Tier 1 tries video_url -> retries image_url -> both fail ->
    # caches provider as video-unsupported -> cleanly cascades to Tier 2 keyframes+audio!
    d1 = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)
    assert seen_tier1_wires == ["video_url", "image_url"]
    assert engine._is_provider_video_unsupported("oai_img_only") is True
    assert engine._get_cached_openai_video_wire("oai_img_only", "gpt-4o") is None
    assert d1.mode_used == "keyframes_audio"
    assert "降级关键帧理解成功" in d1.summary
    assert len(tier2_calls) == 1

    # Second video: Tier 1 skips oai_img_only immediately (0 Tier 1 wire probes) and goes straight to Tier 2!
    seen_tier1_wires.clear()
    d2 = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)
    assert seen_tier1_wires == []
    assert d2.mode_used == "keyframes_audio"
    assert len(tier2_calls) == 2


@pytest.mark.asyncio
async def test_vision_refusal_does_not_poison_wire_cache() -> None:
    async def _refuse_create(**_kwargs: Any) -> Any:
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(content="抱歉，我无法查看视频内容。")
                )
            ],
            usage=types.SimpleNamespace(total_tokens=30),
        )

    prov = _FakeOAIProvider(
        "oai/refusal",
        model="gpt-4o",
        modalities=["text", "image"],
        create_fn=_refuse_create,
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
    text, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "看视频", max_output_tokens=2048
    )
    assert "无法查看视频" in text
    assert engine._get_cached_openai_video_wire("oai/refusal", "gpt-4o") is None


@pytest.mark.asyncio
async def test_stale_cached_wire_updates_on_relay_switch_and_cancelled_error_never_retries() -> None:
    seen_wires: list[str] = []

    async def _switch_create(**kwargs: Any) -> Any:
        wire = _extract_media_part(kwargs)["type"]
        seen_wires.append(wire)
        if wire == "image_url":
            raise _HttpStatusError("Error code: 400 - unsupported mime type in image_url", 400)
        return _ok_completion("切换为 video_url 成功")

    prov = _FakeOAIProvider(
        "relay/switching",
        model="gemini-2.5-flash",
        modalities=["text", "image"],
        create_fn=_switch_create,
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
    # Pre-seed stale cache entry
    engine._set_cached_openai_video_wire("relay/switching", "gemini-2.5-flash", OPENAI_VIDEO_WIRE_IMAGE_URL)

    text, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4, "看视频", max_output_tokens=2048
    )
    assert "video_url 成功" in text
    assert seen_wires == ["image_url", "video_url"]
    assert engine._get_cached_openai_video_wire("relay/switching", "gemini-2.5-flash") == OPENAI_VIDEO_WIRE_VIDEO_URL

    # CancelledError must propagate immediately with 0 wire retries
    cancel_calls = 0

    async def _cancel_create(**_kwargs: Any) -> Any:
        nonlocal cancel_calls
        cancel_calls += 1
        raise asyncio.CancelledError()

    cancel_prov = _FakeOAIProvider(
        "relay/cancel",
        model="gemini-2.5-pro",
        modalities=["text", "image"],
        create_fn=_cancel_create,
    )
    with pytest.raises(asyncio.CancelledError):
        await engine._call_openai_compat_video(
            cancel_prov, _FAKE_MP4, "看视频", max_output_tokens=2048
        )
    assert cancel_calls == 1
