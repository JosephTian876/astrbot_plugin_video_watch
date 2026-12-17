"""Tests for multimodal capability filtering, Tier-1 budget/timeout caps, and negative caching."""

from __future__ import annotations

import asyncio
import json
import time
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.test_understand import (
    _FakeContext,
    _FakeGeminiProvider,
    _FakeGeminiResult,
    _install_fake_google_genai,
    _make_bili_media,
)
from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    is_known_text_only_model,
    is_openai_compat_video_provider,
    is_transient_connection_error,
    is_unsupported_video_error,
    provider_supports_image,
    provider_supports_video,
)
from video_watch.models import WatchConfig


class _FakeOAIProvider:
    def __init__(
        self,
        pid: str,
        *,
        model: str,
        modalities: Any = None,
        create_fn: Any = None,
        ptype: str = "openai_chat_completion",
        extra_cfg: dict[str, Any] | None = None,
    ) -> None:
        self._pid = pid
        self._model = model
        self._ptype = ptype
        cfg: dict[str, Any] = {"id": pid, "type": ptype, "model": model}
        if modalities is not None:
            cfg["modalities"] = modalities
        if extra_cfg:
            cfg.update(extra_cfg)
        self.provider_config = cfg
        self.calls = 0

        async def _default_create(**kwargs: Any) -> Any:
            self.calls += 1
            if callable(create_fn):
                return await create_fn(**kwargs)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps(
                                {
                                    "summary": f"ok:{pid}",
                                    "visual_highlights": ["[画面] 测试画面"],
                                },
                                ensure_ascii=False,
                            )
                        )
                    )
                ],
                usage=types.SimpleNamespace(total_tokens=120),
            )

        self.client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_default_create))
        )

    def meta(self) -> Any:
        return types.SimpleNamespace(id=self._pid, type=self._ptype)

    def get_model(self) -> str:
        return self._model


def test_text_only_models_never_selected_for_video_url_or_vision() -> None:
    deepseek_undeclared = _FakeOAIProvider(
        "deepseek/deepseek-flash", model="deepseek-flash", modalities=None
    )
    deepseek_text_only = _FakeOAIProvider(
        "deepseek/deepseek-chat", model="deepseek-chat", modalities=["text", "tool_use"]
    )
    # Even if misconfigured with ["text", "image"], deepseek-flash must NOT get video_url!
    deepseek_misconfigured = _FakeOAIProvider(
        "deepseek/deepseek-flash-copy",
        model="deepseek-flash",
        modalities=["text", "image"],
    )
    qwen_plus = _FakeOAIProvider("qwen/qwen-plus", model="qwen-plus", modalities=None)
    glm_flash = _FakeOAIProvider("zhipu/glm-4-flash", model="glm-4-flash", modalities=None)
    explicit_video_off = _FakeOAIProvider(
        "oai/img-only",
        model="gpt-4o",
        modalities=["text", "image"],
        extra_cfg={"supports_video": False},
    )

    # Multimodal models that MUST stay eligible
    deepseek_vl2 = _FakeOAIProvider(
        "deepseek/deepseek-vl2", model="deepseek-vl2", modalities=["text", "image"]
    )
    qwen_vl = _FakeOAIProvider(
        "siliconflow/qwen3-vl-30b-a3b",
        model="Qwen/Qwen3-VL-30B-A3B",
        modalities=["text", "image"],
    )
    gpt4o = _FakeOAIProvider("openai/gpt-4o", model="gpt-4o", modalities=["text", "image"])

    for p in (deepseek_undeclared, deepseek_text_only, deepseek_misconfigured, qwen_plus, glm_flash):
        assert is_known_text_only_model(p) is True
        assert provider_supports_video(p) is False
        assert is_openai_compat_video_provider(p) is False

    assert provider_supports_image(deepseek_undeclared) is False
    assert provider_supports_image(deepseek_text_only) is False
    assert provider_supports_video(explicit_video_off) is False
    assert provider_supports_image(explicit_video_off) is True

    for p in (deepseek_vl2, qwen_vl, gpt4o):
        assert is_known_text_only_model(p) is False
        assert provider_supports_image(p) is True
        assert provider_supports_video(p) is True
        assert is_openai_compat_video_provider(p) is True


@pytest.mark.asyncio
async def test_direct_call_openai_compat_video_blocks_deepseek_before_network() -> None:
    deepseek = _FakeOAIProvider(
        "deepseek/deepseek-flash", model="deepseek-flash", modalities=None
    )
    engine = VideoUnderstandingEngine(_FakeContext([deepseek]), WatchConfig())
    with pytest.raises(ValueError, match="video_url"):
        await engine._call_openai_compat_video(
            deepseek,
            b"\x00\x00\x00\x18ftypmp42",
            "请分析视频",
            max_output_tokens=2048,
        )
    assert deepseek.calls == 0

    with pytest.raises(ValueError, match="image modality"):
        await engine._call_vlm_for_provider(
            "deepseek/deepseek-flash",
            deepseek,
            prompt="看图",
            image_urls=["https://example.invalid/a.jpg"],
        )


@pytest.mark.asyncio
async def test_tier1_budget_caps_cascade_under_45s_and_per_attempt_under_20s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "budget_cap.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    now = [100.0]
    observed_timeouts: list[tuple[str, float]] = []
    invoked: list[str] = []

    async def _fake_wait_for(coro: Any, timeout: float | None = None) -> Any:
        # Advance deterministic fake clock by the requested timeout and simulate TimeoutError
        eff = float(timeout or 0.0)
        observed_timeouts.append((invoked[-1] if invoked else "?", eff))
        now[0] += eff
        try:
            coro.close()
        except Exception:
            pass
        raise asyncio.TimeoutError()

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _fake_wait_for)

    def _make_gem(pid: str) -> _FakeGeminiProvider:
        async def _gen(**_kw: Any) -> Any:
            invoked.append(pid)
            return _FakeGeminiResult([("{}", False)])

        return _FakeGeminiProvider(pid, _gen)

    def _make_oai(pid: str, model: str = "Qwen/Qwen3-VL-30B-A3B") -> _FakeOAIProvider:
        async def _create(**_kw: Any) -> Any:
            invoked.append(pid)
            return None

        return _FakeOAIProvider(pid, model=model, modalities=["text", "image"], create_fn=_create)

    # 5-provider production-like pool including pure-text deepseek/deepseek-flash
    provs = [
        _make_gem("gem_1"),
        _make_gem("gem_2"),
        _make_oai("oai_vl_1"),
        _make_oai("oai_vl_2"),
        _make_oai("deepseek/deepseek-flash", model="deepseek-flash"),
    ]
    cfg = WatchConfig(
        provider_id="gem_1",
        fallback_provider_ids=["gem_2", "oai_vl_1", "oai_vl_2"],
        llm_timeout_s=60.0,
    )
    engine = VideoUnderstandingEngine(
        _FakeContext(provs),
        cfg,
        clock=lambda: now[0],
        tier1_attempt_timeout_s=20.0,
        tier1_total_budget_s=45.0,
    )

    routes = engine.select_native_video_providers()
    assert "deepseek/deepseek-flash" not in [r[0] for r in routes]

    started = now[0]
    res = await engine._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    elapsed = now[0] - started
    assert res is None
    assert "deepseek/deepseek-flash" not in invoked
    # Every single Tier 1 attempt <= 20s and total cascade <= 45s (never 144.4s!)
    assert observed_timeouts
    assert all(t <= 20.0 for _pid, t in observed_timeouts)
    assert elapsed <= 45.0
    # 4th route MUST have been skipped because 20 + 20 + 5 = 45s exhausted budget!
    assert len(observed_timeouts) == 3
    assert [t for _, t in observed_timeouts] == [20.0, 20.0, 5.0]


@pytest.mark.asyncio
async def test_negative_cache_skips_422_and_connect_error_nodes_and_recovers_after_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "neg.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    now = [1000.0]
    calls: list[str] = []

    class _Err422(RuntimeError):
        status_code = 422

    async def _gem_connect_fail(**_kw: Any) -> Any:
        calls.append("gem_dead_net")
        raise httpx.ConnectError("All connection attempts failed")

    async def _oai_422(**_kw: Any) -> Any:
        calls.append("oai_no_video")
        raise _Err422("Error code: 422 - unknown variant `video_url`, expected `text` or `image_url`")

    async def _oai_ok(**_kw: Any) -> Any:
        calls.append("oai_healthy")
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {"summary": "健康节点解析成功", "visual_highlights": ["[画面] 正常"]},
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(total_tokens=99),
        )

    assert is_unsupported_video_error(_Err422("unknown variant video_url")) is True
    assert is_transient_connection_error(httpx.ConnectError("All connection attempts failed")) is True

    p_gem = _FakeGeminiProvider("gem_dead_net", _gem_connect_fail)
    p_422 = _FakeOAIProvider("oai_no_video", model="gpt-4o", modalities=["text", "image"], create_fn=_oai_422)
    p_ok = _FakeOAIProvider("oai_healthy", model="gpt-4o", modalities=["text", "image"], create_fn=_oai_ok)

    cfg = WatchConfig(
        provider_id="gem_dead_net",
        fallback_provider_ids=["oai_no_video", "oai_healthy"],
    )
    engine = VideoUnderstandingEngine(
        _FakeContext([p_gem, p_422, p_ok]),
        cfg,
        clock=lambda: now[0],
        transient_cooldown_ttl_s=180.0,
        video_unsupported_ttl_s=1800.0,
    )

    # First video: tries gem_dead_net (ConnectError -> cooldown), oai_no_video (422 -> video_unsupported), oai_healthy (OK!)
    d1 = await engine._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert d1 is not None and d1.provider_id == "oai_healthy"
    assert calls == ["gem_dead_net", "oai_no_video", "oai_healthy"]

    # Second video 10s later: skips BOTH gem_dead_net and oai_no_video in 0ms!
    now[0] += 10.0
    calls.clear()
    d2 = await engine._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert d2 is not None and d2.provider_id == "oai_healthy"
    assert calls == ["oai_healthy"]

    # Meanwhile oai_no_video is STILL available for Tier 3 image-only vision!
    vision_ids = [pid for pid, _ in engine.select_vision_providers(require_audio=False)]
    assert "oai_no_video" in vision_ids
    assert "gem_dead_net" not in vision_ids

    # After 180s transient cooldown expires, gem_dead_net is retried; oai_no_video still cached for 1800s!
    now[0] += 200.0
    route_ids = [r[0] for r in engine.select_native_video_providers()]
    assert "gem_dead_net" in route_ids
    assert "oai_no_video" not in route_ids


def test_select_native_video_providers_prioritizes_gemini_under_single_auto_cap() -> None:
    # Even when 4 OpenAI-compat VLM providers precede Gemini in get_all_providers(),
    # Gemini is discovered first and total auto-routes stay capped at 3 (not 3 + 3 = 6!).
    provs = [
        _FakeOAIProvider("oai_1", model="gpt-4o", modalities=["text", "image"]),
        _FakeOAIProvider("oai_2", model="gpt-4o", modalities=["text", "image"]),
        _FakeOAIProvider("oai_3", model="gpt-4o", modalities=["text", "image"]),
        _FakeOAIProvider("oai_4", model="gpt-4o", modalities=["text", "image"]),
        _FakeOAIProvider("deepseek/deepseek-flash", model="deepseek-flash", modalities=None),
        _FakeGeminiProvider("gem_late", lambda **_kw: None),
    ]
    engine = VideoUnderstandingEngine(_FakeContext(provs), WatchConfig())
    routes = engine.select_native_video_providers()
    assert len(routes) == 3
    assert routes[0][0] == "gem_late"
    assert routes[0][2] == "native_video_gemini"
    assert "deepseek/deepseek-flash" not in [r[0] for r in routes]


def test_consecutive_timeouts_trigger_short_cooldown_and_success_resets() -> None:
    now = [500.0]
    p1 = _FakeOAIProvider("oai_flaky", model="gpt-4o", modalities=["text", "image"])
    p2 = _FakeOAIProvider("oai_backup", model="gpt-4o", modalities=["text", "image"])
    cfg = WatchConfig(provider_id="oai_flaky", fallback_provider_ids=["oai_backup"])
    engine = VideoUnderstandingEngine(
        _FakeContext([p1, p2]),
        cfg,
        clock=lambda: now[0],
        transient_cooldown_ttl_s=120.0,
        transient_failure_threshold=2,
    )

    # Single timeout does NOT immediately ban p1 (preserves single-glitch Tier-2/3 retry)
    engine._handle_tier1_provider_error("oai_flaky", asyncio.TimeoutError())
    assert "oai_flaky" in [r[0] for r in engine.select_native_video_providers()]

    # Second consecutive timeout triggers short transient cooldown -> skipped immediately
    engine._handle_tier1_provider_error("oai_flaky", asyncio.TimeoutError())
    assert [r[0] for r in engine.select_native_video_providers()] == ["oai_backup"]

    # After cooldown expires, p1 returns; a success resets failure counter so 1 future timeout won't immediately ban
    now[0] += 125.0
    assert "oai_flaky" in [r[0] for r in engine.select_native_video_providers()]
    engine._record_provider_success("oai_flaky")
    engine._handle_tier1_provider_error("oai_flaky", asyncio.TimeoutError())
    assert "oai_flaky" in [r[0] for r in engine.select_native_video_providers()]


def test_gemini_native_allows_standard_astrbot_modalities_without_video_key() -> None:
    """AstrBot schema has no 'video' modality; standard ['text','image','tool_use'] Gemini must pass."""
    gem_standard = _FakeGeminiProvider("gem_std", lambda **_kw: None)
    gem_standard.provider_config = {
        "id": "gem_std",
        "type": "googlegenai_chat_completion",
        "model": "gemini-2.5-flash",
        "modalities": ["text", "image", "tool_use"],
    }
    gem_text_only = _FakeGeminiProvider("gem_txt", lambda **_kw: None)
    gem_text_only.provider_config = {
        "id": "gem_txt",
        "type": "googlegenai_chat_completion",
        "model": "gemini-2.5-flash",
        "modalities": ["text", "tool_use"],
    }
    gem_unset = _FakeGeminiProvider("gem_unset", lambda **_kw: None)

    assert understand_mod.is_gemini_native_provider(gem_standard) is True
    assert understand_mod.is_gemini_native_provider(gem_unset) is True
    assert understand_mod.is_gemini_native_provider(gem_text_only) is False

    engine = VideoUnderstandingEngine(_FakeContext([gem_text_only, gem_standard]), WatchConfig())
    route_ids = [pid for pid, _, _ in engine.select_native_video_providers()]
    assert route_ids == ["gem_std"]


def test_multimodal_nextgen_models_and_custom_provider_id_not_falsely_blocked() -> None:
    """kimi-k2.5 / qwen3.5-plus / claude-sonnet-4 / custom relay provider_id must not be misclassified."""
    allowed_cases = [
        _FakeOAIProvider("moonshot/kimi-k2.5", model="kimi-k2.5", modalities=None),
        _FakeOAIProvider("moonshot/kimi-k2.5-img", model="kimi-k2.5", modalities=["text", "image"]),
        _FakeOAIProvider("dashscope/qwen3.5-plus", model="qwen3.5-plus", modalities=None),
        _FakeOAIProvider("dashscope/qwen3.6-plus", model="qwen3.6-plus", modalities=["text", "image"]),
        _FakeOAIProvider("deepseek-relay-proxy", model="claude-sonnet-4", modalities=["text", "image"]),
        _FakeOAIProvider("deepseek-relay-proxy", model="claude-opus-4-6", modalities=None),
        _FakeOAIProvider("qwen-plus-relay", model="glm-5v", modalities=None),
        _FakeOAIProvider("deepseek-relay", model="grok-4", modalities=["text", "image"]),
        _FakeOAIProvider("deepseek-relay", model="custom-multimodal-x", modalities=["text", "image"]),
        _FakeOAIProvider("deepseek-relay-nomodel", model="", modalities=["text", "image"]),
    ]
    for p in allowed_cases:
        assert provider_supports_image(p) is True, f"image blocked for {p._pid}/{p._model}"
        assert provider_supports_video(p) is True, f"video blocked for {p._pid}/{p._model}"
        assert is_openai_compat_video_provider(p) is True, f"oai video blocked for {p._pid}/{p._model}"

    # Legacy pure-text models (kimi-k2 without .5, qwen-plus, qwen2.5-coder) remain blocked
    for p in (
        _FakeOAIProvider("moonshot/kimi-k2", model="kimi-k2", modalities=None),
        _FakeOAIProvider("moonshot/kimi-k2-0711", model="kimi-k2-0711-preview", modalities=None),
        _FakeOAIProvider("dashscope/qwen2.5-coder", model="qwen2.5-coder", modalities=None),
    ):
        assert is_known_text_only_model(p) is True
        assert provider_supports_video(p) is False


@pytest.mark.asyncio
async def test_gemini_prepare_query_config_omits_temperature_from_conversation_id_and_single_route_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never pass 0.4 as 6th arg `conversation_id`; single Tier-1 route gets full 45s budget."""
    _install_fake_google_genai(monkeypatch)
    seen_prep_calls: list[tuple[dict[str, Any], Any]] = []

    class _PrepGeminiProvider(_FakeGeminiProvider):
        async def _prepare_query_config(
            self,
            payloads: dict[str, Any],
            tools: Any = None,
            tool_choice: str = "auto",
            system_instruction: str | None = None,
            modalities: list[str] | None = None,
            conversation_id: str | None = None,
        ) -> Any:
            seen_prep_calls.append((dict(payloads), conversation_id))
            return types.SimpleNamespace(
                system_instruction=system_instruction,
                max_output_tokens=payloads.get("max_tokens"),
                temperature=payloads.get("temperature"),
                response_modalities=modalities,
                thinking_config=None,
            )

    async def _gen(**_kw: Any) -> Any:
        return _FakeGeminiResult(
            [(json.dumps({"summary": "ok", "visual_highlights": ["[画面] 正常"]}, ensure_ascii=False), False)]
        )

    prov = _PrepGeminiProvider("gem_prep", _gen)
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig(provider_id="gem_prep"))

    # 1. Native video call
    await engine._call_gemini_native_video(
        prov, b"\x00\x00\x00\x18ftypmp42", "看视频", max_output_tokens=1024
    )
    # 2. Native multimodal (images) call
    img_path = tmp_path / "f1.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xd9")
    await engine._call_gemini_native_multimodal(
        prov, prompt="看图", image_paths=[str(img_path)], max_output_tokens=1024
    )

    assert len(seen_prep_calls) == 2
    for payloads, conv_id in seen_prep_calls:
        assert conv_id is None, f"temperature leaked into conversation_id: {conv_id!r}"
        assert payloads.get("temperature") == 0.4

    # 3. Single Tier-1 route uses full 45s budget (not truncated to 20s)
    fake_mp4 = tmp_path / "single.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
    observed: list[float] = []

    async def _capture_wait_for(coro: Any, timeout: float | None = None) -> Any:
        observed.append(float(timeout or 0.0))
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _capture_wait_for)
    single_engine = VideoUnderstandingEngine(
        _FakeContext([prov]),
        WatchConfig(provider_id="gem_prep", llm_timeout_s=60.0),
        clock=time.perf_counter,
        tier1_attempt_timeout_s=20.0,
        tier1_total_budget_s=45.0,
    )
    res = await single_engine._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert res is not None
    assert observed == [45.0]
