"""Unit tests for 4-tier VideoUnderstandingEngine (non-streaming timeouts, cascade, STT, Bilibili subtitles & danmaku)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    _build_metadata_context,
    _build_user_prompt,
    build_metadata_only_digest,
    detect_vision_refusal,
)
from video_watch.models import VideoAuthor, VideoComment, VideoMedia, WatchConfig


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


class _FakeGeminiResult:
    def __init__(
        self,
        parts: list[tuple[str, bool]],
        *,
        tokens: int = 0,
    ) -> None:
        part_objs = [types.SimpleNamespace(text=txt, thought=is_th) for txt, is_th in parts]
        content = types.SimpleNamespace(parts=part_objs)
        cand = types.SimpleNamespace(content=content, finish_reason="STOP")
        self.candidates = [cand]
        self.usage_metadata = (
            types.SimpleNamespace(total_token_count=tokens) if tokens else None
        )


class _FakeGeminiProvider:
    def __init__(self, pid: str, generate_fn: Any) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": "gemini-test-flash",
            "modalities": ["text", "image", "video", "audio"],
        }
        models = types.SimpleNamespace(
            generate_content=generate_fn,
            generate_content_stream=self._forbid_stream,
        )
        self.client = types.SimpleNamespace(models=models)

    def meta(self) -> _Meta:
        return _Meta(id=self._pid, type="googlegenai_chat_completion")

    def get_model(self) -> str:
        return "gemini-test-flash"

    async def _forbid_stream(self, **_kwargs: Any) -> Any:
        raise AssertionError("LLM streaming must NOT be used")


class _FakeOpenAIProvider:
    def __init__(self, pid: str, create_fn: Any) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": "gpt-vision-test",
            "modalities": ["text", "image"],
        }
        self.client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=create_fn)
            )
        )

    def meta(self) -> _Meta:
        return _Meta(id=self._pid, type="openai_chat_completion")

    def get_model(self) -> str:
        return "gpt-vision-test"


class _FakeContext:
    def __init__(
        self,
        providers: list[Any],
        *,
        llm_fn: Any = None,
        stt_providers: dict[str, Any] | None = None,
    ) -> None:
        self._providers = providers
        self._llm_fn = llm_fn
        self._stt_providers = stt_providers or {}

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

    async def llm_generate(self, **kwargs: Any) -> Any:
        if self._llm_fn is None:
            raise RuntimeError("No llm_fn configured")
        return await self._llm_fn(**kwargs)


def _make_bili_media() -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id="BV1xx411c7mD",
        bvid="BV1xx411c7mD",
        aid=170001,
        cid=222222,
        title="B站猫猫科普视频",
        desc="讲解猫咪为什么喜欢纸箱",
        tname="动物圈",
        duration_ms=42_000,
        author=VideoAuthor(uid="99", nickname="科学铲屎官"),
        subtitles=["[00:01] 大家好今天聊猫咪为什么爱钻纸箱", "[00:08] 核心原因是安全感与保温"],
        danmaku=["[00:02] 家里主子一模一样", "[00:15] 原来如此学到了"],
        comments=[VideoComment(cid="1", text="我家猫连快递袋都钻", author_name="猫奴", digg_count=88)],
    )


def test_bilibili_subtitles_and_danmaku_injected_in_prompt_and_metadata_fallback() -> None:
    media = _make_bili_media()
    meta_ctx = _build_metadata_context(media, max_comments=5)
    assert "哔哩哔哩" in meta_ctx
    assert "动物圈" in meta_ctx
    assert "[官方/AI字幕]" in meta_ctx
    assert "猫咪为什么爱钻纸箱" in meta_ctx
    assert "[精选弹幕]" in meta_ctx
    assert "家里主子一模一样" in meta_ctx

    prompt = _build_user_prompt(media, mode_hint="keyframes_only", max_comments=5, frame_count=4)
    assert "[官方/AI字幕]" in prompt

    fallback = build_metadata_only_digest(media, reason="测试降级")
    assert fallback.platform == "bilibili"
    assert fallback.media_id == "BV1xx411c7mD"
    assert fallback.media_key == "bilibili:BV1xx411c7mD"
    assert fallback.confidence == "metadata_only"
    assert len(fallback.spoken_points) == 2
    assert "猫咪为什么爱钻纸箱" in fallback.spoken_points[0]


@pytest.mark.asyncio
async def test_gemini_native_video_non_streaming_happy_path_and_bilibili_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "sample.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    json_text = json.dumps(
        {
            "summary": "科普猫咪喜欢钻纸箱的生物学原因。",
            "visual_highlights": ["[画面] 橘猫跳进快递纸箱蜷缩"],
            "spoken_points": ["纸箱能提供隐蔽安全感和恒温环境"],
            "mood_and_bgm": "轻松欢快的科普节奏",
            "notable_comments": ["网友调侃自家猫连快递袋都钻"],
            "tags": ["猫咪", "科普"],
        },
        ensure_ascii=False,
    )
    gen_calls = {"n": 0}

    async def _fake_generate(**_kw: Any) -> Any:
        gen_calls["n"] += 1
        return _FakeGeminiResult(
            [
                ("内部思考内容", True),
                (json_text, False),
            ],
            tokens=321,
        )

    prov = _FakeGeminiProvider("gemini_primary", _fake_generate)
    ctx = _FakeContext([prov])
    engine = VideoUnderstandingEngine(ctx, WatchConfig())

    digest = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)
    assert gen_calls["n"] == 1
    assert digest.platform == "bilibili"
    assert digest.media_id == "BV1xx411c7mD"
    assert digest.media_key == "bilibili:BV1xx411c7mD"
    assert digest.mode_used == "native_video_gemini"
    assert digest.confidence == "high"
    assert digest.tokens_est == 321


@pytest.mark.asyncio
async def test_gemini_timeout_cascades_to_tier3_with_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "stall.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0jpg")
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

    # First call (Tier 1 native video) exceeds unified llm_timeout_s; Tier 2 audio unsupported;
    # Tier 3 direct Gemini fails over to AstrBot llm_generate with STT!
    gem_calls = {"n": 0}

    async def _stalling_then_unsupported(**_kw: Any) -> Any:
        gem_calls["n"] += 1
        if gem_calls["n"] == 1:
            await asyncio.sleep(2.0)
            return _FakeGeminiChunk('{"summary": "too late"}')
        if gem_calls["n"] == 2:
            raise RuntimeError("Unsupported MIME type: audio/mp3")
        raise RuntimeError("direct_gemini_unavailable")

    prov = _FakeGeminiProvider("gemini_stall", _stalling_then_unsupported)

    stt_called: list[str] = []

    class _FakeStt:
        async def get_text(self, audio_path: str) -> str:
            stt_called.append(audio_path)
            return "STT转写出的口播要点"

    captured_prompts: list[str] = []

    async def _fake_llm_generate(**kwargs: Any) -> Any:
        if kwargs.get("audio_urls"):
            raise RuntimeError("Unsupported MIME type: audio/mp3")
        captured_prompts.append(str(kwargs.get("prompt") or ""))
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "降级关键帧+STT成功解读",
                    "visual_highlights": ["[帧1] 纸箱与橘猫"],
                    "spoken_points": ["STT转写出的口播要点"],
                },
                ensure_ascii=False,
            )
        )

    ctx = _FakeContext([prov], llm_fn=_fake_llm_generate, stt_providers={"my_stt": _FakeStt()})
    cfg = WatchConfig(
        llm_timeout_s=0.15,
        stt_provider_id="my_stt",
    )
    engine = VideoUnderstandingEngine(ctx, cfg)
    digest = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)

    assert gem_calls["n"] >= 1
    assert len(stt_called) == 1
    assert digest.mode_used == "keyframes_stt"
    assert digest.confidence == "high"
    assert "[语音转写]：STT转写出的口播要点" in captured_prompts[0]


@pytest.mark.asyncio
async def test_openai_compat_native_video_uses_non_streaming_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "oai.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    stream_flags: list[bool] = []

    async def _create(**kwargs: Any) -> Any:
        stream_flags.append(bool(kwargs.get("stream")))
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "summary": "OpenAI 非流式直连成功",
                                "visual_highlights": ["[画面] 演示成功"],
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(total_tokens=200),
        )

    prov = _FakeOpenAIProvider("oai_relay", _create)
    ctx = _FakeContext([prov])
    engine = VideoUnderstandingEngine(ctx, WatchConfig())
    digest = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)

    assert stream_flags == [False]
    assert digest.mode_used == "native_video_openai"
    assert digest.tokens_est == 200
    assert detect_vision_refusal("抱歉，我无法查看视频内容") is not None
    assert detect_vision_refusal("[Image] 看起来很不错", expect_visual=True) == "silent_image_strip_echo"


def test_zero_llm_streaming_regression_guard() -> None:
    """All LLM calls across video_watch/ must remain strictly non-streaming (v1.3.3)."""
    pkg_root = Path(understand_mod.__file__).resolve().parent.parent
    forbidden_llm_tokens = (
        "streamGenerateContent",
        "generate_content_stream",
        "alt=sse",
        "text_chat_stream",
        "_consume_async_stream",
        "_is_streaming_unsupported_error",
    )
    for py_file in pkg_root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for token in forbidden_llm_tokens:
            assert token not in src, f"Forbidden LLM streaming token {token!r} found in {py_file}"

    understand_src = Path(understand_mod.__file__).read_text(encoding="utf-8")
    assert "stream=True" not in understand_src
    assert "stream_native_video" not in understand_src
    assert "stream_chunk_idle_timeout_s" not in understand_src
