"""Unit tests for the dedicated Long-Video Parsing Channel (understand.py & extractor.py)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.media import extractor as extractor_mod
from video_watch.media import understand as understand_mod
from video_watch.media.understand import VideoUnderstandingEngine
from video_watch.models import VideoAuthor, VideoMedia, WatchConfig


def _install_fake_google_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    g_mod = sys.modules.setdefault("google", types.ModuleType("google"))
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")

    class _Part:
        @staticmethod
        def from_text(*, text: str) -> dict[str, Any]:
            return {"text": text}

        @staticmethod
        def from_bytes(*, data: bytes, mime_type: str) -> dict[str, Any]:
            return {"bytes_len": len(data), "mime_type": mime_type}

    class _UserContent:
        def __init__(self, *, parts: list[Any]) -> None:
            self.parts = parts

    class _GCC:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    types_mod.Part = _Part  # type: ignore[attr-defined]
    types_mod.UserContent = _UserContent  # type: ignore[attr-defined]
    types_mod.GenerateContentConfig = _GCC  # type: ignore[attr-defined]
    genai_mod.types = types_mod  # type: ignore[attr-defined]
    g_mod.genai = genai_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


def _make_gemini_response(payload: dict[str, Any], *, tokens: int = 300) -> Any:
    part = SimpleNamespace(text=json.dumps(payload, ensure_ascii=False), thought=False)
    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
    usage = SimpleNamespace(total_token_count=tokens)
    return SimpleNamespace(candidates=[cand], usage_metadata=usage)


class _FakeGeminiProvider:
    def __init__(self, pid: str, generate_fn: Any, *, model: str = "gemini-pro-test") -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": model,
            "modalities": ["text", "image", "video", "audio"],
        }
        self.client = SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_fn)
        )

    def meta(self) -> Any:
        return SimpleNamespace(id=self._pid, type="googlegenai_chat_completion", model=self._model)

    def get_model(self) -> str:
        return self._model


class _FakeOpenAIVideoProvider:
    def __init__(self, pid: str, create_fn: Any, *, model: str = "per-call-video-model") -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": model,
            "modalities": ["text", "image"],
        }
        self.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_fn)
            )
        )

    def meta(self) -> Any:
        return SimpleNamespace(id=self._pid, type="openai_chat_completion", model=self._model)

    def get_model(self) -> str:
        return self._model


class _FakeContext:
    def __init__(self, providers: list[Any], *, llm_fn: Any = None) -> None:
        self._providers = providers
        self._llm_fn = llm_fn

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)

    def get_using_provider(self) -> Any:
        return self._providers[0] if self._providers else None

    def get_provider_by_id(self, pid: str) -> Any:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    async def llm_generate(self, **kwargs: Any) -> Any:
        if self._llm_fn is None:
            raise RuntimeError("No llm_fn configured")
        return await self._llm_fn(**kwargs)


def _make_video_media(duration_s: float, *, bvid: str = "BV1cc411c901") -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        title=f"测试视频 {int(duration_s)}s",
        desc="测试长短视频独立通道分流",
        tname="知识",
        duration_ms=int(duration_s * 1000),
        author=VideoAuthor(uid="770001", nickname="测试科普UP"),
    )


def _make_config(**kwargs: Any) -> Any:
    """Build WatchConfig (supporting pre- or post-merge long_video_* attributes cleanly)."""
    lv_pid = kwargs.pop("long_video_provider_id", "")
    lv_thresh = kwargs.pop("long_video_threshold_s", 180)
    if hasattr(WatchConfig, "long_video_provider_id"):
        return WatchConfig(
            long_video_provider_id=lv_pid,
            long_video_threshold_s=lv_thresh,
            **kwargs,
        )
    base = WatchConfig(**kwargs)
    ns = SimpleNamespace(**{f: getattr(base, f) for f in base.__slots__})
    ns.long_video_provider_id = lv_pid
    ns.long_video_threshold_s = lv_thresh
    return ns


class TestLongVideoChannelRouting:
    """Verify threshold routing, unlocked per-call budgets, automatic fallback, and legacy parity."""

    def test_short_video_stays_on_primary_vision_without_invoking_long_video_channel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_google_genai(monkeypatch)
        fake_mp4 = tmp_path / "short_90s.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)

        compress_calls: list[dict[str, Any]] = []

        async def _fake_compress(src: Path, dst: Path, **kw: Any) -> Path:
            compress_calls.append(dict(kw))
            dst.write_bytes(src.read_bytes())
            return dst

        monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

        invoked: list[str] = []

        async def _primary_gen(**_kw: Any) -> Any:
            invoked.append("primary_vision")
            return _make_gemini_response(
                {"summary": "短视频走主大脑快速解析", "visual_highlights": ["[画面] 短片测试"]}
            )

        async def _long_gen(**_kw: Any) -> Any:
            invoked.append("per_call_long_channel")
            raise AssertionError("Short video (< threshold) must NOT invoke long_video_provider_id")

        provs = [
            _FakeGeminiProvider("primary_vision", _primary_gen),
            _FakeGeminiProvider("per_call_long_channel", _long_gen),
        ]
        cfg = _make_config(
            provider_id="primary_vision",
            long_video_provider_id="per_call_long_channel",
            long_video_threshold_s=180,
            llm_timeout_s=60.0,
        )
        engine = VideoUnderstandingEngine(_FakeContext(provs), cfg)
        digest = asyncio.run(engine.understand(_make_video_media(90.0), local_video_path=fake_mp4))

        assert invoked == ["primary_vision"]
        assert digest.provider_id == "primary_vision"
        assert digest.mode_used == "native_video_gemini"
        assert compress_calls[0]["max_duration_s"] == 120.0
        assert compress_calls[0]["target_bytes"] == cfg.native_video_target_bytes

    def test_long_video_routes_first_to_dedicated_channel_and_unlocks_tier1_budgets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_google_genai(monkeypatch)
        fake_mp4 = tmp_path / "long_900s.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 2048)

        compress_calls: list[dict[str, Any]] = []
        observed_timeouts: list[float | None] = []
        logged_info: list[str] = []

        async def _fake_compress(src: Path, dst: Path, **kw: Any) -> Path:
            compress_calls.append(dict(kw))
            dst.write_bytes(src.read_bytes())
            return dst

        orig_wait_for = asyncio.wait_for

        async def _spy_wait_for(coro: Any, timeout: float | None = None) -> Any:
            observed_timeouts.append(timeout)
            return await orig_wait_for(coro, timeout=timeout)

        monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
        monkeypatch.setattr(understand_mod.asyncio, "wait_for", _spy_wait_for)
        monkeypatch.setattr(
            understand_mod.logger,
            "info",
            lambda msg, *args, **_kw: logged_info.append(str(msg) % args if args else str(msg)),
        )

        invoked: list[str] = []

        async def _primary_gen(**_kw: Any) -> Any:
            invoked.append("primary_vision")
            return _make_gemini_response(
                {"summary": "主大脑兜底", "visual_highlights": ["[画面] 主大脑"]}
            )

        async def _long_gen(**_kw: Any) -> Any:
            invoked.append("per_call_long_channel")
            return _make_gemini_response(
                {
                    "summary": "15分钟长视频由独立按次通道一次完整解析。",
                    "visual_highlights": ["[画面] 全片15分钟深度讲解"],
                    "audio_status": "speech",
                }
            )

        provs = [
            _FakeGeminiProvider("primary_vision", _primary_gen),
            _FakeGeminiProvider("per_call_long_channel", _long_gen),
        ]
        cfg = _make_config(
            provider_id="primary_vision",
            long_video_provider_id="per_call_long_channel",
            long_video_threshold_s=180,
            native_video_max_duration_s=120.0,
            native_video_target_bytes=9_500_000,
            llm_timeout_s=60.0,
        )
        engine = VideoUnderstandingEngine(_FakeContext(provs), cfg)
        digest = asyncio.run(engine.understand(_make_video_media(900.0), local_video_path=fake_mp4))

        assert invoked == ["per_call_long_channel"]
        assert digest.provider_id == "per_call_long_channel"
        assert digest.mode_used == "native_video_gemini"
        assert any("Routing long video" in m and "per_call_long_channel" in m for m in logged_info)
        # Tier 1 unlocked past 120s up to 1800s and target_bytes boosted to 14MB..18MB
        assert compress_calls[0]["max_duration_s"] >= 1800.0
        assert 14_000_000 <= compress_calls[0]["target_bytes"] <= 18_000_000
        # Timeout boosted to >= 120s
        assert any(t is not None and t >= 120.0 for t in observed_timeouts)

    def test_long_video_openai_compat_channel_beats_primary_gemini_when_configured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_mp4 = tmp_path / "long_600s.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"2" * 1024)

        async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
            dst.write_bytes(src.read_bytes())
            return dst

        monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

        invoked: list[str] = []

        async def _primary_gemini(**_kw: Any) -> Any:
            invoked.append("primary_gemini")
            return _make_gemini_response({"summary": "gemini", "visual_highlights": ["[画面] g"]})

        async def _long_oai(**_kw: Any) -> Any:
            invoked.append("oai_per_call_long")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "summary": "按次 OpenAI-compat 通道优先解析成功。",
                                    "visual_highlights": ["[画面] 长片直传"],
                                    "audio_status": "speech",
                                },
                                ensure_ascii=False,
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(total_tokens=400),
            )

        provs = [
            _FakeGeminiProvider("primary_gemini", _primary_gemini),
            _FakeOpenAIVideoProvider("oai_per_call_long", _long_oai),
        ]
        cfg = _make_config(
            provider_id="primary_gemini",
            long_video_provider_id="oai_per_call_long",
            long_video_threshold_s=180,
        )
        engine = VideoUnderstandingEngine(_FakeContext(provs), cfg)
        digest = asyncio.run(engine.understand(_make_video_media(600.0), local_video_path=fake_mp4))

        assert invoked == ["oai_per_call_long"]
        assert digest.provider_id == "oai_per_call_long"
        assert digest.mode_used == "native_video_openai"

    def test_long_video_tier2_unlocks_frames_audio_duration_and_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_google_genai(monkeypatch)
        fake_mp4 = tmp_path / "long_tier2.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"3" * 1024)
        fake_frame = tmp_path / "f1.jpg"
        fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
        fake_audio = tmp_path / "audio.mp3"
        fake_audio.write_bytes(b"ID3" + b"0" * 256)

        kf_calls: list[int] = []
        audio_calls: list[float] = []
        observed_timeouts: list[float | None] = []

        async def _fake_keyframes(*_a: Any, target_frames: int = 8, **_kw: Any) -> list[Path]:
            kf_calls.append(target_frames)
            return [fake_frame]

        async def _fake_audio(*_a: Any, max_duration_s: float = 180.0, **_kw: Any) -> Path:
            audio_calls.append(max_duration_s)
            return fake_audio

        orig_wait_for = asyncio.wait_for

        async def _spy_wait_for(coro: Any, timeout: float | None = None) -> Any:
            observed_timeouts.append(timeout)
            return await orig_wait_for(coro, timeout=timeout)

        monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
        monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio)
        monkeypatch.setattr(understand_mod.asyncio, "wait_for", _spy_wait_for)

        invoked: list[str] = []

        async def _long_gen(**_kw: Any) -> Any:
            invoked.append("per_call_long_channel")
            return _make_gemini_response(
                {
                    "summary": "Tier2 全片音轨+12关键帧长视频解读。",
                    "visual_highlights": ["[帧1] 讲解画面"],
                    "audio_status": "speech",
                }
            )

        async def _primary_gen(**_kw: Any) -> Any:
            invoked.append("primary_vision")
            return _make_gemini_response({"summary": "primary", "visual_highlights": ["[帧1] p"]})

        provs = [
            _FakeGeminiProvider("primary_vision", _primary_gen),
            _FakeGeminiProvider("per_call_long_channel", _long_gen),
        ]
        cfg = _make_config(
            provider_id="primary_vision",
            long_video_provider_id="per_call_long_channel",
            long_video_threshold_s=180,
            enable_native_video=False,  # Force Tier 2 keyframes + audio
            enable_native_audio=True,
            frames_target=0,
            max_video_duration_s=300.0,
            llm_timeout_s=50.0,
        )
        engine = VideoUnderstandingEngine(_FakeContext(provs), cfg)
        digest = asyncio.run(engine.understand(_make_video_media(900.0), local_video_path=fake_mp4))

        assert invoked == ["per_call_long_channel"]
        assert digest.provider_id == "per_call_long_channel"
        assert digest.mode_used == "keyframes_audio"
        assert kf_calls == [12]
        assert audio_calls == [900.0]
        assert any(t is not None and t >= 120.0 for t in observed_timeouts)

    def test_long_video_channel_failure_and_refusal_seamlessly_fallback_to_primary_and_fallbacks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_google_genai(monkeypatch)
        fake_mp4 = tmp_path / "fallback_600s.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"4" * 1024)

        async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
            dst.write_bytes(src.read_bytes())
            return dst

        monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

        # Case A: long_video raises RuntimeError, primary refuses -> falls back to fallback_1!
        order_a: list[str] = []

        async def _long_raises(**_kw: Any) -> Any:
            order_a.append("long_broken")
            raise RuntimeError("long_channel_503")

        async def _primary_refuses(**_kw: Any) -> Any:
            order_a.append("primary_vision")
            return _make_gemini_response({"summary": "抱歉，我无法查看视频内容"})

        async def _fallback_ok(**_kw: Any) -> Any:
            order_a.append("fallback_1")
            return _make_gemini_response(
                {
                    "summary": "回退备用模型成功解析长视频。",
                    "visual_highlights": ["[画面] 备用通道接棒"],
                    "audio_status": "speech",
                }
            )

        provs_a = [
            _FakeGeminiProvider("primary_vision", _primary_refuses),
            _FakeGeminiProvider("fallback_1", _fallback_ok),
            _FakeGeminiProvider("long_broken", _long_raises),
        ]
        cfg_a = _make_config(
            provider_id="primary_vision",
            fallback_provider_ids=["fallback_1"],
            long_video_provider_id="long_broken",
            long_video_threshold_s=180,
        )
        engine_a = VideoUnderstandingEngine(_FakeContext(provs_a), cfg_a)
        digest_a = asyncio.run(engine_a.understand(_make_video_media(600.0), local_video_path=fake_mp4))
        assert order_a == ["long_broken", "primary_vision", "fallback_1"]
        assert digest_a.provider_id == "fallback_1"
        assert digest_a.mode_used == "native_video_gemini"

        # Case B: long_video refuses -> seamlessly falls back to primary_vision
        order_b: list[str] = []

        async def _long_refuses(**_kw: Any) -> Any:
            order_b.append("long_refusal")
            return _make_gemini_response({"summary": "抱歉，没有收到视频，仅凭标题推测"})

        async def _primary_ok(**_kw: Any) -> Any:
            order_b.append("primary_vision")
            return _make_gemini_response(
                {
                    "summary": "主大脑接手回退解析成功。",
                    "visual_highlights": ["[画面] 主大脑成功"],
                    "audio_status": "speech",
                }
            )

        provs_b = [
            _FakeGeminiProvider("primary_vision", _primary_ok),
            _FakeGeminiProvider("long_refusal", _long_refuses),
        ]
        cfg_b = _make_config(
            provider_id="primary_vision",
            long_video_provider_id="long_refusal",
            long_video_threshold_s=180,
        )
        engine_b = VideoUnderstandingEngine(_FakeContext(provs_b), cfg_b)
        digest_b = asyncio.run(engine_b.understand(_make_video_media(400.0), local_video_path=fake_mp4))
        assert order_b == ["long_refusal", "primary_vision"]
        assert digest_b.provider_id == "primary_vision"

    def test_empty_long_video_provider_preserves_exact_legacy_behavior(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_google_genai(monkeypatch)
        fake_mp4 = tmp_path / "legacy_400s.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"5" * 1024)
        fake_frame = tmp_path / "f1.jpg"
        fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
        fake_audio = tmp_path / "audio.mp3"
        fake_audio.write_bytes(b"ID3" + b"0" * 256)

        tier1_called = False
        kf_calls: list[int] = []
        audio_calls: list[float] = []

        async def _fake_compress(*_a: Any, **_kw: Any) -> Path:
            nonlocal tier1_called
            tier1_called = True
            raise AssertionError("400s video must skip Tier 1 when long_video_provider_id is empty")

        async def _fake_keyframes(*_a: Any, target_frames: int = 8, **_kw: Any) -> list[Path]:
            kf_calls.append(target_frames)
            return [fake_frame]

        async def _fake_audio(*_a: Any, max_duration_s: float = 180.0, **_kw: Any) -> Path:
            audio_calls.append(max_duration_s)
            return fake_audio

        monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
        monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)
        monkeypatch.setattr(understand_mod, "extract_audio_track", _fake_audio)

        async def _primary_gen(**_kw: Any) -> Any:
            return _make_gemini_response(
                {"summary": "保持原有默认行为", "visual_highlights": ["[帧1] 默认"], "audio_status": "speech"}
            )

        prov = _FakeGeminiProvider("primary_vision", _primary_gen)
        cfg = _make_config(
            provider_id="primary_vision",
            long_video_provider_id="",
            long_video_threshold_s=180,
            native_video_max_duration_s=120.0,
            max_video_duration_s=300.0,
            frames_target=0,
        )
        engine = VideoUnderstandingEngine(_FakeContext([prov]), cfg)
        digest = asyncio.run(engine.understand(_make_video_media(400.0), local_video_path=fake_mp4))

        assert tier1_called is False
        assert kf_calls == [8]
        assert audio_calls == [180.0]
        assert digest.provider_id == "primary_vision"
        assert digest.mode_used == "keyframes_audio"


class TestLongVideoCompressionBitrateMath:
    """Verify compress_for_native_video adaptive bitrates & settings for 15-min and 30-min videos."""

    @pytest.mark.parametrize(
        ("duration_s", "target_bytes", "expected_audio_kbps", "expected_fps"),
        [
            (900.0, 14_000_000, "32k", "fps=4,"),
            (1800.0, 14_000_000, "24k", "fps=2,"),
            (1800.0, 18_000_000, "24k", "fps=2,"),
        ],
    )
    def test_compress_long_video_produces_positive_bounded_bitrates(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        duration_s: float,
        target_bytes: int,
        expected_audio_kbps: str,
        expected_fps: str,
    ) -> None:
        src = tmp_path / f"src_{int(duration_s)}.mp4"
        src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"X" * 2048)

        captured_cmds: list[list[str]] = []
        captured_timeouts: list[float] = []

        async def _fake_probe(*_a: Any, **_kw: Any) -> extractor_mod.VideoProbeInfo:
            return extractor_mod.VideoProbeInfo(
                duration_s=duration_s,
                width=1920,
                height=1080,
                video_codec="h264",
                has_video=True,
                has_audio=True,
                size_bytes=80_000_000,
            )

        async def _fake_subproc(cmd: list[str], *, timeout_s: float = 90.0, **_kw: Any) -> tuple[int, bytes, bytes]:
            captured_cmds.append(list(cmd))
            captured_timeouts.append(timeout_s)
            out_file = Path(cmd[-1])
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"Y" * 1024)
            return 0, b"", b""

        monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
        monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
        monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_subproc)

        out = asyncio.run(
            extractor_mod.compress_for_native_video(
                src,
                tmp_path / f"out_{int(duration_s)}.mp4",
                target_bytes=target_bytes,
                max_duration_s=1800.0,
            )
        )
        assert out.is_file()
        cmd = captured_cmds[0]
        video_bps = int(cmd[cmd.index("-maxrate") + 1])
        bufsize = int(cmd[cmd.index("-bufsize") + 1])
        audio_flag = cmd[cmd.index("-b:a") + 1]
        vf_expr = cmd[cmd.index("-vf") + 1]

        assert video_bps >= 24_000
        assert bufsize == video_bps * 2
        assert audio_flag == expected_audio_kbps
        assert expected_fps in vf_expr
        assert captured_timeouts[0] >= 180.0

        # Total estimated bytes (video + audio) stays cleanly within target_bytes!
        audio_bps = int(expected_audio_kbps.rstrip("k")) * 1000
        est_bytes = ((video_bps + audio_bps) * duration_s) / 8.0
        assert est_bytes <= target_bytes

    def test_compress_short_video_keeps_legacy_48k_and_no_fps_downsampling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "src_60.mp4"
        src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"X" * 2048)
        captured_cmds: list[list[str]] = []

        async def _fake_probe(*_a: Any, **_kw: Any) -> extractor_mod.VideoProbeInfo:
            return extractor_mod.VideoProbeInfo(
                duration_s=60.0,
                width=1920,
                height=1080,
                video_codec="h264",
                has_video=True,
                has_audio=True,
                size_bytes=25_000_000,
            )

        async def _fake_subproc(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
            captured_cmds.append(list(cmd))
            Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"Y" * 1024)
            return 0, b"", b""

        monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
        monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
        monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_subproc)

        asyncio.run(
            extractor_mod.compress_for_native_video(
                src,
                tmp_path / "out_60.mp4",
                target_bytes=9_500_000,
                max_duration_s=120.0,
            )
        )
        cmd = captured_cmds[0]
        assert cmd[cmd.index("-b:a") + 1] == "48k"
        assert "fps=" not in cmd[cmd.index("-vf") + 1]
        assert int(cmd[cmd.index("-maxrate") + 1]) >= 140_000
