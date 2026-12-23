"""Unit tests for VBV bufsize tightening, Pass-2 -fs safety fuse, process-tree cleanup, and HEVC passthrough."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.media import extractor as extractor_mod
from video_watch.media import understand as understand_mod
from video_watch.media.extractor import (
    MediaExtractionError,
    VideoProbeInfo,
    _resolve_pass2_fs_limit_bytes,
    compress_for_native_video,
)
from video_watch.media.understand import (
    ANALYSIS_DEPTH_PRESETS,
    VideoUnderstandingEngine,
    resolve_inline_video_encoded_cap,
)
from video_watch.models import VideoMedia, WatchConfig


@pytest.mark.asyncio
@pytest.mark.parametrize("duration_s", [30.0, 120.0, 300.0])
async def test_short_and_medium_videos_preserve_original_fps_and_1x_bufsize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float,
) -> None:
    """Videos <= 300s MUST NOT downsample FPS and MUST tighten -bufsize to 1 * -maxrate."""
    src = tmp_path / f"src_{int(duration_s)}.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"A" * 2048)
    captured_cmds: list[list[str]] = []

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(
            duration_s=duration_s,
            size_bytes=30_000_000,
            width=1920,
            height=1080,
            has_video=True,
            has_audio=True,
            video_codec="h264",
        )

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"B" * 1024)
        return 0, b"", b""

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    out = await compress_for_native_video(
        src,
        tmp_path / f"out_{int(duration_s)}.mp4",
        target_bytes=9_500_000,
        max_duration_s=300.0,
    )
    assert out.is_file()
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    vf_expr = cmd[cmd.index("-vf") + 1]
    assert "fps=" not in vf_expr
    maxrate = int(cmd[cmd.index("-maxrate") + 1])
    bufsize = int(cmd[cmd.index("-bufsize") + 1])
    assert bufsize == maxrate
    assert "-fs" not in cmd


@pytest.mark.asyncio
async def test_pass1_never_sets_fs_and_pass2_adds_encoded_cap_safety_fs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass 1 omits -fs completely; Pass 2 fallback adds -fs sized to the inline Base64 cap."""
    src = tmp_path / "high_entropy.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"E" * 2048)
    captured_cmds: list[list[str]] = []
    target_bytes = 9_500_000
    eff_encoded_cap = resolve_inline_video_encoded_cap(target_bytes)
    expected_fs = int((eff_encoded_cap * 3 // 4) * 0.96)
    assert expected_fs >= target_bytes

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(
            duration_s=90.0,
            size_bytes=45_000_000,
            width=1920,
            height=1080,
            has_video=True,
            has_audio=True,
            video_codec="h264",
        )

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        captured_cmds.append(list(cmd))
        out_p = Path(cmd[-1])
        if len(captured_cmds) == 1:
            # Pass 1 overshoots target_bytes -> triggers Pass 2
            out_p.write_bytes(b"P" * (target_bytes + 500_000))
        else:
            out_p.write_bytes(b"Q" * 1024)
        return 0, b"", b""

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    out = await compress_for_native_video(
        src,
        tmp_path / "out_2pass.mp4",
        target_bytes=target_bytes,
        max_duration_s=120.0,
        max_encoded_bytes=eff_encoded_cap,
    )
    assert out.is_file()
    assert len(captured_cmds) == 2

    pass1_cmd, pass2_cmd = captured_cmds
    assert "-fs" not in pass1_cmd
    assert "fps=" not in pass1_cmd[pass1_cmd.index("-vf") + 1]
    assert int(pass1_cmd[pass1_cmd.index("-bufsize") + 1]) == int(
        pass1_cmd[pass1_cmd.index("-maxrate") + 1]
    )

    assert "-fs" in pass2_cmd
    assert int(pass2_cmd[pass2_cmd.index("-fs") + 1]) == expected_fs
    assert "fps=" not in pass2_cmd[pass2_cmd.index("-vf") + 1]
    assert int(pass2_cmd[pass2_cmd.index("-bufsize") + 1]) == int(
        pass2_cmd[pass2_cmd.index("-maxrate") + 1]
    )

    # Edge math check: tighter cap that still allows target_bytes floors to target_bytes;
    # cap smaller than target_bytes respects the cap ceiling.
    tight_cap_ok = 13_000_000  # max_raw = 9_750_000 >= 9_500_000, 0.96*max_raw = 9_360_000
    assert _resolve_pass2_fs_limit_bytes(9_500_000, max_encoded_bytes=tight_cap_ok) == 9_500_000
    tight_cap_small = 12_000_000  # max_raw = 9_000_000 < 9_500_000
    assert _resolve_pass2_fs_limit_bytes(9_500_000, max_encoded_bytes=tight_cap_small) == int(
        (tight_cap_small * 3 // 4) * 0.96
    )


@pytest.mark.asyncio
async def test_run_subprocess_timeout_cleans_process_tree_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows timeout, _run_subprocess runs taskkill /F /T /PID and falls back to proc.kill() on failure."""
    monkeypatch.setattr(sys, "platform", "win32")

    spawned: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    drain_calls = {"n": 0}
    kill_calls = {"n": 0}
    taskkill_rc = {"value": 0}

    class _HangingProc:
        pid = 42424
        returncode = None

        async def communicate(self) -> tuple[bytes, bytes]:
            drain_calls["n"] += 1
            if drain_calls["n"] == 1:
                await asyncio.sleep(5.0)
            return b"", b""

        def kill(self) -> None:
            kill_calls["n"] += 1

    class _TaskkillProc:
        def __init__(self, rc: int) -> None:
            self.returncode = rc

        async def wait(self) -> int:
            return self.returncode

        def kill(self) -> None:
            return None

    async def _fake_exec(*args: Any, **kwargs: Any) -> Any:
        spawned.append((args, kwargs))
        if args and args[0] == "taskkill":
            return _TaskkillProc(taskkill_rc["value"])
        return _HangingProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    # 1) taskkill succeeds -> no fallback proc.kill(), bounded drain executes
    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "slow.mp4"], timeout_s=0.02)

    assert len(spawned) == 2
    assert spawned[1][0] == ("taskkill", "/F", "/T", "/PID", "42424")
    assert drain_calls["n"] == 2
    assert kill_calls["n"] == 0

    # 2) taskkill fails (non-zero exit) -> falls back to proc.kill()
    spawned.clear()
    drain_calls["n"] = 0
    taskkill_rc["value"] = 128
    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "slow.mp4"], timeout_s=0.02)

    assert spawned[1][0] == ("taskkill", "/F", "/T", "/PID", "42424")
    assert kill_calls["n"] == 1
    assert drain_calls["n"] == 2


@pytest.mark.asyncio
async def test_run_subprocess_timeout_cleans_process_group_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On POSIX, _run_subprocess spawns with start_new_session=True and kills process group via os.killpg."""
    monkeypatch.setattr(sys, "platform", "linux")

    spawned_kwargs: list[dict[str, Any]] = []
    killpg_calls: list[tuple[int, int]] = []
    drain_calls = {"n": 0}
    kill_calls = {"n": 0}
    killpg_should_fail = {"flag": False}

    class _HangingPosixProc:
        pid = 51515
        returncode = None

        async def communicate(self) -> tuple[bytes, bytes]:
            drain_calls["n"] += 1
            if drain_calls["n"] == 1:
                await asyncio.sleep(5.0)
            return b"", b""

        def kill(self) -> None:
            kill_calls["n"] += 1

    async def _fake_exec(*_args: Any, **kwargs: Any) -> _HangingPosixProc:
        spawned_kwargs.append(dict(kwargs))
        return _HangingPosixProc()

    def _fake_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))
        if killpg_should_fail["flag"]:
            raise PermissionError("mock EPERM")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(os, "killpg", _fake_killpg, raising=False)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid, raising=False)

    expected_sig = getattr(signal, "SIGKILL", 9)

    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "slow.mp4"], timeout_s=0.02)

    assert spawned_kwargs[0].get("start_new_session") is True
    assert "creationflags" not in spawned_kwargs[0]
    assert killpg_calls == [(51515, expected_sig)]
    assert kill_calls["n"] == 0
    assert drain_calls["n"] == 2

    # Fallback to proc.kill() when os.killpg raises OSError
    drain_calls["n"] = 0
    killpg_should_fail["flag"] = True
    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "slow.mp4"], timeout_s=0.02)
    assert kill_calls["n"] == 1
    assert drain_calls["n"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("hevc_codec", ["hevc", "h265", "hev1", "hvc1"])
async def test_hevc_zero_copy_passthrough_gemini_vs_h264_only_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hevc_codec: str,
) -> None:
    """Small MP4 HEVC passes through zero-copy ONLY when allow_hevc_passthrough=True; QQ/default re-encodes."""
    payload = b"\x00\x00\x00\x18ftypmp42" + b"H" * 4096
    src = tmp_path / f"sample_{hevc_codec}.mp4"
    src.write_bytes(payload)
    ffmpeg_calls = {"n": 0}

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(
            duration_s=45.0,
            size_bytes=4_000_000,
            width=1280,
            height=720,
            has_video=True,
            has_audio=True,
            video_codec=hevc_codec,
        )

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        ffmpeg_calls["n"] += 1
        Path(cmd[-1]).write_bytes(b"REENCODED_H264_" + b"X" * 512)
        return 0, b"", b""

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    # 1) Gemini native mode (allow_hevc_passthrough=True): zero-copy copy, 0 ffmpeg calls
    out_gemini = await compress_for_native_video(
        src,
        tmp_path / f"out_gem_{hevc_codec}.mp4",
        target_bytes=9_500_000,
        max_duration_s=120.0,
        allow_hevc_passthrough=True,
    )
    assert ffmpeg_calls["n"] == 0
    assert out_gemini.read_bytes() == payload

    # 2) Default H.264-only mode (QQ safe, allow_hevc_passthrough=False): re-encodes via libx264
    out_qq = await compress_for_native_video(
        src,
        tmp_path / f"out_qq_{hevc_codec}.mp4",
        target_bytes=9_500_000,
        max_duration_s=120.0,
    )
    assert ffmpeg_calls["n"] == 1
    assert out_qq.read_bytes().startswith(b"REENCODED_H264_")

    # 3) Non-MP4 container or oversized HEVC still re-encodes even with allow_hevc_passthrough=True
    mkv_src = tmp_path / f"sample_{hevc_codec}.mkv"
    mkv_src.write_bytes(payload)
    await compress_for_native_video(
        mkv_src,
        tmp_path / f"out_mkv_{hevc_codec}.mp4",
        target_bytes=9_500_000,
        max_duration_s=120.0,
        allow_hevc_passthrough=True,
    )
    assert ffmpeg_calls["n"] == 2

    await compress_for_native_video(
        src,
        tmp_path / f"out_over_{hevc_codec}.mp4",
        target_bytes=2_000_000,
        max_duration_s=120.0,
        allow_hevc_passthrough=True,
    )
    assert ffmpeg_calls["n"] == 3


@pytest.mark.asyncio
async def test_tier1_native_video_enables_hevc_passthrough_only_for_gemini_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VideoUnderstandingEngine passes allow_hevc_passthrough=True for Gemini native, False for OpenAI-only."""
    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"V" * 1024)
    compress_kwargs: list[dict[str, Any]] = []

    async def _fake_compress(src: Path, dst: Path, **kw: Any) -> Path:
        compress_kwargs.append(dict(kw))
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    class _FakeCtx:
        def __init__(self, providers: list[Any]) -> None:
            self._providers = providers

        def get_all_providers(self) -> list[Any]:
            return list(self._providers)

        def get_using_provider(self) -> Any:
            return self._providers[0] if self._providers else None

    class _FakeGeminiProv:
        def __init__(self) -> None:
            self.provider_config = {"id": "gem_native", "type": "googlegenai_chat_completion"}
            self.client = SimpleNamespace(
                models=SimpleNamespace(generate_content=self._gen)
            )

        def get_model(self) -> str:
            return "gemini-2.5-flash"

        async def _gen(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                text=json.dumps({"summary": "gemini ok", "visual_highlights": ["[画面] ok"]})
            )

    class _FakeOpenAIProv:
        def __init__(self) -> None:
            self.provider_config = {"id": "oai_vid", "type": "openai_chat_completion"}
            self.client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )
            )

        def get_model(self) -> str:
            return "qwen2.5-vl-72b-instruct"

        async def _create(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {"summary": "oai ok", "visual_highlights": ["[画面] ok"]}
                            )
                        )
                    )
                ]
            )

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1HEVC0001",
        bvid="BV1HEVC0001",
        media_type="video",
        title="HEVC 直通测试",
        duration_ms=40_000,
    )

    # Gemini native route -> allow_hevc_passthrough=True + max_encoded_bytes wired
    eng_gem = VideoUnderstandingEngine(
        _FakeCtx([_FakeGeminiProv()]),
        WatchConfig(provider_id="gem_native", native_video_target_bytes=9_500_000),
    )
    monkeypatch.setattr(
        eng_gem,
        "_call_gemini_native_video",
        lambda *_a, **_kw: asyncio.sleep(
            0, result=(json.dumps({"summary": "ok", "visual_highlights": ["[画面] ok"]}), 10)
        ),
    )
    digest_gem = await eng_gem._try_tier1_native_video(
        media,
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert digest_gem is not None
    assert compress_kwargs[-1]["allow_hevc_passthrough"] is True
    assert compress_kwargs[-1]["max_encoded_bytes"] == resolve_inline_video_encoded_cap(9_500_000)

    # OpenAI-only route -> allow_hevc_passthrough=False
    eng_oai = VideoUnderstandingEngine(
        _FakeCtx([_FakeOpenAIProv()]),
        WatchConfig(provider_id="oai_vid", native_video_target_bytes=9_500_000),
    )
    digest_oai = await eng_oai._try_tier1_native_video(
        media,
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert digest_oai is not None
    assert compress_kwargs[-1]["allow_hevc_passthrough"] is False
    assert compress_kwargs[-1]["max_encoded_bytes"] == resolve_inline_video_encoded_cap(9_500_000)
