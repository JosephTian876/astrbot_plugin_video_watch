"""Async FFmpeg/FFprobe media extraction, compression, DASH muxing, hybrid keyframes, and audio utilities."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps, ImageStat

from astrbot.api import logger

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")

DEFAULT_MAX_FFMPEG_CONCURRENCY: int = 2
DEFAULT_INLINE_VIDEO_MAX_ENCODED_BYTES: int = 24 * 1024 * 1024
_INLINE_VIDEO_TARGET_HEADROOM_RATIO: float = 1.25
_H264_PASSTHROUGH_CODECS: frozenset[str] = frozenset(("h264", "avc1", ""))
_HEVC_PASSTHROUGH_CODECS: frozenset[str] = frozenset(
    ("h264", "avc1", "hevc", "h265", "hev1", "hvc1", "")
)
_ffmpeg_max_concurrency: int = DEFAULT_MAX_FFMPEG_CONCURRENCY
_loop_ffmpeg_semaphores: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()


def get_ffmpeg_concurrency() -> int:
    """Return the currently configured maximum concurrent FFmpeg/FFprobe subprocesses."""
    return _ffmpeg_max_concurrency


def configure_ffmpeg_concurrency(limit: int) -> int:
    """Configure maximum concurrent FFmpeg/FFprobe subprocesses (clamped to 1..8)."""
    global _ffmpeg_max_concurrency
    clamped = max(1, min(8, int(limit)))
    if clamped != _ffmpeg_max_concurrency:
        _ffmpeg_max_concurrency = clamped
        _loop_ffmpeg_semaphores.clear()
    return _ffmpeg_max_concurrency


def _get_ffmpeg_semaphore(max_concurrency: int | None = None) -> asyncio.Semaphore:
    limit = (
        max(1, min(8, int(max_concurrency)))
        if max_concurrency is not None
        else _ffmpeg_max_concurrency
    )
    loop = asyncio.get_running_loop()
    entry = _loop_ffmpeg_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        sem = asyncio.Semaphore(limit)
        if max_concurrency is None:
            _loop_ffmpeg_semaphores[loop] = (limit, sem)
        return sem
    return entry[1]


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


class MediaExtractionError(Exception):
    """Base error for FFmpeg/FFprobe media extraction failures."""


class FFmpegNotFoundError(MediaExtractionError):
    """Raised when ffmpeg or ffprobe cannot be found."""


@dataclass(slots=True)
class VideoProbeInfo:
    """Structured ffprobe metadata for a local video file."""

    duration_s: float = 0.0
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    has_video: bool = False
    has_audio: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    bitrate_bps: int = 0


def find_ffmpeg_tools(
    ffmpeg_path: str = "",
    ffprobe_path: str = "",
) -> tuple[str | None, str | None]:
    """Locate ffmpeg and ffprobe binaries from explicit config or system PATH."""
    ffmpeg_bin: str | None = None
    if ffmpeg_path and Path(ffmpeg_path).is_file():
        ffmpeg_bin = str(Path(ffmpeg_path))
    else:
        ffmpeg_bin = shutil.which("ffmpeg")

    ffprobe_bin: str | None = None
    if ffprobe_path and Path(ffprobe_path).is_file():
        ffprobe_bin = str(Path(ffprobe_path))
    else:
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin is None and ffmpeg_bin is not None:
            sibling = Path(ffmpeg_bin).with_name(
                "ffprobe.exe" if ffmpeg_bin.lower().endswith(".exe") else "ffprobe"
            )
            if sibling.is_file():
                ffprobe_bin = str(sibling)

    return ffmpeg_bin, ffprobe_bin


def _create_media_workdir(
    base_dir: str | Path | None = None,
    *,
    prefix: str = "vwatch_",
) -> Path:
    root: str | None = None
    if base_dir:
        base_path = Path(base_dir)
        base_path.mkdir(parents=True, exist_ok=True)
        root = str(base_path)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


@contextmanager
def media_workdir(
    base_dir: str | Path | None = None,
    *,
    prefix: str = "vwatch_",
) -> Iterator[Path]:
    """Create a temporary media working directory and unconditionally remove it on exit."""
    work_path = _create_media_workdir(base_dir=base_dir, prefix=prefix)
    try:
        yield work_path
    finally:
        shutil.rmtree(work_path, ignore_errors=True)


@asynccontextmanager
async def async_media_workdir(
    base_dir: str | Path | None = None,
    *,
    prefix: str = "vwatch_",
) -> AsyncIterator[Path]:
    """Async context-managed temporary workdir ensuring zero stray MP4s/frames on disk."""
    work_path = await asyncio.to_thread(
        _create_media_workdir, base_dir=base_dir, prefix=prefix
    )
    try:
        yield work_path
    finally:
        await asyncio.to_thread(shutil.rmtree, work_path, True)


async def _terminate_process_tree(proc: Any) -> None:
    """Terminate a timed-out subprocess and its entire child process tree."""
    pid = getattr(proc, "pid", None)
    if sys.platform == "win32":
        killed_tree = False
        if isinstance(pid, int) and pid > 0:
            try:
                tk_kwargs: dict[str, Any] = {
                    "stdout": asyncio.subprocess.DEVNULL,
                    "stderr": asyncio.subprocess.DEVNULL,
                }
                flags = _subprocess_creationflags()
                if flags:
                    tk_kwargs["creationflags"] = flags
                tk_proc = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(pid),
                    **tk_kwargs,
                )
                try:
                    wait_fn = getattr(tk_proc, "wait", None)
                    if callable(wait_fn):
                        await asyncio.wait_for(wait_fn(), timeout=5.0)
                    else:
                        await asyncio.wait_for(tk_proc.communicate(), timeout=5.0)
                    killed_tree = tk_proc.returncode == 0
                except asyncio.TimeoutError:
                    try:
                        tk_proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
            except Exception:
                killed_tree = False
        if not killed_tree:
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
        return

    killed_group = False
    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg"):
        try:
            sigkill = getattr(signal, "SIGKILL", 9)
            pgid = os.getpgid(pid) if hasattr(os, "getpgid") else pid
            my_pgid = os.getpgrp() if hasattr(os, "getpgrp") else None
            if my_pgid is not None and pgid == my_pgid:
                killed_group = False
            else:
                os.killpg(pgid, sigkill)
                killed_group = True
        except ProcessLookupError:
            killed_group = True
        except OSError:
            killed_group = False
    if not killed_group:
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass


async def _run_subprocess(
    cmd: list[str],
    *,
    timeout_s: float = 30.0,
    max_concurrency: int | None = None,
) -> tuple[int, bytes, bytes]:
    sem = _get_ffmpeg_semaphore(max_concurrency)
    spawn_kwargs: dict[str, Any] = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if sys.platform == "win32":
        flags = _subprocess_creationflags()
        if flags:
            spawn_kwargs["creationflags"] = flags
    else:
        spawn_kwargs["start_new_session"] = True

    async with sem:
        proc = await asyncio.create_subprocess_exec(*cmd, **spawn_kwargs)
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
        except asyncio.TimeoutError as exc:
            await _terminate_process_tree(proc)
            try:
                await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except Exception:
                pass
            raise MediaExtractionError(
                f"Subprocess timed out after {timeout_s:.1f}s: {cmd[0]}"
            ) from exc
        return proc.returncode or 0, stdout, stderr


def _require_ffprobe(ffprobe_bin: str = "") -> str:
    _, found = find_ffmpeg_tools("", ffprobe_bin)
    if not found:
        raise FFmpegNotFoundError("ffprobe executable not found in config or PATH")
    return found


def _require_ffmpeg(ffmpeg_bin: str = "") -> str:
    found, _ = find_ffmpeg_tools(ffmpeg_bin, "")
    if not found:
        raise FFmpegNotFoundError("ffmpeg executable not found in config or PATH")
    return found


async def mux_dash_streams(
    video_path: str | Path,
    audio_path: str | Path | None,
    dst_path: str | Path,
    *,
    ffmpeg_bin: str = "",
    timeout_s: float = 45.0,
) -> Path:
    """Remux Bilibili DASH video + optional audio streams into a single MP4 with `-c copy`."""
    v_src = Path(video_path)
    dst = Path(dst_path)
    if not v_src.is_file():
        raise MediaExtractionError(f"DASH video stream not found: {v_src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    binary = _require_ffmpeg(ffmpeg_bin)

    cmd: list[str] = [binary, "-y", "-i", str(v_src)]
    a_src = Path(audio_path) if audio_path is not None else None
    if a_src is not None and a_src.is_file() and a_src.stat().st_size > 0:
        cmd.extend(["-i", str(a_src), "-c", "copy", "-movflags", "+faststart", str(dst)])
    else:
        cmd.extend(["-c", "copy", "-an", "-movflags", "+faststart", str(dst)])

    rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    if rc != 0 or not dst.is_file() or dst.stat().st_size == 0:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        dst.unlink(missing_ok=True)
        raise MediaExtractionError(f"DASH mux failed (rc={rc}): {err_text[:300]}")
    return dst


async def probe_video(
    path: str | Path,
    *,
    ffprobe_bin: str = "",
    timeout_s: float = 15.0,
) -> VideoProbeInfo:
    """Inspect video duration, dimensions, codecs, size, and audio presence via ffprobe."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MediaExtractionError(f"Video file does not exist: {file_path}")
    binary = _require_ffprobe(ffprobe_bin)
    cmd = [
        binary,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    rc, stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    if rc != 0:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        raise MediaExtractionError(f"ffprobe failed (rc={rc}): {err_text[:300]}")

    try:
        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise MediaExtractionError(f"ffprobe returned invalid JSON: {exc}") from exc

    fmt: dict[str, Any] = data.get("format") or {}
    streams: list[dict[str, Any]] = data.get("streams") or []

    info = VideoProbeInfo(size_bytes=file_path.stat().st_size)
    try:
        info.duration_s = max(0.0, float(fmt.get("duration") or 0.0))
    except (TypeError, ValueError):
        info.duration_s = 0.0
    try:
        info.bitrate_bps = max(0, int(fmt.get("bit_rate") or 0))
    except (TypeError, ValueError):
        info.bitrate_bps = 0

    for stream in streams:
        codec_type = str(stream.get("codec_type") or "").lower()
        if codec_type == "video" and not info.has_video:
            info.has_video = True
            info.video_codec = str(stream.get("codec_name") or "").lower()
            try:
                info.width = int(stream.get("width") or 0)
                info.height = int(stream.get("height") or 0)
            except (TypeError, ValueError):
                pass
            if info.duration_s <= 0.0:
                try:
                    info.duration_s = max(0.0, float(stream.get("duration") or 0.0))
                except (TypeError, ValueError):
                    pass
        elif codec_type == "audio" and not info.has_audio:
            info.has_audio = True
            info.audio_codec = str(stream.get("codec_name") or "").lower()

    return info


def _resolve_pass2_fs_limit_bytes(
    target_bytes: int,
    *,
    max_encoded_bytes: int | None = None,
) -> int:
    """Compute the Pass-2 safety `-fs` hard limit in raw bytes.

    - When `max_encoded_bytes` is provided (> 0), derives the raw limit from the Base64 cap.
    - When `max_encoded_bytes` is None and `target_bytes` exceeds the default inline raw cap
      (e.g. direct raw upload via Files API where Base64 inline limits do not apply), respects
      `target_bytes` directly instead of truncating to the 24 MiB inline ceiling.
    """
    if max_encoded_bytes is not None and max_encoded_bytes > 0:
        eff_encoded_cap = int(max_encoded_bytes)
    elif target_bytes > 0:
        default_inline_max_raw = (DEFAULT_INLINE_VIDEO_MAX_ENCODED_BYTES * 3) // 4
        if int(target_bytes) > default_inline_max_raw:
            return max(1, int(int(target_bytes) * 0.96))
        target_encoded = ((int(target_bytes) + 2) // 3) * 4
        target_cap = int(target_encoded * _INLINE_VIDEO_TARGET_HEADROOM_RATIO)
        eff_encoded_cap = min(
            DEFAULT_INLINE_VIDEO_MAX_ENCODED_BYTES,
            max(target_encoded, target_cap),
        )
    else:
        eff_encoded_cap = DEFAULT_INLINE_VIDEO_MAX_ENCODED_BYTES
    max_raw_for_cap = (eff_encoded_cap * 3) // 4
    raw_fuse = int(max_raw_for_cap * 0.96)
    if target_bytes > 0 and max_raw_for_cap >= int(target_bytes):
        return max(int(target_bytes), raw_fuse)
    return max(1, raw_fuse)


async def compress_for_native_video(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    target_bytes: int = 9_500_000,
    max_duration_s: float = 120.0,
    max_encoded_bytes: int | None = None,
    allow_hevc_passthrough: bool = False,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 90.0,
) -> Path:
    """Scale/re-encode MP4 cleanly if larger than target_bytes or longer than max_duration_s."""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise MediaExtractionError(f"Source video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    needs_trim = probe.duration_s > max_duration_s > 0
    encoded_probe_bytes = ((max(0, probe.size_bytes) + 2) // 3) * 4
    needs_shrink = (probe.size_bytes > target_bytes > 0) or (
        max_encoded_bytes is not None
        and max_encoded_bytes > 0
        and encoded_probe_bytes > max_encoded_bytes
    )
    allowed_codecs = (
        _HEVC_PASSTHROUGH_CODECS if allow_hevc_passthrough else _H264_PASSTHROUGH_CODECS
    )
    is_mp4_passthrough = (
        src.suffix.lower() == ".mp4" and probe.video_codec.lower() in allowed_codecs
    )

    if not needs_trim and not needs_shrink and is_mp4_passthrough:
        if src.resolve() != dst.resolve():
            await asyncio.to_thread(shutil.copy2, src, dst)
        return dst

    binary = _require_ffmpeg(ffmpeg_bin)
    if max_duration_s > 0:
        eff_duration = (
            min(probe.duration_s, max_duration_s)
            if probe.duration_s > 0
            else max_duration_s
        )
    else:
        eff_duration = probe.duration_s if probe.duration_s > 0 else 60.0
    eff_duration = max(1.0, eff_duration)
    is_long_encode = eff_duration > 300.0
    if not probe.has_audio:
        audio_bps = 0
        audio_ar = "24000"
        audio_kbps = "48k"
    elif eff_duration > 900.0:
        audio_bps = 24_000
        audio_ar = "16000"
        audio_kbps = "24k"
    elif is_long_encode:
        audio_bps = 32_000
        audio_ar = "16000"
        audio_kbps = "32k"
    else:
        audio_bps = 48_000
        audio_ar = "24000"
        audio_kbps = "48k"

    if is_long_encode:
        passes: list[tuple[float, int, str, int | None]] = [
            (0.84, 360, "32", 4 if eff_duration <= 900.0 else 2),
            (0.68, 288, "35", 2 if eff_duration <= 900.0 else 1),
        ]
        eff_timeout_s = max(float(timeout_s), 180.0)
    else:
        passes = [
            (0.84, 720, "28", None),
            (0.68, 480, "32", None),
        ]
        eff_timeout_s = float(timeout_s)

    pass2_fs_limit = _resolve_pass2_fs_limit_bytes(
        target_bytes,
        max_encoded_bytes=max_encoded_bytes,
    )
    last_stderr = ""
    best_valid: tuple[int, Path] | None = None
    temp_paths: list[Path] = []
    suffix = dst.suffix or ".mp4"
    try:
        for pass_idx, (safety_factor, max_dim, crf, target_fps) in enumerate(
            passes, start=1
        ):
            pass_tmp = dst.with_name(f"{dst.stem}.pass{pass_idx}{suffix}")
            temp_paths.append(pass_tmp)
            target_total_bps = int((target_bytes * 8 * safety_factor) / eff_duration)
            if is_long_encode:
                video_bps = max(24_000, min(900_000, target_total_bps - audio_bps))
                max_edge = max_dim if video_bps >= 80_000 else min(max_dim, 288)
            else:
                video_bps = max(140_000, min(1_800_000, target_total_bps - audio_bps))
                max_edge = max_dim if video_bps >= 420_000 else min(max_dim, 540)
            scale_filter = (
                f"scale='if(gt(iw,ih),min(iw,{max_edge}),-2)':"
                f"'if(gt(iw,ih),-2,min(ih,{max_edge}))'"
            )
            vf_expr = f"fps={target_fps},{scale_filter}" if target_fps else scale_filter
            cmd: list[str] = [
                binary,
                "-y",
                "-i",
                str(src),
            ]
            if max_duration_s > 0:
                cmd.extend(["-t", f"{max_duration_s:.2f}"])
            cmd.extend(
                [
                    "-vf",
                    vf_expr,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    crf,
                    "-maxrate",
                    f"{video_bps}",
                    "-bufsize",
                    f"{video_bps}",
                    "-movflags",
                    "+faststart",
                ]
            )
            if probe.has_audio:
                cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", audio_ar, "-b:a", audio_kbps])
            else:
                cmd.append("-an")
            if pass_idx == len(passes) and pass2_fs_limit > 0:
                cmd.extend(["-fs", str(pass2_fs_limit)])
            cmd.append(str(pass_tmp))

            rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=eff_timeout_s)
            last_stderr = stderr.decode("utf-8", errors="replace").strip()
            if rc != 0 or not pass_tmp.is_file() or pass_tmp.stat().st_size == 0:
                pass_tmp.unlink(missing_ok=True)
                continue
            out_size = pass_tmp.stat().st_size
            if best_valid is None or out_size < best_valid[0]:
                best_valid = (out_size, pass_tmp)
            if out_size <= target_bytes:
                os.replace(pass_tmp, dst)
                return dst

        if best_valid is not None and best_valid[1].is_file():
            os.replace(best_valid[1], dst)
            return dst
    finally:
        for tp in temp_paths:
            if tp != dst:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass

    raise MediaExtractionError(
        f"Failed to compress video {src.name}: {last_stderr[:300]}"
    )


def plan_hybrid_timestamps(
    duration_s: float,
    *,
    target_frames: int = 8,
    scene_timestamps: list[float] | None = None,
) -> list[float]:
    """Combine mandatory first/last frames + scene cuts + uniform sampling."""
    n = max(1, int(target_frames))
    dur = max(0.0, float(duration_s))
    if dur <= 0.4 or n == 1:
        return [round(min(0.1, dur * 0.25), 3)]

    first_ts = round(min(0.25, dur * 0.05), 3)
    last_ts = round(max(first_ts + 0.1, dur - min(0.35, dur * 0.05)), 3)
    if last_ts >= dur:
        last_ts = round(max(0.0, dur - 0.05), 3)

    selected: list[float] = [first_ts]
    if n >= 2 and last_ts > first_ts:
        selected.append(last_ts)

    if n <= 2:
        return sorted(selected)

    min_gap = max(0.3, dur / (n * 2.4))

    def _is_far_enough(ts: float) -> bool:
        return all(abs(ts - existing) >= min_gap for existing in selected)

    middle_slots = n - len(selected)
    max_scene_budget = max(1, middle_slots // 2)
    scene_added = 0
    for raw_ts in sorted(scene_timestamps or ()):
        ts = round(float(raw_ts), 3)
        if first_ts < ts < last_ts and _is_far_enough(ts):
            selected.append(ts)
            scene_added += 1
            if scene_added >= max_scene_budget or len(selected) >= n:
                break

    remaining = n - len(selected)
    if remaining > 0:
        span = last_ts - first_ts
        step = span / (remaining + 1)
        for idx in range(1, remaining + 1):
            ts = round(first_ts + step * idx, 3)
            if _is_far_enough(ts):
                selected.append(ts)

    while len(selected) < n:
        selected.sort()
        best_gap = -1.0
        best_mid = None
        for a, b in zip(selected, selected[1:]):
            gap = b - a
            if gap > best_gap:
                best_gap = gap
                best_mid = round((a + b) / 2.0, 3)
        if best_mid is None or best_gap < 0.05 or best_mid in selected:
            break
        selected.append(best_mid)

    return sorted(selected[:n])


async def detect_scene_timestamps(
    video_path: str | Path,
    *,
    threshold: float = 0.28,
    max_scenes: int = 16,
    ffmpeg_bin: str = "",
    timeout_s: float = 20.0,
) -> list[float]:
    """Detect scene-change timestamps via FFmpeg pre-downsampled select+showinfo (FFmpeg 5.1–8.x compatible)."""
    binary = _require_ffmpeg(ffmpeg_bin)
    cmd = [
        binary,
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        f"fps=2,scale=320:-2,select='gt(scene,{threshold:.2f})',showinfo",
        "-fps_mode",
        "vfr",
        "-f",
        "null",
        "-",
    ]
    try:
        rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    except MediaExtractionError as exc:
        logger.debug("Scene detection skipped (%s: %s)", type(exc).__name__, exc)
        return []
    if rc != 0:
        return []
    text = stderr.decode("utf-8", errors="replace")
    all_timestamps: list[float] = []
    for match in _PTS_TIME_RE.finditer(text):
        try:
            ts = float(match.group(1))
        except ValueError:
            continue
        if math.isfinite(ts) and ts >= 0.0:
            all_timestamps.append(ts)
    cap = max(1, int(max_scenes))
    if len(all_timestamps) <= cap:
        return all_timestamps
    # Evenly sample across the full video timeline instead of keeping only the earliest cuts.
    step = (len(all_timestamps) - 1) / float(cap - 1) if cap > 1 else 0.0
    return [all_timestamps[round(i * step)] for i in range(cap)]


def build_contact_sheet(
    frame_paths: list[Path],
    out_path: str | Path,
    *,
    labels: list[str] | None = None,
    tile_max_edge: int = 480,
    jpeg_quality: int = 85,
) -> Path:
    """Tile extracted frames into a labeled 2x2 or 3x3 Pillow contact sheet JPEG."""
    if not frame_paths:
        raise MediaExtractionError("Cannot build contact sheet from 0 frames")

    count = len(frame_paths)
    cols = 2 if count <= 4 else 3 if count <= 9 else 4
    rows = math.ceil(count / cols)
    pad = 8
    header_h = 22

    loaded: list[Image.Image] = []
    try:
        for fp in frame_paths:
            with Image.open(fp) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((tile_max_edge, tile_max_edge), Image.Resampling.LANCZOS)
                loaded.append(rgb)

        tile_w = max(im.width for im in loaded)
        tile_h = max(im.height for im in loaded)
        cell_h = tile_h + header_h

        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = rows * cell_h + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 18, 22))
        draw = ImageDraw.Draw(canvas)

        for idx, im in enumerate(loaded):
            row = idx // cols
            col = idx % cols
            x0 = pad + col * (tile_w + pad)
            y0 = pad + row * (cell_h + pad)
            label = labels[idx] if labels and idx < len(labels) else f"F{idx + 1}"
            draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(32, 34, 42))
            draw.text((x0 + 6, y0 + 4), label, fill=(240, 240, 245))
            fitted = ImageOps.pad(
                im, (tile_w, tile_h), color=(10, 10, 12), centering=(0.5, 0.5)
            )
            canvas.paste(fitted, (x0, y0 + header_h))

        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
        return dst
    finally:
        for im in loaded:
            try:
                im.close()
            except Exception:
                pass


def _load_grayscale_thumbnail(
    img_or_path: str | Path | Image.Image,
    size: tuple[int, int],
) -> Image.Image:
    if isinstance(img_or_path, Image.Image):
        return img_or_path.convert("L").resize(size, Image.Resampling.BILINEAR)
    with Image.open(img_or_path) as im:
        return im.convert("L").resize(size, Image.Resampling.BILINEAR)


def compute_frame_luma_stats(
    img_or_path: str | Path | Image.Image,
) -> tuple[float, float]:
    """Return `(mean_luma, stddev_luma)` on a downsampled grayscale view of a frame."""
    thumb = _load_grayscale_thumbnail(img_or_path, (64, 64))
    try:
        stat = ImageStat.Stat(thumb)
        return float(stat.mean[0]), float(stat.stddev[0])
    finally:
        thumb.close()


def is_solid_or_black_frame(
    img_or_path: str | Path | Image.Image,
    *,
    min_stddev: float = 7.0,
    min_dark_luma: float = 12.0,
    min_dark_stddev: float = 12.0,
) -> bool:
    """Return True if a frame is near-black, fade-to-white, or low-variance solid color."""
    try:
        mean_luma, stddev_luma = compute_frame_luma_stats(img_or_path)
    except Exception:
        return False
    if stddev_luma < min_stddev:
        return True
    if mean_luma < min_dark_luma and stddev_luma < min_dark_stddev:
        return True
    return False


def frame_difference_score(
    img_or_path_a: str | Path | Image.Image,
    img_or_path_b: str | Path | Image.Image,
) -> float:
    """Compute Mean Absolute Difference (0..255) between two frames on a 32x32 grayscale grid."""
    a = _load_grayscale_thumbnail(img_or_path_a, (32, 32))
    b = _load_grayscale_thumbnail(img_or_path_b, (32, 32))
    try:
        px_a = a.tobytes()
        px_b = b.tobytes()
        if not px_a or len(px_a) != len(px_b):
            return 255.0
        total = sum(abs(x - y) for x, y in zip(px_a, px_b))
        return total / float(len(px_a))
    finally:
        a.close()
        b.close()


def frames_are_near_duplicate(
    img_or_path_a: str | Path | Image.Image,
    img_or_path_b: str | Path | Image.Image,
    *,
    max_mad: float = 5.5,
) -> bool:
    """Return True when two frames are visually near-identical."""
    try:
        return frame_difference_score(img_or_path_a, img_or_path_b) <= float(max_mad)
    except Exception:
        return False


def filter_and_dedupe_keyframes(
    frame_paths: list[Path],
    *,
    min_keep: int = 1,
    max_frames: int | None = None,
    filter_solid: bool = True,
    dedupe: bool = True,
    max_mad: float = 5.5,
    unlink_dropped: bool = False,
) -> list[Path]:
    """Discard near-black/solid frames and consecutive near-duplicates while guaranteeing min_keep."""
    if not frame_paths:
        return []

    kept: list[Path] = []
    dropped: list[Path] = []
    best_fallback: tuple[float, Path] | None = None

    for fp in frame_paths:
        if filter_solid:
            try:
                mean_luma, stddev_luma = compute_frame_luma_stats(fp)
            except Exception:
                mean_luma, stddev_luma = 128.0, 50.0
            if best_fallback is None or stddev_luma > best_fallback[0]:
                best_fallback = (stddev_luma, fp)
            if stddev_luma < 7.0 or (mean_luma < 12.0 and stddev_luma < 12.0):
                dropped.append(fp)
                continue

        if dedupe and kept and frames_are_near_duplicate(kept[-1], fp, max_mad=max_mad):
            dropped.append(fp)
            continue

        kept.append(fp)

    if len(kept) < min_keep:
        if not kept and best_fallback is not None:
            kept.append(best_fallback[1])
            dropped = [p for p in dropped if p != best_fallback[1]]
        for fp in list(dropped):
            if len(kept) >= min_keep:
                break
            if fp not in kept:
                kept.append(fp)
                dropped.remove(fp)

    if max_frames is not None and max_frames > 0 and len(kept) > max_frames:
        if max_frames == 1:
            selected = [kept[0]]
        else:
            step = (len(kept) - 1) / float(max_frames - 1)
            indices = sorted({round(i * step) for i in range(max_frames)})
            selected = [kept[i] for i in indices]
        selected_set = set(selected)
        for fp in kept:
            if fp not in selected_set:
                dropped.append(fp)
        kept = selected

    if unlink_dropped:
        kept_set = set(kept)
        for fp in dropped:
            if fp not in kept_set:
                try:
                    fp.unlink(missing_ok=True)
                except OSError:
                    pass

    return kept


def _plan_uniform_timestamps(
    duration_s: float,
    *,
    count: int,
    exclude: list[float] | None = None,
    min_gap: float = 0.3,
) -> list[float]:
    n = max(1, int(count))
    dur = max(0.0, float(duration_s))
    if dur <= 0.4:
        return [round(min(0.1, dur * 0.25), 3)]

    first_ts = round(min(0.25, dur * 0.05), 3)
    last_ts = round(max(first_ts + 0.1, dur - min(0.35, dur * 0.05)), 3)
    if last_ts >= dur:
        last_ts = round(max(0.0, dur - 0.05), 3)

    existing = list(exclude or ())
    if n == 1:
        cand = round((first_ts + last_ts) / 2.0, 3)
        return [cand]

    span = max(0.0, last_ts - first_ts)
    result: list[float] = []
    # Sample evenly across [first_ts, last_ts], skipping points too close to `exclude`.
    grid_size = n + len(existing) + 2
    for idx in range(grid_size):
        ts = round(first_ts + (span * idx / max(1, grid_size - 1)), 3)
        if all(abs(ts - prev) >= min_gap for prev in existing) and all(
            abs(ts - chosen) >= min_gap for chosen in result
        ):
            result.append(ts)
            if len(result) >= n:
                break
    return sorted(result)


async def extract_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    target_frames: int = 8,
    max_edge: int = 768,
    contact_sheet: bool = False,
    prefer_scene_cuts: bool = True,
    scene_threshold: float = 0.28,
    filter_solid_frames: bool = True,
    deduplicate_frames: bool = True,
    max_duplicate_mad: float = 5.5,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 45.0,
) -> list[Path]:
    """Extract keyframes with scene-cut detection, solid/black filtering, dedup, and uniform fallback."""
    src = Path(video_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    n_target = max(1, int(target_frames))

    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    binary = _require_ffmpeg(ffmpeg_bin)

    scene_ts: list[float] = []
    if prefer_scene_cuts and probe.duration_s >= 2.0 and n_target > 2:
        scene_ts = await detect_scene_timestamps(
            src,
            threshold=scene_threshold,
            max_scenes=max(16, n_target * 3),
            ffmpeg_bin=binary,
            timeout_s=min(20.0, timeout_s),
        )

    # Oversample slightly when filtering/dedup is active so discarded frames don't leave gaps.
    oversample_count = (
        min(n_target + 4, max(n_target, int(math.ceil(n_target * 1.4))))
        if (filter_solid_frames or deduplicate_frames) and probe.duration_s >= 3.0 and n_target > 2
        else n_target
    )

    if prefer_scene_cuts:
        timestamps = plan_hybrid_timestamps(
            probe.duration_s,
            target_frames=oversample_count,
            scene_timestamps=scene_ts,
        )
    else:
        timestamps = plan_hybrid_timestamps(
            probe.duration_s,
            target_frames=oversample_count,
            scene_timestamps=None,
        )

    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{max_edge}),-2)':"
        f"'if(gt(iw,ih),-2,min(ih,{max_edge}))'"
    )
    per_frame_timeout = max(8.0, timeout_s / max(1, len(timestamps)))

    async def _extract_at(ts_list: list[float], start_idx: int) -> list[tuple[float, Path]]:
        pairs: list[tuple[float, Path]] = []
        for offset, ts in enumerate(ts_list):
            idx = start_idx + offset
            out_file = target_dir / f"frame_{idx:02d}_t{int(round(ts)):03d}s.jpg"
            cmd = [
                binary,
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(src),
                "-frames:v",
                "1",
                "-vf",
                scale_filter,
                "-q:v",
                "3",
                str(out_file),
            ]
            rc, _stdout, _stderr = await _run_subprocess(cmd, timeout_s=per_frame_timeout)
            if rc == 0 and out_file.is_file() and out_file.stat().st_size > 0:
                pairs.append((ts, out_file))
        return pairs

    extracted_pairs = await _extract_at(timestamps, start_idx=1)
    attempted_ts = list(timestamps)
    ts_by_path: dict[Path, float] = {fp: ts for ts, fp in extracted_pairs}
    raw_paths = [fp for _ts, fp in extracted_pairs]

    if raw_paths and (filter_solid_frames or deduplicate_frames):
        kept_paths = filter_and_dedupe_keyframes(
            raw_paths,
            min_keep=1,
            max_frames=None,
            filter_solid=filter_solid_frames,
            dedupe=deduplicate_frames,
            max_mad=max_duplicate_mad,
            unlink_dropped=True,
        )
    else:
        kept_paths = list(raw_paths)

    # Safe uniform fill whenever scene-cut sampling / filtering yielded fewer than target_frames.
    if len(kept_paths) < n_target and probe.duration_s > 0.5:
        deficit = n_target - len(kept_paths)
        min_gap = max(0.25, probe.duration_s / max(6.0, n_target * 3.0))
        fill_ts = _plan_uniform_timestamps(
            probe.duration_s,
            count=deficit + 2,
            exclude=attempted_ts,
            min_gap=min_gap,
        )
        if fill_ts:
            fill_pairs = await _extract_at(fill_ts, start_idx=len(attempted_ts) + 1)
            for ts, fp in fill_pairs:
                ts_by_path[fp] = ts
            fill_paths = [fp for _ts, fp in fill_pairs]
            if fill_paths:
                combined = sorted(
                    [*kept_paths, *fill_paths],
                    key=lambda p: ts_by_path.get(p, 0.0),
                )
                if filter_solid_frames or deduplicate_frames:
                    kept_paths = filter_and_dedupe_keyframes(
                        combined,
                        min_keep=min(len(combined), max(1, len(kept_paths))),
                        max_frames=n_target,
                        filter_solid=filter_solid_frames,
                        dedupe=deduplicate_frames,
                        max_mad=max_duplicate_mad,
                        unlink_dropped=True,
                    )
                else:
                    kept_paths = combined[:n_target]

    if len(kept_paths) > n_target:
        kept_paths = filter_and_dedupe_keyframes(
            kept_paths,
            min_keep=1,
            max_frames=n_target,
            filter_solid=False,
            dedupe=False,
            unlink_dropped=True,
        )

    if not kept_paths:
        fallback_file = target_dir / "frame_01_t000s.jpg"
        cmd = [
            binary,
            "-y",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-vf",
            scale_filter,
            "-q:v",
            "3",
            str(fallback_file),
        ]
        rc, _stdout, _stderr = await _run_subprocess(cmd, timeout_s=15.0)
        if rc == 0 and fallback_file.is_file() and fallback_file.stat().st_size > 0:
            kept_paths.append(fallback_file)
            ts_by_path[fallback_file] = 0.0

    if not kept_paths:
        raise MediaExtractionError(f"FFmpeg extracted 0 keyframes from {src.name}")

    kept_paths.sort(key=lambda p: ts_by_path.get(p, 0.0))
    labels = [
        f"F{idx} t={ts_by_path.get(fp, 0.0):.1f}s"
        for idx, fp in enumerate(kept_paths, start=1)
    ]

    if contact_sheet and len(kept_paths) > 1:
        sheet_path = build_contact_sheet(
            kept_paths,
            target_dir / "contact_sheet.jpg",
            labels=labels,
            tile_max_edge=max(256, min(max_edge, 512)),
        )
        for fp in kept_paths:
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        return [sheet_path]

    return kept_paths


async def extract_hybrid_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    target_frames: int = 8,
    max_edge: int = 768,
    contact_sheet: bool = False,
    prefer_scene_cuts: bool = True,
    scene_threshold: float = 0.28,
    filter_solid_frames: bool = True,
    deduplicate_frames: bool = True,
    max_duplicate_mad: float = 5.5,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 45.0,
) -> list[Path]:
    """Extract keyframes using scene-change awareness + uniform fill + solid/duplicate filtering."""
    return await extract_keyframes(
        video_path,
        out_dir,
        target_frames=target_frames,
        max_edge=max_edge,
        contact_sheet=contact_sheet,
        prefer_scene_cuts=prefer_scene_cuts,
        scene_threshold=scene_threshold,
        filter_solid_frames=filter_solid_frames,
        deduplicate_frames=deduplicate_frames,
        max_duplicate_mad=max_duplicate_mad,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        timeout_s=timeout_s,
    )


async def extract_segment_for_inspection(
    video_path: str | Path,
    out_path: str | Path,
    *,
    start_s: float,
    end_s: float,
    target_bytes: int = 8_000_000,
    max_segment_s: float = 180.0,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 60.0,
) -> Path:
    """Slice and compress a video segment (clamped to <= 180s) for targeted re-inspection."""
    src = Path(video_path)
    dst = Path(out_path)
    if not src.is_file():
        raise MediaExtractionError(f"Source video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    probe: VideoProbeInfo | None = None
    try:
        probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    except MediaExtractionError:
        probe = None

    max_len = min(180.0, max(1.0, float(max_segment_s)))
    clamped_start = max(0.0, float(start_s))
    requested_end = float(end_s)
    if probe is not None and probe.duration_s > 0:
        if clamped_start >= probe.duration_s:
            clamped_start = max(0.0, probe.duration_s - 1.0)
        if requested_end > probe.duration_s:
            requested_end = probe.duration_s

    raw_dur = requested_end - clamped_start
    if raw_dur <= 0.0:
        raw_dur = min(10.0, (probe.duration_s - clamped_start) if (probe and probe.duration_s > clamped_start) else 10.0)
    seg_duration = max(1.0, min(max_len, raw_dur))

    binary = _require_ffmpeg(ffmpeg_bin)
    has_audio = probe.has_audio if probe is not None else True
    audio_bps = 48_000 if has_audio else 0
    cap_bytes = max(512_000, int(target_bytes))

    passes = [
        (0.84, 720, "28"),
        (0.66, 480, "32"),
    ]
    last_stderr = ""
    best_valid: tuple[int, Path] | None = None
    temp_paths: list[Path] = []
    suffix = dst.suffix or ".mp4"
    try:
        for pass_idx, (safety_factor, max_dim, crf) in enumerate(passes, start=1):
            pass_tmp = dst.with_name(f"{dst.stem}.pass{pass_idx}{suffix}")
            temp_paths.append(pass_tmp)
            target_total_bps = int((cap_bytes * 8 * safety_factor) / seg_duration)
            video_bps = max(140_000, min(1_800_000, target_total_bps - audio_bps))
            max_edge = max_dim if video_bps >= 420_000 else min(max_dim, 540)
            scale_filter = (
                f"scale='if(gt(iw,ih),min(iw,{max_edge}),-2)':"
                f"'if(gt(iw,ih),-2,min(ih,{max_edge}))'"
            )
            cmd: list[str] = [
                binary,
                "-y",
                "-ss",
                f"{clamped_start:.3f}",
                "-i",
                str(src),
                "-t",
                f"{seg_duration:.3f}",
                "-vf",
                scale_filter,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                crf,
                "-maxrate",
                f"{video_bps}",
                "-bufsize",
                f"{video_bps * 2}",
                "-movflags",
                "+faststart",
            ]
            if has_audio:
                cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "48k"])
            else:
                cmd.append("-an")
            cmd.append(str(pass_tmp))

            rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
            last_stderr = stderr.decode("utf-8", errors="replace").strip()
            if rc != 0 or not pass_tmp.is_file() or pass_tmp.stat().st_size == 0:
                pass_tmp.unlink(missing_ok=True)
                continue
            out_size = pass_tmp.stat().st_size
            if best_valid is None or out_size < best_valid[0]:
                best_valid = (out_size, pass_tmp)
            if out_size <= cap_bytes:
                os.replace(pass_tmp, dst)
                return dst

        if best_valid is not None and best_valid[1].is_file():
            os.replace(best_valid[1], dst)
            return dst
    finally:
        for tp in temp_paths:
            if tp != dst:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass

    dst.unlink(missing_ok=True)
    raise MediaExtractionError(
        f"Failed to extract inspection segment [{clamped_start:.1f}s..{clamped_start + seg_duration:.1f}s] "
        f"from {src.name}: {last_stderr[:300]}"
    )


async def extract_audio_track(
    video_path: str | Path,
    out_path: str | Path,
    *,
    max_duration_s: float = 180.0,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 30.0,
) -> Path | None:
    """Extract a lightweight 16kHz mono 32kbps MP3 audio track, or None if silent."""
    src = Path(video_path)
    dst = Path(out_path)
    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    if not probe.has_audio:
        return None

    binary = _require_ffmpeg(ffmpeg_bin)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [
        binary,
        "-y",
        "-i",
        str(src),
    ]
    if max_duration_s > 0:
        cmd.extend(["-t", f"{max_duration_s:.2f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "32k",
            "-f",
            "mp3",
            str(dst),
        ]
    )
    rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    if rc != 0 or not dst.is_file() or dst.stat().st_size < 128:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        logger.debug("Audio extraction failed for %s: %s", src.name, err_text[:200])
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return dst


def plan_audio_stt_windows(
    duration_s: float,
    *,
    max_window_s: float = 80.0,
    max_windows: int = 3,
) -> list[tuple[float, float]]:
    """Plan up to `max_windows` compact head/mid/tail audio windows (each <= max_window_s) for long-video STT."""
    dur = max(0.0, float(duration_s))
    win = max(10.0, min(80.0, float(max_window_s)))
    cap = max(1, min(3, int(max_windows)))
    if dur <= 0.0:
        return []
    if dur <= win or cap == 1:
        return [(0.0, round(min(dur, win), 2))]
    if cap == 2 or dur <= win * 2.0:
        first_end = round(min(dur, win), 2)
        tail_start = round(max(first_end, dur - win), 2)
        if dur - tail_start < 5.0:
            return [(0.0, first_end)]
        return [(0.0, first_end), (tail_start, round(dur, 2))]

    head = (0.0, round(win, 2))
    tail_start = round(max(head[1], dur - win), 2)
    tail = (tail_start, round(dur, 2))
    mid_center = dur / 2.0
    mid_start = round(max(head[1], min(tail_start - win, mid_center - win / 2.0)), 2)
    mid_end = round(min(tail_start, mid_start + win), 2)

    windows: list[tuple[float, float]] = [head]
    if mid_end - mid_start >= 5.0:
        windows.append((mid_start, mid_end))
    if tail[1] - tail[0] >= 5.0 and tail[0] >= windows[-1][1]:
        windows.append(tail)
    return windows[:cap]


async def extract_audio_windows(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    duration_s: float = 0.0,
    max_window_s: float = 80.0,
    max_windows: int = 3,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 45.0,
) -> list[tuple[float, float, Path]]:
    """Extract up to 3 compact 16kHz mono MP3 audio windows (head/mid/tail) for long-video STT."""
    src = Path(video_path)
    target_dir = Path(out_dir)
    if not src.is_file():
        return []

    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    if not probe.has_audio:
        return []
    eff_dur = probe.duration_s if probe.duration_s > 0 else max(0.0, float(duration_s))
    if eff_dur <= 0.0:
        return []

    windows = plan_audio_stt_windows(
        eff_dur,
        max_window_s=max_window_s,
        max_windows=max_windows,
    )
    if not windows:
        return []

    binary = _require_ffmpeg(ffmpeg_bin)
    target_dir.mkdir(parents=True, exist_ok=True)
    per_win_timeout = max(10.0, timeout_s / max(1, len(windows)))

    extracted: list[tuple[float, float, Path]] = []
    for idx, (w_start, w_end) in enumerate(windows, start=1):
        w_dur = max(1.0, w_end - w_start)
        dst = target_dir / f"stt_win_{idx:02d}_{int(w_start):04d}_{int(w_end):04d}.mp3"
        cmd = [
            binary,
            "-y",
            "-ss",
            f"{w_start:.2f}",
            "-i",
            str(src),
            "-t",
            f"{w_dur:.2f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "32k",
            "-f",
            "mp3",
            str(dst),
        ]
        try:
            rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=per_win_timeout)
        except MediaExtractionError as exc:
            logger.debug(
                "Audio window %s extraction skipped: %s: %s",
                idx,
                type(exc).__name__,
                exc,
            )
            continue
        if rc == 0 and dst.is_file() and dst.stat().st_size >= 128:
            extracted.append((w_start, w_end, dst))
        else:
            err_text = stderr.decode("utf-8", errors="replace").strip()
            logger.debug("Audio window %s failed for %s: %s", idx, src.name, err_text[:160])
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
    return extracted
