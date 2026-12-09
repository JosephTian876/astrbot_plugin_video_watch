"""Unit tests for Windows async runtime cleanup, RSS fallback, FFmpeg semaphore, and async file I/O."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from video_watch.media import extractor as extractor_mod
from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.base import MediaTooLargeError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.providers.douyin import shared_browser as sb_mod
from video_watch.providers.douyin.http_fast import HttpFastTransport
from video_watch.providers.douyin.shared_browser import SharedBrowserManager


def test_full_features_preserved_by_default() -> None:
    """Ensure neither browser capability nor FFmpeg concurrency is neutered."""
    cfg = WatchConfig()
    assert cfg.browser_enabled is True
    assert cfg.max_ffmpeg_concurrency == 2
    assert extractor_mod.DEFAULT_MAX_FFMPEG_CONCURRENCY == 2

    schema_path = Path(__file__).resolve().parent.parent / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["browser"]["items"]["enable_browser_fallback"]["default"] is True
    assert schema["extract"]["items"]["max_ffmpeg_concurrency"]["default"] == 2

    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    req_text = req_path.read_text(encoding="utf-8")
    assert "psutil" in req_text


def test_estimate_rss_mb_stdlib_fallback_without_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When psutil is unavailable, stdlib Win32 GetProcessMemoryInfo (or /proc) still measures real RSS."""
    monkeypatch.setitem(sys.modules, "psutil", None)

    mgr = SharedBrowserManager(WatchConfig(dm_max_rss_mb=256))
    mgr._browser_pid = os.getpid()
    mgr._browser_create_time = sb_mod._get_process_create_time(os.getpid())

    rss_mb = mgr._estimate_rss_mb()
    assert rss_mb > 1.0, f"Expected real RSS > 1MB via stdlib fallback, got {rss_mb}"

    # Verify automatic RSS recycle triggers when threshold is exceeded
    mgr._context = object()
    mgr.config.dm_max_rss_mb = 1
    reason = mgr._should_recycle_locked()
    assert reason.startswith("rss_limit(")

    # Verify PID-reuse guard: mismatched create_time returns 0.0 instead of reading unrelated process
    mgr._browser_create_time = (mgr._browser_create_time or 1000.0) - 9999.0
    assert mgr._estimate_rss_mb() == 0.0


@pytest.mark.asyncio
async def test_reap_browser_pid_async_no_window_and_lifecycle_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_reap_browser_pid must be async non-blocking, use CREATE_NO_WINDOW on Win32, and guard PID reuse."""
    # Ensure synchronous subprocess.run is NEVER invoked
    def _forbidden_run(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Synchronous subprocess.run must never be called in _reap_browser_pid")

    monkeypatch.setattr(subprocess, "run", _forbidden_run)

    spawn_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.waited = False

        async def wait(self) -> int:
            self.waited = True
            return 0

        def kill(self) -> None:
            return None

    async def _fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        spawn_calls.append((args, kwargs))
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(sb_mod.sys, "platform", "win32")

    # Case 1: Process already exited cleanly -> skip taskkill completely
    monkeypatch.setattr(sb_mod, "_is_same_process_alive", lambda _pid, _ct: False)
    mgr = SharedBrowserManager(WatchConfig())
    mgr._browser_pid = 999999
    mgr._browser_create_time = 12345.0
    await mgr._reap_browser_pid()
    assert spawn_calls == []
    assert mgr._browser_pid is None
    assert mgr._browser_create_time is None

    # Case 2: Process still alive & same create_time -> async taskkill with CREATE_NO_WINDOW
    monkeypatch.setattr(sb_mod, "_is_same_process_alive", lambda _pid, _ct: True)
    mgr._browser_pid = 888888
    mgr._browser_create_time = 12345.0
    await mgr._reap_browser_pid()
    assert len(spawn_calls) == 1
    cmd_args, cmd_kwargs = spawn_calls[0]
    assert cmd_args == ("taskkill", "/PID", "888888", "/T", "/F")
    assert cmd_kwargs["creationflags"] == int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    assert mgr._browser_pid is None


@pytest.mark.asyncio
async def test_extractor_subprocess_semaphore_and_create_no_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_subprocess enforces configurable concurrency (default 2) and sets CREATE_NO_WINDOW on Win32."""
    prev_limit = extractor_mod.get_ffmpeg_concurrency()
    extractor_mod.configure_ffmpeg_concurrency(2)

    active = 0
    peak = 0
    captured_kwargs: list[dict[str, Any]] = []

    class _SlowProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1
            return b"ok", b""

        def kill(self) -> None:
            return None

    async def _fake_exec(*_args: Any, **kwargs: Any) -> _SlowProc:
        captured_kwargs.append(kwargs)
        return _SlowProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    try:
        # 6 concurrent invocations under default limit=2 must cap active peak at 2
        results = await asyncio.gather(
            *(extractor_mod._run_subprocess(["ffmpeg", "-version"]) for _ in range(6))
        )
        assert len(results) == 6
        assert peak == 2

        if sys.platform == "win32":
            expected_flag = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
            assert all(kw.get("creationflags") == expected_flag for kw in captured_kwargs)

        # Dynamically increasing concurrency to 3 allows peak of 3
        peak = 0
        extractor_mod.configure_ffmpeg_concurrency(3)
        assert extractor_mod.get_ffmpeg_concurrency() == 3
        await asyncio.gather(
            *(extractor_mod._run_subprocess(["ffmpeg", "-version"]) for _ in range(6))
        )
        assert peak == 3
    finally:
        extractor_mod.configure_ffmpeg_concurrency(prev_limit)


@pytest.mark.asyncio
async def test_async_media_workdir_cleans_up_files(tmp_path: Path) -> None:
    created_dir: Path | None = None
    async with extractor_mod.async_media_workdir(tmp_path) as workdir:
        created_dir = workdir
        assert workdir.is_dir()
        (workdir / "sample.mp4").write_bytes(b"0" * 1024)
    assert created_dir is not None
    assert not created_dir.exists()


@pytest.mark.asyncio
async def test_streaming_downloads_buffered_async_and_clean_on_oversize(
    tmp_path: Path,
) -> None:
    big_chunk = b"X" * 100_000
    payload_ok = big_chunk * 4  # 400 KB (> 256 KB flush threshold)

    def handler(request: httpx.Request) -> httpx.Response:
        if "oversize" in str(request.url):
            return httpx.Response(200, content=big_chunk * 6)
        return httpx.Response(200, content=payload_ok)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        # 1. Bilibili CDN stream
        auth = BilibiliAuthManager(tmp_path / "bili", http_client=mock_client)
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=mock_client)
        ok_path = tmp_path / "bili_ok.mp4"
        path_out, total = await bili._stream_cdn_file(
            ["https://cdn.bilivideo.com/ok.mp4"], ok_path, max_bytes=500_000
        )
        assert path_out == ok_path
        assert total == len(payload_ok)
        assert ok_path.read_bytes() == payload_ok

        over_path = tmp_path / "bili_over.mp4"
        with pytest.raises(MediaTooLargeError):
            await bili._stream_cdn_file(
                ["https://cdn.bilivideo.com/oversize.mp4"], over_path, max_bytes=300_000
            )
        assert not over_path.exists()

        # 2. Douyin HTTP fast stream
        dy = HttpFastTransport(WatchConfig(), client=mock_client)
        dy_ok = tmp_path / "dy_ok.mp4"
        await dy._stream_download_file(
            "https://cdn.douyin.test/ok.mp4", dy_ok, max_bytes=500_000
        )
        assert dy_ok.read_bytes() == payload_ok

        dy_over = tmp_path / "dy_over.mp4"
        with pytest.raises(MediaTooLargeError):
            await dy._stream_download_file(
                "https://cdn.douyin.test/oversize.mp4", dy_over, max_bytes=300_000
            )
        assert not dy_over.exists()


@pytest.mark.asyncio
async def test_main_applies_max_ffmpeg_concurrency_on_init_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs

    prev_limit = extractor_mod.get_ffmpeg_concurrency()
    data_dir = tmp_path / "plugin_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_mod = _load_main_with_stubs(monkeypatch, data_dir)

    raw_cfg: dict[str, Any] = {"extract": {"max_ffmpeg_concurrency": 4}}

    class _DummyCtx:
        def get_all_providers(self) -> list[Any]:
            return []

        def get_all_stars(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(_DummyCtx(), raw_cfg)
    await plugin.initialize()
    try:
        assert plugin.watch_config is not None
        assert plugin.watch_config.max_ffmpeg_concurrency == 4
        assert extractor_mod.get_ffmpeg_concurrency() == 4

        raw_cfg["extract"]["max_ffmpeg_concurrency"] = 2
        await plugin.apply_config_update()
        assert plugin.watch_config.max_ffmpeg_concurrency == 2
        assert extractor_mod.get_ffmpeg_concurrency() == 2
    finally:
        await plugin.terminate()
        extractor_mod.configure_ffmpeg_concurrency(prev_limit)


def test_dashboard_and_web_api_validate_max_ffmpeg_concurrency() -> None:
    from video_watch.web.api import _validate_config_value

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")

    assert 'data-cfg="extract.max_ffmpeg_concurrency"' in html
    assert "max_ffmpeg_concurrency: 2" in app_js

    meta = {"type": "int", "default": 2}
    assert _validate_config_value("extract", "max_ffmpeg_concurrency", 1, meta) == 1
    assert _validate_config_value("extract", "max_ffmpeg_concurrency", "8", meta) == 8
    with pytest.raises(ValueError, match="不能小于 1"):
        _validate_config_value("extract", "max_ffmpeg_concurrency", 0, meta)
    with pytest.raises(ValueError, match="不能大于 8"):
        _validate_config_value("extract", "max_ffmpeg_concurrency", 9, meta)
