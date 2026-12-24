"""Stage 2A follow-up hardening tests for PR #52-#58 (P1/P2/P3 fixes)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import httpx
import pytest

import main as plugin_main_mod
from video_watch.companion import room_media
from video_watch.companion.bridge import CompanionBridge
from video_watch.media import extractor as extractor_mod
from video_watch.media import local_cache as local_cache_mod
from video_watch.media import understand as understand_mod
from video_watch.media.extractor import MediaExtractionError, async_media_workdir
from video_watch.media.local_cache import LocalMediaCache, _safe_suffix
from video_watch.media.understand import ANALYSIS_DEPTH_PRESETS, VideoUnderstandingEngine
from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.bilibili import room_playback
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.risk_hub import BilibiliRiskHub
from video_watch.web.api import VideoWatchWebAPI

_PLAY_PARAMS = dict(
    bvid="BV1234567890",
    cid="7",
    qn="80",
    fnver="0",
    fnval="4048",
    fourk="1",
    try_look="1",
)
_MEDIA_URL = "https://synthetic.bilivideo.com/not-fetched"


def _ok_playurl_response(quality: int = 80) -> httpx.Response:
    track = dict(base_url=_MEDIA_URL, id=80, bandwidth=9000)
    return httpx.Response(
        200,
        json={
            "code": 0,
            "data": {
                "quality": quality,
                "dash": {
                    "video": [{**track, "codecs": "avc1"}],
                    "audio": [{**track, "codecs": "mp4a"}],
                },
            },
        },
    )


# ===========================================================================
# 1. #58 P1: LocalMediaCache threading.RLock & lock-free slow copyfile
# ===========================================================================


@pytest.mark.asyncio
async def test_local_media_cache_rlock_concurrent_aput_get_prune_and_lock_outside_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = LocalMediaCache(tmp_path / "cache", max_total_bytes=4096, ttl_seconds=900.0)
    assert isinstance(cache._lock, type(threading.RLock()))

    # 1) Verify shutil.copyfile runs OUTSIDE cache._lock so concurrent reads are not blocked
    seed_src = tmp_path / "seed.mp4"
    seed_src.write_bytes(b"S" * 512)
    seed_cached = cache.put("bilibili:BV_SEED", seed_src)
    assert seed_cached is not None

    slow_src = tmp_path / "slow.mp4"
    slow_src.write_bytes(b"W" * 512)

    entered_copy = threading.Event()
    release_copy = threading.Event()
    orig_copyfile = shutil.copyfile

    def _blocking_copyfile(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(src) == slow_src:
            entered_copy.set()
            assert release_copy.wait(timeout=3.0), "copyfile release timed out"
        return orig_copyfile(src, dst, *args, **kwargs)

    monkeypatch.setattr(local_cache_mod.shutil, "copyfile", _blocking_copyfile)

    aput_task = asyncio.create_task(cache.aput("bilibili:BV_SLOW", slow_src))
    await asyncio.to_thread(entered_copy.wait, 3.0)
    assert entered_copy.is_set()

    # While worker thread is inside shutil.copyfile, main thread MUST acquire cache.get() immediately
    read_result: list[Path | None] = []
    reader_done = threading.Event()

    def _concurrent_reader() -> None:
        read_result.append(cache.get("bilibili:BV_SEED"))
        reader_done.set()

    t_reader = threading.Thread(target=_concurrent_reader, daemon=True)
    t_reader.start()
    assert reader_done.wait(timeout=1.5), "cache.get() was blocked by shutil.copyfile!"
    t_reader.join(timeout=1.0)
    assert read_result == [seed_cached]

    release_copy.set()
    slow_cached = await aput_task
    assert slow_cached is not None and slow_cached.is_file()

    # Restore original copyfile for stress concurrency test
    monkeypatch.setattr(local_cache_mod.shutil, "copyfile", orig_copyfile)

    # 2) Heavy concurrent aput/get/prune/stats stress under tight LRU cap
    srcs = []
    for i in range(16):
        p = tmp_path / f"item_{i}.mp4"
        p.write_bytes(bytes([65 + (i % 26)]) * 700)
        srcs.append(p)

    async def _writer(idx: int) -> None:
        await cache.aput(f"bilibili:BV_STRESS_{idx}", srcs[idx])
        _ = cache.get(f"bilibili:BV_STRESS_{idx}")
        if idx % 3 == 0:
            cache.prune()
        _ = cache.stats()

    await asyncio.gather(*(_writer(i) for i in range(16)))
    snap = cache.stats()
    assert snap["total_bytes"] <= 4096
    with cache._lock:
        actual_sum = sum(entry.size_bytes for entry in cache._entries.values())
        assert snap["total_bytes"] == actual_sum
        assert snap["entries"] == len(cache._entries)

    cache.close()


# ===========================================================================
# 2. #58 P2: get_or_fetch staging isolation on leader cancellation
# ===========================================================================


@pytest.mark.asyncio
async def test_local_media_cache_get_or_fetch_leader_cancel_preserves_follower_and_cleans_staging(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "media_cache"
    # Pre-seed an orphan staging dir to verify startup orphan sweep cleans it
    orphan_dir = cache_dir / ".staging" / "sf_old_crash"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "partial.mp4").write_bytes(b"ORPHAN")

    cache = LocalMediaCache(cache_dir, max_total_bytes=64 * 1024, ttl_seconds=900.0)
    assert not orphan_dir.exists()

    started = asyncio.Event()
    proceed = asyncio.Event()
    fetch_calls = 0
    used_target_dirs: list[Path] = []
    leader_workdir_ref: list[Path] = []

    async def _download(target_dir: Path) -> Path:
        nonlocal fetch_calls
        fetch_calls += 1
        used_target_dirs.append(target_dir)
        started.set()
        await proceed.wait()
        out = target_dir / "clip.mp4"
        out.write_bytes(b"SHARED_VIDEO_PAYLOAD_" * 64)
        return out

    async def _leader() -> tuple[Path, bool]:
        async with async_media_workdir(tmp_path / "work") as wd:
            leader_workdir_ref.append(wd)
            return await cache.get_or_fetch(
                "bilibili:BV_CANCEL_RACE",
                _download,
                suffix=".mp4",
                fallback_dir=wd,
            )

    async def _follower() -> tuple[Path, bool]:
        async with async_media_workdir(tmp_path / "work") as wd:
            return await cache.get_or_fetch(
                "bilibili:BV_CANCEL_RACE",
                _download,
                suffix=".mp4",
                fallback_dir=wd,
            )

    t_leader = asyncio.create_task(_leader())
    await started.wait()
    t_follower = asyncio.create_task(_follower())
    await asyncio.sleep(0.02)

    assert cache.stats()["inflight"] == 1
    assert len(used_target_dirs) == 1
    # Staging dir MUST live under cache_dir/.staging, NOT leader's async_media_workdir
    assert used_target_dirs[0].parent == cache_dir / ".staging"
    assert used_target_dirs[0] != leader_workdir_ref[0]

    # Cancel leader: leader exits async_media_workdir and deletes its own workdir immediately
    t_leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_leader

    assert not leader_workdir_ref[0].exists()
    # Inflight entry MUST remain active while shielded leader_run is still executing
    assert cache.stats()["inflight"] == 1

    # Release download -> follower MUST succeed without FileNotFoundError
    proceed.set()
    follower_path, follower_hit = await t_follower
    assert fetch_calls == 1
    assert follower_hit is True
    assert follower_path.is_file()
    assert follower_path.read_bytes() == b"SHARED_VIDEO_PAYLOAD_" * 64
    assert cache.stats()["inflight"] == 0
    # Isolated staging subdir MUST be cleaned up in _leader_run finally
    assert not used_target_dirs[0].exists()

    # Oversize bypass with staging-aware fetcher moves cleanly to fallback_dir and cleans staging
    tiny_cache = LocalMediaCache(tmp_path / "tiny_cache", max_total_bytes=128, ttl_seconds=900.0)
    fallback_wd = tmp_path / "fb_wd"
    fallback_wd.mkdir()

    async def _dl_huge(target_dir: Path) -> Path:
        p = target_dir / "huge.mp4"
        p.write_bytes(b"H" * 512)
        return p

    huge_path, huge_hit = await tiny_cache.get_or_fetch(
        "bilibili:BV_HUGE_STAGED",
        _dl_huge,
        suffix=".mp4",
        fallback_dir=fallback_wd,
    )
    assert huge_hit is False
    assert huge_path.parent == fallback_wd
    assert huge_path.read_bytes() == b"H" * 512
    staging_root = tiny_cache.cache_dir / ".staging"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []

    cache.close()
    tiny_cache.close()


# ===========================================================================
# 3. #58 P3: _safe_suffix & understand.py Path 2 STT VLM transient failure
# ===========================================================================


def test_local_media_cache_safe_suffix_single_dot_only() -> None:
    assert _safe_suffix(".mp4") == ".mp4"
    assert _safe_suffix("m4a") == ".m4a"
    assert _safe_suffix(" .WEBM ") == ".webm"
    for bad in ("..", "...", ".a.b", "..mp4", "a.b", ".", "", "../evil", "/etc/passwd", ".abcdefghijklm"):
        assert _safe_suffix(bad) == ".mp4", f"Expected fallback .mp4 for {bad!r}"


@pytest.mark.asyncio
async def test_audio_cover_stt_path2_records_transient_provider_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "track.m4a"
    audio_file.write_bytes(b"FAKE_AUDIO_" * 64)

    p_conn = NS(meta=lambda: NS(id="prov_conn", model="gpt-4o", type="openai_chat_completion"), modalities=["text", "image"])
    p_503 = NS(meta=lambda: NS(id="prov_503", model="gpt-4o", type="openai_chat_completion"), modalities=["text", "image"])
    p_ok = NS(meta=lambda: NS(id="prov_ok", model="gpt-4o", type="openai_chat_completion"), modalities=["text", "image"])

    class _Ctx:
        def get_all_providers(self) -> list[Any]:
            return [p_conn, p_503, p_ok]

        def get_provider_by_id(self, pid: str) -> Any | None:
            for p in (p_conn, p_503, p_ok):
                if p.meta().id == pid:
                    return p
            return None

        def get_using_provider(self) -> Any:
            return p_conn

    eng = VideoUnderstandingEngine(_Ctx(), WatchConfig(use_stt_fallback=True))
    recorded: list[tuple[str, bool]] = []

    orig_record = eng._record_provider_transient_failure

    def _spy_record(pid: str, *, immediate: bool = False) -> None:
        recorded.append((pid, immediate))
        orig_record(pid, immediate=immediate)

    monkeypatch.setattr(eng, "_record_provider_transient_failure", _spy_record)
    monkeypatch.setattr(eng, "select_vision_providers", lambda require_audio=False: [] if require_audio else [("prov_conn", p_conn), ("prov_503", p_503), ("prov_ok", p_ok)])

    async def _fake_stt(*_a: Any, **_kw: Any) -> str:
        return "这是一段清晰的钢琴曲解说转录。"

    async def _fake_vlm(pid: str, *_a: Any, **_kw: Any) -> tuple[str, int]:
        if pid == "prov_conn":
            raise ConnectionError("peer closed connection without sending complete message body")
        if pid == "prov_503":
            raise RuntimeError("HTTP 503 service unavailable rate limit")
        return json.dumps({"summary": "钢琴解说总结", "spoken_points": ["介绍肖邦夜曲"]}), 42

    monkeypatch.setattr(eng, "_try_stt_transcribe", _fake_stt)
    monkeypatch.setattr(eng, "_call_vlm_for_provider", _fake_vlm)

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1STT2FAIL",
        bvid="BV1STT2FAIL",
        media_type="video",
        title="STT 故障熔断测试",
        duration_ms=120_000,
    )
    digest = await eng._try_audio_cover_fallback(
        media,
        audio_path=audio_file,
        workdir=tmp_path,
        preset=ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=512,
    )
    assert digest is not None
    assert digest.mode_used == "audio_cover_stt_fallback"
    assert digest.provider_id == "prov_ok"
    assert ("prov_conn", True) in recorded
    assert ("prov_503", False) in recorded


# ===========================================================================
# 4. #56 P2 & P3: mixed-route HEVC passthrough & POSIX killpg own-pgid guard
# ===========================================================================


@pytest.mark.asyncio
async def test_hevc_passthrough_disabled_for_mixed_gemini_and_openai_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"V" * 1024)
    seen_passthrough: list[bool] = []

    async def _fake_compress(src: Path, dst: Path, **kw: Any) -> Path:
        seen_passthrough.append(bool(kw.get("allow_hevc_passthrough")))
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    class _GemProv:
        def __init__(self, pid: str) -> None:
            self.provider_config = {"id": pid, "type": "googlegenai_chat_completion"}
            self.client = NS(models=NS(generate_content=lambda **_kw: None))

        def get_model(self) -> str:
            return "gemini-2.5-flash"

    class _OaiProv:
        def __init__(self, pid: str) -> None:
            self.provider_config = {"id": pid, "type": "openai_chat_completion"}
            self.client = NS(chat=NS(completions=NS(create=lambda **_kw: None)))

        def get_model(self) -> str:
            return "qwen2.5-vl-72b-instruct"

    class _Ctx:
        def __init__(self, provs: list[Any]) -> None:
            self._provs = provs

        def get_all_providers(self) -> list[Any]:
            return list(self._provs)

        def get_using_provider(self) -> Any:
            return self._provs[0] if self._provs else None

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1MIXHEVC",
        bvid="BV1MIXHEVC",
        media_type="video",
        title="混合路由 HEVC 保护测试",
        duration_ms=30_000,
    )

    # Mixed [Gemini native, OpenAI compat]: routes[0] is Gemini, but fallback is OpenAI -> MUST be False
    mixed_eng = VideoUnderstandingEngine(
        _Ctx([_GemProv("gem_1"), _OaiProv("oai_2")]),
        WatchConfig(provider_id="gem_1"),
    )
    monkeypatch.setattr(
        mixed_eng,
        "_call_gemini_native_video",
        lambda *_a, **_kw: asyncio.sleep(
            0, result=(json.dumps({"summary": "ok", "visual_highlights": ["[画面] ok"]}), 10)
        ),
    )
    routes_mixed = mixed_eng.select_native_video_providers()
    assert len(routes_mixed) >= 2
    assert routes_mixed[0][2] == "native_video_gemini"
    assert any(r[2] != "native_video_gemini" for r in routes_mixed)

    digest_mixed = await mixed_eng._try_tier1_native_video(
        media,
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=512,
        native_limit_s=120.0,
    )
    assert digest_mixed is not None
    assert seen_passthrough[-1] is False

    # All-Gemini native routes [gem_1, gem_2] -> True
    all_gem_eng = VideoUnderstandingEngine(
        _Ctx([_GemProv("gem_1"), _GemProv("gem_2")]),
        WatchConfig(provider_id="gem_1"),
    )
    monkeypatch.setattr(
        all_gem_eng,
        "_call_gemini_native_video",
        lambda *_a, **_kw: asyncio.sleep(
            0, result=(json.dumps({"summary": "ok", "visual_highlights": ["[画面] ok"]}), 10)
        ),
    )
    digest_gem = await all_gem_eng._try_tier1_native_video(
        media,
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=512,
        native_limit_s=120.0,
    )
    assert digest_gem is not None
    assert seen_passthrough[-1] is True


@pytest.mark.asyncio
async def test_extractor_posix_killpg_skips_own_process_group_and_falls_back_to_proc_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    killpg_calls: list[tuple[int, int]] = []
    kill_calls = {"n": 0}
    drain_calls = {"n": 0}

    class _HangingProc:
        pid = 77777
        returncode = None

        async def communicate(self) -> tuple[bytes, bytes]:
            drain_calls["n"] += 1
            if drain_calls["n"] == 1:
                await asyncio.sleep(5.0)
            return b"", b""

        def kill(self) -> None:
            kill_calls["n"] += 1

    async def _fake_exec(*_args: Any, **_kwargs: Any) -> _HangingProc:
        return _HangingProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killpg_calls.append((pgid, sig)), raising=False)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid, raising=False)

    # Case 1: child shares current process group (pgid == os.getpgrp()) -> NEVER call killpg, use proc.kill()
    monkeypatch.setattr(os, "getpgrp", lambda: 77777, raising=False)
    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "hang.mp4"], timeout_s=0.02)
    assert killpg_calls == []
    assert kill_calls["n"] == 1

    # Case 2: child is in its own session/process group (pgid != os.getpgrp()) -> call killpg safely
    drain_calls["n"] = 0
    kill_calls["n"] = 0
    monkeypatch.setattr(os, "getpgrp", lambda: 11111, raising=False)
    with pytest.raises(MediaExtractionError, match="timed out"):
        await extractor_mod._run_subprocess(["ffmpeg", "-i", "hang.mp4"], timeout_s=0.02)
    assert killpg_calls == [(77777, getattr(signal, "SIGKILL", 9))]
    assert kill_calls["n"] == 0


# ===========================================================================
# 5. #54 P2: laya_gate_status_snapshot auto-discovery semantics
# ===========================================================================


def test_laya_gate_status_snapshot_auto_discovery_and_mock_compat() -> None:
    def _make_plugin(provider_id: str, dc: Any, scenes: list[str] | None = None) -> Any:
        plugin = object.__new__(plugin_main_mod.VideoWatchPlugin)
        plugin.config = {
            "decision": {
                "provider_id": provider_id,
                "enabled_scenes": ["role_gate", "candidate_triage"] if scenes is None else scenes,
            },
            "role_gate": {"gate_mode": "auto"},
        }
        plugin.context = None
        plugin.decision_client = dc
        return plugin

    # 1) Auto-discovery (`""`) with live DecisionClient.resolve_provider() finding a provider -> enabled=True
    dc_resolved = NS(
        configured_provider_id="",
        resolve_provider=lambda: (
            "host_dec_fast",
            object(),
            {"available": True, "effective_decision_provider_id": "host_dec_fast"},
        ),
    )
    snap_auto = _make_plugin("", dc_resolved).laya_gate_status_snapshot()
    assert snap_auto["decision_provider_id"] == ""
    assert snap_auto["effective_decision_provider_id"] == "host_dec_fast"
    assert snap_auto["decision_enabled"] is True

    # 2) Auto-discovery (`""`) with inspect_catalog()-only mock -> enabled=True
    dc_catalog = NS(
        configured_provider_id="",
        inspect_catalog=lambda: {
            "available": True,
            "effective_decision_provider_id": "cat_auto_dec",
        },
    )
    snap_cat = _make_plugin("", dc_catalog).laya_gate_status_snapshot()
    assert snap_cat["decision_provider_id"] == ""
    assert snap_cat["effective_decision_provider_id"] == "cat_auto_dec"
    assert snap_cat["decision_enabled"] is True

    # 3) Auto-discovery (`""`) when host has NO decision provider available -> enabled=False
    dc_empty = NS(
        configured_provider_id="",
        resolve_provider=lambda: ("", None, {"available": False}),
        inspect_catalog=lambda: {"available": False, "effective_decision_provider_id": ""},
    )
    snap_empty = _make_plugin("", dc_empty).laya_gate_status_snapshot()
    assert snap_empty["decision_enabled"] is False
    assert snap_empty["effective_decision_provider_id"] == ""

    # 4) Explicitly disabled (`"off"`) overrides host auto-discovery -> enabled=False
    snap_off = _make_plugin("off", dc_resolved).laya_gate_status_snapshot()
    assert snap_off["decision_enabled"] is False
    assert snap_off["effective_decision_provider_id"] == ""

    # 5) Empty enabled_scenes -> enabled=False even with resolved provider
    snap_no_scenes = _make_plugin("", dc_resolved, scenes=[]).laya_gate_status_snapshot()
    assert snap_no_scenes["decision_enabled"] is False

    # 6) Lightweight mock without resolve_provider / inspect_catalog -> no crash, enabled=False
    snap_light = _make_plugin("", NS(configured_provider_id="")).laya_gate_status_snapshot()
    assert snap_light["decision_enabled"] is False


# ===========================================================================
# 6. #52 P2: api_room_media _ensure_initialized + room_playback defense & risk_hub
# ===========================================================================


@pytest.mark.asyncio
async def test_api_room_media_awaits_ensure_initialized_after_auth() -> None:
    calls: list[str] = []

    async def _ensure() -> None:
        calls.append("ensure")

    room_mgr = NS(
        dashboard=lambda action, selector, duration: (
            calls.append(f"dashboard:{action}"),
            {"available": True, "targets": [], "duration_options": ["2h", "24h", "never"]},
        )[1]
    )
    plugin = NS(_ensure_initialized=_ensure, room_media=room_mgr)

    # Unauthenticated request rejected BEFORE _ensure_initialized
    api_unauth = VideoWatchWebAPI(plugin, request_getter=lambda: NS(username=""))
    with pytest.raises(PermissionError):
        await api_unauth.api_room_media()
    assert calls == []

    # Authenticated request awaits _ensure_initialized then dispatches dashboard
    api_ok = VideoWatchWebAPI(
        plugin,
        request_getter=lambda: NS(username="operator", json=lambda default: {"action": "list"}),
    )
    res = await api_ok.api_room_media()
    assert res["status"] == "ok"
    assert calls == ["ensure", "dashboard:list"]


@pytest.mark.asyncio
async def test_room_playback_login_guard_ensure_buvid_and_risk_hub_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = BilibiliRiskHub(clock=lambda: 1_000_000.0, mono_clock=lambda: 500.0)
    http_hits: list[httpx.Request] = []
    mode = {"response": "ok"}

    def _mock_client(_config: Any, *, follow_redirects: bool, timeout: float) -> httpx.AsyncClient:
        assert follow_redirects is False

        def _handler(req: httpx.Request) -> httpx.Response:
            http_hits.append(req)
            if mode["response"] == "http_412":
                return httpx.Response(412, text="precondition failed")
            if mode["response"] == "code_352":
                return httpx.Response(200, json={"code": -352, "message": "risk"})
            if mode["response"] == "code_509":
                return httpx.Response(200, json={"code": -509, "message": "rate limit"})
            return _ok_playurl_response(80)

        return httpx.AsyncClient(transport=httpx.MockTransport(_handler), follow_redirects=False)

    monkeypatch.setattr(room_playback, "build_httpx_client", _mock_client)

    # 1) Logged-out auth fails closed immediately (no ensure_buvid, no HTTP, no risk_hub request)
    buvid_calls = {"n": 0}
    logged_out_auth = BilibiliAuthManager(tmp_path / "out")

    async def _never_buvid() -> tuple[str, str]:
        buvid_calls["n"] += 1
        return "b3", "b4"

    logged_out_auth.ensure_buvid = _never_buvid  # type: ignore[method-assign]
    assert await room_playback.lookup_playback(logged_out_auth, _PLAY_PARAMS, risk_hub=hub) is None
    assert buvid_calls["n"] == 0
    assert http_hits == []
    assert hub.top_recent_requests() == []

    # 2) Logged-in auth calls ensure_buvid() BEFORE get_media_headers so buvid3/buvid4 are sent
    auth = BilibiliAuthManager(tmp_path / "in")
    auth._sessdata = "synthetic-sess"
    auth._bili_jct = "synthetic-jct"
    auth._mid = 42

    async def _fill_buvid() -> tuple[str, str]:
        buvid_calls["n"] += 1
        auth.buvid3 = "SYN_B3"
        auth.buvid4 = "SYN_B4"
        auth.buvid_fetched_at = 9_999_999_999.0
        return auth.buvid3, auth.buvid4

    auth.ensure_buvid = _fill_buvid  # type: ignore[method-assign]
    hub._consecutive_risk_events = 2

    res_ok = await room_playback.lookup_playback(auth, _PLAY_PARAMS, risk_hub=hub)
    assert res_ok is not None and res_ok["data"]["quality"] == 80
    assert buvid_calls["n"] == 1
    assert "buvid3=SYN_B3" in http_hits[-1].headers["cookie"]
    assert "buvid4=SYN_B4" in http_hits[-1].headers["cookie"]
    # Request attribution recorded & healthy call reset consecutive counter
    top_reqs = hub.top_recent_requests()
    assert any(r["method"] == "GET" and r["path"] == "/x/player/playurl" for r in top_reqs)
    assert hub._consecutive_risk_events == 0

    # 3) Non-fatal ensure_buvid error fails open; CancelledError MUST propagate
    async def _fail_buvid() -> tuple[str, str]:
        raise RuntimeError("transient spi failure")

    auth.ensure_buvid = _fail_buvid  # type: ignore[method-assign]
    assert await room_playback.lookup_playback(auth, _PLAY_PARAMS, risk_hub=hub) is not None

    async def _cancel_buvid() -> tuple[str, str]:
        raise asyncio.CancelledError()

    auth.ensure_buvid = _cancel_buvid  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await room_playback.lookup_playback(auth, _PLAY_PARAMS, risk_hub=hub)

    auth.ensure_buvid = _fill_buvid  # type: ignore[method-assign]

    # 4) HTTP 412, JSON -352, JSON -509 report to risk_hub and trigger shared cooldown
    for case_mode, expected_token in (
        ("http_412", "code_412"),
        ("code_352", "code_-352"),
        ("code_509", "code_-509"),
    ):
        case_hub = BilibiliRiskHub(clock=lambda: 1_000_000.0, mono_clock=lambda: 500.0)
        mode["response"] = case_mode
        assert await room_playback.lookup_playback(auth, _PLAY_PARAMS, risk_hub=case_hub) is None
        cooling, rem_s, reason = case_hub.is_cooling_down()
        assert cooling is True and rem_s > 0
        assert expected_token in reason

    # 5) RoomMediaAccess.resolve() forwards plugin.bili_risk_hub into lookup_playback
    mode["response"] = "ok"
    uid = "00002468"
    scope = NS(kind=NS(value="private"), platform="qq", bot_id="bot-R", account_id="acc-R", native_scope_id=uid)
    ctx_obj = NS(
        scope=scope,
        actor=NS(principal=NS(native_account_id=uid)),
        key="win-R",
        role_binding=NS(role=NS(subject_id="role-R")),
    )
    api_stub = NS(
        mobile_pairing_candidates=lambda: [uid],
        mobile_target_context=lambda _u: (None, object(), ctx_obj),
    )
    bridge = CompanionBridge(None, {})
    bridge.discover_api = lambda: (api_stub, "synthetic", "")
    hub2 = BilibiliRiskHub(clock=lambda: 1_000_000.0, mono_clock=lambda: 500.0)
    plugin = NS(bili_auth=auth, bridge=bridge, bili_risk_hub=hub2)
    plugin.room_media = room_media.RoomMediaAccess(plugin)
    sel = plugin.room_media.dashboard("list")["targets"][0]["selector"]
    assert plugin.room_media.dashboard("grant", sel) is not None
    room_ctx = dict(
        schema=room_media.SCHEMA,
        session_id="room-R",
        window_id=ctx_obj.key,
        platform=scope.platform,
        bot_id=scope.bot_id,
        account_id=scope.account_id,
        user_id=uid,
        role_id="role-R",
    )
    grant = plugin.room_media.binding(room_ctx)
    assert grant is not None
    resolved = await plugin.room_media.resolve(context=room_ctx, **grant, params=_PLAY_PARAMS)
    assert resolved is not None and resolved["data"]["quality"] == 80
    assert any(r["path"] == "/x/player/playurl" for r in hub2.top_recent_requests())

    # 6) RoomMediaAccess.resolve() stays compatible with legacy 2-arg lookup_playback monkeypatches
    legacy_calls: list[dict[str, Any]] = []

    async def _legacy_lookup(_auth: Any, p: dict[str, Any]) -> dict[str, Any]:
        legacy_calls.append(dict(p))
        return {"code": 0, "data": {"quality": 64}}

    monkeypatch.setattr(room_media, "lookup_playback", _legacy_lookup)
    resolved_legacy = await plugin.room_media.resolve(context=room_ctx, **grant, params=_PLAY_PARAMS)
    assert resolved_legacy == {"code": 0, "data": {"quality": 64}}
    assert len(legacy_calls) == 1
