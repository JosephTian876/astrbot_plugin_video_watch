"""Regression tests for Tier-1 viable-hop decoupled budgets, reactive deadline propagation,
same-watch provider demotion across tiers, non-empty TimeoutError formatting, and widened timeout caps.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_understand import (
    _FakeContext,
    _FakeGeminiProvider,
    _FakeGeminiResult,
    _install_fake_google_genai,
    _make_bili_media,
)
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
)
from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    _compute_tier1_watch_budget,
    _compute_tier23_hop_timeout,
    _demote_providers_to_tail,
    format_exc_brief,
)
from video_watch.models import MediaRef, VideoAuthor, VideoDigest, VideoMedia, WatchConfig
from video_watch.store import WatchStore


def _make_video_media(duration_s: float, *, bvid: str = "BV1xx411c7mD") -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        title=f"测试视频 {int(duration_s)}s",
        desc="测试预算与同片降权",
        tname="动画",
        duration_ms=int(duration_s * 1000),
        author=VideoAuthor(uid="10001", nickname="测试UP"),
    )


def _ok_gemini_result(summary: str) -> _FakeGeminiResult:
    payload = json.dumps(
        {
            "summary": summary,
            "visual_highlights": ["[画面] 关键镜头"],
            "audio_status": "speech",
        },
        ensure_ascii=False,
    )
    return _FakeGeminiResult([(payload, False)], tokens=250)


# ---------------------------------------------------------------------------
# 1. Pure budget & monotonicity contracts (45s / 90s / 180s / 240s / 600s)
# ---------------------------------------------------------------------------


def test_tier1_watch_budget_preserves_viable_floor_and_scales_monotonically() -> None:
    """Tight 45s budget must NOT choke Hop #0 to 22s; budgets scale monotonically up to 600s."""
    # Short video: 45s reactive -> ~37s after download/reserve -> keeps 30s viable floor!
    b_short_45 = _compute_tier1_watch_budget(
        remaining_watch_s=37.0,
        base_tier1_budget_s=90.0,
        hop_ceiling_s=60.0,
        is_long_video=False,
        route_count=3,
    )
    assert b_short_45 == pytest.approx(30.0)

    short_curve = [
        _compute_tier1_watch_budget(
            remaining_watch_s=rem,
            base_tier1_budget_s=90.0,
            hop_ceiling_s=60.0,
            is_long_video=False,
            route_count=3,
        )
        for rem in (20.0, 37.0, 78.0, 107.0, 167.0, 587.0)
    ]
    assert short_curve == sorted(short_curve)
    assert short_curve[0] == pytest.approx(20.0)  # never slashed to 10s
    assert short_curve[-1] == pytest.approx(90.0)

    # Long video: 180s reactive (~167s remaining) -> ~92s Tier 1 (enough for 80s..90s Hop #0)
    # while leaving >= 75s for Tier 2; 600s reactive (~587s) -> 240s Tier 1 (120 + 60 + 60).
    long_curve = [
        _compute_tier1_watch_budget(
            remaining_watch_s=rem,
            base_tier1_budget_s=90.0,
            hop_ceiling_s=120.0,
            is_long_video=True,
            route_count=5,
        )
        for rem in (37.0, 78.0, 137.0, 167.0, 227.0, 287.0, 587.0)
    ]
    assert long_curve == sorted(long_curve)
    assert long_curve[0] == pytest.approx(37.0)  # tight budget not split in half
    assert long_curve[1] == pytest.approx(60.0)  # viable 60s floor preserved
    assert 90.0 <= long_curve[3] <= 95.0  # 180s reactive leaves ~75s for Tier 2
    assert long_curve[-1] == pytest.approx(240.0)  # 600s reactive unlocks full 120 + 60 + 60


def test_tier23_hop_timeout_keeps_shield_floor_after_outer_deadline() -> None:
    """When outer reactive deadline already passed (asyncio.shield), Tier 2 keeps a viable floor."""
    # Remaining 74s on 180s long video (< 2 * 60s): gives full 74s to #1 healthy backup, not chopped to 37s
    assert _compute_tier23_hop_timeout(
        base_timeout_s=120.0,
        remaining_watch_s=74.0,
        is_long_video=True,
        remaining_routes=3,
    ) == pytest.approx(74.0)

    # Generous 340s remaining on 600s long video: full 120s
    assert _compute_tier23_hop_timeout(
        base_timeout_s=120.0,
        remaining_watch_s=340.0,
        is_long_video=True,
        remaining_routes=3,
    ) == pytest.approx(120.0)

    # Outer deadline already expired (-5s) inside asyncio.shield: viable floor (60s long / 30s short)
    assert _compute_tier23_hop_timeout(
        base_timeout_s=120.0,
        remaining_watch_s=-5.0,
        is_long_video=True,
        remaining_routes=2,
    ) == pytest.approx(60.0)
    assert _compute_tier23_hop_timeout(
        base_timeout_s=60.0,
        remaining_watch_s=-2.0,
        is_long_video=False,
        remaining_routes=2,
    ) == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# 2. Multi-route Tier 1 Hop #0 timeout rescues on backup route & single-route full budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_long_video_tier1_hop0_timeout_falls_back_to_route1_instead_of_starving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unconstrained long-video Tier 1 decouples total_budget_s from Hop #0's 120s override,
    so backup route #1 genuinely executes and rescues instead of being skipped with 0s left."""
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "long_400s.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    now = [1000.0]
    calls: list[tuple[str, float]] = []

    async def _sim_wait_for(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        if not calls:
            # Hop #0 (long_primary) hangs and times out at full 120s
            calls.append(("long_primary", eff))
            now[0] += eff
            try:
                coro.close()
            except Exception:
                pass
            raise asyncio.TimeoutError()
        calls.append(("backup_primary", eff))
        now[0] += 25.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _sim_wait_for)

    p_long = _FakeGeminiProvider("long_primary", lambda **_kw: _ok_gemini_result("never"))
    p_bak = _FakeGeminiProvider(
        "backup_primary",
        lambda **_kw: asyncio.sleep(0, result=_ok_gemini_result("备用主大脑在 Tier 1 接棒成功")),
    )
    cfg = WatchConfig(
        provider_id="backup_primary",
        long_video_provider_id="long_primary",
        long_video_threshold_s=180,
        llm_timeout_s=60.0,
    )
    engine = VideoUnderstandingEngine(_FakeContext([p_bak, p_long]), cfg, clock=lambda: now[0])

    digest = await engine.understand(_make_video_media(400.0), local_video_path=fake_mp4)
    assert digest.mode_used == "native_video_gemini"
    assert digest.provider_id == "backup_primary"
    assert calls == [("long_primary", 120.0), ("backup_primary", 60.0)]


@pytest.mark.asyncio
async def test_single_route_tier1_retains_full_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-route setup still gets the full Tier 1 budget (both short & long)."""
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "single_long.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)

    observed: list[float] = []

    async def _capture_wait_for(coro: Any, timeout: float | None = None) -> Any:
        observed.append(float(timeout or 0.0))
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _capture_wait_for)

    async def _ok_gen(**_kw: Any) -> Any:
        return _ok_gemini_result("单路由完整预算成功")

    p_only = _FakeGeminiProvider("only_long", _ok_gen)
    cfg = WatchConfig(
        provider_id="only_long",
        long_video_provider_id="only_long",
        long_video_threshold_s=180,
        llm_timeout_s=60.0,
    )
    engine = VideoUnderstandingEngine(_FakeContext([p_only]), cfg)
    digest = await engine.understand(_make_video_media(400.0), local_video_path=fake_mp4)
    assert digest.provider_id == "only_long"
    assert observed == [120.0]


@pytest.mark.asyncio
async def test_tight_45s_budget_preserves_viable_hop0_and_180s_allows_80s_success_or_80s_tier2_runway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify viable-hop floor invariants across tight, medium, and generous reactive budgets:
    (a) Tight 45s budget (~37s watch_budget_s) does NOT choke Hop #0 to 22s (gives 30s viable floor!).
    (b) 180s long-video budget (~170s watch_budget_s) lets an 80s Hop #0 succeed cleanly,
        while a hung 90s Hop #0 leaves a full healthy ~80s runway for demotion-promoted Tier 2 backup!
    (c) Generous 600s budget (~585s watch_budget_s) unlocks full 120s Hop #0 + 60s Hop #1.
    """
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "budget_modes.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
    fake_audio = tmp_path / "a.mp3"
    fake_audio.write_bytes(b"ID3" + b"0" * 256)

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

    # --- (a) Tight 45s budget (watch_budget_s=37.0) on short video with 2 routes ---
    now = [100.0]
    seen_a: list[float] = []

    async def _wait_a(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        seen_a.append(eff)
        # Simulates a healthy 27s primary call: must succeed (not choked to 18s..22s!)
        assert eff >= 30.0, f"Tight 45s budget choked Hop #0 to {eff}s!"
        now[0] += 27.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _wait_a)

    async def _gen_ok(**_kw: Any) -> Any:
        return _ok_gemini_result("27秒正常短视频直出成功")

    p1 = _FakeGeminiProvider("primary_gem", _gen_ok)
    p2 = _FakeGeminiProvider("backup_gem", _gen_ok)
    eng_a = VideoUnderstandingEngine(
        _FakeContext([p1, p2]),
        WatchConfig(provider_id="primary_gem", fallback_provider_ids=["backup_gem"], llm_timeout_s=60.0),
        clock=lambda: now[0],
    )
    d_a = await eng_a.understand(_make_video_media(60.0), local_video_path=fake_mp4, watch_budget_s=37.0)
    assert d_a.provider_id == "primary_gem"
    assert d_a.mode_used == "native_video_gemini"
    assert seen_a == [30.0]

    # --- (b1) 180s reactive long video (watch_budget_s=170.0): real 80s Hop #0 SUCCEEDS! ---
    now[0] = 500.0
    seen_b1: list[float] = []

    async def _wait_b1(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        seen_b1.append(eff)
        assert eff >= 85.0, f"180s budget choked 80s-capable Hop #0 to {eff}s!"
        now[0] += 80.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _wait_b1)
    p_long = _FakeGeminiProvider("long_ch", _gen_ok)
    p_bak = _FakeGeminiProvider("healthy_bak", _gen_ok)
    eng_b1 = VideoUnderstandingEngine(
        _FakeContext([p_bak, p_long]),
        WatchConfig(
            provider_id="healthy_bak",
            long_video_provider_id="long_ch",
            long_video_threshold_s=180,
            llm_timeout_s=60.0,
        ),
        clock=lambda: now[0],
    )
    d_b1 = await eng_b1.understand(_make_video_media(394.0), local_video_path=fake_mp4, watch_budget_s=170.0)
    assert d_b1.provider_id == "long_ch"
    assert d_b1.mode_used == "native_video_gemini"
    assert seen_b1 == [90.0]

    # --- (b2) 180s reactive long video (watch_budget_s=170.0): hung 90s Hop #0 -> Tier 2 gets ~80s + demotion! ---
    now[0] = 900.0
    tier_trace: list[tuple[str, str, float]] = []

    async def _wait_b2(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        if not tier_trace:
            tier_trace.append(("tier1", "long_ch", eff))
            now[0] += eff
            try:
                coro.close()
            except Exception:
                pass
            raise asyncio.TimeoutError()
        tier_trace.append(("tier2", "healthy_bak", eff))
        now[0] += 45.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _wait_b2)
    invoked_b2: list[str] = []

    async def _long_gen_b2(**_kw: Any) -> Any:
        invoked_b2.append("long_ch")
        return _ok_gemini_result("should_not_win")

    async def _bak_gen_b2(**_kw: Any) -> Any:
        invoked_b2.append("healthy_bak")
        return _ok_gemini_result("Tier2 降权后由 healthy_bak 45秒成功救回")

    eng_b2 = VideoUnderstandingEngine(
        _FakeContext(
            [
                _FakeGeminiProvider("healthy_bak", _bak_gen_b2),
                _FakeGeminiProvider("long_ch", _long_gen_b2),
            ]
        ),
        WatchConfig(
            provider_id="healthy_bak",
            long_video_provider_id="long_ch",
            long_video_threshold_s=180,
            llm_timeout_s=60.0,
        ),
        clock=lambda: now[0],
    )
    started_b2 = now[0]
    d_b2 = await eng_b2.understand(_make_video_media(394.0), local_video_path=fake_mp4, watch_budget_s=170.0)
    total_elapsed = now[0] - started_b2
    assert d_b2.mode_used == "keyframes_audio"
    assert d_b2.provider_id == "healthy_bak"
    assert tier_trace[0] == ("tier1", "long_ch", 90.0)
    # Tier 2 received a full healthy 80s runway (170 - 90 = 80s) and completed in 135s < 170s!
    assert tier_trace[1][2] == pytest.approx(80.0)
    assert total_elapsed == pytest.approx(135.0)
    assert invoked_b2 == ["healthy_bak"]  # long_ch was demoted behind healthy_bak in Tier 2!
    # Global circuit breaker was NOT tripped after 1 timeout!
    assert eng_b2._is_provider_in_cooldown("long_ch") is False

    # --- (c) Generous 600s reactive long video (watch_budget_s=585.0): full 120s Hop #0 + 60s Hop #1 ---
    now[0] = 2000.0
    seen_c: list[float] = []

    async def _wait_c(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        seen_c.append(eff)
        if len(seen_c) == 1:
            now[0] += eff
            try:
                coro.close()
            except Exception:
                pass
            raise asyncio.TimeoutError()
        now[0] += 35.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _wait_c)
    eng_c = VideoUnderstandingEngine(
        _FakeContext([_FakeGeminiProvider("healthy_bak", _gen_ok), _FakeGeminiProvider("long_ch", _gen_ok)]),
        WatchConfig(
            provider_id="healthy_bak",
            long_video_provider_id="long_ch",
            long_video_threshold_s=180,
            llm_timeout_s=60.0,
        ),
        clock=lambda: now[0],
    )
    d_c = await eng_c.understand(_make_video_media(394.0), local_video_path=fake_mp4, watch_budget_s=585.0)
    assert d_c.mode_used == "native_video_gemini"
    assert d_c.provider_id == "healthy_bak"
    assert seen_c == [120.0, 60.0]


# ---------------------------------------------------------------------------
# 3. Same-watch demotion across Tier 1 -> Tier 2 -> Tier 3 & Segment Inspection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_watch_demotion_across_tier2_tier3_without_global_ban_and_preserves_single_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timed-out provider in Tier 1 is demoted in Tier 2 & Tier 3 of the SAME watch,
    NOT banned globally after 1 failure, and single-provider setups still keep it at tail."""
    assert [p for p, _ in _demote_providers_to_tail([("a", 1), ("b", 2), ("c", 3)], ["a"])] == [
        "b",
        "c",
        "a",
    ]
    assert [p for p, _ in _demote_providers_to_tail([("a", 1)], ["a"])] == ["a"]

    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "demote_t3.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
    fake_audio = tmp_path / "a.mp3"
    fake_audio.write_bytes(b"ID3" + b"0" * 256)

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

    # Tier 1: p_slow times out, p_mid times out; Tier 2: p_fast rejects audio (unsupported media);
    # Tier 3: p_fast MUST still be tried FIRST (before demoted p_slow & p_mid) and succeeds!
    t1_calls: list[str] = []
    vlm_calls: list[tuple[str, bool]] = []

    p_slow = _FakeGeminiProvider("p_slow", lambda **_kw: None)
    p_mid = _FakeGeminiProvider("p_mid", lambda **_kw: None)
    p_fast = _FakeGeminiProvider("p_fast", lambda **_kw: None)

    cfg = WatchConfig(
        provider_id="p_slow",
        fallback_provider_ids=["p_mid", "p_fast"],
        llm_timeout_s=60.0,
    )
    engine = VideoUnderstandingEngine(_FakeContext([p_slow, p_mid, p_fast]), cfg)

    async def _fake_native(prov: Any, *_a: Any, **_kw: Any) -> tuple[str, int]:
        pid = prov.meta().id
        t1_calls.append(pid)
        if pid in ("p_slow", "p_mid"):
            raise asyncio.TimeoutError()
        raise RuntimeError("unsupported video_url format")

    async def _fake_vlm(pid: str, *_a: Any, audio_path: Any = None, **_kw: Any) -> tuple[str, int]:
        has_audio = audio_path is not None
        vlm_calls.append((pid, has_audio))
        if has_audio:
            raise RuntimeError("Unsupported MIME type: audio/mp3")
        return json.dumps({"summary": f"Tier3 ok on {pid}", "visual_highlights": ["[帧1] ok"]}, ensure_ascii=False), 120

    monkeypatch.setattr(engine, "_call_gemini_native_video", _fake_native)
    monkeypatch.setattr(engine, "_call_vlm_for_provider", _fake_vlm)

    digest = await engine.understand(_make_video_media(60.0), local_video_path=fake_mp4)
    assert t1_calls == ["p_slow", "p_mid", "p_fast"]
    # Tier 2 tried p_fast FIRST (p_slow and p_mid demoted to tail!), then Tier 3 also tried p_fast FIRST!
    assert vlm_calls[0] == ("p_fast", True)
    assert vlm_calls[-1] == ("p_fast", False)
    assert digest.mode_used == "keyframes_only"
    assert digest.provider_id == "p_fast"
    # Neither p_slow nor p_mid was globally banned by 1 timeout!
    assert engine._is_provider_in_cooldown("p_slow") is False
    assert engine._is_provider_in_cooldown("p_mid") is False
    # Next fresh watch still sees p_slow first in normal ordering!
    assert [pid for pid, _ in engine.select_vision_providers(require_audio=True)][0] == "p_slow"


@pytest.mark.asyncio
async def test_segment_inspection_demotes_timed_out_native_provider_in_keyframes_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Segment inspection Route 1 timeout demotes that provider behind healthy backups in Route 2."""
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "seg_src.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
    fake_frame = tmp_path / "sf1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")

    async def _fake_probe(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(duration_s=120.0)

    async def _fake_extract_seg(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def _fake_keyframes(*_a: Any, **_kw: Any) -> list[Path]:
        return [fake_frame]

    monkeypatch.setattr(understand_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(understand_mod, "extract_segment_for_inspection", _fake_extract_seg)
    monkeypatch.setattr(understand_mod, "extract_hybrid_keyframes", _fake_keyframes)

    p_bad = _FakeGeminiProvider("seg_slow", lambda **_kw: None)
    p_good = _FakeGeminiProvider("seg_fast", lambda **_kw: None)
    engine = VideoUnderstandingEngine(
        _FakeContext([p_bad, p_good]),
        WatchConfig(provider_id="seg_slow", fallback_provider_ids=["seg_fast"], llm_timeout_s=60.0),
    )

    async def _fake_native(prov: Any, *_a: Any, **_kw: Any) -> tuple[str, int]:
        if prov.meta().id == "seg_slow":
            raise asyncio.TimeoutError()
        raise RuntimeError("unsupported video_url")

    route2_order: list[str] = []

    async def _fake_vlm(pid: str, *_a: Any, **_kw: Any) -> tuple[str, int]:
        route2_order.append(pid)
        return json.dumps({"finding": "confirmed", "evidence": "ok", "moments": []}, ensure_ascii=False), 80

    monkeypatch.setattr(engine, "_call_gemini_native_video", _fake_native)
    monkeypatch.setattr(engine, "_call_vlm_for_provider", _fake_vlm)

    res = await engine.inspect_video_segment(
        fake_mp4,
        _make_video_media(120.0),
        start_s=10.0,
        end_s=30.0,
        question="画面里有什么",
    )
    assert route2_order == ["seg_fast"]
    assert res["provider_id"] == "seg_fast"
    assert res["mode_used"] == "segment_keyframes"


# ---------------------------------------------------------------------------
# 4. Reactive deadline propagation into watch_ref -> watch_media -> understand
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reactive_deadline_propagates_watch_budget_into_understand_engine(
    tmp_path: Path,
) -> None:
    """`handle_llm_request` propagates remaining reactive budget minus download time into `understand()`."""
    store = WatchStore(tmp_path / "reactive_budget.sqlite3")
    await store.initialize()
    try:
        captured_budgets: list[float | None] = []

        class _CapturingEngine:
            async def understand(
                self,
                media: VideoMedia,
                *,
                watch_budget_s: float | None = None,
                **_kw: Any,
            ) -> VideoDigest:
                captured_budgets.append(watch_budget_s)
                return VideoDigest(
                    platform=media.platform,
                    media_id=media.media_id,
                    title_or_desc=media.title,
                    author_name=media.author.nickname,
                    share_url=media.canonical_url,
                    duration_s=media.duration_s,
                    summary="预算透传成功",
                    confidence="high",
                    mode_used="native_video_gemini",
                )

        class _StubBili:
            async def resolve_ref(self, ref: MediaRef | str) -> MediaRef:
                assert isinstance(ref, MediaRef)
                return ref

            async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
                return _make_video_media(394.0, bvid=ref.media_id or "BV1ab411c7mD")

        svc = VideoWatchService(
            context=None,
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_CapturingEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(
                request_timeout_s=180.0,
                cache_ttl_hours=24,
                inject_keyframes_to_chat=False,
            ),
            thumb_cache_dir=tmp_path / "thumbs",
            bili_http_client=_StubBili(),  # type: ignore[arg-type]
        )

        event = SimpleNamespace(
            message_str="帮我看下 https://www.bilibili.com/video/BV1ab411c7mD",
            unified_msg_origin="aiocqhttp:GroupMessage:10001",
            get_group_id=lambda: "10001",
            get_sender_id=lambda: "20002",
            message_obj=SimpleNamespace(message=[]),
        )
        req = SimpleNamespace(prompt="帮我看下", extra_user_content_parts=[])

        results = await svc.handle_llm_request(event, req)
        assert len(results) == 1
        assert len(captured_budgets) == 1
        budget = captured_budgets[0]
        assert budget is not None
        # Derived from 180s minus small post-reserve (~8s) -> cleanly in (155s, 175s]
        assert 155.0 <= budget <= 175.0
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 5. Non-empty TimeoutError formatting in logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_error_logs_non_empty_type_name_across_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`asyncio.TimeoutError()` must log `TimeoutError` (never blank `:  (cascading)`)."""
    assert format_exc_brief(asyncio.TimeoutError()) == "TimeoutError"
    assert format_exc_brief(TimeoutError("")) == "TimeoutError"
    assert format_exc_brief(RuntimeError("upstream 503")) == "RuntimeError: upstream 503"
    assert format_exc_brief(RuntimeError("RuntimeError: already prefixed")) == "RuntimeError: already prefixed"

    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "log_timeout.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
    fake_audio = tmp_path / "a.mp3"
    fake_audio.write_bytes(b"ID3" + b"0" * 128)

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

    logged_info: list[str] = []
    monkeypatch.setattr(
        understand_mod.logger,
        "info",
        lambda msg, *args, **_kw: logged_info.append(str(msg) % args if args else str(msg)),
    )

    p = _FakeGeminiProvider("gem_only", lambda **_kw: None)
    engine = VideoUnderstandingEngine(
        _FakeContext([p]),
        WatchConfig(provider_id="gem_only"),
        transient_failure_threshold=3,
    )

    async def _raise_timeout(*_a: Any, **_kw: Any) -> tuple[str, int]:
        raise asyncio.TimeoutError()

    monkeypatch.setattr(engine, "_call_gemini_native_video", _raise_timeout)
    monkeypatch.setattr(engine, "_call_vlm_for_provider", _raise_timeout)

    digest = await engine.understand(_make_bili_media(), local_video_path=fake_mp4)
    assert digest.mode_used == "metadata_only"

    tier1_logs = [m for m in logged_info if m.startswith("Tier 1 (") and "failed on gem_only:" in m]
    tier2_logs = [m for m in logged_info if m.startswith("Tier 2 keyframes+audio failed on gem_only:")]
    tier3_logs = [m for m in logged_info if m.startswith("Tier 3 (") and "failed on gem_only:" in m]
    assert tier1_logs and "TimeoutError" in tier1_logs[0] and ":  (cascading)" not in tier1_logs[0]
    assert tier2_logs and tier2_logs[0].endswith("TimeoutError")
    assert tier3_logs and tier3_logs[0].endswith("TimeoutError")


# ---------------------------------------------------------------------------
# 6. Dashboard HTML & Config generous timeout bounds (600s / 1200s)
# ---------------------------------------------------------------------------


def test_generous_reactive_and_understanding_timeouts_supported_without_stale_clamps() -> None:
    """`reactive.request_timeout_s=600` and `understanding.understanding_timeout_s=600` work cleanly."""
    rc = ReactiveConfig.from_plugin_config({"reactive": {"request_timeout_s": 600}})
    assert rc.request_timeout_s == 600.0

    wc = WatchConfig.from_mapping({"llm_timeout_s": 600})
    assert wc.llm_timeout_s == 600.0
    wc2 = WatchConfig.from_plugin_config({"understanding": {"understanding_timeout_s": 600}})
    assert wc2.llm_timeout_s == 600.0

    html = (
        Path(__file__).resolve().parent.parent / "views" / "dashboard" / "index.html"
    ).read_text(encoding="utf-8")
    m_reac = re.search(
        r'<input[^>]*max="(\d+)"[^>]*data-cfg="reactive\.request_timeout_s"',
        html,
    )
    assert m_reac is not None and int(m_reac.group(1)) >= 1200

    m_und = re.search(
        r'<input[^>]*max="(\d+)"[^>]*data-cfg="understanding\.understanding_timeout_s"',
        html,
    )
    assert m_und is not None and int(m_und.group(1)) >= 600
