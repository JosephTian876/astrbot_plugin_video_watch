"""Regression tests for Issue #50:

1. `proactive.max_shares_per_session = -1` (unlimited cap) must map to the natural
   judge share ceiling (`3`), NEVER clamped to `0` where it silently forces
   `allow_share=False, share_count_hint=0, share_block_reason=""` while keeping a
   positive LLM reason.
2. When `max_share_count_hint` is genuinely `0`, forcing `allow_share=False` must
   record an explicit `share_block_reason` (`max_shares_per_session_zero` /
   `video_watch_daily_share_cap_reached`) and clarify the reason so boolean & text
   never silently contradict.
3. Tier-1 LLM judge prompts explicitly state both positive `allow_share: true`
   guidance and boolean-reason consistency.
4. Once a scheduled round completes watching (`watched_count > 0`, e.g.
   `watched_silent` or `shared`), a shorter `role_decision.suggested_recheck_minutes`
   (e.g. 30-60m) must NOT override `proactive.interval_minutes` (e.g. 180m), while
   blocked/skipped rounds (`watched_count == 0`) still honor short recheck intervals.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.role_gate import (
    DEFAULT_MAX_SHARE_COUNT_HINT,
    RoleBrowseGate,
    RoleContextSnapshot,
    RoleGateConfig,
    build_role_gate_prompts,
    classify_share_block_source,
    format_share_block_reason,
    parse_role_gate_response,
)
from video_watch.decision_client import DecisionBatchResult, NormalizedAnswer
from video_watch.models import WatchConfig
from video_watch.store import WatchStore


def _make_relaxed_snapshot() -> RoleContextSnapshot:
    return RoleContextSnapshot(
        companion_connected=True,
        companion_version="7.6.0",
        target_user_id_redacted="u***1",
        target_user_id="10001",
        captured_at_iso="2026-12-22T12:00:00Z",
        local_time={"iso": "2026-12-22T20:00:00+08:00", "period": "evening"},
        role_state={"state": "active", "energy": 80, "busy": 15, "mood": "relaxed"},
        chat_context={
            "share_channel_available": True,
            "quiet_hours_active": False,
            "proactive_denied": False,
            "foreground_busy": False,
            "unanswered_proactive_count": 0,
            "unanswered_paused": False,
            "companion_daily_used": 0,
            "companion_daily_limit": 12,
        },
    )


def test_role_gate_config_treats_unlimited_max_shares_per_session_as_natural_hint() -> None:
    cfg = RoleGateConfig.from_plugin_config(
        {
            "role_gate": {"gate_mode": "auto", "allow_silent_browse": True},
            "proactive": {"max_shares_per_session": -1, "daily_share_limit": -1},
        }
    )
    assert cfg.max_share_count_hint == DEFAULT_MAX_SHARE_COUNT_HINT == 3

    cfg_zero = RoleGateConfig.from_plugin_config(
        {
            "role_gate": {"gate_mode": "auto", "allow_silent_browse": True},
            "proactive": {"max_shares_per_session": 0},
        }
    )
    assert cfg_zero.max_share_count_hint == 0


def test_parse_role_gate_response_allows_share_when_max_hint_is_unlimited_minus_one() -> None:
    cfg = RoleGateConfig(max_share_count_hint=-1, allow_silent_browse=True)
    raw = json.dumps(
        {
            "allow_browse": True,
            "allow_share": True,
            "share_count_hint": 2,
            "reason": "晚上比较清闲，适合随手刷会儿视频并分享",
            "suggested_recheck_minutes": 45,
            "mood_keywords": ["搞笑", "美食"],
            "platform_preference": "bilibili",
        },
        ensure_ascii=False,
    )

    decision = parse_role_gate_response(
        raw,
        cfg,
        share_channel_available=True,
        share_block_reason="",
        share_quota_remaining=None,
        provider_used="test-llm",
    )
    assert decision.allow_browse is True
    assert decision.allow_share is True
    assert decision.share_count_hint == 2
    assert decision.share_block_reason == ""

    sys_prompt, _user_prompt = build_role_gate_prompts(
        _make_relaxed_snapshot(),
        cfg,
        share_channel_available=True,
        share_quota_remaining=None,
    )
    assert "0~3 的整数" in sys_prompt
    assert "0~0" not in sys_prompt
    assert "allow_share: true" in sys_prompt
    assert "必须与 `reason` 语义严格一致" in sys_prompt


def test_parse_role_gate_response_records_explicit_block_reason_when_max_hint_is_zero() -> None:
    cfg = RoleGateConfig(max_share_count_hint=0, allow_silent_browse=True)
    raw = json.dumps(
        {
            "allow_browse": True,
            "allow_share": True,
            "share_count_hint": 1,
            "reason": "晚上比较清闲，适合随手刷会儿视频并分享",
            "suggested_recheck_minutes": 45,
            "mood_keywords": [],
            "platform_preference": "any",
        },
        ensure_ascii=False,
    )

    decision = parse_role_gate_response(
        raw,
        cfg,
        share_channel_available=True,
        share_block_reason="",
        share_quota_remaining=None,
        provider_used="test-llm",
    )
    assert decision.allow_browse is True
    assert decision.allow_share is False
    assert decision.share_count_hint == 0
    assert decision.share_block_reason == "max_shares_per_session_zero"
    assert classify_share_block_source(decision.share_block_reason) == "video_watch_share_cap"
    assert format_share_block_reason(decision.share_block_reason) in decision.reason


@pytest.mark.asyncio
async def test_decision_tier_handles_unlimited_and_zero_max_share_count_hint() -> None:
    class _FakeDecisionClient:
        def is_available_for(self, scene: str) -> bool:
            return scene == "role_gate"

        async def ask_batch(self, **_kwargs: Any) -> DecisionBatchResult:
            return DecisionBatchResult(
                provider_id="fake-decision",
                provider_type="system_one",
                supports_multimodal=False,
                used_images=False,
                answers={
                    "allow_browse": NormalizedAnswer(kind="boolean", probability=0.92),
                    "allow_share": NormalizedAnswer(kind="boolean", probability=0.88),
                    "share_count_hint": NormalizedAnswer(kind="choice", choice="2", probabilities={"2": 0.8, "1": 0.2}),
                    "recheck_bucket": NormalizedAnswer(kind="choice", choice="45", probabilities={"45": 0.9}),
                    "platform_preference": NormalizedAnswer(kind="choice", choice="any", probabilities={"any": 0.9}),
                },
            )

    bridge = SimpleNamespace()
    snap = _make_relaxed_snapshot()

    gate_unlimited = RoleBrowseGate(
        bridge=bridge,  # type: ignore[arg-type]
        config=RoleGateConfig(max_share_count_hint=-1, allow_silent_browse=True),
    )
    gate_unlimited.decision_client = _FakeDecisionClient()  # type: ignore[attr-defined]
    verdict_u = await gate_unlimited._evaluate_browse_via_decision(
        snapshot=snap,
        share_ok=True,
        share_block_reason="",
        share_quota_remaining=None,
        taste_summary="",
        wl_count=0,
        extra_topics=(),
        fp="fp-u",
        pub_summary={},
        now_mono=10.0,
    )
    assert verdict_u is not None
    assert verdict_u.allow_browse is True
    assert verdict_u.allow_share is True
    assert verdict_u.share_count_hint == 2
    assert verdict_u.share_block_reason == ""

    gate_zero = RoleBrowseGate(
        bridge=bridge,  # type: ignore[arg-type]
        config=RoleGateConfig(max_share_count_hint=0, allow_silent_browse=True),
    )
    gate_zero.decision_client = _FakeDecisionClient()  # type: ignore[attr-defined]
    verdict_z = await gate_zero._evaluate_browse_via_decision(
        snapshot=snap,
        share_ok=True,
        share_block_reason="",
        share_quota_remaining=None,
        taste_summary="",
        wl_count=0,
        extra_topics=(),
        fp="fp-z",
        pub_summary={},
        now_mono=10.0,
    )
    assert verdict_z is not None
    assert verdict_z.allow_browse is True
    assert verdict_z.allow_share is False
    assert verdict_z.share_count_hint == 0
    assert verdict_z.share_block_reason == "max_shares_per_session_zero"
    assert format_share_block_reason("max_shares_per_session_zero") in verdict_z.reason


@pytest.mark.asyncio
async def test_background_loop_respects_interval_after_watched_silent_but_keeps_short_recheck_when_blocked(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "issue50.sqlite3")
    await store.initialize()
    try:
        # Case A: watched_silent (watched_count=1) with shorter suggested_recheck_minutes=45
        # MUST sleep configured interval_minutes=180 (10800s), NOT 45m (2700s).
        now_box = {"ts": 1_766_400_000.0}
        orch_silent = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=SimpleNamespace(),  # type: ignore[arg-type]
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(interval_minutes=180, jitter_minutes=0),
        )
        orch_silent._wall_now = lambda: now_box["ts"]  # type: ignore[method-assign]

        async def _fast_init(**_kwargs: Any) -> float:
            return 0.005

        async def _fake_silent_run(**_kwargs: Any) -> Any:
            orch_silent._next_recheck_minutes = 45
            return SimpleNamespace(
                status="watched_silent",
                candidates_discovered=10,
                candidates_after_triage=8,
                watched_count=1,
                shared_count=0,
            )

        saved_silent: list[float] = []

        async def _spy_save_silent(next_ts: float) -> None:
            saved_silent.append(next_ts - now_box["ts"])
            orch_silent._stop_event.set()

        orch_silent._compute_initial_browse_delay = _fast_init  # type: ignore[method-assign]
        orch_silent.run_once = _fake_silent_run  # type: ignore[method-assign]
        orch_silent._save_persisted_next_browse_at = _spy_save_silent  # type: ignore[method-assign]

        await asyncio.wait_for(orch_silent._background_loop(), timeout=2.0)
        assert orch_silent._next_recheck_minutes is None
        assert len(saved_silent) == 1
        assert saved_silent[0] == pytest.approx(180 * 60.0, abs=1.0)

        # Case B: watched_count=1 with LONGER suggested_recheck_minutes=240 (>180) keeps 240m.
        orch_long = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=SimpleNamespace(),  # type: ignore[arg-type]
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(interval_minutes=180, jitter_minutes=0),
        )
        orch_long._next_recheck_minutes = 240
        orch_long._apply_post_run_recheck_floor(SimpleNamespace(watched_count=1))
        assert orch_long._next_recheck_minutes == 240

        # Case C: role_gate_blocked (watched_count=0) keeps shorter suggested_recheck_minutes=45.
        orch_blocked = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=SimpleNamespace(),  # type: ignore[arg-type]
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(interval_minutes=180, jitter_minutes=0),
        )
        orch_blocked._next_recheck_minutes = 45
        orch_blocked._apply_post_run_recheck_floor(SimpleNamespace(watched_count=0))
        assert orch_blocked._next_recheck_minutes == 45
    finally:
        await store.close()


def test_to_prompt_dict_omits_zero_companion_daily_limit_and_public_dict_exposes_diagnostics() -> None:
    snap_zero = RoleContextSnapshot(
        companion_connected=True,
        local_time={"iso": "2026-12-22T20:00:00+08:00", "period": "evening"},
        role_state={"state": "active", "energy": 80},
        chat_context={
            "share_channel_available": True,
            "companion_daily_used": 0,
            "companion_daily_limit": 0,
            "unanswered_paused": False,
        },
    )
    prompt_zero = snap_zero.to_prompt_dict(share_channel_available=True, share_quota_remaining=None)
    assert "companion_daily_limit" not in prompt_zero["chat_context"]
    assert "companion_daily_used" not in prompt_zero["chat_context"]

    pub = snap_zero.to_public_dict()
    assert pub["share_channel_available"] is True
    assert pub["companion_daily_used"] == 0
    assert pub["companion_daily_limit"] == 0
    assert pub["unanswered_paused"] is False

    snap_pos = RoleContextSnapshot(
        companion_connected=True,
        local_time={"iso": "2026-12-22T20:00:00+08:00", "period": "evening"},
        role_state={"state": "active", "energy": 80},
        chat_context={
            "share_channel_available": True,
            "companion_daily_used": 2,
            "companion_daily_limit": 10,
            "unanswered_paused": True,
        },
    )
    prompt_pos = snap_pos.to_prompt_dict(share_channel_available=True, share_quota_remaining=3)
    assert prompt_pos["chat_context"]["companion_daily_used"] == 2
    assert prompt_pos["chat_context"]["companion_daily_limit"] == 10
    assert snap_pos.to_public_dict()["unanswered_paused"] is True


def test_prompt_omits_negative_budget_noise_when_shareable_and_clamps_schema_range() -> None:
    cfg = RoleGateConfig(max_share_count_hint=2, allow_silent_browse=True)
    sys_ok, _ = build_role_gate_prompts(
        _make_relaxed_snapshot(),
        cfg,
        share_channel_available=True,
        share_block_reason="",
        share_quota_remaining=None,
    )
    assert "companion_daily_budget_reached" not in sys_ok
    assert "int(0..2)" in sys_ok

    sys_blocked, _ = build_role_gate_prompts(
        _make_relaxed_snapshot(),
        cfg,
        share_channel_available=False,
        share_block_reason="companion_daily_budget_reached",
        share_quota_remaining=None,
    )
    assert "companion_daily_budget_reached" in sys_blocked


def test_parse_role_gate_response_preserves_appended_suffix_and_logs_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import video_watch.companion.role_gate as rg_mod

    info_logs: list[str] = []
    debug_logs: list[str] = []

    class _SpyLogger:
        def info(self, msg: str, *args: Any) -> None:
            info_logs.append(msg % args if args else msg)

        def debug(self, msg: str, *args: Any) -> None:
            debug_logs.append(msg % args if args else msg)

        def warning(self, msg: str, *args: Any) -> None:
            pass

    monkeypatch.setattr(rg_mod, "logger", _SpyLogger())

    long_reason = "晚上刚忙完手头的事情心情非常放松而且聊天氛围很轻松完全适合打开视频刷一会儿顺便把有趣的片段分享给对方看看" * 2
    raw = json.dumps(
        {
            "allow_browse": True,
            "allow_share": True,
            "share_count_hint": 2,
            "reason": long_reason,
            "suggested_recheck_minutes": 45,
            "mood_keywords": ["搞笑"],
            "platform_preference": "bilibili",
        },
        ensure_ascii=False,
    )
    cfg = RoleGateConfig(max_share_count_hint=3, allow_silent_browse=True)

    # Case 1: share_channel_available=False with empty share_block_reason -> fallback code + intact suffix <= 120 chars
    dec_fb = parse_role_gate_response(
        raw,
        cfg,
        share_channel_available=False,
        share_block_reason="",
        provider_used="test-llm",
    )
    assert dec_fb.allow_share is False
    assert dec_fb.share_block_reason == "share_channel_unavailable"
    expected_suffix = f"（暂不分享：{format_share_block_reason('share_channel_unavailable')}）"
    assert dec_fb.reason.endswith(expected_suffix)
    assert len(dec_fb.reason) <= 120
    assert any("overridden" in line and "raw_allow_share=True" in line and "final_allow_share=False" in line for line in info_logs)

    # Case 2: companion_daily_budget_reached with long positive reason -> full 32-char label preserved!
    dec_pc = parse_role_gate_response(
        raw,
        cfg,
        share_channel_available=False,
        share_block_reason="companion_daily_budget_reached",
        provider_used="test-llm",
    )
    pc_suffix = f"（暂不分享：{format_share_block_reason('companion_daily_budget_reached')}）"
    assert dec_pc.reason.endswith(pc_suffix)
    assert len(dec_pc.reason) <= 120

    # Case 3: No override -> debug log only
    info_logs.clear()
    debug_logs.clear()
    dec_ok = parse_role_gate_response(
        raw,
        cfg,
        share_channel_available=True,
        share_block_reason="",
        provider_used="test-llm",
    )
    assert dec_ok.allow_share is True
    assert info_logs == []
    assert any("raw_allow_share=True" in line and "final_allow_share=True" in line for line in debug_logs)


@pytest.mark.asyncio
async def test_role_gate_cache_fingerprint_tracks_share_ok_and_clamps_cached_hint() -> None:
    snap_box = {"snap": _make_relaxed_snapshot()}
    snap_box["snap"].chat_context["companion_daily_used"] = 12
    snap_box["snap"].chat_context["companion_daily_limit"] = 12
    snap_box["snap"].chat_context["share_channel_available"] = False

    llm_replies = [
        json.dumps(
            {
                "allow_browse": True,
                "allow_share": False,
                "share_count_hint": 0,
                "reason": "陪伴预算暂满，先静默刷片",
                "suggested_recheck_minutes": 45,
                "mood_keywords": [],
                "platform_preference": "any",
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "allow_browse": True,
                "allow_share": True,
                "share_count_hint": 3,
                "reason": "预算恢复，可以分享",
                "suggested_recheck_minutes": 45,
                "mood_keywords": [],
                "platform_preference": "any",
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "allow_browse": True,
                "allow_share": False,
                "share_count_hint": 0,
                "reason": "视频插件今日分享次数已达上限，改为静默观看",
                "suggested_recheck_minutes": 45,
                "mood_keywords": [],
                "platform_preference": "any",
            },
            ensure_ascii=False,
        ),
    ]
    llm_calls = 0

    class _FakeCtx:
        async def llm_generate(self, **_kwargs: Any) -> Any:
            nonlocal llm_calls
            llm_calls += 1
            return SimpleNamespace(completion_text=llm_replies.pop(0))

    class _FakeBridge:
        context = _FakeCtx()

        async def collect_role_context_snapshot(self, **_kwargs: Any) -> RoleContextSnapshot:
            return snap_box["snap"]

        async def resolve_judge_provider_id_async(self, **_kwargs: Any) -> str:
            return "mock-llm"

        def discover_api(self) -> tuple[Any, str, str]:
            return object(), "test", "7.6.0"

    now_mono = [1000.0]
    gate = RoleBrowseGate(
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        context=_FakeBridge.context,
        config=RoleGateConfig(gate_mode="auto", allow_silent_browse=True, max_share_count_hint=-1),
        clock=lambda: now_mono[0],
    )
    st = gate.status()
    assert st["max_share_count_hint"] == 3
    assert st["browse_only_when_shareable"] is False

    # 1. PC budget full -> cached silent decision
    d1 = await gate.evaluate(share_quota_remaining=3)
    assert d1.allow_share is False
    assert d1.share_block_reason == "companion_daily_budget_reached"
    assert llm_calls == 1

    # 2. PC budget freed within cache TTL -> fingerprint changes -> cache MISS -> fresh allow_share=True!
    now_mono[0] += 60.0
    snap_box["snap"].chat_context["companion_daily_used"] = 0
    snap_box["snap"].chat_context["share_channel_available"] = True
    d2 = await gate.evaluate(share_quota_remaining=3)
    assert d2.tier == "tier1_llm"
    assert d2.allow_share is True
    assert d2.share_count_hint == 3
    assert llm_calls == 2

    # 3. Quota shrinks from 3 -> 1 (still share_ok=True) -> cache HIT with share_count_hint clamped to 1!
    now_mono[0] += 30.0
    d3 = await gate.evaluate(share_quota_remaining=1)
    assert d3.tier == "cache"
    assert d3.allow_share is True
    assert d3.share_count_hint == 1
    assert llm_calls == 2

    # 4. Quota hits 0 (share_ok flips False) -> fingerprint changes -> cache MISS (no stale positive reason)!
    now_mono[0] += 30.0
    d4 = await gate.evaluate(share_quota_remaining=0)
    assert d4.tier == "tier1_llm"
    assert d4.allow_share is False
    assert d4.share_block_reason == "video_watch_daily_share_cap_reached"
    assert llm_calls == 3


@pytest.mark.asyncio
async def test_role_gate_aligns_zero_max_share_hint_across_off_standalone_fallback_and_tier0() -> None:
    class _NoCompanionBridge:
        context = SimpleNamespace()

        async def collect_role_context_snapshot(self, **_kwargs: Any) -> None:
            return None

        def discover_api(self) -> tuple[Any, str, str]:
            return None, "", ""

    gate_off = RoleBrowseGate(
        bridge=_NoCompanionBridge(),  # type: ignore[arg-type]
        config=RoleGateConfig(gate_mode="off", max_share_count_hint=0),
    )
    d_off = await gate_off.evaluate(share_quota_remaining=None)
    assert d_off.tier == "disabled"
    assert d_off.allow_share is False
    assert d_off.share_block_reason == "max_shares_per_session_zero"

    gate_solo = RoleBrowseGate(
        bridge=_NoCompanionBridge(),  # type: ignore[arg-type]
        config=RoleGateConfig(gate_mode="auto", max_share_count_hint=0),
    )
    d_solo = await gate_solo.evaluate(share_quota_remaining=None)
    assert d_solo.tier == "standalone"
    assert d_solo.allow_share is False
    assert d_solo.share_block_reason == "max_shares_per_session_zero"

    class _ConnectedZeroBridge:
        context = SimpleNamespace()

        async def collect_role_context_snapshot(self, **_kwargs: Any) -> RoleContextSnapshot:
            return _make_relaxed_snapshot()

        async def resolve_judge_provider_id_async(self, **_kwargs: Any) -> str:
            return ""

        def discover_api(self) -> tuple[Any, str, str]:
            return object(), "test", "7.6.0"

    # Tier 0 blocks immediately when max_share_count_hint=0 and browse_only_when_shareable=True
    gate_t0 = RoleBrowseGate(
        bridge=_ConnectedZeroBridge(),  # type: ignore[arg-type]
        config=RoleGateConfig(
            gate_mode="auto",
            max_share_count_hint=0,
            allow_silent_browse=True,
            browse_only_when_shareable=True,
        ),
    )
    d_t0 = await gate_t0.evaluate(share_quota_remaining=None)
    assert d_t0.tier == "tier0"
    assert d_t0.allow_browse is False
    assert d_t0.allow_share is False
    assert d_t0.share_block_reason == "max_shares_per_session_zero"

    # fallback_open respects max_share_count_hint=0
    gate_fb = RoleBrowseGate(
        bridge=_ConnectedZeroBridge(),  # type: ignore[arg-type]
        config=RoleGateConfig(
            gate_mode="auto",
            max_share_count_hint=0,
            allow_silent_browse=True,
            fail_closed_when_companion_connected=False,
        ),
    )
    d_fb = await gate_fb.evaluate(share_quota_remaining=None)
    assert d_fb.tier == "fallback_open"
    assert d_fb.allow_share is False
    assert d_fb.share_block_reason == "max_shares_per_session_zero"


@pytest.mark.asyncio
async def test_proactive_non_background_and_dry_run_do_not_pollute_recheck_and_non_retry_exits_reset_floor(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "issue50_recheck.sqlite3")
    await store.initialize()
    try:
        class _StaticGate:
            async def evaluate(self, **_kwargs: Any) -> Any:
                return SimpleNamespace(
                    allow_browse=True,
                    allow_share=False,
                    share_count_hint=0,
                    reason="先静默逛逛",
                    suggested_recheck_minutes=30,
                    mood_keywords=[],
                    platform_preference="any",
                    tier="tier1_llm",
                )

        class _EmptyHttp:
            async def fetch_hot_search(self, *, limit: int = 10) -> list[Any]:
                return []

        orch = ProactiveBrowseOrchestrator(
            http_transport=_EmptyHttp(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=SimpleNamespace(context=SimpleNamespace()),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(browser_enabled=False),
            proactive_config=ProactiveConfig(
                browse_platforms=("douyin",),
                browse_sources=("hot_search",),
                interval_minutes=180,
                jitter_minutes=0,
                daily_watch_limit=2,
            ),
            role_gate=_StaticGate(),  # type: ignore[arg-type]
        )

        # 1. Manual run_once (is_background=False) MUST NOT touch background `_next_recheck_minutes`
        orch._next_recheck_minutes = 45
        res_manual = await orch.run_once(is_background=False, dry_run=False)
        assert res_manual.status == "no_new_candidates"
        assert orch._next_recheck_minutes == 45

        # 2. Background dry_run=True MUST NOT touch background `_next_recheck_minutes`
        orch._next_recheck_minutes = 45
        res_dry = await orch.run_once(is_background=True, dry_run=True)
        assert res_dry.status == "no_new_candidates"
        assert orch._next_recheck_minutes == 45

        # 3. Background no_new_candidates (non-dry-run) resets short recheck to None (interval_minutes)
        res_bg_empty = await orch.run_once(is_background=True, dry_run=False)
        assert res_bg_empty.status == "no_new_candidates"
        assert orch._next_recheck_minutes is None

        # 4. Background watch_cap_reached clears stale short recheck even before role_gate runs!
        await store.increment_usage(watches=2)
        orch._next_recheck_minutes = 30
        res_cap = await orch.run_once(is_background=True, dry_run=False)
        assert res_cap.status == "watch_cap_reached"
        assert orch._next_recheck_minutes is None

        # 5. Direct floor semantics: skipped_pure_ad clears; role_gate_blocked / watch_failed / cooldown keep short recheck
        orch._next_recheck_minutes = 40
        orch._apply_post_run_recheck_floor(SimpleNamespace(status="skipped_pure_ad", watched_count=0))
        assert orch._next_recheck_minutes is None

        for keep_status in ("role_gate_blocked", "watch_failed", "share_contact_recent_cooldown"):
            orch._next_recheck_minutes = 30
            orch._apply_post_run_recheck_floor(SimpleNamespace(status=keep_status, watched_count=0))
            assert orch._next_recheck_minutes == 30
    finally:
        await store.close()
