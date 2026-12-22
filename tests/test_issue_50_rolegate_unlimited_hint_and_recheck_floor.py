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
