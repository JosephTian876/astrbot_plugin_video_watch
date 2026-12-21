"""Tests for SystemOne <=16 question auto-chunking, per-scene circuit breaker isolation,
and read-only pre-watch proactive cooldown pre-check.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import types
from typing import Any

import pytest

from tests.test_decision_client_and_api import (
    _FakeDecisionProvider,
    _HostBooleanAns,
    _HostChoiceAns,
    _HostScoreAns,
    _fake_runtime_types,
)
from tests.test_decision_proactive_and_taste import _sample_candidate, _sample_digest
from tests.test_delivered_proactive_cooldown import _InMemoryCompanionRuntime
from tests.test_issues_30_31_companion import (
    _FakeMultiTargetPCAPI,
    _install_fake_pc,
)
from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig, ShareOutcome
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import WatchResult
from video_watch.decision_client import (
    AstrBotDecisionClient,
    BooleanQuestionSpec,
    ChoiceQuestionSpec,
    ScoreQuestionSpec,
)
from video_watch.models import WatchConfig
from video_watch.store import WatchStore


def _build_triage_questions(n_candidates: int = 12) -> dict[str, Any]:
    """Mirror `proactive._decision_rerank_candidates` 2*N + 1 question layout (25 questions for N=12)."""
    qs: dict[str, Any] = {}
    for idx in range(n_candidates):
        qs[f"c{idx}_fit"] = ScoreQuestionSpec(
            instructions=f"候选 c{idx} 匹配度",
            criteria=[f"lv{i}" for i in range(10)],
        )
        qs[f"c{idx}_spam"] = BooleanQuestionSpec(instructions=f"候选 c{idx} 是否广告")
    qs["best_idx"] = ChoiceQuestionSpec(
        instructions="选最推荐的一条",
        options={str(i): f"候选 c{i}" for i in range(n_candidates)},
    )
    return qs


@pytest.mark.asyncio
async def test_system_one_auto_chunks_over_16_questions_while_gemini_stays_single_batch() -> None:
    rtypes = _fake_runtime_types()
    questions = _build_triage_questions(12)
    assert len(questions) == 25

    chunk_sizes_s1: list[int] = []

    def _s1_handler(q_map: dict[str, Any], state: Any, _retries: Any) -> dict[str, Any]:
        chunk_sizes_s1.append(len(q_map))
        if len(q_map) > 16:
            raise RuntimeError("HTTP 422 JEV_INVALID_REQUEST: max 16 questions")
        out: dict[str, Any] = {}
        for k in q_map:
            if k.endswith("_fit"):
                idx = int(k[1:].split("_")[0])
                out[k] = _HostScoreAns(score=float(idx % 9), legend={}, probabilities={})
            elif k.endswith("_spam"):
                out[k] = _HostBooleanAns(probability=0.05)
            elif k == "best_idx":
                out[k] = _HostChoiceAns(
                    choice="11", probability=0.82, probabilities={"11": 0.82, "0": 0.18}
                )
        return out

    s1_prov = _FakeDecisionProvider(
        "xingqiao-jev",
        ptype="system_one_decision",
        supports_multimodal=False,
        handler=_s1_handler,
    )
    dc_s1 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="xingqiao-jev"),
        runtime_types=rtypes,
        mock_providers=[s1_prov],
    )

    res_s1 = await dc_s1.ask_batch(
        scene="candidate_triage",
        state={"candidates": [f"c{i}" for i in range(12)]},
        questions=questions,
    )
    assert res_s1 is not None
    assert chunk_sizes_s1 == [16, 9]
    assert len(res_s1.answers) == 25
    assert res_s1.answers["best_idx"].choice == "11"
    assert res_s1.answers["c11_fit"].score == 2.0  # 11 % 9 == 2
    assert res_s1.answers["c0_spam"].probability == 0.05
    assert dc_s1.breaker_state_for("candidate_triage") == "closed"

    # Gemini provider keeps all 25 questions in a single request
    chunk_sizes_gem: list[int] = []

    def _gem_handler(q_map: dict[str, Any], state: Any, _retries: Any) -> dict[str, Any]:
        chunk_sizes_gem.append(len(q_map))
        return _s1_handler({k: v for k, v in q_map.items()}, state, _retries) if len(q_map) <= 16 else {
            k: (
                _HostScoreAns(score=5.0, legend={}, probabilities={})
                if k.endswith("_fit")
                else (
                    _HostBooleanAns(probability=0.1)
                    if k.endswith("_spam")
                    else _HostChoiceAns(choice="3", probability=0.9, probabilities={"3": 0.9})
                )
            )
            for k in q_map
        }

    gem_prov = _FakeDecisionProvider(
        "gemini-decision-2",
        ptype="gemini_decision",
        supports_multimodal=True,
        handler=_gem_handler,
    )
    dc_gem = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="gemini-decision-2"),
        runtime_types=rtypes,
        mock_providers=[gem_prov],
    )
    res_gem = await dc_gem.ask_batch(
        scene="candidate_triage",
        state="candidate state",
        questions=questions,
    )
    assert res_gem is not None
    assert chunk_sizes_gem == [25]
    assert len(res_gem.answers) == 25
    assert res_gem.answers["best_idx"].choice == "3"


@pytest.mark.asyncio
async def test_system_one_chunked_candidate_triage_end_to_end_with_12_candidates(
    tmp_path: Any,
) -> None:
    """12 candidates -> 25 questions succeeds cleanly on SystemOne via auto-chunking."""
    rtypes = _fake_runtime_types()
    store = WatchStore(tmp_path / "triage_12.sqlite3")
    await store.initialize()
    try:
        cands = [
            _sample_candidate(f"BV1CAND000{i:02d}", title=f"测试日常视频 {i}", diggs=1000 + i * 100)
            for i in range(12)
        ]
        triaged = [(5.0 - i * 0.1, "rule", c) for i, c in enumerate(cands)]
        call_sizes: list[int] = []

        def _s1_triage(q_map: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
            call_sizes.append(len(q_map))
            assert len(q_map) <= 16
            out: dict[str, Any] = {}
            for k in q_map:
                if k.endswith("_fit"):
                    idx = int(k[1:].split("_")[0])
                    out[k] = _HostScoreAns(score=9.0 if idx == 10 else 4.0, legend={}, probabilities={})
                elif k.endswith("_spam"):
                    idx = int(k[1:].split("_")[0])
                    out[k] = _HostBooleanAns(probability=0.92 if idx == 0 else 0.05)
                elif k == "best_idx":
                    out[k] = _HostChoiceAns(choice="10", probability=0.85, probabilities={"10": 0.85})
            return out

        prov = _FakeDecisionProvider(
            "system-one", ptype="system_one_decision", supports_multimodal=False, handler=_s1_triage
        )
        dc = AstrBotDecisionClient(
            context=None,
            config=WatchConfig(decision_provider_id="system-one"),
            runtime_types=rtypes,
            mock_providers=[prov],
        )
        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
            bridge=types.SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
            decision_client=dc,
        )
        notes: list[str] = []
        reordered, used_dec = await orch._decision_rerank_candidates(
            triaged, persona_taste_profile="喜欢日常视频", taste_summary="", notes=notes
        )
        assert used_dec is True
        assert call_sizes == [16, 9]
        assert reordered[0][2].media_id == "BV1CAND00010"
        assert all(item[2].media_id != "BV1CAND00000" for item in reordered)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_system_one_chunk_float32_recovery_and_chunk_failure_isolation() -> None:
    rtypes = _fake_runtime_types()
    questions = _build_triage_questions(9)  # 19 questions -> [16, 3]

    def _f32_chunk2_handler(q_map: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        if "best_idx" in q_map:
            # Simulate float32 softmax sum mismatch on chunk 2
            payload = {
                "c8_fit": {"probabilities": {"0": 0.1, "1": 0.1, "2": 0.1, "3": 0.1, "4": 0.1, "5": 0.1, "6": 0.1, "7": 0.1, "8": 0.1, "9": 0.1008}},
                "c8_spam": {"probability": 0.04},
                "best_idx": {"choice": "8", "probability": 0.72, "probabilities": {"8": 0.72, "0": 0.281}},
            }
            raise rtypes.DecisionError(
                f"invalid choice answer for best_idx: probabilities sum to 1.001 raw={json.dumps(payload)}"
            )
        return {
            k: (
                _HostScoreAns(score=5.0, legend={}, probabilities={})
                if k.endswith("_fit")
                else _HostBooleanAns(probability=0.05)
            )
            for k in q_map
        }

    prov = _FakeDecisionProvider(
        "s1-f32", ptype="system_one_decision", supports_multimodal=False, handler=_f32_chunk2_handler
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="s1-f32"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )
    res = await dc.ask_batch(scene="candidate_triage", state="ctx", questions=questions)
    assert res is not None
    assert res.recovered_from_float32 is True
    assert len(res.answers) == 19
    assert res.answers["best_idx"].choice == "8"
    assert dc.breaker_state_for("candidate_triage") == "closed"

    # Non-recoverable error on chunk 2 aborts whole batch and records failure cleanly
    def _fail_chunk2_handler(q_map: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        if "best_idx" in q_map:
            raise RuntimeError("upstream 502 on chunk 2")
        return {
            k: (
                _HostScoreAns(score=5.0, legend={}, probabilities={})
                if k.endswith("_fit")
                else _HostBooleanAns(probability=0.05)
            )
            for k in q_map
        }

    prov_fail = _FakeDecisionProvider(
        "s1-fail2", ptype="system_one_decision", supports_multimodal=False, handler=_fail_chunk2_handler
    )
    dc_fail = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="s1-fail2"),
        runtime_types=rtypes,
        mock_providers=[prov_fail],
        failure_threshold=2,
    )
    assert await dc_fail.ask_batch(scene="candidate_triage", state="ctx", questions=questions) is None
    assert await dc_fail.ask_batch(scene="candidate_triage", state="ctx", questions=questions) is None
    assert dc_fail.breaker_state_for("candidate_triage") == "open"


@pytest.mark.asyncio
async def test_circuit_breaker_isolated_per_scene_not_reset_by_other_scenes() -> None:
    rtypes = _fake_runtime_types()
    now_clock = {"t": 100.0}
    fail_scenes: set[str] = {"candidate_triage"}
    calls_by_scene: dict[str, int] = {}

    def _scene_handler(q_map: dict[str, Any], state: Any, _r: Any) -> dict[str, Any]:
        sc = str(state)
        calls_by_scene[sc] = calls_by_scene.get(sc, 0) + 1
        if sc in fail_scenes:
            raise RuntimeError(f"HTTP 422 on {sc}")
        return {k: _HostBooleanAns(probability=0.8) for k in q_map}

    prov = _FakeDecisionProvider(
        "s1-iso", ptype="system_one_decision", supports_multimodal=False, handler=_scene_handler
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="s1-iso"),
        runtime_types=rtypes,
        mock_providers=[prov],
        clock=lambda: now_clock["t"],
        failure_threshold=3,
        cooldown_s=60.0,
    )
    q = {"ok": BooleanQuestionSpec("check")}

    # Interleave candidate_triage failures with role_gate & taste_and_gate successes:
    # other scenes MUST NOT reset candidate_triage's consecutive failure counter!
    assert await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q) is None
    rg1 = await dc.ask_batch(scene="role_gate", state="role_gate", questions=q)
    assert rg1 is not None and rg1.answers["ok"].probability == 0.8

    assert await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q) is None
    tg1 = await dc.ask_batch(scene="taste_and_gate", state="taste_and_gate", questions=q)
    assert tg1 is not None

    assert await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q) is None

    # candidate_triage breaker is now OPEN, while role_gate & taste_and_gate remain CLOSED & usable!
    assert dc.breaker_state_for("candidate_triage") == "open"
    assert dc.is_available_for("candidate_triage") is False
    assert dc.breaker_state_for("role_gate") == "closed"
    assert dc.is_available_for("role_gate") is True
    assert dc.breaker_state_for("taste_and_gate") == "closed"
    assert dc.breaker_state == "open"

    snap = dc.status()["breaker"]
    assert snap["state"] == "open"
    assert snap["scenes"]["candidate_triage"]["state"] == "open"
    assert snap["scenes"]["role_gate"]["state"] == "closed"

    # Further candidate_triage call short-circuits without hitting provider
    before_ct = calls_by_scene["candidate_triage"]
    assert await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q) is None
    assert calls_by_scene["candidate_triage"] == before_ct

    # Meanwhile role_gate still works and STILL does not reset candidate_triage!
    rg2 = await dc.ask_batch(scene="role_gate", state="role_gate", questions=q)
    assert rg2 is not None
    assert dc.breaker_state_for("candidate_triage") == "open"

    # Advance clock past cooldown -> candidate_triage enters half_open and recovers on success
    now_clock["t"] += 65.0
    assert dc.breaker_state_for("candidate_triage") == "half_open"
    fail_scenes.clear()
    ct_ok = await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q)
    assert ct_ok is not None
    assert dc.breaker_state_for("candidate_triage") == "closed"
    assert dc.breaker_state == "closed"

    # Provider change resets all open scene breakers
    fail_scenes.add("candidate_triage")
    for _ in range(3):
        await dc.ask_batch(scene="candidate_triage", state="candidate_triage", questions=q)
    assert dc.breaker_state_for("candidate_triage") == "open"
    dc.update_config(WatchConfig(decision_provider_id="other-provider"))
    assert dc.breaker_state_for("candidate_triage") == "closed"
    assert dc.breaker_state == "closed"


@pytest.mark.asyncio
async def test_proactive_precheck_skips_download_and_watch_on_confirmed_delivered_cooldown(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read-only pre-check eliminates wasted discovery/download/VLM watch when companion delivered recently."""
    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now

    rt = _InMemoryCompanionRuntime()
    store = WatchStore(tmp_path / "precheck_delivered.sqlite3")
    await store.initialize()
    try:
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-deliv", "task-deliv", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-1",
                "proactive.contact",
                "delivered",
                "",
                json.dumps({"source_ref": "cid-deliv"}),
                (now - timedelta(minutes=18)).isoformat(),
            ),
        )
        rt.conn.commit()
        api.application.runtime = rt

        contact_calls = {"count": 0}
        publish_calls = {"count": 0}

        async def _forbid_contact(*_a: Any, **_kw: Any) -> Any:
            contact_calls["count"] += 1
            raise AssertionError("pre-check must be strictly read-only and never call contact()")

        def _forbid_publish(*_a: Any, **_kw: Any) -> Any:
            publish_calls["count"] += 1
            raise AssertionError("pre-check must be strictly read-only and never call publish()")

        api.proactive.contact = _forbid_contact
        api.proactive.sources.publish = _forbid_publish
        _install_fake_pc(monkeypatch, api)

        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        blocked, reason = await bridge.check_proactive_share_cooldown(platform_filter="aiocqhttp", now=now)
        assert blocked is True
        assert reason == "contact_recent_cooldown"
        assert contact_calls["count"] == 0
        assert publish_calls["count"] == 0

        bili_calls = {"count": 0}
        watch_calls = {"count": 0}

        class _SpyBiliHttp:
            async def fetch_home_rcmd(self, **_kw: Any) -> list[Any]:
                bili_calls["count"] += 1
                return [_sample_candidate("BV1WASTE0001", title="不应被白看的视频")]

        class _SpyWatchService:
            async def watch_ref(self, target_ref: str, **_kw: Any) -> WatchResult:
                watch_calls["count"] += 1
                return WatchResult(digest=_sample_digest("BV1WASTE0001", self_score=8.5))

        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_SpyBiliHttp(),  # type: ignore[arg-type]
            watch_service=_SpyWatchService(),  # type: ignore[arg-type]
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                qq_share_mode="message_only",
                bilibili_qq_share_mode="smart_miniapp_video_link",
                allow_silent_browse=True,
            ),
        )
        orch._next_recheck_minutes = 180

        # 1. Background autonomous run skips BEFORE discovery/download/watch!
        bg_res = await orch.run_once(bypass_role_gate=True, is_background=True)
        assert bg_res.status == "share_contact_recent_cooldown"
        assert bg_res.watched_count == 0
        assert bg_res.candidates_discovered == 0
        assert bili_calls["count"] == 0
        assert watch_calls["count"] == 0
        assert orch._next_recheck_minutes == 30
        assert any("只读冷却前置预检" in n for n in bg_res.notes)

        # 2. dry_run=True is NOT skipped by share cooldown pre-check
        dry_res = await orch.run_once(bypass_role_gate=True, is_background=True, dry_run=True)
        assert dry_res.status == "watched_dry_run"
        assert bili_calls["count"] == 1
        assert watch_calls["count"] == 1

        # 3. Manual foreground browse (is_background=False) with dry_run=False still executes discovery
        bili_calls["count"] = 0
        watch_calls["count"] = 0
        await orch.store.mark_skipped("bilibili:BV1WASTE0001", platform="bilibili", reason="reset")
        # Use dry_run=True only to avoid hitting _forbid_contact after watch, verifying precheck did not short-circuit
        fg_res = await orch.run_once(bypass_role_gate=True, is_background=False, keyword="咖啡", dry_run=False)
        assert fg_res.status != "share_contact_recent_cooldown"
    finally:
        rt.close()
        await store.close()


@pytest.mark.asyncio
async def test_proactive_precheck_fails_open_on_failed_task_legacy_stub_and_mixed_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale crashed tasks, legacy stubs without ledger, or partial multi-target availability MUST fail-open."""
    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Crashed proactive.compose task with ZERO delivered rows -> NOT blocked
    api_failed = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_failed.application.now = lambda: now
    rt_fail = _InMemoryCompanionRuntime()
    try:
        rt_fail.conn.execute(
            "INSERT INTO execution_tasks VALUES (?, ?, ?, ?, ?)",
            ("task-crash", "aiocqhttp_main:10000033", "proactive.compose", "failed", (now - timedelta(minutes=10)).isoformat()),
        )
        rt_fail.conn.commit()
        api_failed.application.runtime = rt_fail
        _install_fake_pc(monkeypatch, api_failed)
        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        assert await bridge.check_proactive_share_cooldown(platform_filter="aiocqhttp", now=now) == (False, "")
    finally:
        rt_fail.close()

    # 2. Legacy minimal companion stub (no rhythm_snapshot, no runtime) -> fail-open (False, "")
    api_legacy = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_legacy.application.now = lambda: now
    _install_fake_pc(monkeypatch, api_legacy)
    bridge_legacy = CompanionBridge(context=None, config=CompanionBridgeConfig())
    assert await bridge_legacy.check_proactive_share_cooldown(platform_filter="aiocqhttp", now=now) == (False, "")

    # 3. Multi-target: target 1 in delivered cooldown, target 2 clear -> NOT blocked (fail-open)
    api_multi = _FakeMultiTargetPCAPI(
        candidates=("10000033", "20000044"),
        core_candidates=("10000033", "20000044"),
    )
    api_multi.application.now = lambda: now
    rt_multi = _InMemoryCompanionRuntime()
    try:
        rt_multi.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-t1", "task-t1", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt_multi.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-t1",
                "proactive.contact",
                "delivered",
                "",
                json.dumps({"source_ref": "cid-t1"}),
                (now - timedelta(minutes=10)).isoformat(),
            ),
        )
        rt_multi.conn.commit()
        api_multi.application.runtime = rt_multi
        _install_fake_pc(monkeypatch, api_multi)
        bridge_multi = CompanionBridge(context=None, config=CompanionBridgeConfig())
        assert await bridge_multi.check_proactive_share_cooldown(platform_filter="aiocqhttp", now=now) == (False, "")

        # Now put target 2 in-flight as well -> ALL targets blocked -> returns (True, "contact_recent_cooldown")
        rt_multi.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-t2", "task-t2", "aiocqhttp_main:20000044", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt_multi.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-t2",
                "proactive.contact",
                "pending",
                "",
                json.dumps({"source_ref": "cid-t2", "deadline_at": (now + timedelta(minutes=10)).isoformat()}),
                None,
            ),
        )
        rt_multi.conn.commit()
        assert await bridge_multi.check_proactive_share_cooldown(platform_filter="aiocqhttp", now=now) == (
            True,
            "contact_recent_cooldown",
        )
    finally:
        rt_multi.close()
