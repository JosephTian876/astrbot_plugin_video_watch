"""Tests for delivered-only proactive cooldown check with backward compatibility."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sqlite3
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_issues_30_31_companion import (
    _FakeMultiTargetPCAPI,
    _FakeOutcome,
    _FakeRunResult,
    _FakeTaskRecord,
    _install_fake_pc,
    _sample_digest,
)
from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig, ShareOutcome
from video_watch.companion.proactive import (
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
    is_delivered_proactive_cooldown,
)
from video_watch.models import WatchConfig
from video_watch.store import WatchStore


class _InMemoryCompanionRuntime:
    """Minimal read-only SQLite companion runtime matching private_companion schema."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE execution_tasks (
                task_id TEXT PRIMARY KEY,
                origin_key TEXT NOT NULL,
                kind TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE proactive_contacts (
                contact_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                origin_key TEXT NOT NULL,
                record_json TEXT NOT NULL,
                body TEXT NOT NULL
            );
            CREATE TABLE background_deliveries (
                delivery_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                state TEXT NOT NULL,
                reason TEXT,
                request_json TEXT NOT NULL,
                delivered_at TEXT
            );
            """
        )

    def read_one(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return self.conn.execute(sql, params).fetchone()

    def close(self) -> None:
        self.conn.close()


def _cooldown_failure(message: str = "another proactive contact ran within the mutual cooldown window") -> Any:
    return SimpleNamespace(
        is_success=False,
        value=None,
        failure=SimpleNamespace(code="contact_recent_cooldown", message=message),
    )


def _attach_anchored_schedule(api: _FakeMultiTargetPCAPI, role_text: str = "自然活泼的陪伴角色人设") -> None:
    import hashlib

    role_hash = hashlib.sha256(
        json.dumps(role_text, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    api.application.contact_schedule = SimpleNamespace(
        latest_conversation=lambda _ctx: {"batch_id": "batch-1", "role_instruction": role_text},
        _origin=lambda _ctx, batch_id, _at: (
            {"batch_id": batch_id, "role_hash": role_hash},
            {"role_instruction": role_text},
        ),
    )


def test_is_delivered_proactive_cooldown_new_and_legacy_signals() -> None:
    # 1. Failed / crashed / skipped / cancelled / pending tasks MUST NEVER trigger cooldown
    for bad_state in ("failed", "crashed", "error", "unhandled_exception", "skipped", "cancelled", "pending", "expired"):
        assert is_delivered_proactive_cooldown({"state": bad_state, "recent_contact_cooldown": True}) is False
        assert is_delivered_proactive_cooldown({"delivery_state": bad_state, "contact_recent_cooldown": True}) is False
        assert is_delivered_proactive_cooldown({"last_contact_state": bad_state}) is False

    assert is_delivered_proactive_cooldown({"delivered": False, "recent_contact_cooldown": True}) is False
    assert is_delivered_proactive_cooldown({"recent_contact_delivered": False, "contact_recent_cooldown": True}) is False
    assert is_delivered_proactive_cooldown({"minutes_since_last_delivery": None, "recent_contact_cooldown": True}) is False
    assert is_delivered_proactive_cooldown({"last_delivered_at": None, "recent_contact_cooldown": True}) is False

    # 2. Confirmed delivered contacts inside cooldown window MUST trigger cooldown
    assert is_delivered_proactive_cooldown({"delivery_state": "delivered"}) is True
    assert is_delivered_proactive_cooldown({"delivered": True}) is True
    assert is_delivered_proactive_cooldown({"recent_contact_delivered": True}) is True
    assert is_delivered_proactive_cooldown({"minutes_since_last_delivery": 25, "cooldown_minutes": 60}) is True
    assert is_delivered_proactive_cooldown(
        {"delivery_state": "delivered", "minutes_since_last_delivery": 15}, cooldown_minutes=45
    ) is True

    # 3. Confirmed delivery OUTSIDE cooldown window MUST NOT block
    assert is_delivered_proactive_cooldown({"minutes_since_last_delivery": 75, "cooldown_minutes": 60}) is False
    assert is_delivered_proactive_cooldown(
        {"delivery_state": "delivered", "minutes_since_last_delivery": 65}, cooldown_minutes=60
    ) is False

    # 4. Legacy boolean-only payloads remain smoothly compatible
    assert is_delivered_proactive_cooldown({"contact_recent_cooldown": True}) is True
    assert is_delivered_proactive_cooldown({"recent_contact_cooldown": True}) is True
    assert is_delivered_proactive_cooldown({"contact_recent_cooldown": False}) is False
    assert is_delivered_proactive_cooldown(None) is False
    assert is_delivered_proactive_cooldown({}) is False


@pytest.mark.asyncio
async def test_failed_proactive_compose_task_does_not_block_video_share_via_sqlite_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed proactive.compose task must NOT block video share when zero deliveries exist."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now
    _attach_anchored_schedule(api)

    rt = _InMemoryCompanionRuntime()
    try:
        # Insert a crashed proactive.compose task 57 minutes ago (ZERO background_deliveries rows!)
        rt.conn.execute(
            "INSERT INTO execution_tasks VALUES (?, ?, ?, ?, ?)",
            ("task-crashed-1", "aiocqhttp_main:10000033", "proactive.compose", "failed", (now - timedelta(minutes=57)).isoformat()),
        )
        # Also insert a FAILED delivery row 10 minutes ago (not 'delivered'!)
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-fail", "task-crashed-2", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "draft"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            ("deliv-fail", "proactive.contact", "failed", "ValueError", json.dumps({"source_ref": "cid-fail"}), None),
        )
        rt.conn.commit()
        api.application.runtime = rt

        # Simulate unpatched private_companion: rejects anchored automatic_origin with contact_recent_cooldown,
        # accepts unanchored retry (automatic_origin=None).
        calls: list[dict[str, Any]] = []

        async def _contact(ctx: Any, opportunity: Any, intents: Any, **kwargs: Any) -> Any:
            calls.append({"opp": opportunity.opportunity_id, "origin": kwargs.get("automatic_origin")})
            if kwargs.get("automatic_origin") is not None:
                return _cooldown_failure()
            return _FakeOutcome(is_success=True, value=_FakeRunResult(task=_FakeTaskRecord(result_ref="cid-video-ok")))

        api.proactive.contact = _contact
        _install_fake_pc(monkeypatch, api)

        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        out = await bridge.submit_proactive_share(_sample_digest(), reason="好视频分享", now=now)

        assert out.accepted is True
        assert out.reason == "ok"
        assert out.delivered_count == 1
        assert len(calls) == 2
        assert calls[0]["origin"] is not None
        assert calls[1]["origin"] is None
        assert calls[0]["opp"] != calls[1]["opp"]
    finally:
        rt.close()


@pytest.mark.asyncio
async def test_actual_delivered_proactive_contact_honors_cooldown_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When companion ACTUALLY delivered a proactive contact within cooldown, video_watch MUST respect it."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now
    _attach_anchored_schedule(api)

    rt = _InMemoryCompanionRuntime()
    try:
        # Insert a real DELIVERED proactive contact 20 minutes ago!
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-real", "task-real-1", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-real",
                "proactive.contact",
                "delivered",
                "",
                json.dumps({"source_ref": "cid-real"}),
                (now - timedelta(minutes=20)).isoformat(),
            ),
        )
        rt.conn.commit()
        api.application.runtime = rt

        calls: list[Any] = []

        async def _contact(ctx: Any, opportunity: Any, intents: Any, **kwargs: Any) -> Any:
            calls.append(kwargs.get("automatic_origin"))
            return _cooldown_failure()

        api.proactive.contact = _contact
        _install_fake_pc(monkeypatch, api)

        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        out = await bridge.submit_proactive_share(_sample_digest(), reason="测试冷却", now=now)

        assert out.accepted is False
        assert out.reason.startswith("contact_recent_cooldown")
        assert out.skipped_count == 1
        assert len(calls) == 1  # Strictly NO retry when genuinely delivered!
    finally:
        rt.close()


@pytest.mark.asyncio
async def test_rhythm_snapshot_and_legacy_stub_cooldown_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)

    # A. Companion exposing `budget.rhythm_snapshot()` with minutes_since_last_delivery=None (0 delivered) -> retries & succeeds
    api_rhythm = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_rhythm.application.now = lambda: now
    _attach_anchored_schedule(api_rhythm)
    api_rhythm.proactive.preferences = SimpleNamespace(
        read=lambda _ctx, observed_at=None: SimpleNamespace(values={"min_interval_minutes": 60})
    )
    api_rhythm.proactive.budget = SimpleNamespace(
        rhythm_snapshot=lambda _ctx, _prefs, _at: {"minutes_since_last_delivery": None, "delivered_today": 0}
    )

    async def _contact_retry(ctx: Any, opportunity: Any, intents: Any, **kwargs: Any) -> Any:
        if kwargs.get("automatic_origin") is not None:
            return _cooldown_failure()
        return _FakeOutcome(is_success=True, value=_FakeRunResult())

    api_rhythm.proactive.contact = _contact_retry
    _install_fake_pc(monkeypatch, api_rhythm)
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
    out_rhythm = await bridge.submit_proactive_share(_sample_digest(), now=now)
    assert out_rhythm.accepted is True

    # B. Legacy minimal stub exposing NEITHER rhythm_snapshot NOR runtime -> preserves fail-safe cooldown
    api_legacy = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_legacy.application.now = lambda: now
    _attach_anchored_schedule(api_legacy)
    api_legacy.proactive.contact = _contact_retry
    _install_fake_pc(monkeypatch, api_legacy)
    out_legacy = await bridge.submit_proactive_share(_sample_digest(), now=now)
    assert out_legacy.accepted is False
    assert out_legacy.reason.startswith("contact_recent_cooldown")


@pytest.mark.asyncio
async def test_orchestrator_cooldown_gate_retries_stale_failed_signal_and_honors_delivered(
    tmp_path: Any,
) -> None:
    store = WatchStore(tmp_path / "cooldown_orch.sqlite3")
    await store.initialize()
    try:
        # Bridge stub reporting a failed task cooldown signal on first call, succeeding when retried with bypass_stale_cooldown
        calls: list[bool] = []

        class _StubBridge:
            def get_recent_cooldown_signal(self) -> dict[str, Any]:
                return {"delivery_state": "failed", "recent_contact_cooldown": True}

            async def submit_proactive_share(self, digest: Any, *, bypass_stale_cooldown: bool = False, **kw: Any) -> ShareOutcome:
                calls.append(bypass_stale_cooldown)
                if not bypass_stale_cooldown:
                    return ShareOutcome(False, "private_companion", "contact_recent_cooldown", skipped_count=1)
                return ShareOutcome(True, "private_companion", "ok", delivered_count=1)

        orch = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=_StubBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
        )
        out = await orch._invoke_submit_proactive_share(_sample_digest(), reason="cooldown")
        assert out.accepted is True
        assert calls == [False, True]

        # When signal confirms actual delivery, orchestrator MUST NOT retry and keeps contact_recent_cooldown
        calls_delivered: list[bool] = []

        class _DeliveredBridge:
            def get_recent_cooldown_signal(self) -> dict[str, Any]:
                return {"delivery_state": "delivered", "minutes_since_last_delivery": 12, "cooldown_minutes": 60}

            async def submit_proactive_share(self, digest: Any, *, bypass_stale_cooldown: bool = False, **kw: Any) -> ShareOutcome:
                calls_delivered.append(bypass_stale_cooldown)
                return ShareOutcome(False, "private_companion", "contact_recent_cooldown", skipped_count=1)

        orch.bridge = _DeliveredBridge()  # type: ignore[assignment]
        out_deliv = await orch._invoke_submit_proactive_share(_sample_digest(), reason="cooldown")
        assert out_deliv.accepted is False
        assert out_deliv.reason == "contact_recent_cooldown"
        assert calls_delivered == [False]
    finally:
        await store.close()


def test_role_context_snapshot_prefers_delivered_usage_with_legacy_fallback() -> None:
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
    # New schema with daily_delivered=1 vs daily_used=5 -> prefers 1
    snap_new = bridge._adapt_official_role_context_snapshot(
        {
            "schema": "companion.role-context-snapshot.v1",
            "role_state": {"state": "ready"},
            "proactive_status": {
                "daily_used": 5,
                "daily_delivered": 1,
                "daily_limit": 5,
                "recent_contact_delivered": False,
                "last_contact_state": "failed",
            },
        },
        chosen_uid="10000033",
        version="7.6.4",
    )
    assert snap_new is not None
    assert snap_new.chat_context["companion_daily_used"] == 1
    assert snap_new.chat_context["recent_contact_delivered"] is False
    assert snap_new.chat_context["last_contact_state"] == "failed"

    # Legacy schema without daily_delivered -> falls back smoothly to daily_used=3
    snap_old = bridge._adapt_official_role_context_snapshot(
        {
            "schema": "companion.role-context-snapshot.v1",
            "role_state": {"state": "ready"},
            "proactive_status": {
                "daily_used": 3,
                "daily_limit": 5,
            },
        },
        chosen_uid="10000033",
        version="7.5.9",
    )
    assert snap_old is not None
    assert snap_old.chat_context["companion_daily_used"] == 3


@pytest.mark.asyncio
async def test_sqlite_utc_datetime_handles_z_suffix_and_non_utc_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite fallback compares parsed canonical UTC datetimes, never raw 'Z'/'+'/'-05:00' strings."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now
    _session, app, target_ctx = api.mobile_target_context("10000033")
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())

    async def _check_delivered_at(ts_str: str) -> bool | None:
        rt = _InMemoryCompanionRuntime()
        try:
            rt.conn.execute(
                "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
                ("cid-tz", "task-tz", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
            )
            rt.conn.execute(
                "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
                ("deliv-tz", "proactive.contact", "delivered", "", json.dumps({"source_ref": "cid-tz"}), ts_str),
            )
            rt.conn.commit()
            app.runtime = rt
            return await bridge.has_recent_delivered_contact(
                api=api, application=app, target_ctx=target_ctx, at=now, cooldown_s=3600.0
            )
        finally:
            rt.close()

    # 1. Local +08:00 timestamp 20 minutes ago (21:10:41+08:00 == 13:10:41Z) -> INSIDE window (True)
    assert await _check_delivered_at("2026-12-16T21:10:41+08:00") is True
    # 2. 'Z' suffix at exact now (13:30:41Z): previously failed `'Z' <= '+'` text check! -> True
    assert await _check_delivered_at("2026-12-16T13:30:41Z") is True
    # 3. 'Z' suffix at exact expired cutoff (12:30:41Z): previously falsely passed `'Z' > '+'`! -> False
    assert await _check_delivered_at("2026-12-16T12:30:41Z") is False
    # 4. Local +08:00 timestamp 80 minutes ago (20:10:41+08:00 == 12:10:41Z) -> OUTSIDE window (False)
    assert await _check_delivered_at("2026-12-16T20:10:41+08:00") is False


@pytest.mark.asyncio
async def test_real_bridge_wired_to_proactive_orchestrator_delivered_cooldown_contract(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real CompanionBridge exposes get_recent_cooldown_signal & bypass_stale_cooldown for proactive.py."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now

    rt = _InMemoryCompanionRuntime()
    store = WatchStore(tmp_path / "delivered_cooldown_real_bridge.sqlite3")
    await store.initialize()
    try:
        # Zero delivered rows (only a crashed task) and NO contact_schedule (auto_origin=None)
        rt.conn.execute(
            "INSERT INTO execution_tasks VALUES (?, ?, ?, ?, ?)",
            ("task-crashed", "aiocqhttp_main:10000033", "proactive.compose", "failed", (now - timedelta(minutes=15)).isoformat()),
        )
        rt.conn.commit()
        api.application.runtime = rt

        observed_bypass: list[bool] = []

        async def _contact_with_bypass(
            ctx: Any, opportunity: Any, intents: Any, *, bypass_stale_cooldown: bool = False, **kwargs: Any
        ) -> Any:
            observed_bypass.append(bypass_stale_cooldown)
            if not bypass_stale_cooldown:
                return _cooldown_failure()
            return _FakeOutcome(is_success=True, value=_FakeRunResult(task=_FakeTaskRecord(result_ref="cid-ok")))

        api.proactive.contact = _contact_with_bypass
        _install_fake_pc(monkeypatch, api)

        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        orch = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
        )

        # 1. Zero deliveries: orchestrator reads real bridge.get_recent_cooldown_signal() -> retries with bypass=True -> OK!
        out = await orch._invoke_submit_proactive_share(_sample_digest(), reason="cooldown-real", now=now)
        assert out.accepted is True
        assert observed_bypass == [False, True]

        # 2. Insert a REAL delivered contact in +08:00 format -> real bridge refuses bypass & orchestrator does NOT retry!
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-real-tz", "task-real-tz", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-real-tz",
                "proactive.contact",
                "delivered",
                "",
                json.dumps({"source_ref": "cid-real-tz"}),
                "2026-12-16T21:20:00+08:00",
            ),
        )
        rt.conn.commit()
        observed_bypass.clear()
        out_real = await orch._invoke_submit_proactive_share(_sample_digest(), reason="cooldown-real-delivered", now=now)
        assert out_real.accepted is False
        assert out_real.reason.startswith("contact_recent_cooldown")
        assert observed_bypass == [False]
        sig = bridge.get_recent_cooldown_signal()
        assert sig is not None and sig.get("delivered") is True
    finally:
        await store.close()
        rt.close()


@pytest.mark.asyncio
async def test_inflight_proactive_contact_blocks_unanchored_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1: In-flight window/linked-group/SQLite delivery or running task strictly blocks unanchored retry."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())

    # A. proactive.has_inflight_contact returns active stage ("task_in_flight") -> strictly 1 call
    api_stage = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_stage.application.now = lambda: now
    _attach_anchored_schedule(api_stage)
    api_stage.proactive.has_inflight_contact = lambda _ctx, _at: "task_in_flight"
    stage_calls: list[Any] = []

    async def _contact_stage(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
        stage_calls.append(kwargs.get("automatic_origin"))
        return _cooldown_failure()

    api_stage.proactive.contact = _contact_stage
    _install_fake_pc(monkeypatch, api_stage)
    out_stage = await bridge.submit_proactive_share(_sample_digest(), reason="inflight-stage", now=now)
    assert out_stage.accepted is False
    assert out_stage.reason.startswith("contact_recent_cooldown")
    assert len(stage_calls) == 1
    assert out_stage.cooldown_signal is not None and out_stage.cooldown_signal.get("delivered") is True

    # B. Linked-group `group_has_inflight_contact` returns True -> strictly 1 call
    api_group = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api_group.application.now = lambda: now
    _attach_anchored_schedule(api_group)
    api_group.proactive._linked_group_contexts = lambda ctx: (
        SimpleNamespace(group_has_inflight_contact=lambda _ctxs, *, at=None, contacts=None: True),
        SimpleNamespace(group_id="lg-1"),
        (ctx,),
    )
    group_calls: list[Any] = []

    async def _contact_group(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
        group_calls.append(kwargs.get("automatic_origin"))
        return _cooldown_failure()

    api_group.proactive.contact = _contact_group
    _install_fake_pc(monkeypatch, api_group)
    out_group = await bridge.submit_proactive_share(_sample_digest(), reason="inflight-group", now=now)
    assert out_group.accepted is False
    assert len(group_calls) == 1

    # C. SQLite unexpired pending/dispatched/accepted/unknown background_deliveries & running execution_tasks
    rt = _InMemoryCompanionRuntime()
    try:
        api_sql = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
        api_sql.application.now = lambda: now
        api_sql.application.runtime = rt
        _attach_anchored_schedule(api_sql)
        _sess, app, target_ctx = api_sql.mobile_target_context("10000033")

        # Expired pending delivery (deadline <= now) must NOT block
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-exp", "t-exp", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-exp",
                "proactive.contact",
                "pending",
                "",
                json.dumps({"source_ref": "cid-exp", "deadline_at": (now - timedelta(minutes=1)).isoformat()}),
                None,
            ),
        )
        # Diagnostic task must NOT block
        rt.conn.execute(
            "INSERT INTO execution_tasks VALUES (?, ?, ?, ?, ?)",
            ("diagnostic-1", "aiocqhttp_main:10000033", "proactive.compose", "running", now.isoformat()),
        )
        rt.conn.commit()
        assert (
            await bridge.has_recent_delivered_contact(
                api=api_sql, application=app, target_ctx=target_ctx, at=now, cooldown_s=3600.0
            )
            is False
        )

        # Active unexpired dispatched delivery -> MUST block (True)
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-act", "t-act", "aiocqhttp_main:10000033", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-act",
                "proactive.contact",
                "dispatched",
                "",
                json.dumps({"source_ref": "cid-act", "deadline_at": (now + timedelta(minutes=10)).isoformat()}),
                None,
            ),
        )
        rt.conn.commit()
        sql_calls: list[Any] = []

        async def _contact_sql(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
            sql_calls.append(kwargs.get("automatic_origin"))
            return _cooldown_failure()

        api_sql.proactive.contact = _contact_sql
        _install_fake_pc(monkeypatch, api_sql)
        out_sql = await bridge.submit_proactive_share(_sample_digest(), reason="inflight-sql-deliv", now=now)
        assert out_sql.accepted is False
        assert len(sql_calls) == 1

        # Remove active delivery, insert non-terminal execution_task (proactive.judge / running) -> MUST block
        rt.conn.execute("DELETE FROM background_deliveries WHERE delivery_id = 'deliv-act'")
        rt.conn.execute(
            "INSERT INTO execution_tasks VALUES (?, ?, ?, ?, ?)",
            ("task-running-1", "aiocqhttp_main:10000033", "proactive.judge", "running", now.isoformat()),
        )
        rt.conn.commit()
        assert (
            await bridge.has_recent_delivered_contact(
                api=api_sql, application=app, target_ctx=target_ctx, at=now, cooldown_s=3600.0
            )
            is True
        )
    finally:
        rt.close()


@pytest.mark.asyncio
async def test_kill_switch_blocks_inline_and_bypass_unanchored_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-2: Companion kill-switch / automatic_enabled=False blocks both inline and bypass retries."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())

    # A. kill_switch_reason() = 'contact_intensity_off' blocks inline unanchored retry (0 automatic_origin=None calls)
    rt = _InMemoryCompanionRuntime()
    try:
        api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
        api.application.now = lambda: now
        api.application.runtime = rt
        _attach_anchored_schedule(api)
        api.proactive.preferences = SimpleNamespace(
            read=lambda _ctx, observed_at=None: SimpleNamespace(
                kill_switch_reason=lambda: "contact_intensity_off",
                values={"proactive_intensity_preset": "off"},
            )
        )
        origins_seen: list[Any] = []

        async def _contact(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
            origins_seen.append(kwargs.get("automatic_origin"))
            return _cooldown_failure()

        api.proactive.contact = _contact
        _install_fake_pc(monkeypatch, api)

        out = await bridge.submit_proactive_share(_sample_digest(), reason="kill-inline", now=now)
        assert out.accepted is False
        assert out.skipped_count == 1
        assert out.reason == "contact_intensity_off"
        assert len(origins_seen) == 1
        assert origins_seen[0] is not None  # NEVER downgraded to automatic_origin=None!
        assert out.cooldown_signal is not None
        assert out.cooldown_signal.get("kill_switch") is True
        assert out.cooldown_signal.get("already_retried") is True

        # B. bypass_stale_cooldown=True with automatic_enabled=False -> blocked BEFORE calling contact() (0 calls!)
        origins_seen.clear()
        api.proactive.preferences = SimpleNamespace(
            read=lambda _ctx, observed_at=None: SimpleNamespace(
                values={"enabled": True, "automatic_enabled": False},
            )
        )
        out_bypass = await bridge.submit_proactive_share(
            _sample_digest(), reason="kill-bypass", now=now, bypass_stale_cooldown=True
        )
        assert out_bypass.accepted is False
        assert out_bypass.skipped_count == 1
        assert out_bypass.reason == "contact_automatic_disabled"
        assert origins_seen == []

        # C. Master enabled=False -> blocked with proactive_disabled, 0 unanchored calls
        api.proactive.preferences = SimpleNamespace(
            read=lambda _ctx, observed_at=None: SimpleNamespace(values={"enabled": False})
        )
        out_master = await bridge.submit_proactive_share(
            _sample_digest(), reason="kill-master", now=now, bypass_stale_cooldown=True
        )
        assert out_master.accepted is False
        assert out_master.reason == "proactive_disabled"
        assert origins_seen == []
    finally:
        rt.close()


@pytest.mark.asyncio
async def test_cross_account_linked_delivery_blocks_unanchored_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-3: Cross-account `runtime_metadata` (`account-link-delivery:`) blocks unanchored retry."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
    rt = _InMemoryCompanionRuntime()
    try:
        rt.conn.execute(
            "CREATE TABLE runtime_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
        api.application.now = lambda: now
        api.application.runtime = rt
        _attach_anchored_schedule(api)
        _sess, app, target_ctx = api.mobile_target_context("10000033")

        # 1. Expired (>60m) and administrator_test=1 linked deliveries must NOT block
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-admin-link", "t-adm", "douyin_main:9999", json.dumps({"administrator_test": 1}), "test"),
        )
        rt.conn.execute(
            "INSERT INTO runtime_metadata VALUES (?, ?)",
            (
                "account-link-delivery:expired",
                json.dumps(
                    {
                        "source_key": "douyin_main:9999",
                        "target_key": "aiocqhttp_main:10000033",
                        "logical_key": "cid-old-link",
                        "state": "delivered",
                        "at": (now - timedelta(minutes=90)).isoformat(),
                    }
                ),
            ),
        )
        rt.conn.execute(
            "INSERT INTO runtime_metadata VALUES (?, ?)",
            (
                "account-link-delivery:adm",
                json.dumps(
                    {
                        "source_key": "douyin_main:9999",
                        "target_key": "aiocqhttp_main:10000033",
                        "logical_key": "cid-admin-link",
                        "state": "delivered",
                        "at": (now - timedelta(minutes=5)).isoformat(),
                    }
                ),
            ),
        )
        rt.conn.commit()
        assert (
            await bridge.has_recent_delivered_contact(
                api=api, application=app, target_ctx=target_ctx, at=now, cooldown_s=3600.0
            )
            is False
        )

        # 2. Recent cross-account delivered row (with +08:00 offset) -> MUST block unanchored retry!
        rt.conn.execute(
            "INSERT INTO runtime_metadata VALUES (?, ?)",
            (
                "account-link-delivery:recent-delivered",
                json.dumps(
                    {
                        "source_key": "douyin_main:9999",
                        "target_key": "aiocqhttp_main:10000033",
                        "logical_key": "cid-linked-real",
                        "state": "delivered",
                        "at": "2026-12-16T21:15:00+08:00",  # 13:15:00Z = 15m41s ago
                    }
                ),
            ),
        )
        rt.conn.commit()

        calls: list[Any] = []

        async def _contact(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
            calls.append(kwargs.get("automatic_origin"))
            return _cooldown_failure()

        api.proactive.contact = _contact
        _install_fake_pc(monkeypatch, api)
        out = await bridge.submit_proactive_share(_sample_digest(), reason="linked-delivered", now=now)
        assert out.accepted is False
        assert out.reason.startswith("contact_recent_cooldown")
        assert len(calls) == 1  # Strictly NO retry!

        # 3. Cross-account in-flight `dispatching` row blocks EVEN when rhythm_snapshot returns None!
        rt.conn.execute("DELETE FROM runtime_metadata WHERE key = 'account-link-delivery:recent-delivered'")
        rt.conn.execute(
            "INSERT INTO runtime_metadata VALUES (?, ?)",
            (
                "account-link-delivery:inflight",
                json.dumps(
                    {
                        "source_key": "douyin_main:9999",
                        "target_key": "aiocqhttp_main:10000033",
                        "logical_key": "cid-linked-dispatching",
                        "state": "dispatching",
                        "at": (now - timedelta(minutes=2)).isoformat(),
                    }
                ),
            ),
        )
        rt.conn.commit()
        api.proactive.preferences = SimpleNamespace(
            read=lambda _ctx, observed_at=None: SimpleNamespace(values={"min_interval_minutes": 60})
        )
        api.proactive.budget = SimpleNamespace(
            rhythm_snapshot=lambda _ctx, _prefs, _at: {"minutes_since_last_delivery": None, "delivered_today": 0}
        )
        assert (
            await bridge.has_recent_delivered_contact(
                api=api, application=app, target_ctx=target_ctx, at=now, cooldown_s=3600.0
            )
            is True
        )
    finally:
        rt.close()


@pytest.mark.asyncio
async def test_inline_retry_sets_already_retried_and_prevents_triple_contact_call(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: Bridge inline unanchored retry MUST NOT be followed by a 3rd outer retry from proactive.py."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    api = _FakeMultiTargetPCAPI(candidates=("10000033",), core_candidates=("10000033",))
    api.application.now = lambda: now
    _attach_anchored_schedule(api)

    rt = _InMemoryCompanionRuntime()
    store = WatchStore(tmp_path / "no_triple_retry.sqlite3")
    await store.initialize()
    try:
        api.application.runtime = rt
        call_log: list[dict[str, Any]] = []

        async def _always_cooldown(
            ctx: Any, opp: Any, intents: Any, *, bypass_stale_cooldown: bool = False, **kwargs: Any
        ) -> Any:
            call_log.append(
                {"origin": kwargs.get("automatic_origin"), "bypass": bypass_stale_cooldown}
            )
            return _cooldown_failure()

        api.proactive.contact = _always_cooldown
        _install_fake_pc(monkeypatch, api)

        bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())
        orch = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
        )

        # End-to-end: anchored call #1 -> inline unanchored retry #2 -> STOP (strictly 2 calls, NEVER 3!)
        out = await orch._invoke_submit_proactive_share(_sample_digest(), reason="no-triple", now=now)
        assert out.accepted is False
        assert out.reason.startswith("contact_recent_cooldown")
        assert len(call_log) == 2
        assert call_log[0]["origin"] is not None and call_log[0]["bypass"] is False
        assert call_log[1]["origin"] is None and call_log[1]["bypass"] is True
        assert out.cooldown_signal is not None
        assert out.cooldown_signal.get("already_retried") is True

        # Direct call with bypass_stale_cooldown=True MUST NOT trigger outer retry (strictly 1 call!)
        call_log.clear()
        out_direct = await orch._invoke_submit_proactive_share(
            _sample_digest(), reason="direct-bypass", now=now, bypass_stale_cooldown=True
        )
        assert out_direct.accepted is False
        assert len(call_log) == 1
        assert call_log[0]["origin"] is None and call_log[0]["bypass"] is True
        assert out_direct.cooldown_signal is not None
        assert out_direct.cooldown_signal.get("already_retried") is True
    finally:
        await store.close()
        rt.close()


@pytest.mark.asyncio
async def test_multitarget_cooldown_signal_conservative_aggregation_and_concurrency_isolation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: Multi-target signal preserves any blocking target regardless of order; orchestrator reads outcome signal."""
    now = datetime(2026, 12, 16, 13, 30, 41, tzinfo=timezone.utc)
    rt = _InMemoryCompanionRuntime()
    store = WatchStore(tmp_path / "multi_target_cooldown.sqlite3")
    await store.initialize()
    try:
        # Target 10000011 has a REAL confirmed delivery; Target 10000022 has ZERO deliveries.
        rt.conn.execute(
            "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?)",
            ("cid-11", "t-11", "aiocqhttp_main:10000011", json.dumps({"administrator_test": 0}), "hi"),
        )
        rt.conn.execute(
            "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?)",
            (
                "deliv-11",
                "proactive.contact",
                "delivered",
                "",
                json.dumps({"source_ref": "cid-11"}),
                (now - timedelta(minutes=15)).isoformat(),
            ),
        )
        rt.conn.commit()

        for order in (("10000011", "10000022"), ("10000022", "10000011")):
            api = _FakeMultiTargetPCAPI(candidates=order, core_candidates=())
            api.application.now = lambda: now
            api.application.runtime = rt
            _attach_anchored_schedule(api)
            calls_by_target: dict[str, int] = {}

            async def _contact_multi(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
                uid = str(ctx.scope.native_scope_id)
                calls_by_target[uid] = calls_by_target.get(uid, 0) + 1
                return _cooldown_failure()

            api.proactive.contact = _contact_multi
            _install_fake_pc(monkeypatch, api)

            bridge = CompanionBridge(
                context=None, config=CompanionBridgeConfig(target_user_ids=order)
            )
            out = await bridge.submit_proactive_share(_sample_digest(), reason="multi-order", now=now)
            assert out.accepted is False
            assert calls_by_target.get("10000011") == 1  # Confirmed delivered target NEVER retried!
            assert out.cooldown_signal is not None
            assert out.cooldown_signal.get("delivered") is True
            assert is_delivered_proactive_cooldown(out.cooldown_signal) is True
            bridge_sig = bridge.get_recent_cooldown_signal()
            assert bridge_sig is not None and bridge_sig.get("delivered") is True

        # Concurrency isolation: even if shared bridge.get_recent_cooldown_signal() is overwritten to
        # delivered=False by another coroutine, orchestrator honors outcome.cooldown_signal (delivered=True)!
        orch_calls: list[bool] = []

        class _ClobberedBridge:
            def get_recent_cooldown_signal(self) -> dict[str, Any]:
                return {"delivery_state": "failed", "delivered": False, "contact_recent_cooldown": True}

            async def submit_proactive_share(
                self, digest: Any, *, bypass_stale_cooldown: bool = False, **kw: Any
            ) -> ShareOutcome:
                orch_calls.append(bypass_stale_cooldown)
                return ShareOutcome(
                    accepted=False,
                    channel="private_companion",
                    reason="contact_recent_cooldown",
                    skipped_count=1,
                    cooldown_signal={
                        "delivery_state": "delivered",
                        "delivered": True,
                        "recent_contact_delivered": True,
                        "contact_recent_cooldown": True,
                    },
                )

        orch = ProactiveBrowseOrchestrator(
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=SimpleNamespace(),  # type: ignore[arg-type]
            bridge=_ClobberedBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
        )
        out_iso = await orch._invoke_submit_proactive_share(_sample_digest(), reason="concurrency-iso")
        assert out_iso.accepted is False
        assert out_iso.reason == "contact_recent_cooldown"
        assert orch_calls == [False]  # Did NOT retry because outcome.cooldown_signal said delivered=True!
    finally:
        await store.close()
        rt.close()
