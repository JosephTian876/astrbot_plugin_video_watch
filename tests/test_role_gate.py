"""Tests for RoleBrowseGate, CompanionBridge read-only snapshot / delivery wait / W2+W3, and W1 reactive hint."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import json
import sqlite3
import sys
import threading
import types
from typing import Any

import pytest

from video_watch.companion.bridge import (
    PRIVATE_COMPANION_MAIN_MODULE,
    CompanionBridge,
    CompanionBridgeConfig,
)
from video_watch.companion.reactive import (
    _RECENT_BROWSE_MARKER,
    ReactiveConfig,
    VideoWatchService,
    build_recent_browse_hint,
)
from video_watch.companion.role_gate import (
    RoleBrowseGate,
    RoleContextSnapshot,
    RoleGateConfig,
    build_role_gate_prompts,
    parse_role_gate_response,
)
from video_watch.models import VideoDigest, WatchConfig
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Synthetic Companion V2 Test Doubles (Zero Real UIDs / Secrets / Providers)
# ---------------------------------------------------------------------------


class _ScopeKind(str, Enum):
    PRIVATE = "private"
    GROUP = "group"


@dataclass(frozen=True)
class _RoleOwnerRef:
    installation_id: str
    bot_id: str
    role_id: str


@dataclass(frozen=True)
class _SubjectRef:
    subject_id: str


@dataclass(frozen=True)
class _ScopeRef:
    installation_id: str
    platform: str
    kind: _ScopeKind
    native_scope_id: str
    bot_id: str = "bot-synth-1"
    account_id: str = "acc-synth-1"
    session_id: str = "sess-synth-1"


@dataclass(frozen=True)
class _AudienceRef:
    scope: _ScopeRef
    recipients: tuple[str, ...]


@dataclass(frozen=True)
class _RoleBinding:
    role: _SubjectRef
    scope: _ScopeRef
    revision: int = 1


@dataclass(frozen=True)
class _Actor:
    subject: _SubjectRef


@dataclass(frozen=True)
class _VersionRef:
    lineage_id: str
    revision: int


@dataclass(frozen=True)
class _SourceRef:
    source_id: str
    owner: str
    scope: _ScopeRef
    version: _VersionRef
    issued_at: datetime
    expires_at: datetime | None = None


class _GovernanceState(str, Enum):
    ACTIVE = "active"


@dataclass(frozen=True)
class _SourceRecord:
    reference: _SourceRef
    audience: _AudienceRef
    content_hash: str
    payload: str
    state: _GovernanceState = _GovernanceState.ACTIVE
    governance_revision: int = 1


@dataclass(frozen=True)
class _Opportunity:
    opportunity_id: str
    scope: _ScopeRef
    opened_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class _EvidenceSnapshot:
    scope: _ScopeRef
    captured_at: datetime
    sources: tuple[_SourceRef, ...] = ()
    assets: tuple[Any, ...] = ()


class _ThoughtKind(str, Enum):
    CONVERSATION = "conversation"


@dataclass(frozen=True)
class _Thought:
    thought_id: str
    opportunity: _Opportunity
    kind: _ThoughtKind
    summary: str
    evidence: _EvidenceSnapshot
    weight: float = 1.0


@dataclass(frozen=True)
class _ContactIntent:
    purpose: str
    thought: _Thought


class _RoleActivityState(str, Enum):
    PLANNED = "planned"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class _RoleActivity:
    activity_id: str
    role_id: str
    scope: _ScopeRef
    started_at: datetime
    state: _RoleActivityState
    revision: int = 1
    description: str = ""
    checkpoint: str = ""
    updated_at: datetime | None = None
    reading: Any = None
    work: Any = None
    sleep: Any = None

    def __post_init__(self) -> None:
        if self.updated_at is None:
            object.__setattr__(self, "updated_at", self.started_at)

    @property
    def owner(self) -> _RoleOwnerRef:
        return _RoleOwnerRef(self.scope.installation_id, self.scope.bot_id, self.role_id)


@dataclass(frozen=True)
class _MemoryPushRecord:
    memory_id: str
    content: str
    kind: str = "persona_life"
    scope: str = "unknown"
    session_id: str = ""
    platform: str = ""
    occurred_at: str = ""
    tags: tuple[str, ...] = ()
    metadata: tuple[tuple[str, object], ...] = ()
    confidence: float | None = None
    importance: float | None = None
    context: Any = None
    visibility: str = ""


@dataclass
class _TargetCtx:
    key: str
    scope: _ScopeRef
    audience: _AudienceRef
    role_binding: _RoleBinding
    actor: _Actor
    platform_name: str = "aiocqhttp"


@dataclass
class _Outcome:
    is_success: bool
    value: Any = None
    failure: Any = None

    def unwrap(self) -> Any:
        return self.value


@dataclass
class _TaskRec:
    task_id: str = "task-synth-1"
    state: str = "succeeded"
    result_ref: str = "contact-synth-001"
    reason: str = ""


@dataclass
class _RunResult:
    task: _TaskRec | None = field(default_factory=_TaskRec)
    failure_code: str | None = None
    refused: str | None = None


class _SqliteRuntime:
    """In-memory SQLite runtime enforcing PRAGMA query_only = ON in read_only_snapshot."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE proactive_contacts (
                contact_id TEXT PRIMARY KEY NOT NULL,
                task_id TEXT NOT NULL UNIQUE,
                origin_key TEXT NOT NULL,
                record_json TEXT NOT NULL,
                body TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                operation_id TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE background_deliveries (
                delivery_id TEXT PRIMARY KEY NOT NULL,
                owner TEXT NOT NULL,
                origin_key TEXT NOT NULL,
                request_json TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                sender_json TEXT NOT NULL,
                task_id TEXT NOT NULL UNIQUE,
                state TEXT NOT NULL,
                operation_id TEXT,
                dispatched_at TEXT,
                receipt_ref TEXT,
                platform_ref TEXT,
                delivered_at TEXT,
                reason TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self.conn.commit()
        self.read_only_calls = 0
        self._lock = threading.Lock()

    @contextmanager
    def read_only_snapshot(self):
        with self._lock:
            self.read_only_calls += 1
            self.conn.execute("PRAGMA query_only = ON")
            try:
                yield self.conn
            finally:
                self.conn.execute("PRAGMA query_only = OFF")

    def execute_write(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._lock:
            self.conn.execute(sql, params)
            self.conn.commit()

    async def run_read_async(self, func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    def read_one(self, sql: str, params: tuple[Any, ...] = ()):
        return self.conn.execute(sql, params).fetchone()

    def read_all(self, sql: str, params: tuple[Any, ...] = ()):
        return self.conn.execute(sql, params).fetchall()

    def close(self) -> None:
        self.conn.close()


class _FakeRoleLifeLedger:
    def __init__(self) -> None:
        self.activities: dict[str, _RoleActivity] = {}
        self.transitions: list[tuple[str, str, str]] = []

    def activity(self, activity_id: str, *, owner: _RoleOwnerRef) -> _RoleActivity:
        act = self.activities.get(activity_id)
        if act is None or act.owner != owner:
            raise KeyError(activity_id)
        return act

    def add_activity(self, activity: _RoleActivity) -> _RoleActivity:
        self.activities[activity.activity_id] = activity
        return activity

    def transition_activity(
        self,
        activity_id: str,
        *,
        owner: _RoleOwnerRef,
        expected_revision: int,
        state: _RoleActivityState,
        operation_id: str,
        checkpoint: str | None = None,
        observed_at: datetime | None = None,
    ) -> _RoleActivity:
        act = self.activity(activity_id, owner=owner)
        assert act.revision == expected_revision
        updated = replace(
            act,
            revision=act.revision + 1,
            state=state,
            checkpoint=checkpoint if checkpoint is not None else act.checkpoint,
            updated_at=observed_at or act.updated_at,
        )
        self.activities[activity_id] = updated
        self.transitions.append((activity_id, state.value, operation_id))
        return updated

    def recent_activities_for_role(
        self,
        owner: _RoleOwnerRef,
        *,
        state: _RoleActivityState,
        since: datetime,
        limit: int = 32,
    ) -> tuple[_RoleActivity, ...]:
        matched = [
            a
            for a in self.activities.values()
            if a.owner == owner and a.state is state and a.updated_at is not None and a.updated_at >= since
        ]
        matched.sort(key=lambda item: item.updated_at or item.started_at, reverse=True)
        return tuple(matched[:limit])


class _FakeMemoryPushPort:
    def __init__(self) -> None:
        self.records: list[_MemoryPushRecord] = []

    async def push(self, record: _MemoryPushRecord) -> str | None:
        self.records.append(record)
        return f"pushed:{record.memory_id[:24]}"


def _install_fake_v2_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    foreground_busy_flag: list[bool],
    role_profile_fields: dict[str, str],
    self_utterances: list[dict[str, str]] | None = None,
) -> None:
    """Register synthetic `companion_v2.*` modules in sys.modules for dynamic discovery tests."""
    pkg = types.ModuleType("companion_v2")
    monkeypatch.setitem(sys.modules, "companion_v2", pkg)

    refs_mod = types.ModuleType("companion_v2.foundation.refs")
    refs_mod.SourceRef = _SourceRef  # type: ignore[attr-defined]
    refs_mod.VersionRef = _VersionRef  # type: ignore[attr-defined]
    refs_mod.RoleOwnerRef = _RoleOwnerRef  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.foundation.refs", refs_mod)

    sources_mod = types.ModuleType("companion_v2.sources.models")
    sources_mod.SourceRecord = _SourceRecord  # type: ignore[attr-defined]
    sources_mod.GovernanceState = _GovernanceState  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.sources.models", sources_mod)

    deps_mod = types.ModuleType("companion_v2.sources.dependencies")

    @contextmanager
    def _vb(_runtime, _at):
        yield

    deps_mod.validation_batch = _vb  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.sources.dependencies", deps_mod)

    proactive_mod = types.ModuleType("companion_v2.proactive.models")
    proactive_mod.Opportunity = _Opportunity  # type: ignore[attr-defined]
    proactive_mod.EvidenceSnapshot = _EvidenceSnapshot  # type: ignore[attr-defined]
    proactive_mod.Thought = _Thought  # type: ignore[attr-defined]
    proactive_mod.ThoughtKind = _ThoughtKind  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.proactive.models", proactive_mod)

    contact_mod = types.ModuleType("companion_v2.proactive.contact_models")
    contact_mod.ContactIntent = _ContactIntent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.proactive.contact_models", contact_mod)

    exec_mod = types.ModuleType("companion_v2.execution.models")
    exec_mod.encode = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=True, separators=(",", ":"))  # type: ignore[attr-defined]
    exec_mod.digest = lambda v: hashlib.sha256(exec_mod.encode(v).encode("utf-8")).hexdigest()  # type: ignore[attr-defined]
    exec_mod.TaskContext = _TargetCtx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.execution.models", exec_mod)

    nt_mod = types.ModuleType("companion_v2.conversation.native_turns")
    nt_mod.foreground_busy = lambda _rt, _ctx, at=None, role_wide=False: bool(foreground_busy_flag[0])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.conversation.native_turns", nt_mod)

    cont_mod = types.ModuleType("companion_v2.role_work.state.continuity")
    cont_mod.read_recent_self_utterances = lambda _rt, _ctx, now=None, limit=4: tuple(self_utterances or ())[:limit]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.role_work.state.continuity", cont_mod)

    rp_mod = types.ModuleType("companion_v2.role_profile.context")

    class _FakeRoleProfileCtx:
        def __init__(self, _rt):
            pass

        def capture(self, _ctx, _at):
            return {"role_id": "role-synth-1", "revision": 1, "fields": dict(role_profile_fields)}

    rp_mod.ConversationRoleProfileContext = _FakeRoleProfileCtx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.role_profile.context", rp_mod)

    rw_mod = types.ModuleType("companion_v2.role_work.models")
    rw_mod.RoleActivity = _RoleActivity  # type: ignore[attr-defined]
    rw_mod.RoleActivityState = _RoleActivityState  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.role_work.models", rw_mod)

    mp_mod = types.ModuleType("companion_v2.capabilities.memory_push")
    mp_mod.MemoryPushRecord = _MemoryPushRecord  # type: ignore[attr-defined]
    mp_mod.PUSH_PERSONA_LIFE = "persona_life"  # type: ignore[attr-defined]
    mp_mod.push_memory_id = lambda kind, *ident: f"companion_v2_{kind}_{hashlib.sha256(json.dumps(list(ident)).encode()).hexdigest()[:16]}"  # type: ignore[attr-defined]

    async def _push_mem(port, record):
        return await port.push(record)

    mp_mod.push_memory = _push_mem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.capabilities.memory_push", mp_mod)


class _FakeCompanionHarness:
    """Rich synthetic private_companion API + application wiring for bridge/gate tests."""

    def __init__(
        self,
        *,
        user_id: str = "900010001",
        now_utc: datetime | None = None,
        role_state_doc: dict[str, Any] | None = None,
        calendar_items: list[dict[str, Any]] | None = None,
        proactive_denied: bool = False,
        policy_reason: str = "",
        quiet_enabled: bool = False,
        unanswered_count: int = 0,
        unanswered_paused: bool = False,
        daily_used: int = 0,
        daily_limit: int = 5,
        last_input_at: str | None = None,
        recent_turns: list[dict[str, str]] | None = None,
        contact_result_ref: str = "contact-synth-001",
        judge_route_provider: str = "synth-judge-provider",
    ) -> None:
        self.user_id = user_id
        self.now_utc = now_utc or datetime(2026, 6, 15, 7, 0, tzinfo=timezone.utc)  # 15:00 Asia/Shanghai
        self.runtime = _SqliteRuntime()
        self.role_life = _FakeRoleLifeLedger()
        self.memory_push = _FakeMemoryPushPort()
        self.notify_count = 0
        self.judge_route_provider = judge_route_provider

        scope = _ScopeRef(
            installation_id="inst-synth",
            platform="default",
            kind=_ScopeKind.PRIVATE,
            native_scope_id=user_id,
        )
        self.target_ctx = _TargetCtx(
            key=f"ctx:{user_id}",
            scope=scope,
            audience=_AudienceRef(scope=scope, recipients=(f"human:{user_id}",)),
            role_binding=_RoleBinding(role=_SubjectRef("role-synth-1"), scope=scope),
            actor=_Actor(subject=_SubjectRef(f"human:{user_id}")),
        )

        self.role_state_doc = role_state_doc or {
            "state": "saved",
            "revision": 7,
            "updated_at": (self.now_utc - timedelta(minutes=25)).isoformat(),
            "values": {
                "energy": 78,
                "mood": {"description": "轻松惬意", "axes": {"valence": 0.6}},
                "sleep": "精神不错",
                "sleep_level": "awake",
                "busy": "刚闲下来",
                "busy_level": "free",
                "location": "宿舍书桌前",
                "room_category": "bedroom",
                "outing_kind": "stay_in",
                "presence": "发呆中",
                "online_mode": "online",
                "conditions": [],
            },
            "sleep_execution": {
                "state": "awake",
                "kind": "night",
                "timezone": "Asia/Shanghai",
                "awake_minutes": 420,
                "sleep_pressure": 0.25,
            },
        }
        self.calendar_items = list(calendar_items or [])
        self.proactive_denied_flag = proactive_denied
        self.policy_reason = policy_reason
        self.quiet_enabled = quiet_enabled
        self.unanswered_count = unanswered_count
        self.unanswered_paused_flag = unanswered_paused
        self.daily_used = daily_used
        self.daily_limit = daily_limit
        self.last_input_at = last_input_at or (self.now_utc - timedelta(minutes=45)).isoformat()
        self.recent_turns = list(recent_turns or [])
        self.contact_result_ref = contact_result_ref
        self.published_sources: list[Any] = []

        self.application = self._build_application()
        self.api = self._build_api()

    def _build_application(self) -> Any:
        harness = self

        class _RoleStateSvc:
            def settings(self, _ctx):
                return {"calendar_enabled": True, "schedule_simulation_mode": "orchestrated"}, "tok-1"

            def read(self, _ctx, *, at=None, injection=False):
                return dict(harness.role_state_doc)

            def activity_context(self, _ctx):
                return {"items": [], "partial": False}

        class _CalendarSvc:
            def occurrences(self, _ctx, *, start, end):
                return {"items": list(harness.calendar_items), "partial": False, "skipped": 0}

        class _Prefs:
            def __init__(self):
                self.values = {
                    "quiet_timezone": "Asia/Shanghai",
                    "quiet_enabled": harness.quiet_enabled,
                    "quiet_start": "23:00",
                    "quiet_end": "08:00",
                }

            def reason(self, _purpose):
                return harness.policy_reason or None

            def master_disabled(self):
                return False

            def automatic_reason(self):
                return None

            def unanswered_paused(self, _count):
                return harness.unanswered_paused_flag

        class _PrefsSvc:
            def read(self, _ctx, *, observed_at):
                return _Outcome(is_success=True, value=_Prefs())

        class _BudgetSvc:
            def delivery_usage(self, _ctx, _prefs, _at):
                return {"session": {"used": harness.daily_used, "limit": harness.daily_limit}}

        class _SourcesSvc:
            def publish(self, record, *, observed_at):
                harness.published_sources.append((record, observed_at))
                return _Outcome(is_success=True, value=record)

        class _ProactiveSvc:
            def __init__(self):
                self.sources = _SourcesSvc()
                self.preferences = _PrefsSvc()
                self.budget = _BudgetSvc()

            def proactive_denied(self, _ctx, *, at=None):
                return harness.proactive_denied_flag

            async def contact(self, _ctx, _opp, _intents, **kwargs):
                return _Outcome(
                    is_success=True,
                    value=_RunResult(task=_TaskRec(result_ref=harness.contact_result_ref)),
                )

        class _ConvHist:
            def capture(self, _ctx, _at, *, limit=6, max_chars=1200, action="proactive.contact"):
                return {"items": list(harness.recent_turns)}

            def read(self, snap, _ctx, _at, *, action="proactive.contact"):
                return tuple(snap["items"])

        class _BgHist:
            def __init__(self):
                self.conversation = _ConvHist()

            def latest_observed_input(self, _ctx, _at, *, action="proactive.contact", by_admission=True):
                return {"last_input_at": harness.last_input_at}

            def interaction(self, _ctx, _at, *, action="proactive.contact"):
                return {
                    "last_input_at": harness.last_input_at,
                    "contacts_since_last_input": harness.unanswered_count,
                }

        class _App:
            def __init__(self):
                self.runtime = harness.runtime
                self.role_state = _RoleStateSvc()
                self.calendar = _CalendarSvc()
                self.role_life = harness.role_life
                self.proactive = _ProactiveSvc()
                self.background_history = _BgHist()
                self.memory_push = harness.memory_push

            def now(self):
                return harness.now_utc

            def notify(self):
                harness.notify_count += 1

        return _App()

    def _build_api(self) -> Any:
        harness = self

        class _NativeExt:
            async def persona_guard(self, _scope, _binding):
                return {"prompt": "你是一个爱看猫猫视频和轻喜剧的开朗少女。"}

        class _Controller:
            _terminated = False
            native_extensions = _NativeExt()

            def __init__(self):
                self.session = types.SimpleNamespace(application=harness.application)

        class _API:
            version = "7.5.8"

            def __init__(self):
                self.controller = _Controller()

            def mobile_pairing_candidates(self):
                return [harness.user_id]

            def mobile_target_context(self, uid: str):
                if uid == harness.user_id:
                    return (self.controller.session, harness.application, harness.target_ctx)
                return None

            def task_model_route(self, uid: str, kind: str):
                if uid == harness.user_id and kind == "proactive.judge" and harness.judge_route_provider:
                    return {"provider": harness.judge_route_provider, "fallback": ""}
                return {}

            def get_companion_snapshot(self, *, context=None, now=None):
                lease = harness.role_state_doc.get("life_lease")
                return {"life_lease": lease, "active_episode": lease}

        return _API()

    def mount(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mod = types.ModuleType(PRIVATE_COMPANION_MAIN_MODULE)
        mod.get_private_companion_api = lambda: self.api  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, mod)


class _FakeLLMContext:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def llm_generate(
        self,
        *,
        chat_provider_id: str,
        prompt: str,
        system_prompt: str = "",
    ) -> Any:
        self.calls.append(
            {
                "chat_provider_id": chat_provider_id,
                "prompt": prompt,
                "system_prompt": system_prompt,
            }
        )
        item = self._responses.pop(0) if self._responses else '{"allow_browse": true, "allow_share": true}'
        if isinstance(item, Exception):
            raise item
        return types.SimpleNamespace(completion_text=item)


def _sample_digest(platform: str = "bilibili", media_id: str = "BV1xx411c7mD", title: str = "治愈小猫伸懒腰") -> VideoDigest:
    return VideoDigest(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        media_type="video",
        author_name="测试UP主",
        title_or_desc=title,
        duration_s=42.0,
        summary="一只橘猫在窗台晒太阳打哈欠，画面很温馨。",
        share_url=f"https://www.bilibili.com/video/{media_id}" if platform == "bilibili" else f"https://www.douyin.com/video/{media_id}",
        mode_used="native_video",
        confidence="high",
    )


# ---------------------------------------------------------------------------
# 1. Tier 0 Hard Guardrails (Sleeping / Foreground Busy / Share-Only Lockout)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tier0_blocks_active_sleep_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    now = datetime(2026, 6, 15, 17, 0, tzinfo=timezone.utc)  # 01:00 CST
    harness = _FakeCompanionHarness(
        now_utc=now,
        role_state_doc={
            "state": "saved",
            "revision": 3,
            "updated_at": now.isoformat(),
            "values": {"energy": 20, "sleep_level": "rest"},
            "sleep_execution": {
                "state": "sleeping",
                "kind": "night",
                "timezone": "Asia/Shanghai",
                "planned_wake_at": (now + timedelta(hours=3)).isoformat(),
            },
        },
    )
    harness.mount(monkeypatch)
    ctx = _FakeLLMContext([])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge=bridge, context=ctx, config=RoleGateConfig())

    dec = await gate.evaluate(now=now)
    assert dec.allow_browse is False
    assert dec.allow_share is False
    assert dec.share_count_hint == 0
    assert dec.tier == "tier0"
    assert dec.suggested_recheck_minutes == 190  # 180m + 10m grace
    assert len(ctx.calls) == 0  # Zero LLM tokens spent!
    assert harness.runtime.read_only_calls >= 1
    harness.runtime.close()


@pytest.mark.asyncio
async def test_tier0_defers_when_foreground_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [True]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)
    ctx = _FakeLLMContext([])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge=bridge, context=ctx, config=RoleGateConfig())

    dec = await gate.evaluate()
    assert dec.allow_browse is False
    assert dec.allow_share is False
    assert dec.tier == "tier0"
    assert dec.suggested_recheck_minutes == 15
    assert len(ctx.calls) == 0
    harness.runtime.close()


# ---------------------------------------------------------------------------
# 2. Tier 1 LLM JSON Parsing, Clamping, Stale State & Fantasy Worldview Prompt
# ---------------------------------------------------------------------------


def test_parse_response_strips_think_and_fences_and_clamps() -> None:
    cfg = RoleGateConfig(min_recheck_minutes=15, max_recheck_minutes=240, max_share_count_hint=3)
    raw = """<think>她现在刚下课，对方也在空闲</think>
    ```json
    {
      "allow_browse": true,
      "allow_share": true,
      "share_count_hint": 9,
      "reason": "下午没课心情不错，可以顺手分享几条好玩的",
      "suggested_recheck_minutes": 999,
      "mood_keywords": ["#猫猫", "猫猫", "手账", "轻音乐", "多余第四个"],
      "platform_preference": "B站"
    }
    ```"""
    dec = parse_role_gate_response(raw, cfg, share_channel_available=True, share_quota_remaining=2)
    assert dec.allow_browse is True
    assert dec.allow_share is True
    assert dec.share_count_hint == 2  # clamped by share_quota_remaining=2
    assert dec.suggested_recheck_minutes == 240  # clamped to max_recheck_minutes
    assert dec.mood_keywords == ["猫猫", "手账", "轻音乐"]
    assert dec.platform_preference == "bilibili"


def test_parse_response_enforces_silent_browse_when_share_unavailable() -> None:
    cfg = RoleGateConfig(allow_silent_browse=True)
    raw = json.dumps(
        {
            "allow_browse": True,
            "allow_share": True,
            "share_count_hint": 2,
            "reason": "自己先刷刷",
            "suggested_recheck_minutes": 60,
            "mood_keywords": ["治愈"],
            "platform_preference": "douyin",
        }
    )
    dec = parse_role_gate_response(raw, cfg, share_channel_available=False)
    assert dec.allow_browse is True
    assert dec.allow_share is False
    assert dec.share_count_hint == 0


def test_prompt_marks_stale_state_and_exempts_fantasy_worldview() -> None:
    snap = RoleContextSnapshot(
        companion_connected=True,
        local_time={"iso": "2026-06-15T15:00+08:00", "weekday": "周一", "period": "下午"},
        role_profile={
            "name": "云裳",
            "occupation": "仙门剑修",
            "worldview_adaptation": "ancient",
        },
        role_state={"state": "saved", "age_minutes": 520, "busy": "练剑中"},
        chat_context={"share_channel_available": True},
    )
    cfg = RoleGateConfig(stale_state_minutes=360, worldview_device_gate=False)
    sys_p, user_p = build_role_gate_prompts(snap, cfg, share_channel_available=True)

    assert "世界观与时代豁免" in sys_p
    assert "古代/异世界没有手机" in sys_p
    assert '"stale":true' in user_p
    assert "stale_note" in user_p


# ---------------------------------------------------------------------------
# 3. Fingerprint Cache, Invalidation, Preview & Fail-Closed / Fail-Open
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tier1_judge_cache_hit_and_invalidation_and_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(
        monkeypatch,
        foreground_busy_flag=fg_flag,
        role_profile_fields={"name": "小汐", "hobbies": "小猫、烘焙"},
    )
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)

    now_mono = [1000.0]
    llm_json_1 = json.dumps(
        {
            "allow_browse": True,
            "allow_share": True,
            "share_count_hint": 2,
            "reason": "下午刚闲下来心情好",
            "suggested_recheck_minutes": 120,
            "mood_keywords": ["治愈猫猫", "烘焙"],
            "platform_preference": "bilibili",
        },
        ensure_ascii=False,
    )
    llm_json_2 = json.dumps(
        {
            "allow_browse": False,
            "allow_share": False,
            "share_count_hint": 0,
            "reason": "临时要去开会",
            "suggested_recheck_minutes": 45,
            "mood_keywords": [],
            "platform_preference": "any",
        },
        ensure_ascii=False,
    )
    ctx = _FakeLLMContext([llm_json_1, llm_json_2, llm_json_1])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(
        bridge=bridge,
        context=ctx,
        config=RoleGateConfig(cache_ttl_minutes=45),
        clock=lambda: now_mono[0],
    )

    # First call hits LLM using companion's task_model_route("proactive.judge")
    d1 = await gate.evaluate()
    assert d1.allow_browse is True
    assert d1.allow_share is True
    assert d1.share_count_hint == 2
    assert d1.tier == "tier1_llm"
    assert d1.provider_used == "synth-judge-provider"
    assert len(ctx.calls) == 1

    # Second call within TTL with unchanged state -> cache hit (0 LLM calls)
    now_mono[0] += 300.0
    d2 = await gate.evaluate()
    assert d2.tier == "cache"
    assert d2.cached is True
    assert d2.share_count_hint == 2
    assert len(ctx.calls) == 1

    # Life lease changes -> fingerprint changes -> cache invalidated -> calls LLM again
    harness.role_state_doc["life_lease"] = {
        "activity": "去开组会",
        "locked_until": (harness.now_utc + timedelta(minutes=45)).isoformat(),
        "remaining_minutes": 45,
    }
    d3 = await gate.evaluate()
    assert d3.tier == "tier1_llm"
    assert d3.allow_browse is False
    assert d3.suggested_recheck_minutes == 45
    assert len(ctx.calls) == 2

    # Preview button forces fresh evaluation and omits raw user ID
    preview = await gate.evaluate_role_gate_preview()
    assert preview["tier"] == "tier1_llm"
    assert preview["cached"] is False
    assert harness.user_id not in json.dumps(preview, ensure_ascii=False)
    assert len(ctx.calls) == 3
    harness.runtime.close()


@pytest.mark.asyncio
async def test_fail_closed_backoff_and_standalone_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)

    ctx = _FakeLLMContext([RuntimeError("network_down"), "not valid json", asyncio.TimeoutError()])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(
        bridge=bridge,
        context=ctx,
        config=RoleGateConfig(fail_closed_when_companion_connected=True),
    )

    f1 = await gate.evaluate(force_fresh=True)
    f2 = await gate.evaluate(force_fresh=True)
    f3 = await gate.evaluate(force_fresh=True)
    assert (f1.allow_browse, f2.allow_browse, f3.allow_browse) == (False, False, False)
    assert (f1.tier, f2.tier, f3.tier) == ("fallback_closed", "fallback_closed", "fallback_closed")
    assert [f1.suggested_recheck_minutes, f2.suggested_recheck_minutes, f3.suggested_recheck_minutes] == [15, 30, 60]
    harness.runtime.close()

    # Without private_companion -> standalone fail-open (0 LLM calls)
    monkeypatch.delitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, raising=False)
    ctx2 = _FakeLLMContext([])
    bridge2 = CompanionBridge(ctx2, CompanionBridgeConfig())
    gate2 = RoleBrowseGate(bridge=bridge2, context=ctx2, config=RoleGateConfig())
    d_standalone = await gate2.evaluate()
    assert d_standalone.allow_browse is True
    assert d_standalone.allow_share is True
    assert d_standalone.tier == "standalone"
    assert len(ctx2.calls) == 0


# ---------------------------------------------------------------------------
# 4. Bridge: pre-compose-skip Fix, contact_id Exposure, Latest Input, Delivery Wait
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_pre_compose_skip_and_contact_id(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness(contact_result_ref="pre-compose-skip:afterglow")
    harness.mount(monkeypatch)
    bridge = CompanionBridge(None, CompanionBridgeConfig())
    digest = _sample_digest()

    out_skip = await bridge.submit_proactive_share(digest, reason="test")
    assert out_skip.accepted is False
    assert out_skip.skipped_count == 1
    assert out_skip.delivered_count == 0
    assert out_skip.outcomes[0].skipped is True
    assert out_skip.outcomes[0].reason == "pre_compose_skip:afterglow"
    assert out_skip.outcomes[0].contact_id == ""

    harness.contact_result_ref = "contact-live-777"
    out_ok = await bridge.submit_proactive_share(digest, reason="test")
    assert out_ok.accepted is True
    assert out_ok.delivered_count == 1
    assert out_ok.outcomes[0].contact_id == "contact-live-777"

    # Latest user input read-only helper
    ts = await bridge.get_latest_user_input_at()
    assert ts == harness.last_input_at
    harness.runtime.close()


@pytest.mark.asyncio
async def test_wait_for_companion_delivery_delivered_and_judge_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)
    bridge = CompanionBridge(None, CompanionBridgeConfig())

    # Case A: contact starts pending -> transitions asynchronously to delivered
    cid_ok = "contact-deliver-1"
    harness.runtime.conn.execute(
        "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            cid_ok,
            "task-d1",
            harness.target_ctx.key,
            json.dumps({"decision": "send", "judge": {"state": "pending"}}),
            "刚刷到个好可爱的猫猫视频！",
            "hash-1",
            "op-d1",
            harness.now_utc.isoformat(),
        ),
    )
    harness.runtime.conn.execute(
        "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "deliv-1",
            "proactive.contact",
            harness.target_ctx.key,
            json.dumps({"source_ref": cid_ok}),
            "hash-1",
            "{}",
            "task-deliv-1",
            "pending",
            "op-deliv-1",
            None,
            None,
            None,
            None,
            "",
        ),
    )
    harness.runtime.conn.commit()

    async def _mark_delivered_later() -> None:
        await asyncio.sleep(0.12)
        harness.runtime.execute_write(
            "UPDATE background_deliveries SET state = 'delivered', delivered_at = ? WHERE delivery_id = 'deliv-1'",
            (harness.now_utc.isoformat(),),
        )

    updater = asyncio.create_task(_mark_delivered_later())
    res_ok = await bridge.wait_for_companion_delivery(
        harness.user_id,
        cid_ok,
        timeout_s=2.0,
        poll_interval_s=0.05,
    )
    await updater
    assert res_ok.delivered is True
    assert res_ok.status == "delivered"
    assert res_ok.contact_id == cid_ok

    # Case B: async PersonaJudge rejects -> returns skipped immediately (zero orphan attachment!)
    cid_rej = "contact-judge-reject-2"
    harness.runtime.conn.execute(
        "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            cid_rej,
            "task-d2",
            harness.target_ctx.key,
            json.dumps(
                {
                    "decision": "skip",
                    "skip_reason": "persona_review",
                    "judge": {"state": "resolved", "decision": "drop", "allowed": False, "reason": "语气生硬"},
                }
            ),
            "",
            "hash-2",
            "op-d2",
            harness.now_utc.isoformat(),
        ),
    )
    harness.runtime.conn.commit()

    res_rej = await bridge.wait_for_companion_delivery(
        harness.user_id,
        cid_rej,
        timeout_s=2.0,
        poll_interval_s=0.05,
    )
    assert res_rej.delivered is False
    assert res_rej.status == "skipped"
    assert res_rej.reason == "persona_review"
    assert res_rej.judge_decision == "drop"
    harness.runtime.close()


# ---------------------------------------------------------------------------
# 5. W1 Reactive Memory Hint (<= 280 chars, private only, proactive only)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_w1_reactive_recent_browse_hint(tmp_path) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "vw.sqlite3", clock=lambda: now_ts)
    await store.initialize()
    try:
        # 1. Recent proactive Bilibili watch (should appear)
        d_bili = _sample_digest("bilibili", "BV1ab411c7mD", "手工猫窝教程超治愈")
        await store.mark_watched(d_bili.media_key, d_bili, source_channel="proactive_bilibili")

        # 2. Recent reactive user-sent video (must NOT appear in self-browsed W1 hint!)
        d_react = _sample_digest("douyin", "7345678901234567890", "用户刚发的测试视频")
        await store.mark_watched(d_react.media_key, d_react, source_channel="reactive")

        # 3. Direct helper check for size cap (<= 280 chars)
        rows = await store.list_videos(limit=10)
        hint = build_recent_browse_hint(rows, now_ts=now_ts + 3600, max_chars=280)
        assert _RECENT_BROWSE_MARKER in hint
        assert "手工猫窝教程超治愈" in hint
        assert "用户刚发的测试视频" not in hint
        assert len(hint) <= 280

        # 4. Private chat without links injects W1 hint once; group chat skips it
        svc = VideoWatchService(
            context=None,
            http_transport=None,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=None,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(inject_recent_browse_memory=True, recent_browse_memory_max_chars=280),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        priv_event = types.SimpleNamespace(
            message_str="你刚才在干嘛呀",
            unified_msg_origin="default:FriendMessage:900010001",
            get_group_id=lambda: None,
        )
        req = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(priv_event, req)
        assert len(req.extra_user_content_parts) == 1
        injected_text = (
            req.extra_user_content_parts[0]["text"]
            if isinstance(req.extra_user_content_parts[0], dict)
            else req.extra_user_content_parts[0].text
        )
        assert _RECENT_BROWSE_MARKER in injected_text
        assert len(injected_text) <= 280

        # Idempotent: calling again on same req does not duplicate
        await svc.handle_llm_request(priv_event, req)
        assert len(req.extra_user_content_parts) == 1

        # Group event does not leak private browsing background
        grp_event = types.SimpleNamespace(
            message_str="大家好",
            unified_msg_origin="default:GroupMessage:888001",
            get_group_id=lambda: "888001",
        )
        grp_req = types.SimpleNamespace(extra_user_content_parts=[])
        await svc.handle_llm_request(grp_event, grp_req)
        assert len(grp_req.extra_user_content_parts) == 0
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 6. W2 (MemoryPushPort) + W3 (RoleActivity work=None, Rate-Capped 2/day)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_w2_and_w3_writeback_idempotency_and_daily_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness()
    harness.mount(monkeypatch)
    bridge = CompanionBridge(None, CompanionBridgeConfig())

    d1 = _sample_digest("bilibili", "BV1000000001", "第一条治愈小猫")
    d2 = _sample_digest("douyin", "7300000000000000002", "第二条手工咖啡")
    d3 = _sample_digest("bilibili", "BV1000000003", "第三条超出配额")

    r1 = await bridge.record_watch_to_companion(d1, silent=True, daily_activity_cap=2)
    assert r1["ok"] is True
    assert r1["w2_pushed"] is True
    assert r1["w3_recorded"] is True
    assert r1["w3_status"] == "recorded"
    assert len(harness.memory_push.records) == 1
    assert harness.memory_push.records[0].kind == "persona_life"
    assert harness.memory_push.records[0].visibility == "bot_self"

    # Verify W3 RoleActivity has work=None and state=COMPLETED (zero duplicate proactive spam)
    act1 = harness.role_life.activities[r1["w3_activity_id"]]
    assert act1.work is None
    assert act1.state is _RoleActivityState.COMPLETED
    assert act1.revision == 2

    # Same digest again -> W3 idempotent already_recorded
    r1_dup = await bridge.record_watch_to_companion(d1, silent=True, daily_activity_cap=2)
    assert r1_dup["w3_recorded"] is False
    assert r1_dup["w3_status"] == "already_recorded"

    # Second distinct video succeeds (2/2 cap)
    r2 = await bridge.record_watch_to_companion(d2, silent=False, daily_activity_cap=2)
    assert r2["w3_recorded"] is True
    assert r2["w3_status"] == "recorded"

    # Third distinct video hits unified W2+W3 daily cap=2 (both W2 and W3 are capped!)
    r3 = await bridge.record_watch_to_companion(d3, silent=True, daily_activity_cap=2)
    assert r3["w2_pushed"] is False
    assert r3["w3_recorded"] is False
    assert r3["w3_status"] == "daily_cap_reached"
    assert len(harness.memory_push.records) == 2
    assert len(harness.role_life.activities) == 2
    assert harness.notify_count == 2
    harness.runtime.close()


def test_format_local_time_survives_missing_tzdata(monkeypatch: pytest.MonkeyPatch) -> None:
    import video_watch.companion.bridge as bridge_mod

    def _missing_zoneinfo(_name: str):
        raise KeyError("No time zone found with key Asia/Shanghai")

    monkeypatch.setattr(bridge_mod, "ZoneInfo", _missing_zoneinfo)
    at_utc = datetime(2026, 6, 15, 7, 30, tzinfo=timezone.utc)
    info = CompanionBridge._format_local_time_info(at_utc, "Asia/Shanghai")
    assert info["timezone"] == "Asia/Shanghai"
    assert info["hour"] == 15
    assert info["period"] == "下午"
    assert "+08:00" in info["iso"]


@pytest.mark.asyncio
async def test_role_gate_positional_init_and_public_dict_stale_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 15, 7, 30, tzinfo=timezone.utc)
    stale_snap = RoleContextSnapshot(
        captured_at_iso=now.isoformat(),
        companion_connected=True,
        companion_version="7.5.8",
        local_time={"iso": "2026-06-15T15:30:00+08:00", "hour": 15, "period": "下午"},
        role_state={"state": "saved", "age_minutes": 480, "busy": "忙碌", "mood": "平静"},
        chat_context={"foreground_busy": False, "quiet_hours_active": False, "share_channel_available": True},
    )
    fresh_snap = RoleContextSnapshot(
        captured_at_iso=now.isoformat(),
        companion_connected=True,
        companion_version="7.5.8",
        local_time={"iso": "2026-06-15T15:30:00+08:00", "hour": 15, "period": "下午"},
        role_state={"state": "saved", "age_minutes": 45, "busy": "空闲", "mood": "开心"},
        chat_context={"foreground_busy": False, "quiet_hours_active": False, "share_channel_available": True},
    )
    assert stale_snap.to_public_dict(stale_state_minutes=360)["role_state"]["stale"] is True
    assert fresh_snap.to_public_dict(stale_state_minutes=360)["role_state"]["stale"] is False
    assert fresh_snap.to_public_dict(stale_state_minutes=30)["role_state"]["stale"] is True

    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness(
        now_utc=now,
        role_state_doc={
            "state": "saved",
            "revision": 2,
            "updated_at": (now - timedelta(minutes=480)).isoformat(),
            "values": {"busy": "忙碌", "mood": "平静"},
        },
    )
    harness.mount(monkeypatch)
    ctx = _FakeLLMContext(
        [
            '{"allow_browse": true, "allow_share": true, "share_count_hint": 1, '
            '"reason": "快照较旧，以当前空档放行", "suggested_recheck_minutes": 90, '
            '"mood_keywords": ["放松"], "platform_preference": "any"}'
        ]
    )
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    # Positional bridge argument (matching main.py startup call) must succeed
    gate = RoleBrowseGate(
        bridge,
        context=ctx,
        config=RoleGateConfig(gate_mode="auto", stale_state_minutes=360),
    )
    decision = await gate.evaluate(force_fresh=True, now=now)
    assert decision.allow_browse is True
    assert decision.snapshot_summary["role_state"]["stale"] is True
    assert decision.snapshot_summary["role_state"]["age_minutes"] == 480
    harness.runtime.close()


@pytest.mark.asyncio
async def test_send_qq_video_media_oversized_fallback_has_no_robotic_disclaimer(tmp_path: Any) -> None:
    oversized = tmp_path / "big.mp4"
    oversized.write_bytes(b"0" * 1_500_000)  # 1.5MB > max_mb=1
    sent_payloads: list[tuple[str, Any]] = []

    class _SendCtx:
        async def send_message(self, umo: str, chain: Any) -> bool:
            sent_payloads.append((umo, chain))
            return True

    bridge = CompanionBridge(
        context=_SendCtx(),
        config=CompanionBridgeConfig(standalone_fallback_umos=("aiocqhttp:FriendMessage:u_test_1",)),
    )
    digest = _sample_digest(platform="bilibili", media_id="BV1oversize99", title="超可爱的橘猫拆箱")
    outcome = await bridge.send_qq_video_media(
        digest,
        media_file_path=oversized,
        max_mb=1,
        target_umos=("aiocqhttp:FriendMessage:u_test_1",),
    )
    assert outcome.accepted is True
    assert len(sent_payloads) == 1
    rendered = str(sent_payloads[0][1])
    assert "限制" not in rendered
    assert "已转为" not in rendered
    assert "超可爱的橘猫拆箱" in rendered


@pytest.mark.asyncio
async def test_official_readonly_context_api_snapshot_preferred_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 15, 7, 30, tzinfo=timezone.utc)
    calls: list[tuple[str, str, Any]] = []

    class _PureOfficialAPI:
        version = "7.6.0"
        readonly_context_api_version = "companion.readonly-context.v1"

        def mobile_pairing_candidates(self) -> list[str]:
            return ["u_official_1"]

        async def get_role_context_snapshot(
            self, user_id: str, *, purpose: str = "chat", now: Any = None
        ) -> dict[str, Any]:
            calls.append((user_id, purpose, now))
            return {
                "schema": "companion.role-context-snapshot.v1",
                "captured_at": "2026-06-15T07:30:00Z",
                "timezone": "Asia/Shanghai",
                "role_state": {
                    "state": "saved",
                    "revision": 5,
                    "age_minutes": 18,
                    "energy": 84,
                    "mood": "惬意",
                    "busy": "刚午休完很轻松",
                },
                "sleep_execution": {"state": "awake", "awake_minutes": 420},
                "life_lease": {"activity": "喝下午茶", "remaining_minutes": 30},
                "schedule_mode": "orchestrated",
                "calendar_items": [
                    {"id": "cal-1", "kind": "role_plan", "state": "accepted", "title": "自由休息"}
                ],
                "active_activities": [
                    {"id": "act-1", "state": "active", "kind": "activity", "description": "刷手机"}
                ],
                "recent_life": [{"kind": "diary", "summary": "上午效率不错"}],
                "role_profile": {"name": "小汐", "hobbies": "看萌宠与手工"},
                "recent_self_utterances": [
                    {"at": "2026-06-15T07:00:00Z", "scope_kind": "private", "text": "午后好安静呀"}
                ],
                "proactive_status": {
                    "purpose": purpose,
                    "foreground_busy": False,
                    "proactive_denied": False,
                    "proactive_policy_reason": "",
                    "quiet_hours_active": False,
                    "quiet_window": "23:30-07:30",
                    "daily_used": 1,
                    "daily_limit": 5,
                    "last_input_at": "2026-06-15T06:50:00Z",
                    "minutes_since_last_user_msg": 40,
                    "unanswered_proactive_count": 0,
                    "unanswered_paused": False,
                    "share_channel_available": True,
                },
            }

    mod = types.ModuleType(PRIVATE_COMPANION_MAIN_MODULE)
    mod.get_private_companion_api = lambda: _PureOfficialAPI()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, mod)

    bridge = CompanionBridge(_FakeLLMContext([]), CompanionBridgeConfig(contact_purpose="chat"))
    snap = await bridge.collect_role_context_snapshot(now=now)
    assert snap is not None
    assert len(calls) == 1
    assert calls[0][0] == "u_official_1"
    assert calls[0][1] == "chat"
    assert snap.companion_connected is True
    assert snap.companion_version == "7.6.0"
    assert snap.role_profile["name"] == "小汐"
    assert snap.role_state["energy"] == 84
    assert snap.life_lease == {"activity": "喝下午茶", "remaining_minutes": 30}
    assert snap.chat_context["companion_daily_used"] == 1
    assert snap.chat_context["companion_daily_limit"] == 5
    assert snap.chat_context["share_channel_available"] is True
    assert snap.chat_context["recent_turns"] == []
    assert len(snap.chat_context["recent_self_utterances"]) == 1
    assert snap.local_time["hour"] == 15
    assert snap.to_public_dict()["role_state"]["stale"] is False

    # Unexpected schema from official API gracefully falls back to legacy read-only path
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "旧兜底"})
    harness = _FakeCompanionHarness(now_utc=now)
    harness.api.readonly_context_api_version = "companion.readonly-context.v1"

    async def _bad_official_snap(_uid: str, *, purpose: str = "chat", now: Any = None) -> dict[str, Any]:
        return {"schema": "unexpected.schema.v0"}

    harness.api.get_role_context_snapshot = _bad_official_snap
    harness.mount(monkeypatch)

    fallback_snap = await bridge.collect_role_context_snapshot(now=now)
    assert fallback_snap is not None
    assert fallback_snap.companion_connected is True
    assert fallback_snap.role_profile["name"] == "旧兜底"
    harness.runtime.close()


@pytest.mark.asyncio
async def test_official_readonly_context_api_delivery_status_preferred_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poll_counts: dict[str, int] = {}

    class _PureOfficialDeliveryAPI:
        version = "7.6.0"
        readonly_context_api_version = "companion.readonly-context.v1"

        def mobile_pairing_candidates(self) -> list[str]:
            return ["u_official_1"]

        async def get_proactive_contact_status(self, user_id: str, contact_id: str) -> dict[str, Any]:
            assert user_id == "u_official_1"
            poll_counts[contact_id] = poll_counts.get(contact_id, 0) + 1
            if contact_id == "ct_ok":
                if poll_counts[contact_id] == 1:
                    return {
                        "schema": "companion.proactive-contact-status.v1",
                        "contact_id": contact_id,
                        "status": "pending",
                        "delivered": False,
                        "reason": "pending",
                        "delivery_state": "queued",
                        "judge_decision": "",
                        "delivered_at": None,
                    }
                return {
                    "schema": "companion.proactive-contact-status.v1",
                    "contact_id": contact_id,
                    "status": "delivered",
                    "delivered": True,
                    "reason": "delivered",
                    "delivery_state": "delivered",
                    "judge_decision": "send",
                    "delivered_at": "2026-06-15T07:31:00Z",
                }
            return {
                "schema": "companion.proactive-contact-status.v1",
                "contact_id": contact_id,
                "status": "skipped",
                "delivered": False,
                "reason": "judge_drop_not_relevant",
                "delivery_state": "skipped",
                "judge_decision": "drop",
                "delivered_at": None,
            }

    mod = types.ModuleType(PRIVATE_COMPANION_MAIN_MODULE)
    mod.get_private_companion_api = lambda: _PureOfficialDeliveryAPI()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, mod)

    bridge = CompanionBridge(_FakeLLMContext([]), CompanionBridgeConfig())
    ok_res = await bridge.wait_for_companion_delivery(
        "u_official_1", "ct_ok", timeout_s=2.0, poll_interval_s=0.05
    )
    assert ok_res.status == "delivered"
    assert ok_res.delivered is True
    assert ok_res.judge_decision == "send"
    assert poll_counts["ct_ok"] == 2

    skip_res = await bridge.wait_for_companion_delivery(
        "u_official_1", "ct_drop", timeout_s=2.0, poll_interval_s=0.05
    )
    assert skip_res.status == "skipped"
    assert skip_res.delivered is False
    assert skip_res.reason == "judge_drop_not_relevant"
    assert skip_res.judge_decision == "drop"

    # Error in official API gracefully falls back to legacy read-only SQL path
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={})
    harness = _FakeCompanionHarness()
    harness.api.readonly_context_api_version = "companion.readonly-context.v1"

    async def _broken_official_status(_uid: str, _cid: str) -> dict[str, Any]:
        raise RuntimeError("transient_official_api_error")

    harness.api.get_proactive_contact_status = _broken_official_status
    harness.runtime.execute_write(
        "INSERT INTO proactive_contacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ct_fallback",
            "task-fb-1",
            harness.target_ctx.key,
            json.dumps({"decision": "send", "judge": {"decision": "send"}}),
            "hi",
            "hash-fb-1",
            "op-fb-1",
            harness.now_utc.isoformat(),
        ),
    )
    harness.runtime.execute_write(
        "INSERT INTO background_deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "deliv-fb-1",
            "proactive.contact",
            harness.target_ctx.key,
            json.dumps({"source_ref": "ct_fallback"}),
            "hash-fb-1",
            "{}",
            "task-deliv-fb-1",
            "delivered",
            "op-deliv-fb-1",
            None,
            None,
            "2026-06-15T07:32:00Z",
            None,
            "ok",
        ),
    )
    harness.mount(monkeypatch)

    fb_res = await bridge.wait_for_companion_delivery(
        harness.user_id, "ct_fallback", timeout_s=2.0, poll_interval_s=0.05
    )
    assert fb_res.status == "delivered"
    assert fb_res.delivered is True
    harness.runtime.close()
