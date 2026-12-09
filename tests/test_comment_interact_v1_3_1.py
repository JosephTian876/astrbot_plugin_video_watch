"""Comprehensive v1.3.1 tests for Bilibili comment whitelist binding, AstrBot chat LLM routing,
video ownership grounding, persona-aligned video taste, and unified LLM slot resolution.

All user IDs, Bilibili MIDs, UMOs, and BV IDs below are 100% synthetic.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from video_watch.companion.bridge import (
    CHAT_MODEL_SENTINEL,
    CompanionBridge,
    CompanionBridgeConfig,
    ShareOutcome,
)
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
    WhitelistBinding,
    normalize_bili_mid,
    parse_whitelist_bindings,
)
from video_watch.companion.proactive import (
    BrowseCandidate,
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
)
from video_watch.companion.reactive import ReactiveConfig, VideoWatchService, WatchResult
from video_watch.companion.role_gate import RoleCommentDecision
from video_watch.models import VideoAuthor, VideoDigest, VideoMedia, VideoStats, WatchConfig
from video_watch.providers.bilibili.comment_client import CommentInboxItem
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Synthetic Companions & AstrBot Host Fakes (100% isolated, read-only mocks)
# ---------------------------------------------------------------------------


@dataclass
class _FakeScope:
    platform: str = "default"
    bot_id: str = "bot-synth-1"
    installation_id: str = "inst-synth-1"
    native_scope_id: str = "14000049"


@dataclass
class _FakeRole:
    subject_id: str = "role-xiaotao"


@dataclass
class _FakeRoleBinding:
    role: _FakeRole = field(default_factory=_FakeRole)
    persona_id: str = "persona-xiaotao"


@dataclass
class _FakeTargetContext:
    scope: _FakeScope = field(default_factory=_FakeScope)
    role_binding: _FakeRoleBinding = field(default_factory=_FakeRoleBinding)
    key: str = "private:default:14000049"


class _FakeRuntime:
    def __init__(self, role_fields: dict[str, str], rel_fields: dict[str, str]) -> None:
        self.role_fields = dict(role_fields)
        self.rel_fields = dict(rel_fields)

    @contextmanager
    def read_only_snapshot(self):
        yield self


class _FakeRoleStateService:
    def __init__(self, *, mood: str = "开心", location: str = "书房", activity: str = "在刷B站") -> None:
        self._mood = mood
        self._location = location
        self._activity = activity

    def read(self, target_ctx: Any, *, at: Any = None, injection: bool = False) -> dict[str, Any]:
        return {
            "values": {"mood": self._mood, "location": self._location},
            "life_lease": {"activity": self._activity},
        }


class _FakeConvHistory:
    def __init__(self, turns: list[dict[str, str]]) -> None:
        self._turns = list(turns)

    def capture(self, target_ctx: Any, at: Any, **kwargs: Any) -> list[dict[str, str]]:
        return list(self._turns)

    def read(self, snap: Any, target_ctx: Any, at: Any, **kwargs: Any) -> list[dict[str, str]]:
        return list(snap)


class _FakeMemoryPushPort:
    def __init__(self) -> None:
        self.records: list[Any] = []

    async def push(self, record: Any) -> str:
        self.records.append(record)
        return f"mem-{len(self.records)}"


class _FakeRoleLifeService:
    def __init__(self) -> None:
        self.activities: dict[str, Any] = {}

    def activity(self, activity_id: str, *, owner: Any = None) -> Any:
        return self.activities.get(activity_id)

    def list_activities(self, *, owner: Any = None, **kwargs: Any) -> list[Any]:
        return list(self.activities.values())

    def record_activity(self, act: Any) -> None:
        self.activities[act.activity_id] = act


class _FakeDisplayNames:
    def __init__(self, cache: dict[tuple[str, str, str, str], tuple[float, str]]) -> None:
        self._cache = dict(cache)


class _FakeTopology:
    def private_session_id(self, platform_id: str, account_id: str, participant_id: str) -> str:
        return str(participant_id)


class _FakeNativeExtensions:
    def __init__(self, role_instruction: str = "") -> None:
        self._role_instruction = role_instruction

    async def persona_guard(self, scope: Any, role_binding: Any) -> dict[str, str]:
        return {"prompt": self._role_instruction}


class _FakeController:
    def __init__(
        self,
        *,
        display_cache: dict[tuple[str, str, str, str], tuple[float, str]] | None = None,
        judge_model: str = "cheap-task-judge",
        role_instruction: str = "",
    ) -> None:
        self._display_names = _FakeDisplayNames(display_cache or {})
        self.topology = _FakeTopology()
        self.native_extensions = _FakeNativeExtensions(role_instruction)
        self._judge_model = judge_model
        self.judge_route_calls: int = 0

    def task_model_route(self, uid: str, task_name: str, **kwargs: Any) -> dict[str, str]:
        self.judge_route_calls += 1
        return {"provider": self._judge_model}


class _FakeApplication:
    def __init__(
        self,
        runtime: _FakeRuntime,
        *,
        turns: list[dict[str, str]] | None = None,
        mood: str = "开心",
        location: str = "书房",
        activity: str = "在刷B站",
    ) -> None:
        self.runtime = runtime
        self.role_state = _FakeRoleStateService(mood=mood, location=location, activity=activity)
        self.background_history = types.SimpleNamespace(
            conversation=_FakeConvHistory(turns or [])
        )
        self.memory_push = _FakeMemoryPushPort()
        self.role_life = _FakeRoleLifeService()
        self.clock = types.SimpleNamespace(
            now=lambda: datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
        )


def _install_fake_companion_v2_modules(monkeypatch: pytest.MonkeyPatch, pkg_root: str) -> None:
    """Register minimal in-memory companion_v2 modules for strictly isolated testing."""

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

    class _ConversationRoleProfileContext:
        def __init__(self, runtime: _FakeRuntime) -> None:
            self._rt = runtime

        def capture(self, target_ctx: Any, at: Any) -> dict[str, Any]:
            return {"fields": dict(self._rt.role_fields)}

    class _ConversationRelationshipProfileContext:
        def __init__(self, runtime: _FakeRuntime) -> None:
            self._rt = runtime

        def capture(self, target_ctx: Any, at: Any) -> dict[str, Any]:
            return {"fields": dict(self._rt.rel_fields)}

    @dataclass(frozen=True)
    class _RoleOwnerRef:
        installation_id: str
        bot_id: str
        role_id: str

    class _RoleActivityState:
        COMPLETED = "completed"

    @dataclass
    class _RoleActivity:
        activity_id: str
        owner: Any
        description: str
        state: str
        started_at: Any = None
        completed_at: Any = None
        checkpoint: str = ""
        work: Any = None
        kwargs: dict[str, Any] = field(default_factory=dict)

        def __init__(self, **kw: Any) -> None:
            self.activity_id = str(kw.get("activity_id") or "")
            self.owner = kw.get("owner")
            self.description = str(kw.get("description") or "")
            self.state = str(kw.get("state") or "")
            self.started_at = kw.get("started_at")
            self.completed_at = kw.get("completed_at")
            self.checkpoint = str(kw.get("checkpoint") or "")
            self.work = kw.get("work")
            self.kwargs = dict(kw)

    async def _push_memory(port: Any, record: Any) -> str | None:
        return await port.push(record)

    def _push_memory_id(kind: str, *identity: Any) -> str:
        return f"companion_v2_{kind}_" + "_".join(str(x) for x in identity)

    root_pkg = types.ModuleType(pkg_root)
    v2_pkg = types.ModuleType(f"{pkg_root}.companion_v2")
    role_mod = types.ModuleType(f"{pkg_root}.companion_v2.role_profile.context")
    role_mod.ConversationRoleProfileContext = _ConversationRoleProfileContext
    rel_mod = types.ModuleType(f"{pkg_root}.companion_v2.relationships.profile")
    rel_mod.ConversationRelationshipProfileContext = _ConversationRelationshipProfileContext
    mp_mod = types.ModuleType(f"{pkg_root}.companion_v2.capabilities.memory_push")
    mp_mod.MemoryPushRecord = _MemoryPushRecord
    mp_mod.push_memory = _push_memory
    mp_mod.push_memory_id = _push_memory_id
    mp_mod.PUSH_PERSONA_LIFE = "persona_life"
    mp_mod.PUSH_SHARED_EXPERIENCE = "shared_experience"
    exec_mod = types.ModuleType(f"{pkg_root}.companion_v2.execution.models")
    exec_mod.TaskContext = _FakeTargetContext
    rw_mod = types.ModuleType(f"{pkg_root}.companion_v2.role_work.models")
    rw_mod.RoleActivity = _RoleActivity
    rw_mod.RoleActivityState = _RoleActivityState
    refs_mod = types.ModuleType(f"{pkg_root}.companion_v2.foundation.refs")
    refs_mod.RoleOwnerRef = _RoleOwnerRef

    for name, mod in (
        (pkg_root, root_pkg),
        (f"{pkg_root}.companion_v2", v2_pkg),
        (f"{pkg_root}.companion_v2.role_profile", types.ModuleType(f"{pkg_root}.companion_v2.role_profile")),
        (f"{pkg_root}.companion_v2.role_profile.context", role_mod),
        (f"{pkg_root}.companion_v2.relationships", types.ModuleType(f"{pkg_root}.companion_v2.relationships")),
        (f"{pkg_root}.companion_v2.relationships.profile", rel_mod),
        (f"{pkg_root}.companion_v2.capabilities", types.ModuleType(f"{pkg_root}.companion_v2.capabilities")),
        (f"{pkg_root}.companion_v2.capabilities.memory_push", mp_mod),
        (f"{pkg_root}.companion_v2.execution", types.ModuleType(f"{pkg_root}.companion_v2.execution")),
        (f"{pkg_root}.companion_v2.execution.models", exec_mod),
        (f"{pkg_root}.companion_v2.role_work", types.ModuleType(f"{pkg_root}.companion_v2.role_work")),
        (f"{pkg_root}.companion_v2.role_work.models", rw_mod),
        (f"{pkg_root}.companion_v2.foundation", types.ModuleType(f"{pkg_root}.companion_v2.foundation")),
        (f"{pkg_root}.companion_v2.foundation.refs", refs_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


class _FakeCompanionAPI:
    def __init__(
        self,
        *,
        pkg_root: str,
        targets: dict[str, tuple[Any, _FakeApplication, _FakeTargetContext]],
        controller: _FakeController,
    ) -> None:
        self.__module__ = f"{pkg_root}.main"
        self.version = "7.5.2"
        self._targets = dict(targets)
        self.controller = controller

    def mobile_pairing_candidates(self) -> list[str]:
        return list(self._targets.keys())

    def mobile_target_context(self, user_id: str) -> tuple[Any, _FakeApplication, _FakeTargetContext] | None:
        return self._targets.get(str(user_id))

    def task_model_route(self, uid: str, task_name: str, **kwargs: Any) -> dict[str, str]:
        return self.controller.task_model_route(uid, task_name, **kwargs)


class _FakeProvider:
    def __init__(self, pid: str) -> None:
        self._pid = pid

    def meta(self) -> Any:
        return types.SimpleNamespace(id=self._pid)


class _FakeAstrBotContext:
    def __init__(
        self,
        *,
        umo_chat_providers: dict[str, str] | None = None,
        default_chat_provider: str = "gemini/gemini-4-default",
        providers: list[str] | None = None,
        persona_by_umo: dict[str, tuple[str, str]] | None = None,
        default_persona: tuple[str, str] = ("", ""),
        llm_replies: list[str] | None = None,
        llm_error: Exception | None = None,
    ) -> None:
        self._umo_chat_providers = dict(umo_chat_providers or {})
        self._default_chat_provider = default_chat_provider
        self._providers = [_FakeProvider(p) for p in (providers or [default_chat_provider])]
        self._persona_by_umo = dict(persona_by_umo or {})
        self._default_persona = default_persona
        self._llm_replies = list(llm_replies or [])
        self._llm_error = llm_error
        self.llm_calls: list[dict[str, Any]] = []
        self.sent_messages: list[tuple[str, Any]] = []

        self.conversation_manager = types.SimpleNamespace(
            get_curr_conversation_id=self._get_curr_conv_id,
            get_conversation=self._get_conv,
        )
        self.persona_manager = types.SimpleNamespace(
            resolve_selected_persona=self._resolve_selected_persona,
            get_default_persona_v3=self._get_default_persona_v3,
        )

    async def _get_curr_conv_id(self, umo: str) -> str:
        return f"cid:{umo}" if umo in self._persona_by_umo else ""

    async def _get_conv(self, umo: str, cid: str, create_if_not_exists: bool = False) -> dict[str, str]:
        if umo in self._persona_by_umo:
            return {"persona_id": self._persona_by_umo[umo][0]}
        return {}

    async def _resolve_selected_persona(
        self,
        *,
        umo: str = "",
        conversation_persona_id: str | None = None,
        platform_name: str = "",
        provider_settings: Any = None,
    ) -> tuple[str, dict[str, str]]:
        if umo in self._persona_by_umo:
            name, prompt = self._persona_by_umo[umo]
            return name, {"name": name, "prompt": prompt}
        if self._default_persona[1]:
            return self._default_persona[0], {
                "name": self._default_persona[0],
                "prompt": self._default_persona[1],
            }
        return "", {}

    async def _get_default_persona_v3(self, umo: str = "") -> dict[str, str]:
        return {"name": self._default_persona[0], "prompt": self._default_persona[1]}

    async def get_current_chat_provider_id(self, umo: str = "") -> str:
        if umo and umo in self._umo_chat_providers:
            return self._umo_chat_providers[umo]
        if not umo:
            return self._default_chat_provider
        return ""

    def get_all_providers(self) -> list[_FakeProvider]:
        return list(self._providers)

    def get_provider_by_id(self, pid: str) -> _FakeProvider | None:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_platform_inst(self, platform_id: str) -> Any:
        if platform_id == "default":
            return types.SimpleNamespace(meta=lambda: types.SimpleNamespace(name="aiocqhttp"))
        return None

    async def llm_generate(
        self,
        *,
        chat_provider_id: str,
        prompt: str,
        system_prompt: str = "",
        **kwargs: Any,
    ) -> Any:
        self.llm_calls.append(
            {
                "chat_provider_id": chat_provider_id,
                "prompt": prompt,
                "system_prompt": system_prompt,
            }
        )
        if self._llm_error is not None:
            raise self._llm_error
        text = self._llm_replies.pop(0) if self._llm_replies else '{"decision":"reply","text":"确实好好看！","reason":"ok"}'
        return types.SimpleNamespace(completion_text=text)

    async def send_message(self, umo: str, chain: Any) -> bool:
        self.sent_messages.append((umo, chain))
        return True


def _build_full_companion_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ctx: _FakeAstrBotContext,
    uid: str = "14000049",
    role_fields: dict[str, str] | None = None,
    rel_fields: dict[str, str] | None = None,
    turns: list[dict[str, str]] | None = None,
    role_instruction: str = "",
    vision_provider_id: str = "cheap-vision-model",
    standalone_umos: list[str] | None = None,
) -> tuple[CompanionBridge, _FakeApplication, _FakeController]:
    pkg_root = "fake_private_companion_v131"
    _install_fake_companion_v2_modules(monkeypatch, pkg_root)

    rf = role_fields or {
        "name": "小桃",
        "occupation": "插画师",
        "personality": "活泼傲娇、爱看二次元cos和手作模型",
        "hobbies": "Cosplay摄影、粘土手作、独立音乐",
        "daily_habits": "晚上喜欢边喝奶茶边刷B站",
        "boundaries": "讨厌营销号标题党和硬广带货",
    }
    relf = rel_fields or {
        "default_nickname": "阿泽",
        "role_relation": "亲密恋人",
        "interaction": "平时互怼又黏人，喜欢互相分享B站好看的视频",
    }
    conv_turns = turns if turns is not None else [
        {"role": "user", "text": "刚才刷到一个超绝的cos视频待会艾特你看", "received_at": "2026-12-09T11:50:00"},
        {"role": "assistant", "text": "好呀发来看看！", "delivered_at": "2026-12-09T11:51:00"},
    ]

    rt = _FakeRuntime(rf, relf)
    app = _FakeApplication(rt, turns=conv_turns, mood="心情超好", location="卧室", activity="窝着刷视频")
    tctx = _FakeTargetContext(scope=_FakeScope(native_scope_id=uid))
    controller = _FakeController(
        display_cache={("default", "bot-synth-1", "private", uid): (9999999999.0, "小泽同学")},
        judge_model="cheap-task-judge",
        role_instruction=role_instruction,
    )
    api = _FakeCompanionAPI(
        pkg_root=pkg_root,
        targets={uid: (object(), app, tctx)},
        controller=controller,
    )
    monkeypatch.setattr(_FakeCompanionAPI, "__module__", f"{pkg_root}.astrbot_host.extension_api")
    bridge = CompanionBridge(
        ctx,
        CompanionBridgeConfig(
            prefer_private_companion=True,
            standalone_fallback_umos=list(standalone_umos or []),
            vision_provider_id=vision_provider_id,
        ),
    )
    monkeypatch.setattr(bridge, "discover_api", lambda: (api, "test_mock", "7.5.2"))
    return bridge, app, controller


class _FakeCommentClient:
    def __init__(self, *, self_mid: int = 100001, at_items: list[CommentInboxItem] | None = None) -> None:
        self.auth = types.SimpleNamespace(is_logged_in=lambda: True, self_mid=self_mid)
        self._at_items = list(at_items or [])
        self.posted: list[tuple[int, str]] = []

    async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        return list(self._at_items)

    async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        return []

    async def post_comment_reply(self, item: CommentInboxItem, reply_text: str) -> dict[str, Any]:
        self.posted.append((item.rpid, reply_text))
        return {"ok": True, "rpid": item.rpid + 1000, "status": "ok"}

    def status(self) -> dict[str, Any]:
        return {"logged_in": True}


class _AllowRoleGate:
    async def evaluate_comment_interaction(self, **kwargs: Any) -> RoleCommentDecision:
        return RoleCommentDecision(
            allow_reply=True,
            reason="free",
            max_replies_this_round=3,
            tone_hint="自然轻松",
            suggested_recheck_minutes=15,
            snapshot_summary={"role_name": "小桃", "role_state": {"mood": "开心", "location": "书房"}},
        )


def _make_bili_item(
    *,
    rpid: int = 5001,
    sender_mid: str = "39000069",
    sender_name: str = "阿泽B站号",
    content: str = "@小桃 好看",
    bvid: str = "BV1xx411c7mD",
    title: str = "【Cos正片】白毛剑客雪地外景",
) -> CommentInboxItem:
    return CommentInboxItem(
        feed_kind="at",
        rpid=rpid,
        oid=170001,
        reply_type=1,
        root_id=rpid,
        parent_id=0,
        business_id=1,
        bvid=bvid,
        title=title,
        sender_mid=sender_mid,
        sender_name=sender_name,
        content=content,
        parent_content="",
        event_time=1_700_000_000.0,
    )


# ---------------------------------------------------------------------------
# 1. MID Normalization & WhitelistBinding Round-Trip
# ---------------------------------------------------------------------------


def test_normalize_bili_mid_and_whitelist_binding_roundtrip() -> None:
    assert normalize_bili_mid(39000069) == "39000069"
    assert normalize_bili_mid("39000069") == "39000069"
    assert normalize_bili_mid("UID:39000069") == "39000069"
    assert normalize_bili_mid("mid=39000069") == "39000069"
    assert normalize_bili_mid("https://space.bilibili.com/39000069/dynamic") == "39000069"
    assert normalize_bili_mid("https://m.bilibili.com/space/39000069?spm=1") == "39000069"
    assert normalize_bili_mid("0") == ""
    assert normalize_bili_mid("abc") == ""
    assert normalize_bili_mid(True) == ""

    b1 = WhitelistBinding.from_raw(
        "https://space.bilibili.com/39000069=default:FriendMessage:14000049|阿泽|阿泽B站号|备注信息"
    )
    assert b1 is not None
    assert b1.bili_mid == "39000069"
    assert b1.companion_umo == "default:FriendMessage:14000049"
    assert b1.companion_user_id == "14000049"
    assert b1.user_label == "阿泽"
    assert b1.bili_name == "阿泽B站号"
    assert b1.note == "备注信息"

    serialized = b1.to_config_str()
    assert serialized == "39000069=default:FriendMessage:14000049|阿泽|阿泽B站号|备注信息"
    assert WhitelistBinding.from_raw(serialized) == b1

    # Dict parsing + delimiter sanitization + deduplication (later entry wins)
    bindings = parse_whitelist_bindings(
        [
            "39000069=14000049|旧称呼",
            {
                "bili_mid": "https://space.bilibili.com/39000069",
                "companion_umo": "default:FriendMessage:14000049",
                "user_label": "阿泽|去分隔=号",
                "bili_name": "新昵称",
                "note": "line1\nline2",
            },
            "invalid-line-no-equals",
        ]
    )
    assert len(bindings) == 1
    assert bindings[0].user_label == "阿泽 去分隔 号"
    assert bindings[0].note == "line1 line2"

    cfg = CommentInteractConfig.from_plugin_config(
        {
            "comment_interact": {
                "reply_scope": "whitelist",
                "owner_mid": "https://space.bilibili.com/11111111",
                "whitelist_mids": ["UID:22222222"],
                "whitelist_bindings": [serialized],
                "reply_provider_id": "__chat__",
            }
        }
    )
    assert cfg.owner_mid == "11111111"
    assert cfg.whitelist_mids == ["22222222"]
    assert cfg.reply_provider_id == "__chat__"
    assert cfg.effective_whitelist_mids() == {"11111111", "22222222", "39000069"}
    assert cfg.binding_for_mid("https://space.bilibili.com/39000069") == b1


# ---------------------------------------------------------------------------
# 2. Live #256 Scenario Replay (Bound Partner + 3rd-Party Video + Chat LLM + Full Persona + W2 Private)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_bug_256_replay_bound_partner_third_party_video_full_persona_and_w2_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_persona = (
        "你是小桃，热爱二次元与手作的元气插画师。"
        + ("你平时说话轻快自然，喜欢聊镜头光影、妆造细节与布景氛围。" * 45)
        + "TAIL_PERSONA_MARKER_1500"
    )
    assert len(long_persona) > 1200

    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-hydrogen", "gemini/gemini-4-default", "cheap-task-judge", "cheap-vision-model"],
        persona_by_umo={"default:FriendMessage:14000049": ("小桃", long_persona)},
        llm_replies=[
            '{"decision": "reply", "text": "雪景光影太绝啦，这套cos的妆造和披风质感都好顶！", "reason": "陪绑定伴侣一起看cos视频"}'
        ],
    )
    bridge, app, controller = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "watch.db", clock=lambda: 1_700_000_060.0)
    await store.initialize()
    try:
        # Seed cached digest of the 3rd-party UP's cos video (up_mid != bot self_mid 100001)
        cos_digest = VideoDigest(
            platform="bilibili",
            media_id="BV1xx411c7mD",
            media_type="video",
            author_name="千岁Cos",
            up_mid="88888888",
            title_or_desc="【Cos正片】白毛剑客雪地外景",
            summary="雪地外景Cos正片，白发长剑造型，逆光构图非常有电影感。",
            duration_s=62.0,
            mode_used="keyframes",
            confidence="high",
            tname="影视",
        )
        await store.mark_watched("bilibili:BV1xx411c7mD", cos_digest, platform="bilibili", author_id="88888888")

        client = _FakeCommentClient(self_mid=100001, at_items=[_make_bili_item()])
        cfg = CommentInteractConfig.from_plugin_config(
            {
                "comment_interact": {
                    "enabled": True,
                    "reply_scope": "whitelist",
                    "whitelist_bindings": [
                        "39000069=default:FriendMessage:14000049|阿泽|阿泽B站号"
                    ],
                    "reply_provider_id": "",
                    "watch_video_before_reply": True,
                    "record_to_companion": True,
                }
            }
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,
            watch_service=None,
            bridge=bridge,
            role_gate=_AllowRoleGate(),
            store=store,
            config=cfg,
            context=ctx,
            clock=lambda: 1_700_000_060.0,
            sleep_fn=lambda _: asyncio.sleep(0),
        )

        res = await interactor.run_once(respect_role_gate=True, dry_run=False)
        assert res["status"] == "ok"
        assert res["replied_count"] == 1
        assert len(client.posted) == 1

        # 1. Strictly uses AstrBot active conversation model for bound UMO — NEVER proactive.judge or vision!
        assert len(ctx.llm_calls) == 1
        call = ctx.llm_calls[0]
        assert call["chat_provider_id"] == "gemini/gemini-4-hydrogen"
        assert controller.judge_route_calls == 0

        # 2. System prompt carries partner identity, public-comment privacy guardrail, 3rd-party ownership fact, & FULL persona
        sys_p = call["system_prompt"]
        assert "阿泽" in sys_p
        assert "亲密恋人" in sys_p
        assert "不要泄露私聊" in sys_p
        assert "【作品归属事实】" in sys_p
        assert "并非你本人作品" in sys_p
        assert "千岁Cos" in sys_p
        assert "TAIL_PERSONA_MARKER_1500" in sys_p

        # 3. User prompt includes bound partner's recent private chat context
        assert "<recent_private_chat_context>" in call["prompt"]
        assert "超绝的cos视频" in call["prompt"]

        # 4. Run summary item surfaces matched partner + provider + persona metadata
        item_res = res["items"][0]
        assert item_res["matched_companion_user"] == "阿泽"
        assert item_res["provider_used"] == "gemini/gemini-4-hydrogen"
        assert item_res["provider_source"] == "astrbot_umo_chat_provider"
        assert item_res["persona_name"] == "小桃"

        # 5. SQLite replied_comments persists companion_umo, bound_user_label, provider_used
        rows = await store.list_comment_interactions(limit=5)
        assert len(rows) == 1
        assert rows[0]["companion_umo"] == "default:FriendMessage:14000049"
        assert rows[0]["bound_user_label"] == "阿泽"
        assert rows[0]["provider_used"] == "gemini/gemini-4-hydrogen"

        # 6. W2 MemoryPushRecord targets scope="private", session_id=umo, visibility="private_pair" (NOT unknown/bot_self!)
        assert len(app.memory_push.records) == 1
        w2_rec = app.memory_push.records[0]
        assert w2_rec.scope == "private"
        assert w2_rec.session_id == "default:FriendMessage:14000049"
        assert w2_rec.visibility == "private_pair"
        assert w2_rec.kind == "shared_experience"
        assert "阿泽（B站：阿泽B站号）" in w2_rec.content
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Video Ownership Grounding: Self Video vs Unknown Owner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_video_ownership_self_vs_unknown_grounding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-default"],
        llm_replies=[
            '{"decision":"reply","text":"谢谢支持我拍的这条呀！","reason":"self_video"}',
            '{"decision":"reply","text":"这条确实挺有意思的！","reason":"unknown_owner"}',
        ],
    )
    bridge, _app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "watch.db", clock=lambda: 1_700_000_060.0)
    await store.initialize()
    try:
        self_digest = VideoDigest(
            platform="bilibili",
            media_id="BV17x411w7KC",
            media_type="video",
            author_name="小桃本桃",
            up_mid="100001",
            title_or_desc="我的粘土手作Vlog",
            summary="自己录的粘土小猫制作过程。",
            mode_used="keyframes",
            confidence="high",
        )
        await store.mark_watched("bilibili:BV17x411w7KC", self_digest, platform="bilibili", author_id="100001")

        items = [
            _make_bili_item(rpid=6001, sender_mid="77777777", sender_name="路人甲", bvid="BV17x411w7KC", title="我的粘土手作Vlog"),
            _make_bili_item(rpid=6002, sender_mid="77777778", sender_name="路人乙", bvid="BV1GJ411x7h7", title="未知作者视频"),
        ]
        client = _FakeCommentClient(self_mid=100001, at_items=items)
        cfg = CommentInteractConfig(
            enabled=True,
            reply_scope="all",
            watch_video_before_reply=False,
            record_to_companion=False,
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,
            watch_service=None,
            bridge=bridge,
            role_gate=_AllowRoleGate(),
            store=store,
            config=cfg,
            context=ctx,
            clock=lambda: 1_700_000_060.0,
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        res = await interactor.run_once(respect_role_gate=False, dry_run=True)
        assert res["replied_count"] == 2
        assert len(ctx.llm_calls) == 2
        assert "该视频是你自己 B 站账号发布的作品" in ctx.llm_calls[0]["system_prompt"]
        assert "无法确认该视频是否为你本人发布" in ctx.llm_calls[1]["system_prompt"]
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4 & 5 & 6. Scope Matrix & Privacy Isolation (whitelist / all / owner_only)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_scope_whitelist_drops_unlisted_zero_llm_and_isolates_unbound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-hydrogen", "gemini/gemini-4-default"],
        llm_replies=['{"decision":"reply","text":"确实挺有意思的！","reason":"ok"}'],
    )
    bridge, app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "watch.db", clock=lambda: 1_700_000_060.0)
    await store.initialize()
    try:
        items = [
            _make_bili_item(rpid=7001, sender_mid="99999999", sender_name="未入白名单路人", content="@小桃 看看这个"),
            _make_bili_item(rpid=7002, sender_mid="55555555", sender_name="纯白名单熟人", content="@小桃 笑死了"),
        ]
        client = _FakeCommentClient(self_mid=100001, at_items=items)
        cfg = CommentInteractConfig.from_plugin_config(
            {
                "comment_interact": {
                    "enabled": True,
                    "reply_scope": "whitelist",
                    "whitelist_mids": ["55555555"],
                    "whitelist_bindings": ["39000069=default:FriendMessage:14000049|阿泽"],
                    "watch_video_before_reply": False,
                    "record_to_companion": True,
                }
            }
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,
            watch_service=None,
            bridge=bridge,
            role_gate=_AllowRoleGate(),
            store=store,
            config=cfg,
            context=ctx,
            clock=lambda: 1_700_000_060.0,
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        # Unlisted 99999999 dropped BEFORE any LLM call; only 55555555 processed!
        assert res["actionable_count"] == 1
        assert res["replied_count"] == 1
        assert len(ctx.llm_calls) == 1
        assert ctx.llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-default"
        # Privacy isolation: unbound whitelist user gets ZERO partner info or private chat turns
        assert "阿泽" not in ctx.llm_calls[0]["system_prompt"]
        assert "亲密恋人" not in ctx.llm_calls[0]["system_prompt"]
        assert "<recent_private_chat_context>" not in ctx.llm_calls[0]["prompt"]
        assert "超绝的cos视频" not in ctx.llm_calls[0]["prompt"]
        # W2 write-back stays unknown/bot_self for unbound sender
        assert len(app.memory_push.records) == 1
        assert app.memory_push.records[0].scope == "unknown"
        assert app.memory_push.records[0].visibility == "bot_self"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reply_scope_all_recognizes_bound_user_and_isolates_stranger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-hydrogen", "gemini/gemini-4-default"],
        llm_replies=[
            '{"decision":"reply","text":"阿泽眼光不错呀！","reason":"bound"}',
            '{"decision":"reply","text":"哈哈确实很精彩！","reason":"stranger"}',
        ],
    )
    bridge, app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "watch.db", clock=lambda: 1_700_000_060.0)
    await store.initialize()
    try:
        items = [
            _make_bili_item(rpid=8001, sender_mid="39000069", sender_name="阿泽B站号", content="@小桃 好看"),
            _make_bili_item(rpid=8002, sender_mid="77777777", sender_name="陌生网友", content="@小桃 这段好强"),
        ]
        items[0].event_time = 1_700_000_020.0
        items[1].event_time = 1_700_000_010.0

        client = _FakeCommentClient(self_mid=100001, at_items=items)
        cfg = CommentInteractConfig.from_plugin_config(
            {
                "comment_interact": {
                    "enabled": True,
                    "reply_scope": "all",
                    "whitelist_bindings": ["39000069=default:FriendMessage:14000049|阿泽"],
                    "watch_video_before_reply": False,
                    "record_to_companion": True,
                    "daily_activity_cap": 5,
                }
            }
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,
            watch_service=None,
            bridge=bridge,
            role_gate=_AllowRoleGate(),
            store=store,
            config=cfg,
            context=ctx,
            clock=lambda: 1_700_000_060.0,
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["replied_count"] == 2
        assert len(ctx.llm_calls) == 2

        # Call 0 = bound partner
        assert ctx.llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-hydrogen"
        assert "阿泽" in ctx.llm_calls[0]["system_prompt"]
        assert "<recent_private_chat_context>" in ctx.llm_calls[0]["prompt"]

        # Call 1 = stranger (100% isolated from private companion context!)
        assert ctx.llm_calls[1]["chat_provider_id"] == "gemini/gemini-4-default"
        assert "并非你绑定的私聊伴侣" in ctx.llm_calls[1]["system_prompt"]
        assert "阿泽" not in ctx.llm_calls[1]["system_prompt"]
        assert "亲密恋人" not in ctx.llm_calls[1]["system_prompt"]
        assert "<recent_private_chat_context>" not in ctx.llm_calls[1]["prompt"]
        assert "超绝的cos视频" not in ctx.llm_calls[1]["prompt"]

        # W2 records: partner -> private/private_pair; stranger -> unknown/bot_self
        assert len(app.memory_push.records) == 2
        assert app.memory_push.records[0].scope == "private"
        assert app.memory_push.records[0].session_id == "default:FriendMessage:14000049"
        assert app.memory_push.records[1].scope == "unknown"
        assert app.memory_push.records[1].visibility == "bot_self"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reply_scope_owner_only_uses_owner_primary_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-hydrogen", "gemini/gemini-4-default"],
        llm_replies=['{"decision":"reply","text":"我马上去看！","reason":"owner_fallback"}'],
    )
    bridge, app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "watch.db", clock=lambda: 1_700_000_060.0)
    await store.initialize()
    try:
        items = [
            _make_bili_item(rpid=8101, sender_mid="99999999", sender_name="陌生人", content="@小桃 哈哈"),
            _make_bili_item(rpid=8102, sender_mid="39000069", sender_name="阿泽B站号", content="@小桃 快看"),
        ]
        client = _FakeCommentClient(self_mid=100001, at_items=items)
        cfg = CommentInteractConfig.from_plugin_config(
            {
                "comment_interact": {
                    "enabled": True,
                    "reply_scope": "owner_only",
                    "owner_mid": "https://space.bilibili.com/39000069",
                    "watch_video_before_reply": False,
                    "record_to_companion": True,
                }
            }
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,
            watch_service=None,
            bridge=bridge,
            role_gate=_AllowRoleGate(),
            store=store,
            config=cfg,
            context=ctx,
            clock=lambda: 1_700_000_060.0,
            sleep_fn=lambda _: asyncio.sleep(0),
        )
        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["actionable_count"] == 1
        assert res["replied_count"] == 1
        assert ctx.llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-hydrogen"
        assert "阿泽" in ctx.llm_calls[0]["system_prompt"]
        assert "<recent_private_chat_context>" in ctx.llm_calls[0]["prompt"]
        assert app.memory_push.records[0].scope == "private"
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 7. Rich Companion Targets, User Identity & Sanitized Persona Taste Profile
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_companion_targets_rich_identity_and_sanitized_persona_taste(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        default_chat_provider="gemini/gemini-4-default",
        default_persona=("小桃", "我是小桃，喜欢手账和猫猫，联系QQ 14000049 会话 default:FriendMessage:14000049"),
    )
    bridge, _app, _ctrl = _build_full_companion_fixture(
        monkeypatch,
        ctx=ctx,
        role_fields={
            "name": "小桃",
            "occupation": "插画师",
            "personality": "活泼傲娇",
            "hobbies": "Cosplay与粘土手作，绝不能泄露14000049或default:FriendMessage:14000049",
            "boundaries": "讨厌硬广",
        },
        turns=[
            {"role": "user", "text": "PRIVATE_SECRET_TURN_" + ("甲" * 150), "received_at": "t1"},
            {"role": "assistant", "text": "t2", "delivered_at": "t2"},
            {"role": "user", "text": "t3", "received_at": "t3"},
            {"role": "assistant", "text": "t4", "delivered_at": "t4"},
            {"role": "user", "text": "t5", "received_at": "t5"},
        ],
    )

    targets = bridge.list_companion_targets()
    assert len(targets) == 1
    t = targets[0]
    assert t["id"] == "14000049"
    assert t["umo"] == "default:FriendMessage:14000049"
    assert t["platform"] == "aiocqhttp"
    assert t["display_name"] == "小泽同学"
    assert t["call_name"] == "阿泽"
    assert t["role_name"] == "小桃"
    assert t["role_relation"] == "亲密恋人"
    assert t["persona_id"] == "persona-xiaotao"
    assert "阿泽" in t["label"]

    ident = bridge.collect_companion_user_identity(umo="default:FriendMessage:14000049")
    assert ident["matched"] is True
    assert ident["call_name"] == "阿泽"
    assert ident["display_name"] == "小泽同学"
    assert ident["mood"] == "心情超好"
    assert ident["location"] == "卧室"
    assert ident["activity"] == "窝着刷视频"
    assert len(ident["recent_turns"]) == 4
    assert all(len(turn["text"]) <= 120 for turn in ident["recent_turns"])

    # Persona taste profile strips 6+ digit IDs & UMO strings, has ZERO private turns, <= 400 chars
    taste = await bridge.build_persona_taste_profile_async(umo="default:FriendMessage:14000049", max_chars=400)
    assert taste["source"] == "private_companion_role_profile"
    assert taste["persona_name"] == "小桃"
    assert len(taste["profile_text"]) <= 400
    assert "Cosplay" in taste["profile_text"]
    assert "14000049" not in taste["profile_text"]
    assert "FriendMessage" not in taste["profile_text"]
    assert "PRIVATE_SECRET_TURN" not in taste["profile_text"]

    # Standalone fallback (no private_companion) falls back cleanly to sanitized AstrBot persona
    monkeypatch.setattr(bridge, "discover_api", lambda: (None, "none", ""))
    taste_fallback = await bridge.build_persona_taste_profile_async(max_chars=400)
    assert taste_fallback["source"] == "astrbot_persona"
    assert "手账" in taste_fallback["profile_text"]
    assert "14000049" not in taste_fallback["profile_text"]
    assert "FriendMessage" not in taste_fallback["profile_text"]


# ---------------------------------------------------------------------------
# 8. Unified LLM Slot Routing Matrix & Standalone Share Copy Provider Fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_slot_provider_matrix_and_standalone_share_copy_uses_chat_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=[
            "gemini/gemini-4-hydrogen",
            "gemini/gemini-4-default",
            "custom-copy-model",
            "cheap-vision-model",
            "cheap-task-judge",
        ],
        llm_replies=[
            "刚刷到一个超好看的手作视频，快来看看！",
            "这条模型教程太有意思了，发你一起看！",
        ],
    )
    bridge, _app, ctrl = _build_full_companion_fixture(
        monkeypatch,
        ctx=ctx,
        vision_provider_id="cheap-vision-model",
        standalone_umos=["default:FriendMessage:14000049"],
    )

    # Slot routing matrix
    assert await bridge.resolve_slot_provider_id_async("", default_policy="disabled") == ("", "disabled")
    assert await bridge.resolve_slot_provider_id_async(
        "", umo="default:FriendMessage:14000049", default_policy="conversation"
    ) == ("gemini/gemini-4-hydrogen", "astrbot_umo_chat_provider")
    assert ctrl.judge_route_calls == 0

    assert await bridge.resolve_slot_provider_id_async(
        CHAT_MODEL_SENTINEL, umo="default:FriendMessage:14000049", default_policy="disabled"
    ) == ("gemini/gemini-4-hydrogen", "astrbot_umo_chat_provider")

    assert await bridge.resolve_slot_provider_id_async(
        "custom-copy-model", default_policy="disabled"
    ) == ("custom-copy-model", "explicit_slot_provider")

    # Missing explicit provider -> fail-open per policy
    assert await bridge.resolve_slot_provider_id_async(
        "deleted-model-id", default_policy="disabled"
    ) == ("", "slot_provider_missing")
    assert await bridge.resolve_slot_provider_id_async(
        "deleted-model-id", umo="default:FriendMessage:14000049", default_policy="conversation"
    ) == ("gemini/gemini-4-hydrogen", "astrbot_umo_chat_provider")

    # Judge policy intentionally routes through proactive.judge
    pid_j, src_j = await bridge.resolve_slot_provider_id_async("", default_policy="judge")
    assert pid_j == "cheap-task-judge"
    assert src_j == "judge_default"

    # Standalone Path 1B share copy MUST use AstrBot chat model (NOT vision_provider_id!)
    monkeypatch.setattr(bridge, "discover_api", lambda: (None, "none", ""))
    digest = VideoDigest(
        platform="bilibili",
        media_id="BV1Q541167Qg",
        media_type="video",
        author_name="手作菌",
        title_or_desc="超细腻微缩书房教程",
        summary="一步步做出温暖微缩书房模型。",
        mode_used="keyframes",
        confidence="high",
    )
    out1 = await bridge.submit_proactive_share(digest, share_copy_provider_id="")
    assert out1.accepted is True
    assert ctx.llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-hydrogen"

    out2 = await bridge.submit_proactive_share(digest, share_copy_provider_id="custom-copy-model")
    assert out2.accepted is True
    assert ctx.llm_calls[1]["chat_provider_id"] == "custom-copy-model"


# ---------------------------------------------------------------------------
# 9. Reactive WatchService Threads Persona Taste Profile & Taste Provider Slot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reactive_watch_media_threads_persona_taste_and_slot_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _FakeAstrBotContext(
        umo_chat_providers={"default:FriendMessage:14000049": "gemini/gemini-4-hydrogen"},
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-hydrogen", "gemini/gemini-4-default"],
    )
    bridge, _app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    recorded_calls: list[dict[str, Any]] = []

    class _FakeUnderstandEngine:
        async def understand(
            self,
            media: VideoMedia,
            *,
            transport: Any = None,
            local_video_path: Path | None = None,
            local_image_paths: list[Path] | None = None,
            analysis_depth: Any = None,
            persona_taste_profile: str = "",
            taste_provider_id: str = "",
            umo: str = "",
        ) -> VideoDigest:
            recorded_calls.append(
                {
                    "persona_taste_profile": persona_taste_profile,
                    "taste_provider_id": taste_provider_id,
                    "umo": umo,
                }
            )
            return VideoDigest(
                platform=media.platform,
                media_id=media.media_id,
                media_type=media.media_type,
                author_name=media.author.nickname,
                title_or_desc=media.title,
                summary="精彩手作图文。",
                self_score=8.6,
                persona_affinity="love",
                taste_reason="超戳角色手作兴趣",
                mode_used="note_images",
                confidence="high",
            )

    class _DummyTransport:
        async def download_note_images(self, media: Any, out_dir: Path, max_images: int = 6) -> list[Path]:
            return []

    store = WatchStore(tmp_path / "watch.db")
    await store.initialize()
    try:
        service = VideoWatchService(
            context=ctx,
            http_transport=_DummyTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(taste_provider_id="__chat__"),
            reactive_config=ReactiveConfig(cache_ttl_hours=0, inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
            bridge=bridge,
        )
        media = VideoMedia(
            platform="douyin",
            media_id="7412345678901234567",
            media_type="note",
            title="粘土微缩场景图文",
            author=VideoAuthor(uid="u-1", nickname="手作达人"),
            stats=VideoStats(),
        )
        res = await service.watch_media(
            media,
            source_channel="reactive",
            collect_thumbs=False,
            umo="default:FriendMessage:14000049",
        )
        assert res.digest.persona_affinity == "love"
        assert len(recorded_calls) == 1
        assert "Cosplay" in recorded_calls[0]["persona_taste_profile"]
        assert recorded_calls[0]["taste_provider_id"] == "gemini/gemini-4-hydrogen"
        assert recorded_calls[0]["umo"] == "default:FriendMessage:14000049"

        # When taste_provider_id == "", Pass 2 stays disabled while Pass 1 still gets persona_taste_profile
        service.watch_config.taste_provider_id = ""
        await service.watch_media(media, force_refresh=True, collect_thumbs=False)
        assert len(recorded_calls) == 2
        assert "Cosplay" in recorded_calls[1]["persona_taste_profile"]
        assert recorded_calls[1]["taste_provider_id"] == ""
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 10 & 11. Proactive Persona-First Share Gate, Taste Labels & Opt-In LLM Rerank
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proactive_persona_first_share_gate_and_taste_prompt_prefixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify _format_taste_summary_for_prompt affinity prefixes
    formatted = ProactiveBrowseOrchestrator._format_taste_summary_for_prompt(
        {
            "summary_text": "近7天看过3条",
            "recent_items": [
                {"persona_affinity": "love", "taste_reason": "手工细节绝了"},
                {"persona_affinity": "like", "taste_reason": "配乐很舒服"},
                {"persona_affinity": "dislike", "taste_reason": "硬广节奏太水"},
            ],
        }
    )
    assert "[超爱]手工细节绝了" in formatted
    assert "[喜欢]配乐很舒服" in formatted
    assert "[不感冒]硬广节奏太水" in formatted

    async def _run_case(
        case_name: str,
        *,
        bvid: str,
        self_score: float,
        persona_affinity: str,
    ) -> tuple[dict[str, Any], int, WatchStore]:
        store = WatchStore(tmp_path / f"{case_name}.db")
        await store.initialize()

        digest = VideoDigest(
            platform="bilibili",
            media_id=bvid,
            media_type="video",
            author_name="测试UP",
            up_mid="200002",
            title_or_desc=f"测试视频-{case_name}",
            summary="测试视频内容摘要。",
            self_score=self_score,
            persona_affinity=persona_affinity,  # type: ignore[arg-type]
            taste_reason=f"原因-{case_name}",
            tname="生活",
            mode_used="keyframes",
            confidence="high",
        )
        media = VideoMedia(
            platform="bilibili",
            media_id=bvid,
            media_type="video",
            title=digest.title_or_desc,
            author=VideoAuthor(uid="200002", nickname="测试UP"),
            stats=VideoStats(play_count=50_000, digg_count=3_000),
            duration_ms=65_000,
            tname="生活",
        )
        cand = BrowseCandidate(
            platform="bilibili",
            media_id=bvid,
            media_type="video",
            title=digest.title_or_desc,
            author_name="测试UP",
            up_mid="200002",
            duration_s=65.0,
            tname="生活",
            stats=VideoStats(play_count=50_000, digg_count=3_000),
            source_channel="bili_rcmd",
        )

        class _FakeWatchSvc:
            context = None

            async def watch_media(self, m: Any, **kwargs: Any) -> WatchResult:
                return WatchResult(digest=digest, media=media)

        class _FakeBiliClient:
            async def fetch_recommend_feed(self, **kwargs: Any) -> list[VideoMedia]:
                return [media]

        shared_calls: list[Any] = []

        class _FakeBridge:
            context = None

            async def build_persona_taste_profile_async(self, **kwargs: Any) -> dict[str, str]:
                return {"profile_text": "角色：小桃；爱看手作", "persona_name": "小桃", "source": "test"}

            async def submit_proactive_share(self, d: Any, **kwargs: Any) -> ShareOutcome:
                shared_calls.append((d, kwargs))
                return ShareOutcome(
                    accepted=True,
                    channel="private_companion",
                    reason="ok",
                    delivered_count=1,
                )

            async def record_watch_experience_to_companion(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                return {"ok": True}

            def resolve_qq_target_umos(self) -> list[str]:
                return []

            def status(self) -> dict[str, Any]:
                return {"loaded": True}

        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=_FakeWatchSvc(),  # type: ignore[arg-type]
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                auto_browse_enabled=True,
                browse_sources=["bili_rcmd"],
                share_min_score=7.0,
                max_shares_per_session=1,
                daily_share_limit=5,
                daily_watch_limit=20,
                allow_silent_browse=True,
                dry_run=False,
            ),
            bili_http_client=_FakeBiliClient(),  # type: ignore[arg-type]
        )
        monkeypatch.setattr(orch, "_discover_candidates", lambda **kw: asyncio.sleep(0, result=([cand], [], [])))
        monkeypatch.setattr(
            orch,
            "_watch_candidate",
            lambda c, **kw: asyncio.sleep(0, result=WatchResult(digest=digest, media=media)),
        )
        run_res = await orch.run_once()
        return run_res.to_dict(), len(shared_calls), store

    # Case 1: persona_affinity="dislike" BLOCKS share even when self_score=7.8 > 7.0!
    r_dislike, s_dislike, st_dislike = await _run_case(
        "dislike", bvid="BV1xx411c7mD", self_score=7.8, persona_affinity="dislike"
    )
    try:
        assert s_dislike == 0
        assert r_dislike["session_items"][0]["action"] == "watched_silent_persona_mismatch"
        taste_sum = await st_dislike.get_recent_taste_summary(days=7)
        assert taste_sum["affinity_counts"]["dislike"] == 1
    finally:
        await st_dislike.close()

    # Case 2: persona_affinity="love" RESCUES niche video with self_score=6.3 (< 7.0, >= 6.0)!
    r_love, s_love, st_love = await _run_case(
        "love_rescue", bvid="BV17x411w7KC", self_score=6.3, persona_affinity="love"
    )
    try:
        assert s_love == 1
        assert r_love["shared_count"] == 1
        taste_sum = await st_love.get_recent_taste_summary(days=7)
        assert taste_sum["affinity_counts"]["love"] == 1
    finally:
        await st_love.close()

    # Case 3: persona_affinity="love" still respects floor max(5.5, 7.0-1.0)=6.0 -> 5.2 stays silent
    r_love_low, s_love_low, st_love_low = await _run_case(
        "love_low", bvid="BV1GJ411x7h7", self_score=5.2, persona_affinity="love"
    )
    try:
        assert s_love_low == 0
        assert r_love_low["session_items"][0]["action"] == "watched_silent_low_score"
    finally:
        await st_love_low.close()

    # Case 4: standalone persona_affinity="" + self_score=6.3 stays standard watched_silent_low_score
    r_std, s_std, st_std = await _run_case(
        "standalone", bvid="BV1Q541167Qg", self_score=6.3, persona_affinity=""
    )
    try:
        assert s_std == 0
        assert r_std["session_items"][0]["action"] == "watched_silent_low_score"
    finally:
        await st_std.close()


@pytest.mark.asyncio
async def test_proactive_llm_rerank_candidates_opt_in_and_fail_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c0 = BrowseCandidate(platform="bilibili", media_id="BV1xx411c7mD", title="热门带货测评", author_name="UP0", duration_s=60, tname="生活")
    c1 = BrowseCandidate(platform="bilibili", media_id="BV17x411w7KC", title="普通日常vlog", author_name="UP1", duration_s=90, tname="生活")
    c2 = BrowseCandidate(platform="bilibili", media_id="BV1GJ411x7h7", title="超精致粘土手作小猫教程", author_name="UP2", duration_s=75, tname="手工")
    triaged = [(9.0, "high", c0), (8.0, "mid", c1), (7.0, "low", c2)]

    ctx = _FakeAstrBotContext(
        default_chat_provider="gemini/gemini-4-default",
        providers=["gemini/gemini-4-default"],
        llm_replies=[
            '{"picked_indices": [2, 0], "reason": "手作教程最符合小桃的兴趣"}',
            "NOT_VALID_JSON_AT_ALL",
        ],
    )
    bridge, _app, _ctrl = _build_full_companion_fixture(monkeypatch, ctx=ctx)

    store = WatchStore(tmp_path / "rerank.db")
    await store.initialize()
    try:
        # 1. Opt-in disabled (pick_provider_id == "") -> 0 LLM calls, preserves rule order
        orch_off = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=types.SimpleNamespace(context=ctx),  # type: ignore[arg-type]
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(pick_provider_id=""),
        )
        notes_off: list[str] = []
        res_off = await orch_off._llm_rerank_candidates(
            list(triaged),
            persona_taste_profile="喜欢手作",
            taste_summary="偏爱手工",
            max_pick=2,
            notes=notes_off,
        )
        assert [c.media_id for _, _, c in res_off] == ["BV1xx411c7mD", "BV17x411w7KC", "BV1GJ411x7h7"]
        assert len(ctx.llm_calls) == 0

        # 2. Enabled ("__chat__") -> reorders picked indices [2, 0] to front + wraps untrusted_candidates
        orch_on = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=types.SimpleNamespace(context=ctx),  # type: ignore[arg-type]
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(pick_provider_id="__chat__"),
        )
        notes_on: list[str] = []
        res_on = await orch_on._llm_rerank_candidates(
            list(triaged),
            persona_taste_profile="喜欢手作",
            taste_summary="偏爱手工",
            max_pick=2,
            notes=notes_on,
        )
        assert [c.media_id for _, _, c in res_on] == ["BV1GJ411x7h7", "BV1xx411c7mD", "BV17x411w7KC"]
        assert len(ctx.llm_calls) == 1
        assert ctx.llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-default"
        assert "<untrusted_candidates>" in ctx.llm_calls[0]["prompt"]
        assert any("人格挑片重排已生效" in n for n in notes_on)

        # 3. Fail-open on malformed JSON -> keeps rule order without raising
        notes_bad: list[str] = []
        res_bad = await orch_on._llm_rerank_candidates(
            list(triaged),
            persona_taste_profile="喜欢手作",
            taste_summary="",
            max_pick=2,
            notes=notes_bad,
        )
        assert [c.media_id for _, _, c in res_bad] == ["BV1xx411c7mD", "BV17x411w7KC", "BV1GJ411x7h7"]

        # 4. Fail-open on LLM exception -> keeps rule order without raising
        ctx._llm_error = RuntimeError("upstream_timeout")
        res_err = await orch_on._llm_rerank_candidates(
            list(triaged),
            persona_taste_profile="喜欢手作",
            taste_summary="",
            max_pick=2,
            notes=[],
        )
        assert [c.media_id for _, _, c in res_err] == ["BV1xx411c7mD", "BV17x411w7KC", "BV1GJ411x7h7"]
    finally:
        await store.close()
