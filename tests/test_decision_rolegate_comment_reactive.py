"""Tests for Stage 2B decision-model integration across role_gate, comment_gate, memory_recall, and digest_refresh."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import types
from typing import Any

import pytest

from tests.test_decision_client_and_api import (
    _FakeDecisionProvider,
    _HostBooleanAns,
    _HostChoiceAns,
    _fake_runtime_types,
)
from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
    DouyinCommentInteractor,
    DouyinWhitelistBinding,
    WhitelistBinding,
)
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
    _RECENT_BROWSE_MARKER,
)
from video_watch.companion.role_gate import (
    RoleBrowseGate,
    RoleContextSnapshot,
    RoleGateConfig,
)
from video_watch.decision_client import AstrBotDecisionClient
from video_watch.models import VideoDigest, WatchConfig
from video_watch.providers.bilibili.comment_client import CommentInboxItem
from video_watch.providers.douyin.comment_client import DouyinCommentInboxItem
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_decision_client(
    provider: _FakeDecisionProvider | None,
    *,
    configured_provider_id: str = "",
    enabled_scenes: tuple[str, ...] | None = None,
) -> AstrBotDecisionClient:
    pm = types.SimpleNamespace(
        decision_provider_insts=[provider] if provider is not None else [],
        curr_decision_provider_inst=provider,
        curr_decision_provider_id=provider.id if provider is not None else "",
        inst_map={provider.id: provider} if provider is not None else {},
    )
    ctx = types.SimpleNamespace(provider_manager=pm, decision=types.SimpleNamespace())
    cfg: dict[str, Any] = {"decision": {"provider_id": configured_provider_id}}
    if enabled_scenes is not None:
        cfg["decision"]["enabled_scenes"] = list(enabled_scenes)
    return AstrBotDecisionClient(ctx, cfg, runtime_types=_fake_runtime_types())


def _sample_snapshot(
    *,
    sleeping: bool = False,
    foreground_busy: bool = False,
    share_available: bool = True,
    quiet_hours: bool = False,
    owner_hints: list[str] | None = None,
) -> RoleContextSnapshot:
    chat_ctx: dict[str, Any] = {
        "foreground_busy": foreground_busy,
        "quiet_hours_active": quiet_hours,
        "proactive_denied": False,
        "proactive_policy_reason": "",
        "share_channel_available": share_available,
        "unanswered_paused": False,
        "minutes_since_last_user_msg": 25,
    }
    if owner_hints:
        chat_ctx["owner_hints"] = list(owner_hints)
    return RoleContextSnapshot(
        companion_connected=True,
        companion_version="7.5.2",
        target_user_id_redacted="u***1",
        target_user_id="10001",
        captured_at_iso="2026-12-17T08:00:00+00:00",
        local_time={"iso": "2026-12-17T16:00:00+08:00", "period": "afternoon", "weekday": "Thursday"},
        role_profile={"name": "小雪", "interests": "猫猫, 烘焙"},
        role_state={"state": "active", "energy": 80, "mood": "轻松", "revision": 7},
        sleep_execution={"state": "sleeping", "planned_wake_at": "2026-12-17T23:00:00+00:00"}
        if sleeping
        else {"state": "awake"},
        chat_context=chat_ctx,
    )


class _StubBridge:
    def __init__(self, snapshot: RoleContextSnapshot, *, judge_pid: str = "chat-judge-1") -> None:
        self.snapshot = snapshot
        self.judge_pid = judge_pid
        self.context = None
        self.recorded_watches: list[tuple[Any, dict[str, Any]]] = []

    def discover_api(self) -> tuple[Any, str, str]:
        return object(), "stub", "7.5.2"

    async def collect_role_context_snapshot(self, **_kwargs: Any) -> RoleContextSnapshot:
        return self.snapshot

    async def resolve_judge_provider_id_async(self, **_kwargs: Any) -> str:
        return self.judge_pid

    def resolve_judge_provider_id(self, **_kwargs: Any) -> str:
        return self.judge_pid

    async def resolve_slot_provider_id_async(self, *_args: Any, **_kwargs: Any) -> tuple[str, str]:
        return "conv-llm-1", "astrbot_conversation"

    async def resolve_persona_prompt_for_umo_async(self, **_kwargs: Any) -> tuple[str, str]:
        return "你是一个温柔又爱玩梗的二次元女生。", "小雪"

    async def record_watch_to_companion(self, digest: Any, **kwargs: Any) -> dict[str, Any]:
        self.recorded_watches.append((digest, dict(kwargs)))
        return {"ok": True, "w2_pushed": True}

    def resolve_primary_user_id(self) -> str:
        return "10001"

    def collect_companion_user_identity(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "user_id": "10001",
            "umo": "aiocqhttp:FriendMessage:10001",
            "call_name": "阿明",
            "role_name": "小雪",
            "mood": "开心",
        }


class _StubLlmContext:
    def __init__(self, reply_text: str = "") -> None:
        self.reply_text = reply_text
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
        return types.SimpleNamespace(completion_text=self.reply_text)


# ---------------------------------------------------------------------------
# 1. Scene: role_gate (Browse + Comment Dual Gates)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_gate_tier0_still_blocks_before_decision_client() -> None:
    provider = _FakeDecisionProvider("gemini-dec-1", handler=lambda q, s, r: {})
    dc = _make_decision_client(provider)
    llm_ctx = _StubLlmContext('{"allow_browse": true, "allow_share": true}')

    # Sleeping -> Tier 0 blocks with 0 decision calls and 0 LLM calls
    gate_sleep = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot(sleeping=True)),  # type: ignore[arg-type]
        context=llm_ctx,
        config=RoleGateConfig(),
    )
    gate_sleep.decision_client = dc
    d_sleep = await gate_sleep.evaluate()
    assert d_sleep.tier == "tier0"
    assert d_sleep.allow_browse is False
    assert len(provider.calls) == 0
    assert len(llm_ctx.calls) == 0

    c_sleep = await gate_sleep.evaluate_comment_interaction(pending_count=2)
    assert c_sleep.tier == "tier0"
    assert c_sleep.allow_reply is False
    assert len(provider.calls) == 0

    # Foreground busy -> Tier 0 defers with 0 decision calls
    gate_busy = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot(foreground_busy=True)),  # type: ignore[arg-type]
        context=llm_ctx,
        config=RoleGateConfig(),
    )
    gate_busy.decision_client = dc
    d_busy = await gate_busy.evaluate()
    assert d_busy.tier == "tier0"
    assert d_busy.allow_browse is False
    assert len(provider.calls) == 0


@pytest.mark.asyncio
async def test_role_gate_browse_decision_happy_path_clamping_topic_and_cache() -> None:
    def _handler(questions: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        # Resolve dynamically sanitized safe key for "猫猫" inside mood_topic_pick
        topic_q = questions["mood_topic_pick"]
        cat_key = next(k for k, v in topic_q.criteria.items() if "猫猫" in v)
        return {
            "allow_browse": _HostBooleanAns(probability=0.88),
            "allow_share": _HostBooleanAns(probability=0.76),
            "share_count_hint": _HostChoiceAns(
                choice="3", probability=0.72, probabilities={"0": 0.03, "1": 0.1, "2": 0.15, "3": 0.72}
            ),
            "recheck_bucket": _HostChoiceAns(
                choice="60", probability=0.65, probabilities={"60": 0.65, "90": 0.35}
            ),
            "platform_preference": _HostChoiceAns(
                choice="bilibili", probability=0.81, probabilities={"any": 0.1, "bilibili": 0.81, "douyin": 0.09}
            ),
            "mood_topic_pick": _HostChoiceAns(
                choice=cat_key, probability=0.77, probabilities={cat_key: 0.77, "auto_feed": 0.23}
            ),
        }

    provider = _FakeDecisionProvider("gemini-dec-1", handler=_handler)
    dc = _make_decision_client(provider)
    llm_ctx = _StubLlmContext()
    now_clock = [1000.0]

    gate = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot()),  # type: ignore[arg-type]
        context=llm_ctx,
        config=RoleGateConfig(
            configured_interests=["游戏", "猫猫"],
            available_platforms=["douyin", "bilibili"],
            cache_ttl_minutes=45,
        ),
        clock=lambda: now_clock[0],
    )
    gate.decision_client = dc

    d1 = await gate.evaluate(share_quota_remaining=2, taste_summary="最近爱看萌宠")
    assert d1.tier == "tier1_decision"
    assert d1.provider_used == "gemini-dec-1"
    assert d1.allow_browse is True
    assert d1.allow_share is True
    # Clamped by share_quota_remaining=2 (model suggested 3)
    assert d1.share_count_hint == 2
    assert d1.suggested_recheck_minutes == 60
    assert d1.platform_preference == "bilibili"
    assert d1.mood_keywords == ["猫猫"]
    assert "0.88" in d1.reason and "0.76" in d1.reason
    assert len(provider.calls) == 1
    assert len(llm_ctx.calls) == 0

    # Second call within TTL hits fingerprint cache (0 extra decision calls)
    now_clock[0] += 300.0
    d2 = await gate.evaluate(share_quota_remaining=2)
    assert d2.tier == "cache"
    assert d2.cached is True
    assert d2.mood_keywords == ["猫猫"]
    assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_role_gate_browse_decision_clamps_silent_and_share_lockout() -> None:
    def _handler(_q: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "allow_browse": _HostBooleanAns(probability=0.84),
            "allow_share": _HostBooleanAns(probability=0.90),
            "share_count_hint": _HostChoiceAns(choice="2", probability=0.8, probabilities={"1": 0.2, "2": 0.8}),
            "recheck_bucket": _HostChoiceAns(choice="90", probability=0.7, probabilities={"60": 0.3, "90": 0.7}),
            "platform_preference": _HostChoiceAns(choice="any", probability=0.9, probabilities={"any": 0.9, "douyin": 0.1}),
        }

    provider = _FakeDecisionProvider("gemini-dec-1", handler=_handler)
    dc = _make_decision_client(provider)

    # Share channel unavailable + silent browse permitted -> allow_browse=True, allow_share=False, hint=0
    gate_silent = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot(share_available=False)),  # type: ignore[arg-type]
        context=_StubLlmContext(),
        config=RoleGateConfig(allow_silent_browse=True, browse_only_when_shareable=False),
    )
    gate_silent.decision_client = dc
    dec_silent = await gate_silent.evaluate(force_fresh=True)
    assert dec_silent.tier == "tier1_decision"
    assert dec_silent.allow_browse is True
    assert dec_silent.allow_share is False
    assert dec_silent.share_count_hint == 0

    # browse_only_when_shareable=True + allow_share low (0.20) -> both False
    provider_low_share = _FakeDecisionProvider(
        "gemini-dec-1",
        handler=lambda _q, _s, _r: {
            "allow_browse": _HostBooleanAns(probability=0.80),
            "allow_share": _HostBooleanAns(probability=0.20),
        },
    )
    gate_strict = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot(share_available=True)),  # type: ignore[arg-type]
        context=_StubLlmContext(),
        config=RoleGateConfig(allow_silent_browse=True, browse_only_when_shareable=True),
    )
    gate_strict.decision_client = _make_decision_client(provider_low_share)
    dec_strict = await gate_strict.evaluate(force_fresh=True)
    assert dec_strict.tier == "tier1_decision"
    assert dec_strict.allow_share is False
    assert dec_strict.allow_browse is False


@pytest.mark.asyncio
async def test_role_gate_browse_and_comment_decision_fallback_to_llm_on_error_or_off() -> None:
    def _boom(_q: Any, _s: Any, _r: Any) -> Any:
        raise RuntimeError("upstream 503")

    provider_err = _FakeDecisionProvider("gemini-dec-1", handler=_boom)
    llm_browse = _StubLlmContext(
        json.dumps(
            {
                "allow_browse": True,
                "allow_share": False,
                "share_count_hint": 0,
                "reason": "回退轻量生成裁判",
                "suggested_recheck_minutes": 45,
                "mood_keywords": ["手作"],
                "platform_preference": "any",
            },
            ensure_ascii=False,
        )
    )
    gate = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot()),  # type: ignore[arg-type]
        context=llm_browse,
        config=RoleGateConfig(cache_ttl_minutes=0),
    )
    gate.decision_client = _make_decision_client(provider_err)

    dec_fb = await gate.evaluate(force_fresh=True)
    assert dec_fb.tier == "tier1_llm"
    assert dec_fb.reason == "回退轻量生成裁判"
    assert len(llm_browse.calls) == 1

    # Explicitly disabled scene -> skips decision provider completely and goes straight to LLM
    provider_unused = _FakeDecisionProvider("gemini-dec-2", handler=lambda _q, _s, _r: {})
    gate.decision_client = _make_decision_client(
        provider_unused,
        enabled_scenes=("comment_gate",),
    )
    dec_off = await gate.evaluate(force_fresh=True)
    assert dec_off.tier == "tier1_llm"
    assert len(provider_unused.calls) == 0


@pytest.mark.asyncio
async def test_role_gate_comment_interaction_decision_happy_path_and_block() -> None:
    def _allow_handler(_q: Any, _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "allow_reply": _HostBooleanAns(probability=0.91),
            "max_replies_this_round": _HostChoiceAns(choice="2", probability=0.75, probabilities={"1": 0.25, "2": 0.75}),
            "recheck_bucket": _HostChoiceAns(choice="30", probability=0.8, probabilities={"30": 0.8, "60": 0.2}),
            "tone_bucket": _HostChoiceAns(choice="playful", probability=0.82, probabilities={"playful": 0.82, "relaxed": 0.18}),
        }

    provider = _FakeDecisionProvider("gemini-dec-1", handler=_allow_handler)
    llm_ctx = _StubLlmContext()
    gate = RoleBrowseGate(
        bridge=_StubBridge(_sample_snapshot()),  # type: ignore[arg-type]
        context=llm_ctx,
        config=RoleGateConfig(cache_ttl_minutes=30),
    )
    gate.decision_client = _make_decision_client(provider)

    dec = await gate.evaluate_comment_interaction(pending_count=3, pending_preview="@阿明: 哈哈")
    assert dec.tier == "tier1_decision"
    assert dec.allow_reply is True
    assert dec.max_replies_this_round == 2
    assert dec.suggested_recheck_minutes == 30
    assert "俏皮" in dec.tone_hint
    assert len(llm_ctx.calls) == 0
    assert len(provider.calls) == 1

    # Cached hit
    dec_cached = await gate.evaluate_comment_interaction(pending_count=3)
    assert dec_cached.tier == "cache"
    assert len(provider.calls) == 1

    # Deny verdict forces max_replies_this_round = 0
    provider_deny = _FakeDecisionProvider(
        "gemini-dec-1",
        handler=lambda _q, _s, _r: {
            "allow_reply": _HostBooleanAns(probability=0.18),
            "max_replies_this_round": _HostChoiceAns(choice="2", probability=0.6, probabilities={"0": 0.4, "2": 0.6}),
            "recheck_bucket": _HostChoiceAns(choice="120", probability=0.7, probabilities={"60": 0.3, "120": 0.7}),
        },
    )
    gate.decision_client = _make_decision_client(provider_deny)
    dec_deny = await gate.evaluate_comment_interaction(pending_count=1, force_fresh=True)
    assert dec_deny.tier == "tier1_decision"
    assert dec_deny.allow_reply is False
    assert dec_deny.max_replies_this_round == 0
    assert dec_deny.suggested_recheck_minutes == 120


# ---------------------------------------------------------------------------
# 2. Scene: comment_gate (Bilibili + Douyin Pre-Triage)
# ---------------------------------------------------------------------------


class _FakeBiliCommentClient:
    def __init__(self, items: list[CommentInboxItem]) -> None:
        self._items = items
        self.auth = types.SimpleNamespace(self_mid=999999, is_logged_in=lambda: True)
        self.posted: list[tuple[CommentInboxItem, str]] = []

    def is_logged_in(self) -> bool:
        return True

    async def fetch_at_feed(self, **_kwargs: Any) -> list[CommentInboxItem]:
        return [it for it in self._items if it.feed_kind == "at"]

    async def fetch_reply_feed(self, **_kwargs: Any) -> list[CommentInboxItem]:
        return [it for it in self._items if it.feed_kind == "reply"]

    async def post_comment_reply(self, item: CommentInboxItem, text: str) -> dict[str, Any]:
        self.posted.append((item, text))
        return {"ok": True, "rpid": 888001}

    def status(self) -> dict[str, Any]:
        return {"logged_in": True}


class _FakeWatchService:
    def __init__(self, digest: VideoDigest) -> None:
        self.digest = digest
        self.watch_calls: list[str] = []

    async def watch_ref(self, target: str, **_kwargs: Any) -> WatchResult:
        self.watch_calls.append(target)
        return WatchResult(digest=self.digest, media=None, thumb_paths=[], from_cache=False)


class _FakeDouyinCommentClient:
    def __init__(self, items: list[DouyinCommentInboxItem]) -> None:
        self._items = items
        self.posted: list[tuple[DouyinCommentInboxItem, str]] = []

    async def fetch_notice_feed(self, **_kwargs: Any) -> list[DouyinCommentInboxItem]:
        return list(self._items)

    async def post_comment_reply(self, item: DouyinCommentInboxItem, text: str) -> dict[str, Any]:
        self.posted.append((item, text))
        return {"ok": True, "cid": "dy_post_1"}

    def status(self) -> dict[str, Any]:
        return {"logged_in": True}


@pytest.mark.asyncio
async def test_bili_comment_gate_skips_stranger_spam_and_low_value_before_watch_and_llm(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "bili_spam.db")
    await store.initialize()
    try:
        items = [
            CommentInboxItem(
                feed_kind="at",
                oid=101,
                bvid="BV1xx411c7mD",
                rpid=5001,
                reply_type=1,
                root_id=5001,
                parent_id=5001,
                business_id=1,
                sender_mid="222222",
                sender_name="路人甲",
                content="主页有惊喜资源快来看看呀",
                title="美食分享",
                event_time=int(datetime.now(timezone.utc).timestamp()),
            ),
            CommentInboxItem(
                feed_kind="at",
                oid=102,
                bvid="BV1yy411c7mD",
                rpid=5002,
                reply_type=1,
                root_id=5002,
                parent_id=5002,
                business_id=1,
                sender_mid="333333",
                sender_name="路人乙",
                content="打卡路过",
                title="日常vlog",
                event_time=int(datetime.now(timezone.utc).timestamp()) - 5,
            ),
        ]
        client = _FakeBiliCommentClient(items)
        digest = VideoDigest(platform="bilibili", media_id="BV1xx411c7mD", title_or_desc="美食分享", summary="做饭")
        watcher = _FakeWatchService(digest)
        bridge = _StubBridge(_sample_snapshot())
        llm_ctx = _StubLlmContext('{"decision":"reply","text":"收到啦","reason":"ok"}')
        web_calls: list[str] = []

        def _handler(_q: Any, state: Any, _r: Any) -> dict[str, Any]:
            if "资源" in str(state.get("incoming_comment") or ""):
                return {
                    "should_reply": _HostBooleanAns(probability=0.10),
                    "comment_intent": _HostChoiceAns(
                        choice="spam_or_ad",
                        probability=0.92,
                        probabilities={"spam_or_ad": 0.92, "friendly_chat": 0.08},
                    ),
                }
            return {
                "should_reply": _HostBooleanAns(probability=0.40),  # below stranger 0.58!
                "comment_intent": _HostChoiceAns(
                    choice="friendly_chat",
                    probability=0.70,
                    probabilities={"friendly_chat": 0.70, "spam_or_ad": 0.30},
                ),
            }

        provider = _FakeDecisionProvider("gemini-dec-1", handler=_handler)
        cfg = CommentInteractConfig(
            enabled=True,
            reply_scope="all",
            watch_video_before_reply=True,
            web_search_enabled=True,
            min_reply_interval_s=0,
        )
        role_gate = RoleBrowseGate(bridge, context=llm_ctx, config=RoleGateConfig(gate_mode="off"))  # type: ignore[arg-type]
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=watcher,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=role_gate,
            store=store,
            config=cfg,
            context=llm_ctx,
            web_search_fn=lambda q: (web_calls.append(q) or "result"),
        )
        interactor.decision_client = _make_decision_client(provider)

        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["skipped_count"] == 2
        assert res["replied_count"] == 0
        assert len(watcher.watch_calls) == 0
        assert len(web_calls) == 0
        assert len(llm_ctx.calls) == 0
        assert len(client.posted) == 0
        assert all(it["provider_source"] == "decision_gate" for it in res["items"])
        assert await store.is_comment_handled(5001) is True
        assert await store.is_comment_handled(5002) is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bili_comment_gate_owner_low_threshold_skips_watch_and_overrides_web_search(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "bili_owner.db")
    await store.initialize()
    try:
        item = CommentInboxItem(
            feed_kind="at",
            oid=201,
            bvid="BV1ab411c7mD",
            rpid=6001,
            reply_type=1,
            root_id=6001,
            parent_id=6001,
            business_id=1,
            sender_mid="123456",
            sender_name="阿明",
            # Contains '？' with >=6 chars -> legacy `_needs_web_search` would trigger Bing search!
            content="早安呀小雪，今天心情怎么样？",
            title="晨间咖啡vlog",
            event_time=int(datetime.now(timezone.utc).timestamp()),
        )
        client = _FakeBiliCommentClient([item])
        digest = VideoDigest(platform="bilibili", media_id="BV1ab411c7mD", title_or_desc="晨间咖啡", summary="泡咖啡")
        watcher = _FakeWatchService(digest)
        bridge = _StubBridge(_sample_snapshot())
        llm_ctx = _StubLlmContext('{"decision":"reply","text":"早安呀阿明，今天超精神！","reason":"问候"}')
        web_calls: list[str] = []

        def _handler(questions: dict[str, Any], state: Any, _r: Any) -> dict[str, Any]:
            assert "needs_full_video_watch" in questions
            assert "needs_web_search" in questions
            assert state["is_trusted_sender"] is True
            return {
                # 0.32 passes owner low threshold (>=0.25) even though < stranger 0.58!
                "should_reply": _HostBooleanAns(probability=0.32),
                "needs_full_video_watch": _HostBooleanAns(probability=0.12),  # <= 0.35 -> bypass 60s watch!
                "needs_web_search": _HostBooleanAns(probability=0.08),  # < 0.55 -> bypass false Bing search!
                "comment_intent": _HostChoiceAns(
                    choice="friendly_chat",
                    probability=0.95,
                    probabilities={"friendly_chat": 0.95, "factual_question": 0.05},
                ),
            }

        provider = _FakeDecisionProvider("gemini-dec-1", handler=_handler)
        cfg = CommentInteractConfig(
            enabled=True,
            reply_scope="whitelist",
            owner_mid="123456",
            whitelist_bindings=[
                WhitelistBinding(bili_mid="123456", companion_user_id="10001", user_label="阿明")
            ],
            watch_video_before_reply=True,
            web_search_enabled=True,
            min_reply_interval_s=0,
        )
        role_gate = RoleBrowseGate(bridge, context=llm_ctx, config=RoleGateConfig(gate_mode="off"))  # type: ignore[arg-type]
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=watcher,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=role_gate,
            store=store,
            config=cfg,
            context=llm_ctx,
            web_search_fn=lambda q: (web_calls.append(q) or "- 搜索结果"),
        )
        interactor.decision_client = _make_decision_client(provider)

        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["replied_count"] == 1
        assert len(watcher.watch_calls) == 0
        assert len(web_calls) == 0
        assert len(client.posted) == 1
        assert "早安" in client.posted[0][1]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bili_comment_gate_allows_watch_and_web_and_skips_companion_writeback_when_unworthy(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "bili_watch_web.db")
    await store.initialize()
    try:
        item = CommentInboxItem(
            feed_kind="at",
            oid=301,
            bvid="BV1cd411c7mD",
            rpid=7001,
            reply_type=1,
            root_id=7001,
            parent_id=7001,
            business_id=1,
            sender_mid="123456",
            sender_name="阿明",
            content="片尾彩蛋说的那个游戏发售日定了吗",
            title="游戏前瞻",
            event_time=int(datetime.now(timezone.utc).timestamp()),
        )
        client = _FakeBiliCommentClient([item])
        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1cd411c7mD",
            title_or_desc="游戏前瞻",
            summary="片尾提到新作预告",
            confidence="high",
        )
        # Simulate taste_and_gate marking this digest as not worth companion W2/W3 memory
        setattr(digest, "worth_companion_memory", False)
        watcher = _FakeWatchService(digest)
        bridge = _StubBridge(_sample_snapshot())
        llm_ctx = _StubLlmContext('{"decision":"reply","text":"看了下片尾，说是明年春天发售！","reason":"回答"}')
        web_calls: list[str] = []

        provider = _FakeDecisionProvider(
            "gemini-dec-1",
            handler=lambda _q, _s, _r: {
                "should_reply": _HostBooleanAns(probability=0.94),
                "needs_full_video_watch": _HostBooleanAns(probability=0.88),
                "needs_web_search": _HostBooleanAns(probability=0.91),
                "comment_intent": _HostChoiceAns(
                    choice="factual_question",
                    probability=0.89,
                    probabilities={"factual_question": 0.89, "video_discussion": 0.11},
                ),
            },
        )
        cfg = CommentInteractConfig(
            enabled=True,
            reply_scope="owner_only",
            owner_mid="123456",
            watch_video_before_reply=True,
            web_search_enabled=True,
            record_to_companion=True,
            min_reply_interval_s=0,
        )
        role_gate = RoleBrowseGate(bridge, context=llm_ctx, config=RoleGateConfig(gate_mode="off"))  # type: ignore[arg-type]
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=watcher,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=role_gate,
            store=store,
            config=cfg,
            context=llm_ctx,
            web_search_fn=lambda q: (web_calls.append(q) or "- 发售日为明年春季"),
        )
        interactor.decision_client = _make_decision_client(provider)

        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["replied_count"] == 1
        assert len(watcher.watch_calls) == 1
        assert len(web_calls) == 1
        # worth_companion_memory=False -> skipped W2/W3 bridge writeback!
        assert len(bridge.recorded_watches) == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bili_comment_gate_fallback_on_timeout(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "bili_timeout.db")
    await store.initialize()
    try:
        item = CommentInboxItem(
            feed_kind="at",
            oid=401,
            bvid="BV1ef411c7mD",
            rpid=8001,
            reply_type=1,
            root_id=8001,
            parent_id=8001,
            business_id=1,
            sender_mid="123456",
            sender_name="阿明",
            content="这个梗是什么来历？",
            title="科普视频",
            event_time=int(datetime.now(timezone.utc).timestamp()),
        )
        client = _FakeBiliCommentClient([item])
        digest = VideoDigest(platform="bilibili", media_id="BV1ef411c7mD", title_or_desc="科普视频", summary="内容")
        watcher = _FakeWatchService(digest)
        bridge = _StubBridge(_sample_snapshot())
        llm_ctx = _StubLlmContext('{"decision":"reply","text":"我查了下是老梗啦","reason":"回复"}')
        web_calls: list[str] = []

        def _err_handler(_q: Any, _s: Any, _r: Any) -> Any:
            raise TimeoutError("decision timeout")

        cfg = CommentInteractConfig(
            enabled=True,
            reply_scope="owner_only",
            owner_mid="123456",
            watch_video_before_reply=True,
            web_search_enabled=True,
            min_reply_interval_s=0,
        )
        role_gate = RoleBrowseGate(bridge, context=llm_ctx, config=RoleGateConfig(gate_mode="off"))  # type: ignore[arg-type]
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=watcher,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=role_gate,
            store=store,
            config=cfg,
            context=llm_ctx,
            web_search_fn=lambda q: (web_calls.append(q) or "- 梗百科"),
        )
        interactor.decision_client = _make_decision_client(
            _FakeDecisionProvider("gemini-dec-1", handler=_err_handler)
        )

        res = await interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res["replied_count"] == 1
        # Fell back cleanly to legacy watch_ref + _needs_web_search
        assert len(watcher.watch_calls) == 1
        assert len(web_calls) == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_douyin_comment_gate_skips_non_owner_troll_and_bypasses_watch_for_owner_greeting(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "dy_gate.db")
    await store.initialize()
    try:
        now_i = int(datetime.now(timezone.utc).timestamp())

        # Case A: whitelist non-owner bait_or_troll (0.88) -> skipped before 60s Douyin watch
        troll_item = DouyinCommentInboxItem(
            feed_kind="at",
            notice_id="n1",
            aweme_id="7400000000000000001",
            cid="dy_c1",
            root_cid="dy_c1",
            sender_uid="555001",
            sender_sec_uid="sec_troll",
            sender_name="杠精号",
            content="就这水平也好意思发出来笑死人了",
            aweme_title="翻唱片段",
            event_time=now_i,
        )
        dy_client = _FakeDouyinCommentClient([troll_item])
        digest = VideoDigest(platform="douyin", media_id="7400000000000000001", title_or_desc="翻唱", summary="唱歌")
        watcher = _FakeWatchService(digest)
        bridge = _StubBridge(_sample_snapshot())
        llm_ctx = _StubLlmContext('{"decision":"reply","text":"hi","reason":"ok"}')
        cfg = CommentInteractConfig(
            douyin_enabled=True,
            douyin_reply_scope="whitelist",
            douyin_owner_id="999001",
            douyin_whitelist_ids=("555001",),
            douyin_whitelist_bindings=("999001|10001|阿明",),
            douyin_min_reply_interval_s=0,
            watch_video_before_reply=True,
        )
        role_gate = RoleBrowseGate(bridge, context=llm_ctx, config=RoleGateConfig(gate_mode="off"))  # type: ignore[arg-type]
        dy_interactor = DouyinCommentInteractor(
            comment_client=dy_client,  # type: ignore[arg-type]
            watch_service=watcher,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=role_gate,
            store=store,
            config=cfg,
            context=llm_ctx,
        )
        dy_interactor.decision_client = _make_decision_client(
            _FakeDecisionProvider(
                "gemini-dec-1",
                handler=lambda _q, _s, _r: {
                    "should_reply": _HostBooleanAns(probability=0.50),
                    "comment_intent": _HostChoiceAns(
                        choice="bait_or_troll",
                        probability=0.88,
                        probabilities={"bait_or_troll": 0.88, "friendly_chat": 0.12},
                    ),
                },
            )
        )
        res_a = await dy_interactor.run_once(respect_role_gate=False, dry_run=False)
        assert res_a["skipped_count"] == 1
        assert res_a["replied_count"] == 0
        assert len(watcher.watch_calls) == 0
        assert len(llm_ctx.calls) == 0
        assert "bait_or_troll" in res_a["items"][0]["reason"]

        # Case B: bound owner playful greeting -> NOT blocked even if intent is bait_or_troll, and bypasses 60s watch!
        owner_item = DouyinCommentInboxItem(
            feed_kind="at",
            notice_id="n2",
            aweme_id="7400000000000000002",
            cid="dy_c2",
            root_cid="dy_c2",
            sender_uid="999001",
            sender_sec_uid="sec_owner",
            sender_name="阿明",
            content="笨蛋小雪晚上好呀哈哈",
            aweme_title="晚霞延时",
            event_time=now_i,
        )
        dy_client._items = [owner_item]
        dy_interactor.decision_client = _make_decision_client(
            _FakeDecisionProvider(
                "gemini-dec-1",
                handler=lambda _q, _s, _r: {
                    "should_reply": _HostBooleanAns(probability=0.72),
                    "needs_full_video_watch": _HostBooleanAns(probability=0.15),
                    "comment_intent": _HostChoiceAns(
                        choice="bait_or_troll",
                        probability=0.82,
                        probabilities={"bait_or_troll": 0.82, "friendly_chat": 0.18},
                    ),
                },
            )
        )
        res_b = await dy_interactor.run_once(respect_role_gate=False, dry_run=True)
        assert res_b["replied_count"] == 1
        assert len(watcher.watch_calls) == 0
        assert len(llm_ctx.calls) == 1
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Scene: memory_recall (W1 Private-Chat Hot Path) & worth_companion_memory
# ---------------------------------------------------------------------------


def _make_reactive_service(
    store: WatchStore,
    tmp_path: Path,
    *,
    bridge: Any | None = None,
    reactive_config: ReactiveConfig | None = None,
) -> VideoWatchService:
    return VideoWatchService(
        context=None,
        http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        understand_engine=types.SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        reactive_config=reactive_config
        or ReactiveConfig(
            inject_recent_browse_memory=True,
            recent_browse_fresh_minutes=30,
            recent_browse_memory_hours=72,
            recent_browse_memory_limit=3,
        ),
        thumb_cache_dir=tmp_path / "thumbs",
        bridge=bridge,
    )


def _fake_private_event(text: str) -> Any:
    return types.SimpleNamespace(
        message_str=text,
        unified_msg_origin="aiocqhttp:FriendMessage:10001",
        get_message_str=lambda: text,
        get_group_id=lambda: "",
    )


def _fake_llm_req() -> Any:
    return types.SimpleNamespace(extra_user_content_parts=[])


@pytest.mark.asyncio
async def test_memory_recall_suppresses_fresh_video_when_user_venting(tmp_path: Path) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "w1_vent.db", clock=lambda: now_ts)
    await store.initialize()
    try:
        # Fresh self-watched funny video (5 minutes ago)
        digest = VideoDigest(
            platform="douyin",
            media_id="7411111111111111111",
            title_or_desc="猫咪偷吃小鱼干翻车现场",
            summary="一只橘猫偷吃鱼干被抓包的搞笑短片",
            confidence="high",
        )
        store._clock = lambda: now_ts - 300.0
        await store.mark_watched(
            "douyin:7411111111111111111",
            digest,
            platform="douyin",
            source_channel="proactive",
        )
        store._clock = lambda: now_ts

        svc = _make_reactive_service(store, tmp_path)
        provider = _FakeDecisionProvider(
            "gemini-dec-1",
            ptype="gemini_decision",
            handler=lambda _q, _s, _r: {
                "should_inject_memory": _HostBooleanAns(probability=0.12),
                "best_video_idx": _HostChoiceAns(choice="none", probability=0.95, probabilities={"none": 0.95, "0": 0.05}),
            },
        )
        svc.decision_client = _make_decision_client(provider)

        req = _fake_llm_req()
        ev = _fake_private_event("今天工作出了大纰漏被领导狠批了一顿心里好难受")
        await svc.handle_llm_request(ev, req)

        assert len(provider.calls) == 1
        assert all(_RECENT_BROWSE_MARKER not in str(getattr(p, "text", p)) for p in req.extra_user_content_parts)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_memory_recall_cross_synonym_picks_older_video_with_zero_word_overlap(
    tmp_path: Path,
) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "w1_synonym.db", clock=lambda: now_ts)
    await store.initialize()
    try:
        # Older (10 hours ago) video with ZERO shared characters with "好想吃甜品呀有没有推荐"
        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1zz411c7mD",
            title_or_desc="零失败提拉米苏烘焙教程",
            summary="手把手做免烤马斯卡彭芝士蛋糕",
            confidence="high",
        )
        store._clock = lambda: now_ts - 10 * 3600.0
        await store.mark_watched(
            "bilibili:BV1zz411c7mD",
            digest,
            platform="bilibili",
            source_channel="proactive",
        )
        store._clock = lambda: now_ts

        svc = _make_reactive_service(store, tmp_path)
        provider = _FakeDecisionProvider(
            "gemini-dec-1",
            ptype="gemini_decision",
            handler=lambda _q, _s, _r: {
                "should_inject_memory": _HostBooleanAns(probability=0.86),
                "best_video_idx": _HostChoiceAns(
                    choice="0",
                    probability=0.91,
                    probabilities={"none": 0.09, "0": 0.91},
                ),
            },
        )
        svc.decision_client = _make_decision_client(provider)

        req = _fake_llm_req()
        ev = _fake_private_event("好想吃甜品呀晚上买点什么好")
        await svc.handle_llm_request(ev, req)

        assert len(provider.calls) == 1
        joined = "\n".join(str(getattr(p, "text", p)) for p in req.extra_user_content_parts)
        assert _RECENT_BROWSE_MARKER in joined
        assert "提拉米苏" in joined
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_memory_recall_skips_slow_provider_short_msg_and_falls_back_on_timeout(
    tmp_path: Path,
) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "w1_guard.db", clock=lambda: now_ts)
    await store.initialize()
    try:
        digest = VideoDigest(
            platform="douyin",
            media_id="7422222222222222222",
            title_or_desc="海边日落慢镜头",
            summary="傍晚沙滩治愈系风景",
            confidence="high",
        )
        store._clock = lambda: now_ts - 300.0
        await store.mark_watched(
            "douyin:7422222222222222222",
            digest,
            platform="douyin",
            source_channel="proactive",
        )
        store._clock = lambda: now_ts

        svc = _make_reactive_service(store, tmp_path)

        # 1) Slow/paid openai_decision explicitly configured -> require_fast=True skips decision call (0ms)
        paid_prov = _FakeDecisionProvider("paid-openai-1", ptype="openai_decision", handler=lambda _q, _s, _r: {})
        svc.decision_client = _make_decision_client(paid_prov, configured_provider_id="paid-openai-1")
        req_paid = _fake_llm_req()
        await svc.handle_llm_request(_fake_private_event("今晚一起去散步吹吹风吧"), req_paid)
        assert len(paid_prov.calls) == 0
        assert any("海边日落" in str(getattr(p, "text", p)) for p in req_paid.extra_user_content_parts)

        # 2) Short message (<4 chars) -> skips decision call (0ms), still uses fresh 30m rule
        fast_prov = _FakeDecisionProvider(
            "gemini-dec-1",
            ptype="gemini_decision",
            handler=lambda _q, _s, _r: {
                "should_inject_memory": _HostBooleanAns(probability=0.05),
                "best_video_idx": _HostChoiceAns(choice="none", probability=0.95, probabilities={"none": 0.95, "0": 0.05}),
            },
        )
        svc.decision_client = _make_decision_client(fast_prov)
        req_short = _fake_llm_req()
        await svc.handle_llm_request(_fake_private_event("嗯嗯"), req_short)
        assert len(fast_prov.calls) == 0
        assert any("海边日落" in str(getattr(p, "text", p)) for p in req_short.extra_user_content_parts)

        # 3) Fast provider timeout (>1.5s) -> falls back seamlessly to fresh 30m rule
        async def _slow_handler(_q: Any, _s: Any, _r: Any) -> dict[str, Any]:
            await asyncio.sleep(3.0)
            return {}

        timeout_prov = _FakeDecisionProvider("gemini-slow-1", ptype="gemini_decision", handler=_slow_handler)
        svc.decision_client = _make_decision_client(timeout_prov)
        req_to = _fake_llm_req()
        await svc.handle_llm_request(_fake_private_event("晚上有空聊聊天吗"), req_to)
        assert any("海边日落" in str(getattr(p, "text", p)) for p in req_to.extra_user_content_parts)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reactive_worth_companion_memory_false_blocks_writeback_and_w1(tmp_path: Path) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "w1_unworthy.db", clock=lambda: now_ts)
    await store.initialize()
    try:
        bridge = _StubBridge(_sample_snapshot())
        svc = _make_reactive_service(store, tmp_path, bridge=bridge)

        unworthy = VideoDigest(
            platform="douyin",
            media_id="7433333333333333333",
            title_or_desc="水视频合集",
            summary="无实质内容",
            confidence="high",
        )
        setattr(unworthy, "worth_companion_memory", False)
        res_skip = await svc.record_digest_to_companion(unworthy, silent=True)
        assert res_skip["skipped"] is True
        assert res_skip["reason"] == "decision_not_worth_companion_memory"
        assert len(bridge.recorded_watches) == 0

        worthy = VideoDigest(
            platform="douyin",
            media_id="7444444444444444444",
            title_or_desc="手冲咖啡教程",
            summary="很有干货的咖啡冲煮讲解",
            confidence="high",
        )
        setattr(worthy, "worth_companion_memory", True)
        res_ok = await svc.record_digest_to_companion(worthy, silent=True)
        assert res_ok["ok"] is True
        assert len(bridge.recorded_watches) == 1

        # Verify W1 ignores rows whose digest_json explicitly marks worth_companion_memory=false
        store._clock = lambda: now_ts - 120.0
        await store.mark_watched(
            "douyin:7433333333333333333",
            unworthy,
            platform="douyin",
            source_channel="proactive",
        )
        # Patch stored digest_json to explicitly include worth_companion_memory: false
        async with store._lock:
            conn = store._require_conn()
            cur = await conn.execute(
                "SELECT digest_json FROM videos WHERE media_key = ?",
                ("douyin:7433333333333333333",),
            )
            row = await cur.fetchone()
            payload = json.loads(str(row["digest_json"]))
            payload["worth_companion_memory"] = False
            await conn.execute(
                "UPDATE videos SET digest_json = ? WHERE media_key = ?",
                (json.dumps(payload, ensure_ascii=False), "douyin:7433333333333333333"),
            )
            await conn.commit()
        store._clock = lambda: now_ts

        req = _fake_llm_req()
        injected = await svc._inject_recent_browse_memory(req, event=_fake_private_event("刚在忙什么呢"))
        assert injected is False
        assert req.extra_user_content_parts == []
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4. Scene: digest_refresh (Background Low-Quality Digest Prioritization)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_digest_refresh_filters_fluff_sorts_by_worth_and_falls_back(tmp_path: Path) -> None:
    now_ts = 1_750_000_000.0
    store = WatchStore(tmp_path / "refresh.db", clock=lambda: now_ts)
    await store.initialize()
    try:
        old_ts = now_ts - 14 * 86_400.0
        candidates = [
            {
                "media_key": "douyin:7401",
                "platform": "douyin",
                "title": "过时八卦营销水视频",
                "author_name": "营销号",
                "state": "watched",
                "mode_used": "metadata_only",
                "confidence": "low",
                "created_at": old_ts,
            },
            {
                "media_key": "bilibili:BV1music",
                "platform": "bilibili",
                "title": "钢琴即兴演奏夜曲",
                "author_name": "音乐UP",
                "state": "watched",
                "mode_used": "metadata_only",
                "confidence": "low",
                "created_at": old_ts + 10,
            },
            {
                "media_key": "douyin:7402",
                "platform": "douyin",
                "title": "标题党震惊体搬运",
                "author_name": "搬运号",
                "state": "watched",
                "mode_used": "metadata_only",
                "confidence": "low",
                "created_at": old_ts + 20,
            },
            {
                "media_key": "bilibili:BV1guide",
                "platform": "bilibili",
                "title": "家庭咖啡手冲参数全解析",
                "author_name": "咖啡师",
                "state": "shared",
                "mode_used": "metadata_only",
                "confidence": "low",
                "created_at": old_ts + 30,
            },
        ]

        svc = _make_reactive_service(store, tmp_path)
        provider = _FakeDecisionProvider(
            "gemini-dec-1",
            handler=lambda _q, _s, _r: {
                "c0_worth_refresh": _HostBooleanAns(probability=0.12),  # <= 0.25 dropped
                "c1_worth_refresh": _HostBooleanAns(probability=0.64),
                "c2_worth_refresh": _HostBooleanAns(probability=0.25),  # <= 0.25 dropped
                "c3_worth_refresh": _HostBooleanAns(probability=0.94),
            },
        )
        svc.decision_client = _make_decision_client(provider)

        ranked = await svc.select_refresh_candidates(candidates=candidates, limit=5)
        assert [r["media_key"] for r in ranked] == ["bilibili:BV1guide", "bilibili:BV1music"]
        assert ranked[0]["refresh_worth_score"] == pytest.approx(0.94)
        assert ranked[1]["refresh_worth_score"] == pytest.approx(0.64)
        assert len(provider.calls) == 1

        # Verify refresh_low_quality_digests refreshes in prioritized order
        refreshed_order: list[str] = []

        async def _fake_list_refresh(**_kwargs: Any) -> list[dict[str, Any]]:
            return list(candidates)

        async def _fake_refresh_digest(mkey: str, **_kwargs: Any) -> dict[str, Any]:
            refreshed_order.append(mkey)
            return {"ok": True, "skipped": False, "reason": "refreshed", "media_key": mkey}

        store.list_refresh_candidates = _fake_list_refresh  # type: ignore[method-assign]
        svc.refresh_digest = _fake_refresh_digest  # type: ignore[method-assign]

        batch_summary = await svc.refresh_low_quality_digests(max_refresh=2)
        assert batch_summary["refreshed_count"] == 2
        assert refreshed_order == ["bilibili:BV1guide", "bilibili:BV1music"]

        # Disabled scene -> falls back cleanly to original SQL order
        svc.decision_client = _make_decision_client(provider, enabled_scenes=("role_gate",))
        fb_ranked = await svc.select_refresh_candidates(candidates=candidates, limit=2)
        assert [r["media_key"] for r in fb_ranked] == ["douyin:7401", "bilibili:BV1music"]
    finally:
        await store.close()
