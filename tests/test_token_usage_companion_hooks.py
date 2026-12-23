"""Unit tests verifying token usage metering hooks across all 8 Group-B companion LLM call sites.

Covers:
1. `RoleBrowseGate._invoke_judge_llm` (`role_gate_llm`) — ok, error, empty completion, CancelledError
2. `ProactiveBrowseOrchestrator._llm_rerank_candidates` (`proactive_rerank`) — ok, error, CancelledError
3. `ProactiveBrowseOrchestrator._compose_bili_comment_at_text` (`comment_at_owner`) — ok, error, CancelledError
4. `CompanionBridge._compose_standalone_message` (`proactive_share`) — ok, error, CancelledError
5. `BilibiliCommentInteractor._compose_reply_decision` (`bili_comment_reply`) — ok, error, CancelledError
6. `DouyinCommentInteractor._compose_douyin_reply_decision` (`douyin_comment_reply`) — ok, error, CancelledError
7. `draft_interest_profile_from_persona` (`interest_profile_draft`) — explicit recorder, global fallback, error, CancelledError
8. `TopicDigestSynthesizer._call_llm` (`topic_digest`) — `llm_generate` ok/error + `text_chat` fallback ok/error + CancelledError
9. Strict fail-open when `record_llm_call` raises + zero prompt/cookie leakage in `meta` + end-to-end `TokenUsageRecorder` extraction.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import video_watch.usage_tracker as usage_tracker
from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
    DouyinCommentInteractor,
)
from video_watch.companion.interest_profile import draft_interest_profile_from_persona
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.role_gate import RoleBrowseGate, RoleGateConfig
from video_watch.companion.topic_digest import TopicDigestConfig, TopicDigestSynthesizer
from video_watch.models import BrowseCandidate, VideoDigest, WatchConfig
from video_watch.providers.bilibili.comment_client import CommentInboxItem
from video_watch.providers.douyin.comment_client import DouyinCommentInboxItem


def _make_llm_response(
    text: str,
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    cached_tokens: int = 30,
    model: str = "gpt-4o-mini",
) -> Any:
    raw = SimpleNamespace(
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        ),
    )
    return SimpleNamespace(completion_text=text, raw_completion=raw)


class _DummyProvider:
    def __init__(self, pid: str, model: str, text_chat_fn: Any = None) -> None:
        self._pid = pid
        self._model = model
        if text_chat_fn is not None:
            self.text_chat = text_chat_fn

    def meta(self) -> Any:
        return SimpleNamespace(id=self._pid, model=self._model)

    def get_model(self) -> str:
        return self._model


class _DummyContext:
    def __init__(
        self,
        llm_fn: Any = None,
        *,
        providers: list[Any] | None = None,
    ) -> None:
        if llm_fn is not None:
            self.llm_generate = llm_fn
        self._providers = list(providers or [])

    def get_provider_by_id(self, pid: str) -> Any | None:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)


class _DummyStore:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def record_token_usage(self, **kwargs: Any) -> None:
        self.events.append(dict(kwargs))


def _sample_digest(platform: str = "bilibili", media_id: str = "BV1HOOK00001") -> VideoDigest:
    return VideoDigest(
        platform=platform,
        media_id=media_id,
        title_or_desc="手工木作教程：榫卯书架全过程",
        author_name="木工阿明",
        summary="展示了无钉榫卯结构切割与打磨全过程。",
        impression="收口那一下特别解压。",
        taste_reason="细节控会很喜欢",
        share_url=(
            f"https://www.bilibili.com/video/{media_id}"
            if platform == "bilibili"
            else f"https://www.douyin.com/video/{media_id}"
        ),
    )


def _capture_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    async def _spy(recorder_or_store: Any = None, **kwargs: Any) -> None:
        captured.append({"recorder_or_store": recorder_or_store, **kwargs})

    monkeypatch.setattr(usage_tracker, "record_llm_call", _spy)
    return captured


# ---------------------------------------------------------------------------
# 1. RoleBrowseGate._invoke_judge_llm (`role_gate_llm`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_gate_invoke_judge_llm_records_ok_error_empty_and_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    resp_ok = _make_llm_response('{"allow_browse": true}', model="claude-3-5-haiku")

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx = _DummyContext(_ok_llm, providers=[_DummyProvider("judge-p", "claude-3-5-haiku")])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    store = _DummyStore()
    gate = RoleBrowseGate(bridge, context=ctx, config=RoleGateConfig(gate_mode="llm"))
    gate.store = store  # type: ignore[attr-defined]

    out = await gate._invoke_judge_llm(
        provider_id="judge-p",
        system_prompt="SECRET_SYS_PROMPT",
        user_prompt="SECRET_USER_PROMPT",
    )
    assert out == '{"allow_browse": true}'
    assert len(calls) == 1
    c = calls[0]
    assert c["recorder_or_store"] is store
    assert c["scene"] == "role_gate_llm"
    assert c["call_kind"] == "llm"
    assert c["provider_id"] == "judge-p"
    assert c["model_name"] == "claude-3-5-haiku"
    assert c["response"] is resp_ok
    assert c["status"] == "ok"
    assert c["latency_ms"] >= 0

    # Empty completion_text still records response usage as error
    resp_empty = _make_llm_response("   ", model="claude-3-5-haiku")

    async def _empty_llm(**_kw: Any) -> Any:
        return resp_empty

    gate.context = _DummyContext(_empty_llm, providers=[_DummyProvider("judge-p", "claude-3-5-haiku")])
    with pytest.raises(ValueError, match="empty completion_text"):
        await gate._invoke_judge_llm(provider_id="judge-p", system_prompt="s", user_prompt="u")
    assert len(calls) == 2
    assert calls[1]["status"] == "error"
    assert calls[1]["error_type"] == "ValueError"
    assert calls[1]["response"] is resp_empty

    # Provider exception records error and re-raises
    async def _err_llm(**_kw: Any) -> Any:
        raise TimeoutError("judge timeout")

    gate.context = _DummyContext(_err_llm, providers=[_DummyProvider("judge-p", "claude-3-5-haiku")])
    with pytest.raises(TimeoutError):
        await gate._invoke_judge_llm(provider_id="judge-p", system_prompt="s", user_prompt="u")
    assert len(calls) == 3
    assert calls[2]["status"] == "error"
    assert calls[2]["error_type"] == "TimeoutError"
    assert calls[2]["model_name"] == "claude-3-5-haiku"

    # CancelledError propagates untouched without recording
    async def _cancel_llm(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    gate.context = _DummyContext(_cancel_llm)
    with pytest.raises(asyncio.CancelledError):
        await gate._invoke_judge_llm(provider_id="judge-p", system_prompt="s", user_prompt="u")
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# 2 & 3. ProactiveBrowseOrchestrator (`proactive_rerank` & `comment_at_owner`)
# ---------------------------------------------------------------------------


def _build_minimal_proactive(ctx: Any, store: Any, *, pick_provider_id: str = "pick-p") -> ProactiveBrowseOrchestrator:
    bridge = CompanionBridge(ctx, CompanionBridgeConfig(share_copy_provider_id="copy-p"))

    async def _resolve_slot(slot_val: str, **_kw: Any) -> tuple[str, str]:
        return (str(slot_val or "").strip(), "configured")

    bridge.resolve_slot_provider_id_async = _resolve_slot  # type: ignore[method-assign]
    return ProactiveBrowseOrchestrator(
        http_transport=SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=SimpleNamespace(context=ctx),  # type: ignore[arg-type]
        bridge=bridge,
        store=store,
        watch_config=WatchConfig(),
        proactive_config=ProactiveConfig(pick_provider_id=pick_provider_id),
    )


@pytest.mark.asyncio
async def test_proactive_rerank_and_comment_at_hooks_ok_error_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    store = _DummyStore()

    c1 = BrowseCandidate(platform="bilibili", media_id="BV1A", title="手作木工", author_name="A")
    c2 = BrowseCandidate(platform="bilibili", media_id="BV1B", title="猫咪日常", author_name="B")
    triaged = [(5.0, "rule", c1), (4.0, "rule", c2)]

    resp_rerank = _make_llm_response('{"picked_indices": [1, 0], "reason": "更爱看猫"}', model="deepseek-chat")

    async def _ok_rerank(**_kw: Any) -> Any:
        return resp_rerank

    ctx = _DummyContext(_ok_rerank, providers=[_DummyProvider("pick-p", "deepseek-chat")])
    orch = _build_minimal_proactive(ctx, store)
    notes: list[str] = []
    res = await orch._llm_rerank_candidates(
        triaged,
        persona_taste_profile="喜欢猫咪",
        taste_summary="近期爱看萌宠",
        max_pick=2,
        notes=notes,
    )
    assert res[0][2].media_id == "BV1B"
    assert len(calls) == 1
    assert calls[0]["scene"] == "proactive_rerank"
    assert calls[0]["recorder_or_store"] is store
    assert calls[0]["provider_id"] == "pick-p"
    assert calls[0]["model_name"] == "deepseek-chat"
    assert calls[0]["platform"] == "bilibili"
    assert calls[0]["status"] == "ok"
    assert calls[0]["meta"] == {"candidate_count": 2, "max_pick": 2}

    # Rerank failure fails open to original order and records error
    async def _err_llm(**_kw: Any) -> Any:
        raise RuntimeError("upstream_502")

    orch_err = _build_minimal_proactive(_DummyContext(_err_llm, providers=[_DummyProvider("pick-p", "deepseek-chat")]), store)
    res_err = await orch_err._llm_rerank_candidates(
        triaged,
        persona_taste_profile="",
        taste_summary="",
        max_pick=2,
        notes=[],
    )
    assert res_err == triaged
    assert len(calls) == 2
    assert calls[1]["scene"] == "proactive_rerank"
    assert calls[1]["status"] == "error"
    assert calls[1]["error_type"] == "RuntimeError"

    # Rerank CancelledError propagates
    async def _cancel_llm(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    orch_cancel = _build_minimal_proactive(_DummyContext(_cancel_llm), store)
    with pytest.raises(asyncio.CancelledError):
        await orch_cancel._llm_rerank_candidates(
            triaged,
            persona_taste_profile="",
            taste_summary="",
            max_pick=2,
            notes=[],
        )
    assert len(calls) == 2

    # comment_at_owner success
    resp_at = _make_llm_response("这个榫卯收口太绝了，快来看看", model="qwen-plus")

    async def _ok_at(**_kw: Any) -> Any:
        return resp_at

    orch_at = _build_minimal_proactive(
        _DummyContext(_ok_at, providers=[_DummyProvider("copy-p", "qwen-plus")]),
        store,
    )
    digest = _sample_digest("bilibili", "BV1AT000001")
    text = await orch_at._compose_bili_comment_at_text(digest, reason="很解压")
    assert "榫卯" in text
    assert len(calls) == 3
    assert calls[2]["scene"] == "comment_at_owner"
    assert calls[2]["provider_id"] == "copy-p"
    assert calls[2]["model_name"] == "qwen-plus"
    assert calls[2]["platform"] == "bilibili"
    assert calls[2]["media_key"] == "bilibili:BV1AT000001"
    assert calls[2]["status"] == "ok"

    # comment_at_owner failure falls back cleanly and records error
    orch_at_err = _build_minimal_proactive(
        _DummyContext(_err_llm, providers=[_DummyProvider("copy-p", "qwen-plus")]),
        store,
    )
    fb = await orch_at_err._compose_bili_comment_at_text(digest)
    assert fb == "收口那一下特别解压。"
    assert len(calls) == 4
    assert calls[3]["scene"] == "comment_at_owner"
    assert calls[3]["status"] == "error"
    assert calls[3]["error_type"] == "RuntimeError"
    assert calls[3]["media_key"] == "bilibili:BV1AT000001"

    # comment_at_owner CancelledError propagates
    orch_at_cancel = _build_minimal_proactive(
        _DummyContext(_cancel_llm, providers=[_DummyProvider("copy-p", "qwen-plus")]),
        store,
    )
    with pytest.raises(asyncio.CancelledError):
        await orch_at_cancel._compose_bili_comment_at_text(digest)
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# 4. CompanionBridge._compose_standalone_message (`proactive_share`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_compose_standalone_message_records_ok_error_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    resp_ok = _make_llm_response("刚刷到这个木工视频太治愈啦", model="gemini-2.5-flash")

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx = _DummyContext(_ok_llm, providers=[_DummyProvider("share-p", "gemini-2.5-flash")])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig(share_copy_provider_id="share-p"))
    store = _DummyStore()
    bridge.store = store  # type: ignore[attr-defined]
    digest = _sample_digest("douyin", "7345678901234567890")

    msg = await bridge._compose_standalone_message(
        umo="qq:private:1",
        digest=digest,
        canonical_url=digest.share_url,
        reason="很治愈",
    )
    assert "木工视频" in msg
    assert digest.share_url in msg
    assert len(calls) == 1
    assert calls[0]["recorder_or_store"] is store
    assert calls[0]["scene"] == "proactive_share"
    assert calls[0]["provider_id"] == "share-p"
    assert calls[0]["model_name"] == "gemini-2.5-flash"
    assert calls[0]["platform"] == "douyin"
    assert calls[0]["media_key"] == "douyin:7345678901234567890"
    assert calls[0]["status"] == "ok"

    # Error falls back to template and records error
    async def _err_llm(**_kw: Any) -> Any:
        raise ConnectionError("reset")

    bridge.context = _DummyContext(_err_llm, providers=[_DummyProvider("share-p", "gemini-2.5-flash")])
    fb = await bridge._compose_standalone_message(
        umo="qq:private:1",
        digest=digest,
        canonical_url=digest.share_url,
        reason="很治愈",
    )
    assert "刚刷到一条挺有意思的" in fb
    assert len(calls) == 2
    assert calls[1]["scene"] == "proactive_share"
    assert calls[1]["status"] == "error"
    assert calls[1]["error_type"] == "ConnectionError"

    # CancelledError propagates
    async def _cancel_llm(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    bridge.context = _DummyContext(_cancel_llm, providers=[_DummyProvider("share-p", "gemini-2.5-flash")])
    with pytest.raises(asyncio.CancelledError):
        await bridge._compose_standalone_message(
            umo="qq:private:1",
            digest=digest,
            canonical_url=digest.share_url,
            reason="很治愈",
        )
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 5 & 6. Bilibili & Douyin Comment Interactors (`bili_comment_reply`, `douyin_comment_reply`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_comment_interactors_record_ok_error_cancel_and_no_prompt_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    store = _DummyStore()
    resp_ok = _make_llm_response('{"decision":"reply","text":"哈哈确实很解压","reason":"自然互动"}', model="gpt-4.1-mini")

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx = _DummyContext(_ok_llm, providers=[_DummyProvider("reply-p", "gpt-4.1-mini")])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge, context=ctx)
    cfg = CommentInteractConfig(enabled=True, douyin_enabled=True, reply_provider_id="reply-p")

    bili_inter = BilibiliCommentInteractor(
        comment_client=SimpleNamespace(),  # type: ignore[arg-type]
        watch_service=None,
        bridge=bridge,
        role_gate=gate,
        store=store,  # type: ignore[arg-type]
        config=cfg,
        context=ctx,
    )
    bili_item = CommentInboxItem(
        feed_kind="at",
        rpid=1001,
        oid=2002,
        reply_type=1,
        root_id=0,
        parent_id=0,
        business_id=1,
        bvid="BV1CMT000001",
        title="手工木工",
        sender_mid="12345",
        sender_name="熟人",
        content="SESSDATA=secret_should_not_leak_in_meta 看看这个视频",
    )
    decision, reply_text, _reason, pid, _src = await bili_inter._compose_reply_decision(
        bili_item,
        persona_prompt="温柔朋友人设",
        role_summary={},
        tone_hint="轻松",
        video_grounding={"title": "手工木工"},
        sender_info={"match_kind": "bound", "companion_umo": "qq:1"},
    )
    assert decision == "reply"
    assert reply_text == "哈哈确实很解压"
    assert pid == "reply-p"
    assert len(calls) == 1
    assert calls[0]["scene"] == "bili_comment_reply"
    assert calls[0]["platform"] == "bilibili"
    assert calls[0]["media_key"] == "bilibili:BV1CMT000001"
    assert calls[0]["model_name"] == "gpt-4.1-mini"
    assert calls[0]["status"] == "ok"
    assert "SESSDATA" not in str(calls[0].get("meta") or "")
    assert "温柔朋友人设" not in str(calls[0].get("meta") or "")

    # Bilibili error re-raises after recording
    async def _err_llm(**_kw: Any) -> Any:
        raise ValueError("bad_reply_api")

    bili_inter.context = _DummyContext(_err_llm, providers=[_DummyProvider("reply-p", "gpt-4.1-mini")])
    with pytest.raises(ValueError, match="bad_reply_api"):
        await bili_inter._compose_reply_decision(
            bili_item,
            persona_prompt="人设",
            role_summary={},
            tone_hint="轻松",
            video_grounding={},
            sender_info={"match_kind": "bound"},
        )
    assert len(calls) == 2
    assert calls[1]["scene"] == "bili_comment_reply"
    assert calls[1]["status"] == "error"
    assert calls[1]["error_type"] == "ValueError"

    # Douyin success + error + cancel
    dy_inter = DouyinCommentInteractor(
        comment_client=SimpleNamespace(),  # type: ignore[arg-type]
        watch_service=None,
        bridge=bridge,
        role_gate=gate,
        store=store,  # type: ignore[arg-type]
        config=cfg,
        context=ctx,
    )
    dy_item = DouyinCommentInboxItem(
        cid="990011",
        aweme_id="7456789012345678901",
        feed_kind="reply",
        sender_name="好友",
        content="cookie_secret 真的好笑",
        aweme_title="猫咪踩奶",
    )
    decision_dy, reply_dy, _rsn_dy, pid_dy, _src_dy = await dy_inter._compose_douyin_reply_decision(
        dy_item,
        persona_prompt="温柔人设",
        role_summary={},
        tone_hint="轻松",
        video_grounding={"title": "猫咪踩奶"},
        sender_info={"match_kind": "bound"},
    )
    assert decision_dy == "reply"
    assert reply_dy == "哈哈确实很解压"
    assert pid_dy == "reply-p"
    assert len(calls) == 3
    assert calls[2]["scene"] == "douyin_comment_reply"
    assert calls[2]["platform"] == "douyin"
    assert calls[2]["media_key"] == "douyin:7456789012345678901"
    assert calls[2]["status"] == "ok"
    assert "cookie_secret" not in str(calls[2].get("meta") or "")

    dy_inter.context = _DummyContext(_err_llm, providers=[_DummyProvider("reply-p", "gpt-4.1-mini")])
    with pytest.raises(ValueError, match="bad_reply_api"):
        await dy_inter._compose_douyin_reply_decision(
            dy_item,
            persona_prompt="温柔人设",
            role_summary={},
            tone_hint="轻松",
            video_grounding={},
            sender_info={"match_kind": "bound"},
        )
    assert len(calls) == 4
    assert calls[3]["scene"] == "douyin_comment_reply"
    assert calls[3]["status"] == "error"

    async def _cancel_llm(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    dy_inter.context = _DummyContext(_cancel_llm, providers=[_DummyProvider("reply-p", "gpt-4.1-mini")])
    with pytest.raises(asyncio.CancelledError):
        await dy_inter._compose_douyin_reply_decision(
            dy_item,
            persona_prompt="温柔人设",
            role_summary={},
            tone_hint="轻松",
            video_grounding={},
            sender_info={"match_kind": "bound"},
        )
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# 7. draft_interest_profile_from_persona (`interest_profile_draft`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interest_profile_draft_records_explicit_and_default_recorder_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    resp_ok = _make_llm_response(
        '{"interests":[{"topic":"木工","evidence":"喜欢手作"}],"dislikes":[],"explore_seeds":[]}',
        model="gemini-2.5-flash",
    )

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx = _DummyContext(_ok_llm, providers=[_DummyProvider("draft-p", "gemini-2.5-flash")])
    explicit_rec = object()
    out1 = await draft_interest_profile_from_persona(
        "我喜欢木工和猫咪",
        persona_name="小木",
        context=ctx,
        provider_id="draft-p",
        usage_recorder=explicit_rec,
    )
    assert out1["interests"][0]["topic"] == "木工"
    assert len(calls) == 1
    assert calls[0]["recorder_or_store"] is explicit_rec
    assert calls[0]["scene"] == "interest_profile_draft"
    assert calls[0]["provider_id"] == "draft-p"
    assert calls[0]["model_name"] == "gemini-2.5-flash"
    assert calls[0]["status"] == "ok"

    # Default usage_recorder=None passes None through to record_llm_call (process default fallback)
    out2 = await draft_interest_profile_from_persona(
        "我喜欢木工和猫咪",
        context=ctx,
        provider_id="draft-p",
    )
    assert out2["interests"][0]["topic"] == "木工"
    assert len(calls) == 2
    assert calls[1]["recorder_or_store"] is None
    assert calls[1]["scene"] == "interest_profile_draft"

    # Error fails open to empty buckets and records error
    async def _err_llm(**_kw: Any) -> Any:
        raise RuntimeError("draft_failed")

    ctx_err = _DummyContext(_err_llm, providers=[_DummyProvider("draft-p", "gemini-2.5-flash")])
    out_err = await draft_interest_profile_from_persona(
        "我喜欢木工和猫咪",
        context=ctx_err,
        provider_id="draft-p",
    )
    assert out_err == {"interests": [], "dislikes": [], "explore_seeds": []}
    assert len(calls) == 3
    assert calls[2]["status"] == "error"
    assert calls[2]["error_type"] == "RuntimeError"

    # CancelledError propagates
    async def _cancel_llm(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    ctx_cancel = _DummyContext(_cancel_llm, providers=[_DummyProvider("draft-p", "gemini-2.5-flash")])
    with pytest.raises(asyncio.CancelledError):
        await draft_interest_profile_from_persona(
            "我喜欢木工和猫咪",
            context=ctx_cancel,
            provider_id="draft-p",
        )
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# 8. TopicDigestSynthesizer._call_llm (`topic_digest`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_topic_digest_call_llm_records_both_llm_generate_and_text_chat_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _capture_calls(monkeypatch)
    store = _DummyStore()
    resp_ok = _make_llm_response('{"summary":"木工合集","bullets":["榫卯技巧"]}', model="gpt-4o-mini")

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx_gen = _DummyContext(_ok_llm, providers=[_DummyProvider("topic-p", "gpt-4o-mini")])
    synth = TopicDigestSynthesizer(store, context=ctx_gen, config=TopicDigestConfig(provider_id="topic-p"))
    txt = await synth._call_llm("sys", "user")
    assert "木工合集" in txt
    assert len(calls) == 1
    assert calls[0]["recorder_or_store"] is store
    assert calls[0]["scene"] == "topic_digest"
    assert calls[0]["provider_id"] == "topic-p"
    assert calls[0]["model_name"] == "gpt-4o-mini"
    assert calls[0]["status"] == "ok"

    # Error on llm_generate records error and re-raises
    async def _err_llm(**_kw: Any) -> Any:
        raise RuntimeError("topic_err")

    synth.context = _DummyContext(_err_llm, providers=[_DummyProvider("topic-p", "gpt-4o-mini")])
    with pytest.raises(RuntimeError, match="topic_err"):
        await synth._call_llm("sys", "user")
    assert len(calls) == 2
    assert calls[1]["scene"] == "topic_digest"
    assert calls[1]["status"] == "error"
    assert calls[1]["error_type"] == "RuntimeError"

    # Fallback path: provider_obj.text_chat when ctx has no llm_generate
    async def _ok_text_chat(**_kw: Any) -> Any:
        return resp_ok

    prov_tc = _DummyProvider("tc-p", "claude-3-haiku", text_chat_fn=_ok_text_chat)
    ctx_tc = _DummyContext(None, providers=[prov_tc])
    synth_tc = TopicDigestSynthesizer(store, context=ctx_tc, config=TopicDigestConfig(provider_id="tc-p"))
    txt_tc = await synth_tc._call_llm("sys", "user")
    assert "木工合集" in txt_tc
    assert len(calls) == 3
    assert calls[2]["scene"] == "topic_digest"
    assert calls[2]["provider_id"] == "tc-p"
    assert calls[2]["status"] == "ok"

    async def _err_text_chat(**_kw: Any) -> Any:
        raise TimeoutError("tc_timeout")

    prov_tc_err = _DummyProvider("tc-p", "claude-3-haiku", text_chat_fn=_err_text_chat)
    synth_tc.context = _DummyContext(None, providers=[prov_tc_err])
    with pytest.raises(TimeoutError, match="tc_timeout"):
        await synth_tc._call_llm("sys", "user")
    assert len(calls) == 4
    assert calls[3]["status"] == "error"
    assert calls[3]["error_type"] == "TimeoutError"

    async def _cancel_text_chat(**_kw: Any) -> Any:
        raise asyncio.CancelledError()

    prov_tc_cancel = _DummyProvider("tc-p", "claude-3-haiku", text_chat_fn=_cancel_text_chat)
    synth_tc.context = _DummyContext(None, providers=[prov_tc_cancel])
    with pytest.raises(asyncio.CancelledError):
        await synth_tc._call_llm("sys", "user")
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# 9. Fail-open when recorder raises & End-to-End TokenUsageRecorder integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_companion_hooks_are_strictly_fail_open_and_work_with_real_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _boom_record(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("sqlite_readonly_simulated")

    monkeypatch.setattr(usage_tracker, "record_llm_call", _boom_record)
    resp_ok = _make_llm_response('{"allow_browse": true}')

    async def _ok_llm(**_kw: Any) -> Any:
        return resp_ok

    ctx = _DummyContext(_ok_llm, providers=[_DummyProvider("p1", "gpt-4o-mini")])
    bridge = CompanionBridge(ctx, CompanionBridgeConfig(share_copy_provider_id="p1"))
    gate = RoleBrowseGate(bridge, context=ctx)
    # Must NOT raise even though record_llm_call blows up!
    assert await gate._invoke_judge_llm(provider_id="p1", system_prompt="s", user_prompt="u") == '{"allow_browse": true}'
    msg = await bridge._compose_standalone_message(
        umo="qq:1",
        digest=_sample_digest(),
        canonical_url="https://www.bilibili.com/video/BV1HOOK00001",
        reason="r",
    )
    assert "allow_browse" in msg

    # Now restore real record_llm_call and verify end-to-end persistence into store via process default recorder
    monkeypatch.undo()
    store = _DummyStore()
    rec = usage_tracker.TokenUsageRecorder(store)
    prev = usage_tracker.get_active_usage_recorder()
    usage_tracker.set_active_usage_recorder(rec)
    try:
        out = await draft_interest_profile_from_persona(
            "喜欢猫和手工",
            context=ctx,
            provider_id="p1",
        )
        assert isinstance(out, dict)
        assert len(store.events) == 1
        ev = store.events[0]
        assert ev["scene"] == "interest_profile_draft"
        assert ev["usage_source"] == "reported"
        assert ev["input_tokens"] == 120
        assert ev["cached_input_tokens"] == 30
        assert ev["output_tokens"] == 45
        assert ev["total_tokens"] == 165
        assert ev["cache_reported"] is True
        assert ev["model_key"] == "p1/gpt-4o-mini"
    finally:
        usage_tracker.set_active_usage_recorder(prev)
