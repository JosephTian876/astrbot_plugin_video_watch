"""Regression & flow tests for Issue #51 in BilibiliCommentInteractor.

Covers:
1. Pre-flight target comment `state=17` / `code=12006`: skips BEFORE VLM watch & LLM compose
   (zero token/watch waste, zero daily quota spent, persisted as `decision="skip"` +
   `visibility_status="target_hidden"`).
2. Pre-flight probe unavailable (`checked=False`) or raising: strictly fail-open.
3. Post-send T+0 `reply_state=17` (or `reply_invisible=True`): immediately persisted as
   `visibility_status="shadow_hidden"`, `remote_state=17`, suppresses false companion
   "replied" writeback, and skips redundant async verification.
4. Post-send T+0 `reply_state=0` (and `11`/`folded`): forwards `bvid` for exact Referer,
   persists `posted_rpid`/`root_rpid`/`reply_type`/`visibility_status`, and schedules
   `comment_verifier.schedule_interaction_verification(...)`.
5. `reconciled_reply` path: persists `posted_rpid`/`root_rpid` and schedules verification
   (or flags `shadow_hidden` if reconcile probe already observed `state=17`).
6. `dry_run=True`: zero pre-flight skip DB writes, zero posts, zero scheduled verifications.
7. Backward compatibility with legacy mock `comment_client` (no `inspect_target_comment`,
   no `bvid` kwarg on `post_comment_reply`) and legacy mock `store.record_comment_interaction`.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
)
from video_watch.companion.role_gate import RoleCommentDecision
from video_watch.providers.bilibili.comment_client import CommentInboxItem


def _make_item(
    *,
    rpid: int = 880001,
    oid: int = 100500,
    root_id: int = 0,
    parent_id: int = 0,
    bvid: str = "BV1ISSUE51AB",
    content: str = "@小助手 看看这个视频怎么样",
    sender_mid: str = "123456",
    sender_name: str = "主人",
    feed_kind: str = "at",
) -> CommentInboxItem:
    return CommentInboxItem(
        feed_kind=feed_kind,  # type: ignore[arg-type]
        rpid=rpid,
        oid=oid,
        reply_type=1,
        root_id=root_id,
        parent_id=parent_id,
        business_id=1,
        bvid=bvid,
        uri=f"https://www.bilibili.com/video/{bvid}",
        title="测试视频标题",
        sender_mid=sender_mid,
        sender_name=sender_name,
        content=content,
        event_time=1_760_000_000,
    )


class _AllowRoleGate:
    async def evaluate_comment_interaction(self, **_kw: Any) -> RoleCommentDecision:
        return RoleCommentDecision(
            allow_reply=True,
            max_replies_this_round=3,
            reason="ok",
            suggested_recheck_minutes=15,
            tone_hint="轻松自然",
            tier="tier0",
        )


class _FakeWatchService:
    def __init__(self) -> None:
        self.watch_calls: int = 0

    async def watch_url(self, *_a: Any, **_kw: Any) -> Any:
        self.watch_calls += 1
        return None


class _FakeBridge(CompanionBridge):
    def __init__(self, ctx: Any) -> None:
        super().__init__(ctx, CompanionBridgeConfig())
        self.writeback_calls: list[dict[str, Any]] = []

    async def record_comment_interaction_to_companion(
        self,
        item: Any,
        reply_text: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.writeback_calls.append({"rpid": item.rpid, "reply_text": reply_text, **kwargs})
        return {"ok": True}


class _FakeVerifier:
    def __init__(self) -> None:
        self.scheduled: list[dict[str, Any]] = []

    def schedule_interaction_verification(self, **kwargs: Any) -> bool:
        self.scheduled.append(dict(kwargs))
        return True


class _RichStore:
    def __init__(self) -> None:
        self.records: dict[int, dict[str, Any]] = {}
        self.prefs: dict[str, str] = {}

    async def count_comment_replies_today(self) -> int:
        return sum(1 for r in self.records.values() if r.get("decision") == "reply")

    async def is_comment_handled(self, rpid: int | str) -> bool:
        return int(rpid) in self.records

    async def record_comment_interaction(
        self,
        rpid: int | str,
        *,
        feed_kind: str = "at",
        oid: int = 0,
        bvid: str = "",
        sender_mid: str = "",
        sender_name: str = "",
        incoming_text: str = "",
        reply_text: str = "",
        decision: str = "reply",
        reason: str = "",
        companion_umo: str = "",
        bound_user_label: str = "",
        provider_used: str = "",
        created_at: float | None = None,
        reply_type: int = 1,
        root_rpid: int = 0,
        posted_rpid: int = 0,
        visibility_status: str = "",
        remote_state: int | None = None,
        visibility_checked_at: float = 0.0,
        visibility_detail: str = "",
    ) -> bool:
        self.records[int(rpid)] = {
            "rpid": int(rpid),
            "feed_kind": feed_kind,
            "oid": oid,
            "bvid": bvid,
            "sender_mid": sender_mid,
            "sender_name": sender_name,
            "incoming_text": incoming_text,
            "reply_text": reply_text,
            "decision": decision,
            "reason": reason,
            "companion_umo": companion_umo,
            "bound_user_label": bound_user_label,
            "provider_used": provider_used,
            "created_at": created_at,
            "reply_type": reply_type,
            "root_rpid": root_rpid,
            "posted_rpid": posted_rpid,
            "visibility_status": visibility_status,
            "remote_state": remote_state,
            "visibility_checked_at": visibility_checked_at,
            "visibility_detail": visibility_detail,
        }
        return True

    async def get_ui_pref(self, key: str, default: str = "") -> str:
        return self.prefs.get(key, default)

    async def set_ui_pref(self, key: str, value: str) -> str:
        self.prefs[key] = value
        return value


class _FakeCommentClient:
    def __init__(
        self,
        items: list[CommentInboxItem],
        *,
        inspect_result: dict[str, Any] | BaseException | None = None,
        post_result: dict[str, Any] | None = None,
        reconcile_result: dict[str, Any] | None = None,
    ) -> None:
        self.auth = SimpleNamespace(is_logged_in=lambda: True, self_mid="999888")
        self._items = list(items)
        self._inspect_result = inspect_result
        self._post_result = post_result or {
            "ok": True,
            "rpid": 990001,
            "root_rpid": items[0].root_id or items[0].rpid if items else 0,
            "reply_state": 0,
            "reply_invisible": False,
            "reply_folded": False,
        }
        self._reconcile_result = reconcile_result
        self.inspect_calls: list[dict[str, Any]] = []
        self.post_calls: list[dict[str, Any]] = []

    async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        return [it for it in self._items if it.feed_kind == "at"][:limit]

    async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        return [it for it in self._items if it.feed_kind == "reply"][:limit]

    async def inspect_target_comment(
        self,
        oid: int,
        rpid: int,
        *,
        reply_type: int = 1,
        root_id: int = 0,
    ) -> dict[str, Any]:
        self.inspect_calls.append(
            {"oid": oid, "rpid": rpid, "reply_type": reply_type, "root_id": root_id}
        )
        if isinstance(self._inspect_result, BaseException):
            raise self._inspect_result
        return dict(
            self._inspect_result
            or {
                "checked": True,
                "visible": True,
                "reason": "ok",
                "code": 0,
                "remote_state": 0,
                "root_state": 0,
                "invisible": False,
                "folded": False,
                "detail": "ok",
            }
        )

    async def post_comment_reply(
        self,
        item: CommentInboxItem,
        message: str,
        *,
        bvid: str = "",
    ) -> dict[str, Any]:
        self.post_calls.append({"rpid": item.rpid, "message": message, "bvid": bvid})
        return dict(self._post_result)

    async def find_self_reply_in_thread(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return dict(self._reconcile_result or {"checked": True, "found": False, "rpid": 0})


class _CountingContext:
    def __init__(self, reply_text: str = "哈哈这个确实挺有意思") -> None:
        self.llm_calls: int = 0
        self._reply_text = reply_text

    async def llm_generate(self, **_kw: Any) -> Any:
        self.llm_calls += 1
        return SimpleNamespace(
            completion_text=f'{{"decision":"reply","text":"{self._reply_text}","reason":"自然回复"}}'
        )


def _build_interactor(
    *,
    client: Any,
    store: Any,
    ctx: Any,
    verifier: Any = None,
    watch_service: Any = None,
    bridge: Any = None,
) -> tuple[BilibiliCommentInteractor, _FakeBridge, _FakeWatchService]:
    br = bridge or _FakeBridge(ctx)
    ws = watch_service or _FakeWatchService()
    cfg = CommentInteractConfig(
        enabled=True,
        reply_scope="all",
        reply_provider_id="chat-p1",
        watch_video_before_reply=True,
        record_to_companion=True,
        max_item_age_hours=-1,
        daily_reply_limit=10,
    )
    inter = BilibiliCommentInteractor(
        comment_client=client,
        watch_service=ws,
        bridge=br,
        role_gate=_AllowRoleGate(),  # type: ignore[arg-type]
        store=store,
        config=cfg,
        context=ctx,
        clock=lambda: 1_760_000_500.0,
        sleep_fn=lambda _s: asyncio.sleep(0),
        comment_verifier=verifier,
    )
    return inter, br, ws


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inspect_res", "expected_state", "expected_reason_frag"),
    [
        (
            {
                "checked": True,
                "visible": False,
                "reason": "shadow_hidden",
                "code": 0,
                "remote_state": 17,
                "root_state": 17,
                "invisible": False,
                "folded": False,
                "detail": "root_state=17",
            },
            17,
            "state=17",
        ),
        (
            {
                "checked": True,
                "visible": False,
                "reason": "deleted_or_hidden",
                "code": 12006,
                "remote_state": None,
                "root_state": None,
                "invisible": False,
                "folded": False,
                "detail": "code=12006",
            },
            None,
            "12006",
        ),
    ],
)
async def test_preflight_skips_hidden_or_12006_source_comment_with_zero_vlm_or_llm(
    inspect_res: dict[str, Any],
    expected_state: int | None,
    expected_reason_frag: str,
) -> None:
    item = _make_item(rpid=880100, root_id=0)
    client = _FakeCommentClient([item], inspect_result=inspect_res)
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["skipped_count"] == 1
    assert summary["replied_count"] == 0
    assert len(client.inspect_calls) == 1
    assert ws.watch_calls == 0
    assert ctx.llm_calls == 0
    assert client.post_calls == []
    assert verifier.scheduled == []
    assert br.writeback_calls == []
    assert await store.count_comment_replies_today() == 0

    rec = store.records[880100]
    assert rec["decision"] == "skip"
    assert rec["visibility_status"] == "target_hidden"
    assert rec["remote_state"] == expected_state
    assert rec["posted_rpid"] == 0
    assert rec["root_rpid"] == 880100
    assert rec["reply_type"] == 1
    assert rec["visibility_checked_at"] == 1_760_000_500.0
    assert expected_reason_frag in rec["reason"]
    assert summary["items"][0]["visibility_status"] == "target_hidden"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inspect_outcome",
    [
        {"checked": False, "visible": True, "reason": "probe_unavailable", "code": -412},
        RuntimeError("network_blip"),
    ],
)
async def test_preflight_probe_unavailable_or_error_is_fail_open(inspect_outcome: Any) -> None:
    item = _make_item(rpid=880200, root_id=0)
    client = _FakeCommentClient(
        [item],
        inspect_result=inspect_outcome,
        post_result={
            "ok": True,
            "rpid": 990200,
            "root_rpid": 880200,
            "reply_state": 0,
            "reply_invisible": False,
            "reply_folded": False,
        },
    )
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, _ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["replied_count"] == 1
    assert ctx.llm_calls == 1
    assert len(client.post_calls) == 1
    assert client.post_calls[0]["bvid"] == "BV1ISSUE51AB"
    assert len(verifier.scheduled) == 1
    assert len(br.writeback_calls) == 1


@pytest.mark.asyncio
async def test_post_t0_state_17_records_shadow_hidden_and_suppresses_false_writeback() -> None:
    item = _make_item(rpid=880300, root_id=770300, feed_kind="reply")
    client = _FakeCommentClient(
        [item],
        post_result={
            "ok": True,
            "rpid": 990300,
            "root_rpid": 770300,
            "reply_state": 17,
            "reply_invisible": False,
            "reply_folded": False,
        },
    )
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, _ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["replied_count"] == 1
    rec = store.records[880300]
    assert rec["decision"] == "reply"
    assert rec["posted_rpid"] == 990300
    assert rec["root_rpid"] == 770300
    assert rec["visibility_status"] == "shadow_hidden"
    assert rec["remote_state"] == 17
    assert rec["visibility_checked_at"] == 1_760_000_500.0
    assert "state=17" in rec["visibility_detail"]
    assert summary["items"][0]["visibility_status"] == "shadow_hidden"
    assert summary["items"][0]["remote_state"] == 17
    # Must NOT falsely report public reply to companion or schedule redundant pending verification
    assert br.writeback_calls == []
    assert verifier.scheduled == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("post_result", "expected_vis", "expected_state"),
    [
        (
            {
                "ok": True,
                "rpid": 990401,
                "root_rpid": 880401,
                "reply_state": 0,
                "reply_invisible": False,
                "reply_folded": False,
            },
            "pending",
            0,
        ),
        (
            {
                "ok": True,
                "rpid": 990402,
                "root_rpid": 880401,
                "reply_state": 11,
                "reply_invisible": False,
                "reply_folded": False,
            },
            "under_review",
            11,
        ),
        (
            {
                "ok": True,
                "rpid": 990403,
                "root_rpid": 880401,
                "reply_state": 0,
                "reply_invisible": False,
                "reply_folded": True,
            },
            "folded",
            0,
        ),
    ],
)
async def test_post_t0_pending_review_and_folded_schedule_async_verification(
    post_result: dict[str, Any],
    expected_vis: str,
    expected_state: int,
) -> None:
    item = _make_item(rpid=880401, root_id=0)
    client = _FakeCommentClient([item], post_result=post_result)
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, _ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["replied_count"] == 1
    rec = store.records[880401]
    assert rec["posted_rpid"] == post_result["rpid"]
    assert rec["root_rpid"] == 880401
    assert rec["visibility_status"] == expected_vis
    assert rec["remote_state"] == expected_state
    assert len(verifier.scheduled) == 1
    assert verifier.scheduled[0] == {
        "source_rpid": 880401,
        "oid": 100500,
        "posted_rpid": post_result["rpid"],
        "reply_type": 1,
        "root_rpid": 880401,
        "bvid": "BV1ISSUE51AB",
        "platform": "bilibili",
    }
    assert len(br.writeback_calls) == 1


@pytest.mark.asyncio
async def test_reconciled_reply_persists_posted_rpid_and_schedules_verification() -> None:
    item = _make_item(rpid=880500, root_id=770500, feed_kind="reply")
    client = _FakeCommentClient(
        [item],
        reconcile_result={
            "checked": True,
            "found": True,
            "rpid": 990500,
            "matched_text": "之前超时但其实发上去了",
        },
    )
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, _ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    await inter._save_pending_reconcile(
        {
            880500: {
                "rpid": 880500,
                "oid": 100500,
                "reply_type": 1,
                "root_id": 770500,
                "parent_id": 880500,
                "reply_text": "之前超时但其实发上去了",
                "reason": "timeout",
                "provider_used": "chat-p1",
                "created_at": 1_760_000_100.0,
            }
        }
    )

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["reconciled_count"] == 1
    rec = store.records[880500]
    assert rec["decision"] == "reply"
    assert rec["posted_rpid"] == 990500
    assert rec["root_rpid"] == 770500
    assert rec["visibility_status"] == "pending"
    assert len(verifier.scheduled) == 1
    assert verifier.scheduled[0]["posted_rpid"] == 990500
    assert verifier.scheduled[0]["root_rpid"] == 770500
    assert len(br.writeback_calls) == 1


@pytest.mark.asyncio
async def test_dry_run_never_inspects_posts_or_schedules_verification() -> None:
    item = _make_item(rpid=880600, root_id=0)
    client = _FakeCommentClient([item])
    store = _RichStore()
    ctx = _CountingContext()
    verifier = _FakeVerifier()
    inter, br, _ws = _build_interactor(client=client, store=store, ctx=ctx, verifier=verifier)

    summary = await inter.run_once(respect_role_gate=True, dry_run=True)
    assert summary["replied_count"] == 1
    assert summary["items"][0]["decision"] == "dry_run_reply"
    assert client.inspect_calls == []
    assert client.post_calls == []
    assert verifier.scheduled == []
    assert br.writeback_calls == []
    assert store.records == {}


@pytest.mark.asyncio
async def test_legacy_mock_client_and_legacy_store_remain_100_percent_compatible() -> None:
    item = _make_item(rpid=880700, root_id=0)

    class _LegacyClient:
        def __init__(self) -> None:
            self.auth = SimpleNamespace(is_logged_in=lambda: True, self_mid="999888")
            self.posted: list[str] = []

        async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
            return [item]

        async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
            return []

        async def post_comment_reply(self, it: CommentInboxItem, message: str) -> dict[str, Any]:
            self.posted.append(message)
            return {"ok": True, "rpid": 990700}

    class _LegacyStore:
        def __init__(self) -> None:
            self.rows: dict[int, dict[str, Any]] = {}

        async def count_comment_replies_today(self) -> int:
            return 0

        async def is_comment_handled(self, rpid: int | str) -> bool:
            return int(rpid) in self.rows

        async def record_comment_interaction(
            self,
            rpid: int | str,
            *,
            feed_kind: str = "at",
            oid: int = 0,
            bvid: str = "",
            sender_mid: str = "",
            sender_name: str = "",
            incoming_text: str = "",
            reply_text: str = "",
            decision: str = "reply",
            reason: str = "",
            created_at: float | None = None,
        ) -> bool:
            self.rows[int(rpid)] = {
                "decision": decision,
                "reply_text": reply_text,
                "reason": reason,
            }
            return True

    legacy_client = _LegacyClient()
    legacy_store = _LegacyStore()
    ctx = _CountingContext()
    inter, _br, _ws = _build_interactor(
        client=legacy_client,
        store=legacy_store,
        ctx=ctx,
        verifier=None,
    )

    summary = await inter.run_once(respect_role_gate=True, dry_run=False)
    assert summary["replied_count"] == 1
    assert len(legacy_client.posted) == 1
    assert legacy_store.rows[880700]["decision"] == "reply"


@pytest.mark.asyncio
async def test_t0_invisible_true_and_reconciled_state_17_and_preflight_cancel() -> None:
    # 1. T+0 reply_invisible=True (even with reply_state=0) -> shadow_hidden + no writeback
    item_inv = _make_item(rpid=880801, root_id=0)
    client_inv = _FakeCommentClient(
        [item_inv],
        post_result={
            "ok": True,
            "rpid": 990801,
            "root_rpid": 880801,
            "reply_state": 0,
            "reply_invisible": True,
            "reply_folded": False,
        },
    )
    store_inv = _RichStore()
    verifier_inv = _FakeVerifier()
    inter_inv, br_inv, _ws_inv = _build_interactor(
        client=client_inv,
        store=store_inv,
        ctx=_CountingContext(),
        verifier=verifier_inv,
    )
    await inter_inv.run_once(respect_role_gate=True, dry_run=False)
    assert store_inv.records[880801]["visibility_status"] == "shadow_hidden"
    assert br_inv.writeback_calls == []
    assert verifier_inv.scheduled == []

    # 2. Reconciled reply probe already returns state=17 -> shadow_hidden + no false writeback
    item_rec = _make_item(rpid=880802, root_id=770802, feed_kind="reply")
    client_rec = _FakeCommentClient(
        [item_rec],
        reconcile_result={
            "checked": True,
            "found": True,
            "rpid": 990802,
            "matched_text": "已发上但被阿瓦隆隐藏",
            "remote_state": 17,
        },
    )
    store_rec = _RichStore()
    verifier_rec = _FakeVerifier()
    inter_rec, br_rec, _ws_rec = _build_interactor(
        client=client_rec,
        store=store_rec,
        ctx=_CountingContext(),
        verifier=verifier_rec,
    )
    await inter_rec._save_pending_reconcile(
        {
            880802: {
                "rpid": 880802,
                "oid": 100500,
                "reply_type": 1,
                "root_id": 770802,
                "parent_id": 880802,
                "reply_text": "已发上但被阿瓦隆隐藏",
                "reason": "timeout",
                "provider_used": "chat-p1",
                "created_at": 1_760_000_100.0,
            }
        }
    )
    await inter_rec.run_once(respect_role_gate=True, dry_run=False)
    assert store_rec.records[880802]["visibility_status"] == "shadow_hidden"
    assert store_rec.records[880802]["remote_state"] == 17
    assert br_rec.writeback_calls == []
    assert verifier_rec.scheduled == []

    # 3. CancelledError during preflight inspect_target_comment must propagate untouched
    item_can = _make_item(rpid=880803, root_id=0)
    client_can = _FakeCommentClient([item_can], inspect_result=asyncio.CancelledError())
    inter_can, _br_can, _ws_can = _build_interactor(
        client=client_can,
        store=_RichStore(),
        ctx=_CountingContext(),
        verifier=_FakeVerifier(),
    )
    with pytest.raises(asyncio.CancelledError):
        await inter_can.run_once(respect_role_gate=True, dry_run=False)

