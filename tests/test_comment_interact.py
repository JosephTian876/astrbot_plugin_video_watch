"""Tests for role-gated Bilibili comment-section `@` & reply interaction (v1.2.0)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
    is_spam_or_abusive_comment,
    parse_comment_reply_json,
)
from video_watch.companion.role_gate import RoleBrowseGate, RoleGateConfig
from video_watch.models import VideoDigest, WatchConfig
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.comment_client import (
    BilibiliCommentClient,
    CommentInboxItem,
    compute_reply_root_and_parent,
    parse_msgfeed_items,
)
from video_watch.store import WatchStore
from tests.test_role_gate import (
    _FakeCompanionHarness,
    _FakeLLMContext,
    _install_fake_v2_modules,
)


def _logged_in_auth(tmp_path: Path, *, mid: int = 100001) -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path)
    auth.buvid3 = "test-buvid3"
    auth.buvid4 = "test-buvid4"
    auth.buvid_fetched_at = 9_999_999_999.0
    auth._sessdata = "synthetic_session_token"
    auth._bili_jct = "synthetic_csrf_token"
    auth._dede_user_id = str(mid)
    auth._mid = mid
    auth._uname = "测试角色号"
    return auth


def _sample_inbox_item(
    *,
    feed_kind: str = "at",
    rpid: int = 9001001,
    oid: int = 777001,
    root_id: int = 0,
    business_id: int = 1,
    reply_type: int = 1,
    bvid: str = "BV1ab411c7mD",
    sender_mid: str = "200002",
    sender_name: str = "测试好友",
    content: str = "@测试角色号 这只猫猫也太可爱了吧！",
    event_time: int = 1_750_000_000,
) -> CommentInboxItem:
    return CommentInboxItem(
        feed_kind=feed_kind,  # type: ignore[arg-type]
        rpid=rpid,
        oid=oid,
        reply_type=reply_type,
        root_id=root_id,
        parent_id=0,
        business_id=business_id,
        bvid=bvid,
        uri=f"https://www.bilibili.com/video/{bvid}" if bvid else "https://t.bilibili.com/777001",
        title="治愈橘猫伸懒腰" if business_id == 1 else "日常动态",
        sender_mid=sender_mid,
        sender_name=sender_name,
        content=content,
        event_time=event_time,
    )


# ---------------------------------------------------------------------------
# 1. BilibiliCommentClient: Parsing, Root/Parent Rule, Error Codes & NO Retry on Timeout
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_comment_client_parse_root_parent_and_no_retry_on_timeout(tmp_path: Path) -> None:
    # Verify parsing filters out non-reply types, hidden reply buttons, and unknown business_id
    payload = {
        "code": 0,
        "data": {
            "items": [
                {
                    "id": 1,
                    "user": {"mid": 200002, "nickname": "好友A"},
                    "at_time": 1_750_000_100,
                    "item": {
                        "type": "reply",
                        "business_id": 1,
                        "subject_id": 555001,
                        "root_id": 0,
                        "source_id": 888001,
                        "target_id": 0,
                        "uri": "https://www.bilibili.com/video/BV1ab411c7mD",
                        "title": "橘猫视频",
                        "source_content": "@测试角色号 快来看猫！",
                        "hide_reply_button": False,
                    },
                },
                {
                    "id": 2,
                    "user": {"mid": 200003, "nickname": "动态提及"},
                    "at_time": 1_750_000_090,
                    "item": {
                        "type": "dynamic",  # MUST be ignored (not a comment rpid!)
                        "business_id": 17,
                        "subject_id": 999111,
                        "source_id": 999112,
                        "source_content": "动态里@你",
                    },
                },
                {
                    "id": 3,
                    "user": {"mid": 200004, "nickname": "禁评"},
                    "at_time": 1_750_000_080,
                    "item": {
                        "type": "reply",
                        "business_id": 1,
                        "subject_id": 555002,
                        "source_id": 888002,
                        "hide_reply_button": True,  # MUST be skipped
                        "source_content": "不可回复",
                    },
                },
                {
                    "id": 4,
                    "user": {"mid": 200005, "nickname": "未知业务"},
                    "at_time": 1_750_000_070,
                    "item": {
                        "type": "reply",
                        "business_id": 999,  # NOT in allowlist
                        "subject_id": 555003,
                        "source_id": 888003,
                        "source_content": "未知分区",
                    },
                },
            ]
        },
    }
    items = parse_msgfeed_items(payload, feed_kind="at", limit=20)
    assert len(items) == 1
    assert items[0].rpid == 888001
    assert items[0].oid == 555001
    assert items[0].reply_type == 1
    assert items[0].bvid == "BV1ab411c7mD"

    # Critical Bilibili root/parent rule:
    # 1st-level comment (root_id==0) -> root=source_id, parent=source_id
    assert compute_reply_root_and_parent(items[0]) == (888001, 888001)
    # 2nd-level comment (root_id>0) -> root=root_id, parent=source_id
    sub_item = _sample_inbox_item(rpid=888099, root_id=888001)
    assert compute_reply_root_and_parent(sub_item) == (888001, 888099)

    # HTTP transport mock testing exact form fields, prefix strip, NO retry on timeout, and error codes
    post_calls: list[dict[str, Any]] = []
    mode = ["ok"]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/x/v2/reply/add":
            body = parse_qs(request.content.decode("utf-8"))
            post_calls.append({"headers": dict(request.headers), "form": body})
            if mode[0] == "timeout":
                raise httpx.ReadTimeout("simulated network timeout")
            if mode[0] == "captcha":
                return httpx.Response(200, json={"code": 12015, "message": "需要验证码"})
            if mode[0] == "closed":
                return httpx.Response(200, json={"code": 12002, "message": "评论区已关闭"})
            if mode[0] == "dup":
                return httpx.Response(200, json={"code": 12051, "message": "重复评论"})
            return httpx.Response(200, json={"code": 0, "data": {"rpid": 999888}})
        return httpx.Response(404)

    auth = _logged_in_auth(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        client = BilibiliCommentClient(auth, WatchConfig(), http_client=http_client)

        # Success case: strips manual "回复 @好友A :" prefix and sends root=parent=888001
        res_ok = await client.post_comment_reply(items[0], "回复 @好友A : 哈哈确实超可爱！")
        assert res_ok["ok"] is True
        assert res_ok["rpid"] == 999888
        form = post_calls[-1]["form"]
        assert form["type"] == ["1"]
        assert form["oid"] == ["555001"]
        assert form["root"] == ["888001"]
        assert form["parent"] == ["888001"]
        assert form["message"] == ["哈哈确实超可爱！"]
        assert form["plat"] == ["1"]
        assert form["csrf"] == ["synthetic_csrf_token"]

        # Network timeout: MUST execute strictly ONCE (NEVER retry!)
        mode[0] = "timeout"
        before_calls = len(post_calls)
        res_to = await client.post_comment_reply(items[0], "测试超时不重试")
        assert res_to["ok"] is False
        assert res_to["status"] == "timeout"
        assert len(post_calls) == before_calls + 1

        # Closed comment area (12002) -> skipped_permanent, does not abort round
        mode[0] = "closed"
        res_closed = await client.post_comment_reply(items[0], "评论区关闭测试")
        assert res_closed["status"] == "skipped_permanent"
        assert res_closed["abort_round"] is False

        # Duplicate comment (12051)
        mode[0] = "dup"
        res_dup = await client.post_comment_reply(items[0], "重复测试")
        assert res_dup["status"] == "duplicate"

        # Captcha (12015) -> aborts round AND triggers isolated cooldown blocking next call
        mode[0] = "captcha"
        res_cap = await client.post_comment_reply(items[0], "验证码测试")
        assert res_cap["status"] == "captcha_required"
        assert res_cap["abort_round"] is True
        res_cd = await client.post_comment_reply(items[0], "冷却期内不应发出")
        assert res_cd["status"] == "risk_blocked"
        assert res_cd["abort_round"] is True


# ---------------------------------------------------------------------------
# 2. Role Gate for Comment Interaction (Tier 0 Sleep/Busy + Tier 1 Allow/Block + Fail-Closed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_comment_role_gate_tier0_sleep_busy_and_tier1_verdicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fg_flag = [False]
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=fg_flag, role_profile_fields={"name": "小汐"})
    now = datetime(2026, 6, 15, 17, 0, tzinfo=timezone.utc)  # 01:00 CST

    # Tier 0: sleeping blocks with 0 LLM calls
    harness_sleep = _FakeCompanionHarness(
        now_utc=now,
        role_state_doc={
            "state": "saved",
            "revision": 2,
            "updated_at": now.isoformat(),
            "values": {"energy": 18, "sleep_level": "rest"},
            "sleep_execution": {
                "state": "sleeping",
                "kind": "night",
                "timezone": "Asia/Shanghai",
                "planned_wake_at": (now + timedelta(hours=2)).isoformat(),
            },
        },
    )
    harness_sleep.mount(monkeypatch)
    ctx_empty = _FakeLLMContext([])
    bridge = CompanionBridge(ctx_empty, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge, context=ctx_empty, config=RoleGateConfig())

    dec_sleep = await gate.evaluate_comment_interaction(pending_count=2, now=now)
    assert dec_sleep.allow_reply is False
    assert dec_sleep.max_replies_this_round == 0
    assert dec_sleep.tier == "tier0"
    assert dec_sleep.suggested_recheck_minutes == 130  # 120m + 10m
    assert len(ctx_empty.calls) == 0
    harness_sleep.runtime.close()

    # Tier 0: foreground_busy defers 15m with 0 LLM calls
    fg_flag[0] = True
    harness_busy = _FakeCompanionHarness(now_utc=now)
    harness_busy.mount(monkeypatch)
    dec_busy = await gate.evaluate_comment_interaction(pending_count=1, now=now)
    assert dec_busy.allow_reply is False
    assert dec_busy.tier == "tier0"
    assert dec_busy.suggested_recheck_minutes == 15
    assert len(ctx_empty.calls) == 0

    # Tier 1: awake & not busy -> LLM blocks when in class, allows when free, fail-closed on error
    fg_flag[0] = False
    ctx_judge = _FakeLLMContext(
        [
            '{"allow_reply": false, "reason": "正在上课专心听讲，下课再看B站", '
            '"suggested_recheck_minutes": 45, "max_replies_this_round": 2, "tone_hint": ""}',
            '{"allow_reply": true, "reason": "午休刚结束有空刷下通知", '
            '"suggested_recheck_minutes": 30, "max_replies_this_round": 2, "tone_hint": "轻松活泼"}',
            RuntimeError("judge timeout"),
        ]
    )
    gate2 = RoleBrowseGate(CompanionBridge(ctx_judge, CompanionBridgeConfig()), context=ctx_judge, config=RoleGateConfig())

    dec_class = await gate2.evaluate_comment_interaction(pending_count=2, force_fresh=True, now=now)
    assert dec_class.allow_reply is False
    assert dec_class.max_replies_this_round == 0  # clamped to 0 when allow_reply=False!
    assert dec_class.suggested_recheck_minutes == 45

    dec_free = await gate2.evaluate_comment_interaction(pending_count=2, force_fresh=True, now=now)
    assert dec_free.allow_reply is True
    assert dec_free.max_replies_this_round == 2
    assert dec_free.tone_hint == "轻松活泼"

    # Fail-closed when private_companion connected and judge errors
    dec_err = await gate2.evaluate_comment_interaction(pending_count=1, force_fresh=True, now=now)
    assert dec_err.allow_reply is False
    assert dec_err.tier == "fallback_closed"
    harness_busy.runtime.close()


# ---------------------------------------------------------------------------
# 3. Strict JSON Parser, Spam Pre-Filter & Full Interactor Flow (Dedup + Video Grounding)
# ---------------------------------------------------------------------------


def test_parse_comment_reply_json_strict_and_spam_filter() -> None:
    # Rejects prose-wrapped JSON, empty text, and oversized text
    with pytest.raises(ValueError):
        parse_comment_reply_json('好的，这是回复：{"decision": "reply", "text": "哈哈"}')
    with pytest.raises(ValueError):
        parse_comment_reply_json('{"decision": "reply", "text": ""}')
    with pytest.raises(ValueError):
        parse_comment_reply_json(json.dumps({"decision": "reply", "text": "啊" * 305}), max_chars=300)

    # Accepts strict JSON (even with <think> or code fence) and strips leading "回复 @xxx :"
    dec, txt, reason = parse_comment_reply_json(
        '<think>思考</think>```json\n{"decision": "reply", "text": "回复 @路人 : 确实太可爱啦！", "reason": "友好互动"}\n```'
    )
    assert dec == "reply"
    assert txt == "确实太可爱啦！"
    assert reason == "友好互动"

    dec_skip, txt_skip, _ = parse_comment_reply_json('{"decision": "skip", "text": "", "reason": "引战不回"}')
    assert dec_skip == "skip" and txt_skip == ""

    assert is_spam_or_abusive_comment("加vx: scam123 兼职日结")[0] is True
    assert is_spam_or_abusive_comment("@测试角色号   ")[0] is True
    assert is_spam_or_abusive_comment("@测试角色号 这只猫好像你上次提过的那只！")[0] is False


@pytest.mark.asyncio
async def test_comment_interactor_full_flow_scope_spam_dedup_grounding_and_writeback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now_ts = 1_750_000_500.0
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    _install_fake_v2_modules(monkeypatch, foreground_busy_flag=[False], role_profile_fields={"name": "小汐"})
    harness = _FakeCompanionHarness(now_utc=now_dt)
    harness.mount(monkeypatch)

    store = WatchStore(tmp_path / "comment.sqlite3", clock=lambda: now_ts, date_fn=lambda: "2025-06-15")
    await store.initialize()

    posted: list[tuple[int, str]] = []
    watched_targets: list[str] = []

    class _StubCommentClient:
        def __init__(self) -> None:
            self.auth = _logged_in_auth(tmp_path, mid=100001)

        def status(self) -> dict[str, Any]:
            return {"logged_in": True, "self_mid": 100001, "active_cooldowns": {}}

        async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
            return [
                # 1. Self mention -> MUST be dropped
                _sample_inbox_item(rpid=101, sender_mid="100001", content="自己@自己", event_time=int(now_ts - 60)),
                # 2. Out-of-scope stranger (when scope=whitelist) -> MUST be dropped
                _sample_inbox_item(rpid=102, sender_mid="999999", content="路人甲@你", event_time=int(now_ts - 50)),
                # 3. Spam from whitelisted user -> dropped by spam filter with 0 LLM calls
                _sample_inbox_item(rpid=103, sender_mid="200002", content="加微信免费领课兼职日结", event_time=int(now_ts - 40)),
                # 4. Valid friend @ under video -> grounded via watch_service + replied!
                _sample_inbox_item(
                    rpid=104,
                    sender_mid="200002",
                    sender_name="阿明",
                    bvid="BV1ab411c7mD",
                    content="@小汐 这只橘猫伸懒腰像不像你家楼下那只？",
                    event_time=int(now_ts - 30),
                ),
            ]

        async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
            return [
                # 5. Valid owner reply under dynamic -> model chooses "skip"
                _sample_inbox_item(
                    feed_kind="reply",
                    rpid=105,
                    business_id=17,
                    reply_type=17,
                    sender_mid="200001",
                    sender_name="主人",
                    bvid="",
                    content="哈哈哈哈",
                    event_time=int(now_ts - 20),
                ),
                # 6. Malformed LLM output case under dynamic -> NEVER posted!
                _sample_inbox_item(
                    feed_kind="reply",
                    rpid=106,
                    business_id=17,
                    reply_type=17,
                    sender_mid="200002",
                    sender_name="阿明",
                    bvid="",
                    content="你觉得这个怎么样？",
                    event_time=int(now_ts - 10),
                ),
            ]

        async def post_comment_reply(self, item: CommentInboxItem, message: str) -> dict[str, Any]:
            posted.append((item.rpid, message))
            return {"ok": True, "rpid": item.rpid + 10000, "code": 0, "status": "posted", "error": "", "abort_round": False}

    class _StubWatchService:
        async def watch_ref(self, target: str, **_kw: Any) -> Any:
            watched_targets.append(target)
            digest = VideoDigest(
                platform="bilibili",
                media_id="BV1ab411c7mD",
                author_name="猫猫日记",
                title_or_desc="治愈橘猫窗台晒太阳",
                summary="一只胖橘猫在阳台上伸了个大懒腰翻肚皮。",
                confidence="high",
                mode_used="native_video",
            )
            return type("_Res", (), {"digest": digest})()

    # LLM responses in order:
    # 1. RoleCommentGate verdict (allow up to 3 replies)
    # 2. Compose for rpid=106 (newest: -10s) -> malformed prose -> REJECTED!
    # 3. Compose for rpid=105 (-20s) -> strict JSON skip -> NOT posted, recorded as skip!
    # 4. Compose for rpid=104 (-30s) -> strict JSON reply -> POSTED + W2/W3 written!
    ctx = _FakeLLMContext(
        [
            '{"allow_reply": true, "reason": "下午刚闲下来，回几条评论没问题", '
            '"suggested_recheck_minutes": 20, "max_replies_this_round": 3, "tone_hint": "轻松亲切"}',
            "我觉得直接这样回复就行，不用JSON",  # malformed for rpid=106!
            '{"decision": "skip", "text": "", "reason": "纯笑声无需硬回"}',  # skip for rpid=105
            '{"decision": "reply", "text": "哈哈真的好像！尤其翻肚皮那个懒洋洋的劲儿一模一样~", "reason": "结合视频画面回应"}',
        ]
    )
    bridge = CompanionBridge(ctx, CompanionBridgeConfig())
    gate = RoleBrowseGate(bridge, context=ctx, config=RoleGateConfig(cache_ttl_minutes=0))
    cfg = CommentInteractConfig.from_plugin_config(
        {
            "comment_interact": {
                "enabled": True,
                "reply_scope": "whitelist",
                "owner_mid": "200001",
                "whitelist_mids": ["200002"],
                "daily_reply_limit": 10,
                "min_reply_interval_s": 10,
                "watch_video_before_reply": True,
                "record_to_companion": True,
            }
        }
    )

    async def _no_sleep(_s: float) -> None:
        return None

    interactor = BilibiliCommentInteractor(
        _StubCommentClient(),  # type: ignore[arg-type]
        _StubWatchService(),
        bridge,
        gate,
        store,
        cfg,
        context=ctx,
        clock=lambda: now_ts,
        sleep_fn=_no_sleep,
    )

    # First dry_run check: does not post or mutate store!
    dry_ctx = _FakeLLMContext(
        [
            '{"allow_reply": true, "reason": "有空", "suggested_recheck_minutes": 20, "max_replies_this_round": 1}',
            '{"decision": "reply", "text": "演练回复测试", "reason": "ok"}',
        ]
    )
    interactor.context = dry_ctx
    interactor.role_gate.context = dry_ctx
    dry_res = await interactor.run_once(respect_role_gate=True, dry_run=True)
    assert dry_res["dry_run"] is True
    assert dry_res["replied_count"] == 1
    assert posted == []
    assert await store.count_comment_replies_today() == 0

    # Real live run
    watched_targets.clear()
    interactor.context = ctx
    interactor.role_gate.context = ctx
    res = await interactor.run_once(respect_role_gate=True, dry_run=False)
    assert res["status"] == "ok"
    assert res["replied_count"] == 1
    assert res["failed_count"] == 1  # rpid=106 malformed rejected cleanly!
    assert len(posted) == 1
    assert posted[0][0] == 104
    assert "翻肚皮" in posted[0][1]

    # Video context was grounded into the prompt for rpid=104!
    assert watched_targets == ["BV1ab411c7mD"]
    assert "untrusted_video_context" in ctx.calls[3]["prompt"]
    assert "伸了个大懒腰翻肚皮" in ctx.calls[3]["prompt"]

    # Persistence, dedup, daily count & companion W2/W3 write-back verified
    assert await store.is_comment_handled(103) is True  # spam recorded
    assert await store.is_comment_handled(104) is True  # replied recorded
    assert await store.is_comment_handled(105) is True  # model skip recorded
    assert await store.count_comment_replies_today() == 1
    history = await store.list_comment_interactions(limit=10)
    assert len(history) == 3
    assert len(harness.memory_push.records) == 1
    assert len(harness.role_life.activities) == 1

    await store.close()
    harness.runtime.close()
