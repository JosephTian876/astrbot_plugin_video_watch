"""Integration & unit tests for Stage 1B Bilibili risk-hub companion linkage (#773).

Covers:
- BilibiliCommentInteractor: emergency read-only, account cooldown, adaptive polling floor & relax,
  non-owner 24h per-video (<=2) & per-user (<=3) rate limits + owner exemption, outbound bare-URL
  stripping & Dice repetition guard, global SQLite atomic write budget (reserve / refund on fail /
  retain on uncertain timeout), and T+0 state=17 shadow_hidden streak auto-pause + mid-round abort.
- ProactiveBrowseOrchestrator (`share_via_bili_comment_at` & `comment_at_owner_from_chat`):
  emergency read-only, account cooldown, 1800s minimum inter-comment-@ cooldown, outbound URL strip
  & Dice dedup, atomic write budget (refund vs retain), and T+0 reply_state=17 / reply_invisible
  reporting to BilibiliRiskHub.
- RoleBrowseGate: standalone-only local quiet hours (including cross-midnight windows) without
  overriding live `private_companion` sleep/role state when companion is connected.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
)
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.role_gate import (
    RoleBrowseGate,
    RoleContextSnapshot,
    RoleGateConfig,
)
from video_watch.models import VideoDigest, VideoMedia, WatchConfig
from video_watch.providers.bilibili.comment_client import CommentInboxItem
from video_watch.providers.bilibili.risk_hub import BilibiliRiskHub
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Lightweight Fakes (Clean-Room, Zero Network)
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1_760_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _FakeAuth:
    def __init__(self, *, logged_in: bool = True, self_mid: int = 999000) -> None:
        self._logged_in = logged_in
        self.self_mid = self_mid
        self.csrf = "fake_csrf_token"

    def is_logged_in(self) -> bool:
        return self._logged_in


class _FakeCommentClient:
    def __init__(
        self,
        *,
        at_items: list[CommentInboxItem] | None = None,
        reply_items: list[CommentInboxItem] | None = None,
        post_results: list[dict[str, Any]] | None = None,
        logged_in: bool = True,
        self_mid: int = 999000,
    ) -> None:
        self.auth = _FakeAuth(logged_in=logged_in, self_mid=self_mid)
        self.at_items = list(at_items or [])
        self.reply_items = list(reply_items or [])
        self.post_results = list(post_results or [])
        self.feed_calls = 0
        self.posted_replies: list[dict[str, Any]] = []
        self.posted_video_comments: list[dict[str, Any]] = []

    def status(self) -> dict[str, Any]:
        return {"logged_in": self.auth.is_logged_in(), "active_cooldowns": {}}

    async def fetch_at_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        self.feed_calls += 1
        return list(self.at_items[:limit])

    async def fetch_reply_feed(self, limit: int = 20) -> list[CommentInboxItem]:
        self.feed_calls += 1
        return list(self.reply_items[:limit])

    async def inspect_target_comment(self, **_kwargs: Any) -> dict[str, Any]:
        return {"checked": True, "visible": True, "code": 0, "remote_state": 0, "reason": "ok"}

    async def post_comment_reply(
        self,
        item: CommentInboxItem,
        message: str,
        *,
        bvid: str = "",
    ) -> dict[str, Any]:
        self.posted_replies.append({"rpid": item.rpid, "oid": item.oid, "message": message, "bvid": bvid})
        if self.post_results:
            return dict(self.post_results.pop(0))
        return {
            "ok": True,
            "rpid": 800000 + len(self.posted_replies),
            "code": 0,
            "status": "posted",
            "reply_state": 0,
            "reply_invisible": False,
            "reply_folded": False,
            "root_rpid": item.root_id or item.rpid,
        }

    async def post_video_comment(
        self,
        *,
        oid: int,
        message: str,
        reply_type: int = 1,
        uri: str = "",
        bvid: str = "",
        at_name_to_mid: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        self.posted_video_comments.append(
            {
                "oid": oid,
                "message": message,
                "reply_type": reply_type,
                "uri": uri,
                "bvid": bvid,
                "at_name_to_mid": dict(at_name_to_mid or {}),
            }
        )
        if self.post_results:
            return dict(self.post_results.pop(0))
        return {
            "ok": True,
            "rpid": 900000 + len(self.posted_video_comments),
            "code": 0,
            "status": "posted",
            "at_verified_in_response": True,
            "reply_state": 0,
            "reply_invisible": False,
            "reply_folded": False,
        }


class _FakeBridge:
    def __init__(self, *, companion_connected: bool = False, sleeping: bool = False) -> None:
        self.companion_connected = companion_connected
        self.sleeping = sleeping
        self.writebacks: list[tuple[int, str]] = []

    def discover_api(self) -> tuple[Any, str, str]:
        if self.companion_connected:
            return object(), "fake", "7.5.2"
        return None, "none", ""

    async def collect_role_context_snapshot(self, **_kwargs: Any) -> RoleContextSnapshot:
        if not self.companion_connected:
            return RoleContextSnapshot(companion_connected=False)
        return RoleContextSnapshot(
            companion_connected=True,
            sleep_execution={"state": "sleeping" if self.sleeping else "awake"},
            chat_context={"foreground_busy": False},
            role_state={"mood": "relaxed", "location": "room"},
        )

    async def resolve_slot_provider_id_async(self, *_args: Any, **_kwargs: Any) -> tuple[str, str]:
        return "fake_provider", "conversation"

    async def resolve_persona_prompt_for_umo_async(self, **_kwargs: Any) -> tuple[str, str]:
        return "自然随和的B站用户", "小星"

    async def record_comment_interaction_to_companion(self, item: Any, reply_text: str, **_kwargs: Any) -> None:
        self.writebacks.append((int(item.rpid), str(reply_text)))


class _FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def llm_generate(self, **_kwargs: Any) -> Any:
        self.calls += 1
        text = self.responses.pop(0) if self.responses else '{"decision":"reply","text":"哈哈哈确实有意思","reason":"ok"}'
        return SimpleNamespace(completion_text=text, raw_completion=None)


class _AllowAllRoleGate:
    async def evaluate_comment_interaction(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            allow_reply=True,
            max_replies_this_round=5,
            suggested_recheck_minutes=15,
            tone_hint="自然轻松",
            snapshot_summary={},
            to_dict=lambda: {"allow_reply": True},
        )


def _inbox_item(
    *,
    rpid: int,
    oid: int = 1001,
    sender_mid: str = "20001",
    sender_name: str = "路人甲",
    content: str = "这个视频好有意思啊",
    bvid: str = "BV1testRisk01",
    event_time: int = 1_760_000_000,
) -> CommentInboxItem:
    return CommentInboxItem(
        feed_kind="at",
        rpid=rpid,
        oid=oid,
        reply_type=1,
        root_id=0,
        parent_id=0,
        business_id=1,
        bvid=bvid,
        uri=f"https://www.bilibili.com/video/{bvid}",
        title="测试视频标题",
        sender_mid=sender_mid,
        sender_name=sender_name,
        content=content,
        event_time=event_time,
    )


def _sample_digest(bvid: str, *, score: float = 9.0, title: str = "高分测试视频") -> VideoDigest:
    return VideoDigest(
        platform="bilibili",
        media_id=bvid,
        media_key=f"bilibili:{bvid}",
        media_type="video",
        title_or_desc=title,
        author_name="测试UP",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        summary="画面精致、节奏轻快的宝藏短片。",
        impression="这段转场做得太丝滑了，推荐看看。",
        taste_reason="美术和节奏都很对胃口",
        self_score=score,
        confidence="high",
        mode_used="keyframes+subtitles",
        cacheable=True,
    )


async def _no_sleep(_sec: float) -> None:
    return None


# ---------------------------------------------------------------------------
# 1. BilibiliCommentInteractor + BilibiliRiskHub + WatchStore Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_comment_interact_emergency_read_only_and_risk_cooldown_skip_before_poll(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_ro.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(store=store, clock=clock, mono_clock=clock)
        await hub.set_emergency_read_only(True, reason="手动开启紧急只读", triggered_by="manual")

        client = _FakeCommentClient(at_items=[_inbox_item(rpid=101, event_time=int(clock.now))])
        ctx = _FakeContext(['{"decision":"reply","text":"测试回复","reason":"ok"}'])
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(enabled=True, reply_scope="all", watch_video_before_reply=False),
            context=ctx,
            clock=clock,
            sleep_fn=_no_sleep,
            risk_hub=hub,
        )

        res_ro = await interactor.run_once(respect_role_gate=False)
        assert res_ro["status"] == "emergency_read_only"
        assert client.feed_calls == 0
        assert ctx.calls == 0
        assert len(client.posted_replies) == 0

        # Disable read-only, trigger account cooldown via -509
        await hub.set_emergency_read_only(False, reason="恢复", triggered_by="manual")
        await hub.record_risk_event("comment_poll", -509, detail="rate_limited", channel="comment_poll")

        res_cd = await interactor.run_once(respect_role_gate=False)
        assert res_cd["status"] == "risk_cooldown"
        assert res_cd["cooldown_remaining_s"] > 0
        assert client.feed_calls == 0
        assert ctx.calls == 0
        assert len(client.posted_replies) == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_comment_interact_outbound_url_strip_and_dice_duplicate_guard(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_outbound.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(store=store, clock=clock, mono_clock=clock)
        # Seed a recent outbound reply for Dice duplicate detection
        await store.record_comment_interaction(
            9001,
            oid=500,
            bvid="BV1seed00001",
            sender_mid="11111",
            reply_text="这个猫猫打翻牛奶的慢动作镜头也太好笑了哈哈",
            decision="reply",
            created_at=clock.now - 120.0,
        )

        items = [
            _inbox_item(rpid=201, oid=601, sender_mid="30001", event_time=int(clock.now)),
            _inbox_item(rpid=202, oid=602, sender_mid="30002", event_time=int(clock.now) - 1),
            _inbox_item(rpid=203, oid=603, sender_mid="30003", event_time=int(clock.now) - 2),
        ]
        client = _FakeCommentClient(at_items=items)
        ctx = _FakeContext(
            [
                # 1. Contains bare URL -> should be stripped and remaining clean text posted
                '{"decision":"reply","text":"看这里 https://bad.example.com/promo 这个转场剪辑太丝滑啦","reason":"ok"}',
                # 2. Only a bare URL -> empty after strip -> skipped without posting
                '{"decision":"reply","text":"https://bad.example.com/only-link","reason":"ok"}',
                # 3. Near-duplicate of seeded reply (Dice >= 0.72) -> skipped without posting
                '{"decision":"reply","text":"这个猫猫打翻牛奶的慢动作镜头真的太好笑了哈哈","reason":"ok"}',
            ]
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(
                enabled=True,
                reply_scope="all",
                watch_video_before_reply=False,
                min_reply_interval_s=10,
            ),
            context=ctx,
            clock=clock,
            sleep_fn=_no_sleep,
            risk_hub=hub,
        )

        res = await interactor.run_once(respect_role_gate=False)
        assert res["replied_count"] == 1
        assert res["skipped_count"] == 2
        assert len(client.posted_replies) == 1
        assert "http" not in client.posted_replies[0]["message"].lower()
        assert "这个转场剪辑太丝滑啦" in client.posted_replies[0]["message"]

        by_rpid = {it["rpid"]: it for it in res["items"]}
        assert by_rpid[202]["decision"] == "skip"
        assert "outbound_guard:" in by_rpid[202]["reason"]
        assert by_rpid[203]["decision"] == "skip"
        assert "duplicate_similarity" in by_rpid[203]["reason"]

        # Only 1 write budget slot was consumed (rejected replies never touched budget)
        snap = await store.get_bili_write_budget_snapshot()
        assert snap["minute_used"] == 1
        assert snap["day_used"] == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_comment_interact_non_owner_target_rate_limits_and_owner_exemption(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_target_cap.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(store=store, clock=clock, mono_clock=clock)
        # Video oid=7001 already has 2 replies in 24h -> 3rd non-owner reply on oid=7001 must skip
        for rpid in (701, 702):
            await store.record_comment_interaction(
                rpid,
                oid=7001,
                sender_mid=f"500{rpid}",
                reply_text=f"不同文案一{rpid}",
                decision="reply",
                created_at=clock.now - 300.0,
            )
        # Non-owner user 60001 already has 3 replies across distinct videos -> 4th must skip
        for idx, oid_val in enumerate((8001, 8002, 8003), start=1):
            await store.record_comment_interaction(
                800 + idx,
                oid=oid_val,
                sender_mid="60001",
                reply_text=f"跨视频历史回复内容{idx}",
                decision="reply",
                created_at=clock.now - 600.0,
            )

        items = [
            # Non-owner on oid=7001 (hits video_24h 2/2)
            _inbox_item(rpid=901, oid=7001, sender_mid="77777", event_time=int(clock.now)),
            # Non-owner user 60001 on new oid=9999 (hits user_24h 3/3)
            _inbox_item(rpid=902, oid=9999, sender_mid="60001", event_time=int(clock.now) - 1),
            # Owner mid=123456 on oid=7001 -> EXEMPT, must be allowed to reply!
            _inbox_item(rpid=903, oid=7001, sender_mid="123456", sender_name="主人", event_time=int(clock.now) - 2),
        ]
        client = _FakeCommentClient(at_items=items)
        ctx = _FakeContext(['{"decision":"reply","text":"收到啦，我马上再仔细看看这段镜头！","reason":"owner"}'])
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(
                enabled=True,
                reply_scope="all",
                owner_mid="123456",
                watch_video_before_reply=False,
            ),
            context=ctx,
            clock=clock,
            sleep_fn=_no_sleep,
            risk_hub=hub,
        )

        res = await interactor.run_once(respect_role_gate=False)
        assert res["skipped_count"] == 2
        assert res["replied_count"] == 1
        assert ctx.calls == 1  # Zero LLM calls wasted on rate-limited non-owner items
        assert [p["rpid"] for p in client.posted_replies] == [903]

        by_rpid = {it["rpid"]: it for it in res["items"]}
        assert "target_rate_limit:video_24h" in by_rpid[901]["reason"]
        assert "target_rate_limit:user_24h" in by_rpid[902]["reason"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_comment_interact_write_budget_refund_vs_uncertain_retain_and_exhaustion(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_budget.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(
            store=store,
            config={"write_max_per_minute": 1, "write_max_per_day": 10},
            clock=clock,
            mono_clock=clock,
        )

        # Item 1: definite API failure -> slot MUST be refunded so Item 2 can proceed
        # Item 2: uncertain timeout -> slot MUST NOT be refunded (retained!), so Item 3 hits budget cap
        items = [
            _inbox_item(rpid=301, oid=3001, sender_mid="40001", event_time=int(clock.now)),
            _inbox_item(rpid=302, oid=3002, sender_mid="40002", event_time=int(clock.now) - 1),
            _inbox_item(rpid=303, oid=3003, sender_mid="40003", event_time=int(clock.now) - 2),
        ]
        client = _FakeCommentClient(
            at_items=items,
            post_results=[
                {"ok": False, "rpid": 0, "code": 12002, "status": "skipped_permanent", "uncertain": False, "error": "closed"},
                {"ok": False, "rpid": 0, "code": "timeout", "status": "timeout", "uncertain": True, "error": "read timeout"},
            ],
        )
        ctx = _FakeContext(
            [
                '{"decision":"reply","text":"第一条不重复的评论回复测试内容","reason":"ok"}',
                '{"decision":"reply","text":"第二条完全不同主题的回复测试文案","reason":"ok"}',
                '{"decision":"reply","text":"第三条应当因为写预算耗尽而暂缓发送","reason":"ok"}',
            ]
        )
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(enabled=True, reply_scope="all", watch_video_before_reply=False),
            context=ctx,
            clock=clock,
            sleep_fn=_no_sleep,
            risk_hub=hub,
        )

        res = await interactor.run_once(respect_role_gate=False)
        assert res["status"] == "write_budget_exhausted"
        # Item 1 posted & refunded; Item 2 posted & timed out (slot retained); Item 3 blocked before POST
        assert [p["rpid"] for p in client.posted_replies] == [301, 302]
        snap = await store.get_bili_write_budget_snapshot(max_per_minute=1, max_per_day=10)
        assert snap["minute_used"] == 1
        # Item 3 must NOT be permanently marked handled in replied_comments so next minute can retry it
        assert await store.is_comment_handled(303) is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_comment_interact_t0_shadow_hidden_streak_auto_pauses_and_halts_round(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_shadow.db", clock=clock)
    await store.initialize()
    alerts: list[tuple[str, str]] = []

    async def _on_alert(kind: str, message: str, _meta: dict[str, Any]) -> None:
        alerts.append((kind, message))

    try:
        hub = BilibiliRiskHub(
            store=store,
            config={"auto_pause_on_risk": True, "shadow_hidden_pause_threshold": 2},
            alert_callback=_on_alert,
            clock=clock,
            mono_clock=clock,
        )
        items = [
            _inbox_item(rpid=401, oid=4001, sender_mid="50001", bvid="BV1shd00001", event_time=int(clock.now)),
            _inbox_item(rpid=402, oid=4002, sender_mid="50002", bvid="BV1shd00002", event_time=int(clock.now) - 1),
            _inbox_item(rpid=403, oid=4003, sender_mid="50003", bvid="BV1shd00003", event_time=int(clock.now) - 2),
        ]
        client = _FakeCommentClient(
            at_items=items,
            post_results=[
                {"ok": True, "rpid": 8801, "code": 0, "status": "posted", "reply_state": 17, "reply_invisible": True, "root_rpid": 401},
                {"ok": True, "rpid": 8802, "code": 0, "status": "posted", "reply_state": 17, "reply_invisible": False, "root_rpid": 402},
                {"ok": True, "rpid": 8803, "code": 0, "status": "posted", "reply_state": 0, "reply_invisible": False, "root_rpid": 403},
            ],
        )
        ctx = _FakeContext(
            [
                '{"decision":"reply","text":"第一条关于科技测评的真实感想","reason":"ok"}',
                '{"decision":"reply","text":"第二条关于美食探店的不同回复","reason":"ok"}',
                '{"decision":"reply","text":"第三条不应被发送的音乐赏析评论","reason":"ok"}',
            ]
        )
        bridge = _FakeBridge()
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=bridge,  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(
                enabled=True,
                reply_scope="all",
                watch_video_before_reply=False,
                record_to_companion=True,
            ),
            context=ctx,
            clock=clock,
            sleep_fn=_no_sleep,
            risk_hub=hub,
        )

        res = await interactor.run_once(respect_role_gate=False)
        # After 2nd state=17, emergency_read_only auto-triggered and halted 3rd item!
        assert res["status"] == "emergency_read_only"
        assert [p["rpid"] for p in client.posted_replies] == [401, 402]
        assert len(bridge.writebacks) == 0  # shadow_hidden suppresses false companion writeback
        ro_on, ro_reason = hub.is_emergency_read_only()
        assert ro_on is True
        assert "仅自己可见" in ro_reason
        assert len(alerts) == 1
        assert alerts[0][0] == "shadow_hidden_streak"

        # Reset read-only and verify a normal T+0 state=0 reply (without verifier) resets streak to 0
        await hub.set_emergency_read_only(False, reason="manual_resume", triggered_by="manual")
        client2 = _FakeCommentClient(
            at_items=[_inbox_item(rpid=404, oid=4004, sender_mid="50004", bvid="BV1vis00004", event_time=int(clock.now))],
            post_results=[{"ok": True, "rpid": 8804, "code": 0, "status": "posted", "reply_state": 0, "reply_invisible": False, "root_rpid": 404}],
        )
        interactor.comment_client = client2  # type: ignore[assignment]
        ctx.responses = ['{"decision":"reply","text":"第四条公开可见的全新回复内容","reason":"ok"}']
        res2 = await interactor.run_once(respect_role_gate=False)
        assert res2["replied_count"] == 1
        assert hub._shadow_hidden_streak == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_comment_interact_loop_respects_adaptive_polling_floor_and_relaxes(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "ci_floor.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(store=store, clock=clock, mono_clock=clock)
        # Raise comment_poll floor above base 15m (900s) -> raise to step 7 (1200s)
        for _ in range(7):
            await hub._raise_polling_floor("comment_poll", now=clock.now)
        assert hub.effective_poll_interval("comment_poll", 900.0) == 1200.0

        # Advance 7 hours (> 6h clean threshold) so maybe_relax_polling_floor steps down once (1200 -> 900)
        clock.advance(7 * 3600.0)
        sleeps: list[float] = []

        async def _capture_sleep(sec: float) -> None:
            sleeps.append(sec)
            if len(sleeps) >= 2:
                interactor._running = False

        client = _FakeCommentClient(at_items=[])
        interactor = BilibiliCommentInteractor(
            comment_client=client,  # type: ignore[arg-type]
            watch_service=None,
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            role_gate=_AllowAllRoleGate(),  # type: ignore[arg-type]
            store=store,
            config=CommentInteractConfig(enabled=True, poll_interval_minutes=10, watch_video_before_reply=False),
            context=_FakeContext([]),
            clock=clock,
            sleep_fn=_capture_sleep,
            risk_hub=hub,
        )
        interactor._running = True
        await interactor._loop()

        # After 1 clean iteration, floor relaxed from 1200s -> 900s, and sleep >= 900s (> base 600s)
        assert len(sleeps) == 2
        assert sleeps[1] >= 900.0
        assert hub.effective_poll_interval("comment_poll", 600.0) == 900.0
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 2. ProactiveBrowseOrchestrator (`bili_comment_at`) + BilibiliRiskHub Tests
# ---------------------------------------------------------------------------


def _build_proactive_orch(
    *,
    store: WatchStore,
    comment_client: _FakeCommentClient,
    risk_hub: BilibiliRiskHub,
    clock: _FakeClock,
    verify_enabled: bool = False,
) -> ProactiveBrowseOrchestrator:
    pro_cfg = ProactiveConfig(
        enable_bili_comment_at_share=True,
        bili_comment_at_owner_mid="123456",
        bili_comment_at_owner_name="星海旅人",
        bili_comment_at_min_score=8.0,
        bili_comment_at_daily_limit=5,
        bili_comment_verify_enabled=verify_enabled,
        daily_share_limit=5,
    )
    bili_http = SimpleNamespace(
        fetch_media=lambda bvid, **_kw: asyncio.sleep(0, result=VideoMedia(platform="bilibili", media_id=bvid, aid=334455))
    )
    return ProactiveBrowseOrchestrator(
        http_transport=SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=SimpleNamespace(context=None),  # type: ignore[arg-type]
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        proactive_config=pro_cfg,
        bili_http_client=bili_http,  # type: ignore[arg-type]
        bili_comment_client=comment_client,
        risk_hub=risk_hub,
        clock=clock,
    )


@pytest.mark.asyncio
async def test_proactive_comment_at_emergency_ro_cooldown_and_1800s_min_interval(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "pro_at_cd.db", clock=clock)
    await store.initialize()
    try:
        hub = BilibiliRiskHub(store=store, clock=clock, mono_clock=clock)
        client = _FakeCommentClient()
        orch = _build_proactive_orch(store=store, comment_client=client, risk_hub=hub, clock=clock)

        d1 = _sample_digest("BV1proAt0001", title="视频一")
        m1 = VideoMedia(platform="bilibili", media_id="BV1proAt0001", aid=11101)
        d2 = _sample_digest("BV1proAt0002", title="视频二")
        m2 = VideoMedia(platform="bilibili", media_id="BV1proAt0002", aid=11102)

        # 1. Emergency read-only blocks immediately
        await hub.set_emergency_read_only(True, reason="测试只读", triggered_by="manual")
        r_ro = await orch.share_via_bili_comment_at(d1, media=m1, comment_text="这个摄影运镜太酷啦")
        assert r_ro.accepted is False
        assert r_ro.reason.startswith("emergency_read_only:")
        assert len(client.posted_video_comments) == 0

        # 2. Account cooldown blocks immediately
        await hub.set_emergency_read_only(False, reason="恢复", triggered_by="manual")
        await hub.record_risk_event("comment_at", -412, detail="risk", channel="comment_at")
        r_cd = await orch.share_via_bili_comment_at(d1, media=m1, comment_text="这个摄影运镜太酷啦")
        assert r_cd.accepted is False
        assert r_cd.reason.startswith("risk_cooldown:")
        assert len(client.posted_video_comments) == 0

        # 3. Clear cooldown -> 1st share succeeds; 2nd share 60s later hits 1800s min cooldown
        await hub.reset_all(clear_emergency_read_only=True)
        r1 = await orch.share_via_bili_comment_at(d1, media=m1, comment_text="这个摄影运镜太酷啦快来看看")
        assert r1.accepted is True
        assert len(client.posted_video_comments) == 1

        clock.advance(60.0)
        r2_early = await orch.share_via_bili_comment_at(d2, media=m2, comment_text="另一条完全不同的猫咪搞笑短片")
        assert r2_early.accepted is False
        assert r2_early.reason.startswith("comment_at_cooldown:")
        assert len(client.posted_video_comments) == 1

        # 4. After 1805s total elapsed, 2nd share succeeds
        clock.advance(1745.0)
        r2_ok = await orch.share_via_bili_comment_at(d2, media=m2, comment_text="另一条完全不同的猫咪搞笑短片")
        assert r2_ok.accepted is True
        assert len(client.posted_video_comments) == 2
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_proactive_comment_at_outbound_guard_budget_and_t0_state17_report(tmp_path: Path) -> None:
    clock = _FakeClock()
    store = WatchStore(tmp_path / "pro_at_s17.db", clock=clock)
    await store.initialize()
    alerts: list[str] = []

    async def _on_alert(kind: str, _msg: str, _meta: dict[str, Any]) -> None:
        alerts.append(kind)

    try:
        hub = BilibiliRiskHub(
            store=store,
            config={
                "auto_pause_on_risk": True,
                "shadow_hidden_pause_threshold": 1,
                "write_max_per_minute": 1,
                "write_max_per_day": 10,
            },
            alert_callback=_on_alert,
            clock=clock,
            mono_clock=clock,
        )
        # Seed recent outbound text to verify Dice dedup
        await store.record_comment_interaction(
            777,
            oid=888,
            reply_text="这段手工木雕的打磨细节太解压啦快来看",
            decision="reply",
            created_at=clock.now - 30.0,
        )

        client = _FakeCommentClient(
            post_results=[
                # 1. Definite failure -> refunds write slot
                {"ok": False, "rpid": 0, "code": 12002, "status": "skipped_permanent", "uncertain": False, "error": "closed"},
                # 2. T+0 reply_state=17 -> flagged shadow_hidden & auto-pauses RiskHub (threshold=1)
                {
                    "ok": True,
                    "rpid": 665544,
                    "code": 0,
                    "status": "posted",
                    "at_verified_in_response": True,
                    "reply_state": 17,
                    "reply_invisible": True,
                    "reply_folded": False,
                },
            ]
        )
        orch = _build_proactive_orch(store=store, comment_client=client, risk_hub=hub, clock=clock)
        d1 = _sample_digest("BV1proS17001", title="木雕视频")
        m1 = VideoMedia(platform="bilibili", media_id="BV1proS17001", aid=55501)
        d2 = _sample_digest("BV1proS17002", title="科幻短片")
        m2 = VideoMedia(platform="bilibili", media_id="BV1proS17002", aid=55502)

        # Duplicate blocked before touching budget or posting
        r_dup = await orch.share_via_bili_comment_at(
            d1, media=m1, comment_text="这段手工木雕的打磨细节太解压啦快来"
        )
        assert r_dup.accepted is False
        assert "outbound_guard:duplicate_similarity" in r_dup.reason
        assert len(client.posted_video_comments) == 0

        # Bare URL stripped, definite failure refunds budget slot
        r_fail = await orch.share_via_bili_comment_at(
            d1, media=m1, comment_text="快看 https://promo.example.com/123 钢琴改编太燃了"
        )
        assert r_fail.accepted is False
        assert "http" not in client.posted_video_comments[0]["message"].lower()
        assert "钢琴改编太燃了" in client.posted_video_comments[0]["message"]
        snap_after_refund = await store.get_bili_write_budget_snapshot(max_per_minute=1, max_per_day=10)
        assert snap_after_refund["minute_used"] == 0

        # Next post hits T+0 state=17 -> reports shadow_hidden to RiskHub & triggers emergency read-only + alert
        await store.mark_watched(d2.media_key, d2, platform="bilibili")
        r_s17 = await orch.comment_at_owner_from_chat(
            video="BV1proS17002",
            comment="这个科幻分镜氛围拉满啦",
            dry_run=False,
        )
        assert r_s17["ok"] is False
        assert r_s17["status"] == "shadow_hidden"
        assert r_s17["rpid"] == 665544
        assert r_s17["verification_status"] == "shadow_hidden"
        ro_on, _ = hub.is_emergency_read_only()
        assert ro_on is True
        assert "shadow_hidden_streak" in alerts

        # Also verify uncertain timeout retains write budget slot (no refund)
        await hub.reset_all(clear_emergency_read_only=True)
        clock.advance(2000.0)
        client.post_results.append(
            {"ok": False, "rpid": 0, "code": "timeout", "status": "timeout", "uncertain": True, "error": "timeout"}
        )
        d3 = _sample_digest("BV1proUnc003", title="超时测试")
        m3 = VideoMedia(platform="bilibili", media_id="BV1proUnc003", aid=55503)
        r_unc = await orch.share_via_bili_comment_at(d3, media=m3, comment_text="全新的探店记录很治愈")
        assert r_unc.accepted is False
        assert r_unc.reason == "pending_reconcile"
        snap_unc = await store.get_bili_write_budget_snapshot(max_per_minute=1, max_per_day=10)
        assert snap_unc["minute_used"] == 1
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. RoleBrowseGate Standalone Local Quiet Hours vs Companion Connected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_gate_local_quiet_hours_standalone_only_and_never_overrides_companion(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "rg_quiet.db")
    await store.initialize()
    try:
        hub = BilibiliRiskHub(
            store=store,
            config={"local_quiet_hours": "23:30-07:30"},
            tz_name="Asia/Shanghai",
        )
        tz_sh = timezone(timedelta(hours=8))
        night_utc = datetime(2026, 12, 23, 2, 15, tzinfo=tz_sh).astimezone(timezone.utc)
        day_utc = datetime(2026, 12, 23, 14, 0, tzinfo=tz_sh).astimezone(timezone.utc)

        # Standalone mode (no private_companion): night blocked, day allowed
        standalone_gate = RoleBrowseGate(
            bridge=_FakeBridge(companion_connected=False),  # type: ignore[arg-type]
            config=RoleGateConfig(gate_mode="auto"),
            risk_hub=hub,
        )
        b_night = await standalone_gate.evaluate(now=night_utc)
        assert b_night.allow_browse is False
        assert b_night.allow_share is False
        assert b_night.share_block_reason == "local_quiet_hours"
        assert "本地作息静默时段" in b_night.reason

        c_night = await standalone_gate.evaluate_comment_interaction(now=night_utc)
        assert c_night.allow_reply is False
        assert "本地作息静默时段" in c_night.reason

        b_day = await standalone_gate.evaluate(now=day_utc)
        assert b_day.allow_browse is True
        assert b_day.tier == "standalone"

        c_day = await standalone_gate.evaluate_comment_interaction(now=day_utc)
        assert c_day.allow_reply is True
        assert c_day.tier == "standalone"

        # Companion connected mode (awake at 02:15): local_quiet_hours MUST NOT override companion!
        companion_gate = RoleBrowseGate(
            bridge=_FakeBridge(companion_connected=True, sleeping=False),  # type: ignore[arg-type]
            config=RoleGateConfig(gate_mode="auto", fail_closed_when_companion_connected=False),
            risk_hub=hub,
        )
        b_comp = await companion_gate.evaluate(now=night_utc)
        assert b_comp.share_block_reason != "local_quiet_hours"
        assert "本地作息静默时段" not in b_comp.reason

        c_comp = await companion_gate.evaluate_comment_interaction(now=night_utc)
        assert "本地作息静默时段" not in c_comp.reason
    finally:
        await store.close()
