"""Comprehensive core tests for Issue #51 Bilibili comment visibility verification, SQLite migration, and API recheck."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from video_watch.models import WatchConfig
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.comment_client import (
    BILI_REPLY_ADD_URL,
    BILI_REPLY_SUB_URL,
    BilibiliCommentClient,
    CommentInboxItem,
    _PERMANENT_SKIP_CODES,
)
from video_watch.providers.bilibili.comment_verify import (
    CommentVisibilityVerifier,
    classify_dual_view_visibility,
)
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI, _wrap_handler


def _make_auth(tmp_path: Path, *, with_buvid3: bool = True) -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path / "bili_auth", config=WatchConfig())
    auth._sessdata = "demo_sess_token"
    auth._bili_jct = "demo_csrf_token"
    auth._dede_user_id = "22334455"
    if with_buvid3:
        auth._buvid3 = "anon_buvid3_demo"
    return auth


# ---------------------------------------------------------------------------
# 1. Reply Add Extraction, Referer Hardening & 12006 Permanent Skip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_add_extracts_t0_state_uses_bvid_referer_and_no_wbi(tmp_path: Path) -> None:
    assert 12006 in _PERMANENT_SKIP_CODES
    auth = _make_auth(tmp_path)
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if "missing_target" in request.content.decode("utf-8", errors="ignore"):
            return httpx.Response(200, json={"code": 12006, "message": "没有该评论"})
        return httpx.Response(
            200,
            json={
                "code": 0,
                "message": "0",
                "data": {
                    "rpid": 990011,
                    "root": 880011,
                    "success_action": 0,
                    "success_toast": "发送成功",
                    "need_captcha": False,
                    "reply": {
                        "rpid": 990011,
                        "root": 880011,
                        "state": 17,
                        "invisible": False,
                        "folder": {"is_folded": False},
                    },
                },
            },
        )

    item = CommentInboxItem(
        feed_kind="at",
        rpid=880011,
        oid=123456,
        reply_type=1,
        root_id=0,
        parent_id=0,
        business_id=1,
        bvid="BV1Issue5101",
        uri="",  # empty uri -> must synthesize video page Referer from bvid
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        client = BilibiliCommentClient(auth, WatchConfig(), http_client=mock_http)
        res = await client.post_comment_reply(item, "哈哈看到啦")
        res_gone = await client.post_comment_reply(item, "missing_target")

    assert len(captured) == 2
    assert str(captured[0].url) == BILI_REPLY_ADD_URL  # No WBI query params appended
    assert captured[0].headers.get("Referer") == "https://www.bilibili.com/video/BV1Issue5101/"
    assert res["ok"] is True
    assert res["rpid"] == 990011
    assert res["root_rpid"] == 880011
    assert res["reply_state"] == 17
    assert res["reply_invisible"] is False
    assert res["reply_folded"] is False
    assert res["need_captcha"] is False
    assert res["success_action"] == 0
    assert res["success_toast"] == "发送成功"

    assert res_gone["ok"] is False
    assert res_gone["code"] == 12006
    assert res_gone["status"] == "skipped_permanent"


# ---------------------------------------------------------------------------
# 2. Pre-Reply `inspect_target_comment` (12006 / state=17 / state=11 / pagination / fail-open)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inspect_target_comment_all_states_and_pagination(tmp_path: Path) -> None:
    auth = _make_auth(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(BILI_REPLY_SUB_URL)
        root = int(request.url.params.get("root", "0"))
        pn = int(request.url.params.get("pn", "1"))
        if root == 10001:
            return httpx.Response(200, json={"code": 12006, "message": "没有该评论"})
        if root == 10002:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "root": {"rpid": 10002, "state": 17, "invisible": False},
                        "replies": [],
                        "page": {"count": 0, "size": 20},
                    },
                },
            )
        if root == 10003:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "root": {"rpid": 10003, "state": 11, "invisible": False},
                        "replies": [],
                        "page": {"count": 0, "size": 20},
                    },
                },
            )
        if root == 10004:
            # Sub-reply sits on page 3 (last_pn=3)
            if pn == 1:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "root": {"rpid": 10004, "state": 0, "invisible": False},
                            "replies": [{"rpid": 20001, "state": 0}],
                            "page": {"count": 55, "size": 20},
                        },
                    },
                )
            if pn == 3:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "root": {"rpid": 10004, "state": 0, "invisible": False},
                            "replies": [{"rpid": 20055, "state": 0, "invisible": False}],
                            "page": {"count": 55, "size": 20},
                        },
                    },
                )
        if root == 10005:
            # Minimal code=0 response omitting `data.root` -> MUST fail-open for top-level
            return httpx.Response(200, json={"code": 0, "data": {"replies": []}})
        if root == 10006:
            return httpx.Response(200, json={"code": -412, "message": "risk"})
        return httpx.Response(200, json={"code": 0, "data": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        client = BilibiliCommentClient(auth, WatchConfig(), http_client=mock_http)

        r1 = await client.inspect_target_comment(oid=999, rpid=10001)
        assert r1["checked"] is True and r1["visible"] is False and r1["reason"] == "deleted_or_hidden"
        assert r1["code"] == 12006

        r2 = await client.inspect_target_comment(oid=999, rpid=10002)
        assert r2["checked"] is True and r2["visible"] is False and r2["reason"] == "shadow_hidden"
        assert r2["remote_state"] == 17

        r3 = await client.inspect_target_comment(oid=999, rpid=10003)
        assert r3["checked"] is True and r3["visible"] is False and r3["reason"] == "under_review"
        assert r3["remote_state"] == 11

        r4 = await client.inspect_target_comment(oid=999, rpid=20055, root_id=10004)
        assert r4["checked"] is True and r4["visible"] is True and r4["reason"] == "ok"
        assert r4["remote_state"] == 0

        r5 = await client.inspect_target_comment(oid=999, rpid=10005)
        assert r5["checked"] is False and r5["visible"] is True and r5["reason"] == "probe_unavailable"

        r6 = await client.inspect_target_comment(oid=999, rpid=10006)
        assert r6["checked"] is False and r6["visible"] is True and r6["reason"] == "probe_unavailable"


# ---------------------------------------------------------------------------
# 3. Unified Dual-View `check_comment_visibility` & `classify_dual_view_visibility`
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_check_comment_visibility_state17_and_guest_isolation(tmp_path: Path) -> None:
    auth = _make_auth(tmp_path, with_buvid3=True)
    seen: list[tuple[int, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        root = int(request.url.params.get("root", "0"))
        pn = int(request.url.params.get("pn", "1"))
        cookie = request.headers.get("Cookie", "")
        is_auth = "SESSDATA=" in cookie
        seen.append((root, cookie))

        # Case A: sub-reply marked state=17 (invisible=False) on page 2 -> no guest call needed!
        if root == 50001:
            if pn == 1:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "root": {"rpid": 50001, "state": 0},
                            "replies": [{"rpid": 51001, "state": 0}],
                            "page": {"count": 25, "size": 20},
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "root": {"rpid": 50001, "state": 0},
                        "replies": [{"rpid": 51025, "state": 17, "invisible": False}],
                        "page": {"count": 25, "size": 20},
                    },
                },
            )

        # Case B: state=0 in auth view, guest view missing -> shadow_hidden; guest cookie has ONLY buvid3
        if root == 50002:
            if is_auth:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "root": {"rpid": 50002, "state": 0},
                            "replies": [{"rpid": 52001, "state": 0, "invisible": False}],
                            "page": {"count": 1, "size": 20},
                        },
                    },
                )
            assert "SESSDATA" not in cookie and "DedeUserID" not in cookie and "bili_jct" not in cookie
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "root": {"rpid": 50002, "state": 0},
                        "replies": [],
                        "page": {"count": 0, "size": 20},
                    },
                },
            )

        # Case C: state=0 in auth view, guest hits -412 -> anon_skipped=True -> stays visible (NOT shadow_hidden!)
        if root == 50003:
            if is_auth:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "root": {"rpid": 50003, "state": 0},
                            "replies": [{"rpid": 53001, "state": 0, "invisible": False}],
                            "page": {"count": 1, "size": 20},
                        },
                    },
                )
            return httpx.Response(200, json={"code": -412, "message": "risk_guest"})

        return httpx.Response(200, json={"code": 0, "data": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        client = BilibiliCommentClient(auth, WatchConfig(), http_client=mock_http)

        # Case A: state=17 skips guest probe completely
        res_a = await client.check_comment_visibility(oid=777, rpid=51025, root_id=50001)
        assert res_a["auth_found"] is True
        assert res_a["remote_state"] == 17
        assert res_a["anon_skipped"] is True
        assert all("SESSDATA=" in ck for r, ck in seen if r == 50001)
        assert (
            classify_dual_view_visibility(
                res_a["anon_check"],
                res_a["auth_check"],
                remote_state=res_a["remote_state"],
                anon_skipped=res_a["anon_skipped"],
            )
            == "shadow_hidden"
        )

        # Case B: auth state=0 + guest missing -> shadow_hidden
        res_b = await client.check_comment_visibility(oid=777, rpid=52001, root_id=50002)
        assert res_b["auth_found"] is True and res_b["anon_found"] is False
        assert res_b["anon_skipped"] is False
        assert (
            classify_dual_view_visibility(
                res_b["anon_check"],
                res_b["auth_check"],
                remote_state=res_b["remote_state"],
                anon_skipped=res_b["anon_skipped"],
            )
            == "shadow_hidden"
        )

        # Case C: auth state=0 + guest -412 -> anon_skipped=True -> stays visible!
        res_c = await client.check_comment_visibility(oid=777, rpid=53001, root_id=50003)
        assert res_c["auth_found"] is True and res_c["anon_skipped"] is True
        assert (
            classify_dual_view_visibility(
                res_c["anon_check"],
                res_c["auth_check"],
                remote_state=res_c["remote_state"],
                anon_skipped=res_c["anon_skipped"],
            )
            == "visible"
        )


def test_classify_dual_view_visibility_new_state_rules_and_legacy_compat() -> None:
    # Authoritative remote_state=17 overrides anon_skipped=True
    assert (
        classify_dual_view_visibility(
            None,
            {"checked": True, "found": True, "remote_state": 17},
            anon_skipped=True,
        )
        == "shadow_hidden"
    )
    # root_state=17 overrides
    assert (
        classify_dual_view_visibility(
            {"checked": True, "found": False},
            {"checked": True, "found": True, "remote_state": 0},
            root_state=17,
        )
        == "shadow_hidden"
    )
    # remote_state=11 -> under_review
    assert (
        classify_dual_view_visibility(
            None,
            {"checked": True, "found": True},
            remote_state=11,
            anon_skipped=True,
        )
        == "under_review"
    )
    # Legacy two-arg calls remain 100% compatible
    assert classify_dual_view_visibility(
        {"checked": True, "found": True, "folded": False, "invisible": False},
        None,
    ) == "visible"
    assert classify_dual_view_visibility(
        {"checked": True, "found": False},
        {"checked": True, "found": True},
    ) == "shadow_hidden"
    assert classify_dual_view_visibility(
        {"checked": True, "found": False},
        {"checked": True, "found": False},
    ) == "deleted_or_filtered"


# ---------------------------------------------------------------------------
# 4. Store Migration, CRUD Isolation & Verifier Interaction Scheduling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_replied_comments_legacy_migration_and_verifier_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_issue51.sqlite3"

    # Create pre-Issue-#51 replied_comments table without the 7 new columns
    raw_conn = sqlite3.connect(str(db_path))
    raw_conn.execute(
        """
        CREATE TABLE replied_comments (
            rpid INTEGER PRIMARY KEY,
            feed_kind TEXT NOT NULL DEFAULT 'at',
            oid INTEGER NOT NULL DEFAULT 0,
            bvid TEXT NOT NULL DEFAULT '',
            sender_mid TEXT NOT NULL DEFAULT '',
            sender_name TEXT NOT NULL DEFAULT '',
            incoming_text TEXT NOT NULL DEFAULT '',
            reply_text TEXT NOT NULL DEFAULT '',
            decision TEXT NOT NULL DEFAULT 'reply',
            reason TEXT NOT NULL DEFAULT '',
            companion_umo TEXT NOT NULL DEFAULT '',
            bound_user_label TEXT NOT NULL DEFAULT '',
            provider_used TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        )
        """
    )
    raw_conn.execute(
        """
        INSERT INTO replied_comments (rpid, feed_kind, oid, bvid, decision, created_at)
        VALUES (700001, 'at', 11111, 'BV1LEGACY001', 'reply', 1700000000.0)
        """
    )
    raw_conn.commit()
    raw_conn.close()

    store = WatchStore(db_path)
    await store.initialize()
    try:
        # Legacy row migrated cleanly with defaults
        legacy_row = await store.get_comment_interaction(700001, platform="bilibili")
        assert legacy_row is not None
        assert legacy_row["reply_type"] == 1
        assert legacy_row["root_rpid"] == 0
        assert legacy_row["posted_rpid"] == 0
        assert legacy_row["visibility_status"] == ""
        assert legacy_row["remote_state"] is None

        # Record new interaction with full visibility metadata + target_hidden skip
        ok1 = await store.record_comment_interaction(
            700002,
            feed_kind="at",
            oid=22222,
            bvid="BV1NEW000002",
            decision="reply",
            reply_text="哈哈真好玩",
            reply_type=1,
            root_rpid=700002,
            posted_rpid=880002,
            visibility_status="pending",
            remote_state=0,
            visibility_checked_at=1700000100.0,
            visibility_detail="已提交待复核",
        )
        assert ok1 is True
        ok_skip = await store.record_comment_interaction(
            700003,
            feed_kind="reply",
            oid=22222,
            bvid="BV1NEW000002",
            decision="skip",
            reason="原评论 state=17",
            visibility_status="target_hidden",
            remote_state=17,
            visibility_detail="原评论不可见",
        )
        assert ok_skip is True
        assert await store.count_comment_replies_today() == 1  # skip NOT counted

        # Run scheduled interaction verification (CP1 returns state=17 -> early exit, updates replied_comments ONLY)
        sleeps: list[float] = []

        async def fake_sleep(sec: float) -> None:
            sleeps.append(sec)

        class _State17Client:
            async def check_comment_visibility(
                self,
                oid: int,
                rpid: int,
                *,
                reply_type: int = 1,
                root_id: int = 0,
                check_anonymous: bool = True,
                bvid: str = "",
            ) -> dict[str, Any]:
                return {
                    "checked": True,
                    "found": True,
                    "auth_found": True,
                    "anon_found": False,
                    "anon_checked": False,
                    "anon_skipped": True,
                    "remote_state": 17,
                    "root_state": 0,
                    "auth_invisible": False,
                    "auth_folded": False,
                    "code": 0,
                    "error": "",
                    "auth_check": {"checked": True, "found": True, "remote_state": 17, "root_state": 0},
                    "anon_check": {"checked": False, "found": False},
                }

        verifier = CommentVisibilityVerifier(
            _State17Client(),
            store=store,
            checkpoint1_delay_s=20.0,
            checkpoint2_delay_s=300.0,
            sleep_fn=fake_sleep,
        )
        scheduled = verifier.schedule_interaction_verification(
            source_rpid=700002,
            oid=22222,
            posted_rpid=880002,
            reply_type=1,
            root_rpid=700002,
            bvid="BV1NEW000002",
        )
        assert scheduled is True
        # Wait for background task to complete
        assert verifier.inflight_count == 1
        await asyncio.gather(*list(verifier._tasks))

        updated = await store.get_comment_interaction(700002, platform="bilibili")
        assert updated is not None
        assert updated["visibility_status"] == "shadow_hidden"
        assert updated["remote_state"] == 17
        assert "state=17" in updated["visibility_detail"]
        assert sleeps == [20.0]  # Early exited after confirmed state=17 at CP1

        # CRITICAL ISOLATION CHECK: `comment_verifications` MUST remain 100% untouched!
        cv_rows = await store.list_comment_verifications(limit=20)
        assert cv_rows == []
        await verifier.close()
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 5. Main Wiring & Web API `POST /comment-interact/run` (`recheck_visibility`, 43 routes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_main_injects_comment_verifier_and_api_recheck_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import main as main_mod

    class DummyContext:
        def __init__(self) -> None:
            self.registered_web_apis: list[Any] = []

        def register_web_api(self, route: str, handler: Any, methods: list[str], desc: str) -> None:
            self.registered_web_apis.append((route, handler, methods, desc))

        def get_all_providers(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(DummyContext(), config={})
    monkeypatch.setattr(plugin, "_resolve_data_dir", lambda: tmp_path / "main_data")
    await plugin.initialize()
    try:
        assert plugin.comment_verifier is not None
        assert plugin.comment_interactor is not None
        assert getattr(plugin.comment_interactor, "comment_verifier", None) is plugin.comment_verifier
    finally:
        await plugin.terminate()

    # Now test POST /comment-interact/run with action="recheck_visibility" (single & batch)
    store = WatchStore(tmp_path / "api_recheck.sqlite3")
    await store.initialize()
    try:
        for idx in range(6):
            await store.record_comment_interaction(
                900001 + idx,
                feed_kind="at",
                oid=33333,
                bvid="BV1RECHECK01",
                decision="reply",
                reply_text=f"回复 {idx}",
                reply_type=1,
                root_rpid=900001 + idx,
                posted_rpid=990001 + idx,
                visibility_status="pending",
                created_at=1700000000.0 + idx,
            )
        # Skip row must be excluded from batch recheck
        await store.record_comment_interaction(
            900099,
            feed_kind="at",
            oid=33333,
            bvid="BV1RECHECK01",
            decision="skip",
            visibility_status="target_hidden",
            created_at=1700000999.0,
        )

        class _RecheckClient:
            async def check_comment_visibility(
                self,
                oid: int,
                rpid: int,
                *,
                reply_type: int = 1,
                root_id: int = 0,
                check_anonymous: bool = True,
                bvid: str = "",
            ) -> dict[str, Any]:
                is_hidden = rpid == 990001
                st = 17 if is_hidden else 0
                return {
                    "checked": True,
                    "found": True,
                    "auth_found": True,
                    "anon_found": not is_hidden,
                    "anon_checked": not is_hidden,
                    "anon_skipped": is_hidden,
                    "remote_state": st,
                    "root_state": 0,
                    "auth_invisible": False,
                    "auth_folded": False,
                    "code": 0,
                    "error": "",
                    "auth_check": {"checked": True, "found": True, "remote_state": st, "root_state": 0},
                    "anon_check": {"checked": not is_hidden, "found": not is_hidden},
                }

        verifier = CommentVisibilityVerifier(_RecheckClient(), store=store)
        mock_plugin = SimpleNamespace(
            store=store,
            comment_verifier=verifier,
            bili_comment_client=None,
            config={},
            context=SimpleNamespace(),
        )
        req_box: dict[str, Any] = {"username": "admin", "body": {}}

        def _req_getter() -> Any:
            return SimpleNamespace(
                username=req_box["username"],
                json=lambda default=None: req_box["body"],
                query={},
            )

        api = VideoWatchWebAPI(mock_plugin, request_getter=_req_getter)
        assert len(api.route_specs()) == 44  # 43 upstream + 1 local room-access route
        wrapped = _wrap_handler(api.api_comment_interact_run)

        # Single rpid recheck -> state=17 shadow_hidden
        req_box["body"] = {"action": "recheck_visibility", "rpid": 900001}
        res_one = await wrapped()
        assert res_one["status"] == "ok"
        d1 = res_one["data"]
        assert d1["action"] == "recheck_visibility"
        assert d1["checked_count"] == 1
        assert d1["interaction"]["visibility_status"] == "shadow_hidden"
        assert d1["interaction"]["remote_state"] == 17

        # Batch recheck (no rpid) -> caps at 5 recent replies, excludes skip row
        req_box["body"] = {"action": "recheck_visibility"}
        res_batch = await wrapped()
        assert res_batch["status"] == "ok"
        db = res_batch["data"]
        assert db["action"] == "recheck_visibility"
        assert db["checked_count"] == 5
        assert all(item["decision"] == "reply" for item in db["updated"])
        assert all(item["rpid"] != 900099 for item in db["updated"])
        assert db["interaction"] == db["updated"][0]
        assert db["updated"][0]["visibility_status"] == "visible"

        # Invalid & unknown rpid handled cleanly without 500
        req_box["body"] = {"action": "recheck_visibility", "rpid": "not_an_int"}
        res_bad = await wrapped()
        assert res_bad["status"] == "error" and res_bad["data"]["code"] == "invalid_argument"

        req_box["body"] = {"action": "recheck_visibility", "rpid": 123456789}
        res_404 = await wrapped()
        assert res_404["status"] == "error" and res_404["data"]["code"] == "not_found"

        await verifier.close()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_api_recheck_visibility_legacy_zero_posted_rpid_never_corrupts_db(tmp_path: Path) -> None:
    """Regression (#758 P1): rechecking a legacy row (`posted_rpid=0`) must NOT overwrite `posted_rpid` with `source_rpid`."""
    store = WatchStore(tmp_path / "legacy_recheck.sqlite3")
    await store.initialize()
    try:
        # Insert pre-v1.5.2 historical reply row where posted_rpid == 0
        await store.record_comment_interaction(
            200001,
            feed_kind="at",
            oid=44444,
            bvid="BV1LEGACY510",
            decision="reply",
            reply_text="旧版本回复",
            posted_rpid=0,
            root_rpid=0,
            visibility_status="",
            created_at=1700000000.0,
        )

        probed_rpids: list[int] = []

        class _LegacyProbeClient:
            async def check_comment_visibility(
                self,
                oid: int,
                rpid: int,
                *,
                reply_type: int = 1,
                root_id: int = 0,
                check_anonymous: bool = True,
                bvid: str = "",
            ) -> dict[str, Any]:
                probed_rpids.append(int(rpid))
                return {
                    "checked": True,
                    "found": True,
                    "auth_found": True,
                    "anon_found": False,
                    "anon_checked": False,
                    "anon_skipped": True,
                    "remote_state": 17,
                    "root_state": 0,
                    "auth_invisible": False,
                    "auth_folded": False,
                    "code": 0,
                    "error": "",
                    "auth_check": {"checked": True, "found": True, "remote_state": 17, "root_state": 0},
                    "anon_check": {"checked": False, "found": False},
                }

        verifier = CommentVisibilityVerifier(_LegacyProbeClient(), store=store)
        mock_plugin = SimpleNamespace(
            store=store,
            comment_verifier=verifier,
            bili_comment_client=None,
            config={},
            context=SimpleNamespace(),
        )
        req_box: dict[str, Any] = {"username": "admin", "body": {"action": "recheck_visibility", "rpid": 200001}}
        api = VideoWatchWebAPI(
            mock_plugin,
            request_getter=lambda: SimpleNamespace(
                username=req_box["username"],
                json=lambda default=None: req_box["body"],
                query={},
            ),
        )
        wrapped = _wrap_handler(api.api_comment_interact_run)

        res = await wrapped()
        assert res["status"] == "ok"
        assert probed_rpids == [200001]  # Fell back to probing source_rpid safely
        inter = res["data"]["interaction"]
        assert inter["rpid"] == 200001
        assert inter["posted_rpid"] == 0  # MUST NOT be overwritten with 200001!
        assert inter["visibility_status"] == "shadow_hidden"
        assert inter["remote_state"] == 17

        # Re-read directly from SQLite to confirm persistence stayed clean
        persisted = await store.get_comment_interaction(200001, platform="bilibili")
        assert persisted is not None
        assert persisted["posted_rpid"] == 0
        assert persisted["visibility_status"] == "shadow_hidden"
        assert persisted["remote_state"] == 17

        # Subsequent batch recheck MUST still exclude this legacy posted_rpid=0 row
        req_box["body"] = {"action": "recheck_visibility"}
        res_batch = await wrapped()
        assert res_batch["status"] == "ok"
        assert res_batch["data"]["checked_count"] == 0
        assert len(probed_rpids) == 1

        await verifier.close()
    finally:
        await store.close()
