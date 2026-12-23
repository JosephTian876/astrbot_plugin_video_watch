"""Unit & integration tests for Issue #34: Companion private target discovery, share summary & config sync."""

from __future__ import annotations

from pathlib import Path
import types
from typing import Any

import pytest

from tests.test_issues_30_31_companion import _FakeMultiTargetPCAPI, _install_fake_pc, _sample_digest
from tests.test_web_api import (
    _FakeAstrBotContext,
    _FakeBiliAuthForWeb,
    _FakeDouyinBrowserForWeb,
    _FakeReq,
    _FakeSaveableDict,
)
from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig, redact_identifier
from video_watch.models import WatchConfig
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI


def _make_web_plugin(
    *,
    ctx: _FakeAstrBotContext,
    store: WatchStore,
    bridge: Any,
    initial_config: dict[str, Any] | None = None,
    on_douyin_probe: Any | None = None,
) -> Any:
    dy_browser = _FakeDouyinBrowserForWeb()
    dy_browser.is_logged_in = True

    class _PluginStub:
        PLUGIN_VERSION = "1.4.0"

        def __init__(self) -> None:
            self.context = ctx
            self.config = _FakeSaveableDict(initial_config or {})
            self.watch_config = WatchConfig()
            self.store = store
            self.bridge = bridge
            self.bili_auth = _FakeBiliAuthForWeb()
            self.shared_browser = dy_browser
            self.dm_client = types.SimpleNamespace(
                self_uid="778899",
                self_nickname="抖小号",
                self_avatar="",
                list_recent_conversations=self._list_dy,
            )

        async def _list_dy(self, limit: int = 25) -> list[Any]:
            if callable(on_douyin_probe):
                on_douyin_probe(limit)
            return []

        async def apply_config_update(self) -> None:
            # Intentionally minimal stub to verify `_apply_config_patch` hot-syncs `bridge.config` directly!
            return None

    return _PluginStub()


@pytest.mark.asyncio
async def test_bridge_and_api_enrich_masked_ids_and_auth_status_preserving_raw_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = _FakeMultiTargetPCAPI(
        candidates=("10000011", "10000022", "10000033"),
        core_candidates=("10000033",),
        denied_ids={"10000011"},
    )
    _install_fake_pc(monkeypatch, api)
    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())

    rich = bridge.list_companion_targets_rich()
    assert [t["id"] for t in rich] == ["10000033", "10000022", "10000011"]

    core_item, normal_item, denied_item = rich
    assert core_item["id"] == "10000033"
    assert core_item["id_masked"] == redact_identifier("10000033") == "10***33"
    assert core_item["umo"] == "aiocqhttp_main:FriendMessage:10000033"
    assert core_item["umo_masked"] == "aiocqhttp_main:FriendMessage:10***33"
    assert core_item["proactive_authorized"] is True
    assert core_item["auth_status"] == "authorized"
    assert core_item["is_core"] is True

    assert normal_item["id_masked"] == "10***22"
    assert normal_item["auth_status"] == "authorized"
    assert normal_item["is_core"] is False

    assert denied_item["id_masked"] == "10***11"
    assert denied_item["proactive_authorized"] is False
    assert denied_item["auth_status"] == "proactive_denied"

    # Also verify Web API auto-fills id_masked / umo_masked / auth_status for legacy stubs without new fields
    store = WatchStore(tmp_path / "stub.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        legacy_bridge = types.SimpleNamespace(
            detect=lambda: True,
            list_companion_targets_rich=lambda: [
                {
                    "id": "20000099",
                    "umo": "aiocqhttp:FriendMessage:20000099",
                    "display_name": "测试好友",
                    "platform": "aiocqhttp",
                    "proactive_authorized": False,
                }
            ],
        )
        plugin = _make_web_plugin(ctx=ctx, store=store, bridge=legacy_bridge)
        req_holder = {"req": _FakeReq(username="admin", query={"platform": "companion"})}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])
        res = await web_api.api_friends()
        assert res["status"] == "ok"
        t0 = res["data"]["companion_targets"][0]
        assert t0["id"] == "20000099"
        assert t0["id_masked"] == "20***99"
        assert t0["umo_masked"] == "aiocqhttp:FriendMessage:20***99"
        assert t0["auth_status"] == "proactive_denied"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_api_friends_platform_companion_fast_path_skips_douyin_and_keeps_42_routes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = _FakeMultiTargetPCAPI(
        candidates=("10000033", "10000022"),
        core_candidates=("10000033",),
        denied_ids=set(),
    )
    _install_fake_pc(monkeypatch, api)
    store = WatchStore(tmp_path / "fast.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        dy_calls = {"count": 0}
        bridge = CompanionBridge(context=ctx, config={})
        plugin = _make_web_plugin(
            ctx=ctx,
            store=store,
            bridge=bridge,
            on_douyin_probe=lambda _lim: dy_calls.__setitem__("count", dy_calls["count"] + 1),
        )
        req_holder = {"req": _FakeReq(username="admin", query={"platform": "companion"})}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        # 43 upstream routes + 1 operator-only room-access route
        assert web_api.register() == 44

        res_fast = await web_api.api_friends()
        assert res_fast["status"] == "ok"
        assert dy_calls["count"] == 0
        assert res_fast["data"]["douyin"] == []
        assert res_fast["data"]["bilibili"] == []
        assert len(res_fast["data"]["companion_targets"]) == 2
        assert "companion_share_summary" in res_fast["data"]

        # Default `platform=all` still probes Douyin and also includes `companion_share_summary`
        req_holder["req"] = _FakeReq(username="admin", query={"platform": "all"})
        res_all = await web_api.api_friends()
        assert res_all["status"] == "ok"
        assert dy_calls["count"] == 1
        assert res_all["data"]["companion_share_summary"]["mode"] == "auto_authorized"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_companion_share_summary_modes_and_invalid_configured_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = _FakeMultiTargetPCAPI(
        candidates=("10000011", "10000022", "10000033"),
        core_candidates=("10000033",),
        denied_ids={"10000011"},
    )
    _install_fake_pc(monkeypatch, api)
    store = WatchStore(tmp_path / "summary.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        bridge = CompanionBridge(context=ctx, config={})
        plugin = _make_web_plugin(ctx=ctx, store=store, bridge=bridge)
        req_holder = {"req": _FakeReq(username="admin", query={"platform": "companion"})}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        # 1. Auto-authorized mode (empty target_user_ids): CORE first, excludes denied "10000011"
        r_auto = await web_api.api_friends()
        s_auto = r_auto["data"]["companion_share_summary"]
        assert s_auto["prefer_private_companion"] is True
        assert s_auto["companion_connected"] is True
        assert s_auto["mode"] == "auto_authorized"
        assert s_auto["status_reason"] == "ok"
        assert s_auto["configured_ids"] == []
        assert [t["id"] for t in s_auto["effective_targets"]] == ["10000033", "10000022"]
        assert s_auto["effective_targets"][0]["is_core"] is True
        assert s_auto["effective_targets"][0]["id_masked"] == "10***33"
        assert s_auto["invalid_configured_targets"] == []

        # 2. Explicit mode with 1 valid ("10000022"), 1 denied ("10000011"), and 1 missing ("99999988")
        req_holder["req"] = _FakeReq(
            username="admin",
            body={
                "companion": {
                    "target_user_ids": ["10000022", "10000011", "99999988"],
                }
            },
        )
        r_save = await web_api.api_save_config()
        assert r_save["status"] == "ok"
        assert plugin.bridge.config.target_user_ids == ["10000022", "10000011", "99999988"]

        req_holder["req"] = _FakeReq(username="admin", query={"platform": "companion"})
        s_exp = (await web_api.api_friends())["data"]["companion_share_summary"]
        assert s_exp["mode"] == "explicit"
        assert s_exp["status_reason"] == "ok"
        assert s_exp["configured_ids"] == ["10000022", "10000011", "99999988"]
        assert [t["id"] for t in s_exp["effective_targets"]] == ["10000022"]
        invalid_by_id = {it["id"]: it for it in s_exp["invalid_configured_targets"]}
        assert set(invalid_by_id.keys()) == {"10000011", "99999988"}
        assert invalid_by_id["10000011"]["reason"] == "proactive_denied"
        assert invalid_by_id["10000011"]["id_masked"] == "10***11"
        assert invalid_by_id["99999988"]["reason"] == "not_in_candidates"
        assert invalid_by_id["99999988"]["id_masked"] == "99***88"

        # 3. Standalone-only mode when prefer_private_companion is turned OFF
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"companion": {"prefer_private_companion": False}},
        )
        assert (await web_api.api_save_config())["status"] == "ok"
        assert plugin.bridge.config.prefer_private_companion is False

        req_holder["req"] = _FakeReq(username="admin", query={"platform": "companion"})
        s_st = (await web_api.api_friends())["data"]["companion_share_summary"]
        assert s_st["prefer_private_companion"] is False
        assert s_st["mode"] == "standalone_only"
        assert s_st["status_reason"] == "standalone_only"
        assert s_st["effective_targets"] == []
        # Stale/revoked configured IDs remain surfaced so operator can still clean them up
        assert len(s_st["invalid_configured_targets"]) == 2

        # 4. Reset back to auto mode (`target_user_ids = []`, `prefer_private_companion = True`),
        #    then test all-denied `no_authorized_target` governance state
        req_holder["req"] = _FakeReq(
            username="admin",
            body={
                "companion": {
                    "prefer_private_companion": True,
                    "target_user_ids": [],
                }
            },
        )
        assert (await web_api.api_save_config())["status"] == "ok"
        assert plugin.bridge.config.target_user_ids == []

        api_all_denied = _FakeMultiTargetPCAPI(
            candidates=("10000011", "10000022"),
            core_candidates=("10000022",),
            denied_ids={"10000011", "10000022"},
        )
        _install_fake_pc(monkeypatch, api_all_denied)

        req_holder["req"] = _FakeReq(username="admin", query={"platform": "companion"})
        s_denied = (await web_api.api_friends())["data"]["companion_share_summary"]
        assert s_denied["mode"] == "auto_authorized"
        assert s_denied["status_reason"] == "no_authorized_target"
        assert s_denied["effective_targets"] == []

        # 5. Connected private_companion with 0 paired candidates -> `no_candidates`
        api_empty = _FakeMultiTargetPCAPI(candidates=(), core_candidates=(), denied_ids=set())
        _install_fake_pc(monkeypatch, api_empty)
        s_empty = (await web_api.api_friends())["data"]["companion_share_summary"]
        assert s_empty["companion_connected"] is True
        assert s_empty["mode"] == "auto_authorized"
        assert s_empty["status_reason"] == "no_candidates"
        assert s_empty["effective_targets"] == []

        # 6. Disconnected private_companion -> `companion_connected=False`, `standalone_only`
        from video_watch.companion.bridge import PRIVATE_COMPANION_MAIN_MODULE
        import sys

        monkeypatch.delitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, raising=False)
        s_disc = (await web_api.api_friends())["data"]["companion_share_summary"]
        assert s_disc["companion_connected"] is False
        assert s_disc["mode"] == "standalone_only"
        assert s_disc["status_reason"] == "standalone_only"
        assert s_disc["effective_targets"] == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_config_validation_for_companion_target_user_ids(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "cfg_val.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        bridge = CompanionBridge(context=ctx, config={})
        plugin = _make_web_plugin(ctx=ctx, store=store, bridge=bridge)
        req_holder = {"req": _FakeReq(username="admin")}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])
        web_api.register()
        post_config_handler = next(
            h
            for r, h, m, _d in ctx.registered_web_apis
            if r.endswith("/config") and "POST" in m
        )

        # 1. Strips whitespace & control chars, preserves order, deduplicates, ignores blank/None
        req_holder["req"] = _FakeReq(
            username="admin",
            body={
                "companion": {
                    "target_user_ids": [
                        "  10000033\r\n",
                        "10000022\x00",
                        "10000033",
                        "   ",
                        None,
                    ]
                }
            },
        )
        res_ok = await post_config_handler()
        assert res_ok["status"] == "ok"
        assert res_ok["data"]["config"]["companion"]["target_user_ids"] == ["10000033", "10000022"]
        assert plugin.bridge.config.target_user_ids == ["10000033", "10000022"]

        # 2. Rejects non-string items (bool / int / dict / list)
        for bad_item in (True, False, 123456, {"id": "10000033"}, ["10000033"]):
            req_holder["req"] = _FakeReq(
                username="admin",
                body={"companion": {"target_user_ids": [bad_item]}},
            )
            res_bad = await post_config_handler()
            assert res_bad["status"] == "error", f"expected error for {bad_item!r}"

        # 3. Rejects > 64 unique targets
        too_many = [f"1000{i:04d}" for i in range(65)]
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"companion": {"target_user_ids": too_many}},
        )
        res_cap = await post_config_handler()
        assert res_cap["status"] == "error"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bridge_and_web_api_block_non_private_scopes_and_honor_proactive_denied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both CompanionBridge and Web API reject non-private scopes and explicit proactive_denied."""
    # 1. CompanionBridge._is_target_proactive_authorized blocks non-private scope.kind (str or Enum-like)
    #    even when legacy private_companion lacks `proactive_denied`.
    app_without_denied = types.SimpleNamespace(proactive=types.SimpleNamespace())
    private_ctx = types.SimpleNamespace(scope=types.SimpleNamespace(kind="private"))
    group_ctx = types.SimpleNamespace(scope=types.SimpleNamespace(kind="group"))
    guild_ctx = types.SimpleNamespace(
        scope=types.SimpleNamespace(kind=types.SimpleNamespace(value="guild"))
    )
    assert CompanionBridge._is_target_proactive_authorized(app_without_denied, private_ctx) is True
    assert CompanionBridge._is_target_proactive_authorized(app_without_denied, group_ctx) is False
    assert CompanionBridge._is_target_proactive_authorized(app_without_denied, guild_ctx) is False

    # 2. Legacy PC lacking proactive_denied -> paired private target works out of the box in BOTH API & bridge
    legacy_api = _FakeMultiTargetPCAPI(
        candidates=("10000033",),
        core_candidates=("10000033",),
        expose_proactive_denied=False,
    )
    _install_fake_pc(monkeypatch, legacy_api)
    store = WatchStore(tmp_path / "non_private_guard.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        bridge = CompanionBridge(context=ctx, config={})
        plugin = _make_web_plugin(ctx=ctx, store=store, bridge=bridge)
        req_holder = {"req": _FakeReq(username="admin", query={"platform": "companion"})}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        res = await web_api.api_friends()
        t0 = res["data"]["companion_targets"][0]
        summary = res["data"]["companion_share_summary"]
        assert t0["proactive_authorized"] is True
        assert t0["auth_status"] == "authorized"
        assert [t["id"] for t in summary["effective_targets"]] == ["10000033"]
        assert bridge.resolve_qq_target_umos() == ["aiocqhttp_main:FriendMessage:10000033"]

        # 3. Non-private UMOs, non-private scope_kind, and auth_status="proactive_denied" are blocked in Web API
        stub_bridge = types.SimpleNamespace(
            detect=lambda: True,
            list_companion_targets_rich=lambda: [
                {
                    "id": "20000011",
                    "umo": "aiocqhttp:GroupMessage:20000011",
                    "platform": "aiocqhttp",
                },
                {
                    "id": "20000012",
                    "umo": "discord:GuildMessage:20000012",
                    "platform": "discord",
                },
                {
                    "id": "20000013",
                    "umo": "slack:ChannelMessage:20000013",
                    "platform": "slack",
                },
                {
                    "id": "20000014",
                    "umo": "aiocqhttp:FriendMessage:20000014",
                    "platform": "aiocqhttp",
                    "scope_kind": "group",
                },
                {
                    "id": "20000022",
                    "umo": "aiocqhttp:FriendMessage:20000022",
                    "platform": "aiocqhttp",
                    "auth_status": "proactive_denied",
                },
                {
                    "id": "20000033",
                    "umo": "aiocqhttp:FriendMessage:20000033",
                    "platform": "aiocqhttp",
                },
            ],
        )
        plugin_stub = _make_web_plugin(ctx=ctx, store=store, bridge=stub_bridge)
        web_api_stub = VideoWatchWebAPI(plugin_stub, request_getter=lambda: req_holder["req"])
        res_stub = await web_api_stub.api_friends()
        by_id = {t["id"]: t for t in res_stub["data"]["companion_targets"]}
        for blocked_id in ("20000011", "20000012", "20000013", "20000014", "20000022"):
            assert by_id[blocked_id]["proactive_authorized"] is False
            assert by_id[blocked_id]["auth_status"] == "proactive_denied"
        assert by_id["20000033"]["proactive_authorized"] is True
        assert by_id["20000033"]["auth_status"] == "authorized"
        assert [t["id"] for t in res_stub["data"]["companion_share_summary"]["effective_targets"]] == [
            "20000033"
        ]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_submit_proactive_share_explicit_non_private_target_user_ids_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #35 P2: Manually configured target_user_ids pointing to non-private scopes are rejected in Path 1A."""
    # Case 1: proactive_denied() returns False for all targets, yet group/guild scopes are strictly
    # skipped with proactive_denied while the paired private target in the same list still succeeds.
    api = _FakeMultiTargetPCAPI(
        candidates=("90000001", "90000002", "90000003"),
        core_candidates=("90000003",),
        denied_ids=set(),
        expose_proactive_denied=True,
    )
    orig_resolve = api.mobile_target_context

    def _mixed_scope_resolve(uid: str) -> Any:
        session, app, target_ctx = orig_resolve(uid)
        if uid == "90000001":
            target_ctx.scope = types.SimpleNamespace(
                platform=target_ctx.scope.platform,
                native_scope_id=target_ctx.scope.native_scope_id,
                kind="group",
            )
        elif uid == "90000002":
            target_ctx.scope = types.SimpleNamespace(
                platform=target_ctx.scope.platform,
                native_scope_id=target_ctx.scope.native_scope_id,
                kind=types.SimpleNamespace(value="guild"),
            )
        elif uid == "90000003":
            target_ctx.scope = types.SimpleNamespace(
                platform=target_ctx.scope.platform,
                native_scope_id=target_ctx.scope.native_scope_id,
                kind="private",
            )
        return (session, app, target_ctx)

    api.mobile_target_context = _mixed_scope_resolve  # type: ignore[assignment]
    contacted_uids: list[str] = []
    orig_contact = api.proactive.contact

    async def _recording_contact(ctx: Any, opp: Any, intents: Any, **kwargs: Any) -> Any:
        contacted_uids.append(str(ctx.scope.native_scope_id))
        return await orig_contact(ctx, opp, intents, **kwargs)

    api.proactive.contact = _recording_contact
    _install_fake_pc(monkeypatch, api)

    # 1A. Only non-private targets configured -> 0 contact() calls, both skipped with proactive_denied
    bridge_only_non_private = CompanionBridge(
        context=None,
        config=CompanionBridgeConfig(target_user_ids=("90000001", "90000002")),
    )
    out_blocked = await bridge_only_non_private.submit_proactive_share(
        _sample_digest(), reason="p2-non-private-explicit"
    )
    assert out_blocked.accepted is False
    assert out_blocked.delivered_count == 0
    assert out_blocked.skipped_count == 2
    assert out_blocked.failed_count == 0
    assert all(item.skipped is True and item.reason == "proactive_denied" for item in out_blocked.outcomes)
    assert contacted_uids == []

    # 1B. Mixed explicit list (group + guild + private) -> only private target receives contact()
    bridge_mixed = CompanionBridge(
        context=None,
        config=CompanionBridgeConfig(target_user_ids=("90000001", "90000002", "90000003")),
    )
    out_mixed = await bridge_mixed.submit_proactive_share(
        _sample_digest(), reason="p2-mixed-explicit"
    )
    assert out_mixed.accepted is True
    assert out_mixed.delivered_count == 1
    assert out_mixed.skipped_count == 2
    assert out_mixed.failed_count == 0
    assert contacted_uids == ["90000003"]

    # Case 2: Legacy PC without proactive_denied also blocks non-private targets before contact()
    legacy_api = _FakeMultiTargetPCAPI(
        candidates=("90000001",),
        core_candidates=(),
        denied_ids=set(),
        expose_proactive_denied=False,
    )
    orig_legacy_resolve = legacy_api.mobile_target_context

    def _legacy_group_resolve(uid: str) -> Any:
        session, app, target_ctx = orig_legacy_resolve(uid)
        target_ctx.scope = types.SimpleNamespace(
            platform=target_ctx.scope.platform,
            native_scope_id=target_ctx.scope.native_scope_id,
            kind="group",
        )
        return (session, app, target_ctx)

    legacy_api.mobile_target_context = _legacy_group_resolve  # type: ignore[assignment]
    legacy_calls: list[Any] = []

    async def _legacy_contact(*args: Any, **kwargs: Any) -> Any:
        legacy_calls.append((args, kwargs))
        raise AssertionError("proactive.contact must NEVER be called for non-private scopes")

    legacy_api.proactive.contact = _legacy_contact
    _install_fake_pc(monkeypatch, legacy_api)

    bridge_legacy = CompanionBridge(
        context=None,
        config=CompanionBridgeConfig(target_user_ids=("90000001",)),
    )
    out_legacy = await bridge_legacy.submit_proactive_share(
        _sample_digest(), reason="p2-non-private-legacy"
    )
    assert out_legacy.accepted is False
    assert out_legacy.delivered_count == 0
    assert legacy_calls == []
