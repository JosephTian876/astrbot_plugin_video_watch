"""Synthetic accounts only. These tests never resolve a media URL or open a socket."""

import asyncio
import json
from types import SimpleNamespace as NS

import httpx
import pytest

from video_watch.companion import room_media
from video_watch.companion.bridge import CompanionBridge
from video_watch.providers.bilibili import room_playback
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.web.api import VideoWatchWebAPI

PARAMS = dict(bvid="BV1234567890", cid="7", qn="80", fnver="0", fnval="4048", fourk="1", try_look="1")
URL = "https://synthetic.bilivideo.com/not-fetched"


def setup_room(tmp_path, name="A"):
    auth = BilibiliAuthManager(tmp_path / name)
    auth._sessdata = f"placeholder-{name}"
    auth._bili_jct = "placeholder"
    auth._mid = ord(name)
    auth.buvid3, auth.buvid4, auth.buvid_fetched_at = "synthetic-b3", "synthetic-b4", 9_999_999_999.0
    uid = "00002468"
    scope = NS(kind=NS(value="private"), platform="qq", bot_id="bot-" + name,
               account_id="account-" + name, native_scope_id=uid)
    ctx = NS(scope=scope, actor=NS(principal=NS(native_account_id=uid)), key="window-" + name,
             role_binding=NS(role=NS(subject_id="same-role")))
    api = NS(mobile_pairing_candidates=lambda: [uid], mobile_target_context=lambda u: (None, object(), ctx))
    bridge = CompanionBridge(None, {})
    bridge.discover_api = lambda: (api, "synthetic", "")
    plugin = NS(bili_auth=auth, bridge=bridge)
    plugin.room_media = room_media.RoomMediaAccess(plugin)
    context = dict(schema=room_media.SCHEMA, session_id="room-" + name, window_id=ctx.key,
                   platform=scope.platform, bot_id=scope.bot_id, account_id=scope.account_id,
                   user_id=uid, role_id="same-role")
    return plugin, context, ctx


def toggle(service, action):
    row, = service.dashboard("list")["targets"]
    result = service.dashboard(action, row["selector"])
    assert result["targets"][0]["active"] is (action == "grant")
    assert service.dashboard(action, row["selector"]) is None


def fake_service(monkeypatch, handler):
    def client(config, *, follow_redirects, timeout):
        assert follow_redirects is False
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    monkeypatch.setattr(room_playback, "build_httpx_client", client)


def response(quality=80):
    track = dict(base_url=URL, id=80, bandwidth=9000, Cookie="private-marker", user={"id": 1})
    return httpx.Response(200, json={"code": 0, "data": {"quality": quality, "mid": 9999, "headers": {},
        "dash": {"video": [{**track, "codecs": "avc1"}], "audio": [{**track, "codecs": "mp4a"}]}}})


@pytest.mark.asyncio
async def test_explicit_dashboard_grant_and_synthetic_account_isolation(tmp_path, monkeypatch, caplog):
    a, ca, _ = setup_room(tmp_path)
    b, cb, _ = setup_room(tmp_path, "B")
    service = a.room_media
    assert service.binding(ca) is None
    api = VideoWatchWebAPI(a, request_getter=lambda: NS(username=""))
    with pytest.raises(PermissionError):
        await api.api_room_media()
    api._request_getter = lambda: NS(username="operator", json=lambda default: {"action": "list"})
    panel = await api.api_room_media()
    assert panel["status"] == "ok" and panel["data"]["targets"][0]["active"] is False
    assert ca["user_id"] not in json.dumps(panel)
    for plugin in a, b:
        toggle(plugin.room_media, "grant")
    ga, gb = service.binding(ca), b.room_media.binding(cb)
    assert ga and gb and ga != gb
    assert not service.binding(cb) and not b.room_media.binding(ca)
    calls = []

    async def handler(req):
        assert req.url.host == "api.bilibili.com" and req.url.path == "/x/player/playurl"
        assert dict(req.url.params) == PARAMS and req.method == "GET"
        account, = [n for n in "AB" if "placeholder-" + n in req.headers["cookie"]]
        calls.append(account)
        await asyncio.sleep(0)
        return response(80 if account == "A" else 64)

    fake_service(monkeypatch, handler)
    ra, rb = await asyncio.gather(service.resolve(context=ca, **ga, params=PARAMS),
                                  b.room_media.resolve(context=cb, **gb, params=PARAMS))
    assert [r["data"]["quality"] for r in (ra, rb)] == [80, 64]
    for raw in (json.dumps([ra, rb, ga, gb, panel]), caplog.text):
        for marker in ("Cookie", "headers", "private-marker", "placeholder-", '"mid"'):
            assert marker not in raw
    assert ra["data"]["dash"]["video"][0]["baseUrl"] == URL
    toggle(service, "revoke")
    toggle(service, "grant")
    assert service.binding(ca)["revision"] > ga["revision"]
    assert b.room_media.binding(cb) == gb
    assert await service.resolve(context=ca, **ga, params=PARAMS) is None
    assert await service.resolve(context=ca, **gb, params=PARAMS) is None
    assert sorted(calls) == ["A", "B"]


@pytest.mark.asyncio
async def test_expiry_mismatch_unsupported_and_invalid_requests_are_offline(tmp_path, monkeypatch):
    now = [0]
    monkeypatch.setattr(room_media, "time", NS(monotonic=lambda: now[0]))
    plugin, ctx, context = setup_room(tmp_path)
    service = plugin.room_media
    fake_service(monkeypatch, lambda request: pytest.fail("unexpected API call"))
    toggle(service, "grant")
    grant = service.binding(ctx)
    for key in ctx:
        assert not await service.resolve(context={**ctx, key: "other"}, **grant, params=PARAMS)
    for patch in (dict(bvid="BV1"), dict(cid=-1), dict(qn="01"), dict(url=URL), dict(headers={}),
                  dict(platform="proxy"), dict(fnval=True), dict(bvid="BV1234567890\n")):
        assert not await service.resolve(context=ctx, **grant, params={**PARAMS, **patch})
    context.scope.kind.value = "group"
    assert not service.binding(ctx)
    context.scope.kind.value = "private"
    now[0] = 121
    assert not await service.resolve(context=ctx, **grant, params=PARAMS)
    assert service.binding(ctx)["binding_id"] != grant["binding_id"]
    now[0] = 7201
    assert not service.binding(ctx)
    toggle(service, "grant")
    active = service.binding(ctx)
    plugin.bili_auth.login_generation = object()
    assert not service.binding(ctx)
    assert not await service.resolve(context=ctx, **active, params=PARAMS)
    old = service.dashboard("list")["targets"][0]["selector"]
    plugin.bili_auth._mid += 1
    assert not service.dashboard("grant", old)
    plugin.bridge.discover_api = lambda: (NS(mobile_pairing_candidates=lambda: [ctx["user_id"]]), "", "")
    assert service.dashboard("list")["targets"] == []
    del plugin.bili_auth.login_generation
    assert not service.dashboard("list")["available"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoke", "login", "role", "disconnect", "close", "redirect", "limit"])
async def test_resolution_rechecks_before_return(change, tmp_path, monkeypatch):
    plugin, ctx, live = setup_room(tmp_path)
    service = plugin.room_media
    toggle(service, "grant")
    grant = service.binding(ctx)
    requests = []

    def handler(req):
        requests.append(req.url.host)
        if change == "revoke":
            toggle(service, "revoke")
        elif change == "login":
            plugin.bili_auth.login_generation = object()
        elif change == "role":
            live.role_binding.role.subject_id = "other"
        elif change == "disconnect":
            plugin.bridge.discover_api = lambda: (None, "none", "")
        elif change == "close":
            service.close()
        elif change == "redirect":
            return httpx.Response(302, headers={"Location": "https://other.invalid/"})
        elif change == "limit":
            return httpx.Response(200, content=b" " * 524289)
        return response()

    fake_service(monkeypatch, handler)
    assert await service.resolve(context=ctx, **grant, params=PARAMS) is None
    assert requests == ["api.bilibili.com"]


def test_response_allows_only_media_tracks():
    for url in ("https://evil.invalid", "https://good.bilivideo.com.evil.invalid/file",
                "https://user@a.bilivideo.com/file", "data:text/html,ignored", "https://a.bilivideo.com:81/"):
        assert room_playback._selection(dict(code=0, data=dict(durl=[dict(url=url)]))) is None
    assert room_playback._selection(dict(code=0, data=dict(quality=16, durl=[dict(url=URL, extra=3)]))) == {
        "code": 0, "data": {"quality": 16, "durl": [{"url": URL}]}}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["profile", "health", "rotation", "import", "qr"])
async def test_previous_account_response_cannot_write_after_switch(operation, tmp_path):
    def handler(req):
        if operation == "health" and req.url.path.endswith("/nav"):
            return httpx.Response(200, json=dict(code=0, data=dict(isLogin=True, mid=11)))
        auth.login_generation = object()
        auth._mid = 22
        auth._sessdata = "account-B"
        auth._uname = "B"
        return httpx.Response(200, json=dict(code=-101, data=dict(code=0, isLogin=False)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        auth._mid = 11
        auth.buvid3, auth.buvid4, auth.buvid_fetched_at = "first", "second", 9999999999
        auth._sessdata, auth._bili_jct, auth._refresh_token = "account-A", "test", "example"
        if operation == "profile":
            await auth.refresh_account_profile()
        elif operation == "health":
            assert (await auth.check_cookie_health())["reason"] == "login_changed"
        elif operation == "rotation":
            assert (await auth.refresh_cookies())["reason"] == "login_changed"
        elif operation == "import":
            assert (await auth.import_cookies("SESSDATA=example; bili_jct=example"))["reason"] == "login_changed"
        else:
            await auth.poll_qr_login("synthetic")
        assert (auth.self_mid, auth._sessdata, auth._uname) == (22, "account-B", "B")


@pytest.mark.asyncio
async def test_room_media_duration_options_and_persistent_never_expire_lifecycle(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(room_media, "time", NS(monotonic=lambda: now[0]))
    plugin, ctx, live = setup_room(tmp_path, "P")
    service = plugin.room_media

    # Reject unknown / non-string durations fail-closed
    sel = service.dashboard("list")["targets"][0]["selector"]
    for bad in ("1h", "forever", "999h", 3600, True):
        assert service.dashboard("grant", sel, bad) is None

    # 24h grant works and expires after 86400s
    g24 = service.dashboard("grant", sel, "24h")
    assert g24["targets"][0]["active"] is True
    assert g24["targets"][0]["duration_mode"] == "24h"
    assert g24["targets"][0]["never_expire"] is False
    assert service.binding(ctx) is not None
    now[0] = 100.0 + 86_300.0
    assert service.binding(ctx) is not None
    now[0] = 100.0 + 86_401.0
    assert service.binding(ctx) is None

    # Grant "never" via authenticated Web API
    sel2 = service.dashboard("list")["targets"][0]["selector"]
    api = VideoWatchWebAPI(
        plugin,
        request_getter=lambda: NS(
            username="operator",
            json=lambda default: {"action": "grant", "selector": sel2, "duration": "never"},
        ),
    )
    panel = await api.api_room_media()
    assert panel["status"] == "ok"
    target_row = panel["data"]["targets"][0]
    assert target_row["active"] is True
    assert target_row["duration_mode"] == "never"
    assert target_row["never_expire"] is True
    assert target_row["seconds_left"] == 0

    # Persisted file contains no Cookie / secret material
    grants_file = plugin.bili_auth.data_dir / room_media.PERSISTED_GRANTS_FILENAME
    assert grants_file.is_file()
    raw_store = grants_file.read_text(encoding="utf-8")
    for secret in ("placeholder-P", "Cookie", "SESSDATA", "bili_jct"):
        assert secret not in raw_store

    # Survives long monotonic time without auto-expiring (offer tokens still rotate every 120s)
    offer1 = service.binding(ctx)
    assert offer1 is not None
    now[0] = 100.0 + 10 * 365 * 86_400.0
    offer2 = service.binding(ctx)
    assert offer2 is not None and offer2["binding_id"] != offer1["binding_id"]

    # Survives plugin restart (close + new RoomMediaAccess with same logged-in self_mid)
    service.close()
    assert grants_file.is_file()
    reloaded = room_media.RoomMediaAccess(plugin)
    plugin.room_media = reloaded
    reloaded_list = reloaded.dashboard("list")
    assert reloaded_list["targets"][0]["active"] is True
    assert reloaded_list["targets"][0]["never_expire"] is True
    reloaded_offer = reloaded.binding(ctx)
    assert reloaded_offer is not None

    # Strict scope/user/group isolation still enforced after reload
    assert reloaded.binding({**ctx, "user_id": "99999999"}) is None
    live.scope.kind.value = "group"
    assert reloaded.binding(ctx) is None
    live.scope.kind.value = "private"
    assert reloaded.binding(ctx) is not None

    # Manual revoke clears both memory and disk immediately
    rev_sel = reloaded.dashboard("list")["targets"][0]["selector"]
    rev = reloaded.dashboard("revoke", rev_sel)
    assert rev["targets"][0]["active"] is False
    assert not grants_file.exists()
    assert reloaded.binding(ctx) is None


@pytest.mark.asyncio
async def test_persistent_room_grant_invalidates_on_logout_account_switch_and_tamper(tmp_path):
    plugin, ctx, _ = setup_room(tmp_path, "Q")
    service = plugin.room_media
    grants_file = plugin.bili_auth.data_dir / room_media.PERSISTED_GRANTS_FILENAME

    # 1. Logout immediately wipes persisted grants (even before reloading)
    sel = service.dashboard("list")["targets"][0]["selector"]
    assert service.dashboard("grant", sel, "never")["targets"][0]["never_expire"] is True
    assert grants_file.is_file()
    await plugin.bili_auth.logout()
    assert not grants_file.exists()
    assert service.binding(ctx) is None

    # 2. Account switch (different self_mid on reload) discards & deletes persisted grants fail-closed
    plugin.bili_auth._sessdata = "placeholder-Q2"
    plugin.bili_auth._bili_jct = "placeholder"
    plugin.bili_auth._mid = 500
    plugin.bili_auth.login_generation = object()
    service2 = room_media.RoomMediaAccess(plugin)
    plugin.room_media = service2
    sel2 = service2.dashboard("list")["targets"][0]["selector"]
    assert service2.dashboard("grant", sel2, "never")["targets"][0]["never_expire"] is True
    assert grants_file.is_file()

    # Simulate cold boot logged in as a DIFFERENT Bilibili account (mid=501)
    plugin.bili_auth._mid = 501
    plugin.bili_auth.login_generation = object()
    switched = room_media.RoomMediaAccess(plugin)
    plugin.room_media = switched
    assert switched.binding(ctx) is None
    assert switched.dashboard("list")["targets"][0]["active"] is False
    assert not grants_file.exists()

    # 3. In-process login_generation rotation immediately wipes both memory & persisted file
    sel3 = switched.dashboard("list")["targets"][0]["selector"]
    assert switched.dashboard("grant", sel3, "never")["targets"][0]["never_expire"] is True
    assert grants_file.is_file()
    plugin.bili_auth.login_generation = object()
    assert switched.binding(ctx) is None
    assert not grants_file.exists()

    # 4. Corrupt / tampered persisted file fails closed and self-cleans
    grants_file.write_text("{not-valid-json", encoding="utf-8")
    fresh = room_media.RoomMediaAccess(plugin)
    plugin.room_media = fresh
    assert fresh.binding(ctx) is None
    assert not grants_file.exists()


def test_room_media_route_name_and_friendly_role_label(tmp_path):
    plugin, ctx, live = setup_room(tmp_path, "L")
    live.role_binding.role.display_name = "小晴"
    api = VideoWatchWebAPI(plugin)
    routes = {r for r, _h, _m, _d in api.route_specs()}
    assert "/astrbot_plugin_video_watch/bilibili/room-access" in routes
    panel = plugin.room_media.dashboard("list")
    assert panel is not None and panel["targets"]
    label = panel["targets"][0]["label"]
    assert "小晴" in label
    assert ctx["user_id"] not in label
    assert ctx["account_id"] not in label


def test_room_media_dashboard_assets_and_standalone_mock():
    from pathlib import Path
    import re

    root = Path(__file__).resolve().parent.parent
    css = (root / "views" / "dashboard" / "styles.css").read_text(encoding="utf-8")
    js = (root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")

    panel_match = re.search(r"#room-access-panel\s*\{([^}]+)\}", css)
    assert panel_match is not None
    assert "border-radius: var(--r-md);" in panel_match.group(1)
    assert "border-radius: 14px;" not in panel_match.group(1)

    # Touch target min-height must stay inside coarse/mobile media query so desktop rows align
    assert re.search(r"@media\s*\(pointer:\s*coarse\),\s*\(max-width:\s*760px\)\s*\{[^}]*\.room-access\s+\.btn\s*\{\s*min-height:\s*40px;\s*\}", css)
    assert not re.search(r"(?m)^\.room-access\s+\.btn\s*\{\s*min-height:\s*40px;\s*\}", css)

    # Standalone mock bridge implements bilibili/room-access with grant/revoke/duration_options
    mock_start = js.index("function createStandaloneMockBridge()")
    mock_end = js.index("3. Application State", mock_start)
    mock_block = js[mock_start:mock_end]
    assert 'clean === "bilibili/room-access"' in mock_block
    assert "duration_options" in mock_block
    assert "roomAccessGrants" in mock_block
