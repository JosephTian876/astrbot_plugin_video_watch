"""Unit tests for Bilibili RSA-OAEP cookie refresh, media header facade, tool trim, role timezone, and memory_companion fallback."""

from __future__ import annotations

import ast
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.models import VideoDigest
from video_watch.providers.bilibili.auth import (
    BilibiliAuthManager,
    build_correspond_path,
    extract_refresh_csrf,
)


def test_build_correspond_path_oaep_roundtrip_and_extract_csrf() -> None:
    """Verify RSA-OAEP(SHA-256) correspondPath encryption roundtrip and HTML refresh_csrf parsing."""
    # 1. Production Bilibili RSA public key encrypts cleanly to lowercase hex
    hex_path = build_correspond_path(1_733_700_000_123)
    assert len(hex_path) == 256  # 1024-bit RSA ciphertext = 128 bytes = 256 hex chars
    assert hex_path == hex_path.lower()
    int(hex_path, 16)

    # 2. Cryptographic OAEP-SHA256 roundtrip against an ephemeral RSA keypair
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    ts_ms = 1_750_000_123_456
    cipher_hex = build_correspond_path(ts_ms, public_key_pem=pub_pem)
    plain = priv.decrypt(
        bytes.fromhex(cipher_hex),
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    assert plain == f"refresh_{ts_ms}".encode("utf-8")

    # 3. HTML extraction
    html = '<html><body><div id="1-name">  csrf_token_998877  </div></body></html>'
    assert extract_refresh_csrf(html) == "csrf_token_998877"
    assert extract_refresh_csrf("<html><body>no div</body></html>") == ""


@pytest.mark.asyncio
async def test_bilibili_cookie_auto_refresh_rotation_and_no_secret_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Full RSA-OAEP silent refresh rotates cookies, confirms old refresh_token, persists atomically, and logs zero secrets."""
    old_sess = "OLD_SESSDATA_SECRET_111"
    old_jct = "OLD_JCT_SECRET_222"
    old_rt = "OLD_REFRESH_TOKEN_SECRET_333"
    new_sess = "NEW_SESSDATA_SECRET_444"
    new_jct = "NEW_JCT_SECRET_555"
    new_rt = "NEW_REFRESH_TOKEN_SECRET_666"
    correspond_csrf = "CORRESPOND_CSRF_SECRET_777"

    session_file = tmp_path / "bili_session.json"
    session_file.write_text(
        json.dumps(
            {
                "buvid3": "B3_FIXED",
                "buvid4": "B4_FIXED",
                "buvid_fetched_at": 9_999_999_999.0,
                "SESSDATA": old_sess,
                "bili_jct": old_jct,
                "DedeUserID": "10086",
                "refresh_token": old_rt,
                "need_refresh": True,
            }
        ),
        encoding="utf-8",
    )

    seen_requests: list[tuple[str, str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        cookie_hdr = request.headers.get("cookie", "")
        body_text = request.content.decode("utf-8", errors="ignore")
        seen_requests.append((request.method, url, cookie_hdr, body_text))

        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "mid": 10086,
                        "uname": "测试用户",
                        "face": "https://example.com/a.jpg",
                        "level_info": {"current_level": 6},
                    },
                },
            )
        if "/x/passport-login/web/cookie/info" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"refresh": True, "timestamp": 1_750_000_000_000}},
            )
        if "/correspond/1/" in url:
            assert old_sess in cookie_hdr
            return httpx.Response(
                200,
                text=f'<html><div id="1-name">{correspond_csrf}</div></html>',
            )
        if "/x/passport-login/web/cookie/refresh" in url:
            assert old_sess in cookie_hdr
            assert f"refresh_csrf={correspond_csrf}" in body_text
            assert f"refresh_token={old_rt}" in body_text
            assert f"csrf={old_jct}" in body_text
            return httpx.Response(
                200,
                headers=[
                    ("set-cookie", f"SESSDATA={new_sess}; Path=/; HttpOnly"),
                    ("set-cookie", f"bili_jct={new_jct}; Path=/"),
                    ("set-cookie", "DedeUserID=10086; Path=/"),
                ],
                json={"code": 0, "data": {"refresh_token": new_rt}},
            )
        if "/x/passport-login/web/confirm/refresh" in url:
            # Confirm MUST use NEW cookies + NEW csrf + OLD refresh_token
            assert new_sess in cookie_hdr
            assert f"csrf={new_jct}" in body_text
            assert f"refresh_token={old_rt}" in body_text
            return httpx.Response(200, json={"code": 0, "message": "0"})
        raise AssertionError(f"Unexpected URL: {url}")

    caplog.set_level(logging.DEBUG)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        health = await auth.check_cookie_health(auto_refresh=True)

        assert health["ok"] is True
        assert health["refreshed"] is True
        assert health["need_refresh"] is False
        assert health["reason"] == "refreshed"

        cookies = auth.get_cookies_dict(include_auth=True)
        assert cookies["SESSDATA"] == new_sess
        assert cookies["bili_jct"] == new_jct

        # Safe media headers include Cookie/UA/Referer and NEVER refresh_token
        media_hdrs = auth.get_media_headers(include_auth=True)
        assert new_sess in media_hdrs["Cookie"]
        assert "User-Agent" in media_hdrs and "Referer" in media_hdrs
        assert new_rt not in json.dumps(media_hdrs)
        assert old_rt not in json.dumps(media_hdrs)

        # Persisted atomically on disk
        reloaded = BilibiliAuthManager(tmp_path, http_client=client)
        assert reloaded.get_cookies_dict(include_auth=True)["SESSDATA"] == new_sess
        assert reloaded.has_refresh_token() is True

    # Zero credentials leaked to video_watch logs
    vw_logs = "\n".join(
        rec.getMessage() for rec in caplog.records if rec.name.startswith("video_watch")
    )
    for secret in (old_sess, old_jct, old_rt, new_sess, new_jct, new_rt, correspond_csrf):
        assert secret not in vw_logs


@pytest.mark.asyncio
async def test_bilibili_refresh_failure_preserves_existing_session(tmp_path: Path) -> None:
    """If Bilibili correspond/refresh fails, existing valid cookies stay untouched."""
    session_file = tmp_path / "bili_session.json"
    session_file.write_text(
        json.dumps(
            {
                "buvid3": "B3",
                "buvid4": "B4",
                "buvid_fetched_at": 9_999_999_999.0,
                "SESSDATA": "KEEP_ME_SESS",
                "bili_jct": "KEEP_ME_JCT",
                "DedeUserID": "12345",
                "refresh_token": "KEEP_ME_RT",
                "need_refresh": True,
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream busy")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        res = await auth.refresh_cookies(timestamp_ms=1_750_000_000_000)
        assert res["ok"] is False
        assert res["refreshed"] is False
        assert auth.get_cookies_dict(include_auth=True)["SESSDATA"] == "KEEP_ME_SESS"


def test_video_selftest_removed_from_llm_tools_while_command_retained() -> None:
    """AST guard: video_selftest is no longer decorated as @filter.llm_tool, while /video selftest stays intact."""
    main_path = Path(__file__).resolve().parent.parent / "main.py"
    src = main_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    plugin_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VideoWatchPlugin"
    )
    llm_tools: list[str] = []
    has_selftest_method = False
    has_cmd_selftest = False
    has_media_headers_facade = False

    for node in plugin_cls.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name == "video_selftest":
            has_selftest_method = True
        if node.name == "cmd_video_selftest":
            has_cmd_selftest = True
        if node.name == "get_bilibili_media_headers":
            has_media_headers_facade = True
        for dec in node.decorator_list:
            dec_src = ast.get_source_segment(src, dec) or ""
            if "llm_tool" in dec_src:
                llm_tools.append(node.name)

    assert has_selftest_method is True
    assert has_cmd_selftest is True
    assert has_media_headers_facade is True
    assert "video_selftest" not in llm_tools
    assert set(llm_tools) == {
        "video_watch",
        "video_hot",
        "video_browse",
        "rewatch_video_segment",
        "save_to_watchlist",
        "search_watched",
        "video_comment_at_owner",
        "video_proactive_browse",
    }


@pytest.mark.asyncio
async def test_plugin_bilibili_media_headers_and_duck_facade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VideoWatchPlugin exposes get_bilibili_media_headers + check_cookie/refresh_cookie/_headers safely."""
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)

    session_file = tmp_path / "bili_session.json"
    session_file.write_text(
        json.dumps(
            {
                "buvid3": "B3_FACADE",
                "buvid4": "B4_FACADE",
                "buvid_fetched_at": 9_999_999_999.0,
                "SESSDATA": "FACADE_SESS",
                "bili_jct": "FACADE_JCT",
                "DedeUserID": "20001",
                "refresh_token": "FACADE_RT",
                "need_refresh": False,
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"isLogin": True, "mid": 20001, "uname": "测试号"}},
            )
        if "/x/passport-login/web/cookie/info" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"refresh": False, "timestamp": 1_750_000_000_000}},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        plugin = object.__new__(plugin_main.VideoWatchPlugin)
        plugin.bili_auth = BilibiliAuthManager(tmp_path, http_client=client)

        async def _noop_init() -> None:
            return None

        plugin._ensure_initialized = _noop_init  # type: ignore[method-assign]

        hdrs = await plugin.get_bilibili_media_headers(auto_refresh=True)
        assert "Cookie" not in hdrs and "FACADE_" not in json.dumps(hdrs)
        assert plugin._headers() == hdrs and hdrs["User-Agent"]
        assert "FACADE_SESS" in plugin.bili_auth.get_media_headers()["Cookie"]

        ok, reason = await plugin.check_cookie()
        assert ok is True and reason == "ok"


@pytest.mark.asyncio
async def test_bridge_uses_role_real_timezone_for_daily_cap_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bridge resolves role's real IANA timezone instead of hardcoded Asia/Shanghai."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    import video_watch.companion.bridge as bridge_mod

    try:
        ZoneInfo("America/New_York")
        ZoneInfo("Europe/Vienna")
    except ZoneInfoNotFoundError:
        _fallback_zones = {
            "America/New_York": timezone(timedelta(hours=-5)),
            "Europe/Vienna": timezone(timedelta(hours=1)),
            "Asia/Shanghai": timezone(timedelta(hours=8)),
        }
        monkeypatch.setattr(
            bridge_mod,
            "ZoneInfo",
            lambda name: _fallback_zones[name],
        )

    bridge = CompanionBridge(context=None, config=CompanionBridgeConfig())

    # 2026-12-09 01:00 UTC:
    # - Asia/Shanghai (UTC+8) -> 2026-12-09
    # - America/New_York (UTC-5) -> 2026-12-08
    at_utc = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)
    fake_target = SimpleNamespace(
        key="ctx-ny",
        user_id="u1",
        timezone="America/New_York",
        role_binding=SimpleNamespace(role=SimpleNamespace(subject_id="role-ny")),
        scope=None,
    )
    fake_app = SimpleNamespace(role_life=None)

    resolved_tz = await bridge._resolve_role_timezone_name(
        api=None,
        application=fake_app,
        target_ctx=fake_target,
        at=at_utc,
    )
    assert resolved_tz == "America/New_York"

    status, ctx_key, local_day_iso = await bridge._check_unified_companion_write_cap(
        api=None,
        application=fake_app,
        target_ctx=fake_target,
        activity_id="video-watch-tz1",
        cap=2,
        at=at_utc,
    )
    assert status == "allowed"
    assert ctx_key == "ctx-ny"
    assert local_day_iso == "2026-12-08"

    # Also verify preferences quiet_timezone is honored when target_ctx has no direct timezone attr
    fake_target_pref = SimpleNamespace(
        key="ctx-vienna",
        user_id="u2",
        role_binding=SimpleNamespace(role=SimpleNamespace(subject_id="role-vienna")),
        scope=None,
    )
    fake_prefs = SimpleNamespace(values={"quiet_timezone": "Europe/Vienna"})
    fake_app_pref = SimpleNamespace(
        role_life=None,
        proactive=SimpleNamespace(
            preferences=SimpleNamespace(read=lambda ctx, observed_at=None: fake_prefs)
        ),
    )
    # 2026-12-08 20:00 UTC: Asia/Shanghai is 2026-12-09, Europe/Vienna (UTC+1) is 2026-12-08
    at_utc2 = datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc)
    resolved_tz2 = await bridge._resolve_role_timezone_name(
        api=None,
        application=fake_app_pref,
        target_ctx=fake_target_pref,
        at=at_utc2,
    )
    assert resolved_tz2 == "Europe/Vienna"

    status2, _, local_day_iso2 = await bridge._check_unified_companion_write_cap(
        api=None,
        application=fake_app_pref,
        target_ctx=fake_target_pref,
        activity_id="video-watch-tz2",
        cap=2,
        at=at_utc2,
    )
    assert status2 == "allowed"
    assert local_day_iso2 == "2026-12-08"


@pytest.mark.asyncio
async def test_bridge_fallback_writes_memory_companion_with_idempotent_external_event_id() -> None:
    """When private_companion is absent, bridge falls back to memory_companion.record_persona_life idempotently."""
    calls: list[dict[str, Any]] = []

    class FakeMemoryCompanionBridge:
        async def record_persona_life(self, *, content: str, **kwargs: Any) -> str:
            calls.append({"content": content, **kwargs})
            return f"mc-mem-{len(calls)}"

    fake_mc_star = SimpleNamespace(memory_companion=FakeMemoryCompanionBridge())

    class FakeContext:
        def get_registered_star(self, name: str) -> Any:
            if name == "astrbot_plugin_memory_companion":
                return SimpleNamespace(star_cls=fake_mc_star)
            return None

        def get_all_stars(self) -> list[Any]:
            return []

    bridge = CompanionBridge(context=FakeContext(), config=CompanionBridgeConfig())
    digest = VideoDigest(
        platform="bilibili",
        media_id="BV1mc0000001",
        title_or_desc="夜曲独奏现场",
        author_name="古典频道",
        summary="安静耐听的钢琴独奏",
        taste_reason="音色克制耐听",
        self_score=8.5,
    )
    at = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    res1 = await bridge.record_watch_to_companion(digest, silent=True, daily_activity_cap=2, now=at)
    assert res1["ok"] is True
    assert res1["w2_pushed"] is True
    assert res1["w2_memory_id"] == "mc-mem-1"
    assert res1["w2_backend"] == "memory_companion_direct"
    assert len(calls) == 1
    assert calls[0]["external_event_id"] == "video_watch:bilibili:BV1mc0000001"
    assert calls[0]["metadata"]["external_event_id"] == "video_watch:bilibili:BV1mc0000001"

    # Re-recording the same video is idempotent (no second write)
    res2 = await bridge.record_watch_to_companion(digest, silent=True, daily_activity_cap=2, now=at)
    assert res2["ok"] is True
    assert res2["w3_status"] == "already_recorded"
    assert len(calls) == 1

    # Comment interaction also falls back with deterministic external_event_id
    comment_item = SimpleNamespace(
        rpid=888001,
        feed_kind="at",
        sender_name="阿明",
        title="夜曲独奏现场",
        content="这段太好听了",
    )
    cres = await bridge.record_comment_interaction_to_companion(
        comment_item, "确实，尾音处理很细腻", daily_activity_cap=2, now=at
    )
    assert cres["ok"] is True
    assert cres["w2_pushed"] is True
    assert len(calls) == 2
    assert calls[1]["external_event_id"] == "video_watch:bili_comment:888001"

    # Daily cap (=2) blocks a third write on the same day
    digest2 = VideoDigest(
        platform="bilibili",
        media_id="BV1mc0000002",
        title_or_desc="第三条视频",
        author_name="UP2",
        summary="超过今日上限",
        self_score=9.0,
    )
    res3 = await bridge.record_watch_to_companion(digest2, silent=True, daily_activity_cap=2, now=at)
    assert res3["ok"] is False
    assert res3["w3_status"] == "daily_cap_reached"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_auto_cookie_refresh_on_check_cookie_status_and_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """check_cookie(), background loop, and WebUI api_status() silently rotate need_refresh=True sessions with cooldown & safe degradation."""
    from tests.test_main_v1_3_0 import _load_main_with_stubs
    from video_watch.web.api import VideoWatchWebAPI

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)

    def _make_rotation_transport(
        *,
        fail_refresh: bool = False,
        counter: list[int] | None = None,
    ) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if counter is not None:
                counter[0] += 1
            if "/x/web-interface/nav" in url:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "isLogin": True,
                            "mid": 30001,
                            "uname": "自动续期测试号",
                            "face": "https://example.com/u.jpg",
                            "level_info": {"current_level": 2},
                        },
                    },
                )
            if "/x/passport-login/web/cookie/info" in url:
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"refresh": True, "timestamp": 1_760_000_000_000}},
                )
            if "/correspond/1/" in url:
                return httpx.Response(
                    200,
                    text='<html><div id="1-name">AUTO_CSRF_SECRET_999</div></html>',
                )
            if "/x/passport-login/web/cookie/refresh" in url:
                if fail_refresh:
                    return httpx.Response(503, text="upstream busy")
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"refresh_token": "NEW_RT_AUTO_888"}},
                    headers=[
                        ("set-cookie", "SESSDATA=NEW_SESS_AUTO_777; Path=/; HttpOnly"),
                        ("set-cookie", "bili_jct=NEW_JCT_AUTO_666; Path=/"),
                    ],
                )
            if "/x/passport-login/web/confirm/refresh" in url:
                return httpx.Response(200, json={"code": 0, "data": {}})
            raise AssertionError(f"Unexpected URL: {url}")

        return httpx.MockTransport(handler)

    def _seed_session(directory: Path, sess: str, rt: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "bili_session.json").write_text(
            json.dumps(
                {
                    "buvid3": "B3_AUTO",
                    "buvid4": "B4_AUTO",
                    "buvid_fetched_at": 9_999_999_999.0,
                    "SESSDATA": sess,
                    "bili_jct": "OLD_JCT_AUTO",
                    "DedeUserID": "30001",
                    "uname": "自动续期测试号",
                    "level": 2,
                    "refresh_token": rt,
                    "need_refresh": True,
                }
            ),
            encoding="utf-8",
        )

    # 1. check_cookie() auto-rotates need_refresh=True session by default
    dir_facade = tmp_path / "facade"
    _seed_session(dir_facade, "OLD_SESS_FACADE_SECRET", "OLD_RT_FACADE_SECRET")
    async with httpx.AsyncClient(transport=_make_rotation_transport()) as client:
        plugin = object.__new__(plugin_main.VideoWatchPlugin)
        plugin.bili_auth = BilibiliAuthManager(dir_facade, http_client=client)

        async def _noop_init() -> None:
            return None

        plugin._ensure_initialized = _noop_init  # type: ignore[method-assign]
        with caplog.at_level(logging.DEBUG):
            ok, reason = await plugin.check_cookie()
        assert ok is True
        assert reason == "refreshed"
        assert plugin.bili_auth.get_account_info().need_refresh is False
        assert plugin.bili_auth.get_cookies_dict(include_auth=True)["SESSDATA"] == "NEW_SESS_AUTO_777"

    # 2. WebUI api_status() silently refreshes a need_refresh=True session and clears warning text
    dir_web = tmp_path / "web_overview"
    _seed_session(dir_web, "OLD_SESS_WEB_SECRET", "OLD_RT_WEB_SECRET")
    async with httpx.AsyncClient(transport=_make_rotation_transport()) as client:
        bili_auth = BilibiliAuthManager(dir_web, http_client=client)
        assert bili_auth.get_account_info().need_refresh is True

        fake_context = SimpleNamespace(
            get_all_providers=lambda: [],
            get_using_provider=lambda: None,
            get_all_stt_providers=lambda: [],
            get_using_stt_provider=lambda: None,
            platform_manager=SimpleNamespace(get_insts=lambda: []),
        )
        fake_plugin = SimpleNamespace(
            config={},
            context=fake_context,
            bili_auth=bili_auth,
            shared_browser=None,
            dm_client=None,
            bridge=None,
            role_gate=None,
            proactive=None,
            store=None,
            comment_interactor=None,
            _ensure_initialized=_noop_init,
        )
        api = VideoWatchWebAPI(fake_plugin)
        monkeypatch.setattr(api, "_require_operator", lambda: "admin")

        resp = await api.api_status()
        assert resp["status"] == "ok"
        bili_out = resp["data"]["accounts"]["bilibili"]
        assert bili_out["logged_in"] is True
        assert bili_out["need_refresh"] is False
        assert "建议重新扫码" not in bili_out["status_text"]
        serialized = json.dumps(resp, ensure_ascii=False)
        for secret in ("OLD_SESS_WEB_SECRET", "OLD_RT_WEB_SECRET", "NEW_SESS_AUTO_777", "NEW_RT_AUTO_888", "AUTO_CSRF_SECRET_999"):
            assert secret not in serialized
            assert secret not in caplog.text

    # 2b. Background refresh loop rotates a need_refresh=True session and stops cleanly
    dir_bg = tmp_path / "bg_loop"
    _seed_session(dir_bg, "OLD_SESS_BG_SECRET", "OLD_RT_BG_SECRET")
    async with httpx.AsyncClient(transport=_make_rotation_transport()) as client:
        plugin_bg = object.__new__(plugin_main.VideoWatchPlugin)
        plugin_bg.bili_auth = BilibiliAuthManager(dir_bg, http_client=client)
        plugin_bg._bili_cookie_task = None
        plugin_bg._bili_cookie_startup_delay_s = 0.0
        plugin_bg._bili_cookie_check_interval_s = 3600.0
        plugin_bg._start_bili_cookie_refresh_loop()
        import asyncio as _asyncio

        for _ in range(30):
            if plugin_bg.bili_auth.get_account_info().need_refresh is False:
                break
            await _asyncio.sleep(0.02)
        await plugin_bg._stop_bili_cookie_refresh_loop()
        assert plugin_bg._bili_cookie_task is None
        assert plugin_bg.bili_auth.get_account_info().need_refresh is False
        assert plugin_bg.bili_auth.get_cookies_dict(include_auth=True)["SESSDATA"] == "NEW_SESS_AUTO_777"

    # 3. Safe degradation + cooldown when refresh network fails (preserves old cookies & avoids hammering)
    dir_fail = tmp_path / "fail_cooldown"
    _seed_session(dir_fail, "KEEP_FAIL_SESS", "KEEP_FAIL_RT")
    hit_counter = [0]
    async with httpx.AsyncClient(transport=_make_rotation_transport(fail_refresh=True, counter=hit_counter)) as client:
        auth_fail = BilibiliAuthManager(dir_fail, http_client=client)
        res1 = await auth_fail.maybe_auto_refresh(force_probe=False, retry_cooldown_s=1800.0)
        assert res1["skipped"] is False
        assert res1["refreshed"] is False
        assert auth_fail.get_cookies_dict(include_auth=True)["SESSDATA"] == "KEEP_FAIL_SESS"
        calls_after_first = hit_counter[0]
        assert calls_after_first > 0

        # Immediate second call is debounced by cooldown without extra HTTP traffic
        res2 = await auth_fail.maybe_auto_refresh(force_probe=False, retry_cooldown_s=1800.0)
        assert res2["skipped"] is True
        assert res2["reason"] == "cooldown"
        assert hit_counter[0] == calls_after_first


def test_dashboard_css_zero_border_left_and_uses_inset_accent_bars() -> None:
    """views/dashboard/styles.css has zero border-left rules and uses concentric inset ::before bars."""
    css_path = Path(__file__).resolve().parent.parent / "views" / "dashboard" / "styles.css"
    css = css_path.read_text(encoding="utf-8")
    assert "border-left" not in css.lower()
    assert ".scope-banner::before" in css
    assert ".taste-summary-bar::before" in css
    assert ".toast::before" in css
    assert "border-radius: 999px;" in css


@pytest.mark.asyncio
async def test_api_status_exposes_bili_auto_refresh_status_without_secrets(
    tmp_path: Path,
) -> None:
    """api_status() reports non-sensitive Bilibili auto-refresh readiness & last_refreshed_at."""
    from video_watch.web.api import VideoWatchWebAPI

    def _make_api(auth_mgr: BilibiliAuthManager) -> VideoWatchWebAPI:
        fake_plugin = SimpleNamespace(
            PLUGIN_VERSION="1.3.0",
            config={},
            bili_auth=auth_mgr,
            shared_browser=None,
            dm_client=None,
            store=None,
            companion_bridge=None,
            role_gate=None,
            context=None,
        )
        api = VideoWatchWebAPI(fake_plugin)
        api._require_operator = lambda: "tester"  # type: ignore[method-assign]
        return api

    # 1. Logged out
    auth_out = BilibiliAuthManager(tmp_path / "out")
    res_out = await _make_api(auth_out).api_status()
    bili_out = res_out["data"]["accounts"]["bilibili"]
    assert bili_out["auto_refresh_ready"] is False
    assert bili_out["auto_refresh_status"] == "logged_out"

    # 2. Legacy login missing refresh_token
    dir_legacy = tmp_path / "legacy"
    dir_legacy.mkdir(parents=True, exist_ok=True)
    (dir_legacy / "bili_session.json").write_text(
        json.dumps(
            {
                "SESSDATA": "SECRET_SESS_LEGACY",
                "bili_jct": "SECRET_JCT_LEGACY",
                "mid": 20001,
                "uname": "旧登录用户",
                "level": 4,
            }
        ),
        encoding="utf-8",
    )
    auth_legacy = BilibiliAuthManager(dir_legacy)
    res_legacy = await _make_api(auth_legacy).api_status()
    bili_legacy = res_legacy["data"]["accounts"]["bilibili"]
    assert bili_legacy["logged_in"] is True
    assert bili_legacy["has_refresh_token"] is False
    assert bili_legacy["auto_refresh_ready"] is False
    assert bili_legacy["auto_refresh_status"] == "missing_refresh_token"
    assert "SECRET_SESS_LEGACY" not in json.dumps(res_legacy, ensure_ascii=False)

    # 3. Full login with refresh_token & recorded last_refreshed_at
    dir_ready = tmp_path / "ready"
    dir_ready.mkdir(parents=True, exist_ok=True)
    (dir_ready / "bili_session.json").write_text(
        json.dumps(
            {
                "SESSDATA": "SECRET_SESS_READY",
                "bili_jct": "SECRET_JCT_READY",
                "refresh_token": "SECRET_RT_READY",
                "mid": 20002,
                "uname": "自动续期用户",
                "level": 6,
                "last_refreshed_at": 1765250000.0,
            }
        ),
        encoding="utf-8",
    )
    auth_ready = BilibiliAuthManager(dir_ready)
    res_ready = await _make_api(auth_ready).api_status()
    bili_ready = res_ready["data"]["accounts"]["bilibili"]
    assert bili_ready["logged_in"] is True
    assert bili_ready["has_refresh_token"] is True
    assert bili_ready["auto_refresh_ready"] is True
    assert bili_ready["auto_refresh_status"] == "ready"
    assert bili_ready["last_refreshed_at"] == 1765250000.0
    serialized_ready = json.dumps(res_ready, ensure_ascii=False)
    for sec in ("SECRET_SESS_READY", "SECRET_JCT_READY", "SECRET_RT_READY"):
        assert sec not in serialized_ready


@pytest.mark.asyncio
async def test_api_history_and_search_report_totals_and_extended_limits(
    tmp_path: Path,
) -> None:
    """api_history() and api_history_search() report total library counts and support >100 page limits."""
    from video_watch.store import WatchStore
    from video_watch.web.api import VideoWatchWebAPI

    store = WatchStore(tmp_path / "watch.db")
    await store.initialize()
    try:
        for idx in range(25):
            await store.mark_watched(
                f"BV1hist{idx:05d}",
                VideoDigest(
                    platform="bilibili",
                    media_id=f"BV1hist{idx:05d}",
                    title_or_desc=f"古典钢琴排练记录 #{idx}",
                    author_name="演奏室",
                    summary=f"钢琴独奏片段记录 #{idx}",
                    share_url=f"https://www.bilibili.com/video/BV1hist{idx:05d}",
                ),
            )
        for idx in range(10):
            await store.mark_watched(
                f"740000000{idx:02d}",
                VideoDigest(
                    platform="douyin",
                    media_id=f"740000000{idx:02d}",
                    title_or_desc=f"猫咪咖啡馆日常 #{idx}",
                    author_name="猫咖",
                    summary=f"咖啡馆日常短视频 #{idx}",
                    share_url=f"https://www.douyin.com/video/740000000{idx:02d}",
                ),
            )

        assert await store.count_history() == 35
        assert await store.count_history(platform="bilibili") == 25
        assert await store.count_history(platform="douyin") == 10

        fake_plugin = SimpleNamespace(config={}, store=store, context=None)
        api = VideoWatchWebAPI(fake_plugin)
        api._require_operator = lambda: "tester"  # type: ignore[method-assign]

        q_params: dict[str, str] = {}
        api._query_param = lambda k, default="": q_params.get(k, default)  # type: ignore[method-assign]

        # Default page size 30 -> 30 shown, total 35, has_more=True
        q_params.clear()
        res_30 = await api.api_history()
        assert res_30["status"] == "ok"
        assert len(res_30["data"]["items"]) == 30
        assert res_30["data"]["total"] == 35
        assert res_30["data"]["all_total"] == 35
        assert res_30["data"]["has_more"] is True

        # Platform filter -> bilibili total 25, all_total 35
        q_params.clear()
        q_params.update({"platform": "bilibili", "limit": "30"})
        res_bili = await api.api_history()
        assert len(res_bili["data"]["items"]) == 25
        assert res_bili["data"]["total"] == 25
        assert res_bili["data"]["all_total"] == 35
        assert res_bili["data"]["has_more"] is False

        # View all (>100 limit supported) -> all 35 returned
        q_params.clear()
        q_params.update({"platform": "all", "limit": "1000"})
        res_all = await api.api_history()
        assert len(res_all["data"]["items"]) == 35
        assert res_all["data"]["has_more"] is False

        # Search reports library_total
        q_params.clear()
        q_params.update({"q": "钢琴", "platform": "all", "top_k": "50"})
        res_search = await api.api_history_search()
        assert res_search["status"] == "ok"
        assert res_search["data"]["library_total"] == 35
        assert res_search["data"]["total"] >= 1
    finally:
        await store.close()


def test_conf_schema_enum_labels_readme_and_dashboard_discoverability() -> None:
    """All _conf_schema.json enums have beginner-friendly Chinese labels, README drops video_selftest(), and Dashboard wires all UI controls."""
    repo_root = Path(__file__).resolve().parent.parent
    schema = json.loads((repo_root / "_conf_schema.json").read_text(encoding="utf-8"))

    enum_count = 0
    for sec_name, sec in schema.items():
        assert "label" not in sec, f"Section {sec_name} must not use unrecognized 'label'"
        items = sec.get("items") if isinstance(sec, dict) else None
        if not isinstance(items, dict):
            continue
        for key, meta in items.items():
            assert "label" not in meta, f"{sec_name}.{key} must not use unrecognized 'label'"
            if isinstance(meta.get("options"), list):
                enum_count += 1
                labels = meta.get("labels")
                assert isinstance(labels, list), f"{sec_name}.{key} missing Chinese 'labels'"
                assert len(labels) == len(meta["options"]), (
                    f"{sec_name}.{key} labels length mismatch: {len(labels)} vs {len(meta['options'])}"
                )
                assert all(isinstance(lbl, str) and lbl.strip() for lbl in labels)
    assert enum_count >= 8

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "`video_selftest()`" not in readme
    assert "7 个对话工具" not in readme
    assert "8 个对话工具" in readme
    assert "`video_comment_at_owner(" in readme
    assert "`video_proactive_browse(" in readme
    assert "/video selftest" in readme

    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    styles_css = (repo_root / "views" / "dashboard" / "styles.css").read_text(encoding="utf-8")
    for marker in (
        'id="bili-auto-refresh-badge"',
        'id="history-total-pill"',
        'id="history-limit-select"',
        'id="history-footer-bar"',
        'id="settings-search"',
        'data-cfg="network.proxy_url"',
        'data-cfg="network.respect_env_proxy"',
        'data-cfg="extract.max_ffmpeg_concurrency"',
    ):
        assert marker in html, f"Dashboard index.html missing {marker}"

    # Settings search input must sit outside #settings-form so typing never marks settings dirty
    assert html.index('id="settings-search"') < html.index('<form id="settings-form"')
    assert "function applySettingsSearch" in app_js
    assert ".browse-platforms-row" in app_js
    assert "settings-shortcut-card" in app_js
    assert "function updateHistoryMetaUi" in app_js
    assert "border-left" not in styles_css
