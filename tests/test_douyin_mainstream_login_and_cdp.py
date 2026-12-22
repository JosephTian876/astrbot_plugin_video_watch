"""Unit tests for Douyin mainstream login hardening (P0-1..P0-4, manual verify & local CDP attach)."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import pytest

from video_watch.models import DmLoginResult, WatchConfig
from video_watch.network import validate_cdp_url
from video_watch.providers.base import BrowserUnavailableError, CaptchaError
from video_watch.providers.cookie_import import extract_cookie_map, parse_universal_cookies
from video_watch.providers.douyin.browser_xhr import (
    BrowserXhrTransport,
    _is_static_asset_url,
    detect_block_signal,
)
from video_watch.providers.douyin.shared_browser import SharedBrowserManager


class _MutableClock:
    def __init__(self, ts: float = 1_750_000_000.0) -> None:
        self.ts = ts

    def __call__(self) -> float:
        return self.ts


class _BoxLocator:
    def __init__(
        self,
        *,
        visible: bool = True,
        box: dict[str, float] | None = None,
        count: int = 1,
    ) -> None:
        self._visible = visible
        self._box = box
        self._count = count
        self.first = self

    async def count(self) -> int:
        return self._count

    async def is_visible(self) -> bool:
        return self._visible

    async def bounding_box(self) -> dict[str, float] | None:
        return self._box


class _EmptyLocator:
    def __init__(self) -> None:
        self.first = self

    async def count(self) -> int:
        return 0

    async def is_visible(self) -> bool:
        return False


class _StubPage:
    def __init__(self, url: str = "https://www.douyin.com/", *, name: str = "page") -> None:
        self.url = url
        self.name = name
        self.closed = False
        self.goto_urls: list[str] = []
        self._listeners: dict[str, list[Any]] = {}
        self.captcha_active = False
        self.captcha_box: dict[str, float] | None = {"x": 10.0, "y": 20.0, "width": 320.0, "height": 260.0}
        self.eval_responses: list[Any] = []
        self._eval_idx = 0

    def is_closed(self) -> bool:
        return self.closed

    async def close(self) -> None:
        self.closed = True

    def on(self, event: str, cb: Any) -> None:
        self._listeners.setdefault(event, []).append(cb)

    def remove_listener(self, event: str, cb: Any) -> None:
        items = self._listeners.get(event)
        if items and cb in items:
            items.remove(cb)

    async def goto(self, url: str, **_kwargs: Any) -> None:
        self.url = url
        self.goto_urls.append(url)

    async def set_viewport_size(self, _vp: Any) -> None:
        return None

    async def title(self) -> str:
        return "抖音"

    async def evaluate(self, _script: str) -> Any:
        if self._eval_idx < len(self.eval_responses):
            out = self.eval_responses[self._eval_idx]
            self._eval_idx += 1
            return out
        return {}

    def locator(self, sel: str) -> Any:
        if self.captcha_active and "secsdk" in sel:
            return _BoxLocator(visible=True, box=self.captcha_box)
        return _EmptyLocator()

    async def screenshot(self, **_kwargs: Any) -> bytes:
        return b"\x89PNG\r\n\x1a\n" + (b"Q" * 600)


class _StubCdpSession:
    def __init__(self, state_log: list[str]) -> None:
        self._log = state_log

    async def send(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if method == "Browser.getWindowForTarget":
            return {"windowId": 7}
        if method == "Browser.setWindowBounds":
            bounds = (params or {}).get("bounds") or {}
            self._log.append(str(bounds.get("windowState") or ""))
            return {}
        return {}

    async def detach(self) -> None:
        return None


class _StubContext:
    def __init__(
        self,
        *,
        cookies: list[dict[str, Any]] | None = None,
        initial_pages: list[_StubPage] | None = None,
        connected: bool = True,
    ) -> None:
        self._cookies: list[dict[str, Any]] = list(cookies or [])
        self.pages: list[_StubPage] = list(initial_pages or [])
        self.browser = types.SimpleNamespace(is_connected=lambda: connected)
        self.closed = False
        self.close_calls = 0
        self.clear_cookie_calls = 0
        self.add_cookie_calls: list[list[dict[str, Any]]] = []
        self.cookie_read_args: list[Any] = []
        self.window_states: list[str] = []
        self.created_pages: list[_StubPage] = []
        self.next_page_captcha = False

    async def new_page(self) -> _StubPage:
        p = _StubPage(name=f"plugin_tab_{len(self.created_pages) + 1}")
        p.captcha_active = self.next_page_captcha
        self.pages.append(p)
        self.created_pages.append(p)
        return p

    async def cookies(self, urls: Any = None) -> list[dict[str, Any]]:
        self.cookie_read_args.append(urls)
        return list(self._cookies)

    async def add_cookies(self, cookies: list[dict[str, Any]]) -> None:
        self.add_cookie_calls.append(list(cookies))
        self._cookies.extend(cookies)

    async def clear_cookies(self) -> None:
        self.clear_cookie_calls += 1
        self._cookies.clear()

    async def new_cdp_session(self, _page: Any) -> _StubCdpSession:
        return _StubCdpSession(self.window_states)

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1


# ---------------------------------------------------------------------------
# 1. validate_cdp_url anti-SSRF whitelist & WatchConfig fail-safe parsing
# ---------------------------------------------------------------------------


def test_validate_cdp_url_loopback_whitelist_and_ssrf_rejection() -> None:
    assert validate_cdp_url("") == ""
    assert validate_cdp_url("   ") == ""
    assert validate_cdp_url("http://127.0.0.1:9222") == "http://127.0.0.1:9222"
    assert validate_cdp_url("http://127.0.0.1:9222/") == "http://127.0.0.1:9222"
    assert validate_cdp_url("HTTP://LocalHost:9333/") == "http://localhost:9333"
    assert validate_cdp_url("http://[::1]:9222/") == "http://[::1]:9222"
    assert (
        validate_cdp_url("ws://127.0.0.1:9222/devtools/browser/abc-123")
        == "ws://127.0.0.1:9222/devtools/browser/abc-123"
    )
    assert validate_cdp_url("ws://[::1]:9222/") == "ws://[::1]:9222"

    for bad in (
        "http://192.168.1.5:9222",
        "http://10.0.0.2:9222",
        "http://0.0.0.0:9222",
        "http://[::ffff:127.0.0.1]:9222",
        "http://example.invalid:9222",
        "https://127.0.0.1:9222",
        "file:///etc/passwd",
        "http://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://user:pass@127.0.0.1:9222",
        "http://127.0.0.1:9222/json/list",
        "http://127.0.0.1:9222/?foo=1",
        "http://127.0.0.1:9222/#frag",
        "ws://127.0.0.1:9222/other/path",
        "ws://127.0.0.1:9222/devtools/../secret",
        "ws://127.0.0.1:9222/devtools/%2e%2e/secret",
        "ws://127.0.0.1:9222/devtools/%252e%252e/secret",
        "ws://127.0.0.1:9222/devtools/..\\secret",
        "ws://127.0.0.1:9222/devtools/..%5csecret",
        "http://127.0.0.1:9222\n",
        "http://127.0.0.1:9222 bad",
    ):
        with pytest.raises(ValueError):
            validate_cdp_url(bad)

    ok_cfg = WatchConfig.from_mapping({"browser": {"cdp_url": "http://127.0.0.1:9222/"}})
    assert ok_cfg.browser_cdp_url == "http://127.0.0.1:9222"

    bad_cfg = WatchConfig.from_mapping({"browser": {"cdp_url": "http://192.168.1.99:9222"}})
    assert bad_cfg.browser_cdp_url == ""


# ---------------------------------------------------------------------------
# 2. P0-1: Zero false positives on SMS login dialog, static JS/CSS & 0x0 DOM
# ---------------------------------------------------------------------------


def test_p0_1_sms_login_not_captcha_and_static_asset_urls_ignored() -> None:
    # Normal SMS login modal MUST classify as login_wall, never captcha!
    kind, reason = detect_block_signal(
        url="https://www.douyin.com/",
        title="抖音-记录美好生活",
        text_snippet="登录后即可查看 手机验证码登录 获取验证码 短信验证码",
        has_valid_payload=False,
    )
    assert kind == "login_wall"
    assert "登录" in reason

    # Static preloaded SDK JS/CSS/image/font/sourcemap URLs must NOT trigger captcha!
    for static_url in (
        "https://lf-rc1.cdn.example/obj/eden-cn/secsdk-captcha.js?v=1",
        "https://lf-rc1.cdn.example/static/verifycenter.css",
        "https://lf-rc1.cdn.example/img/captcha_icon.png",
        "https://lf-rc1.cdn.example/fonts/secsdk.woff2",
        "https://lf-rc1.cdn.example/secsdk-captcha.js.map",
    ):
        assert _is_static_asset_url(static_url) is True
        k, _r = detect_block_signal(
            url="https://www.douyin.com/",
            response_urls=[static_url],
            has_valid_payload=True,
        )
        assert k is None

    # Real active challenge URL & challenge prompt STILL trigger captcha!
    k_url, _ = detect_block_signal(
        url="https://www.douyin.com/",
        response_urls=["https://verify.snssdk.com/secsdk/challenge"],
        has_valid_payload=False,
    )
    assert k_url == "captcha"

    for real_prompt in ("请完成安全验证", "拖动滑块完成拼图", "图形验证码"):
        k_txt, _ = detect_block_signal(
            url="https://www.douyin.com/",
            text_snippet=real_prompt,
            has_valid_payload=False,
        )
        assert k_txt == "captcha"


@pytest.mark.asyncio
async def test_p0_1_browser_xhr_ignores_static_secsdk_js_response(tmp_path: Path) -> None:
    ctx = _StubContext()

    class _PreloadJsPage(_StubPage):
        async def goto(self, url: str, **_kw: Any) -> None:
            self.url = url
            for cb in list(self._listeners.get("response") or ()):
                cb(types.SimpleNamespace(url="https://cdn.example/secsdk-captcha.js?ver=2"))
                cb(
                    types.SimpleNamespace(
                        url="https://www.douyin.com/aweme/v1/web/tab/feed/",
                        status=200,
                        json=self._feed_json,
                    )
                )

        async def _feed_json(self) -> dict[str, Any]:
            return {
                "aweme_list": [
                    {
                        "aweme_id": "7441122334455667788",
                        "desc": "正常视频",
                        "author": {"nickname": "测试作者", "uid": "101"},
                        "statistics": {"digg_count": 100},
                        "video": {"duration": 15000, "play_addr": {"url_list": ["https://v.example/1.mp4"]}},
                    }
                ]
            }

    async def _new_preload_page() -> _PreloadJsPage:
        p = _PreloadJsPage()
        ctx.pages.append(p)
        return p

    ctx.new_page = _new_preload_page  # type: ignore[method-assign]
    cfg = WatchConfig(browser_user_data_dir=str(tmp_path / "p"), browser_headless=True)
    mgr = SharedBrowserManager(cfg)
    mgr._context = ctx  # type: ignore[assignment]
    xhr = BrowserXhrTransport(cfg, shared_browser=mgr)

    cands = await xhr.browse_feed(limit=1)
    assert len(cands) == 1
    assert cands[0].media_id == "7441122334455667788"
    assert mgr.captcha_tripped is False


@pytest.mark.asyncio
async def test_p0_1_page_has_captcha_ignores_zero_size_dom_container(tmp_path: Path) -> None:
    mgr = SharedBrowserManager(WatchConfig(browser_user_data_dir=str(tmp_path / "p")))
    page = _StubPage()
    page.captcha_active = True

    # 0x0 mounted container -> NOT a real blocking captcha dialog
    page.captcha_box = {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}
    assert await mgr._page_has_captcha(page) is None

    # bounding_box() returning None -> hidden/detached, ignore
    page.captcha_box = None
    assert await mgr._page_has_captcha(page) is None

    # Non-zero rendered dialog -> detected!
    page.captcha_box = {"x": 100.0, "y": 100.0, "width": 340.0, "height": 280.0}
    hit = await mgr._page_has_captcha(page)
    assert hit is not None and "secsdk" in hit


# ---------------------------------------------------------------------------
# 3. P0-2: captcha_tripped TTL auto-expiry & QR restart clearing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_captcha_tripped_ttl_auto_expiry_and_qr_restart_clear(tmp_path: Path) -> None:
    clock = _MutableClock(10_000.0)
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "p"),
        browser_headless=True,
        circuit_breaker_cooldown_s=300,
    )
    mgr = SharedBrowserManager(cfg, clock=clock)
    mgr.mark_captcha("secsdk", cooldown_seconds=120.0)
    assert mgr.captcha_tripped is True
    assert mgr.captcha_remaining_s() == pytest.approx(120.0)
    assert mgr.status_snapshot()["captcha_tripped"] is True
    assert mgr.status_snapshot()["captcha_remaining_s"] == pytest.approx(120.0)

    # Halfway through cooldown
    clock.ts += 50.0
    assert mgr.captcha_tripped is True
    assert mgr.captcha_remaining_s() == pytest.approx(70.0)

    # Past cooldown -> auto-expires cleanly!
    clock.ts += 71.0
    assert mgr.captcha_tripped is False
    assert mgr.captcha_remaining_s() == 0.0
    assert mgr.captcha_reason == ""
    assert mgr.status_snapshot()["captcha_tripped"] is False
    assert mgr.status_snapshot()["captcha_remaining_s"] == 0.0

    # Setter backward compatibility
    mgr.captcha_tripped = True
    assert mgr.captcha_tripped is True
    assert mgr.captcha_remaining_s() == pytest.approx(300.0)

    # Starting a new QR capture clears stale captcha_tripped so subsequent poll succeeds!
    ctx = _StubContext(cookies=[])
    mgr._context = ctx  # type: ignore[assignment]
    mgr._effective_headless = True
    mgr._qr_capture_budget_s = 0.05
    png, res = await mgr.capture_login_qr_bytes(allow_manual_verify=True)
    assert res.ok is True and png is not None
    assert mgr.captcha_tripped is False
    poll = await mgr.poll_login_once(allow_manual_verify=True)
    assert poll.reason == "waiting"


# ---------------------------------------------------------------------------
# 4. P0-3: Headed manual_verify_required vs headless_captcha
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_3_desktop_manual_verify_keeps_window_open_and_completes(tmp_path: Path) -> None:
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "p_desktop"),
        browser_headless=False,
        browser_enabled=True,
    )
    mgr = SharedBrowserManager(cfg)
    ctx = _StubContext(cookies=[])
    ctx.next_page_captcha = True
    mgr._context = ctx  # type: ignore[assignment]
    mgr._effective_headless = False
    mgr._window_minimized = True

    png, cap_res = await mgr.capture_login_qr_bytes(allow_manual_verify=True)
    assert png is None
    assert cap_res.ok is False
    assert cap_res.reason == "manual_verify_required"
    assert cap_res.effective_headless is False
    assert cap_res.captcha_triggered is True
    # Hard guarantees: login page stays open, window restored normal, NO captcha lockout!
    assert mgr._login_page is not None
    assert mgr._login_page.closed is False
    assert mgr.captcha_tripped is False
    assert "normal" in ctx.window_states
    assert mgr._window_minimized is False

    # Poll while user is still completing official verification in desktop window
    p1 = await mgr.poll_login_once(allow_manual_verify=True)
    assert p1.ok is False
    assert p1.reason == "manual_verify_required"
    assert mgr._login_page.closed is False
    assert mgr.captcha_tripped is False

    # User completes verification (overlay gone), not yet logged in -> waiting
    mgr._login_page.captcha_active = False
    p2 = await mgr.poll_login_once(allow_manual_verify=True)
    assert p2.ok is False and p2.reason == "waiting"

    # User completes scan/login -> sessionid appears -> auto-complete + close login page + save cache
    ctx._cookies.extend(
        [
            {"name": "sessionid", "value": "manual_ok_sess_1", "domain": ".douyin.com", "path": "/"},
            {"name": "ttwid", "value": "manual_ttwid_1", "domain": ".bytedance.com", "path": "/"},
        ]
    )
    p3 = await mgr.poll_login_once(allow_manual_verify=True)
    assert p3.ok is True
    assert p3.reason == "logged_in"
    assert mgr._login_page is None
    assert mgr.is_logged_in is True
    assert mgr.captcha_tripped is False
    assert mgr._cookie_cache_path().is_file()


@pytest.mark.asyncio
async def test_p0_3_headless_captcha_closes_page_and_marks_captcha(tmp_path: Path) -> None:
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "p_headless"),
        browser_headless=True,
        browser_enabled=True,
    )
    mgr = SharedBrowserManager(cfg)
    ctx = _StubContext(cookies=[])
    ctx.next_page_captcha = True
    mgr._context = ctx  # type: ignore[assignment]
    mgr._effective_headless = True

    png, res = await mgr.capture_login_qr_bytes(allow_manual_verify=True)
    assert png is None
    assert res.ok is False
    assert res.reason == "headless_captcha"
    assert res.effective_headless is True
    assert res.captcha_triggered is True
    assert mgr._login_page is None
    assert ctx.created_pages[0].closed is True
    assert mgr.captcha_tripped is True


# ---------------------------------------------------------------------------
# 5. P0-4: Subdomain cookie fidelity, dirty wipe, and no forced /chat
# ---------------------------------------------------------------------------


def test_p0_4_cookie_import_preserves_subdomains_and_prefers_root_in_map() -> None:
    raw = json.dumps(
        [
            {"name": "sessionid", "value": "root_sess", "domain": ".douyin.com", "path": "/"},
            {"name": "ttwid", "value": "root_ttwid", "domain": ".douyin.com", "path": "/"},
            {"name": "ttwid", "value": "creator_ttwid", "domain": "creator.douyin.com", "path": "/"},
            {"name": "passport_csrf_token", "value": "sso_csrf", "domain": "sso.douyin.com", "path": "/"},
            {"name": "ttwid", "value": "root_ttwid_v2", "domain": ".douyin.com", "path": "/"},
        ]
    )
    parsed = parse_universal_cookies(
        raw,
        default_domain=".douyin.com",
        domain_suffixes=("douyin.com", "bytedance.com", "iesdouyin.com"),
    )
    pairs = {(c["name"], c["domain"]): c["value"] for c in parsed}
    assert pairs[("ttwid", ".douyin.com")] == "root_ttwid_v2"
    assert pairs[("ttwid", "creator.douyin.com")] == "creator_ttwid"
    assert pairs[("passport_csrf_token", "sso.douyin.com")] == "sso_csrf"

    # Flat map prefers root `.douyin.com` value over narrower `creator.douyin.com`
    cmap = extract_cookie_map(
        raw,
        default_domain=".douyin.com",
        domain_suffixes=("douyin.com", "bytedance.com", "iesdouyin.com"),
    )
    assert cmap["ttwid"] == "root_ttwid_v2"
    assert cmap["sessionid"] == "root_sess"


@pytest.mark.asyncio
async def test_p0_4_import_cookies_clears_dirty_skips_chat_and_reports_dm_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "plugin_data" / "browser_profile"
    cfg = WatchConfig(browser_user_data_dir=str(profile), browser_enabled=True)
    launch_called = {"count": 0}

    def _forbid_launch_factory() -> Any:
        class _Mgr:
            async def __aenter__(self) -> Any:
                launch_called["count"] += 1
                raise AssertionError("Should not cold-launch browser when hydrate_chat=False")

            async def __aexit__(self, *_a: Any) -> None:
                return None

        return _Mgr()

    mgr = SharedBrowserManager(cfg, playwright_factory=_forbid_launch_factory)

    async def _ok_probe(_cookies: list[dict[str, Any]]) -> dict[str, Any]:
        return {"state": "verified", "uid": "1001", "nickname": "测试号", "avatar": ""}

    monkeypatch.setattr(mgr, "_probe_douyin_account_http", _ok_probe)
    mgr.mark_captcha("stale_captcha")

    # 1. Browser closed + hydrate_chat=False -> NO browser launch, NO /chat, clears captcha!
    res1 = await mgr.import_cookies("sessionid=fresh_sess_1; ttwid=fresh_t1", hydrate_chat=False)
    assert res1.ok is True
    assert res1.reason == "cookies_imported"
    assert res1.dm_warning == ""
    assert res1.captcha_triggered is False
    assert launch_called["count"] == 0
    assert mgr.captcha_tripped is False
    assert mgr._cookie_cache_path().is_file()

    # 2. Managed context open + hydrate_chat=False -> clears dirty cookies BEFORE add, skips /chat!
    ctx = _StubContext(cookies=[{"name": "ttwid", "value": "dirty_old_ttwid", "domain": ".douyin.com", "path": "/"}])
    mgr._context = ctx  # type: ignore[assignment]
    res2 = await mgr.import_cookies("sessionid=fresh_sess_2; ttwid=fresh_t2", hydrate_chat=False)
    assert res2.ok is True
    assert ctx.clear_cookie_calls == 1
    assert any(c["value"] == "fresh_t2" for c in ctx._cookies)
    assert not any(c["value"] == "dirty_old_ttwid" for c in ctx._cookies)
    assert ctx.created_pages == []  # Never navigated to /chat!
    # Multi-domain read invoked with list of Douyin/ByteDance URLs
    assert any(isinstance(arg, list) and "https://sso.douyin.com/" in arg for arg in ctx.cookie_read_args)

    # 3. hydrate_chat=True hitting captcha on /chat -> honest dm_warning + captcha_triggered=True!
    ctx.next_page_captcha = True
    res3 = await mgr.import_cookies("sessionid=fresh_sess_3; ttwid=fresh_t3", hydrate_chat=True)
    assert res3.ok is True
    assert res3.captcha_triggered is True
    assert "安全验证" in res3.dm_warning
    assert mgr.captcha_tripped is True


# ---------------------------------------------------------------------------
# 6. External local CDP attach: all 6 safety redlines + fail-loud + hot reload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_cdp_attach_all_6_safety_redlines_and_no_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_tab_1 = _StubPage("https://github.com/", name="user_github")
    user_tab_2 = _StubPage("about:blank", name="user_blank")
    ext_ctx = _StubContext(
        cookies=[
            {"name": "sessionid", "value": "real_chrome_sess", "domain": ".douyin.com", "path": "/"},
            {"name": "other_site_auth", "value": "keep_me", "domain": ".github.com", "path": "/"},
        ],
        initial_pages=[user_tab_1, user_tab_2],
        connected=True,
    )
    cdp_connect_calls: list[str] = []
    launch_calls: list[Any] = []
    reap_calls: list[int] = []

    class _ExtChromium:
        async def connect_over_cdp(self, url: str, timeout: int | None = None) -> Any:
            cdp_connect_calls.append(url)
            return types.SimpleNamespace(
                contexts=[ext_ctx],
                is_connected=lambda: True,
            )

        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            launch_calls.append(kwargs)
            raise AssertionError("Must NEVER launch managed browser when browser.cdp_url is set")

    class _ExtPwMgr:
        async def __aenter__(self) -> Any:
            return types.SimpleNamespace(chromium=_ExtChromium())

        async def __aexit__(self, *_a: Any) -> None:
            return None

    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "p_cdp"),
        browser_cdp_url="http://127.0.0.1:9222",
        browser_background_window=True,
        browser_max_runs_before_restart=1,
        dm_max_rss_mb=100,
    )
    mgr = SharedBrowserManager(cfg, playwright_factory=lambda: _ExtPwMgr())

    async def _track_reap() -> None:
        reap_calls.append(1)

    monkeypatch.setattr(mgr, "_reap_browser_pid", _track_reap)

    # Attach via temp_tab -> redline #1/#2 (neither pre-existing nor concurrently opened user tabs closed), #4 (no minimize)
    async with mgr.temp_tab() as tab:
        assert tab not in (user_tab_1, user_tab_2)
        user_new_tab = _StubPage("https://docs.python.org/", name="user_opened_mid_run")
        ext_ctx.pages.append(user_new_tab)
        snap = mgr.status_snapshot()
        assert snap["cdp_mode"] is True
        assert snap["cdp_connected"] is True
        assert snap["effective_headless"] is False
        assert snap["active_browser_channel"] == "cdp-external"

    assert cdp_connect_calls == ["http://127.0.0.1:9222"]
    assert launch_calls == []
    assert tab.closed is True
    assert user_new_tab.closed is False  # Redline #2: user tab opened during temp_tab MUST stay open!
    assert user_tab_1.closed is False
    assert user_tab_2.closed is False
    assert "minimized" not in ext_ctx.window_states  # Redline #4: never minimize user's Chrome!

    # Redline #3: chat_tab NEVER hijacks user's about:blank tab!
    async with mgr.chat_tab(ensure_url=True) as chat_p:
        assert chat_p is not user_tab_2
        assert user_tab_2.url == "about:blank"

    # Redline #6: never recycles external browser on run_limit / rss_limit
    mgr.runs_since_start = 999
    assert mgr._should_recycle_locked(rss_mb=9999.0) == ""

    # Redline #5: import_cookies & logout NEVER call ctx.clear_cookies() on user's real browser!
    async def _ok_probe(_cookies: list[dict[str, Any]]) -> dict[str, Any]:
        return {"state": "verified", "uid": "2002", "nickname": "真机号", "avatar": ""}

    monkeypatch.setattr(mgr, "_probe_douyin_account_http", _ok_probe)
    await mgr.import_cookies("sessionid=new_dy_sess", hydrate_chat=False)
    assert ext_ctx.clear_cookie_calls == 0
    await mgr.logout()
    assert ext_ctx.clear_cookie_calls == 0
    assert any(c["name"] == "other_site_auth" for c in ext_ctx._cookies)

    # Redline #1: close() closes ONLY plugin-owned pages, NEVER calls ctx.close() or _reap_browser_pid()!
    await mgr.close()
    assert ext_ctx.close_calls == 0
    assert ext_ctx.closed is False
    assert reap_calls == []
    assert user_tab_1.closed is False
    assert user_tab_2.closed is False

    # Connection failure to explicit cdp_url fails loudly & NEVER silently launches managed Edge!
    class _FailCdpChromium:
        async def connect_over_cdp(self, _url: str, timeout: int | None = None) -> Any:
            raise RuntimeError("ECONNREFUSED 127.0.0.1:9222")

        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            launch_calls.append(kwargs)
            raise AssertionError("Must NOT silently fall back to launch_persistent_context")

    class _FailPwMgr:
        async def __aenter__(self) -> Any:
            return types.SimpleNamespace(chromium=_FailCdpChromium())

        async def __aexit__(self, *_a: Any) -> None:
            return None

    mgr_fail = SharedBrowserManager(cfg, playwright_factory=lambda: _FailPwMgr())
    with pytest.raises(BrowserUnavailableError, match="remote-debugging-port"):
        async with mgr_fail.temp_tab():
            pass
    assert launch_calls == []


@pytest.mark.asyncio
async def test_main_cdp_url_config_and_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    data_dir = tmp_path / "plugin_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_mod = _load_main_with_stubs(monkeypatch, data_dir)

    raw_cfg: dict[str, Any] = {"browser": {"cdp_url": "http://127.0.0.1:9222/"}}

    class _Ctx:
        def get_all_providers(self) -> list[Any]:
            return []

        def get_all_stars(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(_Ctx(), raw_cfg)
    await plugin.initialize()
    try:
        assert plugin.watch_config is not None
        assert plugin.watch_config.browser_cdp_url == "http://127.0.0.1:9222"
        assert plugin.shared_browser is not None
        assert plugin.shared_browser.status_snapshot()["cdp_mode"] is True

        recycled = {"count": 0}

        async def _spy_recycle() -> None:
            recycled["count"] += 1

        monkeypatch.setattr(plugin.shared_browser, "recycle", _spy_recycle)

        raw_cfg["browser"]["cdp_url"] = ""
        await plugin.apply_config_update()
        assert plugin.watch_config.browser_cdp_url == ""
        assert recycled["count"] == 1
        assert plugin.shared_browser.status_snapshot()["cdp_mode"] is False
    finally:
        await plugin.terminate()
