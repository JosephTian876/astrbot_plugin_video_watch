"""Unit tests for Douyin shared browser hygiene:
- Immediate browser teardown on captcha_tripped (unless DM-pinned or active interactive login)
- temp_tab() stray/zombie tab cleanup
- Skipping unlogged-in Douyin proactive background browser wakeups
- Non-intrusive Windows background window launch (--start-minimized + CDP windowState)
- Config schema, WatchConfig/ProactiveConfig, main.py hot-reload & Dashboard parity
"""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import pytest

from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.models import BrowseCandidate, HotTopic, WatchConfig
from video_watch.providers.base import CaptchaError
from video_watch.providers.douyin import shared_browser as sb_mod
from video_watch.providers.douyin.browser_xhr import BrowserXhrTransport
from video_watch.providers.douyin.shared_browser import (
    DEFAULT_BROWSER_ARGS,
    SharedBrowserManager,
    launch_persistent_browser_context,
)
from video_watch.store import WatchStore


class _FakeCdpSession:
    def __init__(self, log: list[tuple[str, Any]], *, fail_send: bool = False) -> None:
        self.log = log
        self.fail_send = fail_send
        self.detached = False

    async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.log.append((method, params))
        if self.fail_send:
            raise RuntimeError("CDP send unsupported")
        if method == "Browser.getWindowForTarget":
            return {"windowId": 42}
        return {}

    async def detach(self) -> None:
        self.detached = True
        self.log.append(("detach", None))


class _FakePage:
    def __init__(self, url: str = "about:blank", *, name: str = "page") -> None:
        self.url = url
        self.name = name
        self.closed = False
        self._listeners: dict[str, list[Any]] = {}

    def is_closed(self) -> bool:
        return self.closed

    async def close(self) -> None:
        self.closed = True

    def on(self, event: str, cb: Any) -> None:
        self._listeners.setdefault(event, []).append(cb)

    def remove_listener(self, event: str, cb: Any) -> None:
        cbs = self._listeners.get(event) or []
        if cb in cbs:
            cbs.remove(cb)

    async def goto(self, url: str, **_kw: Any) -> None:
        self.url = url

    async def title(self) -> str:
        return ""

    async def evaluate(self, _script: str) -> str:
        return ""

    async def set_viewport_size(self, _vp: dict[str, int]) -> None:
        return None


class _FakeContext:
    def __init__(
        self,
        *,
        initial_pages: list[_FakePage] | None = None,
        cdp_log: list[tuple[str, Any]] | None = None,
        fail_cdp: bool = False,
        cookies: list[dict[str, Any]] | None = None,
    ) -> None:
        self.pages: list[_FakePage] = (
            list(initial_pages)
            if initial_pages is not None
            else [_FakePage("about:blank", name="blank_0")]
        )
        self.closed = False
        self.close_calls = 0
        self._cdp_log = cdp_log if cdp_log is not None else []
        self._fail_cdp = fail_cdp
        self._cookies = list(cookies or [])
        self.cdp_sessions: list[_FakeCdpSession] = []
        self.browser = types.SimpleNamespace(is_connected=lambda: not self.closed)

    async def new_page(self) -> _FakePage:
        p = _FakePage("about:blank", name=f"tab_{len(self.pages)}")
        self.pages.append(p)
        return p

    async def new_cdp_session(self, _page: Any) -> _FakeCdpSession:
        if self._fail_cdp:
            raise RuntimeError("CDP unavailable")
        sess = _FakeCdpSession(self._cdp_log)
        self.cdp_sessions.append(sess)
        return sess

    async def cookies(self, *_args: Any) -> list[dict[str, Any]]:
        return list(self._cookies)

    async def add_cookies(self, items: list[dict[str, Any]]) -> None:
        self._cookies.extend(items)

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1


def _make_pw_factory(
    ctx_factory: Any,
    launch_calls: list[dict[str, Any]] | None = None,
) -> Any:
    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> Any:
            if launch_calls is not None:
                launch_calls.append(dict(kwargs))
            return ctx_factory()

    class _FakePwMgr:
        async def __aenter__(self) -> Any:
            return types.SimpleNamespace(chromium=_FakeChromium())

        async def __aexit__(self, *_a: Any) -> None:
            return None

    return lambda: _FakePwMgr()


# ---------------------------------------------------------------------------
# (a) Immediate browser teardown on captcha_tripped & temp_tab() tab hygiene
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_temp_tab_tears_down_browser_immediately_on_captcha_when_unpinned(
    tmp_path: Path,
) -> None:
    ctx = _FakeContext()
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "profile"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    mgr = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx))

    with pytest.raises(CaptchaError, match="secsdk"):
        async with mgr.temp_tab() as page:
            assert page.closed is False
            mgr.mark_captcha("XHR captcha URL (secsdk)")
            raise CaptchaError("XHR captcha URL (secsdk)")

    # Browser MUST be torn down right away instead of sitting on about:blank for 180s
    assert ctx.closed is True
    assert ctx.close_calls == 1
    assert mgr._context is None
    assert mgr._idle_task is None
    assert mgr.captcha_tripped is True
    assert mgr.is_closed() is True


@pytest.mark.asyncio
async def test_temp_tab_preserves_browser_on_captcha_when_dm_pinned(tmp_path: Path) -> None:
    ctx = _FakeContext()
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "profile"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    mgr = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx))
    mgr.set_dm_pinned(True)

    with pytest.raises(CaptchaError, match="secsdk"):
        async with mgr.temp_tab() as page:
            mgr.mark_captcha("XHR captcha URL (secsdk)")
            raise CaptchaError("XHR captcha URL (secsdk)")

    assert page.closed is True
    assert ctx.closed is False
    assert mgr._context is ctx
    await mgr.close()


@pytest.mark.asyncio
async def test_mark_captcha_outside_temp_tab_tears_down_idle_browser_but_respects_active_login(
    tmp_path: Path,
) -> None:
    # 1. Idle unpinned context -> mark_captcha schedules immediate teardown
    ctx1 = _FakeContext()
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "profile1"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    mgr1 = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx1))
    async with mgr1.temp_tab():
        pass
    assert mgr1._context is ctx1
    assert mgr1._idle_task is not None

    mgr1.mark_captcha("XHR captcha URL (secsdk)")
    task = mgr1._idle_task
    assert task is not None
    await asyncio.wait_for(task, timeout=1.0)
    assert ctx1.closed is True
    assert mgr1._context is None

    # 2. Active interactive login page -> mark_captcha MUST NOT tear down context
    ctx2 = _FakeContext()
    mgr2 = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx2))
    mgr2._context = ctx2
    mgr2._login_page = _FakePage("https://www.douyin.com/", name="login_page")
    mgr2.mark_captcha("Captcha element visible")
    await asyncio.sleep(0.02)
    assert ctx2.closed is False
    assert mgr2._context is ctx2
    await mgr2.close()


@pytest.mark.asyncio
async def test_standalone_browser_xhr_tears_down_immediately_on_captcha(tmp_path: Path) -> None:
    ctx = _FakeContext()

    class _CaptchaPage(_FakePage):
        async def goto(self, url: str, **_kw: Any) -> None:
            self.url = url
            for cb in list(self._listeners.get("response") or ()):
                cb(types.SimpleNamespace(url="https://verify.snssdk.com/secsdk/challenge"))

    async def _new_captcha_page() -> _CaptchaPage:
        p = _CaptchaPage()
        ctx.pages.append(p)
        return p

    ctx.new_page = _new_captcha_page  # type: ignore[method-assign]
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "xhr_profile"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    xhr = BrowserXhrTransport(cfg, playwright_factory=_make_pw_factory(lambda: ctx))

    with pytest.raises(CaptchaError, match="secsdk"):
        await xhr.search_videos("焦糖布丁", limit=3)

    assert ctx.closed is True
    assert xhr._context is None
    assert xhr._idle_task is None


@pytest.mark.asyncio
async def test_shared_browser_plus_xhr_secsdk_captcha_tears_down_immediately(
    tmp_path: Path,
) -> None:
    """End-to-end BrowserXhrTransport -> SharedBrowserManager.temp_tab() secsdk teardown."""
    ctx = _FakeContext()

    class _SecsdkPage(_FakePage):
        async def goto(self, url: str, **_kw: Any) -> None:
            self.url = url
            for cb in list(self._listeners.get("response") or ()):
                cb(types.SimpleNamespace(url="https://verify.snssdk.com/secsdk/challenge"))

    async def _new_secsdk_page() -> _SecsdkPage:
        p = _SecsdkPage()
        ctx.pages.append(p)
        return p

    ctx.new_page = _new_secsdk_page  # type: ignore[method-assign]
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "shared_secsdk_profile"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    mgr = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx))
    xhr = BrowserXhrTransport(cfg, shared_browser=mgr)

    with pytest.raises(CaptchaError, match="secsdk"):
        await xhr.search_videos("焦糖布丁", limit=3)

    assert mgr.captcha_tripped is True
    assert "secsdk" in mgr.captcha_reason
    assert ctx.closed is True
    assert mgr._context is None
    assert mgr._idle_task is None


@pytest.mark.asyncio
async def test_temp_tab_cleans_popup_and_zombie_tabs_while_protecting_chat_tab(
    tmp_path: Path,
) -> None:
    # 1. Popup tab spawned during temp_tab + pre-existing zombie tabs -> capped cleanly to 1 baseline tab
    blank_0 = _FakePage("about:blank", name="blank_0")
    zombie_1 = _FakePage("https://www.douyin.com/old1", name="zombie_1")
    zombie_2 = _FakePage("https://www.douyin.com/old2", name="zombie_2")
    ctx = _FakeContext(initial_pages=[blank_0, zombie_1, zombie_2])
    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "profile_tabs"),
        browser_headless=True,
        browser_idle_close_s=180.0,
    )
    mgr = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx))

    popup_page = _FakePage("https://www.douyin.com/popup", name="popup")
    async with mgr.temp_tab() as tab:
        ctx.pages.append(popup_page)

    assert tab.closed is True
    assert popup_page.closed is True
    assert zombie_1.closed is True
    assert zombie_2.closed is True
    assert blank_0.closed is False  # baseline keep-alive tab preserved for idle reuse
    assert ctx.closed is False
    assert mgr._idle_task is not None
    await mgr.close()

    # 2. When chat_page is active, popups are closed but chat_page is strictly protected
    chat_tab = _FakePage("https://www.douyin.com/chat", name="chat")
    ctx2 = _FakeContext(initial_pages=[_FakePage("about:blank", name="blank"), chat_tab])
    mgr2 = SharedBrowserManager(cfg, playwright_factory=_make_pw_factory(lambda: ctx2))
    mgr2._context = ctx2
    mgr2._chat_page = chat_tab

    popup2 = _FakePage("https://www.douyin.com/ad", name="popup2")
    async with mgr2.temp_tab() as tab2:
        ctx2.pages.append(popup2)

    assert tab2.closed is True
    assert popup2.closed is True
    assert chat_tab.closed is False
    await mgr2.close()


# ---------------------------------------------------------------------------
# (b) Skip unlogged-in Douyin proactive background browser wakeups
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proactive_background_skips_unlogged_douyin_without_launching_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = WatchStore(tmp_path / "watch.sqlite3")
    await store.initialize()

    info_logs: list[str] = []
    from video_watch.companion import proactive as proactive_mod

    orig_info = proactive_mod.logger.info

    def _capture_info(msg: str, *args: Any, **kwargs: Any) -> None:
        rendered = msg % args if args else str(msg)
        info_logs.append(rendered)
        orig_info(msg, *args, **kwargs)

    monkeypatch.setattr(proactive_mod.logger, "info", _capture_info)

    def _forbid_launch() -> Any:
        raise AssertionError("Browser must NOT be launched during unlogged background tick")

    watch_cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "empty_profile"),
        browser_enabled=True,
        browser_headless=False,
    )
    shared_mgr = SharedBrowserManager(watch_cfg, playwright_factory=_forbid_launch)
    browser_xhr = BrowserXhrTransport(watch_cfg, shared_browser=shared_mgr)

    dy_calls: list[str] = []

    async def _spy_feed(*, limit: int = 10) -> list[BrowseCandidate]:
        dy_calls.append(f"feed:{limit}")
        return [BrowseCandidate(platform="douyin", media_id="7000000000000000001", title="dy")]

    async def _spy_search(kw: str, *, limit: int = 10) -> list[BrowseCandidate]:
        dy_calls.append(f"search:{kw}")
        return [BrowseCandidate(platform="douyin", media_id="7000000000000000002", title=kw)]

    monkeypatch.setattr(browser_xhr, "browse_feed", _spy_feed)
    monkeypatch.setattr(browser_xhr, "search_videos", _spy_search)

    bili_calls: list[str] = []

    class _FakeBiliHttp:
        async def fetch_popular(self, *, limit: int = 10) -> list[BrowseCandidate]:
            bili_calls.append("popular")
            return [
                BrowseCandidate(
                    platform="bilibili",
                    media_id="BV1BG0000001",
                    title="焦糖布丁做法",
                    author_name="甜品UP",
                )
            ]

        async def search_videos(self, kw: str, *, limit: int = 10) -> list[BrowseCandidate]:
            bili_calls.append(f"search:{kw}")
            return [
                BrowseCandidate(
                    platform="bilibili",
                    media_id="BV1BG0000002",
                    title=f"B站{kw}",
                    author_name="美食UP",
                )
            ]

        async def fetch_hot_search(self, *, limit: int = 10) -> list[HotTopic]:
            return []

    class _FakeDyHttp:
        async def fetch_hot_search(self, *, limit: int = 10) -> list[HotTopic]:
            return [HotTopic(word="今日热榜", platform="douyin")]

    pro_cfg = ProactiveConfig(
        browse_platforms=["douyin", "bilibili"],
        browse_sources=["feed", "popular", "hot_search", "interest_search"],
        interests=["焦糖布丁"],
        enable_bili_rcmd=False,
        enable_frequent_up_follow=False,
        require_douyin_login_for_auto_browse=True,
    )
    orch = ProactiveBrowseOrchestrator(
        http_transport=_FakeDyHttp(),  # type: ignore[arg-type]
        browser_transport=browser_xhr,
        bili_http_client=_FakeBiliHttp(),  # type: ignore[arg-type]
        watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
        bridge=types.SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=watch_cfg,
        proactive_config=pro_cfg,
    )

    try:
        # 1. Background tick while unlogged-in -> skips Douyin browser, emits single Chinese log, Bilibili unaffected!
        cands, hot, notes = await orch._discover_candidates(
            keyword="",
            limit=5,
            mood_keywords=["焦糖布丁"],
            is_background=True,
        )
        assert dy_calls == []
        assert "popular" in bili_calls
        assert any(c.platform == "bilibili" for c in cands)
        assert any(h.platform == "douyin" for h in hot)  # pure HTTP hot_search unaffected
        skip_logs = [m for m in info_logs if "跳过抖音浏览器采集" in m]
        assert len(skip_logs) == 1
        assert any("未登录抖音账号" in n for n in notes)

        # 2. Manual command (is_background=False) still respects user intent even when unlogged-in!
        dy_calls.clear()
        manual_cands, _hot2, _notes2 = await orch._discover_candidates(
            keyword="焦糖布丁",
            limit=5,
            is_background=False,
        )
        assert dy_calls == ["search:焦糖布丁"]
        assert any(c.platform == "douyin" for c in manual_cands)

        # 3. Opt-out (require_douyin_login_for_auto_browse=False) allows background Douyin even unlogged-in
        dy_calls.clear()
        orch.proactive_config.require_douyin_login_for_auto_browse = False
        await orch._discover_candidates(
            keyword="",
            limit=5,
            mood_keywords=["焦糖布丁"],
            is_background=True,
        )
        assert any(c.startswith("feed:") for c in dy_calls)
        assert any(c == "search:焦糖布丁" for c in dy_calls)

        # 4. Logged-in Douyin (cached sessionid cookie) -> background Douyin runs normally with default guard=True!
        dy_calls.clear()
        orch.proactive_config.require_douyin_login_for_auto_browse = True
        shared_mgr._save_cookie_cache(
            [{"name": "sessionid", "value": "valid_session_tok", "domain": ".douyin.com", "path": "/"}]
        )
        assert await browser_xhr.has_login_session() is True
        await orch._discover_candidates(
            keyword="",
            limit=5,
            mood_keywords=["焦糖布丁"],
            is_background=True,
        )
        assert any(c.startswith("feed:") for c in dy_calls)
        assert any(c == "search:焦糖布丁" for c in dy_calls)
    finally:
        await shared_mgr.close()
        await store.close()


@pytest.mark.asyncio
async def test_background_loop_passes_is_background_true_to_run_once(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "loop.sqlite3")
    await store.initialize()
    orch = ProactiveBrowseOrchestrator(
        http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        bili_http_client=None,
        watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
        bridge=types.SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        proactive_config=ProactiveConfig(interval_minutes=60, jitter_minutes=0),
    )

    seen_kwargs: list[dict[str, Any]] = []

    async def _fake_initial_delay() -> float:
        return 0.01

    async def _fake_run_once(**kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        orch._stop_event.set()
        return types.SimpleNamespace(
            status="ok",
            candidates_discovered=0,
            candidates_after_triage=0,
            watched_count=0,
            shared_count=0,
        )

    orch._compute_initial_browse_delay = _fake_initial_delay  # type: ignore[method-assign]
    orch.run_once = _fake_run_once  # type: ignore[method-assign]
    try:
        await asyncio.wait_for(orch._background_loop(), timeout=2.0)
        assert len(seen_kwargs) == 1
        assert seen_kwargs[0]["is_background"] is True
        assert seen_kwargs[0]["respect_min_gap"] is True
        assert seen_kwargs[0]["bypass_role_gate"] is False
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# (c) Non-intrusive Windows background window launch + interactive login restore
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_launch_start_minimized_platform_and_headless_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "video_watch.providers.douyin.shared_browser.detect_browser_executables",
        lambda *_a, **_kw: [],
    )
    calls: list[dict[str, Any]] = []
    fake_ctx = _FakeContext()

    async def _launch(**kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return fake_ctx

    pw = types.SimpleNamespace(
        chromium=types.SimpleNamespace(launch_persistent_context=_launch)
    )
    profile_dir = tmp_path / "p"

    # Windows + headless=False + start_minimized=True -> adds --start-minimized
    await launch_persistent_browser_context(
        pw,
        profile_dir=profile_dir,
        headless=False,
        platform_name="win32",
        start_minimized=True,
    )
    assert "--start-minimized" in calls[-1]["args"]
    assert "--start-minimized" not in DEFAULT_BROWSER_ARGS

    # Windows + headless=True -> must NOT add --start-minimized
    await launch_persistent_browser_context(
        pw,
        profile_dir=profile_dir,
        headless=True,
        platform_name="win32",
        start_minimized=True,
    )
    assert "--start-minimized" not in calls[-1]["args"]

    # Windows + interactive (start_minimized=False) -> must NOT add --start-minimized
    await launch_persistent_browser_context(
        pw,
        profile_dir=profile_dir,
        headless=False,
        platform_name="win32",
        start_minimized=False,
    )
    assert "--start-minimized" not in calls[-1]["args"]

    # Linux + headless=False + start_minimized=True -> must NOT add --start-minimized
    await launch_persistent_browser_context(
        pw,
        profile_dir=profile_dir,
        headless=False,
        platform_name="linux",
        env={"DISPLAY": ":0"},
        start_minimized=True,
    )
    assert "--start-minimized" not in calls[-1]["args"]


@pytest.mark.asyncio
async def test_shared_browser_background_window_minimize_and_interactive_login_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sb_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        "video_watch.providers.douyin.shared_browser.detect_browser_executables",
        lambda *_a, **_kw: [],
    )

    cdp_log: list[tuple[str, Any]] = []
    launch_calls: list[dict[str, Any]] = []
    ctx = _FakeContext(cdp_log=cdp_log)

    cfg = WatchConfig(
        browser_user_data_dir=str(tmp_path / "win_bg_profile"),
        browser_headless=False,
        browser_background_window=True,
    )
    mgr = SharedBrowserManager(
        cfg,
        playwright_factory=_make_pw_factory(lambda: ctx, launch_calls),
    )

    # 1. Non-interactive temp_tab launches with --start-minimized and sends CDP minimized
    async with mgr.temp_tab():
        pass

    assert len(launch_calls) == 1
    assert "--start-minimized" in launch_calls[0]["args"]
    assert (
        "Browser.setWindowBounds",
        {"windowId": 42, "bounds": {"windowState": "minimized"}},
    ) in cdp_log
    assert all(s.detached for s in ctx.cdp_sessions)
    snap = mgr.status_snapshot()
    assert snap["background_window"] is True
    assert snap["window_minimized"] is True

    # 2. Interactive context acquisition (used by QR login) restores window to normal via CDP
    cdp_log.clear()
    async with mgr.lock:
        reused = await mgr._ensure_context_locked(interactive=True)
    assert reused is ctx
    assert (
        "Browser.setWindowBounds",
        {"windowId": 42, "bounds": {"windowState": "normal"}},
    ) in cdp_log
    assert mgr.status_snapshot()["window_minimized"] is False
    await mgr.close()

    # 3. Fresh interactive launch does NOT pass --start-minimized
    launch_calls.clear()
    cdp_log.clear()
    ctx_interactive = _FakeContext(cdp_log=cdp_log)
    mgr_int = SharedBrowserManager(
        cfg,
        playwright_factory=_make_pw_factory(lambda: ctx_interactive, launch_calls),
    )
    async with mgr_int.lock:
        await mgr_int._ensure_context_locked(interactive=True)
    assert "--start-minimized" not in launch_calls[0]["args"]
    assert cdp_log == []
    await mgr_int.close()

    # 4. Opt-out browser_background_window=False -> normal launch, no CDP minimize
    launch_calls.clear()
    cdp_log.clear()
    ctx_optout = _FakeContext(cdp_log=cdp_log)
    cfg_optout = WatchConfig(
        browser_user_data_dir=str(tmp_path / "win_fg_profile"),
        browser_headless=False,
        browser_background_window=False,
    )
    mgr_optout = SharedBrowserManager(
        cfg_optout,
        playwright_factory=_make_pw_factory(lambda: ctx_optout, launch_calls),
    )
    async with mgr_optout.temp_tab():
        pass
    assert "--start-minimized" not in launch_calls[0]["args"]
    assert cdp_log == []
    await mgr_optout.close()

    # 5. CDP failure degrades cleanly fail-open without breaking temp_tab
    ctx_fail_cdp = _FakeContext(fail_cdp=True)
    mgr_fail = SharedBrowserManager(
        cfg,
        playwright_factory=_make_pw_factory(lambda: ctx_fail_cdp),
    )
    async with mgr_fail.temp_tab() as tab:
        assert tab is not None
    await mgr_fail.close()


# ---------------------------------------------------------------------------
# Config schema, Dashboard UI, Web API & main.py hot-reload parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_browser_hygiene_config_schema_dashboard_and_main_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs
    from video_watch.web.api import _validate_config_value

    repo_root = Path(__file__).resolve().parents[1]
    schema_bytes = (repo_root / "_conf_schema.json").read_bytes()
    assert not schema_bytes.startswith(b"\xef\xbb\xbf")
    schema = json.loads(schema_bytes.decode("utf-8"))

    bg_meta = schema["browser"]["items"]["background_window"]
    assert bg_meta["type"] == "bool"
    assert bg_meta["default"] is True
    assert "最小化" in bg_meta["description"]

    req_login_meta = schema["proactive"]["items"]["require_douyin_login_for_auto_browse"]
    assert req_login_meta["type"] == "bool"
    assert req_login_meta["default"] is True
    assert "登录" in req_login_meta["description"]

    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert 'data-cfg="browser.background_window"' in html
    assert 'data-cfg="proactive.require_douyin_login_for_auto_browse"' in html
    assert "background_window: true" in app_js
    assert "require_douyin_login_for_auto_browse: true" in app_js

    assert _validate_config_value("browser", "background_window", False, bg_meta) is False
    assert (
        _validate_config_value(
            "proactive", "require_douyin_login_for_auto_browse", False, req_login_meta
        )
        is False
    )

    # WatchConfig.from_mapping & ProactiveConfig.from_plugin_config defaults and overrides
    assert WatchConfig.from_mapping({}).browser_background_window is True
    assert (
        WatchConfig.from_mapping({"browser": {"background_window": False}}).browser_background_window
        is False
    )
    assert ProactiveConfig.from_plugin_config({}).require_douyin_login_for_auto_browse is True
    assert (
        ProactiveConfig.from_plugin_config(
            {"proactive": {"require_douyin_login_for_auto_browse": False}}
        ).require_douyin_login_for_auto_browse
        is False
    )

    # main.py init & hot-reload propagation
    data_dir = tmp_path / "plugin_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_mod = _load_main_with_stubs(monkeypatch, data_dir)
    raw_cfg: dict[str, Any] = {
        "browser": {"background_window": False},
        "proactive": {"require_douyin_login_for_auto_browse": False},
    }

    class _DummyCtx:
        def get_all_providers(self) -> list[Any]:
            return []

        def get_all_stars(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(_DummyCtx(), raw_cfg)
    await plugin.initialize()
    try:
        assert plugin.watch_config is not None
        assert plugin.watch_config.browser_background_window is False
        assert plugin.shared_browser is not None
        assert plugin.shared_browser.config.browser_background_window is False
        assert plugin.proactive is not None
        assert plugin.proactive.proactive_config.require_douyin_login_for_auto_browse is False
        assert plugin.proactive.status()["require_douyin_login_for_auto_browse"] is False

        raw_cfg["browser"]["background_window"] = True
        raw_cfg["proactive"]["require_douyin_login_for_auto_browse"] = True
        await plugin.apply_config_update()
        assert plugin.watch_config.browser_background_window is True
        assert plugin.shared_browser.config.browser_background_window is True
        assert plugin.proactive.proactive_config.require_douyin_login_for_auto_browse is True
    finally:
        await plugin.terminate()
