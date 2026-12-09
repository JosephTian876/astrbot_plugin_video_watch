"""Unit tests for domestic API proxy isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from video_watch.models import WatchConfig
from video_watch.network import (
    build_httpx_client,
    redact_proxy_url,
    resolve_httpx_proxy_kwargs,
    resolve_playwright_proxy,
    validate_proxy_url,
)
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.comment_client import BilibiliCommentClient
from video_watch.providers.bilibili.dm_client import BilibiliDmClient
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.providers.douyin.browser_xhr import BrowserXhrTransport
from video_watch.providers.douyin.dm_client import DouyinDmClient
from video_watch.providers.douyin.http_fast import HttpFastTransport
from video_watch.providers.douyin.shared_browser import SharedBrowserManager
from video_watch.web.api import _validate_config_value


def test_proxy_url_validation_and_redaction() -> None:
    assert validate_proxy_url("") == ""
    assert validate_proxy_url("   ") == ""
    assert validate_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert validate_proxy_url("https://proxy.example.com:8443") == "https://proxy.example.com:8443"
    assert validate_proxy_url("socks5://user:pass@127.0.0.1:1080") == "socks5://user:pass@127.0.0.1:1080"
    assert validate_proxy_url("socks5h://127.0.0.1:1080") == "socks5h://127.0.0.1:1080"

    assert redact_proxy_url("http://alice:supersecret@127.0.0.1:7890") == "http://***@127.0.0.1:7890"
    assert redact_proxy_url("socks5h://127.0.0.1:1080") == "socks5h://127.0.0.1:1080"
    assert redact_proxy_url("") == ""

    with pytest.raises(ValueError, match="不支持的代理协议"):
        validate_proxy_url("ftp://127.0.0.1:21")
    with pytest.raises(ValueError, match="缺少主机名"):
        validate_proxy_url("http://:7890")


def test_default_proxy_kwargs_isolate_from_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")

    cfg = WatchConfig()
    assert cfg.proxy_url == ""
    assert cfg.respect_env_proxy is False

    kwargs = resolve_httpx_proxy_kwargs(cfg)
    assert kwargs == {"trust_env": False}

    # Opt-in env proxy inheritance when proxy_url is empty
    cfg_env = WatchConfig.from_mapping({"network": {"respect_env_proxy": True}})
    assert resolve_httpx_proxy_kwargs(cfg_env) == {"trust_env": True}

    # Explicit proxy always sets trust_env=False and binds proxy
    cfg_explicit = WatchConfig.from_mapping(
        {"network": {"proxy_url": "http://127.0.0.1:8888", "respect_env_proxy": True}}
    )
    assert resolve_httpx_proxy_kwargs(cfg_explicit) == {
        "trust_env": False,
        "proxy": "http://127.0.0.1:8888",
    }

    # Custom transport (e.g., shared MockTransport) omits proxy cleanly
    assert resolve_httpx_proxy_kwargs(cfg_explicit, has_custom_transport=True) == {
        "trust_env": False,
    }


def test_resolve_playwright_proxy_modes() -> None:
    # Default: direct mode adds --no-proxy-server to bypass Windows system proxy
    proxy_cfg, args = resolve_playwright_proxy(WatchConfig())
    assert proxy_cfg is None
    assert args == ["--no-proxy-server"]

    # Opt-in env/system proxy: neither explicit proxy nor --no-proxy-server
    proxy_cfg_env, args_env = resolve_playwright_proxy(
        WatchConfig(respect_env_proxy=True)
    )
    assert proxy_cfg_env is None
    assert args_env == []

    # Explicit proxy with credentials & socks5h -> socks5 normalization
    proxy_cfg_socks, args_socks = resolve_playwright_proxy(
        WatchConfig(proxy_url="socks5h://u%401:p%3A2@127.0.0.1:1080")
    )
    assert proxy_cfg_socks == {
        "server": "socks5://127.0.0.1:1080",
        "username": "u@1",
        "password": "p:2",
    }
    assert args_socks == []


@pytest.mark.asyncio
async def test_all_domestic_providers_ignore_host_env_proxy_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:7890")

    cfg = WatchConfig()
    bili_auth = BilibiliAuthManager(tmp_path / "bili", config=cfg)
    bili_http = BilibiliHttpClient(bili_auth, cfg)
    bili_comment = BilibiliCommentClient(bili_auth, cfg)
    bili_dm = BilibiliDmClient(bili_auth, cfg)
    dy_http = HttpFastTransport(cfg)
    shared_browser = SharedBrowserManager(cfg)
    dy_dm = DouyinDmClient(shared_browser, cfg)

    clients = [
        bili_auth._get_client(),
        bili_http._get_client(),
        bili_http._get_cdn_client(),
        bili_comment._get_client(),
        bili_dm._get_client(),
        dy_http._get_client(),
        dy_dm._get_http_client(),
    ]
    try:
        for client in clients:
            assert isinstance(client, httpx.AsyncClient)
            assert client._trust_env is False
            assert client._mounts == {}
    finally:
        await bili_auth.close()
        await bili_http.close()
        await bili_comment.close()
        await bili_dm.close()
        await dy_http.close()
        await dy_dm.close()


@pytest.mark.asyncio
async def test_explicit_proxy_applied_to_httpx_and_browsers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    cfg = WatchConfig(
        proxy_url="http://127.0.0.1:7891",
        browser_user_data_dir=str(tmp_path / "profile"),
    )

    client = build_httpx_client(cfg, timeout=5.0)
    try:
        assert client._trust_env is False
        mount_transports = list(client._mounts.values())
        assert len(mount_transports) >= 1
        proxy_urls = [
            str(getattr(getattr(tr, "_pool", None), "_proxy_url", ""))
            for tr in mount_transports
        ]
        assert any("127.0.0.1" in u and "7891" in u for u in proxy_urls), proxy_urls
    finally:
        await client.aclose()

    captured_launches: list[dict[str, Any]] = []

    class _FakeBrowser:
        def is_connected(self) -> bool:
            return True

    class _FakeContext:
        browser = _FakeBrowser()

        async def close(self) -> None:
            return None

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> _FakeContext:
            captured_launches.append(kwargs)
            return _FakeContext()

    class _FakePwMgr:
        async def __aenter__(self) -> Any:
            return type("_Pw", (), {"chromium": _FakeChromium()})()

        async def __aexit__(self, *_a: Any) -> None:
            return None

    # 1. SharedBrowserManager with explicit proxy
    mgr = SharedBrowserManager(cfg, playwright_factory=lambda: _FakePwMgr())
    await mgr._ensure_context_locked()
    await mgr.close()

    # 2. BrowserXhrTransport with direct default mode
    direct_cfg = WatchConfig(browser_user_data_dir=str(tmp_path / "profile2"))
    xhr = BrowserXhrTransport(direct_cfg, playwright_factory=lambda: _FakePwMgr())
    await xhr._ensure_context_locked()
    await xhr.close()

    assert len(captured_launches) == 2
    assert captured_launches[0]["proxy"] == {"server": "http://127.0.0.1:7891"}
    assert "--no-proxy-server" not in captured_launches[0]["args"]

    assert "proxy" not in captured_launches[1]
    assert "--no-proxy-server" in captured_launches[1]["args"]


def test_web_api_config_validation_rejects_bad_proxy_url() -> None:
    meta = {"type": "string", "default": ""}
    assert _validate_config_value("network", "proxy_url", "", meta) == ""
    assert (
        _validate_config_value("network", "proxy_url", "http://127.0.0.1:7890", meta)
        == "http://127.0.0.1:7890"
    )
    with pytest.raises(ValueError, match="不支持的代理协议"):
        _validate_config_value("network", "proxy_url", "ftp://127.0.0.1:21", meta)


@pytest.mark.asyncio
async def test_main_apply_config_update_rebuilds_clients_on_proxy_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs

    data_dir = tmp_path / "plugin_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_mod = _load_main_with_stubs(monkeypatch, data_dir)

    raw_cfg: dict[str, Any] = {
        "network": {
            "proxy_url": "",
            "respect_env_proxy": False,
        }
    }

    class _DummyCtx:
        def get_all_providers(self) -> list[Any]:
            return []

        def get_all_stars(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(_DummyCtx(), raw_cfg)
    await plugin.initialize()
    try:
        assert plugin.bili_auth is not None
        assert plugin.bili_http_client is not None
        assert plugin.http_transport is not None

        old_bili_client = plugin.bili_http_client._get_client()
        old_auth_client = plugin.bili_auth._get_client()
        old_dy_client = plugin.http_transport._get_client()
        assert old_bili_client._trust_env is False
        assert old_auth_client._trust_env is False
        assert old_dy_client._trust_env is False

        # Update proxy config and hot-reload -> owned clients must close and rebuild
        raw_cfg["network"]["proxy_url"] = "http://127.0.0.1:7899"
        await plugin.apply_config_update()

        assert plugin.bili_http_client._client is None
        assert plugin.bili_auth._client is None
        assert plugin.http_transport._client is None

        new_bili_client = plugin.bili_http_client._get_client()
        assert new_bili_client is not old_bili_client
        assert new_bili_client._trust_env is False
        assert len(new_bili_client._mounts) >= 1
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_dashboard_ui_and_web_api_expose_network_proxy_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from video_watch.web.api import VideoWatchWebAPI

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")

    assert 'data-cfg="network.proxy_url"' in html
    assert 'data-cfg="network.respect_env_proxy"' in html
    assert "respect_env_proxy: false" in app_js
    assert 'proxy_url: ""' in app_js

    reloaded = 0

    class _FakePlugin:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {}

        async def apply_config_update(self) -> None:
            nonlocal reloaded
            reloaded += 1

    plugin = _FakePlugin()
    api = VideoWatchWebAPI(plugin)
    view = api._build_full_config_view()
    assert view["network"] == {"proxy_url": "", "respect_env_proxy": False}

    updated = await api._apply_config_patch(
        {"network": {"proxy_url": "http://127.0.0.1:7890", "respect_env_proxy": False}}
    )
    assert updated["network"]["proxy_url"] == "http://127.0.0.1:7890"
    assert updated["network"]["respect_env_proxy"] is False
    assert reloaded == 1

    with pytest.raises(ValueError, match="不支持的代理协议"):
        await api._apply_config_patch({"network": {"proxy_url": "ftp://127.0.0.1:21"}})
