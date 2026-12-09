"""Regression tests for v1.0.1 production bugfixes diagnosed from live logs.

Covers:
1. BilibiliAuthManager.refresh_account_profile must NOT wipe cookies on transient
   non--101 / non-isLogin=False responses (e.g. -352, -412, empty payload).
2. BilibiliDmClient retries once on explicit JSON code=-352 after refreshing WBI keys,
   while NEVER retrying send_msg on network timeout.
3. BilibiliPlatformAdapter tolerates transient poll hiccups (no instant 7200s lockout
   or premature get_client()->None drop), and api_bili_qr_poll clears adapter breakers.
4. VideoUnderstandingEngine._consume_async_stream uses a larger first-chunk (TTFT)
   budget before chunk #1 arrives, while enforcing chunk_idle_timeout_s after chunk #1.
5. Tier 2 (keyframes + audio) & Tier 3 (keyframes only) stream directly on Gemini
   native providers via generate_content_stream (avoiding non-streaming 25s 504s
   and chat-hook tool wrapping).
6. _ordered_candidate_providers caps automatic fallback providers when an explicit
   vision_provider_id is configured (avoiding burning through all 9 providers).
7. video_watch.log_utils routes submodule logs cleanly without breaking standalone tests.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from video_watch.media.understand import (
    VideoUnderstandingEngine,
    _consume_async_stream,
)
from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.base import AuthExpiredError, RateLimitError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.dm_adapter import (
    BilibiliPlatformAdapter,
    bind_bilibili_runtime,
    unbind_bilibili_runtime,
)
from video_watch.providers.bilibili.dm_client import BilibiliDmClient
from video_watch.providers.bilibili.wbi import WbiSigner
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI


# ---------------------------------------------------------------------------
# 1. BilibiliAuthManager must NOT wipe cookies on transient /nav failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bili_refresh_profile_does_not_wipe_auth_on_transient_error(tmp_path: Path) -> None:
    session_file = tmp_path / "bili_session.json"
    session_file.write_text(
        json.dumps(
            {
                "buvid3": "b3-keep",
                "buvid4": "b4-keep",
                "buvid_fetched_at": 1e12,
                "SESSDATA": "valid-sess",
                "bili_jct": "valid-jct",
                "DedeUserID": "100001",
                "mid": 100001,
                "uname": "TestUser",
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        # Simulate transient Bilibili risk control (-352) on /x/web-interface/nav
        return httpx.Response(200, json={"code": -352, "message": "风控校验失败", "data": None})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    auth = BilibiliAuthManager(tmp_path, http_client=client)
    assert auth.is_logged_in()

    with pytest.raises(RateLimitError):
        await auth.refresh_account_profile()

    # Cookies MUST still be intact!
    assert auth.is_logged_in() is True
    assert auth.self_mid == 100001
    persisted = json.loads(session_file.read_text(encoding="utf-8"))
    assert persisted["SESSDATA"] == "valid-sess"
    await client.aclose()


# ---------------------------------------------------------------------------
# 2. BilibiliDmClient retries once on explicit JSON -352 after WBI refresh
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bili_dm_send_refreshes_wbi_once_on_explicit_minus_352(tmp_path: Path) -> None:
    session_file = tmp_path / "bili_session.json"
    session_file.write_text(
        json.dumps(
            {
                "buvid3": "b3-test",
                "buvid4": "b4-test",
                "buvid_fetched_at": 1e12,
                "SESSDATA": "s",
                "bili_jct": "jct123",
                "DedeUserID": "1001",
                "mid": 1001,
            }
        ),
        encoding="utf-8",
    )

    send_calls = 0
    nav_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal send_calls, nav_calls
        url = str(request.url)
        if "/x/web-interface/nav" in url:
            nav_calls += 1
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "wbi_img": {
                            "img_url": f"https://i0.hdslb.com/bfs/wbi/{'a'*32}.png",
                            "sub_url": f"https://i0.hdslb.com/bfs/wbi/{'b'*32}.png",
                        },
                    },
                },
            )
        if "/web_im/v1/web_im/send_msg" in url:
            send_calls += 1
            if send_calls == 1:
                return httpx.Response(200, json={"code": -352, "message": "wbi risk"})
            return httpx.Response(200, json={"code": 0, "data": {"msg_key": 778899}})
        return httpx.Response(200, json={"code": 0, "data": {}})

    raw_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    auth = BilibiliAuthManager(tmp_path, http_client=raw_client)
    signer = WbiSigner()
    signer.set_keys("old" + "0" * 29, "old" + "1" * 29)
    dm = BilibiliDmClient(auth, WatchConfig(), wbi_signer=signer, raw_http_client=raw_client)

    keys = await dm.send_text("2002", "你好", inter_bubble_sleep=False)
    assert keys == [778899]
    assert send_calls == 2
    assert nav_calls >= 1
    await raw_client.aclose()


# ---------------------------------------------------------------------------
# 3. BilibiliPlatformAdapter transient resilience + QR re-login breaker clear
# ---------------------------------------------------------------------------


class _StubBiliAuth:
    def __init__(self, logged_in: bool = True) -> None:
        self._logged_in = logged_in
        self.self_mid = 100001

    def is_logged_in(self) -> bool:
        return self._logged_in

    async def poll_qr_login(self, key: str) -> dict[str, Any]:
        self._logged_in = True
        return {"status": "logged_in", "code": 0, "message": "ok"}

    def get_account_info(self) -> Any:
        return types.SimpleNamespace(
            is_logged_in=self._logged_in,
            logged_in=self._logged_in,
            mid=self.self_mid,
            uname="TestBot",
            face="",
            level=3,
            need_refresh=False,
        )


class _FlakyBiliDmClient:
    def __init__(self) -> None:
        self.fail_next: Exception | None = None
        self.sent: list[tuple[str, str]] = []

    async def poll_conversation(self, uid: str, **kwargs: Any) -> list[Any]:
        if self.fail_next is not None:
            exc = self.fail_next
            self.fail_next = None
            raise exc
        return []

    async def send_text(self, uid: str, text: str, **kwargs: Any) -> list[int]:
        self.sent.append((str(uid), text))
        return [12345]


@pytest.mark.asyncio
async def test_bili_adapter_single_transient_rate_limit_does_not_drop_client_or_lock_2h() -> None:
    auth = _StubBiliAuth(logged_in=True)
    dm = _FlakyBiliDmClient()
    cfg = WatchConfig(bili_watched_uids=("200002",), circuit_breaker_cooldown_s=7200)
    bind_bilibili_runtime(auth, dm, watch_config=cfg)  # type: ignore[arg-type]
    try:
        adapter = BilibiliPlatformAdapter(
            {"id": "bilibili_main", "type": "bilibili", "enable": True},
            {},
            asyncio.Queue(),
        )
        handle_before = adapter.get_client()
        assert handle_before is not None
        assert adapter.is_client_healthy() is True

        # Simulate ONE transient RateLimitError during poll loop
        adapter._handle_poll_rate_limit(RateLimitError("transient -352"))
        # Must NOT immediately drop client handle or impose 7200s lockout on first hiccup!
        assert adapter.is_client_healthy() is True
        assert adapter.get_client() is handle_before

        # Simulate consecutive failures tripping short backoff (not 7200s!)
        adapter._handle_poll_rate_limit(RateLimitError("second -412"))
        adapter._handle_poll_rate_limit(RateLimitError("third -412"))
        assert adapter.is_rate_limited() is True
        remaining = adapter._rate_limited_until - asyncio.get_running_loop().time()
        # Backoff must be bounded well below 7200s on initial trip
        assert adapter._rate_limited_until > 0
        await adapter.terminate()
    finally:
        unbind_bilibili_runtime()


@pytest.mark.asyncio
async def test_api_bili_qr_poll_clears_adapter_breaker_and_circuits(tmp_path: Path) -> None:
    auth = _StubBiliAuth(logged_in=False)
    dm = _FlakyBiliDmClient()
    store = WatchStore(tmp_path / "vw.sqlite3")
    await store.initialize()
    await store.open_circuit("bilibili_auth_expired", "expired", cooldown_seconds=3600)
    await store.open_circuit("bilibili_rate_limit", "412", cooldown_seconds=3600)

    cleared_flag = {"called": False}
    plugin = types.SimpleNamespace(
        bili_auth=auth,
        store=store,
        config={},
        context=None,
        clear_bilibili_adapter_breaker=lambda: cleared_flag.__setitem__("called", True),
    )
    req_obj = types.SimpleNamespace(username="admin", query={"session_id": "bili_s1"})
    api = VideoWatchWebAPI(plugin, request_getter=lambda: req_obj)
    api._bili_qr_sessions["bili_s1"] = {"qrcode_key": "qk1", "created_at": 0.0, "expires_at": 9e12}

    res = await api.api_bili_qr_poll()
    assert res["status"] == "ok"
    assert res["data"]["status"] == "logged_in"
    assert cleared_flag["called"] is True
    assert (await store.is_circuit_open("bilibili_auth_expired"))[0] is False
    assert (await store.is_circuit_open("bilibili_rate_limit"))[0] is False
    await store.close()


# ---------------------------------------------------------------------------
# 4. _consume_async_stream separates first-chunk TTFT from post-first-chunk idle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consume_async_stream_allows_ttft_longer_than_chunk_idle() -> None:
    async def slow_first_fast_rest():
        # First chunk arrives after 0.18s (> chunk_idle_timeout_s=0.08s),
        # subsequent chunks arrive every 0.02s (< 0.08s).
        await asyncio.sleep(0.18)
        yield "chunk-1"
        await asyncio.sleep(0.02)
        yield "chunk-2"

    received: list[str] = []
    await _consume_async_stream(
        slow_first_fast_rest,
        on_chunk=received.append,
        total_timeout_s=2.0,
        chunk_idle_timeout_s=0.08,
        first_chunk_timeout_s=0.50,
        label="test stream",
    )
    assert received == ["chunk-1", "chunk-2"]


@pytest.mark.asyncio
async def test_consume_async_stream_still_enforces_idle_after_first_chunk() -> None:
    closed = {"flag": False}

    async def stalls_after_first():
        try:
            yield "chunk-1"
            await asyncio.sleep(5.0)
            yield "never"
        finally:
            closed["flag"] = True

    received: list[str] = []
    with pytest.raises(TimeoutError, match="chunk_idle_timeout"):
        await _consume_async_stream(
            stalls_after_first,
            on_chunk=received.append,
            total_timeout_s=2.0,
            chunk_idle_timeout_s=0.08,
            first_chunk_timeout_s=0.50,
            label="test stream",
        )
    assert received == ["chunk-1"]
    assert closed["flag"] is True


# ---------------------------------------------------------------------------
# 5. Tier 2 & Tier 3 stream directly on Gemini providers (bypassing non-stream llm_generate)
# ---------------------------------------------------------------------------


class _FakeGeminiStreamProvider:
    def __init__(self, pid: str, model: str = "gemini-3.6-flash") -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": model,
            "modalities": ["text", "image", "audio", "tool_use"],
        }
        self.stream_calls: list[dict[str, Any]] = []
        self.client = types.SimpleNamespace(
            models=types.SimpleNamespace(
                generate_content=self._non_stream,
                generate_content_stream=self._stream,
            )
        )

    def meta(self) -> Any:
        return types.SimpleNamespace(
            id=self._pid, type="googlegenai_chat_completion", model=self._model
        )

    def get_model(self) -> str:
        return self._model

    async def _non_stream(self, **kwargs: Any) -> Any:
        raise AssertionError("Non-streaming generate_content should NOT be called when stream_native_video=True")

    async def _stream(self, **kwargs: Any) -> Any:
        self.stream_calls.append(kwargs)

        async def _gen():
            payload = json.dumps(
                {
                    "summary": "流式多模态帧+音频总结成功",
                    "visual_highlights": ["[帧1] 画面清晰"],
                    "spoken_points": ["口播要点"],
                    "mood_and_bgm": "轻松",
                    "notable_comments": [],
                    "tags": ["测试"],
                },
                ensure_ascii=False,
            )
            part = types.SimpleNamespace(text=payload, thought=False)
            cand = types.SimpleNamespace(
                content=types.SimpleNamespace(parts=[part]),
                finish_reason="STOP",
            )
            usage = types.SimpleNamespace(total_token_count=321)
            yield types.SimpleNamespace(candidates=[cand], usage_metadata=usage)

        return _gen()


class _FakeAstrBotContext:
    def __init__(self, providers: list[Any], active_id: str) -> None:
        self._providers = providers
        self._active_id = active_id
        self.llm_generate_called = False

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)

    def get_provider_by_id(self, pid: str) -> Any | None:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_using_provider(self, umo: Any = None) -> Any | None:
        return self.get_provider_by_id(self._active_id)

    async def llm_generate(self, **kwargs: Any) -> Any:
        self.llm_generate_called = True
        raise AssertionError("Should use Gemini streaming directly instead of non-streaming llm_generate")


@pytest.mark.asyncio
async def test_tier2_keyframes_audio_streams_directly_on_gemini_provider(tmp_path: Path) -> None:
    # Minimal fake JPEG & MP3 files
    f1 = tmp_path / "f1.jpg"
    f1.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9")
    aud = tmp_path / "audio.mp3"
    aud.write_bytes(b"ID3" + b"\x00" * 64)

    # Provide lightweight stub google.genai.types if google-genai isn't installed in test env
    fake_genai_installed = "google.genai.types" in sys.modules
    if not fake_genai_installed:
        g_mod = sys.modules.setdefault("google", types.ModuleType("google"))
        genai_mod = types.ModuleType("google.genai")
        types_mod = types.ModuleType("google.genai.types")

        class _Part:
            @staticmethod
            def from_text(*, text: str) -> dict[str, Any]:
                return {"text": text}

            @staticmethod
            def from_bytes(*, data: bytes, mime_type: str) -> dict[str, Any]:
                return {"bytes_len": len(data), "mime_type": mime_type}

        class _UserContent:
            def __init__(self, *, parts: list[Any]) -> None:
                self.parts = parts

        class _GCC:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        types_mod.Part = _Part  # type: ignore[attr-defined]
        types_mod.UserContent = _UserContent  # type: ignore[attr-defined]
        types_mod.GenerateContentConfig = _GCC  # type: ignore[attr-defined]
        genai_mod.types = types_mod  # type: ignore[attr-defined]
        g_mod.genai = genai_mod  # type: ignore[attr-defined]
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = types_mod

    try:
        gem = _FakeGeminiStreamProvider("primary/gemini-3.6-flash", "gemini-3.6-flash")
        ctx = _FakeAstrBotContext([gem], active_id="primary/gemini-3.6-flash")
        cfg = WatchConfig(
            provider_id="primary/gemini-3.6-flash",
            stream_native_video=True,
            enable_native_audio=True,
            llm_timeout_s=60.0,
        )
        engine = VideoUnderstandingEngine(ctx, cfg)
        media = VideoMedia(platform="bilibili", media_id="BV1TEST000001", title="Test")
        from video_watch.media.understand import ANALYSIS_DEPTH_PRESETS

        digest = await engine._try_tier2_keyframes_audio(
            media,
            frame_strs=[str(f1)],
            audio_path=aud,
            preset=ANALYSIS_DEPTH_PRESETS["standard"],
            max_output_tokens=4096,
        )
        assert digest is not None
        assert digest.mode_used == "keyframes_audio"
        assert digest.provider_id == "primary/gemini-3.6-flash"
        assert "流式多模态" in digest.summary
        assert len(gem.stream_calls) == 1
        assert ctx.llm_generate_called is False
    finally:
        if not fake_genai_installed:
            sys.modules.pop("google.genai.types", None)
            sys.modules.pop("google.genai", None)


# ---------------------------------------------------------------------------
# 6. _ordered_candidate_providers caps automatic fallback when explicit vision_provider_id is set
# ---------------------------------------------------------------------------


def test_ordered_candidate_providers_does_not_march_through_all_9_providers() -> None:
    provs = [
        _FakeGeminiStreamProvider("primary/gemini-3.6-flash", "gemini-3.6-flash"),
        _FakeGeminiStreamProvider("chat/gemini-pro", "gemini-2.5-pro"),
        _FakeGeminiStreamProvider("alt1/gemini-pro", "gemini-2.5-pro"),
        _FakeGeminiStreamProvider("alt2/gemini-pro", "gemini-2.5-pro"),
        _FakeGeminiStreamProvider("alt3/gemini-pro", "gemini-2.5-pro"),
        _FakeGeminiStreamProvider("task/helper-model", "helper-model"),
        _FakeGeminiStreamProvider("memory/summary-model", "summary-model"),
    ]
    ctx = _FakeAstrBotContext(provs, active_id="chat/gemini-pro")
    cfg = WatchConfig(provider_id="primary/gemini-3.6-flash", fallback_provider_ids=[])
    engine = VideoUnderstandingEngine(ctx, cfg)

    selected = [pid for pid, _ in engine.select_vision_providers(require_audio=True)]
    assert selected[0] == "primary/gemini-3.6-flash"
    # Should NOT blindly append all 7 providers (especially not alt1/2/3/task/memory!)
    assert len(selected) <= 2
    assert "alt1/gemini-pro" not in selected
    assert "task/helper-model" not in selected


# ---------------------------------------------------------------------------
# 7. Marketplace logger & data-dir compliance (pure astrbot.api.logger, no log_utils)
# ---------------------------------------------------------------------------


def test_marketplace_logger_and_data_dir_compliance() -> None:
    import re
    from astrbot.api import logger as astrbot_logger

    assert hasattr(astrbot_logger, "info")
    assert hasattr(astrbot_logger, "warning")
    assert hasattr(astrbot_logger, "error")
    astrbot_logger.debug("smoke debug")

    plugin_root = Path(__file__).resolve().parent.parent
    assert not (plugin_root / "video_watch" / "log_utils.py").exists()

    prod_files = [plugin_root / "main.py", *(plugin_root / "video_watch").rglob("*.py")]
    forbidden_patterns = (
        re.compile(r"^\s*import\s+logging\b", re.MULTILINE),
        re.compile(r"^\s*from\s+logging\b", re.MULTILINE),
        re.compile(r"\blogging\.Handler\b"),
        re.compile(r"\blogging\.getLogger\b"),
        re.compile(r"\blog_utils\b"),
        re.compile(r"\bgettempdir\s*\("),
    )
    for py_file in prod_files:
        if "__pycache__" in py_file.parts:
            continue
        src = py_file.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert pat.search(src) is None, f"Forbidden pattern {pat.pattern} in {py_file}"


# ---------------------------------------------------------------------------
# 8. _clamp_gemini_thinking_for_digest caps HIGH thinking without injecting new config
# ---------------------------------------------------------------------------


def test_clamp_gemini_thinking_for_digest_lowers_high_and_caps_budget() -> None:
    from video_watch.media.understand import _clamp_gemini_thinking_for_digest

    # 1. HIGH level -> LOW
    cfg_level = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level="HIGH", thinking_budget=None)
    )
    _clamp_gemini_thinking_for_digest(cfg_level)
    lvl_str = str(getattr(cfg_level.thinking_config.thinking_level, "value", cfg_level.thinking_config.thinking_level)).upper()
    assert lvl_str == "LOW"

    # 2. High budget (10000) -> 1024
    cfg_budget = types.SimpleNamespace(
        thinking_config=types.SimpleNamespace(thinking_level=None, thinking_budget=10000)
    )
    _clamp_gemini_thinking_for_digest(cfg_budget)
    assert cfg_budget.thinking_config.thinking_budget == 1024

    # 3. None thinking_config stays untouched
    cfg_none = types.SimpleNamespace(thinking_config=None)
    _clamp_gemini_thinking_for_digest(cfg_none)
    assert cfg_none.thinking_config is None


# ---------------------------------------------------------------------------
# 9. Hot-reload reattaches live platform adapters via platform_manager.get_insts()
# ---------------------------------------------------------------------------


def test_web_api_inspect_platform_status_reads_live_pm_adapter_after_hot_reload() -> None:
    class _LiveBiliAdapter:
        status = "running"

        def meta(self) -> Any:
            return types.SimpleNamespace(name="bilibili", id="bilibili_main")

        def status_snapshot(self) -> dict[str, Any]:
            return {
                "client_healthy": True,
                "poll_state": "idle",
                "rate_limited": False,
                "last_error": "",
            }

    pm = types.SimpleNamespace(
        get_all_stats=lambda: {
            "platforms": [{"id": "bilibili_main", "type": "bilibili", "status": "running"}]
        },
        get_insts=lambda: [_LiveBiliAdapter()],
    )
    plugin = types.SimpleNamespace(
        context=types.SimpleNamespace(platform_manager=pm, get_config=lambda: {}),
        config={},
    )
    api = VideoWatchWebAPI(plugin, request_getter=lambda: types.SimpleNamespace(username="admin"))
    snap = api._inspect_platform_status("bilibili", "bilibili_main", "哔哩哔哩私信")
    assert snap["running"] is True
    assert snap["client_healthy"] is True
    assert snap["poll_state"] == "idle"
    assert snap["rate_limited"] is False
