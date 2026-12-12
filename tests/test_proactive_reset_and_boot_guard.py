"""Regression tests for post-/reset bound_role proactive origin fallback
and cold-boot provider lookup guard before AstrBot loads providers.
"""

from __future__ import annotations

import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from main import VideoWatchPlugin
from tests.test_companion_bridge import (
    FakeCompanionAPI,
    _install_fake_companion_modules,
    _real_companion_digest,
    _sample_digest,
)
from video_watch.companion.bridge import (
    MAX_ROLE_INSTRUCTION_CHARS,
    CompanionBridge,
    CompanionBridgeConfig,
)
from video_watch.companion.reactive import ReactiveConfig, VideoWatchService
from video_watch.companion.topic_digest import TopicDigestConfig, TopicDigestSynthesizer
from video_watch.media.understand import VideoUnderstandingEngine, _resolve_taste_refiner_provider
from video_watch.models import WatchConfig
from video_watch.provider_guard import (
    host_chat_providers_ready,
    host_chat_providers_ready_async,
    host_stt_providers_ready,
)
from video_watch.web.api import VideoWatchWebAPI


class _TaskError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


# ---------------------------------------------------------------------------
# Post-/reset automatic_origin fallback to bound_role / bound_role_origin
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_reset_prefers_bound_role_origin_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When _origin raises conversation_context_reset, use schedule.bound_role_origin(..., extension_id='video_watch')."""
    bound_persona = " 你是一位喜欢和对方分享日常视频的陪伴伙伴。\n"
    expected_hash = _real_companion_digest(bound_persona)
    api = FakeCompanionAPI()
    helper_calls: list[tuple[Any, Any, str]] = []

    def _raise_reset(_ctx: Any, _bid: Any, _at: Any) -> Any:
        raise _TaskError("conversation_context_reset", "the native turn precedes this window's reset")

    def _bound_role_origin(
        ctx: Any, at: Any, *, extension_id: str = ""
    ) -> tuple[dict[str, Any], str]:
        helper_calls.append((ctx, at, extension_id))
        return (
            {
                "bound_role": ctx.key,
                "role_hash": expected_hash,
                "external_extension_event": {"extension_id": extension_id},
            },
            bound_persona,
        )

    api.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"turn_id": "turn-before-reset"},
        _origin=_raise_reset,
        bound_role_origin=_bound_role_origin,
    )
    _install_fake_companion_modules(monkeypatch, api)

    bridge = CompanionBridge(None, config=CompanionBridgeConfig())
    out = await bridge.submit_proactive_share(
        _sample_digest(),
        reason="看到一个很有趣的B站视频",
        now=datetime(2026, 12, 12, 12, 35, tzinfo=timezone.utc),
    )

    assert out.accepted is True
    assert len(helper_calls) == 1
    assert helper_calls[0][2] == "video_watch"
    assert len(api.proactive.contact_calls) == 1
    call = api.proactive.contact_calls[0]
    assert call["automatic_origin"] == {
        "bound_role": "private:default:1000123456",
        "role_hash": expected_hash,
        "external_extension_event": {"extension_id": "video_watch"},
    }
    assert call["role_instruction"] == bound_persona
    assert _real_companion_digest(call["role_instruction"]) == call["automatic_origin"]["role_hash"]


@pytest.mark.asyncio
async def test_post_reset_falls_back_to_bound_role_and_respects_validate_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When bound_role_origin is absent, fall back to schedule.bound_role(ctx, at) cleanly."""
    bound_persona = " 你是一位细心体贴的私聊陪伴角色。\n"
    expected_hash = _real_companion_digest(bound_persona)

    # 1. Stub schedule exposing bound_role(ctx, at) -> (instruction, guard) without validate_origin
    api_direct = FakeCompanionAPI()
    api_direct.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"turn_id": "turn-pre-reset"},
        _origin=lambda *_a: (_ for _ in ()).throw(
            _TaskError("conversation_context_reset", "the native turn precedes this window's reset")
        ),
        bound_role=lambda _ctx, _at: (bound_persona, object()),
    )
    _install_fake_companion_modules(monkeypatch, api_direct)

    bridge = CompanionBridge(None, config=CompanionBridgeConfig())
    out_direct = await bridge.submit_proactive_share(_sample_digest(), reason="reset bound_role direct")
    assert out_direct.accepted is True
    call_direct = api_direct.proactive.contact_calls[0]
    assert call_direct["automatic_origin"] == {
        "bound_role": "private:default:1000123456",
        "role_hash": expected_hash,
    }
    assert call_direct["role_instruction"] == bound_persona

    # 2. Schedule whose validate_origin requires external_extension_event marker
    api_validated = FakeCompanionAPI()

    def _validate_ext_only(_ctx: Any, origin: dict[str, Any], _at: Any) -> dict[str, Any]:
        if origin.get("external_extension_event", {}).get("extension_id") != "video_watch":
            raise _TaskError("contact_role_event_invalid", "requires event marker")
        return origin

    api_validated.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: None,  # empty/cleared post-reset window
        _origin=lambda *_a: (_ for _ in ()).throw(AssertionError("_origin should not run when latest is None")),
        bound_role=lambda _ctx, _at: (bound_persona, object()),
        validate_origin=_validate_ext_only,
    )
    _install_fake_companion_modules(monkeypatch, api_validated)

    out_val = await bridge.submit_proactive_share(_sample_digest(), reason="validated ext marker")
    assert out_val.accepted is True
    call_val = api_validated.proactive.contact_calls[0]
    assert call_val["automatic_origin"] == {
        "bound_role": "private:default:1000123456",
        "role_hash": expected_hash,
        "external_extension_event": {"extension_id": "video_watch"},
    }
    assert call_val["role_instruction"] == bound_persona

    # 3. Older stock schedule whose validate_origin rejects all non-built-in bound_role markers:
    #    must degrade safely to automatic_origin=None (not submit a rejected marker!).
    api_legacy = FakeCompanionAPI()
    api_legacy.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"turn_id": "turn-pre-reset"},
        _origin=lambda *_a: (_ for _ in ()).throw(
            _TaskError("conversation_context_reset", "the native turn precedes this window's reset")
        ),
        bound_role=lambda _ctx, _at: (bound_persona, object()),
        validate_origin=lambda *_a: (_ for _ in ()).throw(
            _TaskError("contact_role_event_invalid", "a bound role contact requires its original event")
        ),
    )
    _install_fake_companion_modules(monkeypatch, api_legacy)

    out_legacy = await bridge.submit_proactive_share(_sample_digest(), reason="legacy validate_origin degrade")
    assert out_legacy.accepted is True
    call_legacy = api_legacy.proactive.contact_calls[0]
    assert call_legacy["automatic_origin"] is None
    assert call_legacy["role_instruction"] == bound_persona


@pytest.mark.asyncio
async def test_foreground_busy_and_oversized_bound_role_do_not_bypass_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Foreground-busy errors must NOT fall back to bound_role; oversized bound_role degrades safely."""
    bridge = CompanionBridge(None, config=CompanionBridgeConfig())

    # 1. Foreground busy error must NOT invoke bound_role
    bound_called = False

    def _unexpected_bound_role(*_a: Any, **_kw: Any) -> Any:
        nonlocal bound_called
        bound_called = True
        return ("不应触发", object())

    api_busy = FakeCompanionAPI()
    api_busy.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"turn_id": "turn-active"},
        _origin=lambda *_a: (_ for _ in ()).throw(
            _TaskError("contact_foreground_reply_in_flight", "a foreground reply is currently in flight")
        ),
        bound_role=_unexpected_bound_role,
        bound_role_origin=_unexpected_bound_role,
    )
    _install_fake_companion_modules(monkeypatch, api_busy)

    out_busy = await bridge.submit_proactive_share(_sample_digest(), reason="foreground busy")
    assert out_busy.accepted is True
    assert bound_called is False
    assert api_busy.proactive.contact_calls[0]["automatic_origin"] is None

    # 2. Oversized bound_role instruction > MAX_ROLE_INSTRUCTION_CHARS -> safe None fallback
    oversized = "超" * (MAX_ROLE_INSTRUCTION_CHARS + 16)
    api_over = FakeCompanionAPI()
    api_over.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"turn_id": "turn-pre-reset"},
        _origin=lambda *_a: (_ for _ in ()).throw(_TaskError("conversation_context_reset")),
        bound_role=lambda _ctx, _at: (oversized, object()),
    )
    _install_fake_companion_modules(monkeypatch, api_over)

    out_over = await bridge.submit_proactive_share(_sample_digest(), reason="oversized bound_role")
    assert out_over.accepted is True
    assert api_over.proactive.contact_calls[0]["automatic_origin"] is None
    assert api_over.proactive.contact_calls[0]["role_instruction"] == "你是一位温柔自然的中文陪伴伙伴。"


# ---------------------------------------------------------------------------
# Cold-boot provider lookup guard before AstrBot finishes loading providers
# ---------------------------------------------------------------------------


class _FakeProvider:
    def __init__(self, pid: str = "demo/chat-main", model: str = "chat-main") -> None:
        self._id = pid
        self._model = model
        self.provider_config = {"type": "openai_chat_completion", "modalities": ["text", "image"]}

    def meta(self) -> SimpleNamespace:
        return SimpleNamespace(id=self._id, model=self._model, type="openai_chat_completion")


class _FakeSttProvider:
    def __init__(self, pid: str = "demo/stt-main") -> None:
        self._id = pid

    def meta(self) -> SimpleNamespace:
        return SimpleNamespace(id=self._id, model="whisper", type="openai_stt")

    async def get_text(self, audio_url: str) -> str:
        return audio_url


class _ColdBootContext:
    """Simulates AstrBot startup where plugins load BEFORE ProviderManager initializes providers."""

    def __init__(self) -> None:
        self.provider_manager = SimpleNamespace(
            provider_insts=[],
            inst_map={},
            stt_provider_insts=[],
        )
        self.using_chat_calls: list[str] = []
        self.using_stt_calls: int = 0
        self.registered_web_apis: list[Any] = []

    def get_all_providers(self) -> list[Any]:
        return list(self.provider_manager.provider_insts)

    def get_all_stt_providers(self) -> list[Any]:
        return list(self.provider_manager.stt_provider_insts)

    def get_using_provider(self, umo: Any = None) -> Any | None:
        self.using_chat_calls.append(f"sync:{umo}")
        if self.provider_manager.provider_insts:
            return self.provider_manager.provider_insts[0]
        return None

    async def get_using_provider_async(self, umo: Any = None) -> Any | None:
        self.using_chat_calls.append(f"async:{umo}")
        if self.provider_manager.provider_insts:
            return self.provider_manager.provider_insts[0]
        return None

    async def get_current_chat_provider_id(self, umo: str = "") -> str:
        self.using_chat_calls.append(f"current_id:{umo}")
        if self.provider_manager.provider_insts:
            return self.provider_manager.provider_insts[0].meta().id
        raise RuntimeError("Provider not found")

    def get_using_stt_provider(self) -> Any | None:
        self.using_stt_calls += 1
        if self.provider_manager.stt_provider_insts:
            return self.provider_manager.stt_provider_insts[0]
        return None

    async def get_using_stt_provider_async(self) -> Any | None:
        self.using_stt_calls += 1
        if self.provider_manager.stt_provider_insts:
            return self.provider_manager.stt_provider_insts[0]
        return None

    def register_web_api(self, route: str, handler: Any, methods: list[str], desc: str) -> None:
        self.registered_web_apis.append((route, handler, methods, desc))

    def load_providers(self) -> tuple[_FakeProvider, _FakeSttProvider]:
        chat_prov = _FakeProvider("demo/chat-main", "chat-main")
        stt_prov = _FakeSttProvider("demo/stt-main")
        self.provider_manager.provider_insts = [chat_prov]
        self.provider_manager.inst_map = {"demo/chat-main": chat_prov}
        self.provider_manager.stt_provider_insts = [stt_prov]
        return chat_prov, stt_prov


@pytest.mark.asyncio
async def test_cold_boot_defers_provider_lookups_and_resolves_after_astrbot_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero get_using_provider / get_using_stt_provider calls during cold boot; resolves cleanly once loaded."""
    ctx = _ColdBootContext()

    # Readiness guards report False during cold boot before providers are loaded
    assert host_chat_providers_ready(ctx) is False
    assert await host_chat_providers_ready_async(ctx) is False
    assert host_stt_providers_ready(ctx) is False

    plugin = VideoWatchPlugin(ctx, {"proactive": {"auto_browse_enabled": False}})
    monkeypatch.setattr(plugin, "_resolve_data_dir", lambda: tmp_path)
    await plugin.initialize()
    try:
        # Cold-boot init must emit ZERO provider lookups
        assert ctx.using_chat_calls == []
        assert ctx.using_stt_calls == 0

        # Probing any provider helper during cold boot must short-circuit with ZERO calls
        event = SimpleNamespace(unified_msg_origin="onebot_qq:FriendMessage:10001")
        assert plugin._chat_supports_images(event) is True
        assert await plugin.bridge.resolve_conversation_provider_id_async("onebot_qq:FriendMessage:10001") == (
            "",
            "unavailable",
        )
        assert await plugin.bridge.resolve_judge_provider_id_async() == ""
        assert plugin.understand_engine is not None
        assert plugin.understand_engine._active_chat_provider() is None
        assert await plugin.understand_engine._resolve_stt_provider() is None
        assert await _resolve_taste_refiner_provider(ctx, requested_provider_id="__chat__") == ("", None)
        assert plugin.topic_synthesizer is not None
        assert await plugin.topic_synthesizer._resolve_chat_provider() == ("", None)
        assert plugin.reactive is not None
        assert plugin.reactive._active_chat_supports_images(event) is True
        assert plugin.web_api is not None
        assert plugin.web_api._active_chat_provider_id() == ""
        assert plugin.web_api._provider_display_name("demo/chat-main", providers=[]) == "demo/chat-main"
        stt_boot = plugin.web_api._inspect_stt_status()
        assert stt_boot["available"] is False

        assert ctx.using_chat_calls == []
        assert ctx.using_stt_calls == 0

        # Now AstrBot finishes loading providers and fires on_astrbot_loaded
        chat_prov, stt_prov = ctx.load_providers()
        await plugin.on_astrbot_loaded()
        assert plugin._astrbot_loaded is True
        assert host_chat_providers_ready(ctx, astrbot_loaded=plugin._astrbot_loaded) is True
        assert await host_chat_providers_ready_async(ctx) is True
        assert host_stt_providers_ready(ctx, astrbot_loaded=plugin._astrbot_loaded) is True

        # First-use lookups now resolve cleanly to the loaded providers
        pid, src = await plugin.bridge.resolve_conversation_provider_id_async("onebot_qq:FriendMessage:10001")
        assert pid == "demo/chat-main"
        assert src == "astrbot_umo_chat_provider"
        assert await plugin.bridge.resolve_judge_provider_id_async() == "demo/chat-main"
        assert plugin.understand_engine._active_chat_provider() is chat_prov
        assert await plugin.understand_engine._resolve_stt_provider() is stt_prov
        assert await _resolve_taste_refiner_provider(ctx, requested_provider_id="__chat__") == (
            "demo/chat-main",
            None,
        )
        assert await plugin.topic_synthesizer._resolve_chat_provider() == ("demo/chat-main", None)
        assert plugin.web_api._active_chat_provider_id() == "demo/chat-main"
        assert "chat-main" in plugin.web_api._provider_display_name("demo/chat-main", providers=[])
        stt_ready = plugin.web_api._inspect_stt_status()
        assert stt_ready["available"] is True
        assert stt_ready["active_id"] == "demo/stt-main"
        assert len(ctx.using_chat_calls) > 0
        assert ctx.using_stt_calls > 0
    finally:
        await plugin.terminate()


def test_minimal_mock_context_remains_compatible(tmp_path: Path) -> None:
    """Minimal test contexts without provider_manager/get_all_providers remain ready unless cold-boot gated."""
    minimal_ctx = SimpleNamespace(get_using_provider=lambda umo=None: _FakeProvider())
    assert host_chat_providers_ready(minimal_ctx) is True
    assert host_chat_providers_ready(minimal_ctx, astrbot_loaded=True) is True
    assert host_chat_providers_ready(minimal_ctx, astrbot_loaded=False) is False

    # Direct component checks on a cold-boot context
    cold_ctx = _ColdBootContext()
    engine = VideoUnderstandingEngine(cold_ctx, WatchConfig())
    assert engine._active_chat_provider() is None
    svc = VideoWatchService(
        context=cold_ctx,
        http_transport=None,  # type: ignore[arg-type]
        browser_transport=None,
        bili_http_client=None,
        understand_engine=engine,
        store=None,  # type: ignore[arg-type]
        watch_config=WatchConfig(),
        reactive_config=ReactiveConfig(),
        thumb_cache_dir=tmp_path / "thumbs",
    )
    assert svc._active_chat_supports_images(SimpleNamespace(unified_msg_origin="qq:FriendMessage:1")) is True
    synth = TopicDigestSynthesizer(None, cold_ctx, TopicDigestConfig())  # type: ignore[arg-type]
    assert synth is not None
    web = VideoWatchWebAPI(SimpleNamespace(context=cold_ctx, _astrbot_loaded=False))
    assert web._active_chat_provider_id() == ""
    assert cold_ctx.using_chat_calls == []
    assert cold_ctx.using_stt_calls == 0
