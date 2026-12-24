"""Unit tests for video_watch local CEP v1 Mobile Hub adapter."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import video_watch.companion.cep_hub as cep_hub_mod
from video_watch.companion.cep_hub import CepMobileHubAdapter
from video_watch.models import VideoAuthor, VideoMedia


class _FakeCepAPI:
    def __init__(self, *, primitives: list[str] | None = None) -> None:
        self.media_resolvers: dict[str, tuple[str, dict]] = {}
        self.mobile_actions: dict[str, tuple[str, str, dict]] = {}
        self._primitives = (
            ["media_resolvers", "mobile_actions", "mobile_event_push"]
            if primitives is None
            else list(primitives)
        )

    def capabilities(self):
        return {
            "cep_protocol_version": "cep.v1",
            "cep_primitives": list(self._primitives),
        }

    def list_media_resolvers(self):
        return [pid for pid, _kw in self.media_resolvers.values()]

    def list_mobile_actions(self, namespace: str | None = None):
        return [
            act
            for ns, act, _kw in self.mobile_actions.values()
            if namespace is None or ns == namespace
        ]

    def register_media_resolver(self, provider_id, **kwargs):
        tok = f"mr:{provider_id}"
        self.media_resolvers[tok] = (provider_id, kwargs)
        return tok

    def unregister_media_resolver(self, token):
        return self.media_resolvers.pop(token, None) is not None

    def register_mobile_action(self, namespace, action, **kwargs):
        tok = f"act:{namespace}:{action}"
        self.mobile_actions[tok] = (namespace, action, kwargs)
        return tok

    def unregister_mobile_action(self, token):
        return self.mobile_actions.pop(token, None) is not None


class CepHubAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_guest_preview_has_no_persistent_login_or_late_result(self):
        from video_watch.providers.bilibili.auth import BilibiliAuthManager

        with patch.object(Path, "is_file", side_effect=AssertionError("unexpected login read")):
            visitor = BilibiliAuthManager(None)
        self.assertIsNone(visitor.session_path)
        visitor._save_session()
        self.assertFalse(visitor.is_logged_in())
        bridge = NS(config={"prefer_private_companion": True})

        async def fetch(ref, **_kwargs):
            bridge.config["prefer_private_companion"] = False
            return NS(video_urls=["https://example.test/public.mp4"])

        adapter = CepMobileHubAdapter(
            bridge, bili_http_client=NS(fetch_media=fetch), http_transport=None,
        )
        self.assertIsNone(await adapter.resolve_media_for_together("https://b23.tv/test"))
        self.assertFalse(bridge.config["prefer_private_companion"])
        await adapter.aclose()
        self.assertIsNone(await adapter.resolve_media_for_together("https://b23.tv/test"))

    async def test_registers_resolves_b23_short_link_and_unregisters(self):
        api = _FakeCepAPI()
        bridge = NS(discover_api=lambda: (api, "sys_modules", "7.5.10"))

        async def fake_bili_fetch(ref, **_kwargs):
            return VideoMedia(
                platform="bilibili",
                media_id="BV1xx411c7mD",
                bvid="BV1xx411c7mD",
                title="短链展开测试视频",
                share_url="https://www.bilibili.com/video/BV1xx411c7mD",
                duration_ms=125000,
                author=VideoAuthor(uid="1", nickname="UP测试"),
                video_urls=["https://upos.bilivideo.example.test/v.m4s"],
                dash_audio_urls=["https://upos.bilivideo.example.test/a.m4s"],
                video_codec="avc",
            )

        adapter = CepMobileHubAdapter(
            bridge,
            bili_http_client=NS(fetch_media=fake_bili_fetch),
            http_transport=None,
        )
        res = adapter.register()
        self.assertTrue(res["media_resolver"])
        self.assertTrue(res["mobile_actions"])
        self.assertTrue(adapter.can_handle_url("https://b23.tv/abc123"))
        self.assertTrue(adapter.can_handle_url("https://bili2233.cn/abc1234"))
        self.assertTrue(adapter.can_handle_url("https://v.douyin.com/demo/"))
        self.assertFalse(adapter.can_handle_url("https://example.com/page"))

        resolved = await adapter.resolve_media_for_together("https://b23.tv/abc123")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["source"], "bilibili")
        self.assertEqual(resolved["playback_mode"], "dash")
        self.assertEqual(resolved["source_url"], "https://upos.bilivideo.example.test/v.m4s")
        self.assertEqual(resolved["audio_source_url"], "https://upos.bilivideo.example.test/a.m4s")
        self.assertNotIn("Cookie", resolved["request_headers"])

        preview = await adapter.action_resolve_preview({"url": "https://b23.tv/abc123"})
        self.assertEqual(preview["bvid"], "BV1xx411c7mD")
        self.assertTrue(preview["stream_available"])

        adapter.unregister()
        self.assertEqual(api.media_resolvers, {})
        self.assertEqual(api.mobile_actions, {})

    async def test_real_bilibili_dash_in_lowbr_video_urls_returns_dash_with_audio(self):
        """P0 regression: real BilibiliHttpClient DASH stores video tracks in lowbr_video_urls (video_urls=[])."""
        bridge = NS(discover_api=lambda: (None, "", ""))

        async def fake_bili_dash_fetch(ref, **_kwargs):
            return VideoMedia(
                platform="bilibili",
                media_id="BV1DASH00001",
                bvid="BV1DASH00001",
                title="真实DASH双轨视频",
                share_url="https://www.bilibili.com/video/BV1DASH00001",
                duration_ms=90000,
                author=VideoAuthor(uid="9", nickname="测试UP"),
                video_urls=[],
                lowbr_video_urls=["https://upos.bilivideo.example.test/lowbr_v.m4s"],
                dash_audio_urls=["https://upos.bilivideo.example.test/dash_a.m4s"],
                video_codec="avc",
            )

        adapter = CepMobileHubAdapter(
            bridge,
            bili_http_client=NS(fetch_media=fake_bili_dash_fetch),
            http_transport=None,
        )
        resolved = await adapter.resolve_media_for_together("https://www.bilibili.com/video/BV1DASH00001")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["playback_mode"], "dash")
        self.assertEqual(resolved["source_url"], "https://upos.bilivideo.example.test/lowbr_v.m4s")
        self.assertEqual(resolved["audio_source_url"], "https://upos.bilivideo.example.test/dash_a.m4s")
        self.assertEqual(resolved["audio_content_type"], "audio/mp4")
        self.assertNotIn("cookie", {k.lower() for k in resolved["request_headers"]})

    async def test_bilibili_progressive_mp4_without_dash_audio(self):
        bridge = NS(discover_api=lambda: (None, "", ""))

        async def fake_bili_prog_fetch(ref, **_kwargs):
            return VideoMedia(
                platform="bilibili",
                media_id="BV1PROG00001",
                bvid="BV1PROG00001",
                title="单文件MP4视频",
                share_url="https://www.bilibili.com/video/BV1PROG00001",
                duration_ms=60000,
                lowbr_video_urls=["https://upos.bilivideo.example.test/prog480.mp4"],
                dash_audio_urls=[],
            )

        adapter = CepMobileHubAdapter(
            bridge,
            bili_http_client=NS(fetch_media=fake_bili_prog_fetch),
            http_transport=None,
        )
        resolved = await adapter.resolve_media_for_together("【好片】b23.tv/BV1PROG00001")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["playback_mode"], "progressive")
        self.assertEqual(resolved["source_url"], "https://upos.bilivideo.example.test/prog480.mp4")
        self.assertEqual(resolved["audio_source_url"], "")
        self.assertEqual(resolved["audio_content_type"], "")

    async def test_douyin_and_schemeless_short_link_resolution(self):
        bridge = NS(discover_api=lambda: (None, "", ""))
        seen_refs: list[str] = []

        async def fake_dy_fetch(ref, **_kwargs):
            seen_refs.append(ref.raw_url)
            return VideoMedia(
                platform="douyin",
                media_id="7312345678901234567",
                title="抖音测试视频",
                share_url="https://www.douyin.com/video/7312345678901234567",
                duration_ms=42500,
                author=VideoAuthor(uid="88", nickname="抖测试"),
                lowbr_video_urls=["https://v26-web.douyinvod.example.test/demo.mp4"],
            )

        adapter = CepMobileHubAdapter(
            bridge,
            bili_http_client=None,
            http_transport=NS(fetch_media=fake_dy_fetch),
        )
        self.assertTrue(adapter.can_handle_url("复制打开抖音 v.douyin.com/iDEMO123/ 看看"))
        resolved = await adapter.resolve_media_for_together("复制打开抖音 v.douyin.com/iDEMO123/ 看看")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["source"], "douyin")
        self.assertEqual(resolved["playback_mode"], "progressive")
        self.assertEqual(resolved["source_url"], "https://v26-web.douyinvod.example.test/demo.mp4")
        self.assertEqual(resolved["duration"], 42.5)
        self.assertNotIn("cookie", {k.lower() for k in resolved["request_headers"]})
        self.assertTrue(seen_refs and seen_refs[0].startswith("https://v.douyin.com/"))

    async def test_rejects_bilibili_opus_and_douyin_note_urls_and_expanded_notes(self):
        bridge = NS(discover_api=lambda: (None, "", ""))
        fetch_called = {"count": 0}

        async def fake_fetch(ref, **_kwargs):
            fetch_called["count"] += 1
            return VideoMedia(
                platform=ref.platform,
                media_id="7312345678901234567",
                media_type="note",
                title="展开后的图文",
                video_urls=["https://example.test/should_not_use.mp4"],
            )

        adapter = CepMobileHubAdapter(
            bridge,
            bili_http_client=NS(fetch_media=fake_fetch),
            http_transport=NS(fetch_media=fake_fetch),
        )
        for non_video in (
            "https://www.bilibili.com/opus/912345678901234567",
            "https://t.bilibili.com/912345678901234567",
            "https://www.douyin.com/note/7312345678901234567",
            "https://www.iesdouyin.com/share/slides/7312345678901234567",
        ):
            self.assertFalse(adapter.can_handle_url(non_video), non_video)
            self.assertIsNone(await adapter.resolve_media_for_together(non_video))
        self.assertEqual(fetch_called["count"], 0)

        # Short link expanding to a note carousel also returns None cleanly
        self.assertIsNone(await adapter.resolve_media_for_together("https://v.douyin.com/noteShort/"))
        self.assertEqual(fetch_called["count"], 1)

    async def test_respects_prefer_private_companion_false_and_hot_toggle(self):
        api = _FakeCepAPI()
        cfg = NS(prefer_private_companion=False)
        bridge = NS(config=cfg, discover_api=lambda: (api, "sys_modules", "7.5.10"))

        adapter = CepMobileHubAdapter(bridge, bili_http_client=None, http_transport=None)
        res_off = adapter.register()
        self.assertEqual(res_off, {"media_resolver": False, "mobile_actions": False})
        self.assertEqual(api.media_resolvers, {})
        adapter.schedule_retry_if_needed(delay_seconds=0.01, sentinel_interval=0.02)
        self.assertIsNone(adapter._retry_task)

        # Enable via hot config -> registers cleanly
        cfg.prefer_private_companion = True
        res_on = adapter.register()
        self.assertEqual(res_on, {"media_resolver": True, "mobile_actions": True})
        self.assertEqual(len(api.media_resolvers), 1)

        # Disable again -> register() unregisters immediately
        cfg.prefer_private_companion = False
        res_off2 = adapter.register()
        self.assertEqual(res_off2, {"media_resolver": False, "mobile_actions": False})
        self.assertEqual(api.media_resolvers, {})
        self.assertEqual(api.mobile_actions, {})

    async def test_missing_and_legacy_pc_fail_open_with_60s_sentinel_backoff(self):
        # 1. Missing private_companion
        bridge_none = NS(discover_api=lambda: (None, "", ""))
        adapter_none = CepMobileHubAdapter(bridge_none, bili_http_client=None, http_transport=None)
        self.assertEqual(
            adapter_none.register(),
            {"media_resolver": False, "mobile_actions": False},
        )
        self.assertFalse(adapter_none._last_probe_had_cep)

        # 2. Legacy private_companion without CEP primitives -> fail-open & 60s sentinel backoff
        legacy_api = _FakeCepAPI(primitives=[])
        bridge_legacy = NS(discover_api=lambda: (legacy_api, "sys_modules", "7.5.8"))
        adapter = CepMobileHubAdapter(bridge_legacy, bili_http_client=None, http_transport=None)
        self.assertEqual(
            adapter.register(),
            {"media_resolver": False, "mobile_actions": False},
        )
        self.assertFalse(adapter._last_probe_had_cep)

        recorded_sleeps: list[float] = []
        stop_ev = asyncio.Event()
        real_sleep = asyncio.sleep

        async def _fake_sleep(sec: float) -> None:
            recorded_sleeps.append(float(sec))
            if len(recorded_sleeps) >= 4:
                stop_ev.set()
                raise asyncio.CancelledError()
            await real_sleep(0)

        with patch.object(cep_hub_mod.asyncio, "sleep", side_effect=_fake_sleep):
            adapter.schedule_retry_if_needed(
                delay_seconds=4.0,
                sentinel_interval=15.0,
                unavailable_interval=60.0,
            )
            await asyncio.wait_for(stop_ev.wait(), timeout=2.0)
            await adapter.aclose()

        # First 2 startup probes (4s, 8s), then backed off to 60s (NOT 15s!)
        self.assertEqual(recorded_sleeps[:4], [4.0, 8.0, 60.0, 60.0])

    async def test_hot_reload_rebinds_on_replaced_bus_and_dropped_tokens(self):
        api1 = _FakeCepAPI()
        current_api = {"api": api1}
        bridge = NS(discover_api=lambda: (current_api["api"], "sys_modules", "7.5.10"))

        adapter = CepMobileHubAdapter(bridge, bili_http_client=None, http_transport=None)
        self.assertEqual(adapter.register(), {"media_resolver": True, "mobile_actions": True})
        self.assertTrue(adapter._last_probe_had_cep)

        # Simulate private_companion hot-reload creating a fresh bus instance
        api2 = _FakeCepAPI()
        current_api["api"] = api2
        self.assertEqual(adapter.register(), {"media_resolver": True, "mobile_actions": True})
        self.assertEqual(len(api2.media_resolvers), 1)
        self.assertEqual(len(api2.mobile_actions), 1)

        # Simulate bus clearing resolvers in-place -> register() detects missing resolver & rebinds
        api2.media_resolvers.clear()
        self.assertEqual(adapter.register(), {"media_resolver": True, "mobile_actions": True})
        self.assertEqual(len(api2.media_resolvers), 1)

    async def test_rejects_non_http_urls_and_handles_fetch_errors_preserving_cancelled(self):
        bridge = NS(discover_api=lambda: (None, "", ""))

        async def fake_bad_urls(ref, **_kwargs):
            return VideoMedia(
                platform="bilibili",
                media_id="BV1BAD000001",
                bvid="BV1BAD000001",
                video_urls=["javascript:alert(1)", "file:///etc/passwd"],
                lowbr_video_urls=["data:video/mp4;base64,AAAA"],
                dash_audio_urls=["ftp://invalid.test/a.m4s"],
            )

        adapter_bad = CepMobileHubAdapter(
            bridge, bili_http_client=NS(fetch_media=fake_bad_urls), http_transport=None
        )
        self.assertIsNone(
            await adapter_bad.resolve_media_for_together("https://www.bilibili.com/video/BV1BAD000001")
        )

        # Runtime fetch exception is caught cleanly and returns None
        async def fake_boom(ref, **_kwargs):
            raise RuntimeError("upstream 502")

        adapter_err = CepMobileHubAdapter(
            bridge, bili_http_client=NS(fetch_media=fake_boom), http_transport=None
        )
        self.assertIsNone(
            await adapter_err.resolve_media_for_together("https://www.bilibili.com/video/BV1BAD000001")
        )

        # asyncio.CancelledError MUST propagate untouched
        async def fake_cancel(ref, **_kwargs):
            raise asyncio.CancelledError()

        adapter_cancel = CepMobileHubAdapter(
            bridge, bili_http_client=NS(fetch_media=fake_cancel), http_transport=None
        )
        with self.assertRaises(asyncio.CancelledError):
            await adapter_cancel.resolve_media_for_together("https://www.bilibili.com/video/BV1BAD000001")

    async def test_aclose_awaits_sentinel_cancellation_and_blocks_reregister(self):
        api = _FakeCepAPI()
        bridge = NS(discover_api=lambda: (api, "sys_modules", "7.5.10"))
        adapter = CepMobileHubAdapter(bridge, bili_http_client=None, http_transport=None)
        adapter.register()
        adapter.schedule_retry_if_needed(delay_seconds=30.0, sentinel_interval=30.0)
        task = adapter._retry_task
        self.assertIsNotNone(task)
        await asyncio.sleep(0)
        self.assertFalse(task.done())

        await adapter.aclose()
        self.assertTrue(task.done())
        self.assertTrue(task.cancelled())
        self.assertIsNone(adapter._retry_task)
        self.assertEqual(api.media_resolvers, {})
        self.assertEqual(api.mobile_actions, {})

        # Closed adapter never re-registers or restarts sentinel
        self.assertEqual(
            adapter.register(),
            {"media_resolver": False, "mobile_actions": False},
        )
        adapter.schedule_retry_if_needed(delay_seconds=0.01)
        self.assertIsNone(adapter._retry_task)

    async def test_main_lifecycle_syncs_prefer_private_companion_and_awaits_aclose(self):
        import tempfile
        from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            import pytest

            mp = pytest.MonkeyPatch()
            try:
                main_mod = _load_main_with_stubs(mp, data_dir)
                raw_cfg: dict = {"companion": {"prefer_private_companion": False}}
                ctx = NS(get_all_providers=lambda: [], get_all_stars=lambda: [])
                plugin = main_mod.VideoWatchPlugin(ctx, raw_cfg)
                await plugin.initialize()
                try:
                    self.assertIsNotNone(plugin.cep_hub)
                    self.assertIsNone(plugin.cep_hub._retry_task)

                    # Hot-reload toggle ON -> starts sentinel
                    raw_cfg["companion"]["prefer_private_companion"] = True
                    await plugin.apply_config_update()
                    self.assertIsNotNone(plugin.cep_hub._retry_task)

                    # Hot-reload toggle OFF -> cancels sentinel
                    raw_cfg["companion"]["prefer_private_companion"] = False
                    await plugin.apply_config_update()
                    self.assertIsNone(plugin.cep_hub._retry_task)

                    # Toggle ON again before terminate to verify terminate() awaits aclose()
                    raw_cfg["companion"]["prefer_private_companion"] = True
                    await plugin.apply_config_update()
                    sentinel_task = plugin.cep_hub._retry_task
                    self.assertIsNotNone(sentinel_task)
                finally:
                    await plugin.terminate()
                self.assertIsNone(plugin.cep_hub)
                self.assertTrue(sentinel_task.done())
            finally:
                mp.undo()


if __name__ == "__main__":
    unittest.main()
