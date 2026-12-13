"""Unit tests for video_watch local CEP v1 Mobile Hub adapter."""

from __future__ import annotations

from types import SimpleNamespace as NS
import unittest

from video_watch.companion.cep_hub import CepMobileHubAdapter
from video_watch.models import VideoAuthor, VideoMedia


class _FakeCepAPI:
    def __init__(self):
        self.media_resolvers = {}
        self.mobile_actions = {}

    def capabilities(self):
        return {
            "cep_protocol_version": "cep.v1",
            "cep_primitives": ["media_resolvers", "mobile_actions", "mobile_event_push"],
        }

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


if __name__ == "__main__":
    unittest.main()
