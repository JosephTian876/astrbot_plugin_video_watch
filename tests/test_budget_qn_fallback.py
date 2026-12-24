"""Unit tests for budget-aware Bilibili qn fallback, CDN MediaTooLargeError retry, and rewatch unlimited cap."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.test_main_v1_3_0 import _load_main_with_stubs
from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.base import MediaTooLargeError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import BilibiliHttpClient

_RANGE_HDR_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _make_ready_auth(tmp_path: Path, client: httpx.AsyncClient) -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path, http_client=client)
    auth.buvid3 = "MOCK_B3"
    auth.buvid4 = "MOCK_B4"
    auth.buvid_fetched_at = 9_999_999_999.0
    auth._sessdata = "SECRET_SESSDATA_NEVER_SEND_TO_CDN"
    auth._bili_jct = "SECRET_BILI_JCT"
    return auth


def _wbi_nav_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "code": 0,
            "data": {
                "wbi_img": {
                    "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                    "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                }
            },
        },
    )


@pytest.mark.asyncio
async def test_playurl_probes_lower_qn_when_durl_exceeds_budget(tmp_path: Path) -> None:
    """When qn=32 durl exceeds max_download_bytes, record it in video_urls and probe qn=16 (skipping qn=64)."""
    probed_durl_qns: list[int] = []
    dash_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal dash_calls
        url = str(request.url)
        if "/x/web-interface/nav" in url:
            return _wbi_nav_response()
        if "/x/player/wbi/playurl" in url:
            fnval = int(request.url.params.get("fnval", "1"))
            qn = int(request.url.params.get("qn", "0"))
            if fnval == 16:
                dash_calls += 1
                return httpx.Response(200, json={"code": -404, "data": {}})
            probed_durl_qns.append(qn)
            if qn == 32:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "durl": [
                                {
                                    "size": 65_000_000,
                                    "url": "https://upos-a.bilivideo.com/v_480p.mp4",
                                    "backup_url": ["https://upos-b.bilivideo.com/v_480p.mp4"],
                                }
                            ]
                        },
                    },
                )
            if qn == 16:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "durl": [
                                {
                                    "size": 28_000_000,
                                    "url": "https://upos-a.bilivideo.com/v_360p.mp4",
                                }
                            ]
                        },
                    },
                )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        cfg = WatchConfig(bilibili_preferred_qn=32, max_download_bytes=55_000_000)
        bili = BilibiliHttpClient(auth, cfg, http_client=client)

        lowbr, video_urls, dash_audio, est_bytes, codec = await bili._fetch_playurl_with_meta(
            "BV1BUDGET0001", 10001, duration_s=600.0
        )

    assert probed_durl_qns == [32, 16]
    assert dash_calls == 0
    assert lowbr == ["https://upos-a.bilivideo.com/v_360p.mp4"]
    assert video_urls == [
        "https://upos-a.bilivideo.com/v_480p.mp4",
        "https://upos-b.bilivideo.com/v_480p.mp4",
    ]
    assert dash_audio == []
    assert est_bytes == 28_000_000
    assert codec == "avc"


@pytest.mark.asyncio
async def test_playurl_preferred_qn80_steps_down_and_unlimited_keeps_first_hit(
    tmp_path: Path,
) -> None:
    """qn=80 steps down through 64 -> 32 until within budget; max_download_bytes=-1 stops on first hit."""
    sizes = {80: 90_000_000, 64: 50_000_000, 32: 20_000_000, 16: 10_000_000}
    probed: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/x/web-interface/nav" in url:
            return _wbi_nav_response()
        if "/x/player/wbi/playurl" in url:
            qn = int(request.url.params.get("qn", "0"))
            probed.append(qn)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "durl": [
                            {
                                "size": sizes[qn],
                                "url": f"https://upos-a.bilivideo.com/v_{qn}.mp4",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(
            auth,
            WatchConfig(bilibili_preferred_qn=80, max_download_bytes=25_000_000),
            http_client=client,
        )
        lowbr, video_urls, _aud, est_bytes, _codec = await bili._fetch_playurl_with_meta(
            "BV1BUDGET0002", 10002, duration_s=300.0
        )
        assert probed == [80, 64, 32]
        assert lowbr == ["https://upos-a.bilivideo.com/v_32.mp4"]
        assert video_urls == [
            "https://upos-a.bilivideo.com/v_80.mp4",
            "https://upos-a.bilivideo.com/v_64.mp4",
        ]
        assert est_bytes == 20_000_000

        # Unlimited (-1): breaks immediately on qn=80 without probing lower tiers
        probed.clear()
        bili_unlim = BilibiliHttpClient(
            auth,
            WatchConfig(bilibili_preferred_qn=80, max_download_bytes=-1),
            http_client=client,
        )
        lowbr_u, video_u, _aud_u, est_u, _codec_u = await bili_unlim._fetch_playurl_with_meta(
            "BV1BUDGET0002", 10002, duration_s=300.0
        )
        assert probed == [80]
        assert lowbr_u == []
        assert video_u == ["https://upos-a.bilivideo.com/v_80.mp4"]
        assert est_u == 90_000_000


@pytest.mark.asyncio
async def test_playurl_all_durl_oversized_falls_through_to_compact_dash(
    tmp_path: Path,
) -> None:
    """When all probed durl tiers exceed budget, evaluate fnval=16 DASH and adopt compact 360P DASH."""
    probed_durl_qns: list[int] = []
    dash_qns: list[int] = []
    dash_mode = {"fit": True}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/x/web-interface/nav" in url:
            return _wbi_nav_response()
        if "/x/player/wbi/playurl" in url:
            fnval = int(request.url.params.get("fnval", "1"))
            qn = int(request.url.params.get("qn", "0"))
            if fnval == 1:
                probed_durl_qns.append(qn)
                size = 45_000_000 if qn == 32 else 32_000_000
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "durl": [
                                {
                                    "size": size,
                                    "url": f"https://upos-a.bilivideo.com/durl_{qn}.mp4",
                                }
                            ]
                        },
                    },
                )
            dash_qns.append(qn)
            if not dash_mode["fit"]:
                return httpx.Response(200, json={"code": -404, "data": {}})
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "dash": {
                            "duration": 600,
                            "video": [
                                {
                                    "id": 32,
                                    "codecs": "avc1.64001f",
                                    "bandwidth": 600_000,
                                    "baseUrl": "https://upos-a.bilivideo.com/dash_32.m4s",
                                },
                                {
                                    "id": 16,
                                    "codecs": "avc1.64001e",
                                    "bandwidth": 200_000,
                                    "baseUrl": "https://upos-a.bilivideo.com/dash_16.m4s",
                                },
                            ],
                            "audio": [
                                {
                                    "bandwidth": 64_000,
                                    "baseUrl": "https://upos-a.bilivideo.com/dash_a.m4s",
                                }
                            ],
                        }
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        cfg = WatchConfig(bilibili_preferred_qn=32, max_download_bytes=25_000_000)
        bili = BilibiliHttpClient(auth, cfg, http_client=client)

        lowbr, video_urls, dash_audio, est_bytes, codec = await bili._fetch_playurl_with_meta(
            "BV1DASHFALL1", 20001, duration_s=600.0
        )
        assert probed_durl_qns == [32, 16]
        assert dash_qns == [16]
        assert lowbr[0] == "https://upos-a.bilivideo.com/dash_16.m4s"
        assert video_urls == []
        assert dash_audio == ["https://upos-a.bilivideo.com/dash_a.m4s"]
        assert 0 < est_bytes <= 25_000_000
        assert codec == "avc"

        # When DASH fallback fails, preserve oversized durl fallback candidates & smallest estimate
        probed_durl_qns.clear()
        dash_qns.clear()
        dash_mode["fit"] = False
        lowbr2, video_urls2, dash_audio2, est_bytes2, codec2 = await bili._fetch_playurl_with_meta(
            "BV1DASHFALL2", 20002, duration_s=600.0
        )
        assert probed_durl_qns == [32, 16]
        assert dash_qns == [16]
        assert lowbr2 == []
        assert video_urls2 == [
            "https://upos-a.bilivideo.com/durl_32.mp4",
            "https://upos-a.bilivideo.com/durl_16.mp4",
        ]
        assert dash_audio2 == []
        assert est_bytes2 == 32_000_000
        assert codec2 == "avc"


@pytest.mark.asyncio
async def test_download_video_retries_lower_bitrate_candidate_on_media_too_large(
    tmp_path: Path,
) -> None:
    """MediaTooLargeError skips identical-path CDN mirrors and retries distinct lower-bitrate URLs."""
    small_payload = b"\x00\x00\x00\x18ftypmp42" + b"S" * 4096
    visited: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        visited.append(url)
        if "v_480p.mp4" in url:
            return httpx.Response(
                206,
                headers={"Content-Range": "bytes 0-2097151/60000000"},
                content=b"x" * 1024,
            )
        if "v_360p.mp4" in url:
            m = _RANGE_HDR_RE.match(request.headers.get("range", ""))
            if m is not None:
                return httpx.Response(
                    206,
                    headers={"Content-Range": f"bytes 0-{len(small_payload) - 1}/{len(small_payload)}"},
                    content=small_payload,
                )
            return httpx.Response(200, content=small_payload)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        media = VideoMedia(
            platform="bilibili",
            media_id="BV1RETRY0001",
            bvid="BV1RETRY0001",
            media_type="video",
            title="超限降级重试测试",
            video_urls=[
                "https://upos-a.bilivideo.com/v_480p.mp4",
                "https://upos-b.bilivideo.com/v_480p.mp4",
            ],
            lowbr_video_urls=[
                "https://upos-a.bilivideo.com/v_360p.mp4",
            ],
        )

        # prefer_lowbr=False tries 480p first -> 0-RTT Range rejects -> skips 480p mirror -> downloads 360p!
        out_ok = tmp_path / "fallback_360p.mp4"
        saved = await bili.download_video(
            media, out_ok, max_bytes=25_000_000, prefer_lowbr=False
        )
        assert saved == out_ok
        assert out_ok.read_bytes() == small_payload
        assert visited == [
            "https://upos-a.bilivideo.com/v_480p.mp4",
            "https://upos-a.bilivideo.com/v_360p.mp4",
        ]

        # When every distinct stream exceeds max_bytes, raises MediaTooLargeError cleanly
        visited.clear()
        media_all_big = VideoMedia(
            platform="bilibili",
            media_id="BV1RETRY0002",
            bvid="BV1RETRY0002",
            media_type="video",
            lowbr_video_urls=[
                "https://upos-a.bilivideo.com/v_480p.mp4",
                "https://upos-b.bilivideo.com/v_480p.mp4",
            ],
        )
        out_fail = tmp_path / "all_big.mp4"
        with pytest.raises(MediaTooLargeError, match="60000000"):
            await bili.download_video(media_all_big, out_fail, max_bytes=25_000_000)
        assert visited == ["https://upos-a.bilivideo.com/v_480p.mp4"]
        assert not out_fail.exists()


@pytest.mark.asyncio
async def test_rewatch_video_segment_preserves_unlimited_cap_and_40mb_floor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """rewatch_video_segment passes -1 when max_download_bytes <= 0 and max(cap, 40MB) for positive caps."""
    data_dir = tmp_path / "data_rewatch"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_mod = _load_main_with_stubs(monkeypatch, data_dir)

    class _DummyCtx:
        def get_all_providers(self) -> list[Any]:
            return []

        def get_all_stars(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(
        _DummyCtx(),
        {"extract": {"max_video_bytes_mb": -1}},
    )
    await plugin.initialize()
    try:
        recorded_max_bytes: list[int | None] = []
        fake_media = VideoMedia(
            platform="bilibili",
            media_id="BV1REWATCH01",
            bvid="BV1REWATCH01",
            media_type="video",
            title="回看无上限验证",
        )

        async def _fake_fetch(_target: Any, **_kw: Any) -> VideoMedia:
            return fake_media

        async def _fake_download(
            _media: VideoMedia, dest: Path, *, max_bytes: int | None = None, **_kw: Any
        ) -> Path:
            recorded_max_bytes.append(max_bytes)
            dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
            return dest

        async def _fake_inspect(
            _video_path: Path, _media: VideoMedia, **_kw: Any
        ) -> dict[str, Any]:
            return {"finding": "found", "evidence": "ok", "moments": []}

        assert plugin.bili_http_client is not None
        assert plugin.understand_engine is not None
        plugin.bili_http_client.fetch_media = _fake_fetch  # type: ignore[method-assign]
        plugin.bili_http_client.download_video = _fake_download  # type: ignore[method-assign]
        plugin.understand_engine.inspect_video_segment = _fake_inspect  # type: ignore[method-assign]

        # 1) Unlimited cap (-1) MUST stay -1 (not clamped to 40MB!)
        assert plugin.watch_config.max_download_bytes == -1
        await plugin.rewatch_video_segment(object(), "BV1REWATCH01", 0, 30, "确认画面")
        assert recorded_max_bytes[-1] == -1

        # 2) Positive cap below 40MB (e.g. 25MB) keeps the 40MB floor
        if getattr(plugin, "media_cache", None) is not None:
            plugin.media_cache.cleanup()
        plugin.watch_config.max_download_bytes = 25_000_000
        await plugin.rewatch_video_segment(object(), "BV1REWATCH01", 0, 30, "确认画面")
        assert recorded_max_bytes[-1] == 40_000_000

        # 3) Positive cap above 40MB (e.g. 55MB) is preserved
        if getattr(plugin, "media_cache", None) is not None:
            plugin.media_cache.cleanup()
        plugin.watch_config.max_download_bytes = 55_000_000
        await plugin.rewatch_video_segment(object(), "BV1REWATCH01", 0, 30, "确认画面")
        assert recorded_max_bytes[-1] == 55_000_000
    finally:
        await plugin.terminate()
