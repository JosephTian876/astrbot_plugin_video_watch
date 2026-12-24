"""Tests for Issue #30 (Bilibili Range concurrent download, qn preference, timeouts) & Issue #31 Web API parity."""

from __future__ import annotations

import hashlib
import re
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.base import MediaTooLargeError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import (
    BilibiliHttpClient,
    _pick_compact_dash_tracks_with_meta,
    get_bilibili_qn_order,
)
from video_watch.web.api import VideoWatchWebAPI, _validate_config_value

_RANGE_HDR_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _make_ready_auth(tmp_path: Path, client: httpx.AsyncClient) -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path, http_client=client)
    auth.buvid3 = "MOCK_B3"
    auth.buvid4 = "MOCK_B4"
    auth.buvid_fetched_at = 9_999_999_999.0
    auth._sessdata = "SECRET_SESSDATA_NEVER_SEND_TO_CDN"
    auth._bili_jct = "SECRET_BILI_JCT"
    return auth


def _make_pattern_bytes(size: int) -> bytes:
    """Deterministic non-repeating byte sequence so any chunk ordering/offset error is caught."""
    blocks: list[bytes] = []
    idx = 0
    remaining = size
    while remaining > 0:
        blk = hashlib.sha256(f"blk-{idx}".encode("ascii")).digest()
        take = min(len(blk), remaining)
        blocks.append(blk[:take])
        remaining -= take
        idx += 1
    return b"".join(blocks)


def _make_bili_media(urls: list[str]) -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id="BV1RNG000001",
        bvid="BV1RNG000001",
        media_type="video",
        title="测试并发下载",
        lowbr_video_urls=list(urls),
    )


# ---------------------------------------------------------------------------
# 1. WatchConfig extract fields: defaults, clamping, str coercion
# ---------------------------------------------------------------------------


def test_watch_config_extract_fields_defaults_clamping_and_string_coercion(
    tmp_path: Path,
) -> None:
    d = WatchConfig()
    assert d.http_timeout_s == 15.0
    assert d.download_timeout_s == 90.0
    assert d.download_concurrency == 4
    assert d.bilibili_preferred_qn == 32

    parsed = WatchConfig.from_plugin_config(
        {
            "extract": {
                "http_timeout_s": "25",
                "download_timeout_s": "180",
                "download_concurrency": "8",
                "bilibili_preferred_qn": "64",
            }
        }
    )
    assert parsed.http_timeout_s == 25.0
    assert parsed.download_timeout_s == 180.0
    assert parsed.download_concurrency == 8
    assert parsed.bilibili_preferred_qn == 64

    clamped_lo = WatchConfig.from_plugin_config(
        {
            "extract": {
                "http_timeout_s": 1,
                "download_timeout_s": 5,
                "download_concurrency": 0,
                "bilibili_preferred_qn": 48,
            }
        }
    )
    assert clamped_lo.http_timeout_s == 5.0
    assert clamped_lo.download_timeout_s == 15.0
    assert clamped_lo.download_concurrency == 1
    assert clamped_lo.bilibili_preferred_qn == 32

    clamped_hi = WatchConfig.from_plugin_config(
        {
            "extract": {
                "http_timeout_s": 999,
                "download_timeout_s": 9999,
                "download_concurrency": 99,
                "bilibili_preferred_qn": "80",
            }
        }
    )
    assert clamped_hi.http_timeout_s == 120.0
    assert clamped_hi.download_timeout_s == 600.0
    assert clamped_hi.download_concurrency == 12
    assert clamped_hi.bilibili_preferred_qn == 80

    # Invalid qn inputs fall back safely to 32
    for bad_qn in ("bad", True, False, None, 120):
        c_bad = WatchConfig.from_plugin_config({"extract": {"bilibili_preferred_qn": bad_qn}})
        assert c_bad.bilibili_preferred_qn == 32

    # main.build_watch_config wires all 4 extract keys identically
    from main import build_watch_config

    built = build_watch_config(
        {
            "extract": {
                "http_timeout_s": 22,
                "download_timeout_s": 150,
                "download_concurrency": 6,
                "bilibili_preferred_qn": "16",
            }
        },
        data_dir=tmp_path,
    )
    assert built.http_timeout_s == 22.0
    assert built.download_timeout_s == 150.0
    assert built.download_concurrency == 6
    assert built.bilibili_preferred_qn == 16


# ---------------------------------------------------------------------------
# 2. 206 multi-part concurrent Range download assembly + strict zero Cookie
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_range_multipart_concurrent_assembly_and_zero_cookie(
    tmp_path: Path,
) -> None:
    payload = _make_pattern_bytes(5_500_000)  # 5.5 MiB -> 2 MiB probe + 3 remaining concurrent parts
    total_len = len(payload)
    seen_requests: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, dict(request.headers)))
        rng = request.headers.get("range", "")
        m = _RANGE_HDR_RE.match(rng)
        assert m is not None, f"Expected Range header, got {rng!r}"
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else total_len - 1
        end = min(end, total_len - 1)
        chunk = payload[start : end + 1]
        return httpx.Response(
            206,
            headers={
                "Content-Range": f"bytes {start}-{end}/{total_len}",
                "Content-Length": str(len(chunk)),
            },
            content=chunk,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        cfg = WatchConfig(download_concurrency=4, max_download_bytes=25_000_000)
        bili = BilibiliHttpClient(auth, cfg, http_client=client)
        out_path = tmp_path / "assembled.mp4"
        media = _make_bili_media(["https://upos-sz-mirrorcos.bilivideo.com/multi.mp4"])

        saved = await bili.download_video(media, out_path)
        assert saved == out_path
        assert out_path.read_bytes() == payload

    # Zero HEAD, probe + concurrent parts, ZERO cookies leaked to CDN
    assert len(seen_requests) >= 3
    assert all(method == "GET" for method, _ in seen_requests)
    for _method, hdrs in seen_requests:
        assert "cookie" not in {k.lower() for k in hdrs}
        assert hdrs.get("referer") == "https://www.bilibili.com/"
    # All sibling part files cleaned up
    assert list(tmp_path.glob("*.p*")) == []


# ---------------------------------------------------------------------------
# 3. 200 single-request fallback, small 206 single packet, concurrency=1
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_range_http_200_single_request_fallback_and_small_206(
    tmp_path: Path,
) -> None:
    body_200 = _make_pattern_bytes(4096)
    hits_200: list[dict[str, str]] = []

    def handler_200(request: httpx.Request) -> httpx.Response:
        hits_200.append(dict(request.headers))
        return httpx.Response(200, content=body_200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_200)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out1 = tmp_path / "full200.mp4"
        await bili.download_video(_make_bili_media(["https://upos-sz.bilivideo.com/a.mp4"]), out1)
        assert len(hits_200) == 1
        assert out1.read_bytes() == body_200
        assert "cookie" not in {k.lower() for k in hits_200[0]}

    # Small video (<= 2 MiB) returning 206 completes in 1 request
    body_small = _make_pattern_bytes(65_536)
    hits_small: list[str] = []

    def handler_small_206(request: httpx.Request) -> httpx.Response:
        hits_small.append(request.headers.get("range", ""))
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes 0-{len(body_small) - 1}/{len(body_small)}"},
            content=body_small,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_small_206)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out2 = tmp_path / "small206.mp4"
        await bili.download_video(_make_bili_media(["https://upos-sz.bilivideo.com/s.mp4"]), out2)
        assert len(hits_small) == 1
        assert out2.read_bytes() == body_small

    # download_concurrency == 1 uses plain single-connection GET (no Range header)
    hits_single: list[dict[str, str]] = []

    def handler_single(request: httpx.Request) -> httpx.Response:
        hits_single.append(dict(request.headers))
        return httpx.Response(200, content=body_200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_single)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=1), http_client=client)
        out3 = tmp_path / "single.mp4"
        await bili.download_video(_make_bili_media(["https://upos-sz.bilivideo.com/c1.mp4"]), out3)
        assert len(hits_single) == 1
        assert "range" not in {k.lower() for k in hits_single[0]}
        assert out3.read_bytes() == body_200


# ---------------------------------------------------------------------------
# 4. Content-Range total > max_bytes raises MediaTooLargeError immediately
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_range_content_range_exceeds_max_bytes_raises_immediately(
    tmp_path: Path,
) -> None:
    visited: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        return httpx.Response(
            206,
            headers={"Content-Range": "bytes 0-2097151/50000000"},
            content=b"x" * 2048,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out = tmp_path / "huge.mp4"
        with pytest.raises(MediaTooLargeError, match="50000000"):
            await bili.download_video(
                _make_bili_media(
                    [
                        "https://upos-sz-a.bilivideo.com/huge.mp4",
                        "https://upos-sz-b.bilivideo.com/huge.mp4",
                    ]
                ),
                out,
                max_bytes=10_000_000,
            )

    # Stopped on CDN A probe without downloading remaining parts or retrying CDN B
    assert visited == ["https://upos-sz-a.bilivideo.com/huge.mp4"]
    assert not out.exists()


# ---------------------------------------------------------------------------
# 5. Part 1x retry, backup CDN switch, and 416 single-connection degradation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_range_part_retry_backup_cdn_switch_and_416_fallback(
    tmp_path: Path,
) -> None:
    payload = _make_pattern_bytes(4_000_000)  # 2 MiB probe + 2 MiB part
    total_len = len(payload)

    # 5A: Part 1 fails ONCE with HTTP 503, then succeeds on its 1x retry
    part_failures = {"count": 0}

    def handler_retry(request: httpx.Request) -> httpx.Response:
        m = _RANGE_HDR_RE.match(request.headers.get("range", ""))
        assert m is not None
        start, end = int(m.group(1)), min(int(m.group(2)), total_len - 1)
        if start > 0 and part_failures["count"] == 0:
            part_failures["count"] += 1
            return httpx.Response(503)
        chunk = payload[start : end + 1]
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{end}/{total_len}"},
            content=chunk,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_retry)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out_a = tmp_path / "retry_ok.mp4"
        await bili.download_video(_make_bili_media(["https://upos-a.bilivideo.com/r.mp4"]), out_a)
        assert part_failures["count"] == 1
        assert out_a.read_bytes() == payload

    # 5B: CDN A consistently fails part 1 -> cleans up & switches to backup CDN B
    cdn_hits: list[str] = []

    def handler_backup(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        cdn_hits.append(url)
        m = _RANGE_HDR_RE.match(request.headers.get("range", ""))
        assert m is not None
        start, end = int(m.group(1)), min(int(m.group(2)), total_len - 1)
        if "upos-bad" in url and start > 0:
            return httpx.Response(500)
        chunk = payload[start : end + 1]
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{end}/{total_len}"},
            content=chunk,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_backup)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out_b = tmp_path / "backup_ok.mp4"
        await bili.download_video(
            _make_bili_media(
                [
                    "https://upos-bad.bilivideo.com/v.mp4",
                    "https://upos-good.bilivideo.com/v.mp4",
                ]
            ),
            out_b,
        )
        assert out_b.read_bytes() == payload
        assert any("upos-bad" in u for u in cdn_hits)
        assert any("upos-good" in u for u in cdn_hits)
        assert list(tmp_path.glob("*.p*")) == []

    # 5C: CDN returns 416 on probe Range -> degrades to plain single-connection GET
    small_body = _make_pattern_bytes(4096)
    seen_416: list[str] = []

    def handler_416(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range", "")
        seen_416.append(rng)
        if rng:
            return httpx.Response(416)
        return httpx.Response(200, content=small_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_416)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=4), http_client=client)
        out_c = tmp_path / "fallback416.mp4"
        await bili.download_video(_make_bili_media(["https://upos-416.bilivideo.com/f.mp4"]), out_c)
        assert len(seen_416) == 2 and seen_416[0].startswith("bytes=0-") and seen_416[1] == ""
        assert out_c.read_bytes() == small_body


# ---------------------------------------------------------------------------
# 6. timeout_s override propagation & CDN connection pool limits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_download_timeout_s_override_and_cdn_pool_limits(tmp_path: Path) -> None:
    seen_timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(200, content=b"x" * 2048)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        bili = BilibiliHttpClient(auth, WatchConfig(download_concurrency=6), http_client=client)
        out = tmp_path / "to.mp4"
        await bili.download_video(
            _make_bili_media(["https://upos-sz.bilivideo.com/to.mp4"]),
            out,
            timeout_s=12.5,
        )
        assert seen_timeouts and seen_timeouts[0]["read"] == 12.5

    # Owned CDN client scales pool limits with download_concurrency
    auth2 = BilibiliAuthManager(tmp_path)
    bili2 = BilibiliHttpClient(auth2, WatchConfig(download_concurrency=12))
    try:
        cdn_client = bili2._get_cdn_client()
        pool = getattr(cdn_client._transport, "_pool", None)
        if pool is not None:
            assert getattr(pool, "_max_connections", 0) >= 24
            assert getattr(pool, "_max_keepalive_connections", 0) >= 12
    finally:
        await bili2.close()


# ---------------------------------------------------------------------------
# 7. bilibili_preferred_qn order (16 / 32 / 64 / 80) in durl & DASH
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_preferred_qn_all_four_tiers_durl_and_dash(tmp_path: Path) -> None:
    assert get_bilibili_qn_order(16) == (16, 32, 64)
    assert get_bilibili_qn_order(32) == (32, 16, 64)
    assert get_bilibili_qn_order(64) == (64, 32, 16)
    assert get_bilibili_qn_order(80) == (80, 64, 32, 16)
    assert get_bilibili_qn_order("invalid") == (32, 16, 64)

    # Verify _fetch_playurl_with_meta requests exact qn sequence for all 4 tiers (durl + DASH)
    for pref_qn, expected_seq in (
        (16, [16, 32, 64]),
        (32, [32, 16, 64]),
        (64, [64, 32, 16]),
        (80, [80, 64, 32, 16]),
    ):
        requested_durl_qns: list[int] = []
        requested_dash_qns: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "/x/web-interface/nav" in url:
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
            if "/x/player/wbi/playurl" in url:
                fnval = int(request.url.params.get("fnval", "1"))
                qn = int(request.url.params.get("qn", "0"))
                if fnval == 1:
                    requested_durl_qns.append(qn)
                    return httpx.Response(200, json={"code": -404, "data": {}})
                requested_dash_qns.append(qn)
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "dash": {
                                "duration": 60,
                                "video": [
                                    {"id": 16, "codecs": "avc1.64001e", "bandwidth": 300_000, "baseUrl": "https://upos.bilivideo.com/v16.m4s"},
                                    {"id": 32, "codecs": "avc1.64001f", "bandwidth": 600_000, "baseUrl": "https://upos.bilivideo.com/v32.m4s"},
                                    {"id": 64, "codecs": "avc1.640028", "bandwidth": 1_200_000, "baseUrl": "https://upos.bilivideo.com/v64.m4s"},
                                    {"id": 80, "codecs": "avc1.640032", "bandwidth": 2_400_000, "baseUrl": "https://upos.bilivideo.com/v80.m4s"},
                                    {"id": 80, "codecs": "hev1.1.6.L120", "bandwidth": 900_000, "baseUrl": "https://upos.bilivideo.com/v80_hevc.m4s"},
                                ],
                                "audio": [
                                    {"bandwidth": 64_000, "baseUrl": "https://upos.bilivideo.com/a.m4s"},
                                ],
                            }
                        },
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            auth = _make_ready_auth(tmp_path, client)
            bili = BilibiliHttpClient(
                auth, WatchConfig(bilibili_preferred_qn=pref_qn), http_client=client
            )
            lowbr, _vid, _aud, _est, codec = await bili._fetch_playurl_with_meta(
                "BV1QN0000001", 12345, duration_s=60.0
            )
            assert requested_durl_qns == expected_seq
            assert requested_dash_qns == [pref_qn]
            assert codec == "avc"
            if pref_qn in (16, 64, 80):
                assert lowbr[0] == f"https://upos.bilivideo.com/v{pref_qn}.m4s"
            else:
                # qn=32 preserves exact compact legacy behavior (smallest AVC <= 480P)
                assert lowbr[0] in (
                    "https://upos.bilivideo.com/v16.m4s",
                    "https://upos.bilivideo.com/v32.m4s",
                )

    # Direct _pick_compact_dash_tracks_with_meta keeps AVC strictly ahead of HEVC even for qn=80
    dash = {
        "video": [
            {"id": 80, "codecs": "hev1.1.6.L120", "bandwidth": 800_000, "baseUrl": "https://upos.bilivideo.com/hevc80.m4s"},
            {"id": 64, "codecs": "avc1.640028", "bandwidth": 1_000_000, "baseUrl": "https://upos.bilivideo.com/avc64.m4s"},
        ],
        "audio": [],
    }
    v_urls, _, _, chosen_codec = _pick_compact_dash_tracks_with_meta(dash, preferred_qn=80)
    assert chosen_codec == "avc"
    assert v_urls[0] == "https://upos.bilivideo.com/avc64.m4s"


# ---------------------------------------------------------------------------
# 8. Web API: 43 routes, 5 new config keys, target auth badges, QR push fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_api_issue_30_31_config_validation_targets_and_qr_push_auth_fallback(
    tmp_path: Path,
) -> None:
    # Direct validator checks including string "32"/"64" coercion from HTML <select>
    assert _validate_config_value("extract", "download_timeout_s", "120", {"type": "int"}) == 120
    assert _validate_config_value("extract", "http_timeout_s", 20, {"type": "int"}) == 20
    assert _validate_config_value("extract", "download_concurrency", "6", {"type": "int"}) == 6
    assert _validate_config_value("extract", "bilibili_preferred_qn", "64", {"type": "int", "options": [16, 32, 64, 80]}) == 64
    assert _validate_config_value("comment_interact", "watch_video_timeout_s", "90", {"type": "int"}) == 90

    for sec, key, bad_val in (
        ("extract", "download_timeout_s", 10),
        ("extract", "download_timeout_s", 601),
        ("extract", "http_timeout_s", 4),
        ("extract", "http_timeout_s", 121),
        ("extract", "download_concurrency", 0),
        ("extract", "download_concurrency", 13),
        ("extract", "bilibili_preferred_qn", 48),
        ("comment_interact", "watch_video_timeout_s", 14),
        ("comment_interact", "watch_video_timeout_s", 301),
    ):
        with pytest.raises(ValueError):
            _validate_config_value(sec, key, bad_val, {"type": "int"})

    class _Req:
        def __init__(self, body: dict[str, Any] | None = None) -> None:
            self.username = "admin"
            self.query: dict[str, str] = {}
            self._body = dict(body or {})

        async def json(self, default: Any = None) -> Any:
            return self._body if self._body is not None else default

    resolve_calls: list[bool] = []
    auth_mode = {"authorized": ["aiocqhttp:FriendMessage:10001"], "all": ["aiocqhttp:FriendMessage:20002"]}

    class _FakeBridge:
        def list_companion_targets_rich(self) -> list[dict[str, Any]]:
            return [
                {
                    "id": "10001",
                    "umo": "aiocqhttp:FriendMessage:10001",
                    "platform": "aiocqhttp",
                    "label": "核心主人",
                    "proactive_authorized": True,
                    "is_core": True,
                },
                {
                    "id": "20002",
                    "umo": "aiocqhttp:FriendMessage:20002",
                    "platform": "aiocqhttp",
                    "label": "陌生人",
                    "note": "未授权主动联系",
                    "proactive_authorized": False,
                    "is_core": False,
                },
                {
                    # Legacy stub without proactive_authorized / is_core
                    "id": "30003",
                    "umo": "aiocqhttp:FriendMessage:30003",
                    "platform": "aiocqhttp",
                    "label": "旧桩目标",
                },
            ]

        def resolve_qq_target_umos(
            self, explicit_umos: Any = None, *, require_proactive_auth: bool = True
        ) -> list[str]:
            resolve_calls.append(require_proactive_auth)
            return list(auth_mode["authorized"] if require_proactive_auth else auth_mode["all"])

    class _Plugin:
        PLUGIN_VERSION = "1.4.0"

        def __init__(self) -> None:
            self.context = types.SimpleNamespace(get_all_providers=lambda: [])
            self.config: dict[str, Any] = {}
            self.bridge = _FakeBridge()

        async def apply_config_update(self) -> None:
            return None

    req_holder: dict[str, Any] = {"req": _Req()}
    api = VideoWatchWebAPI(_Plugin(), request_getter=lambda: req_holder["req"])

    # 43 upstream routes (42 + GET /token-usage) + 1 operator-only room-access route
    assert len(api.route_specs()) == 44

    # api_friends surfaces proactive_authorized & is_core cleanly
    r_friends = await api.api_friends()
    assert r_friends["status"] == "ok"
    targets = r_friends["data"]["companion_targets"]
    assert len(targets) == 3
    assert targets[0]["proactive_authorized"] is True and targets[0]["is_core"] is True
    assert targets[1]["proactive_authorized"] is False and targets[1]["is_core"] is False
    assert targets[2]["proactive_authorized"] is True and targets[2]["is_core"] is False

    # _resolve_owner_qq_umo prefers require_proactive_auth=True, falls back to False only if empty
    assert api._resolve_owner_qq_umo() == "aiocqhttp:FriendMessage:10001"
    assert resolve_calls == [True]

    resolve_calls.clear()
    auth_mode["authorized"] = []
    assert api._resolve_owner_qq_umo() == "aiocqhttp:FriendMessage:20002"
    assert resolve_calls == [True, False]

    # Legacy 0-arg mock bridge.resolve_qq_target_umos() still works without TypeError
    api.plugin.bridge = types.SimpleNamespace(
        resolve_qq_target_umos=lambda: ["aiocqhttp:FriendMessage:99999"]
    )
    assert api._resolve_owner_qq_umo() == "aiocqhttp:FriendMessage:99999"

    # POST /config roundtrip for all 5 new Issue #30 keys (including string "64" -> int 64)
    req_holder["req"] = _Req(
        body={
            "extract": {
                "download_timeout_s": 120,
                "http_timeout_s": 20,
                "download_concurrency": 6,
                "bilibili_preferred_qn": "64",
            },
            "comment_interact": {
                "watch_video_timeout_s": 90,
            },
        }
    )
    r_save = await api.api_save_config()
    assert r_save["status"] == "ok"
    saved = r_save["data"]["config"]
    assert saved["extract"]["download_timeout_s"] == 120
    assert saved["extract"]["http_timeout_s"] == 20
    assert saved["extract"]["download_concurrency"] == 6
    assert saved["extract"]["bilibili_preferred_qn"] == 64
    assert saved["comment_interact"]["watch_video_timeout_s"] == 90
