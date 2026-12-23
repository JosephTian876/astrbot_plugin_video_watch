"""Unit tests for PR #7: native_video_target_mb caps, Bilibili DASH audio-only fallback, and LocalMediaCache rewatch."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.test_web_api import _FakeAstrBotContext, _FakeReq, _FakeSaveableDict
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
    build_reactive_override_block,
)
from video_watch.media import (
    DEFAULT_MEDIA_CACHE_MAX_BYTES,
    DEFAULT_MEDIA_CACHE_TTL_SECONDS,
    LocalMediaCache,
    VideoUnderstandingEngine,
)
from video_watch.models import (
    DEFAULT_MAX_DOWNLOAD_MB,
    DEFAULT_NATIVE_VIDEO_TARGET_MB,
    MAX_NATIVE_VIDEO_TARGET_MB,
    MIN_NATIVE_VIDEO_TARGET_MB,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    WatchConfig,
    clamp_native_video_target_mb,
    native_video_target_mb_to_bytes,
)
from video_watch.providers.base import MediaDownloadError, MediaTooLargeError
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI


def _make_bili_media(
    bvid: str = "BV1audio7test1",
    *,
    title: str = "古典钢琴独奏音乐会 20 分钟完整版",
    duration_ms: int = 1_200_000,
    lowbr_video_urls: list[str] | None = None,
    dash_audio_urls: list[str] | None = None,
    cover_url: str = "",
    subtitles: list[str] | None = None,
    danmaku: list[str] | None = None,
    cid: int = 998877,
) -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        aid=123456,
        cid=cid,
        media_type="video",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        title=title,
        desc="完整现场录音",
        author=VideoAuthor(uid="42", nickname="钢琴家UP"),
        duration_ms=duration_ms,
        cover_url=cover_url,
        lowbr_video_urls=list(
            lowbr_video_urls
            if lowbr_video_urls is not None
            else ["https://upos-sz.bilivideo.com/huge_360p.mp4"]
        ),
        dash_audio_urls=list(dash_audio_urls or ()),
        subtitles=list(subtitles or ()),
        danmaku=list(danmaku or ()),
        tname="音乐",
    )


# ===========================================================================
# 1. native_video_target_mb & Transparent Download vs Model Payload Caps
# ===========================================================================


def test_schema_and_dashboard_clarify_three_tier_media_caps() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    schema = json.loads((repo_root / "_conf_schema.json").read_text(encoding="utf-8"))

    ext_cap = schema["extract"]["items"]["max_video_bytes_mb"]
    assert ext_cap["type"] == "int"
    assert ext_cap["default"] == 50
    assert "不会把整个文件直接发给大模型" in ext_cap["hint"]
    assert "-1" in ext_cap["hint"]

    und_target = schema["understanding"]["items"]["native_video_target_mb"]
    assert und_target["type"] == "float"
    assert und_target["default"] == 9.5
    assert "2.0" in und_target["hint"] and "14.0" in und_target["hint"]

    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    css = (repo_root / "views" / "dashboard" / "styles.css").read_text(encoding="utf-8")
    assert 'data-cfg="understanding.native_video_target_mb"' in html
    assert 'data-type="float"' in html
    assert "送模原生视频目标体积" in html
    assert "本地下载上限" in html
    assert "QQ 分享上限" in html
    assert "不会把整个文件直接发给大模型" in html
    assert "native_video_target_mb" in js
    assert "audio_cover_stt" in js and "audio_cover" in js
    assert ".media-cap-guide-item {\n  background: var(--surface);\n  border-color: var(--line);\n  border-radius: var(--r-xs);" in css


def test_native_video_target_mb_parsing_clamping_and_backward_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)

    assert DEFAULT_MAX_DOWNLOAD_MB == 50
    assert DEFAULT_NATIVE_VIDEO_TARGET_MB == 9.5
    assert MIN_NATIVE_VIDEO_TARGET_MB == 2.0
    assert MAX_NATIVE_VIDEO_TARGET_MB == 14.0

    # Clamping edge cases
    assert clamp_native_video_target_mb(None) == 9.5
    assert clamp_native_video_target_mb(True) == 9.5
    assert clamp_native_video_target_mb("bad") == 9.5
    assert clamp_native_video_target_mb(float("nan")) == 9.5
    assert clamp_native_video_target_mb(float("inf")) == 9.5
    assert clamp_native_video_target_mb(0.2) == 2.0
    assert clamp_native_video_target_mb(-3) == 2.0
    assert clamp_native_video_target_mb(2.0) == 2.0
    assert clamp_native_video_target_mb("11.25") == 11.25
    assert clamp_native_video_target_mb(14.0) == 14.0
    assert clamp_native_video_target_mb(99.9) == 14.0

    assert native_video_target_mb_to_bytes(9.5) == 9_500_000
    assert native_video_target_mb_to_bytes(1.0) == 2_000_000
    assert native_video_target_mb_to_bytes(20.0) == 14_000_000
    assert native_video_target_mb_to_bytes(12.3) == 12_300_000

    # Backward compatibility: legacy config omitting native_video_target_mb & keeping max_video_bytes_mb=25
    legacy_cfg = {
        "extract": {"max_video_bytes_mb": 25},
        "understanding": {"try_native_video": True},
    }
    w_legacy_direct = WatchConfig.from_mapping(legacy_cfg)
    assert w_legacy_direct.max_download_bytes == 25_000_000
    assert w_legacy_direct.native_video_target_bytes == 9_500_000
    assert w_legacy_direct.native_video_target_mb == 9.5

    w_legacy_main = plugin_main.build_watch_config(legacy_cfg, data_dir=tmp_path)
    assert w_legacy_main.max_download_bytes == 25_000_000
    assert w_legacy_main.native_video_target_bytes == 9_500_000

    # Fresh empty config uses new upstream defaults (50 MB download / 9.5 MB native target)
    w_fresh = plugin_main.build_watch_config({}, data_dir=tmp_path)
    assert w_fresh.max_download_bytes == 50_000_000
    assert w_fresh.native_video_target_bytes == 9_500_000

    # Explicit native_video_target_mb wires cleanly + clamps
    w_custom = WatchConfig.from_mapping(
        {"understanding": {"native_video_target_mb": 12.5}}
    )
    assert w_custom.native_video_target_bytes == 12_500_000
    assert w_custom.native_video_target_mb == 12.5

    w_clamped = plugin_main.build_watch_config(
        {"understanding": {"native_video_target_mb": 25.0}}, data_dir=tmp_path
    )
    assert w_clamped.native_video_target_bytes == 14_000_000

    # Direct native_video_target_bytes in WatchConfig stays untouched for internal callers/tests
    w_raw = WatchConfig(native_video_target_bytes=1_048_576)
    assert w_raw.native_video_target_bytes == 1_048_576


@pytest.mark.asyncio
async def test_web_api_native_video_target_mb_roundtrip_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WatchStore(tmp_path / "api_caps.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        # Legacy config missing native_video_target_mb
        cfg = _FakeSaveableDict({"extract": {"max_video_bytes_mb": 35}, "understanding": {}})
        applied_targets: list[int] = []

        class _StubPlugin:
            def __init__(self) -> None:
                self.context = ctx
                self.config = cfg
                self.store = store
                self.watch_config = WatchConfig.from_mapping(cfg)
                self.reactive_config = ReactiveConfig()
                self.proactive_config = types.SimpleNamespace(
                    auto_browse_enabled=False,
                    qq_share_mode="message_only",
                    bilibili_qq_share_mode="smart_video_miniapp_link",
                    enable_qq_miniapp_card=True,
                    douyin_share_mode="off",
                    bili_zone_names=[],
                    enable_bili_rcmd=True,
                    enable_frequent_up_follow=True,
                    explore_rate=0.2,
                    share_min_score=7.0,
                    enable_watch_heartbeat=False,
                )
                self.bridge = None
                self.role_gate = None
                self.proactive = None
                self.reactive = None
                self.bili_auth = None
                self.bili_http_client = None
                self.shared_browser = None
                self.dm_client = None
                self.understand_engine = None
                self.comment_interactor = None
                self.douyin_comment_interactor = None
                self.bili_risk_hub = None
                self.usage_recorder = None

            async def apply_config_update(self) -> None:
                self.watch_config = WatchConfig.from_mapping(self.config)
                applied_targets.append(self.watch_config.native_video_target_bytes)

        plugin = _StubPlugin()
        req_holder: dict[str, Any] = {"req": _FakeReq(username="admin")}
        api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        # GET /config fills schema default 9.5 while preserving user's max_video_bytes_mb=35
        res_get = await api.api_get_config()
        assert res_get["status"] == "ok"
        assert res_get["data"]["understanding"]["native_video_target_mb"] == 9.5
        assert res_get["data"]["extract"]["max_video_bytes_mb"] == 35

        # POST /config valid value -> persists & hot-applies
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"understanding": {"native_video_target_mb": 11.5}},
        )
        res_ok = await api.api_save_config()
        assert res_ok["status"] == "ok"
        assert cfg["understanding"]["native_video_target_mb"] == 11.5
        assert applied_targets[-1] == 11_500_000

        req_holder["req"] = _FakeReq(username="admin")
        res_status = await api.api_status()
        assert res_status["status"] == "ok"
        assert res_status["data"]["model"]["native_video_target_mb"] == 11.5

        # POST /config out-of-range / invalid values -> rejected cleanly without mutating stored value
        for bad_val in (1.5, 14.5, -1, True, "not-a-number"):
            req_holder["req"] = _FakeReq(
                username="admin",
                body={"understanding": {"native_video_target_mb": bad_val}},
            )
            with pytest.raises(ValueError):
                await api.api_save_config()
        assert cfg["understanding"]["native_video_target_mb"] == 11.5
    finally:
        await store.close()


# ===========================================================================
# 2. Long-Video DASH Audio-Only Fallback
# ===========================================================================


@pytest.mark.asyncio
async def test_bilibili_download_audio_only_fetches_smallest_dash_and_enforces_cap(
    tmp_path: Path,
) -> None:
    audio_small_url = "https://upos-sz.bilivideo.com/audio_64k.m4s"
    audio_large_url = "https://upos-sz.bilivideo.com/audio_192k.m4s"
    small_payload = b"M4A_AUDIO_HEADER_" + b"\x11" * 4096
    seen_urls: list[str] = []
    seen_cookies: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "wbi_img": {
                            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
                            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
                        },
                    },
                },
            )
        if "playurl" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "dash": {
                            "duration": 1200,
                            "audio": [
                                {"id": 30280, "bandwidth": 192000, "baseUrl": audio_large_url},
                                {"id": 30216, "bandwidth": 64000, "baseUrl": audio_small_url},
                            ],
                        }
                    },
                },
            )
        seen_cookies.append(request.headers.get("cookie", ""))
        if url == audio_small_url:
            return httpx.Response(200, content=small_payload)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client = httpx.AsyncClient(transport=transport)
    try:
        cfg = WatchConfig(max_download_bytes=100_000, download_concurrency=2)
        auth = BilibiliAuthManager(tmp_path / "bili_auth", config=cfg, http_client=client)
        auth.buvid3 = "MOCK_B3"
        auth.buvid4 = "MOCK_B4"
        auth.buvid_fetched_at = 9_999_999_999.0
        auth._sessdata = "SECRET_SESSDATA_NEVER_SEND_TO_CDN"
        auth._bili_jct = "SECRET_BILI_JCT"
        bili = BilibiliHttpClient(auth, cfg, http_client=client)
        bili._cdn_client = client

        media = _make_bili_media(dash_audio_urls=[])
        out = await bili.download_audio_only(
            media, tmp_path / "track.m4a", max_bytes=20_000
        )
        assert out.is_file()
        assert out.read_bytes() == small_payload
        # Must pick smallest 64k audio track first and never leak cookies to CDN
        assert audio_small_url in seen_urls
        assert audio_large_url not in seen_urls
        assert all(c == "" for c in seen_cookies)
        assert media.dash_audio_urls[0] == audio_small_url

        # Cap enforcement: if audio exceeds max_bytes -> MediaTooLargeError
        with pytest.raises(MediaTooLargeError):
            await bili.download_audio_only(media, tmp_path / "too_big.m4a", max_bytes=2048)

        # Missing DASH audio tracks -> MediaDownloadError
        no_audio_media = _make_bili_media(bvid="", cid=0, dash_audio_urls=[])
        with pytest.raises(MediaDownloadError):
            await bili.download_audio_only(no_audio_media, tmp_path / "none.m4a")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_understand_engine_audio_only_fallback_native_stt_and_tier35_graceful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_bili_media(
        subtitles=["[00:05] 欢迎来到肖邦夜曲音乐会现场"],
        danmaku=["太好听了", "钢琴音色绝了"],
    )

    class _OversizedVideoAudioOkTransport:
        def __init__(self, audio_ok: bool = True) -> None:
            self.audio_ok = audio_ok
            self.video_calls = 0
            self.audio_calls = 0

        async def download_video(self, _m: VideoMedia, _dst: Path, **_kw: Any) -> Path:
            self.video_calls += 1
            raise MediaTooLargeError("360p stream 80MB exceeds cap 50MB")

        async def download_audio_only(self, _m: VideoMedia, dst: Path, **_kw: Any) -> Path:
            self.audio_calls += 1
            if not self.audio_ok:
                raise MediaTooLargeError("even audio track exceeds tiny cap")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"FAKE_DASH_M4A_AUDIO" * 100)
            return dst

    class _FakeAudioVlmProvider:
        def __init__(self, pid: str = "gem_audio", modalities: list[str] | None = None) -> None:
            self._meta = types.SimpleNamespace(id=pid, model="gemini-3-flash", type="openai_chat_completion")
            self.modalities = modalities or ["text", "image", "audio"]

        def meta(self) -> Any:
            return self._meta

    class _FakeCtx:
        def __init__(self, provs: list[Any], stt_text: str = "") -> None:
            self._provs = provs
            self.llm_calls: list[dict[str, Any]] = []
            self._stt_text = stt_text

        def get_all_providers(self) -> list[Any]:
            return list(self._provs)

        def get_provider_by_id(self, pid: str) -> Any | None:
            for p in self._provs:
                if p.meta().id == pid:
                    return p
            return None

        def get_using_provider(self) -> Any | None:
            return self._provs[0] if self._provs else None

        def get_using_stt_provider(self) -> Any | None:
            if not self._stt_text:
                return None

            class _Stt:
                def meta(self) -> Any:
                    return types.SimpleNamespace(id="fake_stt", model="whisper-1")

                async def get_text(self, _path: str) -> str:
                    return self._text

            stt = _Stt()
            stt._text = self._stt_text  # type: ignore[attr-defined]
            return stt

        async def llm_generate(self, **kwargs: Any) -> Any:
            self.llm_calls.append(kwargs)
            payload = {
                "summary": "一场 20 分钟的肖邦夜曲钢琴独奏音乐会，演奏细腻克制。",
                "impression": "听完特别治愈。",
                "timeline": [{"at": 15, "text": "夜曲 Op.9 No.2 主旋律响起"}],
                "audio_status": "music_only",
                "visual_highlights": ["[封面] 音乐厅黑色三角钢琴"],
                "spoken_points": ["主持人简短介绍曲目背景"],
                "mood_and_bgm": "安静抒情的独奏钢琴",
                "notable_comments": [],
                "tags": ["钢琴", "古典音乐"],
            }
            return types.SimpleNamespace(completion_text=json.dumps(payload, ensure_ascii=False))

    # Avoid invoking real ffmpeg during fake-byte audio test
    async def _no_transcode(*_a: Any, **_kw: Any) -> Path | None:
        return None

    monkeypatch.setattr("video_watch.media.understand.extract_audio_track", _no_transcode)

    # Case A: Native audio + cover fallback succeeds
    ctx_a = _FakeCtx([_FakeAudioVlmProvider("gem_audio")])
    transport_a = _OversizedVideoAudioOkTransport(audio_ok=True)
    engine_a = VideoUnderstandingEngine(
        ctx_a,
        WatchConfig(provider_id="gem_audio", temp_dir=str(tmp_path / "tmp_a")),
    )
    digest_a = await engine_a.understand(media, transport=transport_a)
    assert transport_a.video_calls == 1
    assert transport_a.audio_calls == 1
    assert digest_a.mode_used == "audio_cover_fallback"
    assert digest_a.confidence == "medium"
    assert digest_a.audio_status == "music_only"
    assert digest_a.cacheable is True
    assert any("纯音轨" in h or "降级说明" in h for h in digest_a.visual_highlights)
    assert ctx_a.llm_calls and ctx_a.llm_calls[0].get("audio_urls")

    # Case B: Vision model has NO native audio -> falls back to STT + cover VLM
    ctx_b = _FakeCtx(
        [_FakeAudioVlmProvider("img_only", modalities=["text", "image"])],
        stt_text="大家好，今天给大家弹一首肖邦降E大调夜曲。",
    )
    transport_b = _OversizedVideoAudioOkTransport(audio_ok=True)
    engine_b = VideoUnderstandingEngine(
        ctx_b,
        WatchConfig(
            provider_id="img_only",
            enable_native_audio=False,
            use_stt_fallback=True,
            temp_dir=str(tmp_path / "tmp_b"),
        ),
    )
    digest_b = await engine_b.understand(media, transport=transport_b)
    assert digest_b.mode_used == "audio_cover_stt_fallback"
    assert digest_b.confidence == "medium"
    assert digest_b.stt_status == "success"
    assert digest_b.audio_status == "inaudible"
    assert any("纯音轨" in h or "降级说明" in h for h in digest_b.visual_highlights)
    assert "肖邦降E大调夜曲" in ctx_b.llm_calls[0]["prompt"]

    # Case C: Even audio-only fails with MediaTooLargeError -> cleanly falls back to Tier-3.5
    ctx_c = _FakeCtx([_FakeAudioVlmProvider("gem_audio")])
    transport_c = _OversizedVideoAudioOkTransport(audio_ok=False)
    engine_c = VideoUnderstandingEngine(
        ctx_c,
        WatchConfig(provider_id="gem_audio", temp_dir=str(tmp_path / "tmp_c")),
    )
    digest_c = await engine_c.understand(media, transport=transport_c)
    assert transport_c.video_calls == 1
    assert transport_c.audio_calls == 1
    assert digest_c.mode_used == "subtitles_danmaku_fallback"
    assert digest_c.audio_status == "inaudible"


@pytest.mark.asyncio
async def test_reactive_service_audio_only_fallback_and_override_block(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "reactive_audio.sqlite3")
    await store.initialize()
    try:
        media = _make_bili_media(subtitles=["[00:10] 测试字幕"])
        audio_calls = 0

        class _StubBili:
            async def download_video(self, _m: VideoMedia, _dst: Path, **_kw: Any) -> Path:
                raise MediaTooLargeError("video > cap")

            async def download_audio_only(self, _m: VideoMedia, dst: Path, **_kw: Any) -> Path:
                nonlocal audio_calls
                audio_calls += 1
                dst.write_bytes(b"M4A_DATA" * 64)
                return dst

        received_audio_paths: list[Path | None] = []

        class _StubEngine:
            async def understand(
                self,
                m: VideoMedia,
                *,
                local_audio_path: Path | None = None,
                fallback_reason: str = "",
                **_kw: Any,
            ) -> VideoDigest:
                received_audio_paths.append(local_audio_path)
                assert local_audio_path is not None and local_audio_path.is_file()
                assert "纯音轨" in fallback_reason
                return VideoDigest(
                    platform="bilibili",
                    media_id=m.media_id,
                    media_key=m.media_key,
                    title_or_desc=m.title,
                    summary="纯音轨理解摘要",
                    visual_highlights=["[降级说明] 完整视频超出本地下载体积上限，已自动切换为纯音轨 + 封面理解模式"],
                    confidence="medium",
                    mode_used="audio_cover_fallback",
                    audio_status="speech",
                )

        svc = VideoWatchService(
            context=None,
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_StubBili(),  # type: ignore[arg-type]
            understand_engine=_StubEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(max_download_bytes=50_000_000, temp_dir=str(tmp_path / "wtmp")),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        res = await svc.watch_media(media, collect_thumbs=False)
        assert audio_calls == 1
        assert len(received_audio_paths) == 1
        assert res.digest.mode_used == "audio_cover_fallback"

        block = build_reactive_override_block([WatchResult(digest=res.digest, media=media)])
        assert "纯音轨+封面理解" in block
        assert "audio_cover_fallback" in block
    finally:
        await store.close()


# ===========================================================================
# 3. LocalMediaCache (TTL, 256MB LRU, SingleFlight, >256MB bypass) & Rewatch Hit
# ===========================================================================


@pytest.mark.asyncio
async def test_local_media_cache_ttl_lru_bypass_singleflight_and_cleanup(
    tmp_path: Path,
) -> None:
    assert DEFAULT_MEDIA_CACHE_MAX_BYTES == 256 * 1024 * 1024
    assert DEFAULT_MEDIA_CACHE_TTL_SECONDS == 900.0

    now = [1000.0]
    cache_dir = tmp_path / "media_cache"
    cache = LocalMediaCache(
        cache_dir,
        max_total_bytes=3000,
        ttl_seconds=900.0,
        clock=lambda: now[0],
    )

    def _make_src(name: str, size: int) -> Path:
        p = tmp_path / name
        p.write_bytes(b"X" * size)
        return p

    # 1. Atomic put + LRU eviction (A=1200, B=1200 -> touch A -> put C=1200 -> evicts B!)
    src_a = _make_src("a.mp4", 1200)
    src_b = _make_src("b.mp4", 1200)
    src_c = _make_src("c.mp4", 1200)

    pa = cache.put("bilibili:BV_A", src_a)
    pb = cache.put("bilibili:BV_B", src_b)
    assert pa is not None and pa.is_file()
    assert pb is not None and pb.is_file()
    assert list(cache_dir.glob(".tmp_*.part")) == []  # atomic replace leaves no staging files

    # Access A so B becomes LRU
    now[0] += 10.0
    assert cache.get("bilibili:BV_A") == pa

    now[0] += 10.0
    pc = cache.put("bilibili:BV_C", src_c)
    assert pc is not None and pc.is_file()
    assert cache.get("bilibili:BV_B") is None  # evicted!
    assert not pb.exists()
    assert cache.get("bilibili:BV_A") == pa
    assert cache.get("bilibili:BV_C") == pc
    assert cache.stats()["total_bytes"] == 2400

    # 2. Oversize (> max_total_bytes) bypasses cleanly without crashing or evicting A/C
    src_huge = _make_src("huge.mp4", 4000)
    assert cache.put("bilibili:BV_HUGE", src_huge) is None
    assert cache.get("bilibili:BV_HUGE") is None
    assert cache.get("bilibili:BV_A") == pa
    assert cache.get("bilibili:BV_C") == pc

    async def _fetch_huge() -> Path:
        return src_huge

    huge_path, huge_hit = await cache.get_or_fetch("bilibili:BV_HUGE", _fetch_huge)
    assert huge_path == src_huge
    assert huge_hit is False
    assert cache.get("bilibili:BV_HUGE") is None

    # 3. TTL expiry at >= 900s
    now[0] = 1000.0 + 901.0
    assert cache.get("bilibili:BV_A") is None
    assert not pa.exists()
    # C was written at 1020.0, still valid until 1920.0
    assert cache.get("bilibili:BV_C") == pc
    now[0] = 1020.0 + 900.0
    assert cache.get("bilibili:BV_C") is None
    assert not pc.exists()

    # 4. Async SingleFlight deduplicates concurrent fetches for the same media_key
    fetch_calls = 0
    gate = asyncio.Event()
    src_sf = _make_src("sf.mp4", 1000)

    async def _slow_fetch() -> Path:
        nonlocal fetch_calls
        fetch_calls += 1
        await gate.wait()
        return src_sf

    t1 = asyncio.create_task(cache.get_or_fetch("bilibili:BV_SF", _slow_fetch))
    t2 = asyncio.create_task(cache.get_or_fetch("bilibili:BV_SF", _slow_fetch))
    t3 = asyncio.create_task(cache.get_or_fetch("bilibili:BV_SF", _slow_fetch))
    await asyncio.sleep(0.02)
    assert cache.stats()["inflight"] == 1
    gate.set()
    r1, r2, r3 = await asyncio.gather(t1, t2, t3)
    assert fetch_calls == 1
    assert r1[0].is_file() and r2[0] == r1[0] and r3[0] == r1[0]
    assert r1[0].read_bytes() == b"X" * 1000
    # Immediate follow-up hits cache with zero extra fetch
    r4_path, r4_hit = await cache.get_or_fetch("bilibili:BV_SF", _slow_fetch)
    assert r4_hit is True
    assert r4_path == r1[0]
    assert fetch_calls == 1

    # 5. close() cleans up all cached files
    removed = cache.close()
    assert removed >= 1
    assert not r1[0].exists()
    assert cache.stats()["entries"] == 0
    assert cache.stats()["closed"] is True
    assert cache.get("bilibili:BV_SF") is None


@pytest.mark.asyncio
async def test_rewatch_video_segment_hits_local_media_cache_and_preserves_unlimited_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_main_v1_3_0 import _load_main_with_stubs

    plugin_main = _load_main_with_stubs(monkeypatch, tmp_path)
    ctx = _FakeAstrBotContext()
    cfg = _FakeSaveableDict(
        {
            "extract": {"max_video_bytes_mb": -1},
            "proactive": {"auto_browse_enabled": False},
        }
    )
    plugin = plugin_main.VideoWatchPlugin(ctx, cfg)
    await plugin.initialize()
    try:
        assert plugin.media_cache is not None
        assert plugin.reactive is not None
        assert plugin.bili_http_client is not None
        assert plugin.understand_engine is not None

        media = _make_bili_media("BV1rewatch123", title="缓存回看测试视频")
        download_calls: list[int] = []
        inspected_paths: list[Path] = []

        async def _fake_fetch(_target: Any, **_kw: Any) -> VideoMedia:
            return media

        async def _fake_download(_m: VideoMedia, dest: Path, **kw: Any) -> Path:
            download_calls.append(int(kw.get("max_bytes", 0)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"FAKE_REWATCH_MP4_" * 32)
            return dest

        async def _fake_understand(
            m: VideoMedia, *, local_video_path: Path | None = None, **_kw: Any
        ) -> VideoDigest:
            assert local_video_path is not None and local_video_path.is_file()
            return VideoDigest(
                platform="bilibili",
                media_id=m.media_id,
                media_key=m.media_key,
                title_or_desc=m.title,
                summary="首次观看摘要",
                confidence="high",
                mode_used="keyframes_audio",
            )

        async def _fake_inspect(
            video_path: Path,
            m: VideoMedia,
            *,
            start_s: float,
            end_s: float,
            question: str,
        ) -> dict[str, Any]:
            assert video_path.is_file()
            inspected_paths.append(video_path)
            return {
                "finding": "found",
                "evidence": f"在 {int(start_s)}-{int(end_s)}s 清晰确认了细节。",
                "moments": [{"at": int(start_s) + 5, "text": "黑猫跳上琴键"}],
            }

        plugin.bili_http_client.fetch_media = _fake_fetch  # type: ignore[method-assign]
        plugin.bili_http_client.download_video = _fake_download  # type: ignore[method-assign]
        plugin.understand_engine.understand = _fake_understand  # type: ignore[method-assign]
        plugin.understand_engine.inspect_video_segment = _fake_inspect  # type: ignore[method-assign]

        # Step 1: Watch video -> downloads once & populates 15-minute LocalMediaCache
        await plugin.reactive.watch_media(media, collect_thumbs=False)
        assert len(download_calls) == 1
        assert download_calls[0] == -1  # unlimited preserved

        # Step 2: Follow-up rewatch_video_segment hits LocalMediaCache -> ZERO re-download!
        reply1 = await plugin.rewatch_video_segment(
            object(), "BV1rewatch123", start_s=10, end_s=45, question="琴键上有猫吗？"
        )
        assert len(download_calls) == 1  # ZERO re-download!
        assert len(inspected_paths) == 1
        assert "黑猫跳上琴键" in reply1

        # Step 3: Cold rewatch (cache cleared) downloads once with max_bytes=-1 and caches for next follow-up
        plugin.media_cache.cleanup()
        reply2 = await plugin.rewatch_video_segment(
            object(), "BV1rewatch123", start_s=50, end_s=80, question="后面怎么样了？"
        )
        assert len(download_calls) == 2
        assert download_calls[1] == -1  # unlimited -1 NOT clobbered to 40MB!
        assert "已确认看到相关细节" in reply2

        # Step 4: Another follow-up immediately hits cache again
        await plugin.rewatch_video_segment(
            object(), "BV1rewatch123", start_s=80, end_s=110, question="结尾呢？"
        )
        assert len(download_calls) == 2  # still ZERO extra download!
        cached_file = inspected_paths[-1]
        assert cached_file.is_file()
    finally:
        await plugin.terminate()
    # Plugin unload cleans up LocalMediaCache temp files
    assert not cached_file.exists()
