"""Regression unit tests for v1.2.1 media, extractor, Bilibili HTTP, Douyin browser, and URL parser bugfixes."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from video_watch.media import extractor as extractor_mod
from video_watch.media import understand as understand_mod
from video_watch.media.extractor import (
    VideoProbeInfo,
    compress_for_native_video,
    detect_scene_timestamps,
    extract_segment_for_inspection,
)
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    _parse_self_score,
    _parse_timestamp_seconds,
    detach_astrbot_media_drop_handler,
    ensure_astrbot_media_drop_handler,
)
from video_watch.models import VideoAuthor, VideoMedia, WatchConfig
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import (
    SUB_TID_TO_ZONE_NAME,
    BilibiliHttpClient,
    parse_danmaku_xml,
    validate_subtitle_track,
)
from video_watch.providers.douyin.browser_xhr import BrowserXhrTransport
from video_watch.providers.douyin.shared_browser import SharedBrowserManager
from video_watch.url_parser import (
    extract_media_refs_from_json_card,
    extract_media_refs_from_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _install_fake_google_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    google_pkg = types.ModuleType("google")
    genai_pkg = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")

    class GenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class Part:
        @staticmethod
        def from_text(text: str) -> dict[str, Any]:
            return {"text": text}

        @staticmethod
        def from_bytes(data: bytes, mime_type: str) -> dict[str, Any]:
            return {"bytes": data, "mime_type": mime_type}

    class UserContent:
        def __init__(self, parts: list[Any]) -> None:
            self.parts = parts

    types_mod.GenerateContentConfig = GenerateContentConfig  # type: ignore[attr-defined]
    types_mod.Part = Part  # type: ignore[attr-defined]
    types_mod.UserContent = UserContent  # type: ignore[attr-defined]
    genai_pkg.types = types_mod  # type: ignore[attr-defined]
    google_pkg.genai = genai_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


@dataclass
class _Meta:
    id: str
    type: str


class _FakeGeminiChunk:
    def __init__(self, text: str, *, tokens: int = 80) -> None:
        part = types.SimpleNamespace(text=text, thought=False)
        cand = types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]), finish_reason="STOP")
        self.candidates = [cand]
        self.usage_metadata = types.SimpleNamespace(total_token_count=tokens)


class _FakeAsyncStream:
    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)
        self._idx = 0

    def __aiter__(self) -> _FakeAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._idx]
        self._idx += 1
        return item

    async def aclose(self) -> None:
        return None


class _FakeGeminiProvider:
    def __init__(self, pid: str, stream_factory: Any) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": "test-vision-model",
            "modalities": ["text", "image", "video", "audio"],
        }
        self.client = types.SimpleNamespace(
            models=types.SimpleNamespace(
                generate_content=self._non_stream,
                generate_content_stream=stream_factory,
            )
        )

    def meta(self) -> _Meta:
        return _Meta(id=self._pid, type="googlegenai_chat_completion")

    def get_model(self) -> str:
        return "test-vision-model"

    async def _non_stream(self, **_kw: Any) -> Any:
        return _FakeGeminiChunk(json.dumps({"summary": "non-stream"}))


class _FakeContext:
    def __init__(self, providers: list[Any], *, default_stt: Any = None, llm_fn: Any = None) -> None:
        self._providers = providers
        self._default_stt = default_stt
        self._llm_fn = llm_fn

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)

    def get_using_provider(self) -> Any:
        return self._providers[0] if self._providers else None

    def get_provider_by_id(self, pid: str) -> Any:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_using_stt_provider(self) -> Any:
        return self._default_stt

    async def llm_generate(self, **kwargs: Any) -> Any:
        if self._llm_fn is None:
            raise RuntimeError("No llm_fn")
        return await self._llm_fn(**kwargs)


def _save_test_jpg(path: Path) -> Path:
    im = Image.new("RGB", (64, 64), color=(30, 40, 50))
    draw = ImageDraw.Draw(im)
    draw.rectangle([8, 8, 56, 56], fill=(230, 180, 70))
    im.save(path, format="JPEG")
    im.close()
    return path


# ---------------------------------------------------------------------------
# 1. [P0] Douyin SharedBrowserManager & BrowserXhrTransport idle-close self-cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_browser_idle_close_completes_full_teardown_without_self_cancel() -> None:
    events: list[str] = []

    class _FakePage:
        async def close(self) -> None:
            events.append("page_close_start")
            await asyncio.sleep(0)
            events.append("page_close_done")

    class _FakeContextObj:
        async def close(self) -> None:
            events.append("ctx_close_start")
            await asyncio.sleep(0)
            events.append("ctx_close_done")

    class _FakePwMgr:
        async def __aexit__(self, *_a: Any) -> None:
            events.append("pw_exit_start")
            await asyncio.sleep(0)
            events.append("pw_exit_done")

    mgr = SharedBrowserManager(WatchConfig(browser_idle_close_s=0.02))
    mgr._chat_page = _FakePage()
    mgr._context = _FakeContextObj()
    mgr._pw_manager = _FakePwMgr()
    mgr._reap_browser_pid = lambda: events.append("reap_pid")  # type: ignore[method-assign]

    mgr._schedule_idle_close()
    task = mgr._idle_task
    assert task is not None
    await asyncio.wait_for(task, timeout=1.0)

    assert events == [
        "page_close_start",
        "page_close_done",
        "ctx_close_start",
        "ctx_close_done",
        "pw_exit_start",
        "pw_exit_done",
        "reap_pid",
    ]
    assert mgr._context is None
    assert mgr._pw_manager is None
    assert mgr._idle_task is None


@pytest.mark.asyncio
async def test_browser_xhr_idle_close_completes_full_teardown_without_self_cancel() -> None:
    events: list[str] = []

    class _FakeContextObj:
        async def close(self) -> None:
            events.append("ctx_close_start")
            await asyncio.sleep(0)
            events.append("ctx_close_done")

    class _FakePwMgr:
        async def __aexit__(self, *_a: Any) -> None:
            events.append("pw_exit_start")
            await asyncio.sleep(0)
            events.append("pw_exit_done")

    transport = BrowserXhrTransport(WatchConfig(browser_idle_close_s=0.02))
    transport._context = _FakeContextObj()
    transport._pw_manager = _FakePwMgr()

    transport._schedule_idle_close()
    task = transport._idle_task
    assert task is not None
    await asyncio.wait_for(task, timeout=1.0)

    assert events == [
        "ctx_close_start",
        "ctx_close_done",
        "pw_exit_start",
        "pw_exit_done",
    ]
    assert transport._context is None
    assert transport._pw_manager is None
    assert transport._idle_task is None


# ---------------------------------------------------------------------------
# 2. [P1/P2] extractor.py: FFmpeg 8.x `-fps_mode vfr` + pre-downsample + per-pass temps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detect_scene_timestamps_uses_fps_mode_vfr_downsamples_and_spreads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vid = tmp_path / "long.mp4"
    fake_vid.write_bytes(b"0" * 64)
    captured_cmds: list[list[str]] = []

    stderr_lines = "\n".join(
        f"[Parsed_showinfo_3 @ 0x1] n:{i:4d} pts:{i*100} pts_time:{float(i * 10):.2f}"
        for i in range(1, 31)
    ).encode("utf-8")

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        captured_cmds.append(list(cmd))
        return 0, b"", stderr_lines

    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    ts = await detect_scene_timestamps(fake_vid, threshold=0.28, max_scenes=5)
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "-vsync" not in cmd
    assert "-fps_mode" in cmd
    assert cmd[cmd.index("-fps_mode") + 1] == "vfr"
    vf_val = cmd[cmd.index("-vf") + 1]
    assert "fps=2,scale=320:-2,select='gt(scene,0.28)',showinfo" == vf_val

    # Evenly sampled across the full 10..300s range rather than only 10..50s
    assert len(ts) == 5
    assert ts[0] == 10.0
    assert ts[-1] == 300.0


@pytest.mark.asyncio
async def test_compress_and_segment_preserve_valid_pass1_when_pass2_fails_mid_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"S" * 5000)

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(
            duration_s=90.0,
            size_bytes=50_000_000,
            width=1920,
            height=1080,
            has_video=True,
            has_audio=True,
            video_codec="hevc",
        )

    pass_counter = {"n": 0}
    pass1_payload = b"VALID_PASS1_MP4_" + (b"A" * 600_000)  # valid, exceeds 512_000 target -> triggers Pass 2

    async def _fake_run(cmd: list[str], **_kw: Any) -> tuple[int, bytes, bytes]:
        pass_counter["n"] += 1
        out_p = Path(cmd[-1])
        if pass_counter["n"] % 2 == 1:
            out_p.write_bytes(pass1_payload)
            return 0, b"", b""
        # Pass 2 writes truncated garbage and exits non-zero!
        out_p.write_bytes(b"TRUNCATED_CORRUPT_PARTIAL")
        return 1, b"", b"encoder crash"

    monkeypatch.setattr(extractor_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(extractor_mod, "_require_ffmpeg", lambda _b="": "ffmpeg")
    monkeypatch.setattr(extractor_mod, "_run_subprocess", _fake_run)

    # 1) compress_for_native_video
    out_comp = await compress_for_native_video(
        src, tmp_path / "compressed.mp4", target_bytes=512_000
    )
    assert out_comp.read_bytes() == pass1_payload
    assert not list(tmp_path.glob("compressed.pass*.mp4"))

    # 2) extract_segment_for_inspection
    out_seg = await extract_segment_for_inspection(
        src, tmp_path / "segment.mp4", start_s=10, end_s=40, target_bytes=512_000
    )
    assert out_seg.read_bytes() == pass1_payload
    assert not list(tmp_path.glob("segment.pass*.mp4"))


# ---------------------------------------------------------------------------
# 3. [P1/P2] understand.py: handler reload leak, STT rescue skip, segment clamp, NaN/formats
# ---------------------------------------------------------------------------


def test_media_drop_handler_purges_stale_reloads_and_detaches_cleanly() -> None:
    astrbot_logger = logging.getLogger("astrbot")
    detach_astrbot_media_drop_handler()

    # Simulate 2 stale handlers left over from previous plugin hot-reloads
    class _StaleHandler(logging.Handler):
        _vwatch_media_drop_handler = True

        def emit(self, record: logging.LogRecord) -> None:
            pass

    astrbot_logger.addHandler(_StaleHandler())
    astrbot_logger.addHandler(_StaleHandler())

    active = ensure_astrbot_media_drop_handler()
    tagged = [h for h in astrbot_logger.handlers if getattr(h, "_vwatch_media_drop_handler", False)]
    assert tagged == [active]

    removed = detach_astrbot_media_drop_handler()
    assert removed == 1
    assert not [h for h in astrbot_logger.handlers if getattr(h, "_vwatch_media_drop_handler", False)]


@pytest.mark.asyncio
async def test_inaudible_rescue_skips_wasted_vlm_call_when_stt_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "silent.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = _save_test_jpg(tmp_path / "f1.jpg")

    async def _fake_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress)
    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: asyncio.sleep(0, result=[fake_frame]),
    )
    # Silent video: no audio track!
    monkeypatch.setattr(
        understand_mod,
        "extract_audio_track",
        lambda *_a, **_kw: asyncio.sleep(0, result=None),
    )

    stream_calls = {"n": 0}
    tier1_reply = json.dumps(
        {
            "summary": "纯画面默片演示",
            "visual_highlights": ["[画面] 木工演示"],
            "audio_status": "inaudible",
        },
        ensure_ascii=False,
    )

    def _stream_factory(**_kw: Any) -> _FakeAsyncStream:
        stream_calls["n"] += 1
        return _FakeAsyncStream([_FakeGeminiChunk(tier1_reply)])

    class _DummyStt:
        async def get_text(self, _path: str) -> str:
            return ""

    prov = _FakeGeminiProvider("gem_silent", _stream_factory)
    ctx = _FakeContext([prov], default_stt=_DummyStt())
    engine = VideoUnderstandingEngine(ctx, WatchConfig(stream_native_video=True, use_stt_fallback=True))
    media = VideoMedia(
        platform="bilibili",
        media_id="BV1Test0009A",
        bvid="BV1Test0009A",
        title="无声手工演示",
        duration_ms=30_000,
    )

    digest = await engine.understand(media, local_video_path=fake_mp4)
    # MUST NOT burn a second VLM call on Tier 3 when STT produced no transcript!
    assert stream_calls["n"] == 1
    assert digest.mode_used == "native_video_gemini"


@pytest.mark.asyncio
async def test_inspect_video_segment_probes_actual_duration_before_prompt_and_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "short45.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)

    async def _fake_probe(*_a: Any, **_kw: Any) -> VideoProbeInfo:
        return VideoProbeInfo(duration_s=45.0, size_bytes=1024, has_video=True, has_audio=True)

    async def _fake_slice(_src: Path, dst: Path, **_kw: Any) -> Path:
        dst.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 512)
        return dst

    captured_prompts: list[str] = []

    def _stream_factory(**kwargs: Any) -> _FakeAsyncStream:
        contents = kwargs.get("contents") or []
        if contents:
            for part in getattr(contents[0], "parts", ()):
                if isinstance(part, dict) and "text" in part:
                    captured_prompts.append(part["text"])
        reply = json.dumps({"finding": "not_observed", "evidence": "片段末尾未见目标", "moments": []}, ensure_ascii=False)
        return _FakeAsyncStream([_FakeGeminiChunk(reply)])

    monkeypatch.setattr(understand_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(understand_mod, "extract_segment_for_inspection", _fake_slice)

    prov = _FakeGeminiProvider("gem_clamp", _stream_factory)
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig(stream_native_video=True))
    media = VideoMedia(platform="bilibili", media_id="BV1Test0010A", title="45秒短视频", duration_ms=45_000)

    res = await engine.inspect_video_segment(
        fake_mp4,
        media,
        start_s=100,
        end_s=120,
        question="末尾有没有彩蛋？",
    )
    assert res["start_s"] == 44
    assert res["end_s"] == 45
    assert captured_prompts
    assert "44 秒到 45 秒" in captured_prompts[0]
    assert "100 秒到 120 秒" not in captured_prompts[0]


def test_parse_timestamp_and_self_score_nan_safe_and_rich_formats() -> None:
    # NaN / Inf never crash or leak
    assert _parse_timestamp_seconds(float("nan")) is None
    assert _parse_timestamp_seconds(float("inf")) is None
    assert _parse_timestamp_seconds("nan") is None
    assert _parse_self_score(float("nan")) is None
    assert _parse_self_score(float("inf")) is None
    assert _parse_self_score("nan") is None

    # Rich timestamp & score string formats
    assert _parse_timestamp_seconds("01:23-01:35") == 83
    assert _parse_timestamp_seconds("1分23秒") == 83
    assert _parse_timestamp_seconds("1小时2分3秒") == 3723
    assert _parse_timestamp_seconds("00:45~00:55") == 45
    assert _parse_self_score("8.5/10") == 8.5
    assert _parse_self_score("8.5分") == 8.5
    assert _parse_self_score("评分: 7.2") == 7.2


# ---------------------------------------------------------------------------
# 4. [P1/P2] http_client.py: newlist/ranking_v2, round-robin, "--", SUB_TID, CDN redirect, subtitle, XML
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bili_region_newlist_round_robin_ranking_v2_fallback_and_dash_stats(
    tmp_path: Path,
) -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_paths.append(url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if "/x/web-interface/nav" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "wbi_img": {
                            "img_url": f"https://i0.hdslb.com/bfs/wbi/{'a' * 32}.png",
                            "sub_url": f"https://i0.hdslb.com/bfs/wbi/{'b' * 32}.png",
                        }
                    },
                },
            )
        if "/x/web-interface/newlist" in url:
            if "rid=188" in url:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "archives": [
                                {
                                    "bvid": f"BV1Tech000{i}A",
                                    "aid": 100 + i,
                                    "title": f"科技新作{i}",
                                    "tid": 95,
                                    "tname": "",  # empty -> resolved via SUB_TID_TO_ZONE_NAME[95]
                                    "duration": 120,
                                    "owner": {"mid": 500 + i, "name": f"科技UP{i}"},
                                    "stat": {"view": "--", "like": "--", "reply": "12"},
                                }
                                for i in range(1, 5)
                            ]
                        },
                    },
                )
            if "rid=160" in url:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "archives": [
                                {
                                    "bvid": f"BV1Life000{i}B",
                                    "aid": 200 + i,
                                    "title": f"生活日常{i}",
                                    "tid": 21,
                                    "tname": "",
                                    "duration": 90,
                                    "owner": {"mid": 600 + i, "name": f"生活UP{i}"},
                                    "stat": {"view": 3000, "like": 200},
                                }
                                for i in range(1, 5)
                            ]
                        },
                    },
                )
            if "rid=217" in url:
                # Simulate empty newlist -> falls back to all-site ranking/v2 filtered by zone!
                return httpx.Response(200, json={"code": 0, "data": {"archives": []}})
        if "/x/web-interface/ranking/v2" in url:
            assert "rid=0" in url and "type=all" in url and "w_rid=" in url
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "list": [
                            {
                                "bvid": "BV1Anim0001C",
                                "aid": 301,
                                "title": "萌猫大赏",
                                "tid": 75,  # 动物圈 sub-tid
                                "tname": "",
                                "duration": 75,
                                "owner": {"mid": 701, "name": "萌宠UP"},
                                "stat": {"view": "--", "like": 900},
                            },
                            {
                                "bvid": "BV1Othr0002D",
                                "aid": 302,
                                "title": "其他分区视频",
                                "tid": 17,  # 游戏 -> filtered out for 动物圈
                                "tname": "单机游戏",
                                "duration": 80,
                                "owner": {"mid": 702, "name": "游戏UP"},
                                "stat": {"view": 5000, "like": 100},
                            },
                        ]
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)

        # Round-robin across 科技 + 生活 (limit=5 -> 3 科技 + 2 生活 interleaved, zero starvation!)
        mixed = await bili.fetch_region_videos(["科技", "生活"], limit=5)
        assert [c.source_channel for c in mixed] == [
            "zone:科技",
            "zone:生活",
            "zone:科技",
            "zone:生活",
            "zone:科技",
        ]
        # "--" stat safely parsed as 0, empty tname resolved via SUB_TID_TO_ZONE_NAME
        assert mixed[0].stats.play_count == 0
        assert mixed[0].tname == "科技"
        assert mixed[1].tname == "生活"
        assert not any("/dynamic/region" in u or "/ranking/region" in u for u in requested_paths)

        # Fallback to all-site ranking/v2 filtered by zone when newlist is empty
        animal = await bili.fetch_region_videos(["动物圈"], limit=5)
        assert len(animal) == 1
        assert animal[0].media_id == "BV1Anim0001C"
        assert animal[0].tname == "动物圈"
        assert animal[0].stats.play_count == 0


@pytest.mark.asyncio
async def test_bili_sub_tid_fallback_in_view_and_space_and_cdn_redirect_zero_cookie_leak(
    tmp_path: Path,
) -> None:
    cdn_hops: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3", "b_4": "B4"}})
        if "/x/web-interface/nav" in url:
            # Simulate api.bilibili.com setting SESSDATA into self._client.cookies!
            return httpx.Response(
                200,
                headers=[("set-cookie", "SESSDATA=LIVE_SECRET_TOKEN; Domain=.bilibili.com; Path=/")],
                json={
                    "code": 0,
                    "data": {
                        "wbi_img": {
                            "img_url": f"https://i0.hdslb.com/bfs/wbi/{'a' * 32}.png",
                            "sub_url": f"https://i0.hdslb.com/bfs/wbi/{'b' * 32}.png",
                        }
                    },
                },
            )
        if "/x/web-interface/view" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1Subt0001A",
                        "aid": 50001,
                        "cid": 60001,
                        "title": "球场实战集锦",
                        "desc": "篮球集锦",
                        "duration": 60,
                        "tid": 236,
                        "tname": "",  # 2026 live behavior: empty tname with sub-tid 236 -> 运动
                        "owner": {"mid": 9001, "name": "运动UP"},
                        "stat": {"view": "--", "like": 150},
                    },
                },
            )
        if "/x/tag/archive/tags" in url:
            return httpx.Response(200, json={"code": 0, "data": []})
        if "/x/player/wbi/playurl" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {"durl": [{"url": "https://cdn1.bilibili.com/hop1.mp4"}]},
                },
            )
        if "/x/space/wbi/arc/search" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "list": {
                            "vlist": [
                                {
                                    "bvid": "BV1Spac0009A",
                                    "aid": 50009,
                                    "title": "芯片拆解",
                                    "author": "科技UP",
                                    "mid": 9002,
                                    "length": "04:10",
                                    "created": 0,
                                    "typeid": 95,  # 数码 -> 科技
                                    "play": "--",
                                }
                            ]
                        }
                    },
                },
            )
        if "cdn1.bilibili.com/hop1.mp4" in url:
            cdn_hops.append((url, request.headers.get("cookie")))
            return httpx.Response(
                302,
                headers={
                    "location": "https://cdn2.bilibili.com/hop2.mp4",
                    "set-cookie": "CDN_TRACK=1; Domain=.bilibili.com; Path=/",
                },
            )
        if "cdn2.bilibili.com/hop2.mp4" in url:
            cdn_hops.append((url, request.headers.get("cookie")))
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"x" * 1024)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)

        # Populate self._client.cookies via /nav (and fetch_media triggers WBI nav + playurl)
        media = await bili.fetch_media(
            "https://www.bilibili.com/video/BV1Subt0001A",
            include_comments=False,
            include_subtitles=False,
            include_danmaku=False,
        )
        assert media.tname == "运动"
        assert media.stats.play_count == 0
        assert SUB_TID_TO_ZONE_NAME[193] == "音乐"
        assert SUB_TID_TO_ZONE_NAME[95] == "科技"

        # Space arc/search with empty tname + typeid=95 -> 科技
        vids = await bili.fetch_up_recent_videos(9002, within_days=0)
        assert len(vids) == 1 and vids[0].tname == "科技" and vids[0].stats.play_count == 0

        # Ensure self._client jar actually captured SESSDATA from /nav!
        assert client.cookies.get("SESSDATA") == "LIVE_SECRET_TOKEN"

        # Download via 302 redirect across .bilibili.com hosts -> ZERO cookies on BOTH hops!
        out_mp4 = await bili.download_video(media, tmp_path / "dl.mp4")
        assert out_mp4.is_file()
        assert len(cdn_hops) == 2
        assert cdn_hops[0][1] is None
        assert cdn_hops[1][1] is None
        await bili.close()


def test_validate_subtitle_track_cc_and_script_mismatch_and_danmaku_ctrl_chars() -> None:
    en_cues = [
        {"from": 1.0, "to": 4.0, "content": "Today we are building a survival treehouse on a remote island"},
        {"from": 5.0, "to": 9.0, "content": "First step is gathering bamboo logs and tying sturdy platforms"},
        {"from": 10.0, "to": 15.0, "content": "By day thirty we finally finished the waterproof roof structure"},
    ]
    # 1) Official human CC track skips 2-gram overlap check
    ok_cc, reason_cc = validate_subtitle_track(
        en_cues,
        title="【熟肉】我花100天在荒岛造树屋全过程",
        desc="搬运自海外生存频道",
        duration_s=600.0,
        is_ai_subtitle=False,
    )
    assert ok_cc is True and reason_cc == "ok"

    # 2) Even if is_ai_subtitle=True, CJK title vs English subtitle skips overlap (script mismatch)
    ok_en, reason_en = validate_subtitle_track(
        en_cues,
        title="【熟肉】我花100天在荒岛造树屋全过程",
        desc="搬运自海外生存频道",
        duration_s=600.0,
        is_ai_subtitle=True,
    )
    assert ok_en is True and reason_en == "ok"

    # 3) Chinese title vs Japanese kana subtitle skips overlap (script mismatch)
    jp_cues = [
        {"from": 1.0, "to": 4.0, "content": "こんにちは今日はみんなと一緒にゲームを遊びましょう"},
        {"from": 5.0, "to": 9.0, "content": "めちゃくちゃ面白い展開になってきましたね"},
        {"from": 10.0, "to": 14.0, "content": "最後までぜひ見てくださいねありがとう"},
    ]
    ok_jp, reason_jp = validate_subtitle_track(
        jp_cues,
        title="【中日双语】爆笑名场面合集剪辑",
        desc="经典回顾整理",
        duration_s=300.0,
        is_ai_subtitle=True,
    )
    assert ok_jp is True and reason_jp == "ok"

    # 4) Mismatched same-script Chinese AI subtitle is STILL rejected
    wrong_zh = [
        {"from": 1.0, "to": 5.0, "content": "今天教大家做家常红烧肉准备五花肉块冷水下锅焯水"},
        {"from": 6.0, "to": 10.0, "content": "放姜片料酒炒糖色小火慢炖五十分钟大火收汁"},
    ]
    ok_bad, reason_bad = validate_subtitle_track(
        wrong_zh,
        title="Python异步编程事件循环底层源码剖析教程",
        desc="深入理解协程调度器实现原理",
        duration_s=300.0,
        is_ai_subtitle=True,
    )
    assert ok_bad is False and reason_bad.startswith("low_topical_overlap")

    # 5) Illegal XML 1.0 control chars in danmaku XML no longer drop the whole file
    dirty_xml = b'<i><d p="1.0,1,25,16777215,1,0,a,1">hello\x08world\x00</d><d p="2.0,1,25,16777215,1,0,b,2">\x1f\xe6\xad\xa3\xe5\xb8\xb8\xe5\xbc\xb9\xe5\xb9\x95</d></i>'
    parsed_dm = parse_danmaku_xml(dirty_xml, max_items=10)
    assert len(parsed_dm) == 2
    assert "helloworld" in parsed_dm[0]
    assert "正常弹幕" in parsed_dm[1]


# ---------------------------------------------------------------------------
# 5. [P1/P2] url_parser.py: path, avid, bare av, double-escaped `\`, desc title, single-card dedup
# ---------------------------------------------------------------------------


def test_url_parser_card_path_avid_bare_av_backslash_and_single_card_dedup() -> None:
    # 1) Mini-app card with `path: pages/video/video?bvid=...`
    card_path = {"meta": {"detail_1": {"path": "pages/video/video?bvid=BV1Test0001A", "desc": "木作教程"}}}
    refs_path = extract_media_refs_from_json_card(card_path)
    assert len(refs_path) == 1
    assert refs_path[0].media_id == "BV1Test0001A"
    assert refs_path[0].title_hint == "木作教程"

    # 2) Mini-app card with `pages/video/video?avid=170001` + `m.q.qq.com` qqdocurl
    card_avid = {
        "meta": {
            "detail_1": {
                "title": "哔哩哔哩",
                "desc": "经典老视频回顾",
                "url": "pages/video/video?avid=170001",
                "qqdocurl": "https://m.q.qq.com/a/s/mocktoken123",
            }
        }
    }
    refs_avid = extract_media_refs_from_json_card(card_avid)
    assert len(refs_avid) == 1
    assert refs_avid[0].aid == 170001
    assert refs_avid[0].media_id == "av170001"
    assert refs_avid[0].title_hint == "经典老视频回顾"

    # 3) Bare `av170001` in text (while AV1 codec does NOT false-positive!)
    refs_av = extract_media_refs_from_text("帮我看下 av170001 讲了什么")
    assert len(refs_av) == 1
    assert refs_av[0].aid == 170001 and refs_av[0].media_id == "av170001"
    assert extract_media_refs_from_text("这个视频用了 AV1 和 AV01 编码") == []

    # 4) Double-escaped JSON string leaves ZERO trailing backslash
    refs_esc = extract_media_refs_from_text(r'\"https:\/\/b23.tv\/abc1234\"')
    assert len(refs_esc) == 1
    assert refs_esc[0].raw_url == "https://b23.tv/abc1234"
    assert not refs_esc[0].raw_url.endswith("\\")

    # 5) Standard QQ Bilibili mini-app card with BOTH b23.tv qqdocurl AND pages/video/video?bvid=...
    # MUST collapse to 1 explicit ref and prefer descriptive `desc` over generic `哔哩哔哩`!
    dual_card = {
        "app": "com.tencent.miniapp_01",
        "prompt": "[QQ小程序]哔哩哔哩",
        "meta": {
            "detail_1": {
                "title": "哔哩哔哩",
                "desc": "手搓意式咖啡机完整记录",
                "qqdocurl": "https://b23.tv/MockShort99?share_source=qq",
                "url": "pages/video/video?bvid=BV1Test0008B",
            }
        },
    }
    refs_dual = extract_media_refs_from_json_card(dual_card)
    assert len(refs_dual) == 1
    assert refs_dual[0].media_id == "BV1Test0008B"
    assert refs_dual[0].is_short_link is False
    assert refs_dual[0].title_hint == "手搓意式咖啡机完整记录"
