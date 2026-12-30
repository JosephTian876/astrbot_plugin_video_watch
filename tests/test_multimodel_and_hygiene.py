"""Tests for reactive vs proactive pure-ad handling, neutral sponsorship metadata, and search_watched recall."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_decision_client_and_api import (
    _FakeDecisionProvider,
    _HostBooleanAns,
    _HostChoiceAns,
    _HostScoreAns,
    _fake_runtime_types,
)
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
    build_reactive_override_block,
    is_reactive_watch_source,
)
from video_watch.decision_client import AstrBotDecisionClient
from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    calibrate_digest_with_decision_client,
)
from video_watch.models import (
    MediaRef,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    WatchConfig,
)
from video_watch.store import WatchStore


def _make_pure_ad_media(bvid: str = "BV1AdTest001") -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        title="年度好物开箱分享",
        desc="置顶评论领券下单",
        duration_ms=65_000,
        author=VideoAuthor(uid="9001", nickname="带货博主"),
        lowbr_video_urls=["https://example.invalid/ad.mp4"],
        subtitles=[
            "[00:02] 本期视频由星光数码赞助播出，给大家带来粉丝专属福利",
            "[00:12] 点击评论区蓝链或者置顶评论领券直接下单购买",
            "[00:24] 报我名字使用专属优惠码券后到手价立减两百元",
            "[00:36] 官方旗舰店发货买一送一扫码下单限时折扣",
        ],
    )


class _StubVlmProvider:
    def __init__(self, pid: str = "vlm_test", model: str = "qwen2.5-vl-72b-instruct") -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": model,
            "modalities": ["text", "image"],
        }

    def meta(self) -> Any:
        return types.SimpleNamespace(
            id=self._pid,
            type="openai_chat_completion",
            model=self._model,
        )

    def get_model(self) -> str:
        return self._model


_FAKE_MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 256


async def _async_val(val: Any) -> Any:
    return val


# ---------------------------------------------------------------------------
# 1. Strict Proactive vs Reactive Pure-Ad Separation
# ---------------------------------------------------------------------------


def test_is_reactive_watch_source_classification() -> None:
    for src in (
        "reactive",
        "llm_tool",
        "command_watch",
        "web_sandbox",
        "webui_retry",
        "webui_retry:admin",
        "manual",
        "manual_share",
        "comment_context",
        "comment_context:owner",
        "refresh",
    ):
        assert is_reactive_watch_source(src) is True, f"expected reactive: {src}"

    for src in (
        "",
        None,
        "proactive",
        "proactive_bilibili",
        "proactive_douyin",
        "watchlist",
        "feed",
        "rcmd",
        "popular",
    ):
        assert is_reactive_watch_source(src) is False, f"expected proactive: {src}"


@pytest.mark.asyncio
async def test_reactive_never_skips_pure_ad_and_never_fabricates_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User-shared sponsored/ad video in reactive chat MUST be fully understood,
    injected into extra_user_content_parts with neutral `is_sponsored` metadata,
    and NEVER pushed into `failures` ("点开没看成").
    """
    ad_media = _make_pure_ad_media("BV1AdReact01")
    fake_mp4 = tmp_path / "ad.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
    fake_frame = tmp_path / "f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")

    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: _async_val([fake_frame]),
    )
    monkeypatch.setattr(
        understand_mod,
        "extract_audio_track",
        lambda *_a, **_kw: _async_val(None),
    )

    vlm_calls: list[str] = []

    async def _fake_llm(**kwargs: Any) -> Any:
        vlm_calls.append(str(kwargs.get("prompt") or ""))
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "博主开箱展示星光数码降噪耳机，介绍降噪效果并给出置顶评论优惠码。",
                    "visual_highlights": ["[帧1] 桌面开箱展示银色耳机与充电仓"],
                    "spoken_points": ["支持主动降噪", "评论区置顶有粉丝优惠码"],
                    "mood_and_bgm": "轻快带货节奏",
                    "audio_status": "inaudible",
                    "visual_observed": True,
                    "is_sponsored": True,
                    "sponsored_ratio": 0.9,
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=210),
        )

    prov = _StubVlmProvider()
    ctx = types.SimpleNamespace(
        get_all_providers=lambda: [prov],
        get_using_provider=lambda **_kw: prov,
        get_provider_by_id=lambda pid: prov if pid == prov._pid else None,
        llm_generate=_fake_llm,
    )
    engine = VideoUnderstandingEngine(
        ctx,
        WatchConfig(
            provider_id=prov._pid,
            enable_ad_filter=True,
            enable_native_video=False,
            enable_native_audio=False,
            use_stt_fallback=False,
        ),
    )

    # Proactive (default allow_pure_ad_skip=True) STILL skips pure-ad without calling VLM!
    proactive_digest = await engine.understand(ad_media, local_video_path=fake_mp4)
    assert proactive_digest.is_pure_ad is True
    assert proactive_digest.is_sponsored is True
    assert proactive_digest.mode_used == "pure_ad_skipped"
    assert proactive_digest.cacheable is False
    assert len(vlm_calls) == 0

    # End-to-end reactive flow via VideoWatchService.handle_llm_request:
    store = WatchStore(tmp_path / "reactive_ad.sqlite3")
    await store.initialize()
    try:
        class _StubBili:
            async def resolve_ref(self, ref: MediaRef | str) -> MediaRef:
                assert isinstance(ref, MediaRef)
                return ref

            async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
                return _make_pure_ad_media(ref.media_id or "BV1AdReact01")

            async def download_video(self, _media: VideoMedia, dst: Path, **_kw: Any) -> Path:
                dst.write_bytes(fake_mp4.read_bytes())
                return dst

        svc = VideoWatchService(
            context=ctx,
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=engine,
            store=store,
            watch_config=engine.config,
            reactive_config=ReactiveConfig(
                enable=True,
                auto_inject_on_link=True,
                inject_keyframes_to_chat=False,
                request_timeout_s=60.0,
            ),
            thumb_cache_dir=tmp_path / "thumbs",
            bili_http_client=_StubBili(),  # type: ignore[arg-type]
        )

        event = types.SimpleNamespace(
            message_str="帮我看看这条开箱广告怎么样 https://www.bilibili.com/video/BV1AdReact01",
            unified_msg_origin="aiocqhttp:FriendMessage:10086",
            get_group_id=lambda: "",
            get_sender_id=lambda: "10086",
            message_obj=types.SimpleNamespace(message=[]),
        )
        req = types.SimpleNamespace(
            prompt="帮我看看这条开箱广告怎么样",
            system_prompt="UNCHANGED_SYSTEM_PROMPT",
            extra_user_content_parts=[],
        )

        results = await svc.handle_llm_request(event, req)
        assert len(results) == 1
        assert len(vlm_calls) == 1
        # Subtitles were preserved intact (NOT stripped) for reactive user!
        assert "专属优惠码" in vlm_calls[0]

        digest = results[0].digest
        assert digest.is_pure_ad is False
        assert digest.is_sponsored is True
        assert digest.sponsored_ratio is not None and digest.sponsored_ratio >= 0.65
        assert digest.cacheable is True
        assert "降噪耳机" in digest.summary

        # KV-Cache contract: system_prompt untouched; injected cleanly via extra_user_content_parts
        assert req.system_prompt == "UNCHANGED_SYSTEM_PROMPT"
        injected_text = "\n".join(
            p["text"] if isinstance(p, dict) else getattr(p, "text", "")
            for p in req.extra_user_content_parts
        )
        assert "你这次点开没看成" not in injected_text
        assert "降噪耳机" in injected_text
        assert "商业/推广标记" in injected_text

        # Manual command / LLM tool watch also never skips pure-ad
        manual_res = await svc.watch_ref(
            "https://www.bilibili.com/video/BV1AdReact01",
            force_refresh=True,
            source_channel="command_watch",
            collect_thumbs=False,
        )
        assert manual_res.digest.is_pure_ad is False
        assert manual_res.digest.is_sponsored is True
        assert "降噪耳机" in manual_res.digest.summary
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_decision_calibration_respects_allow_pure_ad_skip_false() -> None:
    """Decision client flagging `is_commercial_ad=True` must NOT turn a reactive digest into `is_pure_ad`."""
    rtypes = _fake_runtime_types()

    def _ad_handler(_q: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "persona_affinity": _HostChoiceAns(
                choice="neutral",
                probability=0.7,
                probabilities={"neutral": 0.7, "dislike": 0.3},
            ),
            "calibrated_score": _HostScoreAns(score=4.0, legend={}, probabilities={}),
            "is_commercial_ad": _HostBooleanAns(probability=0.95),
            "should_share_qq": _HostBooleanAns(probability=0.1),
            "worth_companion_memory": _HostBooleanAns(probability=0.2),
        }

    prov = _FakeDecisionProvider(
        "dec_ad",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=False,
        handler=_ad_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="dec_ad"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )
    base_digest = VideoDigest(
        platform="bilibili",
        media_id="BV1CalAd00001",
        summary="创意品牌广告短片，节奏紧凑幽默。",
        confidence="high",
        mode_used="native_video_openai",
        cacheable=True,
    )

    # Reactive: keeps cacheable=True, is_pure_ad=False, attaches neutral is_sponsored=True
    cal_reactive = await calibrate_digest_with_decision_client(
        base_digest,
        decision_client=dc,
        allow_pure_ad_skip=False,
    )
    assert cal_reactive is not None
    assert cal_reactive.is_pure_ad is False
    assert cal_reactive.is_sponsored is True
    assert cal_reactive.sponsored_ratio == pytest.approx(0.95)
    assert cal_reactive.cacheable is True

    # Proactive: still marks is_pure_ad=True & cacheable=False
    cal_proactive = await calibrate_digest_with_decision_client(
        base_digest,
        decision_client=dc,
        allow_pure_ad_skip=True,
    )
    assert cal_proactive is not None
    assert cal_proactive.is_pure_ad is True
    assert cal_proactive.is_sponsored is True
    assert cal_proactive.cacheable is False

    # Neutral override block formatting & VideoDigest JSON round-trip
    block = build_reactive_override_block([WatchResult(digest=cal_reactive)])
    assert "商业/推广标记" in block
    assert "95%" in block
    restored = VideoDigest.from_json(cal_reactive.to_json())
    assert restored.is_sponsored is True
    assert restored.sponsored_ratio == pytest.approx(0.95)
    assert restored.is_pure_ad is False


# ---------------------------------------------------------------------------
# 2. Integration: `search_watched("")` Recent Recall vs Reactive Sponsored
#    (`is_sponsored=True, is_pure_ad=False`) & Proactive Pure-Ad (`is_pure_ad=True`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_watched_recency_shows_reactive_sponsored_and_filters_proactive_pure_ad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end integration boundary between reactive/proactive ad split and `search_watched("")`:
    1. User-requested sponsored video (`is_sponsored=True, is_pure_ad=False`) is persisted as
       `watched` and returned by `search_watched("")` / `list_history(..., require_content=True)`.
    2. Proactively browsed pure-ad (`is_pure_ad=True`) is rejected by proactive flow AND filtered
       out by `require_content=True` even if a `state='watched'` row carries `is_pure_ad=True`
       or `mode_used='pure_ad_skipped'`.
    3. A video previously rejected as proactive pure-ad (`keep_rejected=True`, `state='skipped'`)
       upgrades cleanly to visible `watched` when later requested reactively by a user.
    """
    from tests.test_main_v1_3_0 import _DummyContext, _DummyEvent, _load_main_with_stubs

    fake_mp4 = tmp_path / "sponsored_recency.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    fake_frame = tmp_path / "sponsored_recency_f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")

    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: _async_val([fake_frame]),
    )
    monkeypatch.setattr(
        understand_mod,
        "extract_audio_track",
        lambda *_a, **_kw: _async_val(None),
    )

    prov = _StubVlmProvider(pid="vlm_recency_ad", model="qwen2.5-vl-72b-instruct")

    async def _fake_llm(**kwargs: Any) -> Any:
        prompt = str(kwargs.get("prompt") or "")
        if "BV1UpgAd0003" in prompt or "便携咖啡机" in prompt:
            summary = "博主测评便携意式咖啡机并给出粉丝专属优惠券。"
        else:
            summary = "博主开箱展示星光数码降噪耳机，讲解降噪模式并附带置顶领券信息。"
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": summary,
                    "visual_highlights": ["[帧1] 桌面开箱近景展示产品本体"],
                    "spoken_points": ["实测核心功能", "置顶评论有粉丝专属优惠码"],
                    "mood_and_bgm": "轻快评测节奏",
                    "audio_status": "inaudible",
                    "visual_observed": True,
                    "is_sponsored": True,
                    "sponsored_ratio": 0.88,
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=220),
        )

    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "recency_ad_data")
    ctx = _DummyContext()
    ctx.get_all_providers = lambda: [prov]  # type: ignore[attr-defined]
    ctx.get_using_provider = lambda **_kw: prov  # type: ignore[attr-defined]
    ctx.get_provider_by_id = lambda pid: prov if pid == prov._pid else None  # type: ignore[attr-defined]
    ctx.llm_generate = _fake_llm  # type: ignore[attr-defined]

    plugin = main_mod.VideoWatchPlugin(
        ctx,
        {
            "understanding": {
                "vision_provider_id": prov._pid,
                "enable_ad_filter": True,
                "try_native_video": False,
                "try_native_audio": False,
                "use_stt_fallback": False,
            },
            "memory": {
                "enable_embedding_search": False,
                "keep_rejected_digests": True,
            },
            "proactive": {"auto_browse_enabled": False},
        },
    )
    await plugin.initialize()
    try:
        assert plugin.store is not None
        assert plugin.reactive is not None

        media_map: dict[str, VideoMedia] = {
            "BV1SponRec01": _make_pure_ad_media("BV1SponRec01"),
            "BV1ProAd0002": _make_pure_ad_media("BV1ProAd0002"),
            "BV1UpgAd0003": VideoMedia(
                platform="bilibili",
                media_id="BV1UpgAd0003",
                bvid="BV1UpgAd0003",
                title="便携咖啡机带货开箱",
                desc="置顶评论领券下单",
                duration_ms=65_000,
                author=VideoAuthor(uid="9003", nickname="咖啡带货UP"),
                lowbr_video_urls=["https://example.invalid/upg_ad.mp4"],
                subtitles=list(_make_pure_ad_media("BV1UpgAd0003").subtitles),
            ),
        }
        media_map["BV1SponRec01"].title = "用户点播：星光降噪耳机开箱"
        media_map["BV1ProAd0002"].title = "主动刷到的数码好物开箱分享"

        class _StubBili:
            async def resolve_ref(self, ref: MediaRef | str) -> MediaRef:
                assert isinstance(ref, MediaRef)
                return ref

            async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
                return media_map[ref.media_id]

            async def download_video(self, _media: VideoMedia, dst: Path, **_kw: Any) -> Path:
                dst.write_bytes(fake_mp4.read_bytes())
                return dst

        plugin.reactive.bili_http_client = _StubBili()  # type: ignore[assignment]
        ev = _DummyEvent()

        # 1) User-requested sponsored video -> reactive full understanding (is_sponsored=True, is_pure_ad=False)
        res_reactive = await plugin.reactive.watch_ref(
            "https://www.bilibili.com/video/BV1SponRec01",
            source_channel="reactive",
            collect_thumbs=False,
        )
        assert res_reactive.digest.is_sponsored is True
        assert res_reactive.digest.is_pure_ad is False
        assert res_reactive.digest.cacheable is True
        assert "降噪耳机" in res_reactive.digest.summary

        # 2) Proactively browsed pure ad -> skipped & rejected (is_pure_ad=True, state='skipped')
        res_proactive = await plugin.reactive.watch_ref(
            "https://www.bilibili.com/video/BV1ProAd0002",
            source_channel="proactive",
            collect_thumbs=False,
        )
        assert res_proactive.digest.is_pure_ad is True
        assert res_proactive.digest.is_sponsored is True
        assert res_proactive.digest.mode_used == "pure_ad_skipped"
        assert res_proactive.digest.cacheable is False

        # 3) Proactive skips BV1UpgAd0003 first (kept as state='skipped') -> invisible in search_watched("")
        res_upg_pro = await plugin.reactive.watch_ref(
            "https://www.bilibili.com/video/BV1UpgAd0003",
            source_channel="proactive",
            collect_thumbs=False,
        )
        assert res_upg_pro.digest.is_pure_ad is True
        out_before_upg = await plugin.search_watched(ev, "", top_k=10)
        assert "用户点播：星光降噪耳机开箱" in out_before_upg
        assert "便携咖啡机带货开箱" not in out_before_upg
        assert "主动刷到的数码好物开箱分享" not in out_before_upg

        # 4) User later explicitly watches BV1UpgAd0003 -> upgrades from 'skipped' to visible 'watched'
        res_upg_react = await plugin.reactive.watch_ref(
            "https://www.bilibili.com/video/BV1UpgAd0003",
            source_channel="reactive",
            collect_thumbs=False,
        )
        assert res_upg_react.digest.is_sponsored is True
        assert res_upg_react.digest.is_pure_ad is False
        assert "便携意式咖啡机" in res_upg_react.digest.summary

        # 5) Also inject two newer forced `state='watched'` pure-ad rows (one via `is_pure_ad=True`
        #    with non-empty summary & normal mode_used, one via `mode_used='pure_ad_skipped'`)
        #    to prove `require_content=True` filters BOTH forms strictly.
        base_ts = 1_950_000_000.0
        forced_flag_ad = VideoDigest(
            platform="bilibili",
            media_id="BV1ForceAd04",
            media_key="bilibili:BV1ForceAd04",
            author_name="强制纯广UP",
            title_or_desc="强制入库纯广告标记视频",
            share_url="https://www.bilibili.com/video/BV1ForceAd04",
            summary="不应出现在近期回溯中的纯广告摘要",
            mode_used="keyframes",
            confidence="high",
            is_pure_ad=True,
            is_sponsored=True,
        )
        forced_mode_ad = VideoDigest(
            platform="bilibili",
            media_id="BV1ForceAd05",
            media_key="bilibili:BV1ForceAd05",
            author_name="强制模式UP",
            title_or_desc="强制入库纯广告模式视频",
            share_url="https://www.bilibili.com/video/BV1ForceAd05",
            summary="不应出现在近期回溯中的模式跳过摘要",
            mode_used="pure_ad_skipped",
            confidence="low",
            is_pure_ad=False,
            is_sponsored=True,
        )
        async with plugin.store._lock:
            conn = plugin.store._require_conn()
            await conn.execute(
                "UPDATE videos SET updated_at = ? WHERE media_key = ?",
                (base_ts + 10.0, "bilibili:BV1SponRec01"),
            )
            await conn.execute(
                "UPDATE videos SET updated_at = ? WHERE media_key = ?",
                (base_ts + 20.0, "bilibili:BV1UpgAd0003"),
            )
            for idx, d_ad in enumerate((forced_flag_ad, forced_mode_ad), start=1):
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO videos
                    (media_key, platform, media_id, state, title, desc, author_name,
                     mode_used, digest_json, created_at, updated_at)
                    VALUES (?, 'bilibili', ?, 'watched', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d_ad.media_key,
                        d_ad.media_id,
                        d_ad.title_or_desc,
                        d_ad.title_or_desc,
                        d_ad.author_name,
                        d_ad.mode_used,
                        d_ad.to_json(),
                        base_ts + 100.0 + idx,
                        base_ts + 100.0 + idx,
                    ),
                )
            await conn.commit()

        # Store-level `list_history(require_content=True)` check
        hist = await plugin.store.list_history(
            limit=10,
            order_by="recent",
            states=("watched", "shared"),
            require_content=True,
        )
        hist_keys = [row["media_key"] for row in hist]
        assert hist_keys == ["bilibili:BV1UpgAd0003", "bilibili:BV1SponRec01"]

        # Tool-level `search_watched("")` and generic recency phrase check
        for q in ("", "最近看了什么"):
            out = await plugin.search_watched(ev, q, top_k=10)
            assert "最近看过的视频记录" in out
            assert "便携咖啡机带货开箱" in out
            assert "用户点播：星光降噪耳机开箱" in out
            assert out.index("便携咖啡机带货开箱") < out.index("用户点播：星光降噪耳机开箱")
            assert "主动刷到的数码好物开箱分享" not in out
            assert "强制入库纯广告标记视频" not in out
            assert "强制入库纯广告模式视频" not in out

        # Keyword search also recalls reactive sponsored video cleanly
        kw_out = await plugin.search_watched(ev, "降噪耳机", top_k=5)
        assert "用户点播：星光降噪耳机开箱" in kw_out
        assert "主动刷到的数码好物开箱分享" not in kw_out
    finally:
        await plugin.terminate()



# ---------------------------------------------------------------------------
# 3. Generalized JEV/DecisionProvider Ad-Filter, Structured `visual_observed`,
#    Pass-1 JSON Hitchhike, Safety Valves & Title-Only Pure-Ad Exemption
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ad_filter_generalized_to_jev_systemone_with_adaptive_16q_merging() -> None:
    """`filter_sponsored_segments_async` unlocks JEV/SystemOne (16-q cap) & generic
    non-paid DecisionProviders, adaptively merging long transcripts into 1 single call."""
    from tests.test_gd2_multimodal_and_adfilter import (
        _FakeDecisionProvider,
        _HostBooleanAns,
        _fake_runtime_types,
    )
    from video_watch.decision_client import AstrBotDecisionClient
    from video_watch.media.ad_filter import filter_sponsored_segments_async

    # 60-line transcript with an embedded mid-roll sponsor read (lines 25..34)
    lines: list[str] = []
    for i in range(60):
        if 25 <= i < 35:
            lines.append(f"[{i:02d}:00] 今天特别感谢某品牌旗舰耳机的赞助，大家去评论区置顶领券下单立减")
        else:
            lines.append(f"[{i:02d}:00] 接下来我们继续拆解第{i}段古典钢琴织体和声进行")

    rtypes = _fake_runtime_types()

    def _jev_handler(questions: dict[str, Any], state: dict[str, Any], _req: Any) -> dict[str, Any]:
        transcript = str(state.get("transcript") or "")
        seg_blocks: dict[str, str] = {}
        for raw_ln in transcript.splitlines():
            if raw_ln.startswith("[seg_") and "]" in raw_ln:
                tag, _, body = raw_ln.partition("]")
                seg_blocks[tag[1:]] = body
        out: dict[str, Any] = {}
        for qkey in questions:
            seg_id = qkey.removesuffix("_is_ad")
            is_ad = "特别感谢某品牌旗舰耳机" in seg_blocks.get(seg_id, "")
            out[qkey] = _HostBooleanAns(probability=0.95 if is_ad else 0.03)
        return out

    s1_prov = _FakeDecisionProvider(
        "starbridge-jev",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=_jev_handler,
    )
    dc_s1 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="starbridge-jev"),
        runtime_types=rtypes,
        mock_providers=[s1_prov],
    )

    res = await filter_sponsored_segments_async(
        lines,
        title="肖邦夜曲织体分析",
        desc="纯音乐拉片",
        decision_client=dc_s1,
    )
    assert res.source == "decision"
    assert res.is_pure_ad is False
    assert res.removed_count >= 10
    assert len(s1_prov.calls) == 1  # Single batched JEV call!
    assert len(s1_prov.calls[0]["questions"]) <= 16  # Respected 16-q JEV cap via adaptive window merging
    assert all("旗舰耳机" not in ln for ln in res.lines)
    assert any("古典钢琴织体" in ln for ln in res.lines)

    # Generic non-paid DecisionProvider also works cleanly (`source="decision"`)
    gen_prov = _FakeDecisionProvider(
        "local-fast-dec",
        ptype="fast_local_decision",
        model="local-classifier-v1",
        supports_multimodal=False,
        handler=_jev_handler,
    )
    dc_gen = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="local-fast-dec"),
        runtime_types=rtypes,
        mock_providers=[gen_prov],
    )
    res_gen = await filter_sponsored_segments_async(
        lines[:12],
        title="肖邦夜曲织体分析",
        decision_client=dc_gen,
    )
    assert res_gen.source == "decision"
    assert len(gen_prov.calls) == 1


def test_structured_visual_observed_replaces_wordlist_bloat_and_narrow_fallback_works() -> None:
    """`visual_observed` bool drives refusal detection with zero wordlist false positives on clean JSON;
    removed bloated `_VISION_REFUSAL_MARKERS` / `_MIXED_PROSE_BLIND_RE` / duplicate affinity tables."""
    from video_watch.media.understand import detect_vision_refusal, parse_digest_response
    from video_watch.models import normalize_persona_affinity

    # Bloated static wordlists / duplicate tables are gone
    assert not hasattr(understand_mod, "_VISION_REFUSAL_MARKERS")
    assert not hasattr(understand_mod, "_MIXED_PROSE_BLIND_RE")
    assert not hasattr(understand_mod, "_AFFINITY_DISLIKE_CN")

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1VisObs001",
        bvid="BV1VisObs001",
        title="评测：为什么旧模型老说看不到图片",
        duration_ms=45_000,
    )

    # 1) Clean JSON with `visual_observed: true` -> NO false positive even when summary quotes refusal text!
    raw_ok = json.dumps(
        {
            "summary": "UP主现场演示了为什么某老旧中转站会让模型输出「看不到图片、无法查看视频」",
            "visual_highlights": ["[画面] 屏幕左侧展示报错日志截图"],
            "visual_observed": True,
            "is_sponsored": False,
            "sponsored_ratio": 0.0,
            "persona_affinity": "like",
        },
        ensure_ascii=False,
    )
    assert detect_vision_refusal(raw_ok, expect_visual=True) is None
    d_ok = parse_digest_response(
        raw_ok,
        media,
        mode_used="native_video_gemini",
        confidence="high",
        analysis_depth="normal",
        provider_id="p1",
    )
    assert d_ok.visual_observed is True
    assert d_ok.confidence == "high"
    assert d_ok.cacheable is True
    assert d_ok.persona_affinity == "like"

    # 2) Structured `visual_observed: false` -> detected immediately & downgraded to non-cacheable metadata_only
    raw_blind = json.dumps(
        {
            "summary": "根据标题推测这是一个测评视频",
            "visual_highlights": [],
            "visual_observed": False,
        },
        ensure_ascii=False,
    )
    assert detect_vision_refusal(raw_blind, expect_visual=True) == "structured_visual_not_observed"
    d_blind = parse_digest_response(
        raw_blind,
        media,
        mode_used="native_video_gemini",
        confidence="high",
        analysis_depth="normal",
        provider_id="p1",
    )
    assert d_blind.visual_observed is False
    assert d_blind.confidence == "metadata_only"
    assert d_blind.cacheable is False

    # 3) Non-JSON degraded plain-text refusal still caught by narrow fallback regex
    assert detect_vision_refusal("抱歉，我无法查看视频画面，只能根据标题推测。", expect_visual=True) == "non_json_refusal"
    assert detect_vision_refusal("Sorry, as an AI text model I cannot watch videos.", expect_visual=True) == "non_json_refusal"

    # 4) Legacy JSON (no visual_observed & empty visual_highlights) quoting blind refusal
    raw_legacy = json.dumps({"summary": "无法看到画面，仅根据标题推测内容"}, ensure_ascii=False)
    assert detect_vision_refusal(raw_legacy, expect_visual=True) == "legacy_json_refusal"
    d_legacy = parse_digest_response(
        raw_legacy,
        media,
        mode_used="native_video_openai",
        confidence="high",
        analysis_depth="standard",
        provider_id="p1",
    )
    assert d_legacy.confidence == "metadata_only"
    assert d_legacy.cacheable is False

    # 5) SSOT `normalize_persona_affinity`: strict enum + negative-before-positive legacy safety
    assert normalize_persona_affinity("love") == "love"
    assert normalize_persona_affinity("DISLIKE") == "dislike"
    assert normalize_persona_affinity("不喜欢") == "dislike"
    assert normalize_persona_affinity("超爱") == "love"
    assert understand_mod._parse_persona_affinity("strongly-like") == "love"
    assert understand_mod._parse_persona_affinity("not interested") == "dislike"


@pytest.mark.asyncio
async def test_pass1_json_is_sponsored_hitchhike_proactive_vs_reactive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass-1 VLM JSON `is_sponsored` + `sponsored_ratio >= 0.65` on an unsubtitled video
    promotes `is_pure_ad=True` ONLY for proactive watches (`allow_pure_ad_skip=True`),
    never for reactive watches (`allow_pure_ad_skip=False`) and never for exempt review titles."""
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiProvider,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )

    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "unsub_ad.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )

    ad_json = json.dumps(
        {
            "summary": "整条视频全屏展示某品牌电动牙刷折扣海报与下单口令",
            "visual_highlights": ["[画面] 全程轮播商品价格和领券二维码"],
            "audio_status": "speech",
            "visual_observed": True,
            "is_sponsored": True,
            "sponsored_ratio": 0.90,
            "persona_affinity": "dislike",
        },
        ensure_ascii=False,
    )
    prov = _FakeGeminiProvider(
        "gem_hitch",
        lambda **_kw: _async_val(_FakeGeminiResult([(ad_json, False)], tokens=300)),
    )
    engine = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig(provider_id="gem_hitch"))

    # Unsubtitled pure-ad video
    media_ad = VideoMedia(
        platform="bilibili",
        media_id="BV1HitchAd01",
        bvid="BV1HitchAd01",
        title="限时福利分享",
        duration_ms=40_000,
    )

    # Proactive watch -> Pass-1 JSON hitchhike promotes `is_pure_ad=True, cacheable=False`
    d_pro = await engine.understand(media_ad, local_video_path=fake_mp4, allow_pure_ad_skip=True)
    assert d_pro.is_sponsored is True
    assert d_pro.sponsored_ratio == pytest.approx(0.90)
    assert d_pro.is_pure_ad is True
    assert d_pro.cacheable is False

    # Reactive watch -> NEVER promotes `is_pure_ad=True`; keeps full cacheable digest + neutral tag
    d_react = await engine.understand(media_ad, local_video_path=fake_mp4, allow_pure_ad_skip=False)
    assert d_react.is_sponsored is True
    assert d_react.sponsored_ratio == pytest.approx(0.90)
    assert d_react.is_pure_ad is False
    assert d_react.cacheable is True

    # Exempt review/unboxing title -> even proactive does NOT flip to `is_pure_ad`
    media_review = VideoMedia(
        platform="bilibili",
        media_id="BV1HitchRev1",
        bvid="BV1HitchRev1",
        title="真实开箱评测：旗舰电动牙刷横评",
        duration_ms=40_000,
    )
    d_rev = await engine.understand(media_review, local_video_path=fake_mp4, allow_pure_ad_skip=True)
    assert d_rev.is_sponsored is True
    assert d_rev.is_pure_ad is False


@pytest.mark.asyncio
async def test_finalize_respects_ad_filter_safety_valve_and_skips_pass2_on_pass1_pure_ad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Pass-1 ad safety valves and Pass-2 skip behavior:
    1) Short-text ad_filter safety valve (`pre_ad.is_pure_ad=False, removed_ratio=1.0`)
       and Tier-3 STT safety valve MUST NEVER override VLM's video-level judgment to flip `is_pure_ad=True`.
    2) When Pass-1 VLM already classifies proactive video as pure ad (`sponsored_ratio >= 0.65`),
       Pass-2 taste refinement MUST be skipped (0 calls) and `should_share_qq`/`worth_companion_memory`
       MUST be False.
    """
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiProvider,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )

    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "outro_ad.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )

    # Case A: 60s visual video with ONLY 1 short 25-char outro ad subtitle (<60 chars, 1 segment).
    # DecisionProvider `ad_filter` flags that 1 line (`removed_ratio=1.0`), safety valve keeps `is_pure_ad=False`.
    def _safety_valve_ad_handler(
        questions: dict[str, Any], _s: Any, _r: Any
    ) -> dict[str, Any]:
        return {
            q: _HostBooleanAns(probability=0.95 if q.endswith("_is_ad") else 0.05)
            for q in questions
        }

    dec_safety_prov = _FakeDecisionProvider(
        "dec_safety",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=_safety_valve_ad_handler,
    )
    dc_safety = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="dec_safety"),
        runtime_types=_fake_runtime_types(),
        mock_providers=[dec_safety_prov],
    )
    media_visual_outro = VideoMedia(
        platform="bilibili",
        media_id="BV1OutroSafe1",
        bvid="BV1OutroSafe1",
        title="绝美雪山延时摄影",
        duration_ms=60_000,
        subtitles=["[00:55] 评论区置顶领券下单立减"],
    )
    vlm_ok_json = json.dumps(
        {
            "summary": "整条视频是震撼的雪山日照金山延时摄影，仅结尾带了一句口播提示。",
            "visual_highlights": ["[画面] 金色晨光照亮雪山峰顶"],
            "audio_status": "music",
            "visual_observed": True,
            "is_sponsored": False,
            "sponsored_ratio": 0.05,
        },
        ensure_ascii=False,
    )
    prov_ok = _FakeGeminiProvider(
        "gem_outro",
        lambda **_kw: _async_val(_FakeGeminiResult([(vlm_ok_json, False)], tokens=250)),
    )
    eng_ok = VideoUnderstandingEngine(
        _FakeContext([prov_ok]),
        WatchConfig(provider_id="gem_outro", enable_ad_filter=True),
        decision_client=dc_safety,
    )
    d_safe = await eng_ok.understand(
        media_visual_outro, local_video_path=fake_mp4, allow_pure_ad_skip=True
    )
    assert d_safe.is_pure_ad is False
    assert d_safe.cacheable is True
    assert d_safe.is_sponsored is True  # neutral metadata preserved
    assert (d_safe.sponsored_ratio or 0.0) < 0.65

    # Case A2: Same safety-valve protection on Tier-3 STT path (`stt_ad.removed_ratio=1.0, is_pure_ad=False`)
    fake_frame = tmp_path / "f_stt.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32 + b"\xff\xd9")
    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: _async_val([fake_frame]),
    )
    monkeypatch.setattr(
        understand_mod,
        "extract_audio_track",
        lambda *_a, **_kw: _async_val(tmp_path / "a.mp3"),
    )
    (tmp_path / "a.mp3").write_bytes(b"ID3" + b"\x00" * 32)
    media_no_sub = VideoMedia(
        platform="bilibili",
        media_id="BV1SttSafe01",
        bvid="BV1SttSafe01",
        title="航拍风景大片",
        duration_ms=60_000,
    )
    eng_stt = VideoUnderstandingEngine(
        _FakeContext([prov_ok]),
        WatchConfig(
            provider_id="gem_outro",
            enable_ad_filter=True,
            enable_native_video=False,
            enable_native_audio=False,
            use_stt_fallback=True,
        ),
        decision_client=dc_safety,
    )
    monkeypatch.setattr(
        eng_stt,
        "_try_stt_transcribe",
        lambda *_a, **_kw: _async_val("置顶评论领券下单立减"),
    )
    d_stt_safe = await eng_stt.understand(
        media_no_sub, local_video_path=fake_mp4, allow_pure_ad_skip=True
    )
    assert d_stt_safe.is_pure_ad is False
    assert d_stt_safe.cacheable is True
    assert d_stt_safe.is_sponsored is True
    assert (d_stt_safe.sponsored_ratio or 0.0) < 0.65

    # Case B: Pass-1 VLM returns pure ad (`sponsored_ratio=0.90`) on proactive watch ->
    # MUST promote BEFORE `_maybe_refine_taste`, make 0 Pass-2 calls, and clear share/memory flags!
    pass2_calls = 0

    def _taste_handler(_q: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        nonlocal pass2_calls
        pass2_calls += 1
        return {
            "persona_affinity": _HostChoiceAns(choice="love", probability=0.9, probabilities={"love": 0.9}),
            "calibrated_score": _HostScoreAns(score=9.0, legend={}, probabilities={}),
            "is_commercial_ad": _HostBooleanAns(probability=0.05),
            "should_share_qq": _HostBooleanAns(probability=0.95),
            "worth_companion_memory": _HostBooleanAns(probability=0.95),
        }

    dec_prov = _FakeDecisionProvider(
        "dec_taste",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=False,
        handler=_taste_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="dec_taste"),
        runtime_types=_fake_runtime_types(),
        mock_providers=[dec_prov],
    )
    ad_vlm_json = json.dumps(
        {
            "summary": "全片口播推销某品牌净水器折扣链接",
            "visual_highlights": ["[画面] 全程展示净水器价格标签"],
            "audio_status": "speech",
            "visual_observed": True,
            "is_sponsored": True,
            "sponsored_ratio": 0.90,
        },
        ensure_ascii=False,
    )
    prov_ad = _FakeGeminiProvider(
        "gem_ad",
        lambda **_kw: _async_val(_FakeGeminiResult([(ad_vlm_json, False)], tokens=200)),
    )
    eng_ad = VideoUnderstandingEngine(
        _FakeContext([prov_ad]),
        WatchConfig(provider_id="gem_ad", enable_ad_filter=True),
        decision_client=dc,
    )
    d_pure = await eng_ad.understand(
        media_no_sub, local_video_path=fake_mp4, allow_pure_ad_skip=True
    )
    assert d_pure.is_pure_ad is True
    assert d_pure.cacheable is False
    assert d_pure.should_share_qq is False
    assert d_pure.worth_companion_memory is False
    assert pass2_calls == 0


@pytest.mark.asyncio
async def test_proactive_pass1_pure_ad_promotion_uses_title_not_desc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desc containing '商业推广/广告' must NEVER exempt a pure-ad video from Pass-1 promotion;
    only an exempt keyword in `media.title` itself (e.g. ad critique/review) exempts it."""
    fake_mp4 = tmp_path / "desc_promo.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    fake_frame = tmp_path / "desc_promo_f1.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")

    monkeypatch.setattr(
        understand_mod,
        "extract_hybrid_keyframes",
        lambda *_a, **_kw: _async_val([fake_frame]),
    )
    monkeypatch.setattr(
        understand_mod,
        "extract_audio_track",
        lambda *_a, **_kw: _async_val(None),
    )

    taste_calls = 0

    async def _fake_llm(**kwargs: Any) -> Any:
        nonlocal taste_calls
        prompt = str(kwargs.get("prompt") or "")
        if "二次" in prompt or "打分" in prompt or "self_score" in prompt and "已看完" in prompt:
            taste_calls += 1
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "全程推销某品牌防晒霜并引导置顶领券下单。",
                    "visual_highlights": ["[帧1] 主播手持防晒霜瓶身展示卖点"],
                    "audio_status": "inaudible",
                    "visual_observed": True,
                    "is_sponsored": True,
                    "sponsored_ratio": 0.95,
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=180),
        )

    prov = _StubVlmProvider(pid="vlm_desc_ad", model="qwen2.5-vl-72b-instruct")
    ctx = types.SimpleNamespace(
        get_all_providers=lambda: [prov],
        get_using_provider=lambda **_kw: prov,
        get_provider_by_id=lambda pid: prov if pid == prov._pid else None,
        llm_generate=_fake_llm,
    )
    engine = VideoUnderstandingEngine(
        ctx,
        WatchConfig(
            provider_id=prov._pid,
            enable_ad_filter=True,
            enable_native_video=False,
            enable_native_audio=False,
            use_stt_fallback=False,
        ),
    )

    # 1) Innocent title + desc containing "商业推广" -> MUST promote to is_pure_ad=True!
    media_desc_promo = VideoMedia(
        platform="bilibili",
        media_id="BV1DescAd001",
        bvid="BV1DescAd001",
        title="夏日好物分享",
        desc="本视频为XX品牌商业推广，评论区领券下单立减",
        duration_ms=60_000,
        author=VideoAuthor(uid="9101", nickname="好物博主"),
        subtitles=[],
    )
    d_ad = await engine.understand(
        media_desc_promo,
        local_video_path=fake_mp4,
        allow_pure_ad_skip=True,
    )
    assert d_ad.is_pure_ad is True
    assert d_ad.cacheable is False
    assert d_ad.should_share_qq is False
    assert d_ad.worth_companion_memory is False
    assert taste_calls == 0

    # 2) Exempt keyword genuinely in `media.title` -> MUST NOT promote to is_pure_ad=True!
    media_exempt_title = VideoMedia(
        platform="bilibili",
        media_id="BV1ExAd00002",
        bvid="BV1ExAd00002",
        title="年度创意广告赏析与拆解",
        desc="看看大牌广告的镜头语言",
        duration_ms=60_000,
        author=VideoAuthor(uid="9102", nickname="影视拆解UP"),
        subtitles=[],
    )
    d_exempt = await engine.understand(
        media_exempt_title,
        local_video_path=fake_mp4,
        allow_pure_ad_skip=True,
    )
    assert d_exempt.is_pure_ad is False
    assert d_exempt.is_sponsored is True
    assert d_exempt.cacheable is True
