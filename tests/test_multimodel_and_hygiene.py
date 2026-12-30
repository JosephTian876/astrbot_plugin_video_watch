"""Tests for multi-model video understanding, reactive/proactive ad split, and ad-filter hygiene."""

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


# ---------------------------------------------------------------------------
# 4. 3-Wire OpenAI Video Negotiation, 256-Slot Endpoint LRU, Silent-Drop
#    Sentinel, Non-Gemini Native Video Unlock, Long-Timeout Unshackling & Files API
# ---------------------------------------------------------------------------




class _WireStatusError(RuntimeError):
    def __init__(self, msg: str, status_code: int) -> None:
        super().__init__(msg)
        self.status_code = status_code


def _make_oai_chat_provider(
    pid: str,
    *,
    model: str,
    create_fn: Any,
    modalities: Any = None,
    api_base: str = "",
    extra_cfg: dict[str, Any] | None = None,
) -> Any:
    cfg: dict[str, Any] = {"id": pid, "type": "openai_chat_completion", "model": model}
    if modalities is not None:
        cfg["modalities"] = modalities
    if api_base:
        cfg["api_base"] = api_base
    if extra_cfg:
        cfg.update(extra_cfg)
    return types.SimpleNamespace(
        provider_config=cfg,
        meta=lambda: types.SimpleNamespace(id=pid, type="openai_chat_completion", model=model),
        get_model=lambda: model,
        client=types.SimpleNamespace(
            base_url=api_base or None,
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create_fn)),
        ),
    )


def _make_oai_responses_provider(
    pid: str,
    *,
    model: str,
    create_fn: Any,
    api_base: str = "https://ark.cn-beijing.volces.com/api/v3/responses",
) -> Any:
    cfg: dict[str, Any] = {
        "id": pid,
        "type": "openai_responses",
        "model": model,
        "api_base": api_base,
        "use_responses_api": True,
    }
    return types.SimpleNamespace(
        provider_config=cfg,
        meta=lambda: types.SimpleNamespace(id=pid, type="openai_responses", model=model),
        get_model=lambda: model,
        client=types.SimpleNamespace(
            base_url=api_base,
            responses=types.SimpleNamespace(create=create_fn),
        ),
    )


@pytest.mark.asyncio
async def test_three_wire_negotiation_responses_input_video_and_explicit_override() -> None:
    """Responses API defaults to `input_video`, falls back cleanly, and explicit `video_wire_format` pins the wire."""
    from video_watch.media.understand import (
        OPENAI_VIDEO_WIRE_IMAGE_URL,
        OPENAI_VIDEO_WIRE_INPUT_VIDEO,
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        is_openai_compat_video_provider,
        resolve_default_openai_video_wire,
    )

    # 1) Responses API provider -> defaults to input_video and succeeds cleanly
    resp_seen: list[dict[str, Any]] = []

    async def _resp_create(**kwargs: Any) -> Any:
        media_part = kwargs["input"][0]["content"][1]
        resp_seen.append(dict(media_part))
        return types.SimpleNamespace(
            output_text=json.dumps(
                {
                    "summary": "豆包 Responses API input_video 解析成功",
                    "visual_highlights": ["[画面] 吉他独奏特写"],
                    "audio_status": "speech",
                    "visual_observed": True,
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(input_tokens=4200, output_tokens=120, total_tokens=4320),
        )

    ark_resp = _make_oai_responses_provider(
        "ark/doubao-seed",
        model="doubao-seed-1-6-250615",
        create_fn=_resp_create,
    )
    assert is_openai_compat_video_provider(ark_resp) is True
    assert resolve_default_openai_video_wire(ark_resp) == OPENAI_VIDEO_WIRE_INPUT_VIDEO

    engine = VideoUnderstandingEngine(types.SimpleNamespace(), WatchConfig())
    text, tokens = await engine._call_openai_compat_video(
        ark_resp, _FAKE_MP4_BYTES, "请看视频", max_output_tokens=2048
    )
    assert "input_video 解析成功" in text
    assert tokens == 4320
    assert len(resp_seen) == 1
    assert resp_seen[0]["type"] == "input_video"
    assert resp_seen[0]["video_url"].startswith("data:video/mp4;base64,")

    # 2) Chat completions Volcengine Ark provider rejecting video_url -> falls back to input_video -> caches!
    ark_chat_wires: list[str] = []

    async def _ark_chat_create(**kwargs: Any) -> Any:
        part = kwargs["messages"][1]["content"][1]
        ark_chat_wires.append(part["type"])
        if part["type"] == "video_url":
            raise _WireStatusError("Error code: 400 - unsupported type video_url, expected input_video", 400)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {"summary": "Ark input_video 成功", "visual_observed": True},
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=3600, total_tokens=3700),
        )

    ark_chat = _make_oai_chat_provider(
        "ark/chat",
        model="doubao-seed-1-6-250615",
        api_base="https://ark.cn-beijing.volces.com/api/v3",
        create_fn=_ark_chat_create,
    )
    text2, _ = await engine._call_openai_compat_video(
        ark_chat, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048
    )
    assert "Ark input_video 成功" in text2
    assert ark_chat_wires == ["video_url", "input_video"]

    # Second call hits endpoint-aware LRU cache -> direct input_video!
    ark_chat_wires.clear()
    await engine._call_openai_compat_video(
        ark_chat, _FAKE_MP4_BYTES, "看第二条", max_output_tokens=2048
    )
    assert ark_chat_wires == ["input_video"]

    # 3) Explicit `video_wire_format` override pins exact wire without silent switching
    pinned_wires: list[str] = []

    async def _pinned_create(**kwargs: Any) -> Any:
        pinned_wires.append(kwargs["messages"][1]["content"][1]["type"])
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps({"summary": "pinned ok", "visual_observed": True})
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=2500, total_tokens=2600),
        )

    gem_proxy = _make_oai_chat_provider(
        "proxy/gem",
        model="gemini-2.5-flash",
        create_fn=_pinned_create,
    )
    cfg_pinned = WatchConfig.from_mapping({"understanding": {"video_wire_format": "input_video"}})
    assert cfg_pinned.video_wire_format == OPENAI_VIDEO_WIRE_INPUT_VIDEO
    eng_pinned = VideoUnderstandingEngine(types.SimpleNamespace(), cfg_pinned)
    await eng_pinned._call_openai_compat_video(
        gem_proxy, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048
    )
    assert pinned_wires == [OPENAI_VIDEO_WIRE_INPUT_VIDEO]

    # Schema default & invalid normalization
    cfg_bad = WatchConfig.from_mapping({"understanding": {"video_wire_format": "invalid_wire"}})
    assert cfg_bad.video_wire_format == "auto"
    assert OPENAI_VIDEO_WIRE_IMAGE_URL == "image_url"
    assert OPENAI_VIDEO_WIRE_VIDEO_URL == "video_url"


@pytest.mark.asyncio
async def test_prompt_tokens_silent_drop_sentinel_retries_alternate_wire_and_caches() -> None:
    """HTTP 200 with suspiciously low `prompt_tokens` triggers one alternate-wire retry and caches winner."""
    from video_watch.media.understand import (
        OPENAI_VIDEO_WIRE_IMAGE_URL,
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        estimate_text_prompt_tokens,
        is_silent_video_drop,
    )

    assert is_silent_video_drop(None, system_prompt="sys", user_prompt="user") is False
    assert is_silent_video_drop(0, system_prompt="sys", user_prompt="user") is False
    est = estimate_text_prompt_tokens("系统规则" * 100, "视频标题" * 50)
    assert is_silent_video_drop(est + 10, system_prompt="系统规则" * 100, user_prompt="视频标题" * 50) is True
    assert is_silent_video_drop(est + 1500, system_prompt="系统规则" * 100, user_prompt="视频标题" * 50) is False

    seen_wires: list[str] = []

    async def _silent_drop_relay(**kwargs: Any) -> Any:
        wire = kwargs["messages"][1]["content"][1]["type"]
        seen_wires.append(wire)
        if wire == "video_url":
            # Relay silently dropped video_url -> HTTP 200 with tiny prompt_tokens!
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps({"summary": "仅凭标题瞎编的摘要"}, ensure_ascii=False)
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=45, total_tokens=90),
            )
        # Retry with image_url actually ingested the video -> high prompt_tokens!
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "summary": "真实看到了猫咪在键盘上踩出旋律的画面",
                                "visual_highlights": ["[画面] 橘猫踩过白色机械键盘"],
                                "visual_observed": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=3800, total_tokens=3950),
        )

    prov = _make_oai_chat_provider(
        "relay/silent-drop",
        model="custom-proxy-vlm",
        api_base="https://relay.example.invalid/v1",
        create_fn=_silent_drop_relay,
    )
    now = [1000.0]
    engine = VideoUnderstandingEngine(
        types.SimpleNamespace(),
        WatchConfig(),
        clock=lambda: now[0],
        openai_video_wire_cache_ttl_s=3600.0,
    )

    text1, tok1 = await engine._call_openai_compat_video(
        prov, _FAKE_MP4_BYTES, "请仔细观察视频内容", max_output_tokens=2048
    )
    assert "橘猫踩过白色机械键盘" in text1
    assert tok1 == 3950
    assert seen_wires == [OPENAI_VIDEO_WIRE_VIDEO_URL, OPENAI_VIDEO_WIRE_IMAGE_URL]

    # Subsequent call uses cached image_url directly (0 wasted silent-drop call)
    seen_wires.clear()
    text2, _ = await engine._call_openai_compat_video(
        prov, _FAKE_MP4_BYTES, "再看一条视频", max_output_tokens=2048
    )
    assert "橘猫" in text2
    assert seen_wires == [OPENAI_VIDEO_WIRE_IMAGE_URL]

    # After 6h/TTL expiry, entry expires cleanly
    now[0] += 3700.0
    assert (
        engine._get_cached_openai_video_wire(
            "relay/silent-drop",
            "custom-proxy-vlm",
            endpoint="https://relay.example.invalid/v1",
        )
        is None
    )


def test_non_gemini_native_video_modalities_and_custom_proxy_fail_open() -> None:
    """Mainstream non-Gemini video models get `video` modality and custom aliases fail-open."""
    from video_watch.media.understand import (
        infer_provider_modalities,
        is_openai_compat_video_provider,
        provider_supports_video,
    )

    for model in (
        "Qwen/Qwen2.5-VL-72B-Instruct",
        "qwen3-vl-30b-a3b",
        "doubao-1-5-vision-pro-32k",
        "doubao-seed-1-6-250615",
        "glm-4.5v",
        "glm-4v-plus",
        "glm-5v",
        "kimi-k2.5",
        "OpenGVLab/InternVL3-78B",
    ):
        for mods in (None, ["text", "image"]):
            prov = _make_oai_chat_provider("p", model=model, modalities=mods, create_fn=lambda **_k: None)
            inferred = infer_provider_modalities(prov)
            assert "video" in inferred, f"{model} (declared={mods}) missing video: {inferred}"
            assert provider_supports_video(prov) is True
            assert is_openai_compat_video_provider(prov) is True

    # Custom reverse-proxy alias with undeclared modalities fails open for Tier 1 probing
    for alias in ("my-custom-video-alias", "ep-20261229-abcde", "corp-gateway-v2"):
        prov = _make_oai_chat_provider("proxy", model=alias, modalities=None, create_fn=lambda **_k: None)
        assert provider_supports_video(prov) is True
        assert is_openai_compat_video_provider(prov) is True


@pytest.mark.asyncio
async def test_long_timeout_600s_unshackled_from_90s_hard_cap_and_preserves_thinking_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`request_timeout_s=600` + generous `understanding_timeout_s` allocates proportional >90s
    primary hop (not hard-clamped at 90s or 60s) while keeping `thinking_mode` untouched."""
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiProvider,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )

    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "long600.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )

    now = [100.0]
    seen_timeouts: list[float] = []

    async def _sim_wait_for(coro: Any, timeout: float | None = None) -> Any:
        eff = float(timeout or 0.0)
        seen_timeouts.append(eff)
        now[0] += 10.0
        return await coro

    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _sim_wait_for)

    ok_res = _FakeGeminiResult(
        [(json.dumps({"summary": "长超时完整理解成功", "visual_observed": True}), False)],
        tokens=500,
    )
    p_long = _FakeGeminiProvider("long_600", lambda **_kw: _async_val(ok_res))
    p_bak = _FakeGeminiProvider("bak_600", lambda **_kw: _async_val(ok_res))

    # Case 1: Long-video route with request_timeout_s=600 (watch_budget_s=585) and llm_timeout_s=300
    cfg = WatchConfig(
        provider_id="bak_600",
        long_video_provider_id="long_600",
        long_video_threshold_s=180,
        llm_timeout_s=300.0,
        thinking_mode="inherit",
    )
    assert cfg.thinking_mode == "inherit"
    engine = VideoUnderstandingEngine(_FakeContext([p_bak, p_long]), cfg, clock=lambda: now[0])
    media_long = VideoMedia(
        platform="bilibili",
        media_id="BV1Long60001",
        bvid="BV1Long60001",
        title="长视频测试",
        duration_ms=420_000,
    )
    d1 = await engine.understand(media_long, local_video_path=fake_mp4, watch_budget_s=585.0)
    assert d1.provider_id == "long_600"
    assert len(seen_timeouts) == 1
    assert seen_timeouts[0] == pytest.approx(300.0)  # Unshackled far above 90s!

    # Case 2: Standard route with request_timeout_s=600 (watch_budget_s=585) and llm_timeout_s=300
    seen_timeouts.clear()
    cfg_std = WatchConfig(
        provider_id="long_600",
        fallback_provider_ids=["bak_600"],
        llm_timeout_s=300.0,
        thinking_mode="inherit",
    )
    engine_std = VideoUnderstandingEngine(_FakeContext([p_long, p_bak]), cfg_std, clock=lambda: now[0])
    media_short = VideoMedia(
        platform="bilibili",
        media_id="BV1Short6001",
        bvid="BV1Short6001",
        title="普通视频测试",
        duration_ms=60_000,
    )
    d2 = await engine_std.understand(media_short, local_video_path=fake_mp4, watch_budget_s=585.0)
    assert d2.provider_id == "long_600"
    assert seen_timeouts[0] == pytest.approx(300.0)  # Unshackled far above 60s!


@pytest.mark.asyncio
async def test_gemini_files_api_avoids_base64_bloat_and_cleans_up_with_inline_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large video routes through Gemini Files API (upload -> poll -> generate -> delete),
    and gracefully falls back to inline Part.from_bytes on upload failure."""
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )
    from video_watch.media.understand import gemini_provider_supports_files_api

    _install_fake_google_genai(monkeypatch)
    import google.genai.types as gtypes  # type: ignore[import-not-found]

    gtypes.Part.from_uri = staticmethod(  # type: ignore[attr-defined]
        lambda file_uri, mime_type: {"file_uri": file_uri, "mime_type": mime_type}
    )

    big_mp4 = tmp_path / "big_20mb.mp4"
    big_bytes = _FAKE_MP4_BYTES + b"A" * 4096
    big_mp4.write_bytes(big_bytes)

    events: list[str] = []
    poll_count = [0]

    class _FakeFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            events.append(f"upload:{Path(str(file)).name}")
            return types.SimpleNamespace(
                name="files/vid-001",
                uri="https://generativelanguage.googleapis.com/v1beta/files/vid-001",
                state="PROCESSING",
            )

        async def get(self, *, name: str) -> Any:
            poll_count[0] += 1
            events.append(f"get:{name}")
            return types.SimpleNamespace(
                name=name,
                uri="https://generativelanguage.googleapis.com/v1beta/files/vid-001",
                state="ACTIVE",
            )

        async def delete(self, *, name: str) -> None:
            events.append(f"delete:{name}")

    seen_contents: list[Any] = []

    async def _gen_content(**kwargs: Any) -> Any:
        seen_contents.append(kwargs["contents"])
        return _FakeGeminiResult(
            [
                (
                    json.dumps(
                        {"summary": "Files API 直传成功", "visual_observed": True},
                        ensure_ascii=False,
                    ),
                    False,
                )
            ],
            tokens=800,
        )

    gem_files_prov = types.SimpleNamespace(
        provider_config={
            "id": "gem_files",
            "type": "googlegenai_chat_completion",
            "model": "gemini-2.5-pro",
            "modalities": ["text", "image", "video", "audio"],
        },
        meta=lambda: types.SimpleNamespace(
            id="gem_files", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_content),
            files=_FakeFilesApi(),
        ),
    )
    assert gemini_provider_supports_files_api(gem_files_prov) is True

    # Set low inline cap so big_bytes exceeds Base64 inline cap, forcing Gemini Files API path!
    engine = VideoUnderstandingEngine(
        _FakeContext([gem_files_prov]),
        WatchConfig(provider_id="gem_files"),
        max_inline_video_encoded_bytes=2048,
    )
    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )
    media = VideoMedia(
        platform="bilibili",
        media_id="BV1FilesApi1",
        bvid="BV1FilesApi1",
        title="大视频 Files API 测试",
        duration_ms=60_000,
    )
    digest = await engine.understand(media, local_video_path=big_mp4)
    assert digest.mode_used == "native_video_gemini"
    assert "Files API 直传成功" in digest.summary
    assert poll_count[0] == 1
    assert any(e.startswith("upload:") for e in events)
    assert "get:files/vid-001" in events
    assert "delete:files/vid-001" in events
    # Sent via Part.from_uri (no Base64 bytes)
    parts = seen_contents[0][0].parts
    assert parts[1]["file_uri"].endswith("files/vid-001")

    # Fallback: if Files API upload fails, falls back transparently to inline Part.from_bytes!
    seen_contents.clear()

    async def _fail_upload(**_kw: Any) -> Any:
        raise RuntimeError("reverse proxy does not implement /files")

    gem_files_prov.client.files.upload = _fail_upload
    eng_inline = VideoUnderstandingEngine(
        _FakeContext([gem_files_prov]),
        WatchConfig(provider_id="gem_files"),
    )
    text_fb, _ = await eng_inline._call_gemini_native_video(
        gem_files_prov,
        _FAKE_MP4_BYTES,
        "看视频",
        max_output_tokens=2048,
        use_files_api_above_bytes=1,
    )
    assert "Files API 直传成功" in text_fb
    assert "bytes" in seen_contents[0][0].parts[1]


# ---------------------------------------------------------------------------
# 5. Regression Tests: Gemini Files API, 3-Wire Silent-Drop & Protocol Controls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_files_api_guard_negative_cache_poll_cleanup_and_reachability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gemini Files API inline guard, negative cache, poll cleanup, and large-file routing:
    1) Oversized video MUST NOT fall back to inline `Part.from_bytes` when `/files` fails (404/501);
       endpoint is negative-cached so `/files` is skipped on subsequent calls within TTL.
    2) Polling failure (`FAILED` / `TimeoutError` / `CancelledError`) deletes already-uploaded remote file.
    3) >= 15 MiB MP4 on Files API-capable Gemini route avoids 9.5 MB lossy compression and eager RAM read.
    """
    import asyncio

    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )
    from video_watch.media.understand import (
        GEMINI_FILES_API_MAX_BYTES,
        GEMINI_FILES_API_THRESHOLD_BYTES,
    )

    _install_fake_google_genai(monkeypatch)
    import google.genai.types as gtypes  # type: ignore[import-not-found]

    gtypes.Part.from_uri = staticmethod(  # type: ignore[attr-defined]
        lambda file_uri, mime_type: {"file_uri": file_uri, "mime_type": mime_type}
    )

    # 1) Polling failure & CancelledError MUST delete uploaded remote file
    deleted_names: list[str] = []

    class _FailPollFilesApi:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(
                name=f"files/leak-check-{self.mode}",
                uri=f"https://generativelanguage.googleapis.com/v1beta/files/leak-check-{self.mode}",
                state="PROCESSING",
            )

        async def get(self, *, name: str) -> Any:
            if self.mode == "failed":
                return types.SimpleNamespace(name=name, state="FAILED")
            if self.mode == "cancel":
                raise asyncio.CancelledError()
            raise RuntimeError("network drop during poll")

        async def delete(self, *, name: str) -> None:
            deleted_names.append(name)

    for mode, expected_exc in (
        ("failed", RuntimeError),
        ("cancel", asyncio.CancelledError),
        ("network", RuntimeError),
    ):
        prov_poll = types.SimpleNamespace(
            provider_config={"id": f"gem_poll_{mode}", "type": "googlegenai_chat_completion"},
            meta=lambda m=mode: types.SimpleNamespace(
                id=f"gem_poll_{m}", type="googlegenai_chat_completion", model="gemini-2.5-pro"
            ),
            get_model=lambda: "gemini-2.5-pro",
            client=types.SimpleNamespace(
                models=types.SimpleNamespace(generate_content=lambda **_kw: None),
                files=_FailPollFilesApi(mode),
            ),
        )
        eng_poll = VideoUnderstandingEngine(_FakeContext([prov_poll]), WatchConfig())
        with pytest.raises(expected_exc):
            await eng_poll._upload_gemini_video_file(
                prov_poll, video_path=None, mp4_bytes=_FAKE_MP4_BYTES, timeout_s=10.0
            )
        assert f"files/leak-check-{mode}" in deleted_names

    # 2) Unchecked oversized inline fallback blocked + 404 negative cache
    upload_calls = 0
    gen_calls = 0

    class _Proxy404FilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            nonlocal upload_calls
            upload_calls += 1
            raise _WireStatusError("HTTP 404: /upload/v1beta/files not found", 404)

    async def _gen_should_not_run(**_kw: Any) -> Any:
        nonlocal gen_calls
        gen_calls += 1
        return _FakeGeminiResult([('{"summary": "ok"}', False)], tokens=50)

    prov_404 = types.SimpleNamespace(
        provider_config={
            "id": "gem_proxy_404",
            "type": "googlegenai_chat_completion",
            "api_base": "https://proxy.example.invalid/v1beta",
        },
        meta=lambda: types.SimpleNamespace(
            id="gem_proxy_404", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_should_not_run),
            files=_Proxy404FilesApi(),
        ),
    )
    now = [100.0]
    eng_404 = VideoUnderstandingEngine(
        _FakeContext([prov_404]),
        WatchConfig(provider_id="gem_proxy_404"),
        max_inline_video_encoded_bytes=2048,
        clock=lambda: now[0],
        gemini_files_api_unsupported_ttl_s=600.0,
    )
    oversized_bytes = _FAKE_MP4_BYTES + b"X" * 4096
    with pytest.raises(ValueError, match="inline video payload too large"):
        await eng_404._call_gemini_native_video(
            prov_404, oversized_bytes, "看视频", max_output_tokens=2048
        )
    assert upload_calls == 1
    assert gen_calls == 0
    assert eng_404._is_gemini_files_api_unsupported(prov_404) is True

    # Second call within TTL skips `/files` completely (negative cache hit) and still guards inline cap!
    with pytest.raises(ValueError, match="inline video payload too large"):
        await eng_404._call_gemini_native_video(
            prov_404, oversized_bytes, "看第二条", max_output_tokens=2048
        )
    assert upload_calls == 1

    # 3) Reachability: 16 MiB MP4 on Files API-capable route passes GEMINI_FILES_API_MAX_BYTES
    #    (NOT 9.5 MB) to compress_for_native_video and uploads by path without reading 16 MiB into RAM!
    big_16mb = tmp_path / "hd_16mb.mp4"
    with open(big_16mb, "wb") as fh:
        fh.write(_FAKE_MP4_BYTES)
        fh.seek(GEMINI_FILES_API_THRESHOLD_BYTES + 1024 * 1024 - 1)
        fh.write(b"\x00")

    seen_compress_targets: list[tuple[int, int | None]] = []
    uploaded_targets: list[Any] = []
    files_deleted: list[str] = []

    class _OkFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            uploaded_targets.append(file)
            return types.SimpleNamespace(
                name="files/hd16",
                uri="https://generativelanguage.googleapis.com/v1beta/files/hd16",
                state="ACTIVE",
            )

        async def delete(self, *, name: str) -> None:
            files_deleted.append(name)

    async def _gen_hd(**kwargs: Any) -> Any:
        parts = kwargs["contents"][0].parts
        assert parts[1]["file_uri"].endswith("files/hd16")
        return _FakeGeminiResult(
            [(json.dumps({"summary": "16MB直传成功", "visual_observed": True}), False)],
            tokens=1200,
        )

    prov_hd = types.SimpleNamespace(
        provider_config={"id": "gem_official", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_official", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_hd),
            files=_OkFilesApi(),
        ),
    )

    async def _spy_compress(src: Path, dst: Path, **kw: Any) -> Path:
        seen_compress_targets.append((int(kw.get("target_bytes") or 0), kw.get("max_encoded_bytes")))
        # Return original path directly (zero copy) to also verify no eager read_bytes!
        return src

    orig_read_bytes = Path.read_bytes

    def _forbid_big_read(self: Path) -> bytes:
        if self == big_16mb:
            raise AssertionError("Must NOT eagerly read 16 MiB MP4 into RAM when using Files API!")
        return orig_read_bytes(self)

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _spy_compress)
    monkeypatch.setattr(Path, "read_bytes", _forbid_big_read)

    eng_hd = VideoUnderstandingEngine(
        _FakeContext([prov_hd]),
        WatchConfig(provider_id="gem_official"),
    )
    d_hd = await eng_hd.understand(
        VideoMedia(
            platform="bilibili",
            media_id="BV1HdFiles01",
            bvid="BV1HdFiles01",
            title="高清直传测试",
            duration_ms=45_000,
        ),
        local_video_path=big_16mb,
    )
    assert d_hd.mode_used == "native_video_gemini"
    assert "16MB直传成功" in d_hd.summary
    assert seen_compress_targets == [(GEMINI_FILES_API_MAX_BYTES, None)]
    assert uploaded_targets == [str(big_16mb)]
    assert files_deleted == ["files/hd16"]


@pytest.mark.asyncio
async def test_silent_drop_exhausted_cascades_to_keyframes_and_3wire_fsm_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify silent-drop exhaustion cascades to keyframes and 3-wire state machine completes:
    1) When ALL candidate wires silently drop video (or pinned wire drops), `_call_openai_compat_video`
       MUST raise ValueError and NEVER return hallucinated JSON as `high`/cacheable; Tier 1 cascades to keyframes!
    2) Full 3-wire state machine: wire 1 fails 400 -> wire 2 returns HTTP 200 silent-drop -> tries wire 3 & succeeds!
    3) Bidirectional tokenizer calibration: catches o200k_base dropped video (~3122 tokens) while NOT
       false-positiving on Qwen/GLM/Doubao short real video (~2700 tokens).
    """
    from video_watch.media.understand import (
        OPENAI_VIDEO_WIRE_IMAGE_URL,
        OPENAI_VIDEO_WIRE_INPUT_VIDEO,
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        _SYSTEM_PROMPT,
        is_silent_video_drop,
    )

    # 1) Bidirectional tokenizer calibration check on realistic 2800-char Bilibili subtitle
    typical_sub = "这是一段真实的哔哩哔哩科普视频中文口播字幕内容讲解原理解析" * 100
    assert is_silent_video_drop(
        3122,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=typical_sub,
        model_name="gemini-2.5-flash",
        duration_s=45.0,
    ) is True
    assert is_silent_video_drop(
        2700,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=typical_sub,
        model_name="qwen3-vl-30b-a3b",
        duration_s=5.0,
    ) is False
    assert is_silent_video_drop(
        2150,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=typical_sub,
        model_name="qwen3-vl-30b-a3b",
        duration_s=5.0,
    ) is True

    # 2) Full 3-wire FSM: video_url (400 wire err) -> input_video (HTTP 200 silent drop) -> image_url (real ok!)
    fsm_wires: list[str] = []

    async def _fsm_create(**kwargs: Any) -> Any:
        wire = kwargs["messages"][1]["content"][1]["type"]
        fsm_wires.append(wire)
        if wire == "video_url":
            raise _WireStatusError("Error code: 400 - unsupported video_url, try input_video", 400)
        if wire == "input_video":
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps({"summary": "瞎编的摘要"}, ensure_ascii=False)
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=40, total_tokens=80),
            )
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "summary": "第三协议真实看到画面",
                                "visual_highlights": ["[画面] 清晰的蓝色建筑"],
                                "visual_observed": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=4200, total_tokens=4350),
        )

    prov_fsm = _make_oai_chat_provider(
        "ark/fsm3",
        model="doubao-seed-1-6-250615",
        api_base="https://ark.cn-beijing.volces.com/api/v3",
        create_fn=_fsm_create,
    )
    eng_fsm = VideoUnderstandingEngine(types.SimpleNamespace(), WatchConfig())
    txt_fsm, _ = await eng_fsm._call_openai_compat_video(
        prov_fsm, _FAKE_MP4_BYTES, "请看视频", max_output_tokens=2048
    )
    assert "第三协议真实看到画面" in txt_fsm
    assert fsm_wires == [
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        OPENAI_VIDEO_WIRE_INPUT_VIDEO,
        OPENAI_VIDEO_WIRE_IMAGE_URL,
    ]
    assert (
        eng_fsm._get_cached_openai_video_wire(
            "ark/fsm3",
            "doubao-seed-1-6-250615",
            endpoint="https://ark.cn-beijing.volces.com/api/v3",
        )
        == OPENAI_VIDEO_WIRE_IMAGE_URL
    )

    # 3) All wires silently drop -> raises ValueError -> Tier 1 cascades cleanly to Tier 3 keyframes!
    drop_wires: list[str] = []

    async def _always_drop_create(**kwargs: Any) -> Any:
        drop_wires.append(kwargs["messages"][1]["content"][1]["type"])
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {"summary": "看标题编造的假内容", "visual_highlights": ["[画面] 编造"]},
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=35, total_tokens=80),
        )

    prov_drop = _make_oai_chat_provider(
        "relay/always-drop",
        model="gemini-2.5-flash",
        modalities=["text", "image", "video"],
        create_fn=_always_drop_create,
    )
    fake_mp4 = tmp_path / "drop_cascade.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    fake_frame = tmp_path / "kf_real.jpg"
    fake_frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32 + b"\xff\xd9")

    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )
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

    kf_calls = 0

    async def _real_kf_llm(**_kw: Any) -> Any:
        nonlocal kf_calls
        kf_calls += 1
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "关键帧实看：桌上有一只陶瓷咖啡杯",
                    "visual_highlights": ["[帧1] 白色陶瓷杯冒热气"],
                    "visual_observed": True,
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=900),
        )

    ctx_drop = types.SimpleNamespace(
        get_all_providers=lambda: [prov_drop],
        get_using_provider=lambda **_kw: prov_drop,
        get_provider_by_id=lambda pid: prov_drop if pid == "relay/always-drop" else None,
        llm_generate=_real_kf_llm,
    )
    eng_drop = VideoUnderstandingEngine(
        ctx_drop,
        WatchConfig(provider_id="relay/always-drop", enable_native_audio=False, use_stt_fallback=False),
    )
    d_casc = await eng_drop.understand(
        VideoMedia(
            platform="bilibili",
            media_id="BV1DropCasc1",
            bvid="BV1DropCasc1",
            title="咖啡拉花教程",
            duration_ms=30_000,
        ),
        local_video_path=fake_mp4,
    )
    assert drop_wires == [OPENAI_VIDEO_WIRE_IMAGE_URL, OPENAI_VIDEO_WIRE_VIDEO_URL]
    assert kf_calls == 1
    assert d_casc.mode_used == "keyframes_only"
    assert "陶瓷咖啡杯" in d_casc.summary
    assert "假内容" not in d_casc.summary
    assert eng_drop._is_provider_video_unsupported("relay/always-drop") is True

    # Pinned wire silent drop also refuses to return hallucinated JSON
    eng_pin = VideoUnderstandingEngine(
        ctx_drop,
        WatchConfig(provider_id="relay/always-drop", video_wire_format="video_url"),
    )
    with pytest.raises(ValueError, match="silent-drop suspected"):
        await eng_pin._call_openai_compat_video(
            prov_drop, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048
        )


@pytest.mark.asyncio
async def test_audio_cover_path1_respects_allow_pure_ad_skip_and_responses_filters_reasoning(
    tmp_path: Path,
) -> None:
    """Verify audio-cover subtitle preservation, Responses reasoning filtering, and wire defaults:
    1) `_try_audio_cover_fallback` Path 1 preserves ad subtitles when `allow_pure_ad_skip=False`.
    2) Responses API fallback extraction strictly ignores `reasoning`/`reasoning_text` items.
    3) `resolve_default_openai_video_wire` honors explicit `protocol="chat"` / `"CHAT"` / `"responses"`.
    """
    from video_watch.media.understand import (
        OPENAI_VIDEO_WIRE_INPUT_VIDEO,
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        resolve_default_openai_video_wire,
    )

    # 1) Audio-cover Path 1 preserves subtitles when allow_pure_ad_skip=False
    seen_prompts: list[str] = []

    async def _vlm_audio(**kwargs: Any) -> Any:
        seen_prompts.append(str(kwargs.get("prompt") or ""))
        return types.SimpleNamespace(
            completion_text=json.dumps(
                {
                    "summary": "音轨+封面完整理解",
                    "visual_highlights": ["[封面] 开箱商品图"],
                    "audio_status": "speech",
                },
                ensure_ascii=False,
            ),
            usage=types.SimpleNamespace(total_tokens=150),
        )

    audio_prov = _StubVlmProvider("audio_vlm", model="gemini-2.5-flash")
    audio_prov.provider_config["modalities"] = ["text", "image", "audio"]
    ctx_audio = types.SimpleNamespace(
        get_all_providers=lambda: [audio_prov],
        get_using_provider=lambda **_kw: audio_prov,
        get_provider_by_id=lambda pid: audio_prov if pid == "audio_vlm" else None,
        llm_generate=_vlm_audio,
    )
    eng_audio = VideoUnderstandingEngine(
        ctx_audio,
        WatchConfig(provider_id="audio_vlm", enable_ad_filter=True, enable_native_audio=True),
    )
    fake_audio = tmp_path / "track.mp3"
    fake_audio.write_bytes(b"ID3" + b"\x00" * 64)
    media_with_ad_sub = VideoMedia(
        platform="bilibili",
        media_id="BV1AudioSub1",
        bvid="BV1AudioSub1",
        title="日常桌面好物分享",
        duration_ms=90_000,
        subtitles=[
            "[00:05] 今天给大家分享我的桌面搭建灵感",
            "[00:20] 特别感谢星光品牌赞助，点击置顶评论蓝链领券下单立减两百元",
            "[00:45] 接下来我们看看理线槽和显示器支架的搭配效果",
        ],
    )
    await eng_audio._try_audio_cover_fallback(
        media_with_ad_sub,
        audio_path=fake_audio,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        allow_pure_ad_skip=False,
    )
    assert len(seen_prompts) == 1
    assert "蓝链领券下单立减两百元" in seen_prompts[0]

    # 2) Responses API fallback extraction ignores `reasoning` items and `reasoning_text` parts
    async def _resp_with_reasoning(**_kw: Any) -> Any:
        return types.SimpleNamespace(
            output_text="",
            output=[
                types.SimpleNamespace(
                    type="reasoning",
                    content=[
                        types.SimpleNamespace(
                            type="reasoning_text",
                            text='内部思考：{"summary": "错误的思考污染JSON"} 我无法看到',
                        ),
                        types.SimpleNamespace(type="summary_text", text="思考摘要污染"),
                    ],
                ),
                types.SimpleNamespace(
                    type="message",
                    content=[
                        types.SimpleNamespace(
                            type="output_text",
                            text=json.dumps(
                                {
                                    "summary": "干净的最终JSON摘要",
                                    "visual_highlights": ["[画面] 正确主体"],
                                    "visual_observed": True,
                                },
                                ensure_ascii=False,
                            ),
                        )
                    ],
                ),
            ],
            usage=types.SimpleNamespace(input_tokens=3600, output_tokens=120, total_tokens=3720),
        )

    ark_reason = _make_oai_responses_provider(
        "ark/reason", model="doubao-seed-1-6-250615", create_fn=_resp_with_reasoning
    )
    txt_clean, _ = await eng_audio._call_openai_compat_video(
        ark_reason, _FAKE_MP4_BYTES, "请看视频", max_output_tokens=2048
    )
    assert "干净的最终JSON摘要" in txt_clean
    assert "错误的思考污染JSON" not in txt_clean
    assert "思考摘要污染" not in txt_clean

    # 3) `resolve_default_openai_video_wire` protocol handling
    assert resolve_default_openai_video_wire(ark_reason) == OPENAI_VIDEO_WIRE_INPUT_VIDEO
    assert resolve_default_openai_video_wire(ark_reason, protocol="chat") == OPENAI_VIDEO_WIRE_VIDEO_URL
    assert resolve_default_openai_video_wire(ark_reason, protocol="CHAT") == OPENAI_VIDEO_WIRE_VIDEO_URL
    chat_qwen = _make_oai_chat_provider("q", model="qwen3-vl-30b", create_fn=lambda **_k: None)
    assert resolve_default_openai_video_wire(chat_qwen, protocol="responses") == OPENAI_VIDEO_WIRE_INPUT_VIDEO
    assert resolve_default_openai_video_wire(chat_qwen, protocol="RESPONSES") == OPENAI_VIDEO_WIRE_INPUT_VIDEO


@pytest.mark.asyncio
async def test_webui_retry_exempt_dashboard_wire_control_and_strict_16q_cap() -> None:
    """Verify WebUI retry ad exemption, dashboard wire selector, and strict 16-question batching:
    1) `webui_retry` is in reactive ad-exempt sources; Dashboard exposes `understanding.video_wire_format`.
    2) `ad_filter` coalesces wildly uneven transcripts strictly to `<= 16` segments for JEV/SystemOne.
    """
    from video_watch.media.ad_filter import filter_sponsored_segments_async

    assert is_reactive_watch_source("webui_retry") is True
    assert is_reactive_watch_source("webui_retry:admin") is True

    # Verify api_history_retry explicitly forces source_channel="webui_retry" even on proactive_bilibili rows
    from video_watch.web.api import VideoWatchWebAPI

    captured_retry_sources: list[str] = []

    class _FakeRetryReactive:
        async def watch_ref(self, ref: str, **kwargs: Any) -> Any:
            captured_retry_sources.append(str(kwargs.get("source_channel") or ""))
            return types.SimpleNamespace(
                digest=VideoDigest(
                    platform="bilibili",
                    media_id="BV1RetryPro1",
                    summary="重试理解成功",
                    cacheable=True,
                )
            )

    class _FakeRetryStore:
        async def get_video(self, media_key: str) -> dict[str, Any]:
            return {
                "media_key": media_key,
                "platform": "bilibili",
                "media_id": "BV1RetryPro1",
                "share_url": "https://www.bilibili.com/video/BV1RetryPro1",
                "state": "failed",
                "source_channel": "proactive_bilibili",
            }

        async def list_history(self, **_kw: Any) -> list[dict[str, Any]]:
            return []

    fake_plugin = types.SimpleNamespace(
        store=_FakeRetryStore(),
        reactive=_FakeRetryReactive(),
    )
    api = VideoWatchWebAPI(fake_plugin)
    api._require_operator = lambda: "admin"  # type: ignore[method-assign]
    api._read_json_body = lambda: _async_val({"media_key": "bilibili:BV1RetryPro1"})  # type: ignore[method-assign]
    retry_resp = await api.api_history_retry()
    assert retry_resp["status"] == "ok"
    assert captured_retry_sources == ["webui_retry"]

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    js = (repo_root / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert 'data-cfg="understanding.video_wire_format"' in html
    for opt in ('value="auto"', 'value="video_url"', 'value="input_video"', 'value="image_url"'):
        assert opt in html
    assert 'video_wire_format: "auto"' in js

    # Uneven line lengths: alternating 5-char and 240-char lines (40 lines total)
    uneven_lines = [
        f"[{i:02d}:00] " + ("短句啦" if i % 2 == 0 else ("这是一段很长很长的正常技术原理拆解讲解内容" * 10))
        for i in range(40)
    ]

    seen_q_counts: list[int] = []

    def _jev_uneven(questions: dict[str, Any], _s: dict[str, Any], _r: Any) -> dict[str, Any]:
        seen_q_counts.append(len(questions))
        return {k: _HostBooleanAns(probability=0.05) for k in questions}

    s1_prov = _FakeDecisionProvider(
        "jev-uneven",
        ptype="system_one_decision",
        model="jev-latest",
        supports_multimodal=False,
        handler=_jev_uneven,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="jev-uneven"),
        runtime_types=_fake_runtime_types(),
        mock_providers=[s1_prov],
    )
    res = await filter_sponsored_segments_async(
        uneven_lines, title="编译原理精讲", desc="课程", decision_client=dc
    )
    assert res.source == "decision"
    assert len(seen_q_counts) == 1
    assert seen_q_counts[0] <= 16


# ---------------------------------------------------------------------------
# 6. Regression Tests: Negative-Cache Boundaries, Jump Calibration, Segment Schema & Files API Fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_silent_drop_negative_cache_boundaries_and_config_hot_reload() -> None:
    """Verify silent-drop negative-cache boundaries and hot-reload cache clearing:
    1) Pinned `video_url` / `input_video` silent-drop MUST NOT ban provider in `_video_unsupported_providers`.
    2) `update_config` changing `video_wire_format` clears `_video_unsupported_providers` & wire cache.
    3) Auto-mode wire 1 silent-drop + wire 2 transient 503 or budget abort MUST NOT ban provider in
       `_video_unsupported_providers` (only confirmed all-wire failure may ban).
    """
    from video_watch.media.understand import (
        OPENAI_VIDEO_WIRE_IMAGE_URL,
        OPENAI_VIDEO_WIRE_INPUT_VIDEO,
        OPENAI_VIDEO_WIRE_VIDEO_URL,
        is_unsupported_video_error,
    )

    async def _drop_create(**_kw: Any) -> Any:
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps({"summary": "幻觉"}, ensure_ascii=False)
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=30, total_tokens=60),
        )

    # 1) Pinned `video_url` and `input_video` MUST NOT trigger video-unsupported 30-min ban!
    for pinned in (OPENAI_VIDEO_WIRE_VIDEO_URL, OPENAI_VIDEO_WIRE_INPUT_VIDEO, OPENAI_VIDEO_WIRE_IMAGE_URL):
        prov = _make_oai_chat_provider(f"pin_{pinned}", model="qwen3-vl-30b", create_fn=_drop_create)
        eng = VideoUnderstandingEngine(
            types.SimpleNamespace(),
            WatchConfig(provider_id=f"pin_{pinned}", video_wire_format=pinned),
        )
        with pytest.raises(ValueError) as exc_info:
            await eng._call_openai_compat_video(prov, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048)
        assert is_unsupported_video_error(exc_info.value) is False
        eng._handle_tier1_provider_error(f"pin_{pinned}", exc_info.value)
        assert eng._is_provider_video_unsupported(f"pin_{pinned}") is False

    # Hot config reload changing video_wire_format clears negative caches & wire LRU
    eng_hot = VideoUnderstandingEngine(types.SimpleNamespace(), WatchConfig(video_wire_format="video_url"))
    eng_hot._mark_provider_video_unsupported("p_hot")
    eng_hot._set_cached_openai_video_wire("p_hot", "m1", OPENAI_VIDEO_WIRE_VIDEO_URL)
    assert eng_hot._is_provider_video_unsupported("p_hot") is True
    eng_hot.update_config(WatchConfig(video_wire_format="auto"))
    assert eng_hot._is_provider_video_unsupported("p_hot") is False
    assert eng_hot._get_cached_openai_video_wire("p_hot", "m1") is None

    # 2) Auto-mode wire 1 silent-drop + wire 2 transient 503 MUST NOT ban provider as unsupported!
    async def _drop_then_503(**kwargs: Any) -> Any:
        wire = kwargs["messages"][1]["content"][1]["type"]
        if wire == "video_url":
            return await _drop_create()
        raise _WireStatusError("HTTP 503 Service Unavailable", 503)

    prov_503 = _make_oai_chat_provider("auto_503", model="qwen3-vl-30b", create_fn=_drop_then_503)
    eng_503 = VideoUnderstandingEngine(types.SimpleNamespace(), WatchConfig())
    with pytest.raises(ValueError) as exc_503:
        await eng_503._call_openai_compat_video(prov_503, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048)
    assert is_unsupported_video_error(exc_503.value) is False
    eng_503._handle_tier1_provider_error("auto_503", exc_503.value)
    assert eng_503._is_provider_video_unsupported("auto_503") is False

    # 3) Auto-mode wire 1 silent-drop + timeout budget exhausted before wire 2 MUST NOT ban!
    now = [10.0]

    async def _slow_drop(**_kw: Any) -> Any:
        now[0] += 10.0
        return await _drop_create()

    prov_budget = _make_oai_chat_provider("auto_budget", model="qwen3-vl-30b", create_fn=_slow_drop)
    eng_budget = VideoUnderstandingEngine(
        types.SimpleNamespace(),
        WatchConfig(llm_timeout_s=10.0),
        clock=lambda: now[0],
    )
    with pytest.raises(ValueError) as exc_b:
        await eng_budget._call_openai_compat_video(
            prov_budget, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, timeout_override_s=10.0
        )
    assert is_unsupported_video_error(exc_b.value) is False
    eng_budget._handle_tier1_provider_error("auto_budget", exc_b.value)
    assert eng_budget._is_provider_video_unsupported("auto_budget") is False


@pytest.mark.asyncio
async def test_duration_calibrated_jump_and_segment_schema() -> None:
    """Verify duration-calibrated token jump threshold and segment-inspection schema recognition:
    1) On a 45s video (`eff_margin=900`), a second drop only +80 tokens higher (or lacking visual highlights)
       MUST NOT pass `significantly_higher_than_drop` or poison the 6-hour LRU wire cache.
    2) `_response_lacks_visual_evidence` accepts `inspect_video_segment` JSON (`finding`/`evidence`/`moments`)
       so unknown custom proxy aliases don't false-positive in the tokenizer gray zone.
    """
    from video_watch.media.understand import (
        _SEGMENT_INSPECT_SYSTEM_PROMPT,
        _response_lacks_visual_evidence,
        is_silent_video_drop,
    )

    # Wire 1 returns 1200 tokens, wire 2 returns 1280 (+80 < 900 for 45s video!) -> MUST reject!
    calls = 0

    async def _small_bump_drop(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        pt = 1200 if calls == 1 else 1280
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "summary": "第二次也丢帧了",
                                "visual_highlights": ["[画面] 猜测"],
                                "visual_observed": True,
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=pt, total_tokens=pt + 50),
        )

    prov = _make_oai_chat_provider("relay/bump", model="gemini-2.5-flash", create_fn=_small_bump_drop)
    eng = VideoUnderstandingEngine(types.SimpleNamespace(), WatchConfig())
    with pytest.raises(ValueError, match="silent-drop suspected"):
        await eng._call_openai_compat_video(
            prov,
            _FAKE_MP4_BYTES,
            "请分析视频",
            max_output_tokens=2048,
            duration_s=45.0,
        )
    assert calls == 2
    assert eng._get_cached_openai_video_wire("relay/bump", "gemini-2.5-flash") is None

    # Segment inspection JSON schema is recognized as having visual evidence
    seg_json = json.dumps(
        {
            "finding": "found",
            "evidence": "在 00:12 看到白板上写着完整公式",
            "moments": [{"at": 12, "text": "白板公式特写"}],
        },
        ensure_ascii=False,
    )
    assert _response_lacks_visual_evidence(seg_json) is False
    # Unknown custom proxy alias in gray zone (short 10s segment) MUST NOT false-positive!
    seg_prompt = "请核查 00:05-00:15 画面中白板上的公式内容" * 40
    assert (
        is_silent_video_drop(
            1350,
            system_prompt=_SEGMENT_INSPECT_SYSTEM_PROMPT,
            user_prompt=seg_prompt,
            model_name="custom-alias-v1",
            duration_s=10.0,
            response_text=seg_json,
        )
        is False
    )


@pytest.mark.asyncio
async def test_gemini_files_api_empty_response_no_double_bill_and_inline_retry_disables_files_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Files API empty/safety handling, inline retry fallback, and URI-error cleanup:
    1) When Files API upload + generate_content succeeds but returns empty/SAFETY text (ValueError),
       Tier 1 MUST NOT catch it as Files API fallback, MUST NOT re-compress or re-bill inline!
    2) When Files API upload fails transiently (500) on a 16 MiB video and lazy inline retry runs
       (even with compressed output >= 15 MiB), retry explicitly disables Files API (`allow_files_api=False`).
    3) If `Part.from_uri` raises after upload, remote file is still deleted in `finally`.
    """
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )
    from video_watch.media.understand import GEMINI_FILES_API_THRESHOLD_BYTES

    _install_fake_google_genai(monkeypatch)
    import google.genai.types as gtypes  # type: ignore[import-not-found]

    gtypes.Part.from_uri = staticmethod(  # type: ignore[attr-defined]
        lambda file_uri, mime_type: {"file_uri": file_uri, "mime_type": mime_type}
    )

    big_16mb = tmp_path / "safety_16mb.mp4"
    with open(big_16mb, "wb") as fh:
        fh.write(_FAKE_MP4_BYTES)
        fh.seek(GEMINI_FILES_API_THRESHOLD_BYTES + 1024 * 1024 - 1)
        fh.write(b"\x00")

    # 1) Empty/SAFETY response after successful Files API upload -> 0 inline re-compress, 0 second call!
    compress_calls = 0
    gen_calls = 0
    deleted: list[str] = []

    class _SafetyFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(
                name="files/safety-1",
                uri="https://generativelanguage.googleapis.com/v1beta/files/safety-1",
                state="ACTIVE",
            )

        async def delete(self, *, name: str) -> None:
            deleted.append(name)

    async def _gen_empty(**_kw: Any) -> Any:
        nonlocal gen_calls
        gen_calls += 1
        return _FakeGeminiResult([("", False)], tokens=50)

    prov_safe = types.SimpleNamespace(
        provider_config={"id": "gem_safety", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_safety", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_empty),
            files=_SafetyFilesApi(),
        ),
    )

    async def _spy_comp(src: Path, dst: Path, **_kw: Any) -> Path:
        nonlocal compress_calls
        compress_calls += 1
        return src

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _spy_comp)
    eng_safe = VideoUnderstandingEngine(
        _FakeContext([prov_safe]),
        WatchConfig(provider_id="gem_safety"),
    )
    res_tier1 = await eng_safe._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1Safe1", bvid="BV1Safe1", title="安全拦截", duration_ms=30_000),
        video_path=big_16mb,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert res_tier1 is None
    assert compress_calls == 1  # Only initial Files API prep; NO inline re-compress!
    assert gen_calls == 1       # Only 1 generate_content call; NO double-billing!
    assert deleted == ["files/safety-1"]

    # 2) Transient 500 on files.upload -> MUST trigger lazy inline compress (`comp_step == 2`),
    #    send ONLY the small compressed inline payload (NOT 16 MiB raw!), and disable Files API!
    upload_attempts = 0
    inline_gen_calls = 0
    sent_inline_lengths: list[int] = []

    class _Transient500FilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            nonlocal upload_attempts
            upload_attempts += 1
            raise _WireStatusError("HTTP 500 temporary files error", 500)

    async def _gen_inline_ok(**kwargs: Any) -> Any:
        nonlocal inline_gen_calls
        inline_gen_calls += 1
        media_part = kwargs["contents"][0].parts[1]
        assert "bytes" in media_part
        sent_inline_lengths.append(len(media_part["bytes"]))
        return _FakeGeminiResult(
            [(json.dumps({"summary": "内联兜底成功", "visual_observed": True}), False)],
            tokens=300,
        )

    prov_500 = types.SimpleNamespace(
        provider_config={"id": "gem_t500", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_t500", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_inline_ok),
            files=_Transient500FilesApi(),
        ),
    )
    small_inline_mp4 = tmp_path / "small_inline.mp4"
    small_inline_mp4.write_bytes(_FAKE_MP4_BYTES)
    comp_step = 0

    async def _two_step_comp(src: Path, dst: Path, **kw: Any) -> Path:
        nonlocal comp_step
        comp_step += 1
        if comp_step == 1:
            return big_16mb  # Files API passthrough
        return small_inline_mp4  # Lazy inline compressed output

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _two_step_comp)
    eng_500 = VideoUnderstandingEngine(
        _FakeContext([prov_500]),
        WatchConfig(provider_id="gem_t500"),
    )
    # Force use_files_api_above_bytes low via monkeypatching threshold so even small_inline_mp4
    # WOULD re-trigger files.upload if `allow_files_api=False` were missing!
    monkeypatch.setattr(understand_mod, "GEMINI_FILES_API_THRESHOLD_BYTES", 1)
    d_500 = await eng_500._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1T500", bvid="BV1T500", title="瞬时500测试", duration_ms=30_000),
        video_path=big_16mb,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert d_500 is not None and "内联兜底成功" in d_500.summary
    assert comp_step == 2  # MUST actually run lazy inline compression!
    assert sent_inline_lengths == [len(small_inline_mp4.read_bytes())]
    assert upload_attempts == 1  # NEVER retried files.upload on inline fallback!
    assert inline_gen_calls == 1

    # 2b) 16 MiB MP4 + proxy HTTP 404 on `/files` -> MUST lazy-compress to small_inline_mp4
    #     instead of sending 21.3 MiB Base64 inline, AND negative-cache `/files`!
    comp_404_steps: list[tuple[int, int | None]] = []
    sent_404_lengths: list[int] = []

    async def _two_step_404(src: Path, dst: Path, **kw: Any) -> Path:
        comp_404_steps.append((int(kw.get("target_bytes") or 0), kw.get("max_encoded_bytes")))
        if len(comp_404_steps) == 1:
            return big_16mb
        return small_inline_mp4

    class _Proxy404UploadApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            raise _WireStatusError("HTTP 404: /upload/v1beta/files unsupported", 404)

    async def _gen_404_ok(**kwargs: Any) -> Any:
        sent_404_lengths.append(len(kwargs["contents"][0].parts[1]["bytes"]))
        return _FakeGeminiResult(
            [(json.dumps({"summary": "404懒压缩成功", "visual_observed": True}), False)],
            tokens=280,
        )

    prov_404_lazy = types.SimpleNamespace(
        provider_config={
            "id": "gem_404_lazy",
            "type": "googlegenai_chat_completion",
            "api_base": "https://proxy404.example.invalid/v1beta",
        },
        meta=lambda: types.SimpleNamespace(
            id="gem_404_lazy", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_404_ok),
            files=_Proxy404UploadApi(),
        ),
    )
    monkeypatch.setattr(understand_mod, "compress_for_native_video", _two_step_404)
    eng_404_lazy = VideoUnderstandingEngine(
        _FakeContext([prov_404_lazy]),
        WatchConfig(provider_id="gem_404_lazy"),
    )
    d_404 = await eng_404_lazy._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1404L", bvid="BV1404L", title="404懒压缩", duration_ms=30_000),
        video_path=big_16mb,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert d_404 is not None and "404懒压缩成功" in d_404.summary
    assert len(comp_404_steps) == 2
    assert sent_404_lengths == [len(small_inline_mp4.read_bytes())]
    assert eng_404_lazy._is_gemini_files_api_unsupported(prov_404_lazy) is True

    # 2c) Files API upload fails after consuming 12s of a 30s timeout -> inline fallback
    #     generate_content receives ONLY remaining 18s (not fresh 30s)!
    import asyncio

    now_up = [100.0]
    observed_gen_timeouts: list[float] = []
    orig_wf = asyncio.wait_for

    async def _spy_wf(coro: Any, timeout: float | None = None) -> Any:
        observed_gen_timeouts.append(float(timeout or 0.0))
        return await orig_wf(coro, timeout=timeout)

    class _SlowFailUploadApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            now_up[0] += 12.0
            raise RuntimeError("slow upload failure")

    prov_slow_up = types.SimpleNamespace(
        provider_config={"id": "gem_slow_up", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_slow_up", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_404_ok),
            files=_SlowFailUploadApi(),
        ),
    )
    monkeypatch.setattr(understand_mod.asyncio, "wait_for", _spy_wf)
    eng_slow_up = VideoUnderstandingEngine(
        _FakeContext([prov_slow_up]),
        WatchConfig(provider_id="gem_slow_up", llm_timeout_s=30.0),
        clock=lambda: now_up[0],
    )
    await eng_slow_up._call_gemini_native_video(
        prov_slow_up,
        _FAKE_MP4_BYTES,
        "看视频",
        max_output_tokens=2048,
        timeout_override_s=30.0,
        use_files_api_above_bytes=1,
    )
    assert observed_gen_timeouts[-1] == pytest.approx(18.0)
    monkeypatch.setattr(understand_mod.asyncio, "wait_for", orig_wf)

    # 3) Part.from_uri exception still cleans up uploaded file via finally!
    deleted_uri: list[str] = []

    class _UriErrFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(
                name="files/uri-err",
                uri="https://generativelanguage.googleapis.com/v1beta/files/uri-err",
                state="ACTIVE",
            )

        async def delete(self, *, name: str) -> None:
            deleted_uri.append(name)

    def _boom_from_uri(**_kw: Any) -> Any:
        raise RuntimeError("from_uri sdk mismatch")

    gtypes.Part.from_uri = staticmethod(_boom_from_uri)  # type: ignore[attr-defined]
    prov_uri = types.SimpleNamespace(
        provider_config={"id": "gem_uri", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_uri", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_empty),
            files=_UriErrFilesApi(),
        ),
    )
    eng_uri = VideoUnderstandingEngine(_FakeContext([prov_uri]), WatchConfig())
    with pytest.raises(RuntimeError, match="from_uri sdk mismatch"):
        await eng_uri._call_gemini_native_video(
            prov_uri, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, use_files_api_above_bytes=1
        )
    assert deleted_uri == ["files/uri-err"]


# ---------------------------------------------------------------------------
# 7. Offline Token Estimation, Title-Only Ad Exemption, Gemini 19 MiB Cap,
#     Files API Budget & Negative Cache, Pass-2 -fs, Sandbox & Refusal Guards
# ---------------------------------------------------------------------------


def test_offline_o200k_estimator_never_imports_tiktoken_or_blocks_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`estimate_text_prompt_tokens` / `is_silent_video_drop` must stay 100% offline with zero tiktoken calls."""
    import sys

    from video_watch.media.understand import (
        _SYSTEM_PROMPT,
        estimate_text_prompt_tokens,
        is_silent_video_drop,
    )

    class _BoomTiktoken:
        @staticmethod
        def get_encoding(_name: str) -> Any:
            raise AssertionError("tiktoken.get_encoding must never be called on the event loop")

    monkeypatch.setitem(sys.modules, "tiktoken", _BoomTiktoken())
    est = estimate_text_prompt_tokens(_SYSTEM_PROMPT, "视频标题与字幕内容" * 50, model_name="gemini-2.5-flash")
    assert 1300 <= est <= 1700
    assert is_silent_video_drop(
        est + 20,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt="视频标题与字幕内容" * 50,
        model_name="gemini-2.5-flash",
        duration_s=30.0,
    ) is True
    assert is_silent_video_drop(
        est + 2000,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt="视频标题与字幕内容" * 50,
        model_name="gemini-2.5-flash",
        duration_s=30.0,
    ) is False


@pytest.mark.asyncio
async def test_gemini_19mib_cap_alignment_budget_guards_and_negative_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1) Long-video / 14 MB Gemini route clamps inline compression cap to 19 MiB (no self-rejection).
    2) Mixed `[Gemini, OpenAI]` route with >19 MiB eager payload falls back cleanly when Gemini
       `/files` fails by re-compressing under 19 MiB.
    3) Tight `eff_timeout=3.0` keeps `upload_budget <= 1.35s` (never 5.0s > `eff_timeout`).
    4) Budget exhausted during failed upload aborts BEFORE lazy FFmpeg compression; budget
       exhausted during lazy FFmpeg aborts BEFORE `generate_content`.
    5) Vertex AI `"only supported in the Gemini Developer client"` and reverse-proxy
       `KeyError("Upload URL was not returned")` trigger Files API negative cache.
    6) `extractor._resolve_pass2_fs_limit_bytes(100 MiB, max_encoded_bytes=None)` preserves 96 MiB
       instead of truncating to 17.28 MiB.
    """
    from tests.test_understand import (
        _FakeContext,
        _FakeGeminiResult,
        _install_fake_google_genai,
    )
    from video_watch.media.extractor import _resolve_pass2_fs_limit_bytes
    from video_watch.media.understand import GEMINI_INLINE_SAFE_ENCODED_CAP_BYTES

    _install_fake_google_genai(monkeypatch)

    # 6) Pass-2 -fs limit for 100 MiB Files API upload vs normal inline target
    files_100m = 100 * 1024 * 1024
    assert _resolve_pass2_fs_limit_bytes(files_100m, max_encoded_bytes=None) == int(files_100m * 0.96)
    assert _resolve_pass2_fs_limit_bytes(9_500_000, max_encoded_bytes=None) >= 9_500_000
    assert _resolve_pass2_fs_limit_bytes(9_500_000, max_encoded_bytes=None) < 18 * 1024 * 1024

    # 5) Vertex AI & KeyError("Upload URL was not returned") negative-cache classification
    assert VideoUnderstandingEngine._is_gemini_files_api_unsupported_error(
        ValueError("This method is only supported in the Gemini Developer client.")
    ) is True
    assert VideoUnderstandingEngine._is_gemini_files_api_unsupported_error(
        KeyError("Upload URL was not returned")
    ) is True
    chained = RuntimeError("upload failed")
    chained.__cause__ = KeyError("Upload URL was not returned")
    assert VideoUnderstandingEngine._is_gemini_files_api_unsupported_error(chained) is True

    # 1) Gemini-only 14 MB / long-video route clamps compress_for_native_video to 19 MiB Base64
    small_12mb_like = tmp_path / "small_12.mp4"
    small_12mb_like.write_bytes(_FAKE_MP4_BYTES)
    seen_compress_caps: list[tuple[int, int | None]] = []

    async def _cap_spy(src: Path, dst: Path, **kw: Any) -> Path:
        seen_compress_caps.append((int(kw.get("target_bytes") or 0), kw.get("max_encoded_bytes")))
        return small_12mb_like

    async def _gen_ok(**_kw: Any) -> Any:
        return _FakeGeminiResult(
            [(json.dumps({"summary": "19MiB对齐成功", "visual_observed": True}), False)],
            tokens=250,
        )

    prov_gem_only = types.SimpleNamespace(
        provider_config={"id": "gem_14m", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_14m", type="googlegenai_chat_completion", model="gemini-2.5-pro"
        ),
        get_model=lambda: "gemini-2.5-pro",
        client=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=_gen_ok)),
    )
    monkeypatch.setattr(understand_mod, "compress_for_native_video", _cap_spy)
    eng_14m = VideoUnderstandingEngine(
        _FakeContext([prov_gem_only]),
        WatchConfig(provider_id="gem_14m", native_video_target_bytes=14_680_064),
    )
    d_14m = await eng_14m._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1Cap19M01", bvid="BV1Cap19M01", title="长片14M", duration_ms=600_000),
        video_path=small_12mb_like,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=1800.0,
        target_bytes_override=18_000_000,
        is_long_video=True,
    )
    assert d_14m is not None and "19MiB对齐成功" in d_14m.summary
    assert len(seen_compress_caps) == 1
    assert seen_compress_caps[0][1] == GEMINI_INLINE_SAFE_ENCODED_CAP_BYTES
    assert seen_compress_caps[0][0] <= int(((GEMINI_INLINE_SAFE_ENCODED_CAP_BYTES * 3) // 4) * 0.95)

    # 2) Mixed `[Gemini(files_api), OpenAI]` route: eager compress yields 15.5 MiB (>19 MiB Base64),
    #    Gemini `/files` raises KeyError("Upload URL was not returned") -> negative-caches `/files`,
    #    re-compresses under 19 MiB, and succeeds inline!
    mid_15_5mb = tmp_path / "mid_15_5mb.mp4"
    mid_15_5mb.write_bytes(_FAKE_MP4_BYTES + b"M" * (15 * 1024 * 1024 + 512 * 1024))
    mixed_comp_calls: list[int | None] = []
    mixed_uploads = 0

    async def _mixed_comp(src: Path, dst: Path, **kw: Any) -> Path:
        mixed_comp_calls.append(kw.get("max_encoded_bytes"))
        if len(mixed_comp_calls) == 1:
            return mid_15_5mb
        return small_12mb_like

    class _KeyErrFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            nonlocal mixed_uploads
            mixed_uploads += 1
            raise KeyError("Upload URL was not returned")

    prov_gem_mixed = types.SimpleNamespace(
        provider_config={
            "id": "gem_mixed",
            "type": "googlegenai_chat_completion",
            "api_base": "https://keyerr-proxy.example.invalid/v1beta",
        },
        meta=lambda: types.SimpleNamespace(
            id="gem_mixed", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_ok),
            files=_KeyErrFilesApi(),
        ),
    )
    prov_oai_bak = _make_oai_chat_provider("oai_bak", model="qwen3-vl-30b", create_fn=lambda **_k: None)
    monkeypatch.setattr(understand_mod, "compress_for_native_video", _mixed_comp)
    eng_mixed = VideoUnderstandingEngine(
        _FakeContext([prov_gem_mixed, prov_oai_bak]),
        WatchConfig(
            provider_id="gem_mixed",
            fallback_provider_ids=["oai_bak"],
            native_video_target_bytes=14_680_064,
        ),
    )
    d_mixed = await eng_mixed._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1Mix19M02", bvid="BV1Mix19M02", title="混合路线", duration_ms=120_000),
        video_path=small_12mb_like,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
        target_bytes_override=14_000_000,
    )
    assert d_mixed is not None and "19MiB对齐成功" in d_mixed.summary
    assert mixed_uploads == 1
    assert eng_mixed._is_gemini_files_api_unsupported(prov_gem_mixed) is True
    assert len(mixed_comp_calls) == 2
    assert mixed_comp_calls[1] == GEMINI_INLINE_SAFE_ENCODED_CAP_BYTES

    # 3) Tight eff_timeout=3.0 keeps upload_budget strictly bounded (<= 1.35s, never 5.0s!)
    seen_upload_budgets: list[float] = []

    async def _spy_upload(provider: Any, **kw: Any) -> tuple[Any, Any]:
        seen_upload_budgets.append(float(kw.get("timeout_s") or 0.0))
        raise RuntimeError("upload boom")

    prov_tight = types.SimpleNamespace(
        provider_config={"id": "gem_tight", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_tight", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_ok),
            files=_KeyErrFilesApi(),
        ),
    )
    eng_tight = VideoUnderstandingEngine(_FakeContext([prov_tight]), WatchConfig(provider_id="gem_tight"))
    monkeypatch.setattr(eng_tight, "_upload_gemini_video_file", _spy_upload)
    await eng_tight._call_gemini_native_video(
        prov_tight,
        _FAKE_MP4_BYTES,
        "看视频",
        max_output_tokens=2048,
        timeout_override_s=3.0,
        use_files_api_above_bytes=1,
    )
    assert len(seen_upload_budgets) == 1
    assert seen_upload_budgets[0] <= 3.0 * 0.45 + 1e-6

    # 4a) Failed upload consumes entire hop timeout -> aborts BEFORE running lazy FFmpeg!
    now_clk = [100.0]
    lazy_comp_count = 0

    async def _count_comp(src: Path, dst: Path, **_kw: Any) -> Path:
        nonlocal lazy_comp_count
        lazy_comp_count += 1
        return mid_15_5mb if lazy_comp_count == 1 else small_12mb_like

    class _ExhaustUploadApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            now_clk[0] += 35.0
            raise RuntimeError("slow timeout upload")

    prov_exh = types.SimpleNamespace(
        provider_config={"id": "gem_exh", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_exh", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_ok),
            files=_ExhaustUploadApi(),
        ),
    )
    monkeypatch.setattr(understand_mod, "compress_for_native_video", _count_comp)
    eng_exh = VideoUnderstandingEngine(
        _FakeContext([prov_exh]),
        WatchConfig(provider_id="gem_exh", llm_timeout_s=30.0),
        clock=lambda: now_clk[0],
    )
    res_exh = await eng_exh._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1Exh00001", bvid="BV1Exh00001", title="超时截断", duration_ms=60_000),
        video_path=mid_15_5mb,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert res_exh is None
    assert lazy_comp_count == 1  # Only initial Files API passthrough; ZERO wasted lazy FFmpeg!

    # 4b) Upload leaves 5s, lazy FFmpeg consumes 6s -> aborts BEFORE calling generate_content!
    now_clk2 = [200.0]
    lazy_comp_count2 = 0
    gen_called_after_slow_ff = 0

    async def _slow_ff_comp(src: Path, dst: Path, **_kw: Any) -> Path:
        nonlocal lazy_comp_count2
        lazy_comp_count2 += 1
        if lazy_comp_count2 == 1:
            return mid_15_5mb
        now_clk2[0] += 6.0
        return small_12mb_like

    class _AlmostExhaustUploadApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            now_clk2[0] += 25.0
            raise RuntimeError("upload failed with 5s left")

    async def _gen_should_not_run(**_kw: Any) -> Any:
        nonlocal gen_called_after_slow_ff
        gen_called_after_slow_ff += 1
        return await _gen_ok()

    prov_exh2 = types.SimpleNamespace(
        provider_config={"id": "gem_exh2", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(
            id="gem_exh2", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        get_model=lambda: "gemini-2.5-flash",
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen_should_not_run),
            files=_AlmostExhaustUploadApi(),
        ),
    )
    monkeypatch.setattr(understand_mod, "compress_for_native_video", _slow_ff_comp)
    eng_exh2 = VideoUnderstandingEngine(
        _FakeContext([prov_exh2]),
        WatchConfig(provider_id="gem_exh2", llm_timeout_s=30.0),
        clock=lambda: now_clk2[0],
    )
    res_exh2 = await eng_exh2._try_tier1_native_video(
        VideoMedia(platform="bilibili", media_id="BV1Exh00002", bvid="BV1Exh00002", title="压制超时", duration_ms=60_000),
        video_path=mid_15_5mb,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
    )
    assert res_exh2 is None
    assert lazy_comp_count2 == 2
    assert gen_called_after_slow_ff == 0


@pytest.mark.asyncio
async def test_web_sandbox_exposes_is_sponsored_and_direct_json_refusal_downgrades() -> None:
    """Verify:
    1) `api_test_watch` exposes neutral `is_sponsored` + `sponsored_ratio` (and dashboard renders it).
    2) Direct `parse_digest_response` on pure JSON refusal without surrounding prose downgrades
       to `confidence='metadata_only', cacheable=False`, while clean `visual_observed=True` stays cacheable.
    """
    from video_watch.media.understand import parse_digest_response
    from video_watch.web.api import VideoWatchWebAPI

    media = VideoMedia(
        platform="bilibili",
        media_id="BV1RefJson01",
        bvid="BV1RefJson01",
        title="直调拒看测试",
        duration_ms=45_000,
    )
    # Pure JSON refusal with NO surrounding prose, NO visual_observed, NO visual_highlights -> non-cacheable!
    refusal_json = json.dumps(
        {"summary": "抱歉，我无法查看视频画面，仅能根据标题进行推测。"},
        ensure_ascii=False,
    )
    d_ref = parse_digest_response(
        refusal_json,
        media,
        mode_used="native_video_openai",
        confidence="high",
        analysis_depth="standard",
        provider_id="vlm_test",
    )
    assert d_ref.confidence == "metadata_only"
    assert d_ref.cacheable is False

    # Clean JSON with visual_observed=True mentioning refusal words in quotes -> remains cacheable!
    clean_json = json.dumps(
        {
            "summary": "视频里主持人吐槽某些模型常说我无法查看视频画面。",
            "visual_highlights": ["[画面] 主持人在演播室展示PPT"],
            "visual_observed": True,
        },
        ensure_ascii=False,
    )
    d_ok = parse_digest_response(
        clean_json,
        media,
        mode_used="native_video_openai",
        confidence="high",
        analysis_depth="standard",
        provider_id="vlm_test",
    )
    assert d_ok.confidence == "high"
    assert d_ok.cacheable is True

    # Web API sandbox exposes neutral is_sponsored + sponsored_ratio alongside is_pure_ad=False
    sponsored_digest = VideoDigest(
        platform="bilibili",
        media_id="BV1SbxAd0001",
        media_key="bilibili:BV1SbxAd0001",
        title_or_desc="沙盒带货开箱测试",
        author_name="数码博主",
        summary="展示降噪耳机功能并附带置顶领券。",
        mode_used="keyframes_only",
        confidence="high",
        is_pure_ad=False,
        is_sponsored=True,
        sponsored_ratio=0.88,
    )

    class _FakeReactive:
        async def watch_ref(self, *_a: Any, **_kw: Any) -> Any:
            return WatchResult(digest=sponsored_digest)

    class _FakePlugin:
        reactive = _FakeReactive()

    api = VideoWatchWebAPI(_FakePlugin())  # type: ignore[arg-type]
    api._require_operator = lambda: None  # type: ignore[method-assign]
    api._read_json_body = lambda: _async_val({"url": "https://www.bilibili.com/video/BV1SbxAd0001"})  # type: ignore[method-assign]

    resp = await api.api_test_watch()
    assert resp["status"] == "ok"
    data = resp["data"]
    assert data["is_pure_ad"] is False
    assert data["is_sponsored"] is True
    assert data["sponsored_ratio"] == pytest.approx(0.88)

    js_text = (Path(__file__).resolve().parent.parent / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert "data.is_sponsored" in js_text
    assert "含推广/恰饭内容" in js_text
