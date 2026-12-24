"""Tests for Stage 2A decision scenes: `candidate_triage` (batch rerank + cover prescreen) and `taste_and_gate`."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import types
from typing import Any

from PIL import Image
import pytest

from tests.test_decision_client_and_api import (
    _FakeDecisionProvider,
    _HostBooleanAns,
    _HostChoiceAns,
    _HostScoreAns,
    _fake_runtime_types,
)
from video_watch.companion.bridge import ShareOutcome
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import WatchResult
from video_watch.decision_client import AstrBotDecisionClient
from video_watch.media import understand as understand_mod
from video_watch.media.understand import VideoUnderstandingEngine, calibrate_digest_with_decision_client
from video_watch.models import (
    BrowseCandidate,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
)
from video_watch.store import WatchStore


def _make_jpeg_bytes(width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(60, 140, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_cover_data_uri() -> str:
    b64 = base64.b64encode(_make_jpeg_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _sample_candidate(
    media_id: str,
    *,
    title: str,
    diggs: int = 1000,
    source_channel: str = "bili_rcmd",
    cover_url: str = "https://i0.hdslb.com/bfs/archive/demo.jpg",
) -> BrowseCandidate:
    return BrowseCandidate(
        platform="bilibili",
        media_id=media_id,
        title=title,
        desc=title,
        author_name="测试UP",
        duration_s=60.0,
        cover_url=cover_url,
        share_url=f"https://www.bilibili.com/video/{media_id}",
        stats=VideoStats(digg_count=diggs, comment_count=50, play_count=diggs * 10),
        tags=["日常"],
        source_channel=source_channel,
        tname="生活",
        up_mid="1001",
    )


def _sample_digest(
    media_id: str = "BV1DEC00001",
    *,
    self_score: float = 8.0,
    persona_affinity: str = "like",
    taste_reason: str = "画面挺治愈的",
    should_share_qq: bool | None = None,
    worth_companion_memory: bool | None = None,
) -> VideoDigest:
    return VideoDigest(
        platform="bilibili",
        media_id=media_id,
        title_or_desc="冬日热咖啡与橘猫晒太阳",
        author_name="阿猫记录",
        share_url=f"https://www.bilibili.com/video/{media_id}",
        duration_s=75.0,
        summary="一只橘猫趴在窗台晒太阳，旁边手冲热咖啡升起白雾。",
        visual_highlights=["窗台暖阳", "橘猫打哈欠"],
        spoken_points=["周末慢生活"],
        mood_and_bgm="轻柔钢琴曲",
        tags=["猫咪", "咖啡"],
        confidence="high",
        mode_used="keyframes_audio",
        self_score=self_score,
        persona_affinity=persona_affinity,  # type: ignore[arg-type]
        taste_reason=taste_reason,
        should_share_qq=should_share_qq,
        worth_companion_memory=worth_companion_memory,
    )


def test_video_digest_optional_decision_fields_backward_compat_roundtrip() -> None:
    legacy_dict = {
        "platform": "bilibili",
        "media_id": "BV1LEG00001",
        "summary": "旧缓存记录",
    }
    d_legacy = VideoDigest.from_dict(legacy_dict)
    assert d_legacy.should_share_qq is None
    assert d_legacy.worth_companion_memory is None

    d_new = _sample_digest(should_share_qq=False, worth_companion_memory=True)
    rt = VideoDigest.from_dict(d_new.to_dict())
    assert rt.should_share_qq is False
    assert rt.worth_companion_memory is True


@pytest.mark.asyncio
async def test_taste_and_gate_calibrates_digest_attaches_keyframes_and_skips_llm_refine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    rtypes = _fake_runtime_types()
    f1 = tmp_path / "f1.jpg"
    f2 = tmp_path / "f2.jpg"
    f1.write_bytes(_make_jpeg_bytes())
    f2.write_bytes(_make_jpeg_bytes())

    def _taste_handler(questions: dict[str, Any], state: Any, _retries: Any) -> dict[str, Any]:
        # Multimodal provider receives text + 2 scaled keyframes
        assert isinstance(state, list) and len(state) == 3
        return {
            "persona_affinity": _HostChoiceAns(
                choice="love",
                probability=0.88,
                probabilities={"love": 0.88, "like": 0.10, "neutral": 0.01, "dislike": 0.01},
            ),
            "calibrated_score": _HostScoreAns(
                score=7.6,  # -> 8.6 on 1.0..10.0 scale
                legend={str(i): f"lv{i}" for i in range(10)},
                probabilities={"7": 0.4, "8": 0.6},
            ),
            "is_commercial_ad": _HostBooleanAns(probability=0.04),
            "should_share_qq": _HostBooleanAns(probability=0.82),
            "worth_companion_memory": _HostBooleanAns(probability=0.91),
        }

    prov = _FakeDecisionProvider(
        "gemini-decision-2",
        ptype="gemini_decision",
        supports_multimodal=True,
        handler=_taste_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="gemini-decision-2"),
        runtime_types=rtypes,
        mock_providers=[prov],
    )

    llm_refine_calls = {"count": 0}

    async def _forbid_llm_refine(*_a: Any, **_kw: Any) -> VideoDigest:
        llm_refine_calls["count"] += 1
        return _sample_digest()

    monkeypatch.setattr(understand_mod, "refine_digest_taste_with_llm", _forbid_llm_refine)

    engine = VideoUnderstandingEngine(
        context=types.SimpleNamespace(),
        config=WatchConfig(taste_provider_id="slow-chat-model"),
        decision_client=dc,
    )
    raw_digest = _sample_digest(self_score=7.5, persona_affinity="like", taste_reason="暖阳和小猫很治愈")
    out = await engine._maybe_refine_taste(
        raw_digest,
        persona_taste_profile="喜欢猫咪、手冲咖啡和温柔安静的日常。",
        taste_provider_id="slow-chat-model",
        keyframe_paths=[f1, f2],
    )
    assert llm_refine_calls["count"] == 0
    assert len(prov.calls) == 1
    assert out.persona_affinity == "love"
    assert out.self_score == 8.6
    assert out.taste_reason == "暖阳和小猫很治愈"  # Pass-1 taste_reason preserved!
    assert out.is_pure_ad is False
    assert out.should_share_qq is True
    assert out.worth_companion_memory is True

    # High-confidence commercial ad (>= 0.85) marks digest as pure ad & non-cacheable
    def _ad_handler(_q: Any, _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "persona_affinity": _HostChoiceAns(
                choice="dislike", probability=0.9, probabilities={"dislike": 0.9, "neutral": 0.1}
            ),
            "calibrated_score": _HostScoreAns(
                score=0.5, legend={"0": "1", "1": "2"}, probabilities={"0": 0.5, "1": 0.5}
            ),
            "is_commercial_ad": _HostBooleanAns(probability=0.92),
            "should_share_qq": _HostBooleanAns(probability=0.05),
            "worth_companion_memory": _HostBooleanAns(probability=0.05),
        }

    prov_ad = _FakeDecisionProvider("gemini-ad", supports_multimodal=False, handler=_ad_handler)
    dc_ad = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="gemini-ad"),
        runtime_types=rtypes,
        mock_providers=[prov_ad],
    )
    ad_out = await calibrate_digest_with_decision_client(
        _sample_digest(taste_reason=""),
        decision_client=dc_ad,
        persona_taste_profile="反感带货推广",
    )
    assert ad_out is not None
    assert ad_out.is_pure_ad is True
    assert ad_out.cacheable is False
    assert ad_out.should_share_qq is False
    assert ad_out.worth_companion_memory is False
    assert "商业推广" in ad_out.taste_reason

    # When scene is disabled or provider fails -> cleanly falls back to refine_digest_taste_with_llm
    dc.update_config(WatchConfig(decision_provider_id="gemini-decision-2", decision_enabled_scenes=("role_gate",)))
    await engine._maybe_refine_taste(
        raw_digest,
        persona_taste_profile="喜欢猫咪",
        taste_provider_id="slow-chat-model",
    )
    assert llm_refine_calls["count"] == 1


@pytest.mark.asyncio
async def test_candidate_triage_batch_rerank_drops_spam_skips_llm_rerank_and_fallback(
    tmp_path: Path,
) -> None:
    rtypes = _fake_runtime_types()
    store = WatchStore(tmp_path / "triage.sqlite3")
    await store.initialize()
    try:
        c_spam = _sample_candidate("BV1SPAM0001", title="震惊！不看后悔一辈子内部福利", diggs=50000)
        c_mid = _sample_candidate("BV1MID00002", title="普通街头随拍", diggs=5000)
        c_gem = _sample_candidate("BV1GEM00003", title="手冲瑰夏咖啡拉花慢镜头", diggs=800)

        def _triage_handler(questions: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
            assert "best_idx" in questions
            return {
                "c0_fit": _HostScoreAns(score=0.5, legend={}, probabilities={}),
                "c0_spam": _HostBooleanAns(probability=0.93),  # >= 0.85 -> dropped!
                "c1_fit": _HostScoreAns(score=4.0, legend={}, probabilities={}),
                "c1_spam": _HostBooleanAns(probability=0.10),
                "c2_fit": _HostScoreAns(score=8.5, legend={}, probabilities={}),
                "c2_spam": _HostBooleanAns(probability=0.05),
                "best_idx": _HostChoiceAns(
                    choice="2", probability=0.88, probabilities={"0": 0.02, "1": 0.10, "2": 0.88}
                ),
            }

        prov = _FakeDecisionProvider(
            "gemini-decision-2", supports_multimodal=False, handler=_triage_handler
        )
        dc = AstrBotDecisionClient(
            context=None,
            config=WatchConfig(decision_provider_id="gemini-decision-2"),
            runtime_types=rtypes,
            mock_providers=[prov],
        )

        llm_rerank_calls = {"count": 0}
        watched_ids: list[str] = []

        class _FakeBiliHttp:
            async def fetch_home_rcmd(self, **_kw: Any) -> list[BrowseCandidate]:
                return [c_spam, c_mid, c_gem]

        class _FakeWatchService:
            async def watch_ref(self, target_ref: str, **_kw: Any) -> WatchResult:
                mid = target_ref.rsplit("/", 1)[-1]
                watched_ids.append(mid)
                return WatchResult(digest=_sample_digest(mid, self_score=8.2))

        class _FakeBridge:
            config = types.SimpleNamespace(prefer_private_companion=False)

            async def build_persona_taste_profile_async(self) -> dict[str, str]:
                return {"profile_text": "热爱手冲咖啡与治愈系慢生活"}

            async def submit_proactive_share(self, digest: Any, **_kw: Any) -> ShareOutcome:
                return ShareOutcome(accepted=True, channel="standalone", reason="ok", delivered_count=1)

            def resolve_qq_target_umos(self) -> list[str]:
                return []

        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_FakeBiliHttp(),  # type: ignore[arg-type]
            watch_service=_FakeWatchService(),  # type: ignore[arg-type]
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                explore_rate=0.0,
                max_shares_per_session=1,
                pick_provider_id="slow-pick-model",
                qq_share_mode="message_only",
                bilibili_qq_share_mode="link_only",
            ),
            decision_client=dc,
        )

        orig_llm_rerank = orch._llm_rerank_candidates

        async def _spy_llm_rerank(*args: Any, **kwargs: Any) -> Any:
            llm_rerank_calls["count"] += 1
            return await orig_llm_rerank(*args, **kwargs)

        orch._llm_rerank_candidates = _spy_llm_rerank  # type: ignore[method-assign]

        res = await orch.run_once(bypass_role_gate=True)
        assert res.status == "shared"
        assert watched_ids == ["BV1GEM00003"]
        assert llm_rerank_calls["count"] == 0
        # Spam candidate was skipped in SQLite store
        spam_row = await store.get_video("bilibili:BV1SPAM0001")
        assert spam_row is not None and spam_row["state"] == "skipped"

        # Verify fallback to `_llm_rerank_candidates` when decision scene disabled
        dc.update_config(WatchConfig(decision_provider_id="__off__"))
        triaged = [(5.0, "rule", c_mid), (4.0, "rule", c_gem)]
        reordered, used_dec = await orch._decision_rerank_candidates(
            triaged, persona_taste_profile="喜欢咖啡", taste_summary="", notes=[]
        )
        assert used_dec is False
        assert reordered == triaged
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_multimodal_cover_prescreen_skips_clickbait_and_fails_open_on_ssrf_and_text_only(
    tmp_path: Path,
) -> None:
    rtypes = _fake_runtime_types()
    store = WatchStore(tmp_path / "cover_pre.sqlite3")
    await store.initialize()
    try:
        c_bad = _sample_candidate("BV1BADCV001", title="标题看似正常但封面是带货广告", diggs=9000)
        c_good = _sample_candidate("BV1GOODC002", title="雪后森林散步白噪音", diggs=5000)

        def _mm_handler(questions: dict[str, Any], state: Any, _r: Any) -> dict[str, Any]:
            if "is_ad_or_clickbait" in questions:
                assert isinstance(state, list) and len(state) >= 2
                assert state[0].get("type") == "text"
                assert state[1].get("type") == "image"
                assert state[1].get("resolution") == "low"
                assert "inline_data" not in state[1]
                txt = state[0]["text"]
                if "BV1BADCV001" in txt or "带货广告" in txt:
                    return {
                        "is_ad_or_clickbait": _HostBooleanAns(probability=0.90),  # >= 0.82 -> skip!
                        "visual_interest_fit": _HostScoreAns(score=1.0, legend={}, probabilities={}),
                        "worth_download_watch": _HostBooleanAns(probability=0.10),
                    }
                return {
                    "is_ad_or_clickbait": _HostBooleanAns(probability=0.05),
                    "visual_interest_fit": _HostScoreAns(score=8.0, legend={}, probabilities={}),
                    "worth_download_watch": _HostBooleanAns(probability=0.92),
                }
            # Batch triage keeps both so cover prescreen runs on c_bad first!
            return {
                "c0_fit": _HostScoreAns(score=7.5, legend={}, probabilities={}),
                "c0_spam": _HostBooleanAns(probability=0.20),
                "c1_fit": _HostScoreAns(score=6.5, legend={}, probabilities={}),
                "c1_spam": _HostBooleanAns(probability=0.10),
                "best_idx": _HostChoiceAns(choice="0", probability=0.6, probabilities={"0": 0.6, "1": 0.4}),
            }

        mm_prov = _FakeDecisionProvider(
            "gemini-decision-2", ptype="gemini_decision", supports_multimodal=True, handler=_mm_handler
        )
        txt_prov = _FakeDecisionProvider(
            "xingqiao", ptype="system_one_decision", supports_multimodal=False, handler=_mm_handler
        )
        dc = AstrBotDecisionClient(
            context=None,
            config=WatchConfig(decision_provider_id="gemini-decision-2"),
            runtime_types=rtypes,
            mock_providers=[mm_prov, txt_prov],
        )

        cover_calls = {"count": 0, "fail_ssrf": False}

        class _FakeCoverProxy:
            async def fetch_data_uri(self, raw_url: str, **_kw: Any) -> dict[str, Any]:
                cover_calls["count"] += 1
                if cover_calls["fail_ssrf"]:
                    raise ValueError("拦截了指向内网或保留地址的封面请求")
                return {
                    "data_uri": _make_cover_data_uri(),
                    "content_type": "image/jpeg",
                    "bytes": 1024,
                    "cached": False,
                }

        watched_ids: list[str] = []

        class _FakeBiliHttp:
            async def fetch_home_rcmd(self, **_kw: Any) -> list[BrowseCandidate]:
                return [c_bad, c_good]

        class _FakeWatchService:
            async def watch_ref(self, target_ref: str, **_kw: Any) -> WatchResult:
                mid = target_ref.rsplit("/", 1)[-1]
                watched_ids.append(mid)
                return WatchResult(digest=_sample_digest(mid, self_score=8.5))

        class _FakeBridge:
            config = types.SimpleNamespace(prefer_private_companion=False)

            async def build_persona_taste_profile_async(self) -> dict[str, str]:
                return {"profile_text": "喜欢自然风景"}

            async def submit_proactive_share(self, digest: Any, **_kw: Any) -> ShareOutcome:
                return ShareOutcome(accepted=True, channel="standalone", reason="ok", delivered_count=1)

            def resolve_qq_target_umos(self) -> list[str]:
                return []

        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_FakeBiliHttp(),  # type: ignore[arg-type]
            watch_service=_FakeWatchService(),  # type: ignore[arg-type]
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                explore_rate=0.0,
                max_shares_per_session=1,
                qq_share_mode="message_only",
                bilibili_qq_share_mode="link_only",
            ),
            decision_client=dc,
            cover_proxy=_FakeCoverProxy(),
        )

        # 1. Multimodal cover prescreen skips BV1BADCV001 before download and slides to BV1GOODC002
        res = await orch.run_once(bypass_role_gate=True)
        assert res.status == "shared"
        assert watched_ids == ["BV1GOODC002"]
        assert "BV1BADCV001" not in watched_ids
        assert cover_calls["count"] == 2
        assert any(it.get("action") == "skipped_cover_prescreen" for it in res.session_items)

        # 2. SSRF/network error on cover fetch -> strictly fail-open (allows watch!)
        cover_calls["fail_ssrf"] = True
        ok_ssrf, reason_ssrf = await orch._prescreen_candidate_cover_multimodal(
            c_bad, persona_taste_profile="喜欢自然", notes=[]
        )
        assert ok_ssrf is True and reason_ssrf == ""

        # 3. Text-only decision provider (`supports_multimodal=False`) -> 0 cover HTTP fetches!
        cover_calls["fail_ssrf"] = False
        before_txt = cover_calls["count"]
        dc.update_config(WatchConfig(decision_provider_id="xingqiao"))
        ok_txt, reason_txt = await orch._prescreen_candidate_cover_multimodal(
            c_bad, persona_taste_profile="喜欢自然", notes=[]
        )
        assert ok_txt is True and reason_txt == ""
        assert cover_calls["count"] == before_txt

        # 4. Watchlist / manual candidates are NEVER intercepted by cover prescreen
        dc.update_config(WatchConfig(decision_provider_id="gemini-decision-2"))
        c_wl = _sample_candidate("BV1WL00001", title="主人推荐视频", source_channel="watchlist")
        before_wl = cover_calls["count"]
        ok_wl, _ = await orch._prescreen_candidate_cover_multimodal(
            c_wl, persona_taste_profile="", notes=[]
        )
        assert ok_wl is True and cover_calls["count"] == before_wl
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_proactive_respects_decision_should_share_qq_and_worth_companion_memory(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "gates.sqlite3")
    await store.initialize()
    try:
        cand = _sample_candidate("BV1GATE0001", title="轻松解压短视频", diggs=2000)
        shared_calls = {"count": 0}
        companion_calls = {"count": 0}

        class _FakeBiliHttp:
            async def fetch_home_rcmd(self, **_kw: Any) -> list[BrowseCandidate]:
                return [cand]

        class _FakeWatchService:
            async def watch_ref(self, _ref: str, **_kw: Any) -> WatchResult:
                # High self_score=8.3, yet decision gate vetoed both QQ share and companion memory!
                return WatchResult(
                    digest=_sample_digest(
                        "BV1GATE0001",
                        self_score=8.3,
                        should_share_qq=False,
                        worth_companion_memory=False,
                    )
                )

        class _FakeBridge:
            config = types.SimpleNamespace(prefer_private_companion=True)

            async def build_persona_taste_profile_async(self) -> dict[str, str]:
                return {"profile_text": "安静"}

            async def submit_proactive_share(self, digest: Any, **_kw: Any) -> ShareOutcome:
                shared_calls["count"] += 1
                return ShareOutcome(accepted=True, channel="private_companion", reason="ok", delivered_count=1)

            async def record_watch_to_companion(self, digest: Any, **_kw: Any) -> dict[str, Any]:
                companion_calls["count"] += 1
                return {"ok": True}

            def resolve_qq_target_umos(self) -> list[str]:
                return []

        orch = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_FakeBiliHttp(),  # type: ignore[arg-type]
            watch_service=_FakeWatchService(),  # type: ignore[arg-type]
            bridge=_FakeBridge(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                explore_rate=0.0,
                max_shares_per_session=1,
                allow_silent_browse=True,
                record_watch_to_companion=True,
                qq_share_mode="message_only",
                bilibili_qq_share_mode="link_only",
            ),
        )

        res = await orch.run_once(bypass_role_gate=True)
        assert res.status == "watched_silent"
        assert shared_calls["count"] == 0
        assert companion_calls["count"] == 0
        assert res.session_items[0]["action"] == "watched_silent_decision_gate"
    finally:
        await store.close()
