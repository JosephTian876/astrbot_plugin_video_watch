"""Tests for v1.3.0 companion pipeline integration (Issues #1–#8).

Covers:
- #1: `author_id` passed to `make_content_hash`, `mark_watched`, `record_discovered`, `mark_shared`
- #2: Promotion Gate strict default vs `soft_score_gate` hysteresis + lowered W2 importance + `gate_audit` + `keep_rejected`
- #3: Opt-in fail-open embedding storage (`enable_embedding_search`)
- #4: `VideoWatchService.refresh_digest` TTL skip, version bump, and fail-open preservation
- #5: Fail-open `topic_synthesizer.maybe_trigger_on_new_watch()` hook
- #6: Watchlist pre-expiry nudge BEFORE `expire_stale_watchlist()`, `ttl_hours=0`, and soft-demote
- #7: `taste_reason` persisted via `record_watch_taste` and surfaced in RoleGate taste prompt snippet
- #8: `_inject_recent_browse_memory` calling `list_videos(order_by="recent")` + opt-in archive default OFF
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from video_watch.companion.bridge import (
    CompanionBridge,
    CompanionBridgeConfig,
    ShareOutcome,
    ShareTargetOutcome,
    should_promote_to_companion_life,
)
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import ReactiveConfig, VideoWatchService, WatchResult
from video_watch.companion.role_gate import RoleBrowseDecision, RoleGateConfig
from video_watch.models import (
    BrowseCandidate,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
)
from video_watch.store import WatchStore, make_content_hash


def _digest(
    media_id: str = "BV1ab411c7mD",
    *,
    platform: str = "bilibili",
    title: str = "实测降噪耳机对比",
    author: str = "测试作者",
    up_mid: str = "10001",
    summary: str = "详细对比了三款耳机的降噪表现和续航。",
    mode_used: str = "keyframes_audio",
    confidence: str = "high",
    self_score: float | None = 8.0,
    taste_reason: str = "",
    tname: str = "科技",
    cacheable: bool = True,
    is_pure_ad: bool = False,
    source_tag: str = "proactive_bilibili",
) -> VideoDigest:
    return VideoDigest(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        title_or_desc=title,
        author_name=author,
        share_url=(
            f"https://www.bilibili.com/video/{media_id}"
            if platform == "bilibili"
            else f"https://www.douyin.com/video/{media_id}"
        ),
        duration_s=90.0,
        summary=summary,
        tags=[tname, "评测"],
        confidence=confidence,  # type: ignore[arg-type]
        mode_used=mode_used,
        self_score=self_score,
        taste_reason=taste_reason,
        tname=tname,
        up_mid=up_mid,
        source_tag=source_tag,
        cacheable=cacheable,
        is_pure_ad=is_pure_ad,
    )


def _media(
    media_id: str = "BV1ab411c7mD",
    *,
    platform: str = "bilibili",
    title: str = "实测降噪耳机对比",
    author_name: str = "同名UP主",
    author_uid: str = "20001",
    tname: str = "科技",
    video_url: str = "https://cdn.example.invalid/video.mp4",
) -> VideoMedia:
    return VideoMedia(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        bvid=media_id if platform == "bilibili" else "",
        title=title,
        desc=title,
        share_url=(
            f"https://www.bilibili.com/video/{media_id}"
            if platform == "bilibili"
            else f"https://www.douyin.com/video/{media_id}"
        ),
        duration_ms=90_000,
        author=VideoAuthor(uid=author_uid, nickname=author_name),
        stats=VideoStats(play_count=12000, digg_count=800, comment_count=50),
        video_urls=[video_url] if video_url else [],
        tname=tname,
    )


class _FakeBiliProvider:
    def __init__(self, media_map: dict[str, VideoMedia] | None = None, *, fail_fetch: bool = False) -> None:
        self.media_map = dict(media_map or {})
        self.fail_fetch = fail_fetch
        self.fetch_calls = 0
        self.download_calls = 0

    async def fetch_media(self, ref: Any, **_kwargs: Any) -> VideoMedia:
        self.fetch_calls += 1
        if self.fail_fetch:
            raise RuntimeError("upstream_network_error")
        mid = getattr(ref, "media_id", None) or str(ref)
        if mid in self.media_map:
            return self.media_map[mid]
        return _media(mid)

    async def download_video(self, _media_obj: VideoMedia, dest_path: Path, **_kwargs: Any) -> Path:
        self.download_calls += 1
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"FAKE_MP4_BYTES")
        return dest_path


class _FakeUnderstandEngine:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls = 0

    async def understand(self, media: VideoMedia, **_kwargs: Any) -> VideoDigest:
        self.calls += 1
        return self._handler(media, self.calls)


class _FakeHttpTransport:
    async def fetch_media(self, ref: Any, **_kwargs: Any) -> VideoMedia:
        mid = getattr(ref, "media_id", None) or "7412345678901234567"
        return _media(mid, platform="douyin")

    async def fetch_hot_search(self, **_kwargs: Any) -> list[Any]:
        return []


class _FakeReq:
    def __init__(self) -> None:
        self.extra_user_content_parts: list[Any] = []


class _FakeEvent:
    def __init__(self, text: str = "聊聊天", umo: str = "default:FriendMessage:10001") -> None:
        self.message_str = text
        self.unified_msg_origin = umo


# ---------------------------------------------------------------------------
# Issue #1: author_id propagated into make_content_hash & store writes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue1_author_id_passed_to_content_hash_in_reactive_and_proactive(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "issue1.sqlite3")
    await store.initialize()
    try:
        m1 = _media("BV1ab411c7mD", author_name="同名作者", author_uid="uid_alpha", title="相同标题文案")
        m2 = _media("BV1GJ411x7h7", author_name="同名作者", author_uid="uid_beta", title="相同标题文案")
        bili = _FakeBiliProvider({m1.media_id: m1, m2.media_id: m2})
        engine = _FakeUnderstandEngine(
            lambda m, _n: _digest(
                m.media_id,
                title=m.title,
                author=m.author.nickname,
                up_mid=m.author.uid,
            )
        )
        service = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp")),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )

        await service.watch_media(m1, source_channel="reactive", collect_thumbs=False)
        row1 = await store.get_video(m1.media_key)
        assert row1 is not None
        assert row1["author_id"] == "uid_alpha"
        assert row1["content_hash"] == make_content_hash("同名作者", "相同标题文案", author_id="uid_alpha")

        # Same nickname + same title, DIFFERENT author_id => NOT a Layer-2 duplicate!
        h2 = make_content_hash("同名作者", "相同标题文案", author_id="uid_beta")
        assert h2 != row1["content_hash"]
        is_dup, _ = await store.is_duplicate(m2.media_key, content_hash=h2)
        assert is_dup is False

        # Proactive orchestrator passes author_id during triage, record_discovered, and mark_shared
        cand2 = BrowseCandidate(
            platform="bilibili",
            media_id=m2.media_id,
            title=m2.title,
            desc=m2.title,
            author_name=m2.author.nickname,
            duration_s=90.0,
            share_url=m2.share_url,
            source_channel="rcmd",
            tname="科技",
            up_mid="uid_beta",
            media=m2,
        )

        class _FakeProactiveBili(_FakeBiliProvider):
            async def fetch_home_rcmd(self, **_kwargs: Any) -> list[BrowseCandidate]:
                return [cand2]

        bridge = CompanionBridge(None, CompanionBridgeConfig())

        async def _fake_share(*_a: Any, **_kw: Any) -> ShareOutcome:
            return ShareOutcome(
                accepted=True,
                channel="qq",
                reason="ok",
                delivered_count=1,
                outcomes=[ShareTargetOutcome(target_redacted="10***01", channel="qq", accepted=True, reason="ok")],
            )

        proactive = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=_FakeProactiveBili({m2.media_id: m2}),  # type: ignore[arg-type]
            watch_service=service,
            bridge=bridge,
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp")),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                enable_bili_rcmd=True,
                enable_frequent_up_follow=False,
                explore_rate=0.0,
                record_watch_to_companion=False,
                bilibili_qq_share_mode="link_only",
            ),
        )
        proactive.deliver_cross_channel_share = _fake_share  # type: ignore[method-assign]

        run_res = await proactive.run_once(bypass_role_gate=True)
        assert run_res.status == "shared"
        row2 = await store.get_video(m2.media_key)
        assert row2 is not None
        assert row2["author_id"] == "uid_beta"
        assert row2["content_hash"] == h2
        assert row2["share_count"] == 1
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #2: Promotion Gate strict default vs soft mode + W2 importance + audit + keep_rejected
# ---------------------------------------------------------------------------


@dataclass
class _FakeMemoryPushRecord:
    memory_id: str
    content: str
    kind: str
    scope: str
    session_id: str
    platform: str
    occurred_at: str
    tags: tuple[str, ...]
    metadata: tuple[tuple[str, object], ...]
    confidence: float
    importance: float
    context: Any
    visibility: str


@pytest.mark.asyncio
async def test_issue2_promotion_gate_strict_default_vs_soft_mode_and_gate_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Pure function contract: strict default vs soft_score_gate hysteresis
    d_mid = _digest("BV1ab411c7mD", self_score=5.2, taste_reason="有点平淡但结尾有反转")
    d_floor = _digest("BV1GJ411x7h7", self_score=1.1)
    d_ad = _digest("BV1xy411c7mD", self_score=9.5, is_pure_ad=True)
    d_nocache = _digest("BV1zz411c7mD", self_score=9.0, cacheable=False)
    d_lowconf = _digest("BV1ww411c7mD", self_score=9.0, confidence="low")

    ok_strict, r_strict = should_promote_to_companion_life(d_mid, shared=False, min_score=6.5)
    assert ok_strict is False
    assert r_strict == "score_below_threshold(5.2<6.5)"

    ok_soft, r_soft = should_promote_to_companion_life(
        d_mid, shared=False, min_score=6.5, soft_score_gate=True
    )
    assert ok_soft is True
    assert r_soft == "soft_promoted_below_threshold(5.2<6.5)"

    ok_floor, r_floor = should_promote_to_companion_life(
        d_floor, shared=False, min_score=6.5, soft_score_gate=True
    )
    assert ok_floor is False
    assert r_floor.startswith("score_below_hard_floor(")

    # Deterministic rejections remain hard-rejected even in soft mode
    assert should_promote_to_companion_life(d_ad, shared=False, soft_score_gate=True) == (False, "pure_ad")
    assert should_promote_to_companion_life(d_nocache, shared=False, soft_score_gate=True) == (False, "not_cacheable")
    assert should_promote_to_companion_life(d_lowconf, shared=False, soft_score_gate=True) == (False, "low_confidence")

    # Config parsing defaults & overrides
    assert RoleGateConfig.from_plugin_config({}).promote_score_soft_mode is False
    assert RoleGateConfig.from_plugin_config({"role_gate": {"promote_score_soft_mode": True}}).promote_score_soft_mode is True
    assert CompanionBridgeConfig.from_plugin_config({}).promote_score_soft_mode is False
    assert CompanionBridgeConfig.from_plugin_config({"role_gate": {"promote_score_soft_mode": True}}).promote_score_soft_mode is True

    # 2. End-to-end record_watch_to_companion with fake W2 port + real WatchStore gate_audit
    pushed_records: list[_FakeMemoryPushRecord] = []

    class _FakeMemPushPort:
        async def push(self, rec: _FakeMemoryPushRecord) -> str:
            pushed_records.append(rec)
            return rec.memory_id

    mp_mod = types.ModuleType("companion_v2.capabilities.memory_push")
    mp_mod.MemoryPushRecord = _FakeMemoryPushRecord  # type: ignore[attr-defined]
    mp_mod.PUSH_PERSONA_LIFE = "persona_life"  # type: ignore[attr-defined]
    mp_mod.push_memory_id = lambda kind, src, role, key: f"{kind}:{src}:{role}:{key}"  # type: ignore[attr-defined]

    async def _push_mem(port: Any, rec: Any) -> str:
        return await port.push(rec)

    mp_mod.push_memory = _push_mem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "companion_v2.capabilities.memory_push", mp_mod)

    class _FakeScope:
        installation_id = "inst1"
        bot_id = "bot1"
        platform = "aiocqhttp"
        native_scope_id = "10001"

    class _FakeRole:
        subject_id = "role:companion"

    class _FakeTargetCtx:
        key = "ctx:10001"
        scope = _FakeScope()
        role_binding = types.SimpleNamespace(role=_FakeRole())

    class _FakeApp:
        memory_push = _FakeMemPushPort()
        role_life = None

        @staticmethod
        def now() -> datetime:
            return datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    class _FakeApi:
        version = "7.5.8"

        @staticmethod
        def mobile_pairing_candidates() -> list[str]:
            return ["10001"]

        @staticmethod
        def mobile_target_context(uid: str) -> tuple[Any, Any, Any]:
            return (object(), _FakeApp(), _FakeTargetCtx())

    store = WatchStore(tmp_path / "issue2.sqlite3")
    await store.initialize()
    try:
        bridge = CompanionBridge(None, CompanionBridgeConfig())
        monkeypatch.setattr(bridge, "discover_api", lambda: (_FakeApi(), "test", "7.5.8"))

        # Strict default blocks 5.2 and writes gate_audit(decision="rejected")
        res_strict = await bridge.record_watch_to_companion(
            d_mid, silent=True, min_promote_score=6.5, store=store
        )
        assert res_strict["promoted"] is False
        assert res_strict["w2_pushed"] is False
        assert len(pushed_records) == 0

        audits_strict = await store.list_gate_audit(media_key=d_mid.media_key, gate="companion_promote")
        assert len(audits_strict) == 1
        assert audits_strict[0]["decision"] == "rejected"
        assert "score_below_threshold" in audits_strict[0]["reason"]

        # Soft mode soft-promotes 5.2 with lowered W2 importance (0.22) and logs soft_promoted audit
        res_soft = await bridge.record_watch_to_companion(
            d_mid,
            silent=True,
            min_promote_score=6.5,
            soft_score_gate=True,
            store=store,
        )
        assert res_soft["promoted"] is True
        assert res_soft["soft_promoted"] is True
        assert res_soft["w2_pushed"] is True
        assert res_soft["w2_importance"] == pytest.approx(0.22)
        assert len(pushed_records) == 1
        assert pushed_records[0].importance == pytest.approx(0.22)
        assert ("soft_promoted", True) in pushed_records[0].metadata

        # Normal high-score silent watch retains normal W2 importance (0.38)
        d_high = _digest("BV1hi411c7mD", self_score=8.5)
        res_high = await bridge.record_watch_to_companion(
            d_high, silent=True, min_promote_score=6.5, soft_score_gate=True, store=store
        )
        assert res_high["w2_pushed"] is True
        assert res_high["soft_promoted"] is False
        assert res_high["w2_importance"] == pytest.approx(0.38)
        assert pushed_records[1].importance == pytest.approx(0.38)

        audits_after = await store.list_gate_audit(media_key=d_mid.media_key, gate="companion_promote")
        decisions = {row["decision"] for row in audits_after}
        assert {"rejected", "soft_promoted"}.issubset(decisions)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_issue2_keep_rejected_toggle_in_reactive_and_proactive(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "issue2_keep.sqlite3")
    await store.initialize()
    try:
        m_ad1 = _media("BV1ab411c7mD", title="带货推广1", author_uid="9001")
        m_ad2 = _media("BV1GJ411x7h7", title="带货推广2", author_uid="9002")
        bili = _FakeBiliProvider({m_ad1.media_id: m_ad1, m_ad2.media_id: m_ad2})
        engine = _FakeUnderstandEngine(
            lambda m, _n: _digest(
                m.media_id,
                title=m.title,
                author=m.author.nickname,
                up_mid=m.author.uid,
                is_pure_ad=True,
                cacheable=False,
                self_score=None,
            )
        )

        # 1. Default keep_rejected=False: audit written, row NOT inserted into videos
        svc_default = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), keep_rejected_digests=False),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        await svc_default.watch_media(m_ad1, source_channel="reactive", collect_thumbs=False)
        assert await store.get_video(m_ad1.media_key) is None
        audits = await store.list_gate_audit(media_key=m_ad1.media_key, gate="store_write")
        assert len(audits) == 1 and audits[0]["decision"] == "rejected"

        # 2. keep_rejected_digests=True: row retained as skipped with gate_rejected:* and restorable
        svc_keep = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), keep_rejected_digests=True),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False, keep_rejected_digests=True),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        proactive = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            watch_service=svc_keep,
            bridge=CompanionBridge(None, CompanionBridgeConfig()),
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), keep_rejected_digests=True),
            proactive_config=ProactiveConfig(keep_rejected_digests=True),
        )

        res = await svc_keep.watch_media(m_ad2, source_channel="proactive_bilibili", collect_thumbs=False)
        await proactive._safe_handle_pure_ad_rejection(
            media_key=m_ad2.media_key,
            platform="bilibili",
            digest=res.digest,
            source_channel="proactive_bilibili",
            author_id=m_ad2.author.uid,
        )
        rejected = await store.list_rejected_videos(limit=10)
        assert any(r["media_key"] == m_ad2.media_key for r in rejected)
        restored = await store.restore_rejected_video(m_ad2.media_key)
        assert restored is not None and restored["state"] == "watched"
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #3 & #5: Fail-open embedding + topic_synthesizer triggers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue3_and_5_fail_open_embedding_and_topic_digest_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = WatchStore(tmp_path / "issue3_5.sqlite3")
    await store.initialize()
    try:
        embed_calls: list[str] = []

        async def _fake_embed(_ctx: Any, text: str, **_kw: Any) -> list[float] | None:
            embed_calls.append(text)
            return [0.6, 0.8, 0.0]

        monkeypatch.setattr("video_watch.companion.reactive.embed_text_fail_open", _fake_embed)

        synth_calls = 0

        class _FakeSynth:
            async def maybe_trigger_on_new_watch(self) -> dict[str, Any] | None:
                nonlocal synth_calls
                synth_calls += 1
                raise RuntimeError("boom_fail_open")

        m1 = _media("BV1ab411c7mD", title="手冲咖啡教程")
        m2 = _media("BV1GJ411x7h7", title="意式浓缩参数")
        bili = _FakeBiliProvider({m1.media_id: m1, m2.media_id: m2})
        engine = _FakeUnderstandEngine(lambda m, _n: _digest(m.media_id, title=m.title))

        # Disabled embedding -> 0 embedding calls
        svc_off = VideoWatchService(
            context=object(),
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), enable_embedding_search=False),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
            topic_synthesizer=_FakeSynth(),
        )
        await svc_off.watch_media(m1, source_channel="reactive", collect_thumbs=False)
        assert len(embed_calls) == 0
        assert synth_calls == 1  # Triggered fail-open even though it raised!
        row1 = await store.get_video(m1.media_key)
        assert row1 is not None and row1["digest_embedding"] is None

        # Enabled embedding -> embedding stored cleanly
        svc_on = VideoWatchService(
            context=object(),
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), enable_embedding_search=True),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False, enable_embedding_search=True),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        svc_on.set_topic_synthesizer(_FakeSynth())
        await svc_on.watch_media(m2, source_channel="reactive", collect_thumbs=False)
        assert len(embed_calls) == 1
        assert synth_calls == 2
        row2 = await store.get_video(m2.media_key)
        assert row2 is not None and row2["digest_embedding"] is not None
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #4: refresh_digest TTL skip, version bump & fail-open preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue4_refresh_digest_ttl_skip_version_bump_and_fail_open(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    store = WatchStore(tmp_path / "issue4.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        m = _media("BV1ab411c7mD", title="旧版元数据视频", author_uid="55501")
        initial = _digest(
            m.media_id,
            title=m.title,
            summary="旧版仅有标题和简介的粗略摘要",
            mode_used="metadata_only",
            confidence="metadata_only",
            cacheable=True,
        )
        await store.mark_watched(m.media_key, initial, author_id="55501")
        orig_row = await store.get_video(m.media_key)
        assert orig_row is not None
        orig_created_at = orig_row["created_at"]

        now[0] += 8 * 86400.0
        bili = _FakeBiliProvider({m.media_id: m})
        mode_switch = {"mode": "good"}

        def _understand(media_obj: VideoMedia, _n: int) -> VideoDigest:
            if mode_switch["mode"] == "good":
                return _digest(
                    media_obj.media_id,
                    title=media_obj.title,
                    summary="新版高质量关键帧+音频完整理解摘要",
                    mode_used="keyframes_audio",
                    confidence="high",
                    self_score=8.7,
                )
            return _digest(
                media_obj.media_id,
                title=media_obj.title,
                summary="失败降级内容",
                cacheable=False,
                is_pure_ad=True,
            )

        engine = _FakeUnderstandEngine(_understand)
        svc = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=bili,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), digest_refresh_ttl_hours=168),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )

        # 1. First refresh upgrades v1 -> v2 and sets digest_checked_at
        res1 = await svc.refresh_digest(m.media_key, reason="manual")
        assert res1["ok"] is True
        assert res1["skipped"] is False
        assert res1["digest_version"] == 2
        assert res1["digest_checked_at"] == pytest.approx(now[0])
        assert bili.fetch_calls == 1 and engine.calls == 1

        row_v2 = await store.get_video(m.media_key)
        assert row_v2 is not None
        assert row_v2["created_at"] == pytest.approx(orig_created_at)
        assert row_v2["digest_version"] == 2
        assert "新版高质量" in row_v2["digest_json"]

        # 2. Immediate second refresh within TTL -> skipped with ZERO LLM/network calls
        now[0] += 3600.0
        res2 = await svc.refresh_digest(m.media_key, reason="manual", force=False)
        assert res2["ok"] is True
        assert res2["skipped"] is True
        assert res2["reason"] == "within_ttl"
        assert bili.fetch_calls == 1 and engine.calls == 1

        # 3. Forced refresh when upstream fetch fails -> fail-open preserves v2!
        bili.fail_fetch = True
        res3 = await svc.refresh_digest(m.media_key, reason="retry", force=True)
        assert res3["ok"] is False
        assert res3["preserved_old"] is True
        assert res3["digest_version"] == 2
        row_after_err = await store.get_video(m.media_key)
        assert row_after_err is not None and row_after_err["digest_version"] == 2
        assert "新版高质量" in row_after_err["digest_json"]

        # 4. Forced refresh returning non-cacheable/pure-ad -> fail-open preserves v2!
        bili.fail_fetch = False
        mode_switch["mode"] = "bad"
        res4 = await svc.refresh_digest(m.media_key, reason="retry2", force=True)
        assert res4["ok"] is False
        assert res4["preserved_old"] is True
        assert res4["digest_version"] == 2
        row_after_bad = await store.get_video(m.media_key)
        assert row_after_bad is not None and row_after_bad["digest_version"] == 2
        assert "新版高质量" in row_after_bad["digest_json"]
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #6: Watchlist pre-expiry nudge BEFORE expire_stale_watchlist + ttl=0 + soft-demote
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue6_watchlist_nudge_ordering_ttl_zero_and_soft_demote(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    store = WatchStore(tmp_path / "issue6.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        # Track exact call ordering between list_expiring_watchlist_candidates and expire_stale_watchlist
        call_order: list[str] = []
        orig_list_expiring = store.list_expiring_watchlist_candidates
        orig_expire = store.expire_stale_watchlist

        async def _tracked_expiring(*a: Any, **kw: Any) -> list[Any]:
            call_order.append("list_expiring")
            return await orig_list_expiring(*a, **kw)

        async def _tracked_expire(*a: Any, **kw: Any) -> int:
            call_order.append("expire_stale")
            return await orig_expire(*a, **kw)

        store.list_expiring_watchlist_candidates = _tracked_expiring  # type: ignore[method-assign]
        store.expire_stale_watchlist = _tracked_expire  # type: ignore[method-assign]

        # Item A: 60s TTL (approaching expiry within 24h lead)
        item_short = await store.add_watchlist_item(
            "BV1ab411c7mD", title_hint="快过期视频", ttl_seconds=60
        )
        # Item B: ttl_seconds=0 (never expires!)
        item_forever = await store.add_watchlist_item(
            "BV1GJ411x7h7", title_hint="永久待看", ttl_seconds=0
        )
        assert item_forever.expires_at == 0.0

        cfg_zero = ProactiveConfig.from_plugin_config(
            {"proactive": {"watchlist_ttl_hours": 0, "watchlist_nudge_lead_hours": 24}}
        )
        assert cfg_zero.watchlist_ttl_hours == 0

        dummy_svc = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(lambda m, _n: _digest(m.media_id)),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(watchlist_ttl_hours=0),
            reactive_config=ReactiveConfig(),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        proactive = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=dummy_svc,
            bridge=CompanionBridge(None, CompanionBridgeConfig()),
            store=store,
            watch_config=WatchConfig(watchlist_ttl_hours=0),
            proactive_config=cfg_zero,
        )
        assert proactive._watchlist_ttl_seconds() == 0

        notes: list[str] = []
        pending, nudged = await proactive._maintain_watchlist_before_run(notes)
        assert call_order[:2] == ["list_expiring", "expire_stale"]
        assert [it.id for it in nudged] == [item_short.id]
        assert any("临近过期提醒" in n and "快过期视频" in n for n in notes)
        assert len(proactive.status()["last_expiring_watchlist_nudges"]) == 1
        assert len(pending) == 2

        # Second maintenance call before expiry: already nudged -> 0 duplicate nudges
        notes2: list[str] = []
        _pending2, nudged2 = await proactive._maintain_watchlist_before_run(notes2)
        assert nudged2 == []

        # Advance 10 days: item_short expires, item_forever NEVER expires!
        now[0] += 10 * 86400.0
        pending_default, _ = await proactive._maintain_watchlist_before_run([])
        assert [it.id for it in pending_default] == [item_forever.id]

        # Enable watchlist_soft_demote_expired=True: expired row stays visible sorted AFTER active pending
        proactive.proactive_config.watchlist_soft_demote_expired = True
        pending_demoted, _ = await proactive._maintain_watchlist_before_run([])
        assert [it.id for it in pending_demoted] == [item_forever.id, item_short.id]
        assert pending_demoted[0].state == "pending"
        assert pending_demoted[1].state == "expired"
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #7: taste_reason persisted & surfaced in proactive taste snippet
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue7_taste_reason_persisted_and_included_in_role_gate_prompt(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "issue7.sqlite3")
    await store.initialize()
    try:
        captured_taste: list[str] = []

        class _CapturingRoleGate:
            config = RoleGateConfig()

            async def evaluate(
                self,
                *,
                share_quota_remaining: int = 1,
                taste_summary: str = "",
                pending_watchlist_count: int = 0,
            ) -> RoleBrowseDecision:
                captured_taste.append(taste_summary)
                return RoleBrowseDecision(
                    allow_browse=False,
                    allow_share=False,
                    share_count_hint=0,
                    reason="test_stop",
                    suggested_recheck_minutes=30,
                )

        svc = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(lambda m, _n: _digest(m.media_id)),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        proactive = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=svc,
            bridge=CompanionBridge(None, CompanionBridgeConfig()),
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(),
            role_gate=_CapturingRoleGate(),  # type: ignore[arg-type]
        )

        d = _digest(
            "BV1ab411c7mD",
            self_score=8.8,
            taste_reason="实验细节扎实且讲解清晰不水时长",
            tname="科技",
        )
        await proactive._safe_record_watch_taste(d, source_tag="rcmd")

        summary = await store.get_recent_taste_summary(days=7)
        assert summary["recent_items"][0]["taste_reason"] == "实验细节扎实且讲解清晰不水时长"

        res = await proactive.run_once(bypass_role_gate=False)
        assert res.status == "role_gate_blocked"
        assert len(captured_taste) == 1
        assert "近期喜好原因：" in captured_taste[0]
        assert "实验细节扎实且讲解清晰不水时长" in captured_taste[0]
        assert len(captured_taste[0]) <= 260
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# Issue #8: _inject_recent_browse_memory uses order_by="recent" + opt-in archive default OFF
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue8_recent_browse_memory_ignores_old_pinned_and_opt_in_archive(
    tmp_path: Path,
) -> None:
    now = [1_700_000_000.0]
    store = WatchStore(tmp_path / "issue8.sqlite3", clock=lambda: now[0])
    await store.initialize()
    try:
        # Insert 18 old pinned high-score videos (5 days ago) — would crowd out limit=15 if order_by="ranked"!
        old_ts = now[0] - 5 * 86400.0
        base_now = now[0]
        now[0] = old_ts
        for i in range(18):
            mid = f"BV1P{i:02d}411c7mD"
            d_old = _digest(mid, title=f"置顶旧视频{i}", self_score=9.5, summary=f"旧视频内容{i}")
            await store.mark_watched(d_old.media_key, d_old, source_channel="proactive_bilibili")
            await store.set_video_pinned(d_old.media_key, True)

        # Also insert one 200-day-old unpinned low-importance video for archive testing
        now[0] = base_now - 200 * 86400.0
        d_cold = _digest("BV1CD411c7mD", title="两百天前冷门视频", self_score=3.0)
        await store.mark_watched(d_cold.media_key, d_cold, source_channel="proactive_bilibili")

        # Insert 1 fresh (5 min ago) unpinned self-browsed video
        now[0] = base_now - 300.0
        d_fresh = _digest(
            "BV1FR411c7mD",
            title="刚刷到的猫咪拆箱",
            summary="一只橘猫疯狂研究快递纸箱的搞笑过程。",
            self_score=7.0,
        )
        await store.mark_watched(d_fresh.media_key, d_fresh, source_channel="proactive_bilibili")

        now[0] = base_now
        svc = VideoWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(lambda m, _n: _digest(m.media_id)),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(inject_recent_browse_memory=True),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        req = _FakeReq()
        injected = await svc._inject_recent_browse_memory(req, event=_FakeEvent("你好呀"))
        assert injected is True
        combined_text = "\n".join(str(getattr(p, "text", None) or p.get("text", "")) for p in req.extra_user_content_parts)
        assert "刚刷到的猫咪拆箱" in combined_text
        assert "置顶旧视频0" not in combined_text

        # Opt-in archive pass: default OFF does NOT touch d_cold!
        proactive = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=svc,
            bridge=CompanionBridge(None, CompanionBridgeConfig()),
            store=store,
            watch_config=WatchConfig(enable_video_archive=False),
            proactive_config=ProactiveConfig(enable_video_archive=False),
        )
        notes_off: list[str] = []
        assert await proactive._maybe_run_opt_in_video_archive(notes_off) is None
        assert await store.get_video(d_cold.media_key) is not None
        assert await store.list_archived_videos() == []

        # Enable archive: archives unpinned cold video once per local day, keeps pinned videos!
        proactive.proactive_config.enable_video_archive = True
        proactive.proactive_config.archive_after_days = 180
        proactive.proactive_config.archive_max_importance = 0.6

        notes_on: list[str] = []
        arch_res = await proactive._maybe_run_opt_in_video_archive(notes_on)
        assert arch_res is not None and arch_res["archived_count"] == 1
        assert await store.get_video(d_cold.media_key) is None
        assert await store.get_video("bilibili:BV1P00411c7mD") is not None
        archived_rows = await store.list_archived_videos()
        assert [r["media_key"] for r in archived_rows] == [d_cold.media_key]

        # Same local day second call -> rate-limited to once per day!
        assert await proactive._maybe_run_opt_in_video_archive([]) is None
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# v1.3.3: Configurable `memory.embedding_provider_id` forwarding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v1_3_3_embedding_provider_id_forwarding_reactive_and_proactive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = WatchStore(tmp_path / "v133_emb.sqlite3")
    await store.initialize()
    try:
        reactive_calls: list[tuple[str, str]] = []
        proactive_calls: list[tuple[str, str]] = []

        async def _fake_reactive_embed(
            _ctx: Any,
            text: str,
            *,
            provider_id: str = "",
            **_kw: Any,
        ) -> list[float] | None:
            reactive_calls.append((text, provider_id))
            return [0.5, 0.5, 0.0]

        async def _fake_proactive_embed(
            _ctx: Any,
            text: str,
            *,
            provider_id: str = "",
            **_kw: Any,
        ) -> list[float] | None:
            proactive_calls.append((text, provider_id))
            return [0.3, 0.4, 0.5]

        monkeypatch.setattr("video_watch.companion.reactive.embed_text_fail_open", _fake_reactive_embed)
        monkeypatch.setattr("video_watch.companion.proactive.embed_text_fail_open", _fake_proactive_embed)

        # 1. Config parsing via from_plugin_config
        r_cfg = ReactiveConfig.from_plugin_config(
            {
                "memory": {
                    "enable_embedding_search": True,
                    "embedding_provider_id": "  emb-openai-3-small  ",
                }
            }
        )
        p_cfg = ProactiveConfig.from_plugin_config(
            {
                "memory": {
                    "enable_embedding_search": True,
                    "embedding_provider_id": "  emb-bge-m3  ",
                }
            }
        )
        assert r_cfg.embedding_provider_id == "emb-openai-3-small"
        assert p_cfg.embedding_provider_id == "emb-bge-m3"

        # 2. Reactive forwards ReactiveConfig.embedding_provider_id
        d1 = _digest("BV1ab411c7mD", title="手冲咖啡豆烘焙度对比")
        await store.mark_watched(d1.media_key, d1, source_channel="reactive")
        svc = VideoWatchService(
            context=object(),
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(lambda m, _n: _digest(m.media_id)),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), enable_embedding_search=True),
            reactive_config=r_cfg,
            thumb_cache_dir=tmp_path / "thumbs",
        )
        assert await svc._maybe_store_digest_embedding(d1.media_key, d1, platform="bilibili") is True
        assert len(reactive_calls) == 1
        assert reactive_calls[0][1] == "emb-openai-3-small"

        # 3. Reactive falls back to watch_config.embedding_provider_id when reactive_config slot is empty
        d2 = _digest("BV1GJ411x7h7", title="法压壶萃取出粉率")
        await store.mark_watched(d2.media_key, d2, source_channel="reactive")
        svc.reactive_config.embedding_provider_id = ""
        svc.watch_config = types.SimpleNamespace(
            enable_embedding_search=True,
            embedding_provider_id="emb-from-watch-cfg",
        )  # type: ignore[assignment]
        assert await svc._maybe_store_digest_embedding(d2.media_key, d2, platform="bilibili") is True
        assert len(reactive_calls) == 2
        assert reactive_calls[1][1] == "emb-from-watch-cfg"

        # 4. Proactive forwards ProactiveConfig.embedding_provider_id
        d3 = _digest("BV17x411w7KC", title="冷萃咖啡黄金比例")
        await store.mark_watched(d3.media_key, d3, source_channel="proactive_bilibili")
        orch = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=svc,
            bridge=CompanionBridge(object(), CompanionBridgeConfig()),
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "tmp"), enable_embedding_search=True),
            proactive_config=p_cfg,
        )
        assert await orch._safe_store_digest_embedding(d3) is True
        assert len(proactive_calls) == 1
        assert proactive_calls[0][1] == "emb-bge-m3"
        row3 = await store.get_video(d3.media_key)
        assert row3 is not None and row3["digest_embedding"] is not None

        # 5. Proactive falls back to watch_config.embedding_provider_id and handles empty slot ("")
        d4 = _digest("BV1Q541167Qg", title="摩卡壶微压萃取指南")
        await store.mark_watched(d4.media_key, d4, source_channel="proactive_bilibili")
        orch.proactive_config.embedding_provider_id = ""
        orch.watch_config = types.SimpleNamespace(
            enable_embedding_search=True,
            embedding_provider_id="emb-watch-fallback",
        )  # type: ignore[assignment]
        assert await orch._safe_store_digest_embedding(d4) is True
        assert len(proactive_calls) == 2
        assert proactive_calls[1][1] == "emb-watch-fallback"

        d5 = _digest("BV1xx411c7mD", title="冰滴咖啡慢萃记录")
        await store.mark_watched(d5.media_key, d5, source_channel="proactive_bilibili")
        orch.watch_config = types.SimpleNamespace(
            enable_embedding_search=True,
            embedding_provider_id="",
        )  # type: ignore[assignment]
        assert await orch._safe_store_digest_embedding(d5) is True
        assert len(proactive_calls) == 3
        assert proactive_calls[2][1] == ""
    finally:
        await store.close()
