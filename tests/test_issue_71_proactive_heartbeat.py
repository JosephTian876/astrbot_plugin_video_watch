# -*- coding: utf-8 -*-
"""Tests for Issue #71 Stage 1B: physically realistic start/finish watch heartbeats in proactive.py."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from video_watch.companion.bridge import ShareOutcome
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import WatchResult
from video_watch.models import (
    BrowseCandidate,
    HotTopic,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
)
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.store import WatchStore


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _compute_physical_played_time(*, duration_s: int, elapsed_s: float) -> int | None:
    """Mirror the Issue #71 physical constraint (`played_time <= max(1, int(elapsed_s))`)."""
    if elapsed_s <= 0:
        return None
    cap_by_elapsed = max(1, int(elapsed_s))
    if duration_s > 0:
        return min(cap_by_elapsed, max(1, int(duration_s * 0.85)))
    return cap_by_elapsed


def _make_bili_media(
    bvid: str = "BV1Ab411c7m1",
    *,
    aid: int = 123456,
    cid: int = 654321,
    duration_ms: int = 300_000,
    title: str = "手工咖啡冲煮技巧",
) -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        aid=aid,
        cid=cid,
        media_type="video",
        title=title,
        desc=title,
        tname="知识",
        duration_ms=duration_ms,
        share_url=f"https://www.bilibili.com/video/{bvid}",
        author=VideoAuthor(uid="88001", nickname="测试UP主"),
        stats=VideoStats(play_count=50000, digg_count=3200),
    )


def _make_bili_cand(
    bvid: str = "BV1Ab411c7m1",
    *,
    aid: int = 123456,
    cid: int = 654321,
    duration_ms: int = 300_000,
    title: str = "手工咖啡冲煮技巧",
) -> BrowseCandidate:
    media = _make_bili_media(
        bvid,
        aid=aid,
        cid=cid,
        duration_ms=duration_ms,
        title=title,
    )
    return BrowseCandidate(
        platform="bilibili",
        media_id=bvid,
        media_type="video",
        source_channel="bili_rcmd",
        title=title,
        desc=title,
        tname="知识",
        author_name="测试UP主",
        up_mid="88001",
        share_url=media.share_url,
        stats=VideoStats(play_count=50000, digg_count=3200),
        duration_s=duration_ms / 1000.0,
        media=media,
    )


def _make_douyin_cand(aweme_id: str = "7345678901234567890") -> BrowseCandidate:
    media = VideoMedia(
        platform="douyin",
        media_id=aweme_id,
        media_type="video",
        title="抖音测试视频",
        desc="抖音测试视频",
        duration_ms=60_000,
        share_url=f"https://www.douyin.com/video/{aweme_id}",
        author=VideoAuthor(uid="dy_u1", nickname="抖音作者"),
        stats=VideoStats(play_count=10000, digg_count=800),
    )
    return BrowseCandidate(
        platform="douyin",
        media_id=aweme_id,
        media_type="video",
        source_channel="douyin_feed",
        title="抖音测试视频",
        desc="抖音测试视频",
        author_name="抖音作者",
        share_url=media.share_url,
        stats=VideoStats(play_count=10000, digg_count=800),
        duration_s=60.0,
        media=media,
    )


def _make_digest(
    media_id: str = "BV1Ab411c7m1",
    *,
    platform: str = "bilibili",
    self_score: float = 8.8,
    is_pure_ad: bool = False,
) -> VideoDigest:
    url = (
        f"https://www.bilibili.com/video/{media_id}"
        if platform == "bilibili"
        else f"https://www.douyin.com/video/{media_id}"
    )
    return VideoDigest(
        platform=platform,  # type: ignore[arg-type]
        media_id=media_id,
        media_key=f"{platform}:{media_id}",
        title_or_desc="测试视频标题",
        author_name="测试UP主",
        share_url=url,
        summary="很扎实的实操内容",
        self_score=self_score,
        is_pure_ad=is_pure_ad,
        confidence="high",
        mode_used="keyframes_audio",
    )


class _FakeHttpTransport:
    async def fetch_hot_search(self, limit: int = 10) -> list[HotTopic]:
        return []


class _FakeBrowserTransport:
    def __init__(self, feed: list[BrowseCandidate] | None = None) -> None:
        self.feed = list(feed or [])

    async def browse_feed(self, *, limit: int = 10) -> list[BrowseCandidate]:
        return list(self.feed[:limit])


class _FakeBridge:
    async def record_watch_experience(self, *_a: Any, **_kw: Any) -> bool:
        return True

    async def get_recent_chat_context(self, *_a: Any, **_kw: Any) -> str:
        return ""

    def get_persona_taste_profile(self, *_a: Any, **_kw: Any) -> str:
        return ""


class _RecordingBiliClient:
    """Mock Bilibili client implementing strict v1.5.8 start/finish heartbeat signatures."""

    def __init__(
        self,
        *,
        rcmd: list[BrowseCandidate] | None = None,
        search_results: list[BrowseCandidate] | None = None,
        events: list[tuple[Any, ...]] | None = None,
        start_exc: BaseException | None = None,
        finish_exc: BaseException | None = None,
    ) -> None:
        self.rcmd = list(rcmd or [])
        self.search_results = list(search_results or [])
        self.events: list[tuple[Any, ...]] = events if events is not None else []
        self.start_calls: list[tuple[int, int]] = []
        self.finish_calls: list[dict[str, Any]] = []
        self.legacy_calls: list[tuple[Any, ...]] = []
        self.start_exc = start_exc
        self.finish_exc = finish_exc

    async def fetch_home_rcmd(self, *, limit: int = 10, fresh_idx: int = 1) -> list[BrowseCandidate]:
        return list(self.rcmd[:limit])

    async def search_videos(self, keyword: str, *, limit: int = 10) -> list[BrowseCandidate]:
        return list(self.search_results[:limit])

    async def report_watch_start(self, aid: int, cid: int) -> bool:
        self.start_calls.append((aid, cid))
        self.events.append(("start", aid, cid))
        if self.start_exc is not None:
            raise self.start_exc
        return True

    async def report_watch_finish(
        self,
        aid: int,
        cid: int,
        *,
        duration_s: int = 0,
        elapsed_s: float = 0.0,
    ) -> bool:
        played_time = _compute_physical_played_time(duration_s=duration_s, elapsed_s=elapsed_s)
        rec = {
            "aid": aid,
            "cid": cid,
            "duration_s": duration_s,
            "elapsed_s": elapsed_s,
            "played_time": played_time,
        }
        self.finish_calls.append(rec)
        self.events.append(("finish", aid, cid, duration_s, elapsed_s, played_time))
        if self.finish_exc is not None:
            raise self.finish_exc
        return played_time is not None

    async def report_watch_heartbeat(self, *args: Any, **kwargs: Any) -> bool:
        self.legacy_calls.append((args, kwargs))
        return True


class _BvidAcceptingBiliClient(_RecordingBiliClient):
    """Variant whose start/finish methods declare optional `bvid` keyword argument."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.received_bvids: list[tuple[str, str]] = []

    async def report_watch_start(self, aid: int, cid: int, *, bvid: str = "") -> bool:
        self.received_bvids.append(("start", bvid))
        return await super().report_watch_start(aid, cid)

    async def report_watch_finish(
        self,
        aid: int,
        cid: int,
        *,
        duration_s: int = 0,
        elapsed_s: float = 0.0,
        bvid: str = "",
    ) -> bool:
        self.received_bvids.append(("finish", bvid))
        return await super().report_watch_finish(
            aid, cid, duration_s=duration_s, elapsed_s=elapsed_s
        )


class _LegacyOnlyBiliClient:
    """Legacy mock implementing ONLY `report_watch_heartbeat` (no start/finish methods)."""

    def __init__(self, rcmd: list[BrowseCandidate] | None = None) -> None:
        self.rcmd = list(rcmd or [])
        self.heartbeat_calls: list[tuple[int, int, float, str]] = []

    async def fetch_home_rcmd(self, *, limit: int = 10, fresh_idx: int = 1) -> list[BrowseCandidate]:
        return list(self.rcmd[:limit])

    async def report_watch_heartbeat(
        self, aid: int, cid: int, duration_s: float, *, bvid: str = ""
    ) -> bool:
        self.heartbeat_calls.append((aid, cid, duration_s, bvid))
        return True


class _NoHeartbeatBiliClient:
    """Minimal mock with no heartbeat methods at all."""

    def __init__(self, rcmd: list[BrowseCandidate] | None = None) -> None:
        self.rcmd = list(rcmd or [])

    async def fetch_home_rcmd(self, *, limit: int = 10, fresh_idx: int = 1) -> list[BrowseCandidate]:
        return list(self.rcmd[:limit])


class _TimedWatchService:
    """Fake watch service that advances a fake clock to simulate real download+LLM watch duration."""

    def __init__(
        self,
        store: WatchStore,
        *,
        clock: _FakeClock,
        watch_elapsed_s: float,
        digest_map: dict[str, tuple[VideoDigest, VideoMedia]],
        events: list[tuple[Any, ...]] | None = None,
        from_cache: bool = False,
    ) -> None:
        self.store = store
        self.clock = clock
        self.watch_elapsed_s = float(watch_elapsed_s)
        self.digest_map = dict(digest_map)
        self.events: list[tuple[Any, ...]] = events if events is not None else []
        self.from_cache = from_cache

    async def watch_ref(
        self, target: str, *, source_channel: str = "", collect_thumbs: bool = False
    ) -> WatchResult:
        self.events.append(("watch_ref", target))
        if self.watch_elapsed_s > 0:
            self.clock.advance(self.watch_elapsed_s)
        for key, (digest, media) in self.digest_map.items():
            if key in target or target in key:
                if not digest.is_pure_ad:
                    await self.store.increment_usage(watches=1)
                return WatchResult(digest=digest, media=media, from_cache=self.from_cache)
        raise AssertionError(f"Unexpected watch_ref target: {target}")

    async def watch_media(
        self, media: VideoMedia, *, source_channel: str = "", collect_thumbs: bool = False
    ) -> WatchResult:
        self.events.append(("watch_media", media.media_id))
        if self.watch_elapsed_s > 0:
            self.clock.advance(self.watch_elapsed_s)
        digest, mapped_media = self.digest_map[media.media_id]
        if not digest.is_pure_ad:
            await self.store.increment_usage(watches=1)
        return WatchResult(digest=digest, media=mapped_media, from_cache=self.from_cache)


def _make_orchestrator(
    *,
    store: WatchStore,
    bili: Any,
    watch_svc: Any,
    clock: _FakeClock,
    http_transport: Any | None = None,
    browser_transport: Any | None = None,
    enable_watch_heartbeat: bool = True,
    browse_platforms: list[str] | None = None,
    browse_sources: list[str] | None = None,
) -> ProactiveBrowseOrchestrator:
    orch = ProactiveBrowseOrchestrator(
        http_transport=http_transport or _FakeHttpTransport(),  # type: ignore[arg-type]
        browser_transport=browser_transport,
        bili_http_client=bili,
        watch_service=watch_svc,
        bridge=_FakeBridge(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(browser_enabled=browser_transport is not None),
        proactive_config=ProactiveConfig(
            browse_platforms=browse_platforms or ["bilibili"],
            browse_sources=browse_sources or ["rcmd"],
            enable_bili_rcmd=True,
            enable_frequent_up_follow=False,
            share_min_score=7.0,
            enable_watch_heartbeat=enable_watch_heartbeat,
            explore_rate=0.0,
        ),
        clock=clock,
    )

    async def _fake_deliver(digest: VideoDigest, **_kw: Any) -> ShareOutcome:
        return ShareOutcome(accepted=True, channel="qq", delivered_count=1, reason="ok")

    orch.deliver_cross_channel_share = _fake_deliver  # type: ignore[method-assign]
    return orch


# ---------------------------------------------------------------------------
# 1. Start -> Real Elapsed Watch -> Finish ordering & physical played_time cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_active_share_heartbeat_order_and_real_elapsed_constraint(tmp_path: Path) -> None:
    """Bilibili watch triggers start -> watch (12.5s elapsed) -> finish(elapsed_s=12.5), never 85% on 0s."""
    store = WatchStore(tmp_path / "active_hb.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(1000.0)
        events: list[tuple[Any, ...]] = []
        cand = _make_bili_cand("BV1Ab411c7m1", aid=11101, cid=22201, duration_ms=300_000)
        digest = _make_digest("BV1Ab411c7m1", self_score=8.9)
        bili = _RecordingBiliClient(rcmd=[cand], events=events)
        watch_svc = _TimedWatchService(
            store,
            clock=clock,
            watch_elapsed_s=12.5,
            digest_map={"BV1Ab411c7m1": (digest, cand.media)},  # type: ignore[dict-item]
            events=events,
        )
        orch = _make_orchestrator(store=store, bili=bili, watch_svc=watch_svc, clock=clock)

        res = await orch.run_once(dry_run=False, bypass_role_gate=True)
        assert res.status == "shared"
        assert res.watched_count == 1
        assert [e[0] for e in events] == ["start", "watch_ref", "finish"]
        assert bili.start_calls == [(11101, 22201)]
        assert len(bili.finish_calls) == 1
        fin = bili.finish_calls[0]
        assert fin["aid"] == 11101
        assert fin["cid"] == 22201
        assert fin["duration_s"] == 300
        assert fin["elapsed_s"] == pytest.approx(12.5)
        # Physical constraint: 12s elapsed on a 300s video caps played_time to 12s (NOT 255s!)
        assert fin["played_time"] == 12
        assert bili.legacy_calls == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_zero_elapsed_watch_never_reports_85_percent_played_time(tmp_path: Path) -> None:
    """When elapsed_s == 0.0, finish receives elapsed_s=0.0 so physical played_time is None (never 85%)."""
    store = WatchStore(tmp_path / "zero_elapsed.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(2000.0)
        events: list[tuple[Any, ...]] = []
        cand = _make_bili_cand("BV1Cd411c7m2", aid=11102, cid=22202, duration_ms=300_000)
        digest = _make_digest("BV1Cd411c7m2", self_score=8.5)
        bili = _RecordingBiliClient(rcmd=[cand], events=events)
        watch_svc = _TimedWatchService(
            store,
            clock=clock,
            watch_elapsed_s=0.0,
            digest_map={"BV1Cd411c7m2": (digest, cand.media)},  # type: ignore[dict-item]
            events=events,
        )
        orch = _make_orchestrator(store=store, bili=bili, watch_svc=watch_svc, clock=clock)

        res = await orch.run_once(dry_run=False, bypass_role_gate=True)
        assert res.status == "shared"
        assert [e[0] for e in events] == ["start", "watch_ref", "finish"]
        assert bili.finish_calls[0]["elapsed_s"] == 0.0
        assert bili.finish_calls[0]["played_time"] is None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_silent_browse_and_watchlist_paths_report_start_elapsed_finish(tmp_path: Path) -> None:
    """Silent browse (Site B) and Watchlist topic/direct paths (Site A) report real elapsed time."""
    store = WatchStore(tmp_path / "silent_wl.sqlite3")
    await store.initialize()
    try:
        # 1. Silent browse (channel_override="none") with optional-bvid client
        clock = _FakeClock(3000.0)
        events: list[tuple[Any, ...]] = []
        cand = _make_bili_cand("BV1Ef411c7m3", aid=11103, cid=22203, duration_ms=100_000)
        digest = _make_digest("BV1Ef411c7m3", self_score=8.2)
        bili = _BvidAcceptingBiliClient(rcmd=[cand], events=events)
        watch_svc = _TimedWatchService(
            store,
            clock=clock,
            watch_elapsed_s=150.0,
            digest_map={"BV1Ef411c7m3": (digest, cand.media)},  # type: ignore[dict-item]
            events=events,
        )
        orch = _make_orchestrator(store=store, bili=bili, watch_svc=watch_svc, clock=clock)
        res = await orch.run_once(dry_run=False, channel_override="none", bypass_role_gate=True)
        assert res.status == "watched_silent"
        assert [e[0] for e in events] == ["start", "watch_ref", "finish"]
        assert bili.finish_calls[0]["elapsed_s"] == pytest.approx(150.0)
        # Elapsed 150s on 100s video is still capped at 85% duration (85s)
        assert bili.finish_calls[0]["played_time"] == 85
        assert bili.received_bvids == [("start", "BV1Ef411c7m3"), ("finish", "BV1Ef411c7m3")]

        # 2. Watchlist topic search -> start before watch, finish after real watch elapsed
        events2: list[tuple[Any, ...]] = []
        await store.add_watchlist_item("手冲咖啡教程", platform="bilibili")
        wl_cand = _make_bili_cand("BV1Gh411c7m4", aid=11104, cid=22204, duration_ms=200_000)
        wl_digest = _make_digest("BV1Gh411c7m4", self_score=8.0)
        bili2 = _RecordingBiliClient(search_results=[wl_cand], events=events2)
        watch_svc2 = _TimedWatchService(
            store,
            clock=clock,
            watch_elapsed_s=19.0,
            digest_map={"BV1Gh411c7m4": (wl_digest, wl_cand.media)},  # type: ignore[dict-item]
            events=events2,
        )
        orch2 = _make_orchestrator(store=store, bili=bili2, watch_svc=watch_svc2, clock=clock)
        res2 = await orch2.run_once(dry_run=False, bypass_role_gate=True)
        assert res2.status == "shared"
        assert [e[0] for e in events2] == ["start", "watch_ref", "finish"]
        assert bili2.finish_calls[0]["elapsed_s"] == pytest.approx(19.0)
        assert bili2.finish_calls[0]["played_time"] == 19

        # 3. Watchlist direct BV target (aid/cid discovered during watch_ref) -> single real-elapsed finish
        await store.add_watchlist_item("BV1Jk411c7m5", platform="bilibili")
        wl_direct_media = _make_bili_media("BV1Jk411c7m5", aid=11119, cid=22219, duration_ms=180_000)
        bili3 = _RecordingBiliClient()
        orch3 = _make_orchestrator(
            store=store,
            bili=bili3,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=23.4,
                digest_map={"BV1Jk411c7m5": (_make_digest("BV1Jk411c7m5"), wl_direct_media)},
            ),
            clock=clock,
        )
        res3 = await orch3.run_once(dry_run=False, bypass_role_gate=True)
        assert res3.status == "shared"
        assert bili3.start_calls == []
        assert len(bili3.finish_calls) == 1
        assert bili3.finish_calls[0]["aid"] == 11119
        assert bili3.finish_calls[0]["elapsed_s"] == pytest.approx(23.4)
        assert bili3.finish_calls[0]["played_time"] == 23
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 2. Fail-open on Exception & CancelledError pass-through
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_heartbeat_exceptions_are_strictly_fail_open(tmp_path: Path) -> None:
    """Errors in report_watch_start or report_watch_finish never interrupt watching or sharing."""
    store = WatchStore(tmp_path / "fail_open.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(4000.0)
        # Case A: start raises RuntimeError -> watch and finish still succeed
        cand_a = _make_bili_cand("BV1Ij411c7m5", aid=11105, cid=22205, duration_ms=120_000)
        bili_a = _RecordingBiliClient(rcmd=[cand_a], start_exc=RuntimeError("start boom"))
        orch_a = _make_orchestrator(
            store=store,
            bili=bili_a,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=8.0,
                digest_map={"BV1Ij411c7m5": (_make_digest("BV1Ij411c7m5"), cand_a.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res_a = await orch_a.run_once(dry_run=False, bypass_role_gate=True)
        assert res_a.status == "shared"
        assert len(bili_a.start_calls) == 1
        assert len(bili_a.finish_calls) == 1
        assert bili_a.legacy_calls == []

        # Case B: finish raises RuntimeError -> run_once still completes cleanly without double-calling legacy
        cand_b = _make_bili_cand("BV1Kl411c7m6", aid=11106, cid=22206, duration_ms=120_000)
        bili_b = _RecordingBiliClient(rcmd=[cand_b], finish_exc=RuntimeError("finish boom"))
        orch_b = _make_orchestrator(
            store=store,
            bili=bili_b,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=9.0,
                digest_map={"BV1Kl411c7m6": (_make_digest("BV1Kl411c7m6"), cand_b.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res_b = await orch_b.run_once(dry_run=False, bypass_role_gate=True)
        assert res_b.status == "shared"
        assert len(bili_b.start_calls) == 1
        assert len(bili_b.finish_calls) == 1
        assert bili_b.legacy_calls == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_heartbeat_cancelled_error_propagates(tmp_path: Path) -> None:
    """asyncio.CancelledError in either report_watch_start or report_watch_finish MUST propagate."""
    store = WatchStore(tmp_path / "cancel.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(5000.0)
        # 1. CancelledError in start
        cand_a = _make_bili_cand("BV1Mn411c7m7", aid=11107, cid=22207)
        orch_a = _make_orchestrator(
            store=store,
            bili=_RecordingBiliClient(rcmd=[cand_a], start_exc=asyncio.CancelledError()),
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=5.0,
                digest_map={"BV1Mn411c7m7": (_make_digest("BV1Mn411c7m7"), cand_a.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        with pytest.raises(asyncio.CancelledError):
            await orch_a.run_once(dry_run=False, bypass_role_gate=True)

        # 2. CancelledError in finish
        cand_b = _make_bili_cand("BV1Op411c7m8", aid=11108, cid=22208)
        orch_b = _make_orchestrator(
            store=store,
            bili=_RecordingBiliClient(rcmd=[cand_b], finish_exc=asyncio.CancelledError()),
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=5.0,
                digest_map={"BV1Op411c7m8": (_make_digest("BV1Op411c7m8"), cand_b.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        with pytest.raises(asyncio.CancelledError):
            await orch_b.run_once(dry_run=False, bypass_role_gate=True)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Guards: dry_run, non-Bilibili, pure-ad, cache hit, disabled, legacy mocks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dry_run_non_bilibili_pure_ad_cache_hit_and_disabled_guards(tmp_path: Path) -> None:
    """Zero heartbeats on dry_run / Douyin / disabled; zero finish heartbeat on pure-ad / cache hit."""
    store = WatchStore(tmp_path / "guards.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(6000.0)

        # 1. dry_run=True -> ZERO start & ZERO finish (normal browse)
        cand_dry = _make_bili_cand("BV1Qr411c7m9", aid=11109, cid=22209)
        bili_dry = _RecordingBiliClient(rcmd=[cand_dry])
        orch_dry = _make_orchestrator(
            store=store,
            bili=bili_dry,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=10.0,
                digest_map={"BV1Qr411c7m9": (_make_digest("BV1Qr411c7m9"), cand_dry.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res_dry = await orch_dry.run_once(dry_run=True, bypass_role_gate=True)
        assert res_dry.status == "watched_dry_run"
        assert bili_dry.start_calls == []
        assert bili_dry.finish_calls == []
        assert bili_dry.legacy_calls == []

        # 2. dry_run=True on Watchlist -> ZERO start & ZERO finish
        await store.add_watchlist_item("BV1St411c7m0", platform="bilibili")
        wl_media = _make_bili_media("BV1St411c7m0", aid=11110, cid=22210)
        bili_wl_dry = _RecordingBiliClient()
        orch_wl_dry = _make_orchestrator(
            store=store,
            bili=bili_wl_dry,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=10.0,
                digest_map={"BV1St411c7m0": (_make_digest("BV1St411c7m0"), wl_media)},
            ),
            clock=clock,
        )
        res_wl_dry = await orch_wl_dry.run_once(dry_run=True, bypass_role_gate=True)
        assert res_wl_dry.status == "watched_dry_run"
        assert bili_wl_dry.start_calls == []
        assert bili_wl_dry.finish_calls == []

        # 3. Non-Bilibili (Douyin) -> ZERO start & ZERO finish
        dy_cand = _make_douyin_cand("7345678901234567890")
        bili_dy = _RecordingBiliClient()
        orch_dy = _make_orchestrator(
            store=store,
            bili=bili_dy,
            browser_transport=_FakeBrowserTransport(feed=[dy_cand]),
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=10.0,
                digest_map={
                    "7345678901234567890": (
                        _make_digest("7345678901234567890", platform="douyin"),
                        dy_cand.media,  # type: ignore[arg-type]
                    )
                },
            ),
            clock=clock,
            browse_platforms=["douyin"],
            browse_sources=["feed"],
        )
        res_dy = await orch_dy.run_once(dry_run=False, bypass_role_gate=True)
        assert res_dy.status == "shared"
        assert bili_dy.start_calls == []
        assert bili_dy.finish_calls == []

        # 4. Pure ad -> skipped, ZERO finish heartbeat
        cand_ad = _make_bili_cand("BV1Uv411c7m1", aid=11111, cid=22211)
        bili_ad = _RecordingBiliClient(rcmd=[cand_ad])
        orch_ad = _make_orchestrator(
            store=store,
            bili=bili_ad,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=10.0,
                digest_map={
                    "BV1Uv411c7m1": (
                        _make_digest("BV1Uv411c7m1", is_pure_ad=True),
                        cand_ad.media,  # type: ignore[arg-type]
                    )
                },
            ),
            clock=clock,
        )
        res_ad = await orch_ad.run_once(dry_run=False, bypass_role_gate=True)
        assert res_ad.status == "skipped_pure_ad"
        assert bili_ad.finish_calls == []
        assert bili_ad.legacy_calls == []

        # 5. Cache hit (`from_cache=True`) -> ZERO finish heartbeat
        cand_cache = _make_bili_cand("BV1Wx411c7m2", aid=11112, cid=22212)
        bili_cache = _RecordingBiliClient(rcmd=[cand_cache])
        orch_cache = _make_orchestrator(
            store=store,
            bili=bili_cache,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=0.0,
                digest_map={"BV1Wx411c7m2": (_make_digest("BV1Wx411c7m2"), cand_cache.media)},  # type: ignore[dict-item]
                from_cache=True,
            ),
            clock=clock,
        )
        res_cache = await orch_cache.run_once(dry_run=False, bypass_role_gate=True)
        assert res_cache.status == "shared"
        assert bili_cache.finish_calls == []

        # 6. enable_watch_heartbeat=False -> ZERO calls
        cand_off = _make_bili_cand("BV1Yz411c7m3", aid=11113, cid=22213)
        bili_off = _RecordingBiliClient(rcmd=[cand_off])
        orch_off = _make_orchestrator(
            store=store,
            bili=bili_off,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=10.0,
                digest_map={"BV1Yz411c7m3": (_make_digest("BV1Yz411c7m3"), cand_off.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
            enable_watch_heartbeat=False,
        )
        res_off = await orch_off.run_once(dry_run=False, bypass_role_gate=True)
        assert res_off.status == "shared"
        assert bili_off.start_calls == []
        assert bili_off.finish_calls == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_legacy_and_minimal_mock_clients_remain_fully_compatible(tmp_path: Path) -> None:
    """Old mock clients without report_watch_start/report_watch_finish never crash and preserve fallback."""
    store = WatchStore(tmp_path / "legacy.sqlite3")
    await store.initialize()
    try:
        clock = _FakeClock(7000.0)
        # 1. Legacy mock with only `report_watch_heartbeat`
        cand_leg = _make_bili_cand("BV1Za411c7m4", aid=11114, cid=22214)
        bili_leg = _LegacyOnlyBiliClient(rcmd=[cand_leg])
        orch_leg = _make_orchestrator(
            store=store,
            bili=bili_leg,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=6.0,
                digest_map={"BV1Za411c7m4": (_make_digest("BV1Za411c7m4"), cand_leg.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res_leg = await orch_leg.run_once(dry_run=False, bypass_role_gate=True)
        assert res_leg.status == "shared"
        assert len(bili_leg.heartbeat_calls) == 1
        assert bili_leg.heartbeat_calls[0][0] == 11114

        # 2. Minimal mock with NO heartbeat methods at all -> safe no-op
        cand_min = _make_bili_cand("BV1Zb411c7m5", aid=11115, cid=22215)
        orch_min = _make_orchestrator(
            store=store,
            bili=_NoHeartbeatBiliClient(rcmd=[cand_min]),
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=6.0,
                digest_map={"BV1Zb411c7m5": (_make_digest("BV1Zb411c7m5"), cand_min.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res_min = await orch_min.run_once(dry_run=False, bypass_role_gate=True)
        assert res_min.status == "shared"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_e2e_orchestrator_with_real_bilibili_http_client_physical_played_time(
    tmp_path: Path,
) -> None:
    """End-to-end with real BilibiliHttpClient: 12.5s watch posts played_time=0 then 12; 0s watch skips finish POST."""
    store = WatchStore(tmp_path / "e2e_real_bili.sqlite3")
    await store.initialize()
    wcfg = WatchConfig(temp_dir=str(tmp_path / "tmp"))
    auth = BilibiliAuthManager(tmp_path / "bili_session.json", config=wcfg)
    auth._sessdata = "fake_sess"
    auth._bili_jct = "fake_csrf"
    auth._dede_user_id = "12345"
    bili = BilibiliHttpClient(auth, wcfg)
    try:
        posted_forms: list[dict[str, Any]] = []

        async def _fake_api_post(url: str, *, data: dict[str, Any] | None = None, **_kw: Any) -> dict[str, Any]:
            posted_forms.append({"url": url, "data": dict(data or {})})
            return {"code": 0}

        bili._api_post = _fake_api_post  # type: ignore[method-assign]

        # Case 1: 12.5s real elapsed time on 300s video -> played_time=0 (start) then played_time=12 (NOT 255!)
        clock = _FakeClock(8000.0)
        cand1 = _make_bili_cand("BV1Zc411c7m6", aid=11116, cid=22216, duration_ms=300_000)

        async def _fake_rcmd_1(**_kw: Any) -> list[BrowseCandidate]:
            return [cand1]

        bili.fetch_home_rcmd = _fake_rcmd_1  # type: ignore[method-assign]
        orch1 = _make_orchestrator(
            store=store,
            bili=bili,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=12.5,
                digest_map={"BV1Zc411c7m6": (_make_digest("BV1Zc411c7m6"), cand1.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res1 = await orch1.run_once(dry_run=False, bypass_role_gate=True)
        assert res1.status == "shared"
        assert len(posted_forms) == 2
        assert posted_forms[0]["data"]["played_time"] == 0
        assert posted_forms[0]["data"]["play_type"] == 1
        assert posted_forms[0]["data"]["bvid"] == "BV1Zc411c7m6"
        assert posted_forms[1]["data"]["played_time"] == 12
        assert posted_forms[1]["data"]["play_type"] == 0
        assert posted_forms[1]["data"]["bvid"] == "BV1Zc411c7m6"

        # Case 2: 0.0s instant watch on 300s video -> ONLY start POST, ZERO fake 85% finish POST
        posted_forms.clear()
        cand2 = _make_bili_cand("BV1Zd411c7m7", aid=11117, cid=22217, duration_ms=300_000)

        async def _fake_rcmd_2(**_kw: Any) -> list[BrowseCandidate]:
            return [cand2]

        bili.fetch_home_rcmd = _fake_rcmd_2  # type: ignore[method-assign]
        orch2 = _make_orchestrator(
            store=store,
            bili=bili,
            watch_svc=_TimedWatchService(
                store,
                clock=clock,
                watch_elapsed_s=0.0,
                digest_map={"BV1Zd411c7m7": (_make_digest("BV1Zd411c7m7"), cand2.media)},  # type: ignore[dict-item]
            ),
            clock=clock,
        )
        res2 = await orch2.run_once(dry_run=False, bypass_role_gate=True)
        assert res2.status == "shared"
        assert len(posted_forms) == 1
        assert posted_forms[0]["data"]["played_time"] == 0
        assert posted_forms[0]["data"]["play_type"] == 1
    finally:
        await bili.close()
        await auth.close()
        await store.close()
