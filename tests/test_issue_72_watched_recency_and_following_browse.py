"""Regression tests for Issue #72:
1. `search_watched` supports optional/empty/pure-generic recency queries in reverse chronological
   order, SQL-level filtering of `state in ('watched', 'shared')` + genuine content (zero
   starvation under many `skipped` / empty-shell / pure-ad rows), while NEVER hijacking topical
   queries that contain time words (e.g. "最近很火的猫咪", "今天做的甜品", "recent minecraft").
2. Clear tool docstring boundaries for `search_watched`, `video_hot`, and `video_browse`.
3. `video_browse` / `_format_browse_candidates` honors `proactive.bili_following_only = True`
   when `keyword` is empty: prefers `fetch_following_videos(max_age_days=7, limit=n)`, never pads
   `< limit` following results with popular videos, strictly propagates `CancelledError` /
   `RateLimitError` / risk-cooldown / emergency read-only errors with zero `fetch_popular()` calls,
   and safely falls back to `fetch_popular(limit=n)` on empty following or non-risk transient errors.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_main_v1_3_0 import _DummyContext, _DummyEvent, _load_main_with_stubs
from video_watch.companion.reactive import CIRCUIT_BILI_RATE_LIMIT
from video_watch.models import BrowseCandidate, VideoDigest
from video_watch.providers.base import (
    BilibiliTransportError,
    CaptchaError,
    RateLimitError,
)


def _make_digest(
    media_id: str,
    *,
    platform: str = "bilibili",
    title: str,
    author: str = "测试UP",
    summary: str = "",
    impression: str = "",
    tags: list[str] | None = None,
    is_pure_ad: bool = False,
    mode_used: str = "native_video",
) -> VideoDigest:
    mkey = f"{platform}:{media_id}"
    url = (
        f"https://www.bilibili.com/video/{media_id}"
        if platform == "bilibili"
        else f"https://www.douyin.com/video/{media_id}"
    )
    return VideoDigest(
        platform=platform,
        media_id=media_id,
        media_key=mkey,
        author_name=author,
        title_or_desc=title,
        share_url=url,
        summary=summary,
        impression=impression,
        tags=list(tags or ()),
        self_score=8.3,
        taste_reason="内容扎实有意思",
        mode_used=mode_used,
        confidence="high",
        is_pure_ad=is_pure_ad,
    )


def _make_cand(bvid: str, title: str, author: str, *, source_channel: str = "following") -> BrowseCandidate:
    return BrowseCandidate(
        platform="bilibili",
        media_id=bvid,
        title=title,
        desc=title,
        author_name=author,
        duration_s=125.0,
        share_url=f"https://www.bilibili.com/video/{bvid}",
        source_channel=source_channel,
    )


# ---------------------------------------------------------------------------
# 1. Pure generic recency detector precision (zero topical hijacking)
# ---------------------------------------------------------------------------


def test_recency_query_detector_precision_and_no_topical_hijacking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "det")
    is_recent = main_mod._is_recent_recency_query

    positives = [
        "",
        "   ",
        "？？？",
        "...",
        "最近",
        "近期",
        "刚刚",
        "刚才",
        "今天",
        "最新",
        "全部",
        "刷到啥",
        "刷到啥了",
        "刷了什么",
        "看了啥",
        "最近刷到啥了",
        "最近刷到什么好玩的了？",
        "今天看了什么",
        "今天看了什么视频",
        "你最近都看了些啥呀",
        "刚刚刷了点什么视频吗",
        "近期看过哪些作品",
        "最近看过的视频",
        "recent",
        "RECENT",
        "latest",
        "today",
        "all",
        "recently watched",
        "recent videos",
    ]
    for q in positives:
        assert is_recent(q) is True, f"Expected recency match for {q!r}"

    negatives = [
        "最近很火的猫咪",
        "今天做的甜品",
        "recent minecraft",
        "latest iphone",
        "today cooking",
        "all star",
        "history of china",
        "最近看了什么猫视频",
        "今天刷到什么美食了",
        "最近刷到的手工榫卯",
        "刚刚看的木工视频",
        "刷到一只小狗",
        "看过什么电影",
        "手工榫卯",
        "不存在的深海巨兽词条",
        "刷",
        "看",
        "什么",
    ]
    for q in negatives:
        assert is_recent(q) is False, f"Topical query must NOT be hijacked: {q!r}"


# ---------------------------------------------------------------------------
# 2. `search_watched` empty/generic recency, skipped/empty-shell anti-starvation,
#    topical FTS5 preservation, and docstring boundaries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_watched_recency_anti_starvation_topical_preservation_and_docstrings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "sw_data")
    ctx = _DummyContext()
    plugin = main_mod.VideoWatchPlugin(
        ctx,
        {
            "memory": {"enable_embedding_search": False},
            "proactive": {"auto_browse_enabled": False},
        },
    )
    await plugin.initialize()
    try:
        assert plugin.store is not None
        ev = _DummyEvent()

        # Verify optional `query: str = ""` signature and docstring boundaries
        sig = inspect.signature(plugin.search_watched)
        assert sig.parameters["query"].default == ""
        sw_doc = inspect.getdoc(plugin.search_watched) or ""
        hot_doc = inspect.getdoc(plugin.video_hot) or ""
        browse_doc = inspect.getdoc(plugin.video_browse) or ""
        assert 'query=""' in sw_doc and "时间倒序" in sw_doc
        assert "全站热榜" in hot_doc and "严禁" in hot_doc and "search_watched" in hot_doc
        assert "bili_following_only" in browse_doc and "关注" in browse_doc and "兜底" in browse_doc

        # Empty store returns honest empty notice
        assert "还没有真实看过" in await plugin.search_watched(ev)

        # Insert 3 genuine watched/shared videos with controlled timestamps
        d_old = _make_digest(
            "BV1Iss72Old1",
            platform="bilibili",
            title="老片：手冲咖啡基础",
            author="咖啡老哥",
            summary="讲解了手冲咖啡的水温与闷蒸比例。",
            tags=["咖啡"],
        )
        d_mid = _make_digest(
            "7312345678901230002",
            platform="douyin",
            title="中片：深夜烤串实拍",
            author="夜市小周",
            summary="",
            impression="串串滋滋冒油的画面特别下饭。",
            tags=["烧烤"],
        )
        d_new = _make_digest(
            "BV1Iss72New3",
            platform="bilibili",
            title="新片：Rust 异步运行时拆解",
            author="系统程序员阿林",
            summary="拆解了任务唤醒队列和工作窃取调度的核心实现。",
            tags=["编程", "Rust"],
        )
        await plugin.store.mark_watched(d_old.media_key, d_old, source_channel="proactive")
        await plugin.store.mark_watched(d_mid.media_key, d_mid, source_channel="reactive")
        await plugin.store.mark_watched(d_new.media_key, d_new, source_channel="proactive")
        await plugin.store.mark_shared(d_new.media_key)

        # Seed MORE than `limit` newer `skipped`, empty-shell `watched`, and `pure_ad` rows
        # to prove SQL-level filtering + batch scanning NEVER starves real watched records!
        base_ts = 1_900_000_000.0
        async with plugin.store._lock:
            conn = plugin.store._require_conn()
            await conn.execute(
                "UPDATE videos SET updated_at = ? WHERE media_key = ?",
                (base_ts + 10.0, d_old.media_key),
            )
            await conn.execute(
                "UPDATE videos SET updated_at = ? WHERE media_key = ?",
                (base_ts + 20.0, d_mid.media_key),
            )
            await conn.execute(
                "UPDATE videos SET updated_at = ? WHERE media_key = ?",
                (base_ts + 30.0, d_new.media_key),
            )
            # 25 newer skipped records
            for i in range(25):
                mk = f"bilibili:BV1Skip72{i:04d}"
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO videos
                    (media_key, platform, media_id, state, title, desc, author_name,
                     digest_json, created_at, updated_at)
                    VALUES (?, 'bilibili', ?, 'skipped', ?, ?, '跳过UP', ?, ?, ?)
                    """,
                    (
                        mk,
                        f"BV1Skip72{i:04d}",
                        f"被跳过视频{i}",
                        f"被跳过视频{i}",
                        json.dumps({"summary": f"不应出现的跳过摘要{i}"}, ensure_ascii=False),
                        base_ts + 100.0 + i,
                        base_ts + 100.0 + i,
                    ),
                )
            # 125 newer empty-shell `watched` records (> single 100-row batch, proves multi-batch zero starvation!)
            for i in range(125):
                mk = f"bilibili:BV1Empt72{i:04d}"
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO videos
                    (media_key, platform, media_id, state, title, desc, author_name,
                     digest_json, created_at, updated_at)
                    VALUES (?, 'bilibili', ?, 'watched', ?, ?, '空壳UP', ?, ?, ?)
                    """,
                    (
                        mk,
                        f"BV1Empt72{i:04d}",
                        f"空壳视频{i}",
                        f"空壳视频{i}",
                        json.dumps({"summary": "   ", "impression": ""}, ensure_ascii=False),
                        base_ts + 200.0 + i,
                        base_ts + 200.0 + i,
                    ),
                )
            # 1 newer pure-ad record marked watched
            ad_digest = _make_digest(
                "BV1PureAd720",
                title="纯广告恰饭视频",
                summary="检测到该作品疑似纯商业推广",
                is_pure_ad=True,
                mode_used="pure_ad_skipped",
            )
            await conn.execute(
                """
                INSERT OR REPLACE INTO videos
                (media_key, platform, media_id, state, title, desc, author_name,
                 mode_used, digest_json, created_at, updated_at)
                VALUES (?, 'bilibili', ?, 'watched', ?, ?, '广告UP', 'pure_ad_skipped', ?, ?, ?)
                """,
                (
                    ad_digest.media_key,
                    ad_digest.media_id,
                    ad_digest.title_or_desc,
                    ad_digest.title_or_desc,
                    ad_digest.to_json(),
                    base_ts + 300.0,
                    base_ts + 300.0,
                ),
            )
            await conn.commit()

        # 1. Default omitted query & generic Chinese/English recency phrases return real watched in reverse time order
        for q_call in (None, "", "   ", "最近刷到啥了", "今天看了什么", "recent", "latest", "today"):
            if q_call is None:
                out = await plugin.search_watched(ev, top_k=5)
            else:
                out = await plugin.search_watched(ev, q_call, top_k=5)
            assert "最近看过的视频记录" in out
            assert "新片：Rust 异步运行时拆解" in out
            assert "@系统程序员阿林" in out
            assert "中片：深夜烤串实拍" in out
            assert "串串滋滋冒油的画面特别下饭" in out
            assert "老片：手冲咖啡基础" in out
            assert "被跳过视频" not in out
            assert "空壳视频" not in out
            assert "纯广告恰饭视频" not in out
            # Strict reverse chronological order: new -> mid -> old
            assert out.index("新片：Rust 异步运行时拆解") < out.index("中片：深夜烤串实拍")
            assert out.index("中片：深夜烤串实拍") < out.index("老片：手冲咖啡基础")

        # 2. Platform filter works in recency mode
        bili_recent = await plugin.search_watched(ev, "", platform="bilibili", top_k=5)
        assert "新片：Rust 异步运行时拆解" in bili_recent
        assert "老片：手冲咖啡基础" in bili_recent
        assert "深夜烤串实拍" not in bili_recent

        # 3. Topical queries containing time words MUST NOT be hijacked into recency list!
        for topical_miss in ("最近很火的猫咪", "今天做的甜品", "recent minecraft"):
            res_miss = await plugin.search_watched(ev, topical_miss, top_k=5)
            assert "最近看过的视频记录" not in res_miss
            assert "暂未找到" in res_miss
            assert "Rust 异步运行时拆解" not in res_miss
            assert "手冲咖啡基础" not in res_miss

        # Topical query with a time word that matches one watched video runs FTS5 (only hits that video)
        res_topical_hit = await plugin.search_watched(ev, "最近看的Rust异步", top_k=5)
        assert "已看视频记忆检索：最近看的Rust异步" in res_topical_hit
        assert "新片：Rust 异步运行时拆解" in res_topical_hit
        assert "老片：手冲咖啡基础" not in res_topical_hit
        assert "中片：深夜烤串实拍" not in res_topical_hit

        # 4. Normal FTS5 keyword search continues to work cleanly
        res_fts = await plugin.search_watched(ev, "手冲咖啡", top_k=5)
        assert "已看视频记忆检索：手冲咖啡" in res_fts
        assert "老片：手冲咖啡基础" in res_fts
        assert "深夜烤串实拍" not in res_fts
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 3. `_format_browse_candidates` / `video_browse` with `bili_following_only`
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_video_browse_bili_following_only_all_branches_and_risk_propagation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "browse_data")
    warn_logs: list[str] = []

    def _capture_warn(msg: str, *args: Any, **_kw: Any) -> None:
        warn_logs.append(msg % args if args else str(msg))

    monkeypatch.setattr(main_mod.logger, "warning", _capture_warn)
    ctx = _DummyContext()
    plugin = main_mod.VideoWatchPlugin(
        ctx,
        {
            "proactive": {
                "auto_browse_enabled": False,
                "bili_following_only": True,
            },
        },
    )
    await plugin.initialize()
    try:
        assert plugin.store is not None
        ev = _DummyEvent()

        class _FakeBiliClient:
            def __init__(self) -> None:
                self.following_calls: list[tuple[int, int]] = []
                self.popular_calls: list[int] = []
                self.search_calls: list[tuple[str, int]] = []
                self.following_result: list[BrowseCandidate] = []
                self.following_exc: BaseException | None = None
                self.popular_result: list[BrowseCandidate] = [
                    _make_cand("BV1Pop720001", "全站热门候选1", "热门UP甲", source_channel="popular"),
                    _make_cand("BV1Pop720002", "全站热门候选2", "热门UP乙", source_channel="popular"),
                ]

            async def fetch_following_videos(
                self, *, max_age_days: int = 7, limit: int = 20
            ) -> list[BrowseCandidate]:
                self.following_calls.append((max_age_days, limit))
                if self.following_exc is not None:
                    raise self.following_exc
                return list(self.following_result)

            async def fetch_popular(self, *, limit: int = 10) -> list[BrowseCandidate]:
                self.popular_calls.append(limit)
                return list(self.popular_result[:limit])

            async def search_videos(self, keyword: str, *, limit: int = 15) -> list[BrowseCandidate]:
                self.search_calls.append((keyword, limit))
                return [_make_cand("BV1Src720001", f"搜索命中-{keyword}", "搜索UP")]

        fake_bili = _FakeBiliClient()
        plugin.bili_http_client = fake_bili  # type: ignore[assignment]

        # Branch 1: bili_following_only=True + following returns fewer than limit (2 < 5)
        # -> returns 【B站关注UP主最新视频候选】, NEVER pads with fetch_popular()!
        fake_bili.following_result = [
            _make_cand("BV1Fol720001", "关注UP新作1", "常看UP甲"),
            _make_cand("BV1Fol720002", "关注UP新作2", "常看UP乙"),
        ]
        res_follow = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "【B站关注UP主最新视频候选】" in res_follow
        assert "关注UP新作1" in res_follow and "关注UP新作2" in res_follow
        assert "全站热门候选" not in res_follow
        assert fake_bili.following_calls == [(7, 5)]
        assert fake_bili.popular_calls == []

        # Branch 1b: platform="all" with bili_following_only=True also uses following for Bilibili section
        fake_bili.following_calls.clear()
        fake_bili.popular_calls.clear()
        res_all_follow = await plugin.video_browse(ev, keyword="", platform="all", limit=5)
        assert "【B站关注UP主最新视频候选】" in res_all_follow
        assert "全站热门候选" not in res_all_follow
        assert fake_bili.following_calls == [(7, 5)]
        assert fake_bili.popular_calls == []

        # Branch 2: bili_following_only=True + empty following (or logged out) -> warns & falls back to popular
        fake_bili.following_result = []
        warn_logs.clear()
        res_empty = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "【B站热门视频候选（关注列表暂无新片，已自动兜底）】" in res_empty
        assert "全站热门候选1" in res_empty
        assert fake_bili.popular_calls == [5]
        assert any("关注列表暂无新片" in m for m in warn_logs)

        # Branch 3: bili_following_only=True + non-risk transient error -> warns & falls back to popular
        fake_bili.popular_calls.clear()
        fake_bili.following_exc = BilibiliTransportError("transient socket reset")
        warn_logs.clear()
        res_err_fb = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "【B站热门视频候选（关注动态拉取异常，已自动兜底）】" in res_err_fb
        assert "全站热门候选1" in res_err_fb
        assert fake_bili.popular_calls == [5]
        assert any("关注UP动态拉取异常" in m for m in warn_logs)

        # Branch 4: RateLimitError MUST NOT fall back to fetch_popular(); trips circuit & reports cooldown
        fake_bili.popular_calls.clear()
        fake_bili.following_exc = RateLimitError("Bilibili WBI risk control (-352)")
        res_rl = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "触发风控冷却" in res_rl
        assert "全站热门候选" not in res_rl
        assert fake_bili.popular_calls == []
        is_open, _, _ = await plugin.store.is_circuit_open(CIRCUIT_BILI_RATE_LIMIT)
        assert is_open is True

        # Branch 5: CaptchaError / risk-readonly exception MUST NOT fall back to fetch_popular()
        fake_bili.popular_calls.clear()
        fake_bili.following_exc = BilibiliTransportError("Bilibili emergency read-only mode active")
        res_ro = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "触发风控冷却" in res_ro
        assert fake_bili.popular_calls == []

        fake_bili.popular_calls.clear()
        fake_bili.following_exc = CaptchaError("Bilibili captcha challenge")
        res_cap = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "触发风控冷却" in res_cap
        assert fake_bili.popular_calls == []

        # Branch 6: asyncio.CancelledError MUST propagate untouched with zero fetch_popular() calls
        fake_bili.popular_calls.clear()
        fake_bili.following_exc = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert fake_bili.popular_calls == []

        # Branch 7: Keyword present bypasses following_only and uses search_videos
        fake_bili.following_exc = None
        fake_bili.following_calls.clear()
        fake_bili.popular_calls.clear()
        res_kw = await plugin.video_browse(ev, keyword="手工木工", platform="bilibili", limit=4)
        assert "【B站搜索候选：手工木工】" in res_kw
        assert "搜索命中-手工木工" in res_kw
        assert fake_bili.search_calls == [("手工木工", 4)]
        assert fake_bili.following_calls == []
        assert fake_bili.popular_calls == []

        # Branch 8: bili_following_only=False restores original popular header & skips following
        plugin.proactive_config.bili_following_only = False
        fake_bili.following_calls.clear()
        fake_bili.popular_calls.clear()
        res_off = await plugin.video_browse(ev, keyword="", platform="bilibili", limit=5)
        assert "【B站热门视频候选】" in res_off
        assert "自动兜底" not in res_off
        assert "全站热门候选1" in res_off
        assert fake_bili.following_calls == []
        assert fake_bili.popular_calls == [5]
    finally:
        await plugin.terminate()
