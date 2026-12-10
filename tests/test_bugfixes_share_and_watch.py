"""Regression tests for Path 1A automatic_origin anchoring and proactive skeleton media_stub hydration."""

from __future__ import annotations

import sqlite3
import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_companion_bridge import (
    FakeCompanionAPI,
    FakeFailure,
    FakeOutcome,
    FakeRunResult,
    _install_fake_companion_modules,
    _real_companion_digest,
    _sample_digest,
)
from video_watch.companion.bridge import (
    MAX_ROLE_INSTRUCTION_CHARS,
    CompanionBridge,
    CompanionBridgeConfig,
)
from video_watch.companion.proactive import (
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
    _is_media_hydrated,
)
from video_watch.companion.reactive import WatchResult
from video_watch.models import (
    BrowseCandidate,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
)
from video_watch.store import WatchStore


def _make_sqlite_row(data: dict[str, Any]) -> sqlite3.Row:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        cols = ", ".join(data.keys())
        placeholders = ", ".join("?" for _ in data)
        conn.execute(f"CREATE TABLE t ({cols})")
        conn.execute(f"INSERT INTO t ({cols}) VALUES ({placeholders})", tuple(data.values()))
        row = conn.execute("SELECT * FROM t").fetchone()
        assert isinstance(row, sqlite3.Row)
        return row
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_path_1a_resolves_automatic_origin_with_sqlite_row_and_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Path 1A resolves conversation-anchored origin and preserves exact role_instruction matching role_hash."""
    accepted_role = " 你是一位温柔细腻的陪伴伙伴。\n" + ("背景设定段落。" * 2500) + "\n"
    assert 15_000 < len(accepted_role) < MAX_ROLE_INSTRUCTION_CHARS
    expected_role_hash = _real_companion_digest(accepted_role)

    # 1. sqlite3.Row form on application.contact_schedule (real private_companion v7.5.8 shape)
    api = FakeCompanionAPI()
    latest_row = _make_sqlite_row({"turn_id": "turn-anchor-001", "role_instruction": accepted_role})
    batch_row = _make_sqlite_row({"batch_id": "batch-anchor-001", "role_instruction": accepted_role})
    origin_dict = {
        "batch_id": "turn-anchor-001",
        "event_key": "private:default:1000123456:conv",
        "event_hash": "evhash-1",
        "role_hash": expected_role_hash,
    }
    origin_calls: list[tuple[Any, Any, Any]] = []

    def _fake_origin(ctx: Any, batch_id: Any, at: Any) -> tuple[dict[str, Any], sqlite3.Row, SimpleNamespace]:
        origin_calls.append((ctx, batch_id, at))
        return origin_dict, batch_row, SimpleNamespace(scoped_key="private:default:1000123456:conv")

    api.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: latest_row,
        _origin=_fake_origin,
    )
    _install_fake_companion_modules(monkeypatch, api)

    bridge = CompanionBridge(None, config=CompanionBridgeConfig())
    out = await bridge.submit_proactive_share(
        _sample_digest(),
        reason="看到一个很有趣的B站视频",
        now=datetime(2026, 12, 10, 4, 0, tzinfo=timezone.utc),
    )
    assert out.accepted is True
    assert len(origin_calls) == 1
    assert origin_calls[0][1] == "turn-anchor-001"
    assert len(api.proactive.contact_calls) == 1
    call = api.proactive.contact_calls[0]
    assert call["automatic_origin"] == origin_dict
    # Exact unmodified accepted_role must be passed (no stripping or truncation!)
    assert call["role_instruction"] == accepted_role
    assert _real_companion_digest(call["role_instruction"]) == call["automatic_origin"]["role_hash"]

    # 2. dict form + fallback via application.proactive.schedule when contact_schedule is None
    api2 = FakeCompanionAPI()
    short_accepted = "你是测试角色（dict 形式）。\n"
    origin_dict2 = {
        "batch_id": "batch-dict-002",
        "event_key": "evt-2",
        "event_hash": "evhash-2",
        "role_hash": _real_companion_digest(short_accepted),
    }
    api2.application.contact_schedule = None
    api2.proactive.schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"batch_id": "batch-dict-002", "turn_id": "turn-ignored"},
        _origin=lambda _ctx, bid, _at: (
            origin_dict2,
            {"batch_id": bid, "role_instruction": short_accepted},
            SimpleNamespace(),
        ),
    )
    _install_fake_companion_modules(monkeypatch, api2)

    out2 = await bridge.submit_proactive_share(_sample_digest(), reason="dict fallback test")
    assert out2.accepted is True
    call2 = api2.proactive.contact_calls[0]
    assert call2["automatic_origin"] == origin_dict2
    assert call2["role_instruction"] == short_accepted
    assert _real_companion_digest(call2["role_instruction"]) == call2["automatic_origin"]["role_hash"]


@pytest.mark.asyncio
async def test_path_1a_automatic_origin_fallbacks_and_admin_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing schedule, 0-turn history, oversized persona, _origin errors, and admin_test all degrade safely."""
    bridge = CompanionBridge(None, config=CompanionBridgeConfig())

    # 1. Missing schedule -> automatic_origin=None
    api_missing = FakeCompanionAPI()
    api_missing.application.contact_schedule = None
    _install_fake_companion_modules(monkeypatch, api_missing)
    out = await bridge.submit_proactive_share(_sample_digest(), reason="no schedule")
    assert out.accepted is True
    assert api_missing.proactive.contact_calls[0]["automatic_origin"] is None
    assert api_missing.proactive.contact_calls[0]["role_instruction"] == "你是一位温柔自然的中文陪伴伙伴。"

    # 2. 0-turn conversation (latest_conversation returns None) -> automatic_origin=None
    api_zero = FakeCompanionAPI()
    api_zero.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: None,
        _origin=lambda *_a: (_ for _ in ()).throw(AssertionError("_origin should not be called")),
    )
    _install_fake_companion_modules(monkeypatch, api_zero)
    out_zero = await bridge.submit_proactive_share(_sample_digest(), reason="0 turn")
    assert out_zero.accepted is True
    assert api_zero.proactive.contact_calls[0]["automatic_origin"] is None

    # 3. Accepted role > MAX_ROLE_INSTRUCTION_CHARS -> falls back to (None, fallback_role_instruction)
    api_oversize = FakeCompanionAPI()
    oversized = "超" * (MAX_ROLE_INSTRUCTION_CHARS + 50)
    api_oversize.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"batch_id": "b-over"},
        _origin=lambda _ctx, _bid, _at: (
            {"batch_id": "b-over", "role_hash": _real_companion_digest(oversized)},
            {"role_instruction": oversized},
            SimpleNamespace(),
        ),
    )
    _install_fake_companion_modules(monkeypatch, api_oversize)
    out_over = await bridge.submit_proactive_share(_sample_digest(), reason="oversize")
    assert out_over.accepted is True
    assert api_oversize.proactive.contact_calls[0]["automatic_origin"] is None
    assert api_oversize.proactive.contact_calls[0]["role_instruction"] == "你是一位温柔自然的中文陪伴伙伴。"

    # 4. _origin raises -> caught gracefully, falls back to None
    api_err = FakeCompanionAPI()
    api_err.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"batch_id": "b-err"},
        _origin=lambda *_a: (_ for _ in ()).throw(RuntimeError("schedule unavailable")),
    )
    _install_fake_companion_modules(monkeypatch, api_err)
    out_err = await bridge.submit_proactive_share(_sample_digest(), reason="origin error")
    assert out_err.accepted is True
    assert api_err.proactive.contact_calls[0]["automatic_origin"] is None

    # 5. administrator_test=True keeps automatic_origin=None and skips _origin completely
    api_admin = FakeCompanionAPI()
    origin_called = False

    def _boom_origin(*_a: Any) -> Any:
        nonlocal origin_called
        origin_called = True
        raise AssertionError("administrator_test should not resolve automatic_origin")

    api_admin.application.contact_schedule = types.SimpleNamespace(
        latest_conversation=lambda _ctx: {"batch_id": "b-admin"},
        _origin=_boom_origin,
    )
    _install_fake_companion_modules(monkeypatch, api_admin)
    out_admin = await bridge.submit_proactive_share(
        _sample_digest(),
        reason="admin test",
        administrator_test=True,
    )
    assert out_admin.accepted is True
    assert origin_called is False
    assert api_admin.proactive.contact_calls[0]["automatic_origin"] is None
    assert api_admin.proactive.contact_calls[0]["administrator_test"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "contact_conversation_active",
        "contact_unanswered_paused",
        "persona_review",
    ],
)
async def test_path_1a_classifies_companion_rhythm_gates_as_skipped(
    monkeypatch: pytest.MonkeyPatch,
    code: str,
) -> None:
    """conversation_active / unanswered_paused / persona_review classify as skipped=True in both branches."""
    bridge = CompanionBridge(None, config=CompanionBridgeConfig())

    # Branch A: is_success=True with stop_code
    api_stop = FakeCompanionAPI(
        contact_outcome=FakeOutcome(is_success=True, value=FakeRunResult(failure_code=code))
    )
    _install_fake_companion_modules(monkeypatch, api_stop)
    out_stop = await bridge.submit_proactive_share(_sample_digest(), reason="stop code test")
    assert out_stop.accepted is False
    assert out_stop.skipped_count == 1
    assert out_stop.failed_count == 0
    assert out_stop.outcomes[0].skipped is True
    assert code in out_stop.outcomes[0].reason

    # Branch B: is_success=False with failure.code
    api_err = FakeCompanionAPI(
        contact_outcome=FakeOutcome(is_success=False, failure=FakeFailure(code=code, reason="rhythm gate"))
    )
    _install_fake_companion_modules(monkeypatch, api_err)
    out_err = await bridge.submit_proactive_share(_sample_digest(), reason="err code test")
    assert out_err.accepted is False
    assert out_err.skipped_count == 1
    assert out_err.failed_count == 0
    assert out_err.outcomes[0].skipped is True
    assert code in out_err.outcomes[0].reason


@pytest.mark.asyncio
async def test_watch_candidate_skeleton_stub_vs_hydrated_media_routing(
    tmp_path: Path,
) -> None:
    """Skeleton media_stub routes to watch_ref for full hydration; hydrated video/note keeps watch_media fast path."""
    # Direct unit checks on _is_media_hydrated
    assert _is_media_hydrated(None) is False
    assert _is_media_hydrated(VideoMedia(platform="bilibili", media_id="BV1stub00001")) is False
    assert _is_media_hydrated(VideoMedia(platform="bilibili", media_id="BV1stub00002", video_urls=["   "])) is False
    assert _is_media_hydrated(VideoMedia(platform="bilibili", media_id="BV1full00001", video_urls=["https://cdn.example/v.mp4"])) is True
    assert _is_media_hydrated(VideoMedia(platform="douyin", media_id="7400000001", lowbr_video_urls=["https://cdn.example/low.mp4"])) is True
    assert _is_media_hydrated(VideoMedia(platform="douyin", media_id="7400000002", media_type="note", image_urls=[])) is False
    assert _is_media_hydrated(VideoMedia(platform="douyin", media_id="7400000003", media_type="note", image_urls=["https://cdn.example/1.jpg"])) is True

    store = WatchStore(tmp_path / "hydrate_route.sqlite3")
    await store.initialize()

    calls: list[tuple[str, str]] = []

    class _RecordingWatchService:
        async def watch_media(self, media: VideoMedia, **_kw: Any) -> WatchResult:
            calls.append(("watch_media", media.media_id))
            return WatchResult(
                digest=VideoDigest(
                    platform=media.platform,
                    media_id=media.media_id,
                    title_or_desc=media.title or "测试视频",
                    summary="完整摘要",
                    mode_used="keyframes_audio",
                    confidence="high",
                    self_score=7.5,
                    cacheable=True,
                ),
                media=media,
            )

        async def watch_ref(self, target: str, **_kw: Any) -> WatchResult:
            calls.append(("watch_ref", target))
            return WatchResult(
                digest=VideoDigest(
                    platform="bilibili",
                    media_id="BV1cdwQe5EBU",
                    title_or_desc="测试B站视频",
                    summary="通过 watch_ref 完整解析的摘要",
                    mode_used="keyframes_audio",
                    confidence="high",
                    self_score=7.8,
                    cacheable=True,
                ),
                media=VideoMedia(
                    platform="bilibili",
                    media_id="BV1cdwQe5EBU",
                    video_urls=["https://cdn.example/bili.mp4"],
                ),
            )

    orch = ProactiveBrowseOrchestrator(
        http_transport=SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=_RecordingWatchService(),  # type: ignore[arg-type]
        bridge=SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        proactive_config=ProactiveConfig(),
    )

    try:
        # 1. Bilibili skeleton media_stub (empty video_urls) -> MUST call watch_ref, NOT watch_media!
        bili_stub = VideoMedia(
            platform="bilibili",
            media_id="BV1cdwQe5EBU",
            bvid="BV1cdwQe5EBU",
            title="骨架候选",
            author=VideoAuthor(uid="12345", nickname="测试UP"),
            stats=VideoStats(play_count=10_000),
            share_url="https://www.bilibili.com/video/BV1cdwQe5EBU",
        )
        cand_stub = BrowseCandidate(
            platform="bilibili",
            media_id="BV1cdwQe5EBU",
            title="骨架候选",
            author_name="测试UP",
            share_url="https://www.bilibili.com/video/BV1cdwQe5EBU",
            source_channel="bili_rcmd",
            media=bili_stub,
        )
        await orch._watch_candidate(cand_stub)
        assert calls[-1] == ("watch_ref", "https://www.bilibili.com/video/BV1cdwQe5EBU")

        # 2. Hydrated video -> keeps watch_media fast path
        hydrated_video = VideoMedia(
            platform="douyin",
            media_id="7400001111",
            title="完整抖音视频",
            video_urls=["https://cdn.example/v.mp4"],
            share_url="https://www.douyin.com/video/7400001111",
        )
        cand_hydrated_video = BrowseCandidate(
            platform="douyin",
            media_id="7400001111",
            title="完整抖音视频",
            share_url="https://www.douyin.com/video/7400001111",
            source_channel="feed",
            media=hydrated_video,
        )
        await orch._watch_candidate(cand_hydrated_video)
        assert calls[-1] == ("watch_media", "7400001111")

        # 3. Hydrated note (image_urls present) -> keeps watch_media fast path
        hydrated_note = VideoMedia(
            platform="douyin",
            media_id="7400002222",
            media_type="note",
            title="完整图文笔记",
            image_urls=["https://cdn.example/1.jpg"],
            share_url="https://www.douyin.com/note/7400002222",
        )
        cand_hydrated_note = BrowseCandidate(
            platform="douyin",
            media_id="7400002222",
            media_type="note",
            title="完整图文笔记",
            share_url="https://www.douyin.com/note/7400002222",
            source_channel="feed",
            media=hydrated_note,
        )
        await orch._watch_candidate(cand_hydrated_note)
        assert calls[-1] == ("watch_media", "7400002222")

        # 4. Skeleton note (empty image_urls) -> routes to watch_ref
        stub_note = VideoMedia(
            platform="douyin",
            media_id="7400003333",
            media_type="note",
            title="骨架图文笔记",
            image_urls=[],
            share_url="https://www.douyin.com/note/7400003333",
        )
        cand_stub_note = BrowseCandidate(
            platform="douyin",
            media_id="7400003333",
            media_type="note",
            title="骨架图文笔记",
            share_url="https://www.douyin.com/note/7400003333",
            source_channel="feed",
            media=stub_note,
        )
        await orch._watch_candidate(cand_stub_note)
        assert calls[-1] == ("watch_ref", "https://www.douyin.com/note/7400003333")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_uncacheable_metadata_only_watch_triggers_mark_failed_backoff(
    tmp_path: Path,
) -> None:
    """Uncacheable metadata_only watch with self_score=None marks failed backoff so next tick won't re-pick."""
    now_box = {"ts": 1_760_200_000.0}
    store = WatchStore(tmp_path / "metadata_backoff.sqlite3", clock=lambda: now_box["ts"])
    await store.initialize()

    class _MetadataOnlyWatchService:
        async def watch_ref(self, target: str, **_kw: Any) -> WatchResult:
            is_ad = "BV1PUREA" in target
            return WatchResult(
                digest=VideoDigest(
                    platform="bilibili",
                    media_id="BV1PUREA0001" if is_ad else "BV1FAIL00001",
                    title_or_desc="不可播放视频",
                    summary="仅元数据降级",
                    mode_used="metadata_only",
                    confidence="metadata_only",
                    self_score=None,
                    cacheable=False,
                    is_pure_ad=is_ad,
                ),
                media=VideoMedia(platform="bilibili", media_id="BV1PUREA0001" if is_ad else "BV1FAIL00001"),
            )

    orch = ProactiveBrowseOrchestrator(
        http_transport=SimpleNamespace(),  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=_MetadataOnlyWatchService(),  # type: ignore[arg-type]
        bridge=SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        proactive_config=ProactiveConfig(),
    )

    try:
        cand = BrowseCandidate(
            platform="bilibili",
            media_id="BV1FAIL00001",
            title="不可播放视频",
            share_url="https://www.bilibili.com/video/BV1FAIL00001",
            source_channel="bili_rcmd",
        )
        res = await orch._watch_candidate(cand)
        assert res is not None
        assert res.digest.mode_used == "metadata_only"

        # Immediately deduplicated via failed retry backoff (prevents infinite re-pick loop!)
        is_dup, dup_reason = await store.is_duplicate(cand.media_key)
        assert is_dup is True
        assert dup_reason == "layer1_failed_backoff"

        row = await store.get_video(cand.media_key)
        assert row is not None
        assert row["state"] == "failed"
        assert row["last_error"] == "metadata_only_uncacheable"
        assert int(row["attempts"]) == 1
        assert float(row["next_retry_at"]) > now_box["ts"]

        # Pure ad must NOT be marked failed by _watch_candidate (handled separately as skipped)
        cand_ad = BrowseCandidate(
            platform="bilibili",
            media_id="BV1PUREA0001",
            title="纯广告视频",
            share_url="https://www.bilibili.com/video/BV1PUREA0001",
            source_channel="bili_rcmd",
        )
        await orch._watch_candidate(cand_ad)
        ad_row = await store.get_video(cand_ad.media_key)
        assert ad_row is not None
        assert ad_row["state"] == "discovered"
    finally:
        await store.close()
