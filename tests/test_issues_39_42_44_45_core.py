# -*- coding: utf-8 -*-
"""Regression tests for core-builder Issues #39, #40 (models), #42, #44, and #45."""

from __future__ import annotations

import json
import sqlite3
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_decision_client_and_api import (
    _FakeAstrBotContext,
    _FakeDecisionProvider,
    _FakeReq,
    _FakeSaveableDict,
    _fake_runtime_types,
)
from tests.test_understand import (
    _FakeContext,
    _FakeGeminiProvider,
    _FakeGeminiResult,
    _install_fake_google_genai,
    _make_bili_media,
)
from video_watch.companion import proactive as proactive_mod
from video_watch.companion.bridge import DeliveryWaitResult, ShareOutcome, ShareTargetOutcome
from video_watch.companion.proactive import (
    VALID_BILIBILI_QQ_SHARE_MODES,
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
)
from video_watch.decision_client import (
    AstrBotDecisionClient,
    BooleanQuestionSpec,
    ChoiceQuestionSpec,
    ScoreQuestionSpec,
)
from video_watch.media import understand as understand_mod
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    estimate_base64_encoded_bytes,
    resolve_inline_video_encoded_cap,
)
from video_watch.models import (
    VALID_BILIBILI_QQ_SHARE_MODES as MODEL_BILI_QQ_MODES,
    MediaRef,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
    format_scoped_media_id,
    make_media_key,
)
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI


# ===========================================================================
# Issue #40 (models.py): Multi-page media_key & format_scoped_media_id
# ===========================================================================


def test_issue_40_format_scoped_media_id_and_video_media_key() -> None:
    # P1 / single-page stays backward-compatible
    assert format_scoped_media_id("BV1GJ411x7h7", 1) == "BV1GJ411x7h7"
    assert format_scoped_media_id("BV1GJ411x7h7", 0) == "BV1GJ411x7h7"
    # P2+ appends :pN idempotently (never :p2:p2)
    assert format_scoped_media_id("BV1GJ411x7h7", 2) == "BV1GJ411x7h7:p2"
    assert format_scoped_media_id("BV1GJ411x7h7:p2", 2) == "BV1GJ411x7h7:p2"
    assert format_scoped_media_id("BV1GJ411x7h7:p2", 3) == "BV1GJ411x7h7:p3"
    assert make_media_key("bilibili", "BV1GJ411x7h7", page=1) == "bilibili:BV1GJ411x7h7"
    assert make_media_key("bilibili", "BV1GJ411x7h7", page=2) == "bilibili:BV1GJ411x7h7:p2"
    assert make_media_key("bilibili", "bilibili:BV1GJ411x7h7:p2", page=2) == "bilibili:BV1GJ411x7h7:p2"

    m_p1 = VideoMedia(platform="bilibili", media_id="BV1GJ411x7h7", bvid="BV1GJ411x7h7", page_num=1)
    m_p2 = VideoMedia(platform="bilibili", media_id="BV1GJ411x7h7", bvid="BV1GJ411x7h7", page_num=2)
    m_p2_already = VideoMedia(
        platform="bilibili", media_id="BV1GJ411x7h7:p2", bvid="", page_num=2
    )
    assert m_p1.media_key == "bilibili:BV1GJ411x7h7"
    assert m_p2.media_key == "bilibili:BV1GJ411x7h7:p2"
    assert m_p2_already.media_key == "bilibili:BV1GJ411x7h7:p2"
    assert m_p2_already.canonical_url == "https://www.bilibili.com/video/BV1GJ411x7h7?p=2"

    # MediaRef canonical_key is also idempotent for multi-page Bilibili links
    ref_p2 = MediaRef(
        platform="bilibili",
        raw_url="https://www.bilibili.com/video/BV1GJ411x7h7?p=2",
        media_id="BV1GJ411x7h7:p2",
        page_num=2,
    )
    assert ref_p2.canonical_key == "bilibili:BV1GJ411x7h7:p2"
    ref_aid_p3 = MediaRef(
        platform="bilibili",
        raw_url="https://www.bilibili.com/video/av170001?p=3",
        media_id=None,
        aid=170001,
        page_num=3,
    )
    assert ref_aid_p3.canonical_key == "bilibili:av170001:p3"


# ===========================================================================
# Issue #39: Bilibili -> QQ `smart_miniapp_video_link` (Mini-App First)
# ===========================================================================


def _make_bili_digest_and_media(
    *,
    bvid: str = "BV1SH3900001",
    duration_s: float = 60.0,
) -> tuple[VideoDigest, VideoMedia]:
    media = VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        aid=998877,
        cid=112233,
        media_type="video",
        title="咖啡拉花教程",
        desc="60秒学会基础郁金香拉花",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        duration_ms=int(duration_s * 1000),
        author=VideoAuthor(uid="12345", nickname="咖啡师阿明"),
        stats=VideoStats(play_count=50000, digg_count=3200, comment_count=80),
        cover_url="https://i0.hdslb.com/bfs/archive/test.jpg",
        video_urls=["https://example.invalid/bili.mp4"],
        lowbr_video_urls=["https://example.invalid/bili_low.mp4"],
        video_codec="avc",
        estimated_video_bytes=2_000_000,
    )
    digest = VideoDigest(
        platform="bilibili",
        media_id=bvid,
        media_key=f"bilibili:{bvid}",
        media_type="video",
        title_or_desc=media.title,
        author_name=media.author.nickname,
        share_url=media.share_url,
        duration_s=duration_s,
        summary="演示了牛奶打发与拉花手法。",
        confidence="high",
        mode_used="keyframes_audio",
    )
    return digest, media


class _DummyBridge:
    def __init__(self, *, accept_text: bool = True, confirm_delivery: bool = True) -> None:
        self.context = types.SimpleNamespace()
        self.accept_text = accept_text
        self.confirm_delivery = confirm_delivery
        self.text_calls: list[dict[str, Any]] = []
        self.video_calls: list[dict[str, Any]] = []
        self.video_should_succeed: bool = True

    def resolve_qq_target_umos(self) -> list[str]:
        return ["aiocqhttp:FriendMessage:10001"]

    async def submit_proactive_share(self, digest: VideoDigest, **kwargs: Any) -> ShareOutcome:
        self.text_calls.append({"media_id": digest.media_id, **kwargs})
        if not self.accept_text:
            return ShareOutcome(
                accepted=False,
                channel="private_companion",
                reason="companion_busy",
                delivered_count=0,
                skipped_count=1,
            )
        return ShareOutcome(
            accepted=True,
            channel="private_companion",
            reason="queued",
            delivered_count=1,
            outcomes=[
                ShareTargetOutcome(
                    target_redacted="u***1",
                    channel="private_companion",
                    accepted=True,
                    reason="queued",
                    task_id="dlv-1",
                    target_user_id="10001",
                )
            ],
        )

    async def wait_for_companion_delivery(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> DeliveryWaitResult:
        return DeliveryWaitResult(
            delivered=self.confirm_delivery,
            status="delivered" if self.confirm_delivery else "skipped",
            reason="ok" if self.confirm_delivery else "not_delivered",
        )

    async def send_qq_video_media(self, digest: VideoDigest, **kwargs: Any) -> ShareOutcome:
        self.video_calls.append({"media_id": digest.media_id, **kwargs})
        return ShareOutcome(
            accepted=self.video_should_succeed,
            channel="qq_video_mp4",
            reason="sent" if self.video_should_succeed else "upload_failed",
            delivered_count=1 if self.video_should_succeed else 0,
            failed_count=0 if self.video_should_succeed else 1,
            outcomes=[
                ShareTargetOutcome(
                    target_redacted="u***1",
                    channel="qq_video_mp4",
                    accepted=self.video_should_succeed,
                    reason="sent" if self.video_should_succeed else "upload_failed",
                )
            ],
        )


class _DummyBiliHttp:
    def __init__(self) -> None:
        self.download_calls: int = 0

    async def download_video(self, _media: Any, dst: Path, **_kw: Any) -> Path:
        self.download_calls += 1
        dst.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
        return dst


@pytest.mark.asyncio
async def test_issue_39_smart_miniapp_video_link_enum_api_and_three_tier_waterfall(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected_modes = (
        "smart_video_miniapp_link",
        "smart_miniapp_video_link",
        "smart_video_or_link",
        "link_only",
        "off",
    )
    assert MODEL_BILI_QQ_MODES == expected_modes
    assert VALID_BILIBILI_QQ_SHARE_MODES == frozenset(expected_modes)

    # Web API config validation accepts `smart_miniapp_video_link` and rejects unknown value
    store = WatchStore(tmp_path / "issue39.sqlite3")
    await store.initialize()
    try:
        plugin_stub = types.SimpleNamespace(
            PLUGIN_VERSION="1.4.0",
            context=_FakeAstrBotContext(),
            config=_FakeSaveableDict(),
            watch_config=WatchConfig(),
            store=store,
            reactive=None,
            decision_client=None,
            bridge=None,
        )
        req_holder = {
            "req": _FakeReq(
                username="admin",
                body={"proactive": {"bilibili_qq_share_mode": "smart_miniapp_video_link"}},
            )
        }
        web_api = VideoWatchWebAPI(plugin_stub, request_getter=lambda: req_holder["req"])
        res_ok = await web_api.api_save_config()
        assert res_ok["status"] == "ok"
        assert plugin_stub.config["proactive"]["bilibili_qq_share_mode"] == "smart_miniapp_video_link"

        req_holder["req"] = _FakeReq(
            username="admin",
            body={"proactive": {"bilibili_qq_share_mode": "nonexistent_mode"}},
        )
        with pytest.raises(ValueError, match="bilibili_qq_share_mode"):
            await web_api.api_save_config()

        # --- Waterfall Test 1: Mini-App succeeds -> 0 MP4 downloads, zero-orphan order ---
        events: list[str] = []

        async def _sign_ok(*_a: Any, **_kw: Any) -> tuple[dict[str, Any], str]:
            events.append("pre_sign")
            return {"app": "com.tencent.miniapp_01", "meta": {}}, "ok"

        async def _send_ark_ok(*_a: Any, **_kw: Any) -> tuple[bool, str]:
            events.append("send_ark")
            return True, "ok"

        async def _send_link_fb(*_a: Any, **_kw: Any) -> bool:
            events.append("send_link_fb")
            return True

        monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _sign_ok)
        monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_ok)
        monkeypatch.setattr(proactive_mod, "send_qq_plain_link_fallback", _send_link_fb)

        def _make_orch(
            bridge_obj: _DummyBridge,
            bili_obj: _DummyBiliHttp,
            sub: str,
            *,
            enable_miniapp: bool = True,
            max_dur_s: int = 180,
        ) -> ProactiveBrowseOrchestrator:
            return ProactiveBrowseOrchestrator(
                http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
                browser_transport=None,
                watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
                bridge=bridge_obj,  # type: ignore[arg-type]
                store=store,
                watch_config=WatchConfig(temp_dir=str(tmp_path / sub)),
                proactive_config=ProactiveConfig(
                    bilibili_qq_share_mode="smart_miniapp_video_link",
                    enable_qq_miniapp_card=enable_miniapp,
                    qq_video_max_duration_s=max_dur_s,
                ),
                bili_http_client=bili_obj,
            )

        bridge1 = _DummyBridge()
        bili1 = _DummyBiliHttp()
        orch1 = _make_orch(bridge1, bili1, "tmp1", enable_miniapp=True)
        digest, media = _make_bili_digest_and_media(duration_s=60.0)
        out1 = await orch1._deliver_bili_qq_smart_chain(
            digest=digest,
            media=media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out1.accepted is True
        assert out1.reason == "tier2_miniapp_card"
        assert bili1.download_calls == 0  # Zero MP4 download/transcode!
        assert len(bridge1.text_calls) == 1
        assert bridge1.text_calls[0]["include_url"] is False
        assert events == ["pre_sign", "send_ark"]

        # --- Waterfall Test 2: Mini-App disabled -> degrades to Tier 1 compact MP4 ---
        events.clear()
        bridge2 = _DummyBridge()
        bili2 = _DummyBiliHttp()
        orch2 = _make_orch(bridge2, bili2, "tmp2", enable_miniapp=False)
        out2 = await orch2._deliver_bili_qq_smart_chain(
            digest=digest,
            media=media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out2.accepted is True
        assert out2.reason == "tier1_video_mp4"
        assert bili2.download_calls == 1
        assert len(bridge2.video_calls) == 1
        assert bridge2.text_calls[0]["include_url"] is False
        assert events == []

        # --- Waterfall Test 3: Pre-sign fails + long video (>180s) -> Tier 3 clean link ---
        async def _sign_fail(*_a: Any, **_kw: Any) -> tuple[None, str]:
            events.append("pre_sign_fail")
            return None, "no_api"

        monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _sign_fail)
        bridge3 = _DummyBridge()
        bili3 = _DummyBiliHttp()
        orch3 = _make_orch(bridge3, bili3, "tmp3", enable_miniapp=True)
        long_digest, long_media = _make_bili_digest_and_media(bvid="BV1SH3900002", duration_s=600.0)
        out3 = await orch3._deliver_bili_qq_smart_chain(
            digest=long_digest,
            media=long_media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out3.accepted is True
        assert out3.reason == "tier3_clean_link"
        assert bili3.download_calls == 0
        assert bridge3.text_calls[0]["include_url"] is True

        # --- Waterfall Test 4: Pre-sign ok, send_ark FAILS -> degrades to Tier 1 MP4 ---
        events.clear()
        monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _sign_ok)

        async def _send_ark_fail(*_a: Any, **_kw: Any) -> tuple[bool, str]:
            events.append("send_ark_fail")
            return False, "ark_rejected"

        monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_fail)
        bridge4 = _DummyBridge()
        bili4 = _DummyBiliHttp()
        orch4 = _make_orch(bridge4, bili4, "tmp4", enable_miniapp=True)
        out4 = await orch4._deliver_bili_qq_smart_chain(
            digest=digest,
            media=media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out4.accepted is True
        assert out4.reason == "tier2_miniapp_to_tier1_video_mp4"
        assert bili4.download_calls == 1
        assert len(bridge4.video_calls) == 1
        assert "send_link_fb" not in events  # MP4 succeeded, no redundant link!

        # --- Waterfall Test 5: Pre-sign ok, send_ark fails AND MP4 fails -> Tier 3 fallback link ---
        events.clear()
        bridge5 = _DummyBridge()
        bridge5.video_should_succeed = False
        bili5 = _DummyBiliHttp()
        orch5 = _make_orch(bridge5, bili5, "tmp5", enable_miniapp=True)
        out5 = await orch5._deliver_bili_qq_smart_chain(
            digest=digest,
            media=media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out5.accepted is True
        assert out5.reason == "tier2_miniapp_late_fallback"
        assert "send_link_fb" in events

        # --- Zero-orphan check: text rejected -> 0 card, 0 MP4, 0 fallback link ---
        events.clear()
        monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_ok)
        bridge6 = _DummyBridge(accept_text=False)
        bili6 = _DummyBiliHttp()
        orch6 = _make_orch(bridge6, bili6, "tmp6", enable_miniapp=True)
        out6 = await orch6._deliver_bili_qq_smart_chain(
            digest=digest,
            media=media,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out6.accepted is False
        assert events == ["pre_sign"]
        assert bili6.download_calls == 0
    finally:
        await store.close()


# ===========================================================================
# Issue #42 (store.py): 0-row watchlist expiry must release SQLite write lock
# ===========================================================================


@pytest.mark.asyncio
async def test_issue_42_watchlist_zero_expired_rows_commits_and_releases_write_lock(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "issue42_lock.sqlite3"
    now = [1_800_000_000.0]
    store = WatchStore(db_path, clock=lambda: now[0])
    await store.initialize()
    try:
        # 1. Empty watchlist list_watchlist() hits 0 expired rows -> must NOT leave open tx!
        items = await store.list_watchlist("pending")
        assert items == []
        assert store._require_conn().in_transaction is False

        # Verify a second independent SQLite connection can write immediately with zero lock error
        conn2 = sqlite3.connect(str(db_path), timeout=0.05)
        try:
            conn2.execute(
                "INSERT OR REPLACE INTO daily_usage (date, watches, shares, tokens_est) VALUES (?, ?, ?, ?)",
                ("2026-12-20", 1, 0, 100),
            )
            conn2.commit()
        finally:
            conn2.close()

        # 2. Empty watchlist pop_next_watchlist_item() hits 0 expired rows & row is None -> releases tx!
        popped = await store.pop_next_watchlist_item()
        assert popped is None
        assert store._require_conn().in_transaction is False

        conn3 = sqlite3.connect(str(db_path), timeout=0.05)
        try:
            conn3.execute(
                "UPDATE daily_usage SET watches = 2 WHERE date = ?",
                ("2026-12-20",),
            )
            conn3.commit()
        finally:
            conn3.close()

        # 3. Non-empty watchlist with 0 expired rows + lease_s == 0.0 -> still commits & releases tx!
        await store.add_watchlist_item(
            "https://www.bilibili.com/video/BV1LOCK42001",
            ttl_seconds=86400,
        )
        popped_zero_lease = await store.pop_next_watchlist_item(claim_ttl_seconds=0.0)
        assert popped_zero_lease is not None
        assert store._require_conn().in_transaction is False

        conn4 = sqlite3.connect(str(db_path), timeout=0.05)
        try:
            conn4.execute(
                "UPDATE daily_usage SET watches = 3 WHERE date = ?",
                ("2026-12-20",),
            )
            conn4.commit()
        finally:
            conn4.close()

        # 4. update_cover_url() affecting 0 rows MUST also commit & release write lock!
        updated_missing = await store.update_cover_url(
            "bilibili:BV1NONEXIST00",
            "https://i0.hdslb.com/bfs/archive/missing.jpg",
        )
        assert updated_missing is False
        assert store._require_conn().in_transaction is False

        conn5 = sqlite3.connect(str(db_path), timeout=0.05)
        try:
            conn5.execute(
                "UPDATE daily_usage SET watches = 4 WHERE date = ?",
                ("2026-12-20",),
            )
            conn5.commit()
        finally:
            conn5.close()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_issue_39_40_multipage_digest_sanitizes_temp_paths_and_miniapp_bvid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Multi-page scoped digest (`media_id='BV...:p2'`) must never write NTFS ADS colons,
    must pass `?p=2` URL on refetch, and must strip `:p2` for miniapp pre-sign `bvid`."""
    store = WatchStore(tmp_path / "issue39_40_mp.sqlite3")
    await store.initialize()
    try:
        mp_digest = VideoDigest(
            platform="bilibili",
            media_id="BV1ab411c7mD:p2",
            media_key="bilibili:BV1ab411c7mD:p2",
            media_type="video",
            title_or_desc="多P教程第二集",
            author_name="教程UP",
            share_url="https://www.bilibili.com/video/BV1ab411c7mD?p=2",
            duration_s=50.0,
            summary="第二集演示内容。",
            confidence="high",
            mode_used="keyframes_audio",
        )

        # A. Mini-app pre-sign receives clean bvid without `:p2` even when resolved_media is None
        seen_bvids: list[str] = []

        async def _capture_sign(*_a: Any, bvid: str = "", **_kw: Any) -> tuple[dict[str, Any], str]:
            seen_bvids.append(bvid)
            return {"app": "com.tencent.miniapp_01", "meta": {}}, "ok"

        async def _send_ark_ok(*_a: Any, **_kw: Any) -> tuple[bool, str]:
            return True, "ok"

        monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _capture_sign)
        monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_ok)

        bridge_a = _DummyBridge()
        orch_a = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
            bridge=bridge_a,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "mp_a")),
            proactive_config=ProactiveConfig(
                bilibili_qq_share_mode="smart_miniapp_video_link",
                enable_qq_miniapp_card=True,
            ),
            bili_http_client=None,
        )
        out_a = await orch_a._deliver_bili_qq_smart_chain(
            digest=mp_digest,
            media=None,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out_a.accepted is True
        assert out_a.reason == "tier2_miniapp_card"
        assert seen_bvids == ["BV1ab411c7mD"]

        # B. Metadata refetch passes `?p=2` URL and MP4/cover temp filenames have ZERO colons
        seen_fetch_refs: list[str] = []
        seen_dst_names: list[str] = []
        seen_cover_names: list[str] = []

        class _CapturingBiliHttp:
            async def fetch_media(self, ref_or_id: str, **_kw: Any) -> VideoMedia:
                seen_fetch_refs.append(ref_or_id)
                return VideoMedia(
                    platform="bilibili",
                    media_id="BV1ab411c7mD",
                    bvid="BV1ab411c7mD",
                    page_num=2,
                    media_type="video",
                    title="多P教程第二集",
                    share_url="https://www.bilibili.com/video/BV1ab411c7mD?p=2",
                    duration_ms=50_000,
                    cover_url="https://i0.hdslb.com/bfs/archive/p2.jpg",
                    video_urls=["https://example.invalid/p2.mp4"],
                    video_codec="avc",
                    estimated_video_bytes=1_000_000,
                )

            async def download_video(self, _media: Any, dst: Path, **_kw: Any) -> Path:
                seen_dst_names.append(dst.name)
                assert ":" not in dst.name, f"NTFS ADS colon in filename: {dst.name}"
                dst.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 512)
                return dst

            async def _stream_cdn_file(self, _urls: list[str], dst: Path, **_kw: Any) -> None:
                seen_cover_names.append(dst.name)
                assert ":" not in dst.name, f"NTFS ADS colon in cover filename: {dst.name}"
                dst.write_bytes(b"\xff\xd8\xff\xd9")

        bridge_b = _DummyBridge()
        bili_cap = _CapturingBiliHttp()
        orch_b = ProactiveBrowseOrchestrator(
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
            bridge=bridge_b,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "mp_b")),
            proactive_config=ProactiveConfig(
                bilibili_qq_share_mode="smart_miniapp_video_link",
                enable_qq_miniapp_card=False,
            ),
            bili_http_client=bili_cap,
        )
        out_b = await orch_b._deliver_bili_qq_smart_chain(
            digest=mp_digest,
            media=None,
            reason="proactive",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )
        assert out_b.accepted is True
        assert out_b.reason == "tier1_video_mp4"
        assert seen_fetch_refs == ["https://www.bilibili.com/video/BV1ab411c7mD?p=2"]
        assert seen_dst_names == ["qq_bilibili_BV1ab411c7mD_p2.mp4"]

        # C. `_send_qq_media_with_cleanup` also refetches `?p=2` and sanitizes video + cover paths
        seen_fetch_refs.clear()
        seen_dst_names.clear()

        async def _dl_fail(*_a: Any, **_kw: Any) -> Path:
            raise RuntimeError("video unavailable")

        monkeypatch.setattr(bili_cap, "download_video", _dl_fail)
        await orch_b._send_qq_media_with_cleanup(digest=mp_digest, media=None)
        assert seen_fetch_refs == ["https://www.bilibili.com/video/BV1ab411c7mD?p=2"]
        assert seen_cover_names == ["qq_cover_bilibili_BV1ab411c7mD_p2.jpg"]
    finally:
        await store.close()


# ===========================================================================
# Issue #44 (decision_client.py): Host AstrBot single-question raw_answer recovery
# ===========================================================================


@pytest.mark.asyncio
async def test_issue_44_decision_single_host_raw_answer_recovery_and_strict_rejections() -> None:
    rtypes = _fake_runtime_types()

    # 1. Host AstrBot choice DecisionError (exact system_one_decision_source.py format, sum=0.995)
    raw_choice_ok = {
        "choice": "love",
        "probabilities": {"love": 0.72, "like": 0.21, "neutral": 0.05, "dislike": 0.015},
        "confidence": 0.78,
    }
    err_choice_ok = rtypes.DecisionError(
        "System One endpoint returned an invalid choice answer for persona_affinity: "
        + json.dumps(raw_choice_ok, ensure_ascii=False)
    )

    def _raise_choice_ok(_q: Any, _s: Any, _r: Any) -> Any:
        raise err_choice_ok

    prov1 = _FakeDecisionProvider("sys1-dec", handler=_raise_choice_ok)
    dc1 = AstrBotDecisionClient(
        _FakeAstrBotContext(),
        WatchConfig(decision_provider_id="sys1-dec"),
        runtime_types=rtypes,
        mock_providers=[prov1],
    )
    batch1 = await dc1.ask_batch(
        scene="taste_and_gate",
        state={"title": "test"},
        questions={
            "persona_affinity": ChoiceQuestionSpec(
                instructions="选出喜好",
                options={"love": "很喜欢", "like": "喜欢", "neutral": "一般", "dislike": "不喜欢"},
            )
        },
    )
    assert batch1 is not None
    assert batch1.recovered_from_float32 is True
    assert batch1.choice("persona_affinity") == "love"
    probs1 = batch1.choice_probs("persona_affinity")
    assert sum(probs1.values()) == pytest.approx(1.0, abs=1e-6)

    # 2. Host AstrBot score DecisionError with complete legend + sum=0.994 -> recovers cleanly
    criteria_3 = ("低", "中", "高")
    raw_score_ok = {
        "score": 1.82,
        "probabilities": {"0": 0.05, "1": 0.144, "2": 0.80},
        "confidence": 0.81,
        "legend": {"0": "低", "1": "中", "2": "高"},
    }
    err_score_ok = rtypes.DecisionError(
        "System One endpoint returned an invalid score answer for quality_score: "
        + json.dumps(raw_score_ok, ensure_ascii=False)
    )
    prov2 = _FakeDecisionProvider("sys1-dec", handler=lambda *_a: (_ for _ in ()).throw(err_score_ok))
    dc2 = AstrBotDecisionClient(
        _FakeAstrBotContext(),
        WatchConfig(decision_provider_id="sys1-dec"),
        runtime_types=rtypes,
        mock_providers=[prov2],
    )
    batch2 = await dc2.ask_batch(
        scene="taste_and_gate",
        state={"title": "test"},
        questions={"quality_score": ScoreQuestionSpec(instructions="打分", criteria=criteria_3)},
    )
    assert batch2 is not None
    assert batch2.recovered_from_float32 is True
    assert batch2.score_raw("quality_score") == pytest.approx(1.82)

    # 3. Host AstrBot boolean DecisionError with tiny float32 overshoot noul=1.004 -> recovers 1.0
    err_bool_ok = rtypes.DecisionError(
        'System One endpoint returned an invalid boolean answer for is_ad: {"noul": 1.004}'
    )
    prov3 = _FakeDecisionProvider("sys1-dec", handler=lambda *_a: (_ for _ in ()).throw(err_bool_ok))
    dc3 = AstrBotDecisionClient(
        _FakeAstrBotContext(),
        WatchConfig(decision_provider_id="sys1-dec"),
        runtime_types=rtypes,
        mock_providers=[prov3],
    )
    batch3 = await dc3.ask_batch(
        scene="taste_and_gate",
        state={"title": "test"},
        questions={"is_ad": BooleanQuestionSpec(instructions="是否广告")},
    )
    assert batch3 is not None
    assert batch3.recovered_from_float32 is True
    assert batch3.bool_prob("is_ad") == pytest.approx(1.0)

    # 4. Strict rejections (MUST return None, never force-recover):
    # (a) sum drift > 1e-2 (sum = 0.94)
    # (b) choice doesn't match max probability within 1e-2
    # (c) incomplete option set (missing "dislike")
    # (d) mismatched head name ("wrong_question")
    # (e) ambiguous multi-question batch without explicit "for <head>:"
    bad_cases = [
        rtypes.DecisionError(
            "System One endpoint returned an invalid choice answer for persona_affinity: "
            + json.dumps(
                {
                    "choice": "love",
                    "probabilities": {"love": 0.70, "like": 0.20, "neutral": 0.03, "dislike": 0.01},
                    "confidence": 0.7,
                }
            )
        ),
        rtypes.DecisionError(
            "System One endpoint returned an invalid choice answer for persona_affinity: "
            + json.dumps(
                {
                    "choice": "dislike",
                    "probabilities": {"love": 0.85, "like": 0.05, "neutral": 0.05, "dislike": 0.05},
                    "confidence": 0.7,
                }
            )
        ),
        rtypes.DecisionError(
            "System One endpoint returned an invalid choice answer for persona_affinity: "
            + json.dumps(
                {
                    "choice": "love",
                    "probabilities": {"love": 0.75, "like": 0.20, "neutral": 0.05},
                    "confidence": 0.7,
                }
            )
        ),
        rtypes.DecisionError(
            "System One endpoint returned an invalid choice answer for wrong_question: "
            + json.dumps(raw_choice_ok)
        ),
    ]
    for bad_exc in bad_cases:
        prov_bad = _FakeDecisionProvider(
            "sys1-dec", handler=lambda *_a, _e=bad_exc: (_ for _ in ()).throw(_e)
        )
        dc_bad = AstrBotDecisionClient(
            _FakeAstrBotContext(),
            WatchConfig(decision_provider_id="sys1-dec"),
            runtime_types=rtypes,
            mock_providers=[prov_bad],
        )
        res_bad = await dc_bad.ask_batch(
            scene="taste_and_gate",
            state={"title": "test"},
            questions={
                "persona_affinity": ChoiceQuestionSpec(
                    instructions="选出喜好",
                    options={"love": "很喜欢", "like": "喜欢", "neutral": "一般", "dislike": "不喜欢"},
                )
            },
        )
        assert res_bad is None, f"Should have rejected invalid payload: {bad_exc}"

    # Ambiguous multi-question batch with no `for <head>:` -> must refuse
    ambig_err = rtypes.DecisionError("System One raw error: " + json.dumps(raw_choice_ok))
    prov_ambig = _FakeDecisionProvider(
        "sys1-dec", handler=lambda *_a: (_ for _ in ()).throw(ambig_err)
    )
    dc_ambig = AstrBotDecisionClient(
        _FakeAstrBotContext(),
        WatchConfig(decision_provider_id="sys1-dec"),
        runtime_types=rtypes,
        mock_providers=[prov_ambig],
    )
    res_ambig = await dc_ambig.ask_batch(
        scene="taste_and_gate",
        state={"title": "test"},
        questions={
            "q1": ChoiceQuestionSpec(
                instructions="q1",
                options={"love": "a", "like": "b", "neutral": "c", "dislike": "d"},
            ),
            "q2": ChoiceQuestionSpec(
                instructions="q2",
                options={"love": "a", "like": "b", "neutral": "c", "dislike": "d"},
            ),
        },
    )
    assert res_ambig is None


# ===========================================================================
# Issue #45 (understand.py): Inline Base64 video cap independent of max_download_bytes
# ===========================================================================


@pytest.mark.asyncio
async def test_issue_45_oversized_uncompressed_video_rejected_before_base64_and_cascades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When target=10 MiB and max_download=100 MiB (or unlimited), a 30 MiB best-effort file
    (~40 MiB Base64) MUST NOT be uploaded inline and must cascade cleanly to Tier 2/3."""
    _install_fake_google_genai(monkeypatch)

    # Verify exact Base64 4/3 expansion & cap math
    mib = 1024 * 1024
    assert estimate_base64_encoded_bytes(30 * mib) == 40 * mib
    cap_10m = resolve_inline_video_encoded_cap(10 * mib)
    assert estimate_base64_encoded_bytes(10 * mib) <= cap_10m
    assert estimate_base64_encoded_bytes(30 * mib) > cap_10m

    # Use smaller scaled sizes to keep unit test fast & low-memory while exercising exact logic:
    # target=1 MiB (encoded cap=1.67 MiB), max_download=100 MiB, compressed=3 MiB (encoded=4 MiB > cap!)
    fake_mp4 = tmp_path / "oversized.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"A" * (3 * mib))

    async def _fake_compress_miss_target(src: Path, dst: Path, **_kw: Any) -> Path:
        # Simulate extractor returning best-effort oversized file when compression misses target
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _fake_compress_miss_target)

    gem_calls = 0

    async def _gem_gen(**_kw: Any) -> Any:
        nonlocal gem_calls
        gem_calls += 1
        return _FakeGeminiResult(
            [(json.dumps({"summary": "tier1 ok", "visual_highlights": ["[画面] ok"]}), False)]
        )

    prov_gem = _FakeGeminiProvider("gem_1", _gem_gen)

    # Case A: max_download_bytes=100 MiB, target=1 MiB, file=3 MiB (Base64=4 MiB > 1.67 MiB)
    cfg_100m = WatchConfig(
        provider_id="gem_1",
        max_download_bytes=100 * mib,
        native_video_target_bytes=1 * mib,
    )
    eng = VideoUnderstandingEngine(_FakeContext([prov_gem]), cfg_100m)
    res_oversized = await eng._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert res_oversized is None
    assert gem_calls == 0

    # Case B: max_download_bytes=-1 (unlimited!) MUST STILL reject oversized inline video!
    cfg_unlim = WatchConfig(
        provider_id="gem_1",
        max_download_bytes=-1,
        native_video_target_bytes=1 * mib,
    )
    eng_unlim = VideoUnderstandingEngine(_FakeContext([prov_gem]), cfg_unlim)
    res_unlim = await eng_unlim._try_tier1_native_video(
        _make_bili_media(),
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert res_unlim is None
    assert gem_calls == 0

    # Case C: Direct `_call_openai_compat_video` refuses oversized payload BEFORE Base64/network!
    oai_calls = 0

    async def _oai_create(**_kw: Any) -> Any:
        nonlocal oai_calls
        oai_calls += 1
        return None

    oai_prov = types.SimpleNamespace(
        provider_config={"id": "oai_vl", "type": "openai_chat_completion", "model": "gpt-4o", "modalities": ["text", "image"]},
        meta=lambda: types.SimpleNamespace(id="oai_vl", type="openai_chat_completion"),
        get_model=lambda: "gpt-4o",
        client=types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_oai_create))
        ),
    )
    eng_cap = VideoUnderstandingEngine(
        _FakeContext([oai_prov]),
        WatchConfig(max_download_bytes=100 * mib),
        max_inline_video_encoded_bytes=2 * mib,
    )
    with pytest.raises(ValueError, match="Inline Base64 video payload too large"):
        await eng_cap._call_openai_compat_video(
            oai_prov,
            b"B" * (2 * mib),  # 2 MiB raw -> 2.67 MiB Base64 > 2 MiB cap
            "分析视频",
            max_output_tokens=512,
        )
    assert oai_calls == 0

    # Case D: File within target (0.8 MiB raw -> 1.07 MiB Base64 <= 1.67 MiB) succeeds on Tier 1!
    small_mp4 = tmp_path / "in_budget.mp4"
    small_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"C" * int(0.8 * mib))
    res_ok = await eng._try_tier1_native_video(
        _make_bili_media(),
        video_path=small_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=1024,
        native_limit_s=120.0,
    )
    assert res_ok is not None
    assert gem_calls == 1
