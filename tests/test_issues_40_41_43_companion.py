"""Regression tests for Issues #40, #41, and #43 (companion-builder slice).

Covers:
- Issue #40: Bilibili multi-P independent cache, keyframe isolation, and inflight dedup keys.
- Issue #41: Keep `_inflight` entry until the shielded underlying task finishes + clean exception consumption.
- Issue #43: Bilibili comment post uncertain-outcome classification + thread reconciliation + max 1 safe resend.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs

import httpx
from PIL import Image
import pytest

from video_watch.companion.bridge import CompanionBridge, CompanionBridgeConfig
from video_watch.companion.comment_interact import (
    BilibiliCommentInteractor,
    CommentInteractConfig,
)
from video_watch.companion.reactive import (
    ReactiveConfig,
    ThumbnailLruCache,
    VideoWatchService,
    _build_canonical_url_from_id,
    _format_scoped_media_id,
    _scoped_media_key_for_ref,
)
from video_watch.companion.role_gate import RoleBrowseGate, RoleCommentDecision, RoleGateConfig
from video_watch.models import (
    MediaRef,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    WatchConfig,
)
from video_watch.providers.bilibili.auth import BilibiliAuthManager
from video_watch.providers.bilibili.comment_client import (
    BilibiliCommentClient,
    CommentInboxItem,
)
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sample_jpeg(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), color=color)
    img.save(path, format="JPEG")
    return path


def _make_bili_media(
    bvid: str,
    *,
    page_num: int = 1,
    title: str = "多P测试视频",
    cover_url: str = "",
) -> VideoMedia:
    share_url = f"https://www.bilibili.com/video/{bvid}"
    if page_num > 1:
        share_url = f"{share_url}?p={page_num}"
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        media_type="video",
        title=f"{title} [P{page_num}]",
        share_url=share_url,
        duration_ms=45_000,
        author=VideoAuthor(uid="123456", nickname="测试UP主"),
        bvid=bvid,
        page_num=page_num,
        cover_url=cover_url,
        transport_source="bili_http",
    )


class _StubUnderstandEngine:
    def __init__(self, *, gate: asyncio.Event | None = None, fail_exc: Exception | None = None) -> None:
        self.calls: list[tuple[str, int]] = []
        self.gate = gate
        self.fail_exc = fail_exc

    async def understand(self, media: VideoMedia, **kwargs: Any) -> VideoDigest:
        self.calls.append((media.media_id, media.page_num))
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_exc is not None:
            raise self.fail_exc
        return VideoDigest(
            platform=media.platform,
            media_id=media.media_id,
            media_type=media.media_type,
            title_or_desc=media.title,
            author_name=media.author.nickname,
            share_url=media.canonical_url,
            duration_s=media.duration_s,
            summary=f"这是 {media.media_id} 第P{media.page_num}集的专属内容摘要",
            confidence="high",
            mode_used="keyframes_only",
            analysis_depth="standard",
        )


class _StubBiliProvider:
    def __init__(
        self,
        *,
        cover_map: dict[tuple[str, int], Path] | None = None,
        fetch_gate: asyncio.Event | None = None,
        fetch_started: asyncio.Event | None = None,
    ) -> None:
        self.fetch_calls: list[tuple[str, int]] = []
        self.cover_map = cover_map or {}
        self.fetch_gate = fetch_gate
        self.fetch_started = fetch_started

    async def resolve_ref(self, ref_or_url: MediaRef | str) -> MediaRef:
        if isinstance(ref_or_url, MediaRef):
            return ref_or_url
        raise AssertionError(f"Unexpected raw ref in stub: {ref_or_url!r}")

    async def fetch_media(self, ref: MediaRef, **_kw: Any) -> VideoMedia:
        bvid = str(ref.media_id or "")
        page = max(1, int(ref.page_num or 1))
        self.fetch_calls.append((bvid, page))
        if self.fetch_started is not None:
            self.fetch_started.set()
        if self.fetch_gate is not None:
            await self.fetch_gate.wait()
        cover_url = f"https://example.invalid/{bvid}_p{page}.jpg" if (bvid, page) in self.cover_map else ""
        return _make_bili_media(bvid, page_num=page, cover_url=cover_url)

    async def _stream_cdn_file(self, urls: list[str], dst: Path, **_kw: Any) -> Path:
        for (bvid, page), src in self.cover_map.items():
            if urls and f"{bvid}_p{page}.jpg" in urls[0]:
                dst.write_bytes(src.read_bytes())
                return dst
        raise FileNotFoundError(f"No stub cover for {urls}")


def _logged_in_auth(tmp_path: Path, *, self_mid: str = "900001") -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path)
    auth.buvid3 = "test-buvid3"
    auth.buvid4 = "test-buvid4"
    auth.buvid_fetched_at = 9_999_999_999.0
    auth._sessdata = "synthetic_sessdata"
    auth._bili_jct = "synthetic_csrf_token"
    auth._dede_user_id = str(self_mid)
    auth._mid = int(self_mid)
    auth._uname = "陪伴机器人"
    return auth


def _sample_comment_item(
    *,
    rpid: int = 888001,
    oid: int = 555001,
    root_id: int = 0,
    parent_id: int = 0,
    sender_mid: str = "200001",
    content: str = "@陪伴机器人 你觉得这个视频怎么样？",
    event_time: int = 1_760_000_000,
) -> CommentInboxItem:
    return CommentInboxItem(
        feed_kind="at",
        rpid=rpid,
        oid=oid,
        reply_type=1,
        root_id=root_id,
        parent_id=parent_id,
        business_id=1,
        bvid="BV1ab411c7mD",
        uri="https://www.bilibili.com/video/BV1ab411c7mD",
        title="测试视频标题",
        sender_mid=sender_mid,
        sender_name="阿明",
        content=content,
        event_time=event_time,
    )


class _AllowAllRoleGate(RoleBrowseGate):
    def __init__(self) -> None:
        pass

    async def evaluate_comment_interaction(self, **_kw: Any) -> RoleCommentDecision:
        return RoleCommentDecision(
            allow_reply=True,
            reason="ok",
            suggested_recheck_minutes=15,
            max_replies_this_round=3,
            tone_hint="轻松自然",
            snapshot_summary={},
        )


class _FixedReplyLLMContext:
    def __init__(self, reply_text: str = "哈哈这段确实太有意思啦！") -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []

    def get_all_providers(self) -> list[Any]:
        return [SimpleNamespace(meta=lambda: SimpleNamespace(id="stub_chat"))]

    def get_provider_by_id(self, pid: str) -> Any:
        return SimpleNamespace(meta=lambda: SimpleNamespace(id=pid))

    async def get_using_provider_async(self, umo: str | None = None) -> Any:
        return SimpleNamespace(meta=lambda: SimpleNamespace(id="stub_chat"))

    async def llm_generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        payload = json.dumps(
            {"decision": "reply", "text": self.reply_text, "reason": "自然互动"},
            ensure_ascii=False,
        )
        return SimpleNamespace(completion_text=payload)


# ---------------------------------------------------------------------------
# 1. Issue #40: Bilibili Multi-P Independent Cache, Thumbs & Inflight Dedup
# ---------------------------------------------------------------------------


def test_issue_40_scoped_media_id_and_thumb_prefix_isolation(tmp_path: Path) -> None:
    # Scoped media_id contract & idempotency (never :p2:p2)
    assert _format_scoped_media_id("BV1ab411c7mD", 1) == "BV1ab411c7mD"
    assert _format_scoped_media_id("BV1ab411c7mD", 0) == "BV1ab411c7mD"
    assert _format_scoped_media_id("BV1ab411c7mD", 2) == "BV1ab411c7mD:p2"
    assert _format_scoped_media_id("BV1ab411c7mD:p2", 2) == "BV1ab411c7mD:p2"
    assert _format_scoped_media_id("BV1ab411c7mD:p2", 1) == "BV1ab411c7mD:p2"
    assert _format_scoped_media_id("BV1ab411c7mD:p2", 3) == "BV1ab411c7mD:p3"

    ref_p1 = MediaRef(platform="bilibili", raw_url="https://www.bilibili.com/video/BV1ab411c7mD", media_id="BV1ab411c7mD", page_num=1)
    ref_p2 = MediaRef(platform="bilibili", raw_url="https://www.bilibili.com/video/BV1ab411c7mD?p=2", media_id="BV1ab411c7mD", page_num=2)
    assert _scoped_media_key_for_ref(ref_p1) == "bilibili:BV1ab411c7mD"
    assert _scoped_media_key_for_ref(ref_p2) == "bilibili:BV1ab411c7mD:p2"

    assert _build_canonical_url_from_id("bilibili", "BV1ab411c7mD:p2") == "https://www.bilibili.com/video/BV1ab411c7mD?p=2"
    assert _build_canonical_url_from_id("bilibili", "BV1ab411c7mD", page_num=1) == "https://www.bilibili.com/video/BV1ab411c7mD"

    # ThumbnailLruCache MUST NOT let P2 thumbnails bleed into P1 prefix lookup!
    thumbs = ThumbnailLruCache(tmp_path / "thumbs")
    p2_src = _make_sample_jpeg(tmp_path / "src_p2.jpg", (20, 40, 220))
    saved_p2 = thumbs.save_images("bilibili:BV1ab411c7mD:p2", [p2_src], limit=3)
    assert len(saved_p2) == 1
    # Lookup P1 before P1 has any thumbnails -> MUST be empty, NOT P2's file!
    assert thumbs.get_for_key("bilibili:BV1ab411c7mD", limit=3) == []
    assert thumbs.get_for_key("bilibili:BV1ab411c7mD:p2", limit=3) == saved_p2

    p1_src = _make_sample_jpeg(tmp_path / "src_p1.jpg", (220, 40, 20))
    saved_p1 = thumbs.save_images("bilibili:BV1ab411c7mD", [p1_src], limit=3)
    assert thumbs.get_for_key("bilibili:BV1ab411c7mD", limit=3) == saved_p1
    assert thumbs.get_for_key("bilibili:BV1ab411c7mD:p2", limit=3) == saved_p2


@pytest.mark.asyncio
async def test_issue_40_bili_http_client_preserves_page_num_and_strips_scoped_suffix(
    tmp_path: Path,
) -> None:
    seen_bvids: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/x/web-interface/view":
            seen_bvids.append(request.url.params.get("bvid", ""))
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1ab411c7mD",
                        "aid": 555001,
                        "cid": 1001,
                        "title": "合集教程",
                        "duration": 60,
                        "owner": {"mid": 123, "name": "UP"},
                        "stat": {},
                        "pages": [
                            {"page": 1, "cid": 1001, "part": "第一集", "duration": 60},
                            {"page": 2, "cid": 1002, "part": "第二集", "duration": 95},
                        ],
                    },
                },
            )
        return httpx.Response(200, json={"code": 0, "data": []})

    auth = _logged_in_auth(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        client = BilibiliHttpClient(auth, WatchConfig(), http_client=hc)
        # Even if a scoped media_id ("BV1ab411c7mD:p2") is passed in, API receives clean bvid and page_num=2
        ref = MediaRef(
            platform="bilibili",
            raw_url="https://www.bilibili.com/video/BV1ab411c7mD?p=2",
            media_id="BV1ab411c7mD:p2",
            page_num=1,
        )
        media = await client.fetch_media(ref, include_comments=False, include_subtitles=False, include_danmaku=False)
        assert seen_bvids == ["BV1ab411c7mD"]
        assert media.page_num == 2
        assert media.cid == 1002
        assert media.share_url == "https://www.bilibili.com/video/BV1ab411c7mD?p=2"


@pytest.mark.asyncio
async def test_issue_40_multi_p_independent_cache_thumbs_and_concurrent_dedup(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "issue40.sqlite3")
    await store.initialize()
    try:
        p1_img = _make_sample_jpeg(tmp_path / "cover_p1.jpg", (240, 20, 20))
        p2_img = _make_sample_jpeg(tmp_path / "cover_p2.jpg", (20, 20, 240))
        bili_provider = _StubBiliProvider(
            cover_map={
                ("BV1ab411c7mD", 1): p1_img,
                ("BV1ab411c7mD", 2): p2_img,
            }
        )
        engine = _StubUnderstandEngine()
        orch = VideoWatchService(
            context=None,
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(cache_ttl_hours=24, inject_keyframes_to_chat=True),
            thumb_cache_dir=tmp_path / "thumbs",
            bili_http_client=bili_provider,  # type: ignore[arg-type]
        )

        # 1. Watch P1 first, then P2 -> P2 MUST NOT reuse P1 cache or P1 thumb!
        res_p1 = await orch.watch_ref("https://www.bilibili.com/video/BV1ab411c7mD")
        res_p2 = await orch.watch_ref("https://www.bilibili.com/video/BV1ab411c7mD?p=2")
        assert res_p1.from_cache is False
        assert res_p2.from_cache is False
        assert res_p1.digest.media_key == "bilibili:BV1ab411c7mD"
        assert res_p1.digest.media_id == "BV1ab411c7mD"
        assert "第P1集" in res_p1.digest.summary
        assert res_p2.digest.media_key == "bilibili:BV1ab411c7mD:p2"
        assert res_p2.digest.media_id == "BV1ab411c7mD:p2"
        assert res_p2.digest.share_url == "https://www.bilibili.com/video/BV1ab411c7mD?p=2"
        assert "第P2集" in res_p2.digest.summary
        assert len(res_p1.thumb_paths) == 1 and len(res_p2.thumb_paths) == 1
        assert res_p1.thumb_paths[0] != res_p2.thumb_paths[0]
        assert bili_provider.fetch_calls == [("BV1ab411c7mD", 1), ("BV1ab411c7mD", 2)]

        # 2. Re-watch both -> cache hits stay strictly isolated!
        hit_p1 = await orch.watch_ref("https://www.bilibili.com/video/BV1ab411c7mD")
        hit_p2 = await orch.watch_ref("https://www.bilibili.com/video/BV1ab411c7mD?p=2")
        assert hit_p1.from_cache is True and "第P1集" in hit_p1.digest.summary
        assert hit_p2.from_cache is True and "第P2集" in hit_p2.digest.summary
        assert hit_p1.thumb_paths == res_p1.thumb_paths
        assert hit_p2.thumb_paths == res_p2.thumb_paths
        assert len(bili_provider.fetch_calls) == 2

        # 3. Concurrent P1 + P2 on a new BV run independently; duplicate P2 reuses the same inflight task!
        gate = asyncio.Event()
        bili_conc = _StubBiliProvider(fetch_gate=gate)
        engine_conc = _StubUnderstandEngine()
        orch_conc = VideoWatchService(
            context=None,
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=engine_conc,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(cache_ttl_hours=24, inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs_conc",
            bili_http_client=bili_conc,  # type: ignore[arg-type]
        )

        t_p1 = asyncio.create_task(orch_conc.watch_ref("https://www.bilibili.com/video/BV1xx411c7mE"))
        t_p2a = asyncio.create_task(orch_conc.watch_ref("https://www.bilibili.com/video/BV1xx411c7mE?p=2"))
        t_p2b = asyncio.create_task(orch_conc.watch_ref("https://www.bilibili.com/video/BV1xx411c7mE?p=2"))
        await asyncio.sleep(0.03)
        gate.set()
        r1, r2a, r2b = await asyncio.gather(t_p1, t_p2a, t_p2b)

        assert r1.digest.media_key == "bilibili:BV1xx411c7mE"
        assert r2a.digest.media_key == "bilibili:BV1xx411c7mE:p2"
        assert r2b.digest.media_key == "bilibili:BV1xx411c7mE:p2"
        assert r2a is r2b  # Duplicate concurrent ?p=2 shared the EXACT same task!
        # Exactly 2 fetches total: one for P1, one for P2 (NOT 3, and NOT 1)!
        assert sorted(bili_conc.fetch_calls) == [("BV1xx411c7mE", 1), ("BV1xx411c7mE", 2)]
        assert sorted(engine_conc.calls) == [("BV1xx411c7mE", 1), ("BV1xx411c7mE", 2)]
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 2. Issue #41: Keep `_inflight` Across Outer Timeout Until Underlying Task Ends
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue_41_inflight_survives_outer_timeout_and_reuses_task_cleanly(
    tmp_path: Path,
) -> None:
    store = WatchStore(tmp_path / "issue41.sqlite3")
    await store.initialize()
    try:
        gate = asyncio.Event()
        started = asyncio.Event()
        bili_provider = _StubBiliProvider(fetch_gate=gate, fetch_started=started)
        engine = _StubUnderstandEngine()
        orch = VideoWatchService(
            context=None,
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(cache_ttl_hours=24, inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs_41",
            bili_http_client=bili_provider,  # type: ignore[arg-type]
        )

        url = "https://www.bilibili.com/video/BV1yy411c7mF?p=2"

        # First caller times out while underlying task is still running!
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(orch.watch_ref(url), timeout=0.04)

        await asyncio.wait_for(started.wait(), timeout=1.0)
        # `_inflight` MUST still retain the running shielded task!
        assert len(orch._inflight) == 1
        inflight_task = next(iter(orch._inflight.values()))
        assert not inflight_task.done()

        # Second caller arrives while first task is still running -> reuses the SAME task!
        second_waiter = asyncio.create_task(orch.watch_ref(url))
        await asyncio.sleep(0.02)
        assert len(bili_provider.fetch_calls) == 1  # ZERO duplicate fetch launched!

        # Release gate -> second caller gets the completed result & `_inflight` cleans up!
        gate.set()
        res2 = await asyncio.wait_for(second_waiter, timeout=2.0)
        assert res2.digest.media_key == "bilibili:BV1yy411c7mF:p2"
        assert len(bili_provider.fetch_calls) == 1
        assert len(engine.calls) == 1
        await asyncio.sleep(0)  # allow done callback tick
        assert orch._inflight == {}

        # Verify failing shielded task after outer timeout cleans `_inflight` WITHOUT unretrieved exception!
        loop = asyncio.get_running_loop()
        loop_errors: list[dict[str, Any]] = []
        orig_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
        try:
            fail_gate = asyncio.Event()
            fail_provider = _StubBiliProvider()
            fail_engine = _StubUnderstandEngine(gate=fail_gate, fail_exc=RuntimeError("boom_after_timeout"))
            orch_fail = VideoWatchService(
                context=None,
                http_transport=SimpleNamespace(),  # type: ignore[arg-type]
                browser_transport=None,
                understand_engine=fail_engine,  # type: ignore[arg-type]
                store=store,
                watch_config=WatchConfig(),
                reactive_config=ReactiveConfig(cache_ttl_hours=24, inject_keyframes_to_chat=False),
                thumb_cache_dir=tmp_path / "thumbs_41_fail",
                bili_http_client=fail_provider,  # type: ignore[arg-type]
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    orch_fail.watch_ref("https://www.bilibili.com/video/BV1zz411c7mG"),
                    timeout=0.04,
                )
            assert len(orch_fail._inflight) == 1
            fail_gate.set()
            await asyncio.sleep(0.05)
            assert orch_fail._inflight == {}
            assert loop_errors == []
        finally:
            loop.set_exception_handler(orig_handler)

        # Verify failure BEFORE create_task leaves zero stale keys in `_inflight`
        with pytest.raises(Exception):
            await orch.watch_ref("https://example.invalid/not-a-video")
        assert orch._inflight == {}

        # End-to-end `handle_llm_request`: Turn 1 times out -> Turn 2 reuses shielded task!
        h_gate = asyncio.Event()
        h_started = asyncio.Event()
        h_bili = _StubBiliProvider(fetch_gate=h_gate, fetch_started=h_started)
        h_engine = _StubUnderstandEngine()
        h_orch = VideoWatchService(
            context=None,
            http_transport=SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=h_engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(
                request_timeout_s=0.6,
                cache_ttl_hours=24,
                inject_keyframes_to_chat=False,
                inject_recent_browse_memory=False,
            ),
            thumb_cache_dir=tmp_path / "thumbs_41_handle",
            bili_http_client=h_bili,  # type: ignore[arg-type]
        )

        def _fake_event(text: str) -> Any:
            return SimpleNamespace(
                message_str=text,
                unified_msg_origin="qq:FriendMessage:10001",
                message_obj=SimpleNamespace(message=[]),
            )

        def _fake_req(text: str) -> Any:
            return SimpleNamespace(prompt=text, extra_user_content_parts=[], image_urls=[])

        msg = "快看 https://www.bilibili.com/video/BV1ww411c7mH?p=3"
        # Turn 1 times out after 0.6s while h_gate is still blocked
        res_t1 = await h_orch.handle_llm_request(_fake_event(msg), _fake_req(msg))
        assert res_t1 == []
        assert h_started.is_set()
        assert len(h_orch._inflight) == 1

        # Turn 2 arrives while underlying task is still running; release gate shortly after
        async def _release_soon() -> None:
            await asyncio.sleep(0.05)
            h_gate.set()

        releaser = asyncio.create_task(_release_soon())
        req_t2 = _fake_req(msg)
        res_t2 = await h_orch.handle_llm_request(_fake_event(msg), req_t2)
        await releaser
        assert len(res_t2) == 1
        assert res_t2[0].digest.media_key == "bilibili:BV1ww411c7mH:p3"
        assert len(h_bili.fetch_calls) == 1  # Strictly ONE fetch across both turns!
        assert len(h_engine.calls) == 1
        assert req_t2.extra_user_content_parts
        await asyncio.sleep(0)
        assert h_orch._inflight == {}
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Issue #43: Comment Post Uncertain Outcome & Thread Reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_issue_43_comment_client_classifies_pre_send_vs_uncertain_and_reconciles_thread(
    tmp_path: Path,
) -> None:
    item = _sample_comment_item(rpid=888001, oid=555001, root_id=0)
    mode = ["connect_error"]
    post_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        if request.url.path == "/x/v2/reply/add":
            post_calls += 1
            m = mode[0]
            if m == "connect_error":
                raise httpx.ConnectError("tcp refused")
            if m == "connect_timeout":
                raise httpx.ConnectTimeout("connect timed out")
            if m == "pool_timeout":
                raise httpx.PoolTimeout("pool exhausted")
            if m == "read_timeout":
                raise httpx.ReadTimeout("read timed out")
            if m == "write_timeout":
                raise httpx.WriteTimeout("write timed out")
            if m == "read_error":
                raise httpx.ReadError("connection reset mid-body")
            if m == "remote_proto":
                raise httpx.RemoteProtocolError("server closed early")
            if m == "decoding_error":
                raise httpx.DecodingError("corrupt gzip")
            if m == "http_200_bad_json":
                return httpx.Response(200, content=b"<html>gateway glitch</html>")
            if m == "http_200_empty":
                return httpx.Response(200, content=b"")
            if m == "http_200_list":
                return httpx.Response(200, content=b"[]")
            return httpx.Response(200, json={"code": 0, "data": {"rpid": 999111}})

        if request.url.path == "/x/v2/reply/reply":
            pn = int(request.url.params.get("pn", "1"))
            if mode[0] == "reconcile_page2":
                if pn == 1:
                    return httpx.Response(
                        200,
                        json={
                            "code": 0,
                            "data": {
                                "page": {"num": 1, "size": 20, "count": 25},
                                "replies": [
                                    {
                                        "rpid": 777001,
                                        "parent": 888001,
                                        "member": {"mid": "111111"},
                                        "content": {"message": "别人的评论"},
                                    }
                                ],
                            },
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "page": {"num": 2, "size": 20, "count": 25},
                            "replies": [
                                {
                                    "rpid": 999222,
                                    "parent": 888001,
                                    "member": {"mid": "900001"},
                                    "content": {"message": "回复 @阿明 : 哈哈这段确实太有意思啦！"},
                                }
                            ],
                        },
                    },
                )
            if mode[0] == "reconcile_error":
                raise httpx.ReadTimeout("reconcile timed out")
            return httpx.Response(
                200,
                json={"code": 0, "data": {"page": {"num": 1, "size": 20, "count": 0}, "replies": []}},
            )
        return httpx.Response(404)

    auth = _logged_in_auth(tmp_path, self_mid="900001")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        client = BilibiliCommentClient(auth, WatchConfig(), http_client=hc)

        # 1. Definite pre-send failures -> uncertain=False, status="failed"
        for m in ("connect_error", "connect_timeout", "pool_timeout"):
            mode[0] = m
            res = await client.post_comment_reply(item, "测试回复")
            assert res["ok"] is False
            assert res["status"] == "failed"
            assert res["uncertain"] is False

        # 2. Post-send timeouts -> uncertain=True, status="timeout"
        for m in ("read_timeout", "write_timeout"):
            mode[0] = m
            res = await client.post_comment_reply(item, "测试回复")
            assert res["ok"] is False
            assert res["status"] == "timeout"
            assert res["uncertain"] is True

        # 3. Stream breaks & HTTP 200 bad/empty JSON -> uncertain=True, status="uncertain"
        for m in ("read_error", "remote_proto", "decoding_error", "http_200_bad_json", "http_200_empty", "http_200_list"):
            mode[0] = m
            res = await client.post_comment_reply(item, "测试回复")
            assert res["ok"] is False
            assert res["status"] == "uncertain"
            assert res["uncertain"] is True

        assert post_calls == 11  # Strictly 1 attempt per call (never retries inside client)

        # 4. Thread reconciliation finds self reply on last page (pn=2), strips "回复 @xxx :"
        mode[0] = "reconcile_page2"
        found = await client.find_self_reply_in_thread(
            item,
            self_mid="900001",
            reply_text_hint="哈哈这段确实太有意思啦！",
        )
        assert found["checked"] is True
        assert found["found"] is True
        assert found["rpid"] == 999222

        # 5. Reconcile query network failure returns checked=False (conservative!)
        mode[0] = "reconcile_error"
        err_probe = await client.find_self_reply_in_thread(
            item,
            self_mid="900001",
            reply_text_hint="哈哈这段确实太有意思啦！",
        )
        assert err_probe["checked"] is False
        assert err_probe["found"] is False


@pytest.mark.asyncio
async def test_issue_43_interactor_reconciles_uncertain_posts_and_prevents_duplicates(
    tmp_path: Path,
) -> None:
    """End-to-end verification across all 5 Issue #43 reconciliation paths with real WatchStore."""
    now_ts = time.time()
    reply_text = "哈哈这段橘猫翻肚皮确实超治愈！"

    async def _run_scenario(
        db_name: str,
        *,
        post_outcomes: list[Any],
        reconcile_outcomes: list[Any],
    ) -> dict[str, Any]:
        store = WatchStore(tmp_path / db_name)
        await store.initialize()
        try:
            item = _sample_comment_item(rpid=888100, oid=555001, root_id=0, event_time=int(now_ts - 30))
            post_idx = [0]
            rec_idx = [0]
            in_preflight = [False]
            post_log: list[dict[str, Any]] = []
            inspect_log: list[dict[str, Any]] = []
            rec_log: list[dict[str, Any]] = []

            def _handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/x/msgfeed/at":
                    return httpx.Response(
                        200,
                        json={
                            "code": 0,
                            "data": {
                                "items": [
                                    {
                                        "id": 1,
                                        "at_time": item.event_time,
                                        "user": {"mid": int(item.sender_mid), "nickname": item.sender_name},
                                        "item": {
                                            "type": "reply",
                                            "business_id": 1,
                                            "subject_id": item.oid,
                                            "root_id": 0,
                                            "target_id": 0,
                                            "source_id": item.rpid,
                                            "source_content": item.content,
                                            "title": item.title,
                                            "uri": item.uri,
                                            "hide_reply_button": False,
                                        },
                                    }
                                ]
                            },
                        },
                    )
                if request.url.path == "/x/v2/reply/add":
                    form = parse_qs(request.content.decode("utf-8"))
                    post_log.append(form)
                    action = post_outcomes[min(post_idx[0], len(post_outcomes) - 1)]
                    post_idx[0] += 1
                    if isinstance(action, Exception):
                        raise action
                    return action
                if request.url.path == "/x/v2/reply/reply":
                    if in_preflight[0]:
                        inspect_log.append(dict(request.url.params))
                        return httpx.Response(
                            200,
                            json={
                                "code": 0,
                                "data": {
                                    "root": {
                                        "rpid": item.rpid,
                                        "state": 0,
                                        "invisible": False,
                                        "folder": {"is_folded": False},
                                    },
                                    "page": {"num": 1, "size": 20, "count": 0},
                                    "replies": [],
                                },
                            },
                        )
                    rec_log.append(dict(request.url.params))
                    action = reconcile_outcomes[min(rec_idx[0], len(reconcile_outcomes) - 1)]
                    rec_idx[0] += 1
                    if isinstance(action, Exception):
                        raise action
                    return action
                return httpx.Response(404)

            auth = _logged_in_auth(tmp_path, self_mid="900001")
            cfg = CommentInteractConfig.from_plugin_config(
                {
                    "comment_interact": {
                        "enabled": True,
                        "handle_at": True,
                        "handle_reply": False,
                        "reply_scope": "owner_only",
                        "owner_mid": "200001",
                        "daily_reply_limit": 10,
                        "min_reply_interval_s": 0,
                        "watch_video_before_reply": False,
                        "record_to_companion": False,
                    }
                }
            )

            async def _no_sleep(_s: float) -> None:
                return None

            async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
                client = BilibiliCommentClient(auth, WatchConfig(), http_client=hc)
                orig_inspect = client.inspect_target_comment

                async def _tracked_inspect(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    in_preflight[0] = True
                    try:
                        return await orig_inspect(*args, **kwargs)
                    finally:
                        in_preflight[0] = False

                client.inspect_target_comment = _tracked_inspect  # type: ignore[method-assign]
                ctx = _FixedReplyLLMContext(reply_text)
                bridge = CompanionBridge(ctx, CompanionBridgeConfig())

                def _make_interactor() -> BilibiliCommentInteractor:
                    return BilibiliCommentInteractor(
                        client,
                        None,
                        bridge,
                        _AllowAllRoleGate(),
                        store,
                        cfg,
                        context=ctx,
                        clock=lambda: now_ts,
                        sleep_fn=_no_sleep,
                    )

                interactor1 = _make_interactor()
                res1 = await interactor1.run_once(respect_role_gate=True, dry_run=False)
                # Fresh interactor instance on poll 2 proves SQLite persistence survives restarts!
                interactor2 = _make_interactor()
                res2 = await interactor2.run_once(respect_role_gate=True, dry_run=False)
                interactor3 = _make_interactor()
                res3 = await interactor3.run_once(respect_role_gate=True, dry_run=False)
                history = await store.list_comment_interactions(limit=10)
                today_cnt = await store.count_comment_replies_today()

            return {
                "res1": res1,
                "res2": res2,
                "res3": res3,
                "post_count": len(post_log),
                "inspect_count": len(inspect_log),
                "rec_count": len(rec_log),
                "history": history,
                "today_cnt": today_cnt,
                "llm_calls": len(ctx.calls),
            }
        finally:
            await store.close()

    # Scenario A: HTTP 200 invalid JSON on poll 1 -> reply actually exists on Bilibili on poll 2 -> ZERO repost!
    sc_a = await _run_scenario(
        "sc_a.sqlite3",
        post_outcomes=[httpx.Response(200, content=b"not-valid-json")],
        reconcile_outcomes=[
            httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "page": {"num": 1, "size": 20, "count": 1},
                        "replies": [
                            {
                                "rpid": 999501,
                                "parent": 888100,
                                "member": {"mid": "900001"},
                                "content": {"message": f"回复 @阿明 : {reply_text}"},
                            }
                        ],
                    },
                },
            )
        ],
    )
    assert sc_a["res1"]["items"][0]["decision"] == "pending_reconcile"
    assert sc_a["res2"]["reconciled_count"] == 1
    assert sc_a["res2"]["items"][0]["decision"] == "reconciled_reply"
    assert sc_a["res3"]["status"] == "no_actionable_items"
    assert sc_a["post_count"] == 1  # Strictly NO duplicate post!
    assert sc_a["rec_count"] == 1
    assert sc_a["history"][0]["decision"] == "reply"
    assert sc_a["today_cnt"] == 1

    # Scenario B: Stream break (ReadError) on poll 1 -> thread verified missing on poll 2 -> 1 safe resend succeeds!
    sc_b = await _run_scenario(
        "sc_b.sqlite3",
        post_outcomes=[
            httpx.ReadError("reset while reading"),
            httpx.Response(200, json={"code": 0, "data": {"rpid": 999502}}),
        ],
        reconcile_outcomes=[
            httpx.Response(
                200,
                json={"code": 0, "data": {"page": {"num": 1, "size": 20, "count": 0}, "replies": []}},
            )
        ],
    )
    assert sc_b["res1"]["items"][0]["decision"] == "pending_reconcile"
    assert sc_b["res2"]["replied_count"] == 1
    assert sc_b["res3"]["status"] == "no_actionable_items"
    assert sc_b["post_count"] == 2  # Initial uncertain + 1 verified resend
    assert sc_b["rec_count"] == 1
    assert sc_b["llm_calls"] == 1  # Reused saved reply text without redundant LLM call!
    assert sc_b["history"][0]["decision"] == "reply"

    # Scenario C: Reconcile probe network failure -> conservatively stays pending_reconcile, ZERO blind repost!
    sc_c = await _run_scenario(
        "sc_c.sqlite3",
        post_outcomes=[httpx.RemoteProtocolError("truncated chunk")],
        reconcile_outcomes=[
            httpx.ReadTimeout("probe timeout 1"),
            httpx.ReadTimeout("probe timeout 2"),
        ],
    )
    assert sc_c["post_count"] == 1  # NEVER blind-posted while reconcile failed!
    assert sc_c["rec_count"] == 2
    assert sc_c["res2"]["items"][0]["decision"] == "pending_reconcile"
    assert sc_c["res3"]["items"][0]["decision"] == "pending_reconcile"
    assert sc_c["history"][0]["decision"] == "pending_reconcile"
    assert sc_c["today_cnt"] == 0

    # Scenario D: Max safe resend cap = 1 prevents infinite loop when resend ALSO breaks!
    sc_d = await _run_scenario(
        "sc_d.sqlite3",
        post_outcomes=[
            httpx.ReadError("stream break 1"),
            httpx.ReadError("stream break 2"),
        ],
        reconcile_outcomes=[
            httpx.Response(
                200,
                json={"code": 0, "data": {"page": {"num": 1, "size": 20, "count": 0}, "replies": []}},
            ),
            httpx.Response(
                200,
                json={"code": 0, "data": {"page": {"num": 1, "size": 20, "count": 0}, "replies": []}},
            ),
        ],
    )
    assert sc_d["post_count"] == 2  # Initial + max 1 safe resend; poll 3 MUST NOT post a 3rd time!
    assert sc_d["rec_count"] == 2
    assert sc_d["res3"]["items"][0]["decision"] == "failed"
    assert sc_d["res3"]["items"][0]["reason"] == "reconcile_retry_exhausted"
    assert sc_d["history"][0]["decision"] == "failed"

    # Scenario E: Pre-send ConnectError (uncertain=False) -> normal retry on poll 2 without reconcile probe!
    sc_e = await _run_scenario(
        "sc_e.sqlite3",
        post_outcomes=[
            httpx.ConnectError("tcp refused before send"),
            httpx.Response(200, json={"code": 0, "data": {"rpid": 999505}}),
        ],
        reconcile_outcomes=[],
    )
    assert sc_e["res1"]["items"][0]["decision"] == "failed"
    assert sc_e["res1"]["items"][0]["uncertain"] is False
    assert sc_e["res2"]["replied_count"] == 1
    assert sc_e["res3"]["status"] == "no_actionable_items"
    assert sc_e["post_count"] == 2
    assert sc_e["rec_count"] == 0
    assert sc_e["history"][0]["decision"] == "reply"
