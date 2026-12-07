"""Tests for 3-channel (QQ × Douyin × Bilibili) proactive share matrix and multi-platform browsing."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_companion_bridge import (
    FakeAudienceRef,
    FakeCompanionAPI,
    FakeScopeKind,
    FakeScopeRef,
    FakeTargetContext,
    _install_fake_companion_modules,
    _sample_bili_media,
    _sample_digest,
    _sample_douyin_media,
)
from video_watch.companion.bridge import CompanionBridge
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import ReactiveConfig, VideoWatchService
from video_watch.models import BrowseCandidate, DmShareCardResult, VideoMedia, WatchConfig
from video_watch.store import WatchStore


class _TriPlatformCompanionAPI(FakeCompanionAPI):
    def __init__(self) -> None:
        super().__init__(targets=("10001", "88801", "99901"))

    def mobile_target_context(self, user_id: str) -> tuple[Any, Any, FakeTargetContext] | None:
        table = {
            "10001": ("default", "onebot-user:10001"),
            "88801": ("douyin_main", "douyin-user:88801"),
            "99901": ("bilibili_main", "bilibili-user:99901"),
        }
        if user_id not in table:
            return None
        plat, subj = table[user_id]
        scope = FakeScopeRef("inst-1", plat, FakeScopeKind.PRIVATE, user_id)
        ctx = FakeTargetContext(
            key=f"private:{plat}:{user_id}",
            scope=scope,
            audience=FakeAudienceRef(scope=scope, recipients=(subj,)),
            role_binding={"role": "girlfriend", "revision": 1},
        )
        return self.controller.session, self.application, ctx


class _FakeCtx:
    def __init__(self) -> None:
        self.sent_messages: list[tuple[str, Any]] = []

    def get_platform_inst(self, platform_id: str) -> Any:
        mapping = {"default": "aiocqhttp", "douyin_main": "douyin", "bilibili_main": "bilibili"}
        if platform_id in mapping:
            return types.SimpleNamespace(
                meta=lambda name=mapping[platform_id], pid=platform_id: types.SimpleNamespace(name=name, id=pid)
            )
        return None

    async def send_message(self, umo: str, chain: Any) -> bool:
        self.sent_messages.append((umo, chain))
        return True


class _FakeMediaProvider:
    def __init__(self, media: VideoMedia) -> None:
        self.media = media
        self.downloaded: list[Path] = []

    async def fetch_media(self, _ref: Any, **_kwargs: Any) -> VideoMedia:
        return self.media

    async def download_video(self, _media: VideoMedia, dst: Path, **_kwargs: Any) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"\x00" * 2048)
        self.downloaded.append(dst)
        return dst

    async def fetch_popular(self, *, limit: int = 10) -> list[BrowseCandidate]:
        return [BrowseCandidate.from_media(self.media, source_channel="popular")]

    async def fetch_hot_search(self, limit: int = 10) -> list[Any]:
        return []


class _FakeDouyinDm:
    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.card_calls: list[tuple[str, str]] = []
        self.text_calls: list[tuple[str, str]] = []

    async def share_video_card(self, aweme_id: str, friend_name: str) -> DmShareCardResult:
        self.card_calls.append((aweme_id, friend_name))
        return DmShareCardResult(
            ok=self.ok,
            media_id=aweme_id,
            platform="douyin",
            target_friend=friend_name,
            error="" if self.ok else "CARD_FAIL",
            fallback_recommended=not self.ok,
        )

    async def send_text(self, friend_name: str, text: str) -> bool:
        self.text_calls.append((friend_name, text))
        return True


class _FakeBiliDm:
    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.card_calls: list[tuple[str, Any]] = []
        self.text_calls: list[tuple[str, str]] = []

    async def share_video_card(self, receiver_uid: int | str, media_or_bvid: Any, **_kwargs: Any) -> DmShareCardResult:
        self.card_calls.append((str(receiver_uid), media_or_bvid))
        mid = media_or_bvid.media_id if isinstance(media_or_bvid, VideoMedia) else str(media_or_bvid)
        return DmShareCardResult(
            ok=self.ok,
            media_id=mid,
            platform="bilibili",
            target_friend=str(receiver_uid),
            error="" if self.ok else "BILI_CARD_FAIL",
            fallback_recommended=not self.ok,
            msg_key=777 if self.ok else 0,
        )

    async def send_text(self, receiver_uid: int | str, text: str, **_kwargs: Any) -> list[int]:
        self.text_calls.append((str(receiver_uid), text))
        return [888]


async def _build_3ch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    qq_mode: str = "off",
    dy_mode: str = "off",
    bi_mode: str = "off",
    bili_card_ok: bool = True,
    dy_card_ok: bool = True,
    daily_share_limit: int = 5,
):
    api = _TriPlatformCompanionAPI()
    _install_fake_companion_modules(monkeypatch, api)
    ctx = _FakeCtx()
    dy_http = _FakeMediaProvider(_sample_douyin_media())
    bi_http = _FakeMediaProvider(_sample_bili_media())
    dy_dm = _FakeDouyinDm(ok=dy_card_ok)
    bi_dm = _FakeBiliDm(ok=bili_card_ok)
    store = WatchStore(tmp_path / "share3ch.sqlite3")
    await store.initialize()

    wcfg = WatchConfig(temp_dir=str(tmp_path / "work"))
    reactive = VideoWatchService(
        context=ctx,
        http_transport=dy_http,  # type: ignore[arg-type]
        browser_transport=None,
        bili_http_client=bi_http,  # type: ignore[arg-type]
        understand_engine=types.SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=wcfg,
        reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
        thumb_cache_dir=tmp_path / "thumbs",
    )
    bridge = CompanionBridge(ctx, {"companion": {"prefer_private_companion": True}})
    pcfg = ProactiveConfig(
        qq_share_mode=qq_mode,  # type: ignore[arg-type]
        douyin_share_mode=dy_mode,  # type: ignore[arg-type]
        bilibili_share_mode=bi_mode,  # type: ignore[arg-type]
        douyin_target_friend_name="小明",
        bilibili_target_uid="99901",
        bilibili_card_fallback_to_link=True,
        douyin_card_fallback_to_link=True,
        cross_channel_context_hint=True,
        daily_share_limit=daily_share_limit,
    )
    orch = ProactiveBrowseOrchestrator(
        http_transport=dy_http,  # type: ignore[arg-type]
        browser_transport=None,
        bili_http_client=bi_http,  # type: ignore[arg-type]
        watch_service=reactive,
        bridge=bridge,
        store=store,
        watch_config=wcfg,
        proactive_config=pcfg,
        dm_client=dy_dm,  # type: ignore[arg-type]
        bili_dm_client=bi_dm,  # type: ignore[arg-type]
    )
    return orch, api, ctx, dy_dm, bi_dm, bi_http, store


@pytest.mark.asyncio
async def test_3ch_bili_card_only_plus_qq_message_only_with_cross_channel_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, ctx, dy_dm, bi_dm, _bi_http, store = await _build_3ch(
        monkeypatch, tmp_path, qq_mode="message_only", dy_mode="off", bi_mode="card_only"
    )
    try:
        bili_media = _sample_bili_media()
        out = await orch.deliver_cross_channel_share(_sample_digest("bilibili"), media=bili_media)
        assert out.accepted is True
        assert out.channel == "bilibili+qq"
        assert out.delivered_count == 2

        # Bilibili DM got native msg_type=7 video card (`receiver_uid` first!)
        assert len(bi_dm.card_calls) == 1
        assert bi_dm.card_calls[0][0] == "99901"
        assert dy_dm.card_calls == []

        # QQ got companion contact strictly on `default` with Bilibili cross-channel hint!
        assert len(api.proactive.contact_calls) == 1
        call = api.proactive.contact_calls[0]
        assert call["context"].scope.platform == "default"
        assert "我刚在B站私信里把这条视频卡片分享给了对方" in call["intents"][0].thought.summary
        assert ctx.sent_messages == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_3ch_bili_card_and_message_and_failure_link_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Native card succeeds -> companion message on bilibili_main omits duplicate URL
    orch1, api1, _ctx1, _dy1, bi1, _bh1, store1 = await _build_3ch(
        monkeypatch, tmp_path / "ok", qq_mode="off", dy_mode="off", bi_mode="card_and_message", bili_card_ok=True
    )
    try:
        out1 = await orch1.deliver_cross_channel_share(_sample_digest("bilibili"), media=_sample_bili_media())
        assert out1.accepted is True
        assert out1.channel == "bilibili"
        assert len(bi1.card_calls) == 1
        assert len(api1.proactive.contact_calls) == 1
        assert api1.proactive.contact_calls[0]["context"].scope.platform == "bilibili_main"
        summary = api1.proactive.contact_calls[0]["intents"][0].thought.summary
        assert "无需重复粘贴原链接" in summary
    finally:
        await store1.close()

    # 2. Native card fails -> companion message flips include_url=True
    orch2, api2, _ctx2, _dy2, _bi2, _bh2, store2 = await _build_3ch(
        monkeypatch, tmp_path / "fail", qq_mode="off", dy_mode="off", bi_mode="card_and_message", bili_card_ok=False
    )
    try:
        out2 = await orch2.deliver_cross_channel_share(_sample_digest("bilibili"), media=_sample_bili_media())
        assert out2.accepted is True
        summary2 = api2.proactive.contact_calls[0]["intents"][0].thought.summary
        assert "https://www.bilibili.com/video/BV1GJ411x7h7" in summary2
    finally:
        await store2.close()


@pytest.mark.asyncio
async def test_3ch_cross_platform_card_fallback_and_qq_bili_video_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Douyin video sent to bilibili card_only -> falls back to link text in Bilibili DM!
    orch, api, ctx, _dy_dm, bi_dm, bi_http, store = await _build_3ch(
        monkeypatch, tmp_path, qq_mode="video_and_message", dy_mode="off", bi_mode="card_only"
    )
    try:
        out_cross = await orch.deliver_cross_channel_share(
            _sample_digest("douyin"), channel_override="bilibili"
        )
        assert out_cross.accepted is True
        assert bi_dm.card_calls == []
        assert len(bi_dm.text_calls) == 1
        assert "https://www.douyin.com/video/7660875690212492466" in bi_dm.text_calls[0][1]

        # Bilibili video sent to QQ video_and_message -> downloads via BilibiliHttpClient & cleans up MP4!
        out_qq = await orch.deliver_cross_channel_share(
            _sample_digest("bilibili"), media=_sample_bili_media(), channel_override="qq"
        )
        assert out_qq.accepted is True
        assert len(ctx.sent_messages) == 1
        assert ctx.sent_messages[0][0] == "default:FriendMessage:10001"
        assert len(bi_http.downloaded) == 1
        assert not bi_http.downloaded[0].exists()
        assert len(api.proactive.contact_calls) == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_proactive_run_once_records_discovered_watches_and_shares(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, _ctx, _dy_dm, bi_dm, _bi_http, store = await _build_3ch(
        monkeypatch, tmp_path, qq_mode="message_only", dy_mode="off", bi_mode="card_only"
    )
    orch.watch_service.understand_engine = types.SimpleNamespace(
        understand=lambda media, **_kw: _async_return(_sample_digest(media.platform, media.media_id))
    )
    try:
        res1 = await orch.run_once(respect_min_gap=False)
        assert res1.status == "shared"
        assert res1.candidates_discovered >= 1
        assert res1.candidates_after_triage == 1
        assert res1.share_outcome is not None and res1.share_outcome.accepted is True
        assert len(bi_dm.card_calls) == 1
        assert len(api.proactive.contact_calls) == 1

        # Second run deduplicates the already-shared Bilibili candidate cleanly
        res2 = await orch.run_once(respect_min_gap=False)
        assert res2.status == "no_new_candidates"
        assert res2.candidates_after_triage == 0
    finally:
        await store.close()


async def _async_return(val: Any) -> Any:
    return val
