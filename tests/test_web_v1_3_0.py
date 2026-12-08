"""v1.3.0 Web API (9 new routes = 34 total) & 「我会陪你刷视频」 Dashboard tests.

Covers:
- All 9 new REST routes:
  1. GET  /history/search (FTS5 CJK + optional fail-open embedding hook)
  2. POST /history/pin
  3. GET  /history/refresh-candidates
  4. POST /history/refresh
  5. GET  /history/rejected (rejected_videos + gate_audit + content_hash_collisions)
  6. POST /history/restore
  7. POST /history/archive (dry_run & execute, protecting pinned videos)
  8. GET  /topics
  9. POST /topics/synthesize
- Operator auth guard on all 9 new routes
- Extended GET /history?sort=recent|ranked, GET /status memory summary, POST /watchlist/add with ttl_hours=0,
  POST /test/watch & GET /taste returning taste_reason
- Atomic POST /config validation for all 14 new v1.3.0 schema keys
- Brand rename 「我会陪你刷视频」 + logo.png + 6 private_companion themes + always-visible topbar theme switcher
"""

from __future__ import annotations

import json
import re
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from video_watch.companion.bridge import CompanionBridge
from video_watch.companion.reactive import WatchResult
from video_watch.companion.topic_digest import TopicDigestConfig, TopicDigestSynthesizer
from video_watch.models import BiliAccountInfo, VideoDigest, WatchConfig
from video_watch.store import WatchStore
from video_watch.web.api import API_PREFIX, VideoWatchWebAPI

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"
SCHEMA_PATH = PLUGIN_ROOT / "_conf_schema.json"


class _FakeReq:
    def __init__(
        self,
        *,
        username: str = "admin",
        body: dict[str, Any] | None = None,
        query: dict[str, str] | None = None,
    ) -> None:
        self.username = username
        self._body = body or {}
        self.query = query or {}

    async def json(self, default: Any = None) -> Any:
        return self._body if self._body is not None else default


class _FakeContextV13:
    def __init__(self) -> None:
        self.registered_web_apis: list[tuple[Any, ...]] = []
        self.core_cfg: dict[str, Any] = {"platform": []}
        self.platform_manager = None

    def register_web_api(self, route: str, view_handler: Any, methods: list[str], desc: str) -> None:
        self.registered_web_apis.append((route, view_handler, methods, desc))

    def get_config(self) -> dict[str, Any]:
        return self.core_cfg

    def get_all_providers(self) -> list[Any]:
        return []

    def get_using_provider(self) -> Any:
        return None

    def get_all_stt_providers(self) -> list[Any]:
        return []

    def get_using_stt_provider(self) -> Any:
        return None


def _make_plugin(store: WatchStore, ctx: _FakeContextV13) -> Any:
    p = types.SimpleNamespace()
    p.PLUGIN_VERSION = "1.3.0"
    p.context = ctx
    p.config = {
        "reactive": {"enable": True},
        "understanding": {"vision_provider_id": ""},
        "proactive": {
            "bilibili_qq_share_mode": "smart_video_miniapp_link",
            "watchlist_ttl_hours": 72,
            "watchlist_nudge_lead_hours": 24,
            "watchlist_soft_demote_expired": False,
        },
        "role_gate": {
            "gate_mode": "auto",
            "min_promote_score": 6.5,
            "promote_score_soft_mode": False,
        },
        "memory": {
            "keep_rejected_digests": True,
            "enable_embedding_search": False,
            "enable_digest_refresh": True,
            "digest_refresh_ttl_hours": 168,
            "refresh_candidate_min_age_days": 7,
            "enable_topic_digest": True,
            "topic_digest_every_n": 20,
            "enable_video_archive": False,
            "archive_after_days": 180,
            "archive_max_importance": 0.6,
        },
    }
    p.watch_config = WatchConfig()
    p.store = store
    p.bridge = CompanionBridge(ctx)
    p.role_gate = None
    p.proactive = None
    p.comment_interactor = None
    p.topic_synthesizer = None
    p.shared_browser = types.SimpleNamespace(
        is_logged_in=False,
        captcha_tripped=False,
        status_snapshot=lambda: {"is_logged_in": False, "captcha_tripped": False},
    )
    p.dm_client = None
    p.bili_auth = types.SimpleNamespace(get_account_info=lambda: BiliAccountInfo())

    async def _watch_ref(url: str, *, depth: str = "standard", **_kw: Any) -> WatchResult:
        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1taste12345",
            title_or_desc="冬日手冲咖啡指南",
            author_name="咖啡实验室",
            duration_s=120.0,
            summary="讲透水温、研磨度与闷蒸时间三个核心变量。",
            impression="很适合周末早上照着做一杯。",
            self_score=8.7,
            taste_reason="步骤清晰又治愈，画面质感很好",
            digest_version=2,
            tname="美食",
            mode_used="native_video_stream",
            confidence="high",
            share_url="https://www.bilibili.com/video/BV1taste12345",
        )
        return WatchResult(digest=digest, from_cache=False)

    p.reactive = types.SimpleNamespace(
        watch_ref=_watch_ref,
        refresh_digest=AsyncMock(
            return_value={
                "ok": True,
                "media_key": "bilibili:BV1oldmeta01",
                "digest_version": 2,
                "skipped": False,
            }
        ),
    )

    async def _ensure() -> None:
        return None

    async def _apply_update() -> None:
        return None

    p._ensure_initialized = _ensure
    p.apply_config_update = _apply_update
    return p


@pytest.mark.asyncio
async def test_v1_3_0_all_9_new_routes_end_to_end(tmp_path: Path) -> None:
    now_holder = {"ts": 1_750_000_000.0}
    store = WatchStore(tmp_path / "v13.sqlite3", clock=lambda: now_holder["ts"])
    await store.initialize()
    ctx = _FakeContextV13()
    plugin = _make_plugin(store, ctx)

    async def _fake_topic_llm(system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "summary": "两条咖啡与猫咖视频都偏治愈暖色调，兼顾实用技巧与反差萌。",
                "bullets": [
                    "[视频1] 展示低温手冲萃茶与咖啡水温控制",
                    "[视频2] 分享雨夜猫咖拿铁与橘猫擦嘴名场面",
                ],
            },
            ensure_ascii=False,
        )

    plugin.topic_synthesizer = TopicDigestSynthesizer(
        store,
        ctx,
        TopicDigestConfig.from_plugin_config(plugin.config),
        llm_fn=_fake_topic_llm,
        clock=lambda: now_holder["ts"],
    )

    req_holder: dict[str, Any] = {"req": _FakeReq(username="admin")}
    api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

    try:
        # 1. Exact 35 routes registered
        assert api.register() == 35

        # Seed aged low-quality video (eligible for refresh & archive)
        now_holder["ts"] = 1_750_000_000.0 - 200 * 86_400
        d_old = VideoDigest(
            platform="bilibili",
            media_id="BV1oldmeta01",
            title_or_desc="早期仅简介拉取的普通杂谈",
            author_name="普通作者",
            summary="早期仅依据标题和简介生成的简单记录。",
            self_score=4.2,
            tname="生活",
            mode_used="metadata_only",
            confidence="low",
            share_url="https://www.bilibili.com/video/BV1oldmeta01",
        )
        await store.mark_watched(d_old.media_key, d_old, source_channel="proactive")

        # Seed two recent high-score videos in same topic ("咖啡日常") + one gate-rejected video
        now_holder["ts"] = 1_750_000_000.0 - 3600
        d_cat = VideoDigest(
            platform="bilibili",
            media_id="BV1coffee001",
            title_or_desc="雨夜猫咖的橘猫偷喝手冲拿铁",
            author_name="猫咖日记",
            summary="雨夜咖啡馆里橘猫悄悄偷舔拿铁奶泡并淡定擦嘴。",
            self_score=8.9,
            taste_reason="橘猫反差萌太治愈",
            tname="咖啡日常",
            tags=("手冲", "拿铁"),
            mode_used="native_video_stream",
            confidence="high",
            share_url="https://www.bilibili.com/video/BV1coffee001",
        )
        await store.mark_watched(d_cat.media_key, d_cat, source_channel="reactive")
        await store.record_watch_taste(
            "bilibili:BV1coffee001",
            platform="bilibili",
            tname="咖啡日常",
            up_mid="101",
            up_name="猫咖日记",
            title=d_cat.title_or_desc,
            self_score=8.9,
            taste_reason="橘猫反差萌太治愈",
        )

        now_holder["ts"] = 1_750_000_000.0
        d_brew = VideoDigest(
            platform="douyin",
            media_id="740000000102",
            title_or_desc="手冲咖啡水温控制与闷蒸实战",
            author_name="手冲师阿木",
            summary="用92度水温慢注闷蒸30秒，风味干净不苦涩。",
            self_score=8.2,
            taste_reason="干货满满节奏舒服",
            tname="咖啡日常",
            tags=("手冲", "咖啡"),
            mode_used="keyframes_audio",
            confidence="high",
            share_url="https://www.douyin.com/video/740000000102",
        )
        await store.mark_watched(d_brew.media_key, d_brew, source_channel="reactive")

        d_rej = VideoDigest(
            platform="bilibili",
            media_id="BV1rej000001",
            title_or_desc="被误判成推广的测评视频",
            author_name="数码测评君",
            summary="其实主要是正常参数实测。",
            is_pure_ad=True,
            cacheable=False,
            mode_used="keyframes_audio",
            confidence="medium",
        )
        saved_rej = await store.mark_watched(
            d_rej.media_key, d_rej, keep_rejected=True, reject_reason="is_pure_ad"
        )
        assert saved_rej is False

        # 2. Operator auth guard blocks all 9 new routes when unauthenticated
        req_holder["req"] = _FakeReq(username="")
        for fn in (
            api.api_history_search,
            api.api_history_pin,
            api.api_history_refresh_candidates,
            api.api_history_refresh,
            api.api_history_rejected,
            api.api_history_restore,
            api.api_history_archive,
            api.api_topics,
            api.api_topics_synthesize,
        ):
            with pytest.raises(PermissionError):
                await fn()

        # 3. POST /history/pin + GET /history?sort=ranked vs recent
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"media_key": "bilibili:BV1coffee001", "pinned": True},
        )
        r_pin = await api.api_history_pin()
        assert r_pin["status"] == "ok"
        assert r_pin["data"]["pinned"] is True

        req_holder["req"] = _FakeReq(username="admin", query={"platform": "all", "sort": "ranked", "limit": "10"})
        r_ranked = await api.api_history()
        assert r_ranked["status"] == "ok"
        assert r_ranked["data"]["sort"] == "ranked"
        assert r_ranked["data"]["items"][0]["media_key"] == "bilibili:BV1coffee001"
        assert r_ranked["data"]["items"][0]["pinned"] is True
        assert r_ranked["data"]["items"][0]["taste_reason"] == "橘猫反差萌太治愈"

        # 4. GET /history/search (CJK FTS5 search)
        req_holder["req"] = _FakeReq(username="admin", query={"q": "手冲", "platform": "all", "top_k": "10"})
        r_search = await api.api_history_search()
        assert r_search["status"] == "ok"
        assert r_search["data"]["total"] >= 2
        found_keys = {item["media_key"] for item in r_search["data"]["items"]}
        assert "bilibili:BV1coffee001" in found_keys
        assert "douyin:740000000102" in found_keys

        # 5. GET /history/refresh-candidates & POST /history/refresh
        req_holder["req"] = _FakeReq(username="admin", query={"min_age_days": "7", "limit": "20", "platform": "all"})
        r_cands = await api.api_history_refresh_candidates()
        assert r_cands["status"] == "ok"
        assert any(c["media_key"] == "bilibili:BV1oldmeta01" for c in r_cands["data"]["items"])

        req_holder["req"] = _FakeReq(
            username="admin",
            body={"media_key": "bilibili:BV1oldmeta01", "reason": "manual", "force": True},
        )
        r_ref = await api.api_history_refresh()
        assert r_ref["status"] == "ok"
        assert r_ref["data"]["digest_version"] == 2
        plugin.reactive.refresh_digest.assert_awaited_once_with(
            "bilibili:BV1oldmeta01", reason="manual", force=True
        )

        # 6. GET /history/rejected & POST /history/restore
        req_holder["req"] = _FakeReq(username="admin", query={"limit": "30"})
        r_rej = await api.api_history_rejected()
        assert r_rej["status"] == "ok"
        assert len(r_rej["data"]["rejected_videos"]) == 1
        assert r_rej["data"]["rejected_videos"][0]["media_key"] == "bilibili:BV1rej000001"
        assert len(r_rej["data"]["gate_audit"]) >= 1
        assert "GROUP BY" in r_rej["data"]["collision_sql"]

        req_holder["req"] = _FakeReq(username="admin", body={"media_key": "bilibili:BV1rej000001"})
        r_rest = await api.api_history_restore()
        assert r_rest["status"] == "ok"
        assert r_rest["data"]["restored"] is True
        assert r_rest["data"]["state"] == "watched"

        # 7. POST /topics/synthesize & GET /topics
        req_holder["req"] = _FakeReq(username="admin", body={"topic": "咖啡日常", "force": True})
        r_syn = await api.api_topics_synthesize()
        assert r_syn["status"] == "ok"
        assert len(r_syn["data"]["synthesized"]) == 1

        req_holder["req"] = _FakeReq(username="admin", query={"limit": "20"})
        r_topics = await api.api_topics()
        assert r_topics["status"] == "ok"
        assert r_topics["data"]["count"] == 1
        assert r_topics["data"]["items"][0]["topic"] == "咖啡日常"
        assert len(r_topics["data"]["items"][0]["bullets"]) == 2

        # 8. POST /history/archive (dry_run=True then dry_run=False archives old unpinned low-importance row only)
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"dry_run": True, "max_age_days": 180, "max_importance": 0.6},
        )
        r_arch_dry = await api.api_history_archive()
        assert r_arch_dry["status"] == "ok"
        assert r_arch_dry["data"]["dry_run"] is True
        assert r_arch_dry["data"]["candidate_count"] == 1
        assert r_arch_dry["data"]["archived_count"] == 0

        req_holder["req"] = _FakeReq(
            username="admin",
            body={"dry_run": False, "max_age_days": 180, "max_importance": 0.6},
        )
        r_arch_run = await api.api_history_archive()
        assert r_arch_run["status"] == "ok"
        assert r_arch_run["data"]["archived_count"] == 1
        assert "bilibili:BV1oldmeta01" in r_arch_run["data"]["media_keys"]

        # 9. GET /status memory summary + POST /test/watch taste_reason + GET /taste taste_reason
        req_holder["req"] = _FakeReq(username="admin")
        r_status = await api.api_status()
        assert r_status["status"] == "ok"
        assert r_status["data"]["plugin_version"] == "1.3.0"
        mem = r_status["data"]["memory"]
        assert mem["topic_count"] == 1
        assert mem["archived_count"] == 1
        assert mem["pinned_count"] == 1
        assert mem["rejected_count"] == 0

        req_holder["req"] = _FakeReq(username="admin", body={"url": "https://www.bilibili.com/video/BV1taste12345"})
        r_watch = await api.api_test_watch()
        assert r_watch["status"] == "ok"
        assert r_watch["data"]["taste_reason"] == "步骤清晰又治愈，画面质感很好"
        assert r_watch["data"]["digest_version"] == 2

        req_holder["req"] = _FakeReq(username="admin", query={"days": "7"})
        r_taste = await api.api_taste()
        assert r_taste["status"] == "ok"
        assert r_taste["data"]["recent_items"][0]["taste_reason"] == "橘猫反差萌太治愈"
        assert "橘猫反差萌太治愈" in r_taste["data"]["recent_reasons"]

        assert api.unregister() == 35
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_v1_3_0_config_validation_14_new_keys_and_watchlist_ttl_zero(tmp_path: Path) -> None:
    now_holder = {"ts": 1_750_000_000.0}
    store = WatchStore(tmp_path / "cfg13.sqlite3", clock=lambda: now_holder["ts"])
    await store.initialize()
    ctx = _FakeContextV13()
    plugin = _make_plugin(store, ctx)
    req_holder: dict[str, Any] = {"req": _FakeReq(username="admin")}
    api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

    try:
        # 1. Valid save of ALL 14 new keys
        valid_patch = {
            "memory": {
                "keep_rejected_digests": True,
                "enable_embedding_search": True,
                "enable_digest_refresh": True,
                "digest_refresh_ttl_hours": 72,
                "refresh_candidate_min_age_days": 3,
                "enable_topic_digest": True,
                "topic_digest_every_n": 15,
                "enable_video_archive": True,
                "archive_after_days": 90,
                "archive_max_importance": 0.55,
            },
            "role_gate": {
                "promote_score_soft_mode": True,
            },
            "proactive": {
                "watchlist_ttl_hours": 0,
                "watchlist_nudge_lead_hours": 12,
                "watchlist_soft_demote_expired": True,
            },
        }
        req_holder["req"] = _FakeReq(username="admin", body=valid_patch)
        r_ok = await api.api_save_config()
        assert r_ok["status"] == "ok"
        saved = r_ok["data"]["config"]
        assert saved["memory"]["keep_rejected_digests"] is True
        assert saved["memory"]["archive_after_days"] == 90
        assert saved["memory"]["archive_max_importance"] == 0.55
        assert saved["role_gate"]["promote_score_soft_mode"] is True
        assert saved["proactive"]["watchlist_ttl_hours"] == 0
        assert saved["proactive"]["watchlist_nudge_lead_hours"] == 12
        assert saved["proactive"]["watchlist_soft_demote_expired"] is True

        # 2. Invalid values on new keys raise ValueError atomically without mutating plugin.config
        invalid_patches = [
            {"proactive": {"watchlist_ttl_hours": -1}},
            {"proactive": {"watchlist_nudge_lead_hours": -2}},
            {"proactive": {"watchlist_soft_demote_expired": "yes"}},
            {"role_gate": {"promote_score_soft_mode": 1}},
            {"memory": {"keep_rejected_digests": "true"}},
            {"memory": {"digest_refresh_ttl_hours": 0}},
            {"memory": {"refresh_candidate_min_age_days": -1}},
            {"memory": {"topic_digest_every_n": 0}},
            {"memory": {"archive_after_days": 0}},
            {"memory": {"archive_max_importance": -0.1}},
            {"memory": {"archive_max_importance": 2.5}},
        ]
        for bad in invalid_patches:
            req_holder["req"] = _FakeReq(username="admin", body=bad)
            with pytest.raises(ValueError):
                await api.api_save_config()

        # Verify zero mutation occurred after rejected writes
        assert plugin.config["proactive"]["watchlist_ttl_hours"] == 0
        assert plugin.config["memory"]["archive_after_days"] == 90

        # 3. POST /watchlist/add respects watchlist_ttl_hours == 0 (never expires!)
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"target": "https://www.bilibili.com/video/BV1forever01", "note": "永久保留"},
        )
        r_add = await api.api_watchlist_add()
        assert r_add["status"] == "ok"
        assert float(r_add["data"]["item"]["expires_at"]) == 0.0

        # Even 30 days later, item stays pending!
        now_holder["ts"] += 30 * 86_400
        req_holder["req"] = _FakeReq(username="admin", query={"state": "pending", "limit": "20"})
        r_wl = await api.api_watchlist()
        assert r_wl["status"] == "ok"
        assert r_wl["data"]["pending_count"] == 1
        assert r_wl["data"]["items"][0]["state"] == "pending"
    finally:
        await store.close()


def test_v1_3_0_dashboard_brand_themes_routes_and_static_parity() -> None:
    """Verify 「我会陪你刷视频」 brand, logo.png, 6 themes + visible topbar switcher, 34 routes, and all 14 new data-cfg keys."""
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # 1. Brand rename 「我会陪你刷视频」 + v1.3.0 + local logo.png
    assert "<title>我会陪你刷视频" in html
    assert '<h1 class="brand-title">我会陪你刷视频</h1>' in html
    assert 'src="./logo.png"' in html
    assert ">v1.3.0<" in html
    logo_bytes = (DASHBOARD_DIR / "logo.png").read_bytes()
    assert logo_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "views/dashboard/logo.png must be a valid PNG"

    # 2. Always-visible topbar theme switcher + all 6 private_companion themes + auto
    assert 'id="theme-switcher"' in html
    assert 'id="btn-theme-menu"' in html
    assert 'id="theme-popover"' in html
    for theme_id in ("courtyard", "dawn", "dusk", "night", "walnut", "contrast"):
        assert f'data-theme-choice="{theme_id}"' in html
        assert f'[data-theme="{theme_id}"]' in css
        assert f"{theme_id}:" in js
    assert 'data-theme-choice="auto"' in html
    assert "video-watch-theme" in js

    # 3. All 10 new routes wired cleanly without leading slash or prefix
    new_routes = (
        "history/search",
        "history/pin",
        "history/refresh-candidates",
        "history/refresh",
        "history/rejected",
        "history/restore",
        "history/archive",
        "topics",
        "topics/synthesize",
        "ui/theme",
    )
    for route in new_routes:
        assert f'"{route}"' in js, f"Missing route in app.js: {route}"
    assert "persistThemeToServer" in js

    # 4. All 14 new v1.3.0 config keys wired in index.html and valid in _conf_schema.json
    new_cfg_keys = (
        "memory.keep_rejected_digests",
        "memory.enable_embedding_search",
        "memory.enable_digest_refresh",
        "memory.digest_refresh_ttl_hours",
        "memory.refresh_candidate_min_age_days",
        "memory.enable_topic_digest",
        "memory.topic_digest_every_n",
        "memory.enable_video_archive",
        "memory.archive_after_days",
        "memory.archive_max_importance",
        "role_gate.promote_score_soft_mode",
        "proactive.watchlist_ttl_hours",
        "proactive.watchlist_nudge_lead_hours",
        "proactive.watchlist_soft_demote_expired",
    )
    for key_path in new_cfg_keys:
        assert f'data-cfg="{key_path}"' in html, f"Missing data-cfg in index.html: {key_path}"
        sec, leaf = key_path.split(".", 1)
        assert leaf in schema[sec]["items"], f"Key missing from _conf_schema.json: {key_path}"

    # 5. Zero forbidden jargon in visible HTML text
    visible_html = re.sub(r"<[^>]+>", " ", html)
    for forbidden in ("SESSDATA", "bili_jct", "DedeUserID", "Cookie", "provider_id", "UMO", "aweme_id"):
        assert forbidden not in visible_html, f"Forbidden jargon leaked into visible HTML: {forbidden}"


@pytest.mark.asyncio
async def test_v1_3_0_ui_theme_persistence_survives_opaque_iframe_reopen(tmp_path: Path) -> None:
    """Theme preference persists via SQLite backend across restarts & opaque-origin iframe reloads."""
    db_path = tmp_path / "theme_persist.sqlite3"
    store1 = WatchStore(db_path)
    await store1.initialize()
    ctx1 = _FakeContextV13()
    plugin1 = _make_plugin(store1, ctx1)
    req_holder: dict[str, Any] = {"req": _FakeReq(username="admin")}
    api1 = VideoWatchWebAPI(plugin1, request_getter=lambda: req_holder["req"])

    try:
        # Initially unset -> empty string so client falls back to auto/host
        st0 = await api1.api_status()
        assert st0["status"] == "ok"
        assert st0["data"]["ui"]["theme"] == ""

        # Reject invalid theme names without corrupting state
        req_holder["req"] = _FakeReq(username="admin", body={"theme": "invalid_neon"})
        bad = await api1.api_set_ui_theme()
        assert bad["status"] == "error"
        assert bad["data"]["code"] == "invalid_argument"

        # Save a dark theme ("walnut") -> returns ok & appears immediately in GET /status
        req_holder["req"] = _FakeReq(username="admin", body={"theme": "walnut"})
        saved = await api1.api_set_ui_theme()
        assert saved["status"] == "ok"
        assert saved["data"]["theme"] == "walnut"

        req_holder["req"] = _FakeReq(username="admin")
        st1 = await api1.api_status()
        assert st1["data"]["ui"]["theme"] == "walnut"
    finally:
        await store1.close()

    # Re-open fresh WatchStore + fresh VideoWatchWebAPI (simulating iframe reopen & plugin reload)
    store2 = WatchStore(db_path)
    await store2.initialize()
    ctx2 = _FakeContextV13()
    plugin2 = _make_plugin(store2, ctx2)
    req_holder2: dict[str, Any] = {"req": _FakeReq(username="admin")}
    api2 = VideoWatchWebAPI(plugin2, request_getter=lambda: req_holder2["req"])
    try:
        st2 = await api2.api_status()
        assert st2["status"] == "ok"
        assert st2["data"]["ui"]["theme"] == "walnut"

        # Switching back to "auto" persists cleanly too
        req_holder2["req"] = _FakeReq(username="admin", body={"theme": "auto"})
        saved2 = await api2.api_set_ui_theme()
        assert saved2["status"] == "ok"
        assert saved2["data"]["theme"] == "auto"
        req_holder2["req"] = _FakeReq(username="admin")
        st3 = await api2.api_status()
        assert st3["data"]["ui"]["theme"] == "auto"
    finally:
        await store2.close()
