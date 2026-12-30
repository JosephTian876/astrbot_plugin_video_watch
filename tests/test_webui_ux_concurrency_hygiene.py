"""Regression tests for WebUI UX, provider capability contract, async concurrency, Req #8 hygiene, and Laya hook."""

from __future__ import annotations

import asyncio
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

import main as plugin_main_mod
import video_watch.web.api as web_api_mod
from video_watch.companion.comment_interact import _needs_web_search
from video_watch.companion.reactive import ReactiveConfig, VideoWatchService, WatchResult
from video_watch.media.ad_filter import _WEAK_AD_KEYWORDS
from video_watch.media.danmaku_filter import purify_danmaku
from video_watch.media.understand import (
    infer_provider_modalities,
    provider_is_vision_recommended,
    provider_supports_video,
)
from video_watch.models import VideoDigest, VideoMedia, WatchConfig
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Single Source of Truth for Vision/Multimodal Provider Capability
# ---------------------------------------------------------------------------


def _make_provider(
    *,
    pid: str,
    model: str,
    ptype: str = "openai_chat_completion",
    modalities: Any = None,
    meta_modalities: Any = None,
    supports_vision: Any = None,
) -> Any:
    meta_obj = types.SimpleNamespace(id=pid, model=model, type=ptype)
    if meta_modalities is not None:
        meta_obj.modalities = meta_modalities
    cfg: dict[str, Any] = {"id": pid, "type": ptype, "model_config": {"model": model}}
    if modalities is not None:
        cfg["modalities"] = modalities
    if supports_vision is not None:
        cfg["supports_vision"] = supports_vision
    return types.SimpleNamespace(
        meta=lambda: meta_obj,
        model_name=model,
        provider_config=cfg,
    )


def test_web_api_and_understand_share_vision_capability_contract() -> None:
    assert not hasattr(web_api_mod, "_VISION_HINT_TOKENS")

    # Models rejected as pure-text by understand.py MUST NOT be recommended in dashboard
    for pid, model, expect_text_only in (
        ("p_kimi2", "kimi-k2", True),
        ("p_kimi2_turbo", "kimi-k2-0905-preview", True),
        ("p_ds4", "deepseek-v4", True),
        ("p_ds_chat", "deepseek-chat", True),
        ("p_glm4_plus", "glm-4-plus", True),
        ("p_glm5_plain", "glm-5", False),
    ):
        prov = _make_provider(pid=pid, model=model)
        info = web_api_mod._extract_provider_info(prov)
        assert info["recommended"] is False, f"{model} must not be recommended as vision"
        assert info["modalities"] == ["text"]
        assert provider_is_vision_recommended(prov) is False
        if expect_text_only:
            assert provider_supports_video(prov) is False

    # Even if an OpenAI-compat template attaches static ["text", "image"] to deepseek-v4,
    # provider_is_vision_recommended stays consistent with provider_supports_video (False).
    ds_templated = _make_provider(
        pid="p_ds_tpl",
        model="deepseek-v4",
        modalities=["text", "image"],
    )
    assert provider_is_vision_recommended(ds_templated) is False

    # Genuine multimodal models ARE recommended (mainstream native-video families include "video")
    for pid, model, expect_video in (
        ("p_gem", "gemini-2.5-flash", True),
        ("p_gpt4o", "gpt-4o", False),
        ("p_kimi25", "kimi-k2.5", True),
        ("p_glm5v", "glm-5v", True),
        ("p_glm45v", "glm-4.5v", True),
        ("p_qwen25vl", "Qwen/Qwen2.5-VL-72B-Instruct", True),
        ("p_qwen3vl", "qwen3-vl-plus", True),
        ("p_doubao_vis", "doubao-1-5-vision-pro-32k", True),
        ("p_doubao_seed", "doubao-seed-1-6-250615", True),
        ("p_internvl3", "OpenGVLab/InternVL3-78B", True),
    ):
        prov = _make_provider(pid=pid, model=model)
        info = web_api_mod._extract_provider_info(prov)
        assert info["recommended"] is True, f"{model} should be vision-recommended"
        assert "image" in info["modalities"]
        assert ("video" in info["modalities"]) is expect_video

    # Host meta().modalities and explicit supports_vision flags are honored
    meta_vision = _make_provider(
        pid="p_custom_vis",
        model="my-internal-model",
        meta_modalities=["text", "image"],
    )
    assert infer_provider_modalities(meta_vision) == ["text", "image"]
    assert provider_is_vision_recommended(meta_vision) is True

    explicit_off = _make_provider(
        pid="p_off",
        model="gpt-4o",
        supports_vision=False,
    )
    assert infer_provider_modalities(explicit_off) == ["text"]
    assert provider_is_vision_recommended(explicit_off) is False


# ---------------------------------------------------------------------------
# 2. Backend Concurrency: Config Lock + Async save_config + Async Pillow/Disk I/O
# ---------------------------------------------------------------------------


class _ThreadedSaveDict(dict):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.save_threads: list[int] = []

    def save_config(self) -> None:
        self.save_threads.append(threading.get_ident())


@pytest.mark.asyncio
async def test_apply_config_patch_serializes_concurrent_writes_and_offloads_save_config() -> None:
    loop_tid = threading.get_ident()
    in_reload = 0
    max_concurrent_reloads = 0
    order: list[int] = []

    cfg = _ThreadedSaveDict({"extract": {"max_video_bytes_mb": 25}})

    async def _slow_reload() -> None:
        nonlocal in_reload, max_concurrent_reloads
        in_reload += 1
        max_concurrent_reloads = max(max_concurrent_reloads, in_reload)
        order.append(cfg["extract"]["max_video_bytes_mb"])
        await asyncio.sleep(0.03)
        in_reload -= 1

    plugin = types.SimpleNamespace(
        config=cfg,
        context=None,
        apply_config_update=_slow_reload,
    )
    api = VideoWatchWebAPI(plugin)

    res1, res2 = await asyncio.gather(
        api._apply_config_patch({"extract": {"max_video_bytes_mb": 40}}),
        api._apply_config_patch({"extract": {"max_video_bytes_mb": 55}}),
    )
    assert max_concurrent_reloads == 1, "_apply_config_patch must serialize reloads via asyncio.Lock"
    assert sorted(order) == [40, 55]
    assert len(cfg.save_threads) == 2
    assert all(tid != loop_tid for tid in cfg.save_threads), "save_config() must run via asyncio.to_thread"
    assert res1["extract"]["max_video_bytes_mb"] in (40, 55)
    assert res2["extract"]["max_video_bytes_mb"] in (40, 55)


@pytest.mark.asyncio
async def test_reactive_thumb_cache_and_main_tool_offload_disk_io_to_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_tid = threading.get_ident()
    save_tids: list[int] = []
    get_tids: list[int] = []

    store = WatchStore(tmp_path / "reactive_async.sqlite3")
    await store.initialize()
    try:
        svc = VideoWatchService(
            context=None,
            http_transport=None,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=None,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "work")),
            reactive_config=ReactiveConfig(enable=True, max_chat_keyframes=2),
            thumb_cache_dir=tmp_path / "thumbs",
        )

        # Create a small real JPEG via Pillow to test save_images offloading
        from PIL import Image

        src_img = tmp_path / "note_1.jpg"
        Image.new("RGB", (64, 64), color=(120, 160, 180)).save(src_img, format="JPEG")

        orig_save = svc.thumb_cache.save_images
        orig_get = svc.thumb_cache.get_for_key

        def _wrapped_save(*args: Any, **kwargs: Any) -> list[Path]:
            save_tids.append(threading.get_ident())
            return orig_save(*args, **kwargs)

        def _wrapped_get(*args: Any, **kwargs: Any) -> list[Path]:
            get_tids.append(threading.get_ident())
            return orig_get(*args, **kwargs)

        svc.thumb_cache.save_images = _wrapped_save  # type: ignore[method-assign]
        svc.thumb_cache.get_for_key = _wrapped_get  # type: ignore[method-assign]

        media = VideoMedia(
            platform="bilibili",
            media_id="BV1GJ411x7h7",
            media_type="note",
            title="测试图文",
        )
        saved = await svc._cache_media_thumbs(
            media,
            video_path=None,
            note_image_paths=[src_img],
            workdir=tmp_path / "wd",
        )
        assert len(saved) == 1 and saved[0].is_file()
        assert save_tids and all(tid != loop_tid for tid in save_tids)

        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1GJ411x7h7",
            media_key="bilibili:BV1GJ411x7h7",
            title_or_desc="测试图文",
            summary="测试总结",
        )
        await store.save_digest(digest)
        cached_res = await svc.watch_media(media, collect_thumbs=True)
        assert cached_res.from_cache is True and len(cached_res.thumb_paths) == 1
        assert get_tids and all(tid != loop_tid for tid in get_tids)

        # Verify main._build_watch_tool_result offloads thumb.read_bytes() via asyncio.to_thread
        # Provide minimal mcp.types stubs so this test stays deterministic when optional `mcp` is absent.
        class _StubTextContent:
            def __init__(self, *, type: str, text: str) -> None:
                self.type = type
                self.text = text

        class _StubImageContent:
            def __init__(self, *, type: str, data: str, mimeType: str) -> None:
                self.type = type
                self.data = data
                self.mimeType = mimeType

        class _StubCallToolResult:
            def __init__(self, *, content: list[Any]) -> None:
                self.content = content

        mcp_types_mod = types.ModuleType("mcp.types")
        mcp_types_mod.CallToolResult = _StubCallToolResult  # type: ignore[attr-defined]
        mcp_types_mod.ImageContent = _StubImageContent  # type: ignore[attr-defined]
        mcp_types_mod.TextContent = _StubTextContent  # type: ignore[attr-defined]
        mcp_pkg = types.ModuleType("mcp")
        mcp_pkg.__path__ = []  # type: ignore[attr-defined]
        mcp_pkg.types = mcp_types_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
        monkeypatch.setitem(sys.modules, "mcp.types", mcp_types_mod)

        read_tids: list[int] = []
        thumb_path = saved[0]

        class _TrackedPath:
            def read_bytes(self) -> bytes:
                read_tids.append(threading.get_ident())
                return thumb_path.read_bytes()

        plugin = object.__new__(plugin_main_mod.VideoWatchPlugin)
        plugin.reactive_config = ReactiveConfig(inject_keyframes_to_chat=True, max_chat_keyframes=2)
        plugin._chat_supports_images = lambda _ev: True  # type: ignore[method-assign]
        tool_out = await plugin._build_watch_tool_result(
            None,  # type: ignore[arg-type]
            WatchResult(digest=digest, thumb_paths=[_TrackedPath()], from_cache=True),  # type: ignore[list-item]
        )
        assert isinstance(tool_out, _StubCallToolResult)
        assert len(tool_out.content) == 2
        assert tool_out.content[0].type == "text"
        assert tool_out.content[1].type == "image"
        assert read_tids and all(tid != loop_tid for tid in read_tids)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 3. Req #8 Wordlist Hygiene (Comment Search, Danmaku Fan Signals, Ad Weak Words)
# ---------------------------------------------------------------------------


def test_comment_web_search_rejects_rhetorical_questions_and_keeps_factual_lookups() -> None:
    # Social / rhetorical questions with '?' MUST NOT fire Bing RSS
    for social_q in (
        "这也太离谱了吧？",
        "早安呀小晴，今天心情怎么样？",
        "你也喜欢这首歌吗？",
        "你今天晚饭吃了吗？",
        "@小晴 怎么可以这么可爱呀？",
        "哈哈哈哈真的假的啊？",
    ):
        assert _needs_web_search(social_q) is False, f"Should NOT trigger web search: {social_q}"

    # Genuine factual/lookup questions still trigger
    for factual_q in (
        "@小晴 这个视频里说的阿米诺斯是什么梗",
        "请问这台显卡最新价格和参数多少？",
        "这个结局是不是对应原作第二章的伏笔？",
        "这个梗是什么来历？",
        "求问这首BGM曲名是什么？",
    ):
        assert _needs_web_search(factual_q) is True, f"Should trigger web search: {factual_q}"


def test_danmaku_filter_preserves_fan_rewatch_and_appreciation_at_high_volume() -> None:
    items: list[tuple[float, str]] = []
    # Exceed 200 items so high-volume chatter filtering activates
    for i in range(180):
        items.append((float(i % 150), ("打卡", "签到", "前排", "666")[i % 4]))
    for i in range(15):
        items.append((40.0 + i * 0.4, "回来重温"))
    for i in range(12):
        items.append((44.0 + i * 0.4, "二刷"))
    for i in range(10):
        items.append((100.0 + i * 0.4, "完结撒花"))

    assert len(items) > 200
    out = purify_danmaku(items, max_chars=500)
    assert "回来重温×15" in out
    assert "二刷×12" in out
    assert "完结撒花×10" in out
    for noise in ("打卡", "签到", "前排", "666"):
        assert noise not in out


def test_ad_filter_trimmed_noisy_everyday_weak_keywords() -> None:
    for noisy in ("评论区", "置顶", "扫码", "免费领"):
        assert noisy not in _WEAK_AD_KEYWORDS


# ---------------------------------------------------------------------------
# 4. Cross-Plugin Laya Control Center Hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_laya_gate_status_snapshot_and_update_settings() -> None:
    cfg = _ThreadedSaveDict(
        {
            "decision": {
                "provider_id": "",
                "enabled_scenes": ["role_gate", "candidate_triage"],
            },
            "role_gate": {
                "gate_mode": "auto",
                "allow_silent_browse": True,
                "browse_only_when_shareable": False,
            },
        }
    )
    reload_calls = [0]

    async def _reload() -> None:
        reload_calls[0] += 1

    plugin = object.__new__(plugin_main_mod.VideoWatchPlugin)
    plugin.config = cfg
    plugin.context = None
    plugin.decision_client = None
    plugin.apply_config_update = _reload  # type: ignore[method-assign]
    plugin.web_api = VideoWatchWebAPI(plugin)

    snap0 = plugin.laya_gate_status_snapshot()
    assert snap0["detected"] is True
    assert snap0["plugin_id"] == "astrbot_plugin_video_watch"
    assert snap0["decision_provider_id"] == ""
    assert snap0["decision_enabled"] is False
    assert snap0["decision_enabled_scenes"] == ["role_gate", "candidate_triage"]
    assert snap0["role_gate_mode"] == "auto"
    assert snap0["config_path"] == "decision.provider_id"
    assert snap0["deep_link"] == "?config_path=decision.provider_id"

    snap1 = await plugin.update_laya_gate_settings(
        {
            "decision_provider_id": "tokenrhythm_jev",
            "decision_enabled_scenes": ["role_gate", "comment_gate", "invalid_scene"],
            "role_gate_mode": "llm",
            "allow_silent_browse": False,
            "browse_only_when_shareable": True,
        }
    )
    assert snap1["decision_provider_id"] == "tokenrhythm_jev"
    assert snap1["decision_enabled"] is True
    assert snap1["decision_enabled_scenes"] == ["role_gate", "comment_gate"]
    assert snap1["role_gate_mode"] == "llm"
    assert snap1["allow_silent_browse"] is False
    assert snap1["browse_only_when_shareable"] is True
    assert reload_calls[0] == 1
    assert len(cfg.save_threads) == 1


# ---------------------------------------------------------------------------
# 5. Frontend UX & WCAG AA Contrast Contract Guards
# ---------------------------------------------------------------------------


def _hex_contrast(fg_hex: str, bg_hex: str) -> float:
    def _lum(h: str) -> float:
        h = h.lstrip("#")
        r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

        def _lin(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)

    l1, l2 = _lum(fg_hex), _lum(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_dashboard_css_wcag_aa_contrast_and_mobile_popover() -> None:
    css = (PLUGIN_ROOT / "views" / "dashboard" / "styles.css").read_text(encoding="utf-8")

    # No courtyard green shadow leak in .btn-primary
    assert "rgba(70, 117, 76, 0.18)" not in css

    # Extract per-theme blocks and verify WCAG AA >= 4.5:1 on solid warn/bili/dy tokens
    theme_blocks = {
        "courtyard": re.search(r':root,\s*:root\[data-theme="courtyard"\][^{]*\{([^}]+)\}', css),
        "night": re.search(r':root\[data-theme="dark"\],[^{]*\{([^}]+)\}', css),
        "walnut": re.search(r':root\[data-theme="walnut"\][^{]*\{([^}]+)\}', css),
        "contrast": re.search(r':root\[data-theme="contrast"\][^{]*\{([^}]+)\}', css),
    }
    for name, match in theme_blocks.items():
        assert match is not None, f"Missing theme block for {name}"
        body = match.group(1)
        vars_map = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\b", body))
        for bg_key, fg_key in (
            ("--warn", "--on-warn"),
            ("--bili-primary", "--on-bili"),
            ("--dy-primary", "--on-dy"),
        ):
            assert bg_key in vars_map and fg_key in vars_map, f"{name} missing {bg_key}/{fg_key}"
            ratio = _hex_contrast(vars_map[fg_key], vars_map[bg_key])
            assert ratio >= 4.5, f"{name} {fg_key}({vars_map[fg_key]}) on {bg_key}({vars_map[bg_key]}) = {ratio:.2f} < 4.5"

    # Mobile <=760px popover uses viewport-bounded fixed positioning instead of overflowing left:0
    mobile_block = css[css.rfind("@media (max-width: 760px)") :]
    assert "position: fixed;" in mobile_block
    assert "left: 12px;" in mobile_block
    assert "right: 12px;" in mobile_block

    # WCAG AA >= 4.5:1 for Bilibili level badge (--bili-sky-ink on --bili-sky-soft) in light themes
    courtyard_vars = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\b", theme_blocks["courtyard"].group(1)))
    assert _hex_contrast(courtyard_vars["--bili-sky-ink"], courtyard_vars["--bili-sky-soft"]) >= 4.5
    assert re.search(r"\.level-badge\s*\{[^}]*color:\s*var\(--bili-sky-ink\)", css)
    assert re.search(r"\.level-badge\s*\{[^}]*border-radius:\s*var\(--r-xs\)", css)

    # History detail modal overrides .modal-dialog max-width: 430px & keeps full-bleed non-shrinking cover
    detail_dialog = re.search(r"\.detail-modal-dialog\s*\{([^}]+)\}", css)
    assert detail_dialog is not None and "max-width: 680px;" in detail_dialog.group(1)
    detail_cover = re.search(r"\.detail-cover-wrap\s*\{([^}]+)\}", css)
    assert detail_cover is not None
    assert "flex-shrink: 0;" in detail_cover.group(1)
    assert "aspect-ratio:" not in detail_cover.group(1)

    # Mobile overflow & squish fixes
    assert re.search(r"\.settings-banner-actions\s*\{[^}]*max-width:\s*100%", css)
    assert re.search(r"#llm-slots-active-pill\s*\{[^}]*overflow-wrap:\s*anywhere", css)
    assert re.search(r"\.wizard-footer\s*\{[^}]*flex-wrap:\s*wrap", css)
    assert ".wizard-footer-btns" in mobile_block
    assert ".qr-mode-tabs" in mobile_block
    assert ".platform-header" in mobile_block
    assert ".usage-toolbar-head" in mobile_block

    # Concentric theme tokens (no hardcoded px radii on key themed chrome)
    for selector, expected_var in (
        (r"\.theme-swatch", "var(--r-xs)"),
        (r"\.tab-index", "var(--r-xs)"),
        (r"\.section-index", "var(--r-xs)"),
        (r"\.platform-logo", "var(--r-sm)"),
        (r"\.info-icon", "var(--r-sm)"),
        (r"\.icon-close-btn", "var(--r-xs)"),
    ):
        m = re.search(selector + r"\s*\{([^}]+)\}", css)
        assert m is not None and f"border-radius: {expected_var};" in m.group(1), f"{selector} must use {expected_var}"

    # Smooth reduced-motion-safe entrance animations for modals & theme popover
    assert "@keyframes popover-in" in css
    assert "@keyframes modal-backdrop-in" in css
    assert "@keyframes modal-dialog-in" in css
    assert ".theme-popover:not([hidden])" in css
    assert ".modal-backdrop:not([hidden]) .modal-dialog" in css


def test_dashboard_js_has_diff_save_beforeunload_and_history_seq_guard() -> None:
    js = (PLUGIN_ROOT / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert "function collectChangedSettingsPatch(" in js
    assert "function applyQuickConfigResponse(" in js
    assert 'window.addEventListener("beforeunload"' in js
    assert "let historyRequestSeq = 0;" in js
    assert "if (reqSeq !== historyRequestSeq) return;" in js
