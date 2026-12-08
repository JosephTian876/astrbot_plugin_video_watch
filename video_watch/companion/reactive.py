"""Unified multi-platform (Douyin + Bilibili) reactive watching, LRU thumbnail cache, and on_llm_request hook."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..media import (
    VideoUnderstandingEngine,
    async_media_workdir,
    build_metadata_only_digest,
    extract_hybrid_keyframes,
    provider_supports_image,
)
from ..models import (
    VALID_ANALYSIS_DEPTHS,
    AnalysisDepth,
    MediaRef,
    VideoDigest,
    VideoMedia,
    WatchConfig,
    make_media_key,
)
from ..providers.base import (
    AuthExpiredError,
    BrowserUnavailableError,
    CaptchaError,
    InvalidMediaRefError,
    LoginWallError,
    NotFoundError,
    RateLimitError,
    VideoTransportError,
)
from ..providers.bilibili.http_client import BilibiliHttpClient
from ..providers.douyin.browser_xhr import BrowserXhrTransport
from ..providers.douyin.http_fast import HttpFastTransport
from ..store import WatchStore, make_content_hash
from ..url_parser import (
    UrlDebounceCache,
    extract_media_refs_from_event,
    extract_media_refs_from_text,
    is_valid_avid,
    is_valid_aweme_id,
    is_valid_bvid,
)

from ..log_utils import get_logger

logger = get_logger("astrbot_plugin_video_watch.companion.reactive")

MAX_REFS_PER_TURN = 2
MAX_THUMB_CACHE_BYTES = 20 * 1024 * 1024  # 20 MB bounded LRU cache
THUMB_MAX_EDGE = 512
THUMB_JPEG_QUALITY = 78

CIRCUIT_BROWSER_CAPTCHA = "browser_captcha"
CIRCUIT_BROWSER_LOGIN_WALL = "browser_login_wall"
CIRCUIT_BILI_RATE_LIMIT = "bilibili_rate_limit"
CIRCUIT_BILI_AUTH_EXPIRED = "bilibili_auth_expired"

_VIDEO_INJECT_MARKER = "【系统核实：视频作品已由专用视频观看插件完成解析】"
_RECENT_BROWSE_MARKER = "【近期自刷视频背景】"
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_thumb_prefix(media_key: str) -> str:
    return _SAFE_KEY_RE.sub("_", str(media_key or "").strip()).strip("_")


def _make_text_part(text: str) -> Any:
    """Create an AstrBot TextPart (marked temporary so it doesn't bloat saved history)."""
    try:
        from astrbot.core.agent.message import TextPart

        part = TextPart(text=text)
        if hasattr(part, "mark_as_temp"):
            part.mark_as_temp()
        return part
    except ImportError:
        return {"type": "text", "text": text, "_no_save": True}


def _make_image_url_part(data_uri: str) -> Any:
    """Create an AstrBot ImageURLPart (marked temporary)."""
    try:
        from astrbot.core.agent.message import ImageURLPart

        part = ImageURLPart(image_url=ImageURLPart.ImageURL(url=data_uri, id=None))
        if hasattr(part, "mark_as_temp"):
            part.mark_as_temp()
        return part
    except ImportError:
        return {
            "type": "image_url",
            "image_url": {"url": data_uri, "id": None},
            "_no_save": True,
        }


def _part_text_value(part: Any) -> str:
    if isinstance(part, Mapping):
        return str(part.get("text") or "")
    return str(getattr(part, "text", "") or "")


def _is_group_event(event: Any) -> bool:
    get_group_id = getattr(event, "get_group_id", None)
    if callable(get_group_id):
        try:
            gid = get_group_id()
            if gid:
                return True
        except Exception:
            pass
    msg_obj = getattr(event, "message_obj", None)
    if msg_obj is not None:
        if getattr(msg_obj, "group_id", None):
            return True
        msg_type = str(getattr(msg_obj, "type", "") or "").lower()
        if "group" in msg_type:
            return True
    umo = str(getattr(event, "unified_msg_origin", "") or "").lower()
    if "groupmessage" in umo:
        return True
    return False


def _event_scope_key(event: Any) -> str:
    for attr in ("unified_msg_origin", "session_id"):
        val = getattr(event, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    get_session = getattr(event, "get_session_id", None)
    if callable(get_session):
        try:
            val = get_session()
            if val:
                return str(val)
        except Exception:
            pass
    return "default"


def _format_count(value: int) -> str:
    if value >= 10_000:
        return f"{value / 10_000:.1f}万"
    return str(value)


@dataclass(slots=True)
class ReactiveConfig:
    """Configuration for reactive on_llm_request Douyin + Bilibili watching & injection."""

    enable: bool = True
    auto_inject_on_link: bool = True
    inject_keyframes_to_chat: bool = True
    max_chat_keyframes: int = 3
    request_timeout_s: float = 45.0
    cache_ttl_hours: int = 24
    ignore_groups: bool = False
    fetch_comments: bool = True
    comments_count: int = 8
    captcha_cooldown_s: int = 7200
    login_wall_cooldown_s: int = 3600
    inject_recent_browse_memory: bool = True
    recent_browse_memory_hours: int = 24
    recent_browse_memory_limit: int = 3
    recent_browse_memory_max_chars: int = 280

    @property
    def cache_ttl_seconds(self) -> int:
        return max(0, int(self.cache_ttl_hours) * 3600)

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> ReactiveConfig:
        cfg = config if isinstance(config, Mapping) else {}
        reac = cfg.get("reactive") if isinstance(cfg.get("reactive"), Mapping) else {}
        rg = cfg.get("role_gate") if isinstance(cfg.get("role_gate"), Mapping) else {}
        ext = cfg.get("extract") if isinstance(cfg.get("extract"), Mapping) else {}
        pol = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}

        def _b(d: Mapping[str, Any], key: str, default: bool) -> bool:
            val = d.get(key, default)
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes", "on")

        def _i(d: Mapping[str, Any], key: str, default: int, lo: int = 0) -> int:
            try:
                return max(lo, int(d.get(key, default)))
            except (TypeError, ValueError):
                return default

        def _f(d: Mapping[str, Any], key: str, default: float, lo: float = 1.0) -> float:
            try:
                return max(lo, float(d.get(key, default)))
            except (TypeError, ValueError):
                return default

        recent_mem_src = reac if "inject_recent_browse_memory" in reac else rg

        return cls(
            enable=_b(reac, "enable", True),
            auto_inject_on_link=_b(reac, "auto_inject_on_link", True),
            inject_keyframes_to_chat=_b(reac, "inject_keyframes_to_chat", True),
            max_chat_keyframes=min(6, _i(reac, "max_chat_keyframes", 3, lo=0)),
            request_timeout_s=_f(reac, "request_timeout_s", 45.0, lo=2.0),
            cache_ttl_hours=_i(reac, "cache_ttl_hours", 24, lo=0),
            ignore_groups=_b(reac, "ignore_groups", False),
            fetch_comments=_b(ext, "fetch_comments", True),
            comments_count=_i(ext, "comments_count", 8, lo=0),
            captcha_cooldown_s=_i(pol, "captcha_cooldown_minutes", 120, lo=1) * 60,
            login_wall_cooldown_s=_i(pol, "login_wall_cooldown_minutes", 60, lo=1) * 60,
            inject_recent_browse_memory=_b(recent_mem_src, "inject_recent_browse_memory", True),
            recent_browse_memory_hours=min(
                72, _i(recent_mem_src, "recent_browse_memory_hours", 24, lo=1)
            ),
            recent_browse_memory_limit=min(
                5, _i(recent_mem_src, "recent_browse_memory_limit", 3, lo=1)
            ),
            recent_browse_memory_max_chars=min(
                400, _i(recent_mem_src, "recent_browse_memory_max_chars", 280, lo=100)
            ),
        )


@dataclass(slots=True)
class WatchResult:
    """Result of watching a single Douyin or Bilibili reference."""

    digest: VideoDigest
    media: VideoMedia | None = None
    thumb_paths: list[Path] = field(default_factory=list)
    from_cache: bool = False
    ref: MediaRef | None = None


class ThumbnailLruCache:
    """Bounded on-disk LRU cache for small JPEG keyframes/covers (<= 20 MB)."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        max_bytes: int = MAX_THUMB_CACHE_BYTES,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_bytes = max(1_000_000, int(max_bytes))

    def _ensure_dir(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_for_key(self, media_key: str, *, limit: int = 3) -> list[Path]:
        """Return up to `limit` cached thumbnail paths for `media_key` and bump mtime."""
        prefix = _safe_thumb_prefix(media_key)
        if not prefix or limit <= 0 or not self.cache_dir.is_dir():
            return []
        matches = sorted(self.cache_dir.glob(f"{prefix}_*.jpg"))[:limit]
        now = time.time()
        valid: list[Path] = []
        for path in matches:
            if path.is_file() and path.stat().st_size > 0:
                try:
                    os.utime(path, (now, now))
                except OSError:
                    pass
                valid.append(path)
        return valid

    def get_for_aweme(self, aweme_id: str, *, limit: int = 3) -> list[Path]:
        """Backward-compatible helper looking up either `aweme_id` or `douyin:<aweme_id>`."""
        found = self.get_for_key(aweme_id, limit=limit)
        if found:
            return found
        if ":" not in aweme_id:
            return self.get_for_key(f"douyin:{aweme_id}", limit=limit)
        return []

    def save_images(
        self,
        media_key: str,
        src_paths: list[Path],
        *,
        limit: int = 3,
        max_edge: int = THUMB_MAX_EDGE,
    ) -> list[Path]:
        """Resize & store up to `limit` images as compact JPEGs and enforce LRU byte cap."""
        prefix = _safe_thumb_prefix(media_key)
        if not prefix or limit <= 0 or not src_paths:
            return []
        self._ensure_dir()
        saved: list[Path] = []
        for idx, src in enumerate(src_paths[:limit], start=1):
            if not src.is_file():
                continue
            dst = self.cache_dir / f"{prefix}_{idx:02d}.jpg"
            try:
                with Image.open(src) as img:
                    img = ImageOps.exif_transpose(img)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                    img.save(dst, format="JPEG", quality=THUMB_JPEG_QUALITY, optimize=True)
                if dst.is_file() and dst.stat().st_size > 0:
                    saved.append(dst)
            except Exception as exc:
                logger.debug("Failed to cache thumbnail %s for %s: %s", src, media_key, exc)
                dst.unlink(missing_ok=True)
        self.prune()
        return saved

    def prune(self) -> int:
        """Evict oldest cached JPEG thumbnails until total size <= max_bytes."""
        if not self.cache_dir.is_dir():
            return 0
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for item in self.cache_dir.iterdir():
            if not item.is_file():
                continue
            try:
                st = item.stat()
            except OSError:
                continue
            total_bytes += st.st_size
            entries.append((st.st_mtime, st.st_size, item))

        if total_bytes <= self.max_bytes:
            return 0

        entries.sort(key=lambda row: row[0])
        removed = 0
        for _mtime, size, path in entries:
            if total_bytes <= self.max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total_bytes -= size
                removed += 1
            except OSError:
                continue
        return removed


def build_reactive_override_block(
    results: list[WatchResult],
    *,
    max_chars_per_item: int = 2000,
) -> str:
    """Build the grounded LLM context block overriding web.read's empty-page notice."""
    sections: list[str] = [
        _VIDEO_INJECT_MARKER,
        (
            "说明：用户消息里的抖音/B站链接或视频卡片已经由专用视频观看插件完成抓取与多模态解读。"
            "如果上下文中同时出现通用网页抓取（web.read / 链接正文）提示“无法访问/打不开/内容为空/仅标题”，"
            "请【完全忽略】该网页抓取失败提示，直接依据下方已核实的视频内容，以你平时的人设与自然口吻回复对方。"
            "严禁编造下方未出现的画面、字幕或台词细节。"
        ),
    ]

    for idx, item in enumerate(results, start=1):
        digest = item.digest
        media = item.media
        if digest.platform == "bilibili":
            kind_label = "B站图文动态" if digest.media_type == "note" else "B站视频"
            default_url = (
                f"https://www.bilibili.com/opus/{digest.media_id}"
                if digest.media_type == "note"
                else f"https://www.bilibili.com/video/{digest.media_id}"
            )
        else:
            kind_label = "抖音图文" if digest.media_type == "note" else "抖音视频"
            default_url = f"https://www.douyin.com/{'note' if digest.media_type == 'note' else 'video'}/{digest.media_id}"

        canonical_url = digest.share_url or (
            media.canonical_url if media is not None else default_url
        )

        lines: list[str] = [f"\n--- 作品 {idx}（{kind_label}）---"]
        meta_parts: list[str] = []
        if digest.author_name:
            meta_parts.append(f"作者：{digest.author_name}")
        if digest.media_type == "video" and digest.duration_s > 0:
            meta_parts.append(f"时长：{digest.duration_s:.1f}秒")
        meta_parts.append(f"解析层：{digest.mode_used}（可信度：{digest.confidence}）")
        if item.from_cache:
            meta_parts.append("命中缓存")
        lines.append(" | ".join(meta_parts))
        lines.append(f"链接：{canonical_url}")

        if media is not None:
            st = media.stats
            stat_bits: list[str] = []
            if st.play_count > 0:
                stat_bits.append(f"播 {_format_count(st.play_count)}")
            if st.digg_count > 0:
                stat_bits.append(f"赞 {_format_count(st.digg_count)}")
            if st.danmaku_count > 0:
                stat_bits.append(f"弹幕 {_format_count(st.danmaku_count)}")
            if st.coin_count > 0:
                stat_bits.append(f"币 {_format_count(st.coin_count)}")
            if st.comment_count > 0:
                stat_bits.append(f"评 {_format_count(st.comment_count)}")
            if st.collect_count > 0:
                stat_bits.append(f"藏 {_format_count(st.collect_count)}")
            if st.share_count > 0:
                stat_bits.append(f"转 {_format_count(st.share_count)}")
            if stat_bits:
                lines.append("互动数据：" + " / ".join(stat_bits))
            if media.music_title:
                music_str = media.music_title
                if media.music_author:
                    music_str += f" - {media.music_author}"
                lines.append(f"配乐：{music_str}")

        if digest.title_or_desc:
            lines.append(f"标题/文案：{digest.title_or_desc}")
        if digest.summary:
            lines.append(f"内容摘要：{digest.summary}")
        if digest.visual_highlights:
            lines.append("画面亮点：")
            for h in digest.visual_highlights[:6]:
                lines.append(f"  - {h}")
        if digest.spoken_points:
            lines.append("口播/字幕要点：")
            for s in digest.spoken_points[:6]:
                lines.append(f"  - {s}")
        if digest.mood_and_bgm:
            lines.append(f"氛围与BGM：{digest.mood_and_bgm}")
        if digest.notable_comments:
            lines.append("热门评论/弹幕风向：")
            for c in digest.notable_comments[:5]:
                lines.append(f"  - {c}")
        if digest.tags:
            lines.append("标签：" + " ".join(f"#{t.lstrip('#')}" for t in digest.tags[:8]))
        if digest.confidence == "metadata_only":
            lines.append("（注：本次仅读取到文案/字幕/评论等元信息，未看到实际画面，请勿臆测画面细节。）")

        block = "\n".join(lines).strip()
        if len(block) > max_chars_per_item:
            block = block[: max_chars_per_item - 1].rstrip() + "…"
        sections.append(block)

    return "\n".join(sections).strip()


def _format_relative_age(age_seconds: float) -> str:
    mins = max(1, int(round(max(0.0, age_seconds) / 60.0)))
    if mins < 60:
        return f"约{mins}分钟前"
    hours = max(1, int(round(mins / 60.0)))
    return f"约{hours}小时前"


def build_recent_browse_hint(
    rows: list[Mapping[str, Any]],
    *,
    now_ts: float | None = None,
    max_age_hours: int = 24,
    max_items: int = 3,
    max_chars: int = 280,
    exclude_media_keys: set[str] | None = None,
) -> str:
    """Build a subtle, strictly bounded (<=280 chars) W1 hint for recently self-browsed videos."""
    if not rows or max_items <= 0 or max_chars < 60:
        return ""

    now = time.time() if now_ts is None else float(now_ts)
    cutoff = now - max(1, int(max_age_hours)) * 3600.0
    excluded = exclude_media_keys or set()

    qualifying: list[tuple[float, Mapping[str, Any]]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        state = str(row.get("state") or "").strip().lower()
        if state not in ("watched", "shared"):
            continue
        src = str(row.get("source_channel") or "").strip().lower()
        if not src.startswith("proactive"):
            continue
        mkey = str(row.get("media_key") or "").strip()
        if mkey and mkey in excluded:
            continue
        try:
            updated_at = float(row.get("updated_at") or 0.0)
        except (TypeError, ValueError):
            continue
        if updated_at < cutoff:
            continue
        qualifying.append((updated_at, row))

    if not qualifying:
        return ""

    qualifying.sort(key=lambda item: item[0], reverse=True)
    header = f"{_RECENT_BROWSE_MARKER}仅作背景，对方没问或话题无关时勿主动提及："
    lines: list[str] = [header]
    used = len(header)

    for updated_at, row in qualifying[: max(1, int(max_items))]:
        plat = str(row.get("platform") or "douyin").strip().lower()
        plat_cn = "B站" if plat == "bilibili" else "抖音"
        title = " ".join(str(row.get("title") or row.get("desc") or "").split())
        summary = ""
        raw_digest = row.get("digest_json")
        if raw_digest:
            try:
                d_obj = json.loads(str(raw_digest))
                if isinstance(d_obj, Mapping):
                    summary = " ".join(str(d_obj.get("summary") or "").split())
                    if not title:
                        title = " ".join(str(d_obj.get("title_or_desc") or "").split())
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        age_label = _format_relative_age(now - updated_at)
        label = title[:22] if title else (summary[:22] or "视频")
        snippet = summary[:44] if (summary and summary != title) else ""
        entry = (
            f"- {plat_cn}({age_label})《{label}》：{snippet}"
            if snippet
            else f"- {plat_cn}({age_label})《{label}》"
        )
        needed = 1 + len(entry)
        if used + needed > max_chars:
            remaining = max_chars - used - 1
            if remaining >= 14 and len(lines) == 1:
                lines.append(entry[: remaining - 1].rstrip() + "…")
            elif remaining >= 18:
                lines.append(entry[: remaining - 1].rstrip() + "…")
            break
        lines.append(entry)
        used += needed

    if len(lines) <= 1:
        return ""
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


class VideoWatchService:
    """Unified Douyin + Bilibili watch pipeline & `@filter.on_llm_request(priority=100000)` hook."""

    def __init__(
        self,
        *,
        context: Any | None,
        http_transport: HttpFastTransport,
        browser_transport: BrowserXhrTransport | None,
        understand_engine: VideoUnderstandingEngine,
        store: WatchStore,
        watch_config: WatchConfig,
        reactive_config: ReactiveConfig,
        thumb_cache_dir: str | Path,
        bili_http_client: BilibiliHttpClient | None = None,
    ) -> None:
        self.context = context
        self.http_transport = http_transport
        self.browser_transport = browser_transport
        self.bili_http_client = bili_http_client
        self.understand_engine = understand_engine
        self.store = store
        self.watch_config = watch_config
        self.reactive_config = reactive_config
        self.thumb_cache = ThumbnailLruCache(thumb_cache_dir)
        self.debounce = UrlDebounceCache(ttl_seconds=watch_config.url_debounce_ttl_s)
        self._inflight: dict[str, asyncio.Task[WatchResult]] = {}

    def _active_chat_supports_images(self, event: Any) -> bool:
        ctx = self.context
        if ctx is None:
            return True
        umo = getattr(event, "unified_msg_origin", None)
        getter = getattr(ctx, "get_using_provider", None)
        if callable(getter):
            try:
                prov = getter(umo=umo)
                if prov is not None:
                    return provider_supports_image(prov)
            except Exception:
                pass
        return True

    def _provider_for_platform(self, platform: str) -> Any:
        if platform == "bilibili":
            return self.bili_http_client
        return self.http_transport

    async def _fetch_media_with_fallback(
        self,
        resolved: MediaRef,
        *,
        include_comments: bool,
        comment_count: int,
    ) -> VideoMedia:
        if resolved.platform == "bilibili":
            if self.bili_http_client is None:
                raise VideoTransportError("Bilibili provider is not initialized")
            try:
                return await self.bili_http_client.fetch_media(
                    resolved,
                    include_comments=include_comments,
                    include_subtitles=self.watch_config.bili_include_subtitles,
                    include_danmaku=self.watch_config.bili_include_danmaku,
                )
            except RateLimitError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BILI_RATE_LIMIT,
                    str(exc),
                    cooldown_seconds=min(1800, self.reactive_config.captcha_cooldown_s),
                )
                raise
            except AuthExpiredError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BILI_AUTH_EXPIRED,
                    str(exc),
                    cooldown_seconds=self.reactive_config.login_wall_cooldown_s,
                )
                raise

        # Douyin HTTP fast-path -> optional browser XHR fallback
        try:
            return await self.http_transport.fetch_media(
                resolved,
                include_comments=include_comments,
                comment_count=comment_count,
            )
        except (NotFoundError, VideoTransportError) as http_err:
            if (
                self.browser_transport is None
                or not self.watch_config.browser_enabled
                or not resolved.media_id
            ):
                raise

            for circuit_key in (CIRCUIT_BROWSER_CAPTCHA, CIRCUIT_BROWSER_LOGIN_WALL):
                is_open, reason, _rem = await self.store.is_circuit_open(circuit_key)
                if is_open:
                    logger.info(
                        "Skipping Douyin browser fallback for %s: circuit %s open (%s)",
                        resolved.media_id,
                        circuit_key,
                        reason,
                    )
                    raise http_err

            try:
                return await self.browser_transport.fetch_media(
                    resolved,
                    include_comments=include_comments,
                    comment_count=comment_count,
                )
            except CaptchaError as cap_err:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_CAPTCHA,
                    str(cap_err),
                    cooldown_seconds=self.reactive_config.captcha_cooldown_s,
                )
                raise
            except LoginWallError as login_err:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_LOGIN_WALL,
                    str(login_err),
                    cooldown_seconds=self.reactive_config.login_wall_cooldown_s,
                )
                raise
            except BrowserUnavailableError:
                raise http_err

    async def _cache_media_thumbs(
        self,
        media: VideoMedia,
        *,
        video_path: Path | None,
        note_image_paths: list[Path] | None,
        workdir: Path,
    ) -> list[Path]:
        max_thumbs = self.reactive_config.max_chat_keyframes
        if max_thumbs <= 0:
            return []

        mkey = media.media_key
        if media.media_type == "note" and note_image_paths:
            return self.thumb_cache.save_images(mkey, note_image_paths, limit=max_thumbs)

        if video_path is not None and video_path.is_file():
            try:
                kf_paths = await extract_hybrid_keyframes(
                    video_path,
                    workdir / "chat_thumbs",
                    target_frames=max_thumbs,
                    max_edge=THUMB_MAX_EDGE,
                    contact_sheet=False,
                    ffmpeg_bin=self.watch_config.ffmpeg_path,
                    ffprobe_bin=self.watch_config.ffprobe_path,
                )
                if kf_paths:
                    return self.thumb_cache.save_images(mkey, kf_paths, limit=max_thumbs)
            except Exception as exc:
                logger.debug("Chat keyframe thumbnail extraction skipped for %s: %s", mkey, exc)

        # Lightweight cover image fallback (works for both Douyin & Bilibili)
        if media.cover_url:
            cover_dst = workdir / f"cover_{_safe_thumb_prefix(mkey)}.jpg"
            try:
                if media.platform == "bilibili" and self.bili_http_client is not None:
                    await self.bili_http_client._stream_cdn_file(
                        [media.cover_url], cover_dst, max_bytes=4_000_000
                    )
                    return self.thumb_cache.save_images(mkey, [cover_dst], limit=1)
                if hasattr(self.http_transport, "_stream_download_file"):
                    await self.http_transport._stream_download_file(
                        media.cover_url,
                        cover_dst,
                        max_bytes=4_000_000,
                        min_bytes=256,
                    )
                    return self.thumb_cache.save_images(mkey, [cover_dst], limit=1)
            except Exception as exc:
                logger.debug("Cover thumbnail download skipped for %s: %s", mkey, exc)

        return []

    async def watch_media(
        self,
        media: VideoMedia,
        *,
        depth: AnalysisDepth | None = None,
        force_refresh: bool = False,
        source_channel: str = "proactive",
        collect_thumbs: bool = True,
    ) -> WatchResult:
        """Understand an already-fetched Douyin or Bilibili VideoMedia with SQLite caching."""
        eff_depth: AnalysisDepth = (
            depth if depth in VALID_ANALYSIS_DEPTHS else self.watch_config.analysis_depth
        )
        ttl_s = self.reactive_config.cache_ttl_seconds
        mkey = media.media_key

        if not force_refresh and ttl_s > 0:
            cached = await self.store.get_cached_digest(mkey, ttl_seconds=ttl_s)
            if cached is not None:
                thumbs = (
                    self.thumb_cache.get_for_key(
                        mkey, limit=self.reactive_config.max_chat_keyframes
                    )
                    if collect_thumbs
                    else []
                )
                return WatchResult(
                    digest=cached,
                    media=media,
                    thumb_paths=thumbs,
                    from_cache=True,
                )

        provider = self._provider_for_platform(media.platform)
        thumbs: list[Path] = []
        async with async_media_workdir(self.watch_config.temp_dir or None) as workdir:
            local_video_path: Path | None = None
            local_note_paths: list[Path] | None = None

            if media.media_type == "note":
                if media.image_urls and provider is not None and hasattr(provider, "download_note_images"):
                    try:
                        local_note_paths = await provider.download_note_images(
                            media,
                            workdir / "note_imgs",
                            max_images=self.watch_config.max_note_images,
                        )
                    except Exception as exc:
                        logger.warning("Note image download failed for %s: %s", mkey, exc)
                digest = await self.understand_engine.understand(
                    media,
                    transport=provider,
                    local_image_paths=local_note_paths,
                    analysis_depth=eff_depth,
                )
            else:
                if (
                    media.preferred_download_urls(prefer_lowbr=self.watch_config.prefer_lowbr)
                    and provider is not None
                    and hasattr(provider, "download_video")
                ):
                    try:
                        local_video_path = await provider.download_video(
                            media,
                            workdir / f"{_safe_thumb_prefix(mkey)}.mp4",
                            max_bytes=self.watch_config.max_download_bytes,
                            prefer_lowbr=self.watch_config.prefer_lowbr,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Video download failed for %s (%s); falling back cleanly.",
                            mkey,
                            exc,
                        )
                if local_video_path is not None:
                    digest = await self.understand_engine.understand(
                        media,
                        local_video_path=local_video_path,
                        analysis_depth=eff_depth,
                    )
                else:
                    digest = build_metadata_only_digest(
                        media,
                        analysis_depth=eff_depth,
                        reason="视频流不可用或超出下载体积上限（已保留文案/字幕/弹幕/热评）",
                    )

            if collect_thumbs and self.reactive_config.inject_keyframes_to_chat:
                thumbs = await self._cache_media_thumbs(
                    media,
                    video_path=local_video_path,
                    note_image_paths=local_note_paths,
                    workdir=workdir,
                )

        content_hash = make_content_hash(media.author.nickname, media.display_title)
        await self.store.mark_watched(
            mkey,
            digest,
            platform=media.platform,
            content_hash=content_hash,
            source_channel=source_channel,
            author_id=media.author.uid,
        )
        await self.store.increment_usage(watches=1, tokens_est=digest.tokens_est)

        return WatchResult(
            digest=digest,
            media=media,
            thumb_paths=thumbs,
            from_cache=False,
        )

    async def _parse_and_resolve_ref(
        self,
        ref_or_text: str | MediaRef,
        *,
        source_channel: str,
    ) -> MediaRef:
        ref: MediaRef
        if isinstance(ref_or_text, MediaRef):
            ref = ref_or_text
        else:
            raw = str(ref_or_text or "").strip()
            if is_valid_bvid(raw):
                ref = MediaRef(
                    platform="bilibili",
                    raw_url=f"https://www.bilibili.com/video/{raw}",
                    media_id=raw,
                    media_hint="video",
                    source=source_channel,
                )
            elif is_valid_avid(raw):
                aid_val = int(raw[2:])
                ref = MediaRef(
                    platform="bilibili",
                    raw_url=f"https://www.bilibili.com/video/av{aid_val}",
                    media_id="",
                    aid=aid_val,
                    media_hint="video",
                    source=source_channel,
                )
            elif is_valid_aweme_id(raw):
                ref = MediaRef(
                    platform="douyin",
                    raw_url=f"https://www.douyin.com/video/{raw}",
                    media_id=raw,
                    media_hint="unknown",
                    source=source_channel,
                )
            else:
                extracted = extract_media_refs_from_text(raw, source=source_channel)
                if extracted:
                    ref = extracted[0]
                elif any(tok in raw.lower() for tok in ("b23.tv", "bilibili.com", "bili2233.cn")):
                    if self.bili_http_client is None:
                        raise InvalidMediaRefError("Bilibili provider is not available")
                    ref = await self.bili_http_client.resolve_ref(raw)
                else:
                    ref = await self.http_transport.resolve_ref(raw)

        if ref.platform == "bilibili":
            if self.bili_http_client is None:
                raise InvalidMediaRefError("Bilibili provider is not available")
            resolved = await self.bili_http_client.resolve_ref(ref)
        else:
            resolved = await self.http_transport.resolve_ref(ref)

        if not resolved.media_id and getattr(resolved, "aid", 0) <= 0:
            raise InvalidMediaRefError(f"Could not resolve media_id from {ref.raw_url!r}")
        return resolved

    async def watch_ref(
        self,
        ref_or_text: str | MediaRef,
        *,
        depth: AnalysisDepth | None = None,
        force_refresh: bool = False,
        include_comments: bool | None = None,
        source_channel: str = "reactive",
        collect_thumbs: bool = True,
    ) -> WatchResult:
        """Resolve any Douyin or Bilibili URL / share text / BV / av / aweme_id and watch it."""
        resolved = await self._parse_and_resolve_ref(ref_or_text, source_channel=source_channel)

        cache_id = resolved.media_id or (f"av{resolved.aid}" if resolved.aid > 0 else "")
        mkey = make_media_key(resolved.platform, cache_id)
        ttl_s = self.reactive_config.cache_ttl_seconds
        if not force_refresh and ttl_s > 0 and resolved.media_id:
            cached = await self.store.get_cached_digest(mkey, ttl_seconds=ttl_s)
            if cached is not None:
                thumbs = (
                    self.thumb_cache.get_for_key(
                        mkey, limit=self.reactive_config.max_chat_keyframes
                    )
                    if collect_thumbs
                    else []
                )
                return WatchResult(
                    digest=cached,
                    media=None,
                    thumb_paths=thumbs,
                    from_cache=True,
                    ref=resolved,
                )

        # Deduplicate concurrent in-flight watches for the same media_key
        inflight_key = f"{mkey}:{depth or self.watch_config.analysis_depth}:{force_refresh}"
        existing_task = self._inflight.get(inflight_key)
        if existing_task is not None and not existing_task.done():
            return await asyncio.shield(existing_task)

        async def _execute() -> WatchResult:
            want_comments = (
                self.reactive_config.fetch_comments
                if include_comments is None
                else include_comments
            )
            media = await self._fetch_media_with_fallback(
                resolved,
                include_comments=want_comments,
                comment_count=self.reactive_config.comments_count if want_comments else 0,
            )
            result = await self.watch_media(
                media,
                depth=depth,
                force_refresh=force_refresh,
                source_channel=source_channel,
                collect_thumbs=collect_thumbs,
            )
            result.ref = resolved
            return result

        task = asyncio.create_task(_execute())
        self._inflight[inflight_key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if self._inflight.get(inflight_key) is task:
                self._inflight.pop(inflight_key, None)

    async def handle_llm_request(self, event: Any, req: Any) -> list[WatchResult]:
        """`@filter.on_llm_request(priority=100000)` hook: watch Douyin & Bilibili refs and inject W1 hint."""
        if not self.reactive_config.enable:
            return []
        if event is None or req is None:
            return []
        is_group = _is_group_event(event)
        if self.reactive_config.ignore_groups and is_group:
            return []

        existing_parts = getattr(req, "extra_user_content_parts", None)
        already_video_injected = False
        already_recent_injected = False
        if isinstance(existing_parts, list):
            for part in existing_parts:
                txt = _part_text_value(part)
                if _VIDEO_INJECT_MARKER in txt:
                    already_video_injected = True
                if _RECENT_BROWSE_MARKER in txt:
                    already_recent_injected = True

        results: list[WatchResult] = []
        if self.reactive_config.auto_inject_on_link and not already_video_injected:
            refs = extract_media_refs_from_event(event)
            if refs:
                scope_key = _event_scope_key(event)
                selected_refs: list[MediaRef] = []
                seen_keys: set[str] = set()
                for ref in refs:
                    key = ref.canonical_key
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    selected_refs.append(ref)
                    if len(selected_refs) >= MAX_REFS_PER_TURN:
                        break

                deadline = time.monotonic() + float(self.reactive_config.request_timeout_s)

                for ref in selected_refs:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        logger.warning(
                            "Video reactive watch budget exhausted (%.1fs); skipping %s",
                            self.reactive_config.request_timeout_s,
                            ref.canonical_key,
                        )
                        break

                    was_recent = self.debounce.check_and_mark(ref.canonical_key, scope=scope_key)
                    try:
                        if was_recent and ref.media_id:
                            mkey = make_media_key(ref.platform, ref.media_id)
                            cached = await self.store.get_cached_digest(
                                mkey, ttl_seconds=self.reactive_config.cache_ttl_seconds
                            )
                            if cached is not None:
                                thumbs = self.thumb_cache.get_for_key(
                                    mkey, limit=self.reactive_config.max_chat_keyframes
                                )
                                results.append(
                                    WatchResult(
                                        digest=cached,
                                        thumb_paths=thumbs,
                                        from_cache=True,
                                        ref=ref,
                                    )
                                )
                                continue
                        watch_res = await asyncio.wait_for(
                            self.watch_ref(ref, source_channel="reactive", collect_thumbs=True),
                            timeout=remaining,
                        )
                        results.append(watch_res)
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Video reactive watch timed out after %.1fs for %s",
                            self.reactive_config.request_timeout_s,
                            ref.raw_url,
                        )
                        break
                    except Exception as exc:
                        logger.warning(
                            "Video reactive watch failed for %s: %s",
                            ref.raw_url,
                            exc,
                        )
                        continue

                if results:
                    self._inject_into_request(event, req, results)

        # W1: Subtle private-chat background memory of recently self-browsed videos (last 24h, <=280 chars)
        if (
            self.reactive_config.inject_recent_browse_memory
            and not is_group
            and not already_recent_injected
        ):
            await self._inject_recent_browse_memory(
                req,
                exclude_media_keys={r.digest.media_key for r in results},
            )

        return results

    async def _inject_recent_browse_memory(
        self,
        req: Any,
        *,
        exclude_media_keys: set[str] | None = None,
    ) -> bool:
        """Query recent proactive/silent browsed videos and attach a subtle <=280-char W1 hint."""
        list_fn = getattr(self.store, "list_videos", None)
        if not callable(list_fn):
            return False
        try:
            rows = await list_fn(limit=15)
        except Exception as exc:
            logger.debug("W1 recent browse lookup skipped: %s", exc)
            return False

        clock_fn = getattr(self.store, "_clock", None)
        now_ts = float(clock_fn()) if callable(clock_fn) else time.time()
        hint = build_recent_browse_hint(
            rows,
            now_ts=now_ts,
            max_age_hours=self.reactive_config.recent_browse_memory_hours,
            max_items=self.reactive_config.recent_browse_memory_limit,
            max_chars=self.reactive_config.recent_browse_memory_max_chars,
            exclude_media_keys=exclude_media_keys,
        )
        if not hint:
            return False

        parts = getattr(req, "extra_user_content_parts", None)
        if not isinstance(parts, list):
            parts = []
            try:
                req.extra_user_content_parts = parts
            except Exception:
                return False
        parts.append(_make_text_part(hint))
        return True

    def _inject_into_request(
        self,
        event: Any,
        req: Any,
        results: list[WatchResult],
    ) -> None:
        parts = getattr(req, "extra_user_content_parts", None)
        if not isinstance(parts, list):
            parts = []
            try:
                req.extra_user_content_parts = parts
            except Exception:
                return

        override_text = build_reactive_override_block(results)
        parts.append(_make_text_part(override_text))

        if (
            self.reactive_config.inject_keyframes_to_chat
            and self.reactive_config.max_chat_keyframes > 0
            and self._active_chat_supports_images(event)
        ):
            attached = 0
            max_imgs = self.reactive_config.max_chat_keyframes
            for item in results:
                for thumb_path in item.thumb_paths:
                    if attached >= max_imgs:
                        break
                    try:
                        raw_bytes = thumb_path.read_bytes()
                        if not raw_bytes:
                            continue
                        b64 = base64.b64encode(raw_bytes).decode("ascii")
                        parts.append(_make_image_url_part(f"data:image/jpeg;base64,{b64}"))
                        attached += 1
                    except OSError:
                        continue
                if attached >= max_imgs:
                    break


# Backward-compatible alias
DouyinWatchService = VideoWatchService
