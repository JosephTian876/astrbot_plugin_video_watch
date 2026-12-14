"""CEP v1 Mobile Hub adapter for astrbot_plugin_video_watch (local bridge).

Registers video_watch's Bilibili (including b23.tv / bili2233.cn / av / BV) and Douyin
resolvers with private_companion's CEP v1 ExtensionBus so Together Watch rooms and
mobile clients reuse video_watch's parser, short-link expansion, and authenticated
Bilibili WBI playurl stack without duplicating logic inside private_companion.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from typing import Any

from astrbot.api import logger

from ..providers.bilibili.http_client import BILI_DEFAULT_HEADERS
from ..providers.douyin.http_fast import MOBILE_SAFARI_UA
from ..url_parser import parse_single_url

_CEP_PROVIDER_ID = "video_watch.media"
_CEP_NAMESPACE = "video_watch"
_EXCLUDED_MEDIA_HINTS: frozenset[str] = frozenset({"opus", "note"})
_DEFAULT_SENTINEL_INTERVAL_S = 15.0
_DEFAULT_UNAVAILABLE_BACKOFF_S = 60.0

# Bare domain links without http(s):// inside share text (e.g. "【标题】b23.tv/xxxx")
_BARE_SHORT_LINK_RE = re.compile(
    r"(?<![A-Za-z0-9:/._-])((?:(?:www\.|m\.)?bilibili\.com|b23\.tv|bili2233\.cn|(?:v\.|jx\.|www\.)?douyin\.com|iesdouyin\.com)/[^\s<>\"'`\\\u3000\u3002\uff0c\uff01\uff1f\uff1b\uff1a\u3010\u3011\uff08\uff09\u300a\u300b\u201c\u201d\u2018\u2019]+)",
    re.IGNORECASE,
)


def _is_http_url(raw: Any) -> bool:
    """Return True only for concrete http:// or https:// stream URLs."""
    text = str(raw or "").strip()
    if not text:
        return False
    low = text.lower()
    return low.startswith("http://") or low.startswith("https://")


def _normalize_share_input(raw: str) -> str:
    """Support full Bilibili/Douyin share copy, short links, and bare schemeless links."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if parse_single_url(text) is not None:
        return text
    match = _BARE_SHORT_LINK_RE.search(text)
    if match:
        return "https://" + match.group(1)
    return text


class CepMobileHubAdapter:
    """Optional CEP v1 bridge registering media_resolver & mobile_actions on private_companion."""

    def __init__(
        self,
        bridge: Any,
        *,
        bili_http_client: Any,
        http_transport: Any,
        is_active: Callable[[], bool] | None = None,
    ) -> None:
        self._bridge = bridge
        self._bili_http = bili_http_client
        self._douyin_http = http_transport
        self._is_active = is_active or (lambda: True)
        self._media_token: str = ""
        self._action_tokens: list[str] = []
        self._api_ref: Any = None
        self._retry_task: asyncio.Task[None] | None = None
        self._closed: bool = False
        self._last_probe_had_cep: bool = False

    def _is_enabled(self) -> bool:
        """Respect `companion.prefer_private_companion` (defaults to True for minimal stubs)."""
        if self._closed:
            return False
        bridge_cfg = getattr(self._bridge, "config", None)
        if bridge_cfg is None:
            return True
        if isinstance(bridge_cfg, Mapping):
            return bool(bridge_cfg.get("prefer_private_companion", True))
        return bool(getattr(bridge_cfg, "prefer_private_companion", True))

    @staticmethod
    def can_handle_url(url: str) -> bool:
        ref = parse_single_url(_normalize_share_input(url))
        if ref is None or ref.platform not in {"bilibili", "douyin"}:
            return False
        if str(getattr(ref, "media_hint", "") or "").strip().lower() in _EXCLUDED_MEDIA_HINTS:
            return False
        return True

    def _is_bound_to_live_api(self, api: Any) -> bool:
        if api is None or api is not self._api_ref:
            return False
        if not (self._media_token or self._action_tokens):
            return False
        list_media = getattr(api, "list_media_resolvers", None)
        if self._media_token and callable(list_media):
            try:
                if _CEP_PROVIDER_ID not in (list_media() or []):
                    return False
            except Exception:
                return False
        list_actions = getattr(api, "list_mobile_actions", None)
        if self._action_tokens and callable(list_actions):
            try:
                if not list_actions(_CEP_NAMESPACE):
                    return False
            except Exception:
                return False
        return True

    def register(self) -> dict[str, bool]:
        """Probe private_companion CEP v1 capabilities and register hooks idempotently (rebinds on host reload)."""
        if not self._is_enabled():
            if self._media_token or self._action_tokens or self._retry_task is not None:
                self.unregister()
            self._last_probe_had_cep = False
            return {"media_resolver": False, "mobile_actions": False}
        api, _via, _ver = self._bridge.discover_api()
        if api is None:
            self._media_token = ""
            self._action_tokens.clear()
            self._api_ref = None
            self._last_probe_had_cep = False
            return {"media_resolver": False, "mobile_actions": False}
        if self._is_bound_to_live_api(api):
            self._last_probe_had_cep = True
            return {"media_resolver": bool(self._media_token), "mobile_actions": bool(self._action_tokens)}
        # Host plugin was reloaded or bus was replaced — reset stale tokens before re-registering.
        self._media_token = ""
        self._action_tokens.clear()
        caps = api.capabilities() if callable(getattr(api, "capabilities", None)) else {}
        primitives = set(caps.get("cep_primitives") or []) if isinstance(caps, Mapping) else set()
        self._api_ref = api
        has_media_prim = "media_resolvers" in primitives and callable(
            getattr(api, "register_media_resolver", None)
        )
        has_action_prim = "mobile_actions" in primitives and callable(
            getattr(api, "register_mobile_action", None)
        )
        self._last_probe_had_cep = bool(has_media_prim or has_action_prim)
        registered_media = False
        registered_actions = False

        if has_media_prim:
            try:
                self._media_token = api.register_media_resolver(
                    _CEP_PROVIDER_ID,
                    namespace=_CEP_NAMESPACE,
                    description="Bilibili (b23.tv/bili2233.cn/BV/av) & Douyin media resolver via video_watch",
                    can_handle=self.can_handle_url,
                    resolve=self.resolve_media_for_together,
                    priority=80,
                    is_active=self._is_active,
                    timeout_seconds=25.0,
                )
                registered_media = bool(self._media_token)
            except Exception as exc:
                logger.debug("[video_watch] CEP register_media_resolver skipped: %s", exc)

        if has_action_prim:
            try:
                tok = api.register_mobile_action(
                    _CEP_NAMESPACE,
                    "resolve_preview",
                    handler=self.action_resolve_preview,
                    description="解析 B 站/抖音链接并获取视频摘要与播放元数据",
                    timeout_seconds=20.0,
                    is_active=self._is_active,
                )
                if tok:
                    self._action_tokens.append(tok)
                    registered_actions = True
            except Exception as exc:
                logger.debug("[video_watch] CEP register_mobile_action skipped: %s", exc)

        if registered_media or registered_actions:
            logger.info(
                "[video_watch] Registered CEP v1 mobile hub hooks (media_resolver=%s, mobile_actions=%s)",
                registered_media,
                registered_actions,
            )
        return {"media_resolver": registered_media, "mobile_actions": registered_actions}

    def schedule_retry_if_needed(
        self,
        *,
        delay_seconds: float = 4.0,
        sentinel_interval: float = _DEFAULT_SENTINEL_INTERVAL_S,
        unavailable_interval: float = _DEFAULT_UNAVAILABLE_BACKOFF_S,
    ) -> None:
        """Keep CEP registration alive across private_companion startup ordering and hot-reloads."""
        if not self._is_enabled():
            return
        if self._retry_task is not None and not self._retry_task.done():
            return

        eff_sentinel = max(0.01, float(sentinel_interval))
        eff_unavailable = max(eff_sentinel, float(unavailable_interval))

        async def _sentinel() -> None:
            initial_waits = (max(0.01, float(delay_seconds)), max(0.01, float(delay_seconds) * 2))
            idx = 0
            try:
                while not self._closed and self._is_active() and self._is_enabled():
                    if idx < len(initial_waits):
                        wait_s = initial_waits[idx]
                    else:
                        wait_s = eff_sentinel if self._last_probe_had_cep else eff_unavailable
                    idx += 1
                    await asyncio.sleep(wait_s)
                    if self._closed or not self._is_active() or not self._is_enabled():
                        return
                    try:
                        self.register()
                    except Exception as exc:
                        logger.debug("[video_watch] CEP sentinel rebind check skipped: %s", exc)
            except asyncio.CancelledError:
                raise

        try:
            loop = asyncio.get_running_loop()
            self._retry_task = loop.create_task(_sentinel())
        except RuntimeError:
            pass

    def unregister(self) -> None:
        if self._retry_task is not None and not self._retry_task.done():
            self._retry_task.cancel()
        self._retry_task = None
        api = self._api_ref
        if api is None:
            try:
                api, _via, _ver = self._bridge.discover_api()
            except Exception:
                api = None
        if api is not None:
            if self._media_token and callable(getattr(api, "unregister_media_resolver", None)):
                try:
                    api.unregister_media_resolver(self._media_token)
                except Exception:
                    pass
            if callable(getattr(api, "unregister_mobile_action", None)):
                for tok in self._action_tokens:
                    try:
                        api.unregister_mobile_action(tok)
                    except Exception:
                        pass
        self._media_token = ""
        self._action_tokens.clear()
        self._api_ref = None
        self._last_probe_had_cep = False

    async def aclose(self) -> None:
        """Close the adapter cleanly on plugin shutdown, awaiting sentinel task cancellation."""
        self._closed = True
        task = self._retry_task
        self.unregister()
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def resolve_media_for_together(
        self,
        url: str,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """CEP v1 media_resolver callback returning a Together-compatible stream dictionary."""
        del context
        normalized = _normalize_share_input(url)
        ref = parse_single_url(normalized)
        if ref is None:
            logger.info("[video_watch] CEP media_resolver skipped unrecognized input: %s", normalized[:120])
            return None
        if str(getattr(ref, "media_hint", "") or "").strip().lower() in _EXCLUDED_MEDIA_HINTS:
            logger.debug(
                "[video_watch] CEP media_resolver skipped non-video media_hint=%s raw=%s",
                ref.media_hint,
                ref.raw_url[:120],
            )
            return None

        logger.info(
            "[video_watch] CEP media_resolver resolving platform=%s short=%s raw=%s",
            ref.platform,
            ref.is_short_link,
            ref.raw_url[:120],
        )
        if ref.platform == "bilibili" and self._bili_http is not None:
            try:
                media = await self._bili_http.fetch_media(
                    ref,
                    include_comments=False,
                    include_subtitles=False,
                    include_danmaku=False,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[video_watch] CEP media_resolver Bilibili fetch failed (%s): %s: %s",
                    ref.raw_url[:120],
                    type(exc).__name__,
                    exc,
                )
                return None

            if media is None:
                return None
            if str(getattr(media, "media_type", "") or "").strip().lower() in _EXCLUDED_MEDIA_HINTS:
                return None

            video_candidates = [str(u).strip() for u in (media.video_urls or ()) if _is_http_url(u)]
            lowbr_candidates = [str(u).strip() for u in (media.lowbr_video_urls or ()) if _is_http_url(u)]
            audio_candidates = [str(u).strip() for u in (media.dash_audio_urls or ()) if _is_http_url(u)]
            # Bilibili DASH fallback stores video tracks in `lowbr_video_urls` while `video_urls` is empty!
            all_video_urls = video_candidates or lowbr_candidates
            if all_video_urls and audio_candidates:
                source_url = all_video_urls[0]
                audio_source_url = audio_candidates[0]
                playback_mode = "dash"
            elif all_video_urls:
                source_url = all_video_urls[0]
                audio_source_url = ""
                playback_mode = "progressive"
            else:
                return None

            # Strictly omit cookies for CDN proxy requests (mirrors video_watch CDN safety)
            cdn_headers = {
                "User-Agent": BILI_DEFAULT_HEADERS.get("User-Agent", "Mozilla/5.0"),
                "Referer": "https://www.bilibili.com/",
                "Origin": "https://www.bilibili.com",
            }
            raw_page_url = str(media.share_url or "").strip()
            page_url = (
                raw_page_url
                if _is_http_url(raw_page_url)
                else (normalized if _is_http_url(normalized) else "")
            )
            return {
                "source": "bilibili",
                "source_url": source_url,
                "audio_source_url": audio_source_url,
                "playback_mode": playback_mode,
                "content_type": "video/mp4",
                "audio_content_type": "audio/mp4" if audio_source_url else "",
                "title": str(media.title or ref.title_hint or url).strip()[:180],
                "page_url": page_url[:2000],
                "bvid": str(media.bvid or "").strip()[:32],
                "uploader": str(getattr(media.author, "nickname", "") or "").strip()[:100],
                "category": str(media.tname or "").strip()[:60],
                "description": str(media.desc or "").strip()[:600],
                "tags": list(media.tags or [])[:16],
                "duration": round(max(0.0, float(media.duration_ms or 0) / 1000.0), 3),
                "quality_label": str(media.video_codec or "").upper()[:20],
                "request_headers": cdn_headers,
            }

        if ref.platform == "douyin" and self._douyin_http is not None:
            try:
                media = await self._douyin_http.fetch_media(ref, include_comments=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[video_watch] CEP media_resolver Douyin fetch failed (%s): %s: %s",
                    ref.raw_url[:120],
                    type(exc).__name__,
                    exc,
                )
                return None

            if media is None:
                return None
            if str(getattr(media, "media_type", "") or "").strip().lower() in _EXCLUDED_MEDIA_HINTS:
                return None

            candidates = [
                str(u).strip()
                for u in (*(media.video_urls or ()), *(media.lowbr_video_urls or ()))
                if _is_http_url(u)
            ]
            if not candidates:
                return None
            raw_page_url = str(media.share_url or "").strip()
            page_url = (
                raw_page_url
                if _is_http_url(raw_page_url)
                else (normalized if _is_http_url(normalized) else "")
            )
            return {
                "source": "douyin",
                "source_url": candidates[0],
                "audio_source_url": "",
                "playback_mode": "progressive",
                "content_type": "video/mp4",
                "title": str(media.title or media.desc or url).strip()[:180],
                "page_url": page_url[:2000],
                "uploader": str(getattr(media.author, "nickname", "") or "").strip()[:100],
                "description": str(media.desc or "").strip()[:600],
                "tags": list(media.tags or [])[:16],
                "duration": round(max(0.0, float(media.duration_ms or 0) / 1000.0), 3),
                "request_headers": {
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Referer": "https://www.douyin.com/",
                },
            }

        return None

    async def action_resolve_preview(
        self,
        payload: Mapping[str, Any],
        *,
        auth_ctx: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """CEP v1 mobile_action: POST /ext/video_watch/resolve_preview."""
        del auth_ctx
        raw_url = str((payload or {}).get("url") or "").strip()
        if not raw_url:
            raise ValueError("missing url")
        resolved = await self.resolve_media_for_together(raw_url)
        if not resolved:
            raise ValueError("unsupported or unresolvable video url")
        return {
            "source": resolved.get("source", ""),
            "title": resolved.get("title", ""),
            "page_url": resolved.get("page_url", ""),
            "bvid": resolved.get("bvid", ""),
            "uploader": resolved.get("uploader", ""),
            "duration": resolved.get("duration", 0.0),
            "playback_mode": resolved.get("playback_mode", "progressive"),
            "stream_available": bool(resolved.get("source_url")),
        }
