"""Stealth Patchright + Edge XHR response interception transport for Douyin."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from ...models import (
    BrowseCandidate,
    HealthStatus,
    MediaRef,
    VideoComment,
    VideoMedia,
    WatchConfig,
)
from ...network import resolve_playwright_proxy
from ...url_parser import is_valid_aweme_id, parse_douyin_url
from ..base import (
    BrowserUnavailableError,
    CaptchaError,
    DouyinTransportError,
    IdMismatchError,
    InvalidMediaRefError,
    LoginWallError,
    NotFoundError,
    VideoTransportError,
    parse_aweme_detail_dict,
    parse_comment_dict,
)

from astrbot.api import logger

from .shared_browser import (
    DEFAULT_BROWSER_ARGS,
    _import_patchright_async as _shared_import_patchright_async,
    _set_browser_window_state,
    _should_launch_minimized,
    launch_persistent_browser_context,
)

XHR_DETAIL_PATH = "/aweme/v1/web/aweme/detail/"
XHR_FEED_PATH = "/aweme/v1/web/tab/feed/"
XHR_SEARCH_PATH = "/aweme/v1/web/general/search/single/"
XHR_COMMENT_PATH = "/aweme/v1/web/comment/list/"

_CAPTCHA_URL_MARKERS: tuple[str, ...] = (
    "verifycenter",
    "captcha",
    "secsdk",
    "baxia",
    "ttwid_verify",
    "verify_event",
    "rmc.bytedance.com/verify",
)

_STATIC_ASSET_EXTS: tuple[str, ...] = (
    ".js",
    ".mjs",
    ".css",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".map",
)

_CAPTCHA_TEXT_MARKERS: tuple[str, ...] = (
    "请完成安全验证",
    "拖动滑块",
    "滑动拼图",
    "安全验证",
    "图形验证码",
    "行为验证",
    "拼图验证",
    "滑块验证",
    "点选验证",
    "verifycenter",
    "secsdk-captcha",
    "captcha_verify",
)

_BENIGN_LOGIN_PHRASES: tuple[str, ...] = (
    "手机验证码登录",
    "短信验证码",
    "获取验证码",
    "验证码登录",
)

_LOGIN_WALL_TEXT_MARKERS: tuple[str, ...] = (
    "登录后即可查看",
    "登录后查看",
    "扫码登录抖音",
    "手机验证码登录",
    "请先登录",
)


def _is_static_asset_url(url: str) -> bool:
    """Return True when a URL points to a static preloaded asset (JS/CSS/image/font/sourcemap)."""
    text = str(url or "").strip()
    if not text:
        return False
    try:
        path = (urlsplit(text).path or "").lower()
    except ValueError:
        path = text.split("?", 1)[0].split("#", 1)[0].lower()
    return path.endswith(_STATIC_ASSET_EXTS)


def detect_block_signal(
    *,
    url: str = "",
    title: str = "",
    text_snippet: str = "",
    response_urls: list[str] | None = None,
    has_valid_payload: bool = False,
) -> tuple[str | None, str]:
    urls_to_check = [url.lower()] + [u.lower() for u in (response_urls or ())]
    for candidate in urls_to_check:
        if _is_static_asset_url(candidate):
            continue
        for marker in _CAPTCHA_URL_MARKERS:
            if marker in candidate:
                return "captcha", f"Captcha/verification URL detected ({marker})"

    combined_text = f"{title}\n{text_snippet}".lower()
    captcha_text = combined_text
    for benign in _BENIGN_LOGIN_PHRASES:
        captcha_text = captcha_text.replace(benign.lower(), " ")
    for marker in _CAPTCHA_TEXT_MARKERS:
        if marker.lower() in captcha_text:
            return "captcha", f"Captcha/verification prompt detected ({marker})"

    if not has_valid_payload:
        for marker in _LOGIN_WALL_TEXT_MARKERS:
            if marker.lower() in combined_text:
                return "login_wall", f"Login wall blocking content ({marker})"

    return None, ""


def extract_detail_from_xhr_payloads(
    payloads: list[Mapping[str, Any]],
    *,
    expected_aweme_id: str,
) -> VideoMedia:
    saw_mismatch: str | None = None
    for payload in payloads:
        detail = payload.get("aweme_detail")
        if isinstance(detail, Mapping):
            got_id = str(detail.get("aweme_id") or "").strip()
            if got_id == expected_aweme_id:
                return parse_aweme_detail_dict(
                    detail,
                    transport_source="browser_xhr",
                    expected_aweme_id=expected_aweme_id,
                )
            if is_valid_aweme_id(got_id):
                saw_mismatch = got_id

        aweme_list = payload.get("aweme_list")
        if isinstance(aweme_list, list):
            for entry in aweme_list:
                if not isinstance(entry, Mapping):
                    continue
                got_id = str(entry.get("aweme_id") or "").strip()
                if got_id == expected_aweme_id:
                    return parse_aweme_detail_dict(
                        entry,
                        transport_source="browser_xhr",
                        expected_aweme_id=expected_aweme_id,
                    )
                if is_valid_aweme_id(got_id) and saw_mismatch is None:
                    saw_mismatch = got_id

    if saw_mismatch is not None:
        raise IdMismatchError(
            f"Silent feed fallback detected: requested aweme_id={expected_aweme_id}, "
            f"but intercepted aweme_id={saw_mismatch}"
        )
    raise NotFoundError(
        f"No matching detail XHR payload captured for aweme_id={expected_aweme_id}"
    )


def extract_comments_from_payloads(
    payloads: list[Mapping[str, Any]],
    *,
    limit: int = 8,
) -> list[VideoComment]:
    comments: list[VideoComment] = []
    seen_cids: set[str] = set()
    for payload in payloads:
        raw_list = payload.get("comments")
        if not isinstance(raw_list, list):
            continue
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                continue
            comment = parse_comment_dict(entry)
            if comment is None:
                continue
            key = comment.cid or comment.text
            if key in seen_cids:
                continue
            seen_cids.add(key)
            comments.append(comment)
            if len(comments) >= max(1, int(limit)):
                return comments
    return comments


def extract_feed_candidates_from_payloads(
    payloads: list[Mapping[str, Any]],
    *,
    limit: int = 10,
) -> list[BrowseCandidate]:
    candidates: list[BrowseCandidate] = []
    seen_ids: set[str] = set()
    for payload in payloads:
        aweme_list = payload.get("aweme_list")
        if not isinstance(aweme_list, list):
            continue
        for entry in aweme_list:
            if not isinstance(entry, Mapping):
                continue
            try:
                media = parse_aweme_detail_dict(entry, transport_source="browser_xhr")
            except VideoTransportError:
                continue
            if media.media_id in seen_ids:
                continue
            seen_ids.add(media.media_id)
            candidates.append(BrowseCandidate.from_media(media, source_channel="feed"))
            if len(candidates) >= max(1, int(limit)):
                return candidates
    return candidates


def extract_search_candidates_from_payloads(
    payloads: list[Mapping[str, Any]],
    *,
    keyword: str,
    limit: int = 10,
) -> list[BrowseCandidate]:
    candidates: list[BrowseCandidate] = []
    seen_ids: set[str] = set()
    for payload in payloads:
        data_list = payload.get("data")
        if not isinstance(data_list, list):
            continue
        for item in data_list:
            if not isinstance(item, Mapping):
                continue
            aweme_info = item.get("aweme_info")
            if not isinstance(aweme_info, Mapping):
                aweme_info = item.get("aweme_detail")
            if not isinstance(aweme_info, Mapping):
                continue
            try:
                media = parse_aweme_detail_dict(
                    aweme_info, transport_source="browser_xhr"
                )
            except VideoTransportError:
                continue
            if media.media_id in seen_ids:
                continue
            seen_ids.add(media.media_id)
            candidates.append(
                BrowseCandidate.from_media(
                    media, source_channel="search", keyword=keyword
                )
            )
            if len(candidates) >= max(1, int(limit)):
                return candidates
    return candidates


def _import_patchright_async() -> Callable[[], Any]:
    return _shared_import_patchright_async()


class BrowserXhrTransport:
    """Single-concurrency, idle-closing Patchright + Edge XHR interception transport."""

    def __init__(
        self,
        config: WatchConfig | None = None,
        *,
        playwright_factory: Callable[[], Any] | None = None,
        shared_browser: Any | None = None,
    ) -> None:
        self.config = config or WatchConfig()
        self._playwright_factory = playwright_factory
        self._shared_browser = shared_browser
        self._lock = asyncio.Lock()
        self._pw_manager: Any = None
        self._playwright: Any = None
        self._context: Any = None
        self._run_count: int = 0
        self._idle_task: asyncio.Task[None] | None = None
        self._closed: bool = False
        self.active_browser_channel: str = ""
        self._effective_headless: bool | None = None

    def _resolve_user_data_dir(self) -> Path:
        configured = (self.config.browser_user_data_dir or "").strip()
        if configured:
            profile_dir = Path(configured)
        else:
            profile_dir = (
                Path("data")
                / "plugin_data"
                / "astrbot_plugin_video_watch"
                / "browser_profile"
            )
        normalized = str(profile_dir).lower().replace("/", "\\")
        if normalized.endswith("\\microsoft\\edge\\user data") or (
            "\\microsoft\\edge\\user data\\default" in normalized
        ):
            raise BrowserUnavailableError(
                "Refusing to launch against system Edge's default profile; "
                "configure an isolated browser_user_data_dir."
            )
        profile_dir.mkdir(parents=True, exist_ok=True)
        return profile_dir

    def _cancel_idle_timer(self) -> None:
        task = self._idle_task
        self._idle_task = None
        if task is not None and not task.done():
            try:
                current = asyncio.current_task()
            except RuntimeError:
                current = None
            if task is not current:
                task.cancel()

    def _schedule_idle_close(self) -> None:
        self._cancel_idle_timer()
        idle_s = float(self.config.browser_idle_close_s)
        if idle_s <= 0 or self._context is None:
            return

        async def _idle_watcher() -> None:
            try:
                await asyncio.sleep(idle_s)
                async with self._lock:
                    await self._teardown_locked()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Idle browser teardown error: %s", exc)

        self._idle_task = asyncio.create_task(_idle_watcher())

    async def _teardown_locked(self) -> None:
        self._cancel_idle_timer()
        ctx = self._context
        self._context = None
        pw_mgr = self._pw_manager
        self._pw_manager = None
        self._playwright = None
        self._run_count = 0
        self.active_browser_channel = ""
        self._effective_headless = None

        if ctx is not None:
            try:
                await ctx.close()
            except Exception:
                pass
        if pw_mgr is not None:
            try:
                await pw_mgr.__aexit__(None, None, None)
            except Exception:
                pass

    async def _ensure_context_locked(self) -> Any:
        if not self.config.browser_enabled:
            raise BrowserUnavailableError("Browser XHR transport is disabled in config.")
        max_runs = int(self.config.browser_max_runs_before_restart)
        if (
            self._context is not None
            and max_runs > 0
            and self._run_count >= max_runs
        ):
            await self._teardown_locked()
        if self._context is not None:
            return self._context

        factory = self._playwright_factory or _import_patchright_async()
        profile_dir = self._resolve_user_data_dir()
        want_bg = bool(self.config.browser_background_window)
        pw_mgr = factory()
        try:
            pw = await pw_mgr.__aenter__()
            proxy_cfg, proxy_args = resolve_playwright_proxy(self.config)
            ctx, active_channel, effective_headless = await launch_persistent_browser_context(
                pw,
                profile_dir=profile_dir,
                preferred_channel=self.config.browser_channel or "msedge",
                headless=bool(self.config.browser_headless),
                viewport={"width": 1280, "height": 800},
                base_args=[*DEFAULT_BROWSER_ARGS, *proxy_args],
                proxy=proxy_cfg,
                start_minimized=want_bg,
            )
        except Exception as exc:
            try:
                await pw_mgr.__aexit__(None, None, None)
            except Exception:
                pass
            if isinstance(exc, BrowserUnavailableError):
                raise
            concise = " ".join(str(exc).split())[:140]
            raise BrowserUnavailableError(
                f"内置浏览器初始化失败（{self.config.browser_channel}）：{concise}。"
                "请点击重试，或直接使用下方「应急导入」粘贴抖音网页登录凭证。"
            ) from exc

        self._pw_manager = pw_mgr
        self._playwright = pw
        self._context = ctx
        self.active_browser_channel = active_channel
        self._effective_headless = effective_headless
        if _should_launch_minimized(effective_headless=effective_headless, background=want_bg):
            await _set_browser_window_state(ctx, None, "minimized")
        self._run_count = 0
        self._closed = False
        return ctx

    async def has_login_session(self) -> bool:
        """Check whether Douyin has a valid login session without launching a browser."""
        sb = self._shared_browser
        if sb is not None:
            check_fn = getattr(sb, "check_login_session", None)
            if callable(check_fn):
                res = check_fn(launch_if_needed=False)
                return bool(await res if inspect.isawaitable(res) else res)
            return bool(getattr(sb, "is_logged_in", False))
        return False

    async def close(self) -> None:
        self._closed = True
        if self._shared_browser is not None:
            return
        async with self._lock:
            await self._teardown_locked()

    async def __aenter__(self) -> BrowserXhrTransport:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def _capture_on_page(
        self,
        page: Any,
        target_url: str,
        *,
        target_paths: tuple[str, ...],
        extra_paths: tuple[str, ...] = (),
        stop_condition: Callable[[dict[str, list[dict[str, Any]]]], bool],
        scroll_times: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        all_paths = tuple(dict.fromkeys((*target_paths, *extra_paths)))
        captured: dict[str, list[dict[str, Any]]] = {p: [] for p in all_paths}
        seen_response_urls: list[str] = []
        done_event = asyncio.Event()
        pending_tasks: set[asyncio.Task[None]] = set()
        captcha_reason: list[str] = []

        def _on_response(response: Any) -> None:
            resp_url = str(getattr(response, "url", "") or "")
            if resp_url:
                seen_response_urls.append(resp_url)
                if not _is_static_asset_url(resp_url):
                    lower_u = resp_url.lower()
                    for marker in _CAPTCHA_URL_MARKERS:
                        if marker in lower_u:
                            captcha_reason.append(f"XHR captcha URL ({marker})")
                            done_event.set()
                            return

            matched_path = next((p for p in all_paths if p in resp_url), None)
            if matched_path is None:
                return

            async def _read_json() -> None:
                try:
                    if getattr(response, "status", 0) != 200:
                        return
                    data = await response.json()
                    if isinstance(data, Mapping):
                        captured[matched_path].append(dict(data))
                        if stop_condition(captured):
                            done_event.set()
                except Exception:
                    return

            task = asyncio.create_task(_read_json())
            pending_tasks.add(task)
            task.add_done_callback(pending_tasks.discard)

        page.on("response", _on_response)
        try:
            nav_timeout_ms = int(self.config.browser_nav_timeout_s * 1000)
            try:
                await page.goto(
                    target_url,
                    wait_until="domcontentloaded",
                    timeout=nav_timeout_ms,
                )
            except Exception as exc:
                if not any(captured[p] for p in target_paths):
                    raise DouyinTransportError(
                        f"Browser navigation to {target_url} failed: {exc}"
                    ) from exc

            wait_budget = float(self.config.browser_xhr_wait_s)
            deadline = time.monotonic() + wait_budget
            scrolls_done = 0

            while not done_event.is_set() and time.monotonic() < deadline:
                remaining = max(0.1, min(2.0, deadline - time.monotonic()))
                try:
                    await asyncio.wait_for(done_event.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    if scrolls_done < scroll_times:
                        scrolls_done += 1
                        try:
                            await page.mouse.wheel(0, 900)
                        except Exception:
                            pass

            if pending_tasks:
                await asyncio.gather(*list(pending_tasks), return_exceptions=True)

            has_any_target = any(captured[p] for p in target_paths)
            if captcha_reason:
                if self._shared_browser is not None and hasattr(
                    self._shared_browser, "mark_captcha"
                ):
                    self._shared_browser.mark_captcha(captcha_reason[0])
                raise CaptchaError(captcha_reason[0])

            cur_url = str(getattr(page, "url", "") or "")
            try:
                cur_title = str(await page.title() or "")
            except Exception:
                cur_title = ""
            text_snippet = ""
            if not has_any_target:
                try:
                    text_snippet = str(
                        await page.evaluate(
                            "() => (document.body && document.body.innerText || '').slice(0, 1200)"
                        )
                        or ""
                    )
                except Exception:
                    text_snippet = ""

            block_kind, block_reason = detect_block_signal(
                url=cur_url,
                title=cur_title,
                text_snippet=text_snippet,
                response_urls=seen_response_urls,
                has_valid_payload=has_any_target,
            )
            if block_kind == "captcha":
                if self._shared_browser is not None and hasattr(
                    self._shared_browser, "mark_captcha"
                ):
                    self._shared_browser.mark_captcha(block_reason)
                raise CaptchaError(block_reason)
            if block_kind == "login_wall":
                raise LoginWallError(block_reason)

            return captured
        finally:
            for task in list(pending_tasks):
                if not task.done():
                    task.cancel()

    async def _run_xhr_capture(
        self,
        target_url: str,
        *,
        target_paths: tuple[str, ...],
        extra_paths: tuple[str, ...] = (),
        stop_condition: Callable[[dict[str, list[dict[str, Any]]]], bool],
        scroll_times: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        if self._shared_browser is not None:
            async with self._shared_browser.temp_tab() as page:
                return await self._capture_on_page(
                    page,
                    target_url,
                    target_paths=target_paths,
                    extra_paths=extra_paths,
                    stop_condition=stop_condition,
                    scroll_times=scroll_times,
                )

        async with self._lock:
            self._cancel_idle_timer()
            ctx = await self._ensure_context_locked()
            self._run_count += 1
            pages_before_ids = {id(p) for p in (getattr(ctx, "pages", ()) or ())}
            page = await ctx.new_page()
            eff_hl = (
                self._effective_headless
                if self._effective_headless is not None
                else bool(self.config.browser_headless)
            )
            if _should_launch_minimized(
                effective_headless=eff_hl,
                background=bool(self.config.browser_background_window),
            ):
                await _set_browser_window_state(ctx, page, "minimized")
            hit_captcha = False
            try:
                return await self._capture_on_page(
                    page,
                    target_url,
                    target_paths=target_paths,
                    extra_paths=extra_paths,
                    stop_condition=stop_condition,
                    scroll_times=scroll_times,
                )
            except CaptchaError:
                hit_captcha = True
                raise
            finally:
                try:
                    await page.close()
                except Exception:
                    pass
                for extra in list(getattr(ctx, "pages", ()) or ()):
                    if extra is page or id(extra) in pages_before_ids:
                        continue
                    try:
                        await extra.close()
                    except Exception:
                        pass
                if hit_captcha:
                    await self._teardown_locked()
                else:
                    self._schedule_idle_close()

    async def fetch_detail(
        self,
        aweme_id: str,
        *,
        media_hint: str = "video",
        include_comments: bool = True,
        comment_count: int | None = None,
    ) -> VideoMedia:
        if not is_valid_aweme_id(aweme_id):
            raise InvalidMediaRefError(f"Invalid numeric aweme_id: {aweme_id!r}")

        kind = "note" if media_hint == "note" else "video"
        target_url = f"https://www.douyin.com/{kind}/{aweme_id}"
        extra = (XHR_COMMENT_PATH,) if include_comments else ()
        captured = await self._run_xhr_capture(
            target_url,
            target_paths=(XHR_DETAIL_PATH,),
            extra_paths=extra,
            stop_condition=lambda bag: bool(bag[XHR_DETAIL_PATH])
            and (not include_comments or bool(bag.get(XHR_COMMENT_PATH))),
        )
        media = extract_detail_from_xhr_payloads(
            captured[XHR_DETAIL_PATH], expected_aweme_id=aweme_id
        )
        if include_comments:
            n = self.config.comment_count if comment_count is None else comment_count
            if n > 0:
                media.comments = extract_comments_from_payloads(
                    captured.get(XHR_COMMENT_PATH, []), limit=n
                )
        return media

    async def fetch_media(
        self,
        ref_or_id: str | MediaRef,
        *,
        include_comments: bool = True,
        comment_count: int | None = None,
    ) -> VideoMedia:
        if isinstance(ref_or_id, MediaRef):
            ref = ref_or_id
        else:
            raw = str(ref_or_id or "").strip()
            if is_valid_aweme_id(raw):
                ref = MediaRef(
                    platform="douyin",
                    raw_url=f"https://www.douyin.com/video/{raw}",
                    media_id=raw,
                    media_hint="video",
                )
            else:
                parsed = parse_douyin_url(raw)
                if parsed is None:
                    raise InvalidMediaRefError(f"Unsupported Douyin ref: {raw!r}")
                ref = parsed

        if not ref.media_id:
            raise InvalidMediaRefError(
                "BrowserXhrTransport.fetch_media requires a resolved aweme_id."
            )
        return await self.fetch_detail(
            ref.media_id,
            media_hint=ref.media_hint,
            include_comments=include_comments,
            comment_count=comment_count,
        )

    async def browse_feed(self, *, limit: int = 10) -> list[BrowseCandidate]:
        target_limit = max(1, int(limit))

        def _enough(bag: dict[str, list[dict[str, Any]]]) -> bool:
            return (
                len(
                    extract_feed_candidates_from_payloads(
                        bag[XHR_FEED_PATH], limit=target_limit
                    )
                )
                >= target_limit
            )

        captured = await self._run_xhr_capture(
            "https://www.douyin.com/",
            target_paths=(XHR_FEED_PATH,),
            stop_condition=_enough,
            scroll_times=2,
        )
        return extract_feed_candidates_from_payloads(
            captured[XHR_FEED_PATH], limit=target_limit
        )

    async def search_videos(
        self,
        keyword: str,
        *,
        limit: int = 10,
    ) -> list[BrowseCandidate]:
        cleaned = (keyword or "").strip()
        if not cleaned:
            raise InvalidMediaRefError("Search keyword must not be empty.")
        target_limit = max(1, int(limit))
        search_url = (
            f"https://www.douyin.com/search/{quote(cleaned, safe='')}?type=video"
        )

        def _enough(bag: dict[str, list[dict[str, Any]]]) -> bool:
            return (
                len(
                    extract_search_candidates_from_payloads(
                        bag[XHR_SEARCH_PATH], keyword=cleaned, limit=target_limit
                    )
                )
                >= target_limit
            )

        captured = await self._run_xhr_capture(
            search_url,
            target_paths=(XHR_SEARCH_PATH,),
            stop_condition=_enough,
            scroll_times=2,
        )
        return extract_search_candidates_from_payloads(
            captured[XHR_SEARCH_PATH], keyword=cleaned, limit=target_limit
        )

    async def health_check(self) -> HealthStatus:
        started = time.perf_counter()
        if not self.config.browser_enabled:
            return HealthStatus(
                ok=False,
                component="douyin_browser_xhr",
                message="Disabled by config (browser_enabled=False)",
                latency_ms=0.0,
            )
        if self._shared_browser is not None:
            status = await self._shared_browser.health_check()
            return HealthStatus(
                ok=status.ok,
                component="douyin_browser_xhr",
                message=status.message,
                latency_ms=status.latency_ms,
                details={**status.details, "shared_browser": True},
            )
        try:
            async with self._lock:
                self._cancel_idle_timer()
                ctx = await self._ensure_context_locked()
                page = await ctx.new_page()
                try:
                    await page.goto("about:blank", timeout=5000)
                finally:
                    await page.close()
                    self._schedule_idle_close()
            latency_ms = (time.perf_counter() - started) * 1000.0
            active_ch = self.active_browser_channel or self.config.browser_channel
            eff_hl = (
                self._effective_headless
                if self._effective_headless is not None
                else self.config.browser_headless
            )
            return HealthStatus(
                ok=True,
                component="douyin_browser_xhr",
                message=f"OK (Patchright + {active_ch}, headless={eff_hl})",
                latency_ms=round(latency_ms, 1),
                details={
                    "channel": self.config.browser_channel,
                    "active_browser_channel": active_ch,
                    "headless": self.config.browser_headless,
                    "effective_headless": eff_hl,
                    "user_data_dir": str(self._resolve_user_data_dir()),
                },
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return HealthStatus(
                ok=False,
                component="douyin_browser_xhr",
                message=str(exc),
                latency_ms=round(latency_ms, 1),
            )
