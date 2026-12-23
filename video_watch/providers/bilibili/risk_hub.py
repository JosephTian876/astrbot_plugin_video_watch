"""Clean-Room Bilibili risk governance hub (P0/P1/P2 unified account protection).

Original implementation providing:
- Account-wide shared cooldown bus with 10s burst-merge window and exponential backoff
  persisted to SQLite `circuit_breaker`.
- Full-chain emergency read-only mode persisted to `ui_preferences`, auto-triggered on
  consecutive `shadow_hidden (state=17)` or `12015` captcha hits, with deduplicated owner alerts.
- Outbound comment safety guard (empty/punctuation check, bare URL stripping, character
  2-gram Dice similarity deduplication).
- Adaptive 8-step polling floor ladder (`60..1800s`) with 6-hour clean relaxation.
- 5-minute in-memory request ring buffer (`deque(maxlen=1000)`) for rate-limit attribution.
- Standalone local quiet hours (`HH:MM-HH:MM`, supporting overnight windows).
"""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import inspect
import json
import re
import time
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from astrbot.api import logger

ACCOUNT_RISK_BREAKER_KEY = "bilibili_account_risk_bus"
EMERGENCY_RO_PREF_KEY = "bili_emergency_read_only_v1"
POLLING_FLOOR_PREF_KEY = "bili_polling_floor_v1"

ACCOUNT_BACKOFF_STEPS_S: tuple[float, ...] = (300.0, 600.0, 1200.0, 2400.0, 3600.0)
DM_INITIAL_BACKOFF_S: float = 600.0
BURST_MERGE_WINDOW_S: float = 10.0
BACKOFF_RESET_QUIET_S: float = 1800.0
CAPTCHA_12015_COOLDOWN_S: float = 1800.0
AUTH_EXPIRED_COOLDOWN_S: float = 3600.0

POLLING_FLOOR_STEPS_S: tuple[int, ...] = (60, 120, 180, 300, 600, 900, 1200, 1800)
POLLING_RELAX_WINDOW_S: float = 21_600.0  # 6 hours clean before relaxing 1 step
ALERT_DEDUP_WINDOW_S: float = 1800.0
RECENT_REQUEST_WINDOW_S: float = 300.0
OUTBOUND_DICE_THRESHOLD: float = 0.72

_QUIET_HOURS_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$")
_URL_SCHEME_RE = re.compile(r"https?://[^\s<>\"'()（）\[\]【】]+", re.IGNORECASE)
_URL_WWW_RE = re.compile(r"(?<![A-Za-z0-9@._-])www\.[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/[^\s<>\"'()（）\[\]【】]*)?", re.IGNORECASE)
_URL_SHORT_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9@._-])(?:b23\.tv|t\.cn|dwz\.cn|url\.cn|bit\.ly|tinyurl\.com|v\.douyin\.com|douyin\.com|bilibili\.com)/[^\s<>\"'()（）\[\]【】]+",
    re.IGNORECASE,
)
_SUBSTANTIVE_CHAR_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_NORM_COMPARE_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")

_RATE_LIMIT_CODES: frozenset[int] = frozenset({-509, -412, 412, -352, 21046, 21047})
_AUTH_CODES: frozenset[int] = frozenset({-101, -111})
_DM_CHANNELS: frozenset[str] = frozenset({"dm_poll", "dm_send", "bili_dm"})
_POLL_CHANNELS: frozenset[str] = frozenset({"comment_poll", "dm_poll"})


def _resolve_tz(tz_name: str = "Asia/Shanghai") -> Any:
    cleaned = str(tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        return ZoneInfo(cleaned)
    except Exception:
        pass
    if cleaned != "Asia/Shanghai":
        try:
            return ZoneInfo("Asia/Shanghai")
        except Exception:
            pass
    return timezone(timedelta(hours=8))


def parse_local_quiet_hours(spec: str) -> tuple[int, int] | None:
    """Parse `HH:MM-HH:MM` into `(start_minute, end_minute)` in `[0, 1439]`, or `None` when empty."""
    cleaned = str(spec or "").strip()
    if not cleaned:
        return None
    m = _QUIET_HOURS_RE.match(cleaned)
    if not m:
        raise ValueError("本地静默时段格式必须为 HH:MM-HH:MM（例如 01:30-07:30），或留空关闭")
    sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 23 and 0 <= em <= 59):
        raise ValueError("本地静默时段小时需在 00–23、分钟需在 00–59 范围内")
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min == end_min:
        raise ValueError("本地静默时段的开始与结束时间不能相同")
    return start_min, end_min


def validate_local_quiet_hours(spec: str) -> str:
    """Validate and canonicalize `local_quiet_hours` into `HH:MM-HH:MM` or `""`."""
    parsed = parse_local_quiet_hours(spec)
    if parsed is None:
        return ""
    s_min, e_min = parsed
    return f"{s_min // 60:02d}:{s_min % 60:02d}-{e_min // 60:02d}:{e_min % 60:02d}"


def normalize_request_path(url_or_path: str) -> str:
    """Extract normalized path without scheme, host, query params, or credentials."""
    raw = str(url_or_path or "").strip()
    if not raw:
        return "/"
    try:
        parsed = urlsplit(raw)
        path = parsed.path or "/"
    except ValueError:
        path = raw.split("?", 1)[0].split("#", 1)[0]
    path = "/" + path.lstrip("/")
    if len(path) > 120:
        path = path[:120]
    return path


def _normalize_for_similarity(text: str) -> str:
    return _NORM_COMPARE_RE.sub("", str(text or "").lower())


def compute_char_bigram_dice(text_a: str, text_b: str) -> float:
    """Compute character 2-gram Dice coefficient in `[0.0, 1.0]`."""
    a = _normalize_for_similarity(text_a)
    b = _normalize_for_similarity(text_b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ca = Counter(a[i : i + 2] for i in range(len(a) - 1))
    cb = Counter(b[i : i + 2] for i in range(len(b) - 1))
    overlap = sum(min(cnt, cb[bg]) for bg, cnt in ca.items() if bg in cb)
    total = (len(a) - 1) + (len(b) - 1)
    if total <= 0:
        return 0.0
    return round((2.0 * overlap) / float(total), 4)


def validate_outbound_comment(
    text: str,
    *,
    recent_texts: Sequence[str] = (),
    max_chars: int = 300,
    dice_threshold: float = OUTBOUND_DICE_THRESHOLD,
) -> dict[str, Any]:
    """Sanitize and validate an outbound Bilibili comment before posting.

    - Strips bare URLs (`http(s)://`, `www.`, short-link domains) to avoid Avalon link triggers.
    - Rejects empty or punctuation-only strings.
    - Rejects near-duplicate replies whose character 2-gram Dice similarity against
      `recent_texts` is `>= dice_threshold` (preventing repetition & `12051` errors).
    """
    raw = str(text or "").strip()
    stripped_urls: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if val:
            stripped_urls.append(val[:120])
        return " "

    cleaned = _URL_SCHEME_RE.sub(_collect, raw)
    cleaned = _URL_WWW_RE.sub(_collect, cleaned)
    cleaned = _URL_SHORT_DOMAIN_RE.sub(_collect, cleaned)
    cleaned = re.sub(r"[ \t\r\n]+", " ", cleaned).strip()

    if not cleaned or not _SUBSTANTIVE_CHAR_RE.search(cleaned):
        return {
            "ok": False,
            "text": "",
            "reason": "empty_or_punctuation_only" if not stripped_urls else "empty_after_url_strip",
            "stripped_urls": stripped_urls,
            "max_similarity": 0.0,
        }

    limit = max(20, int(max_chars or 300))
    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rstrip()

    max_sim = 0.0
    threshold = max(0.1, min(1.0, float(dice_threshold)))
    for prev in recent_texts or ():
        if not prev:
            continue
        sim = compute_char_bigram_dice(cleaned, str(prev))
        if sim > max_sim:
            max_sim = sim
        if sim >= threshold:
            return {
                "ok": False,
                "text": cleaned,
                "reason": f"duplicate_similarity:{sim:.2f}",
                "stripped_urls": stripped_urls,
                "max_similarity": round(max_sim, 4),
            }

    return {
        "ok": True,
        "text": cleaned,
        "reason": "",
        "stripped_urls": stripped_urls,
        "max_similarity": round(max_sim, 4),
    }


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


class BilibiliRiskHub:
    """Centralized account-level Bilibili risk control hub (100% Clean-Room)."""

    def __init__(
        self,
        *,
        store: Any | None = None,
        config: Any | None = None,
        alert_callback: Callable[[str, str, dict[str, Any]], Awaitable[Any] | Any] | None = None,
        tz_name: str = "Asia/Shanghai",
        clock: Callable[[], float] | None = None,
        mono_clock: Callable[[], float] | None = None,
    ) -> None:
        self.store = store
        self._alert_callback = alert_callback
        self.tz_name = str(tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
        self._clock = clock or time.time
        self._mono = mono_clock or time.monotonic

        # Configurable parameters (updated via `update_config`)
        self.auto_pause_on_risk: bool = True
        self.shadow_hidden_pause_threshold: int = 2
        self.write_max_per_minute: int = 8
        self.write_max_per_day: int = 60
        self.local_quiet_hours: str = ""
        if config is not None:
            self.update_config(config)

        # Shared account cooldown bus state
        self._account_cooldown_until: float = 0.0
        self._account_cooldown_reason: str = ""
        self._account_backoff_streak: int = 0
        self._last_risk_burst_ts: float = 0.0
        self._last_risk_event_ts: float = 0.0
        self._consecutive_risk_events: int = 0

        # Emergency read-only & Avalon shadow-hidden state
        self._emergency_read_only: bool = False
        self._emergency_reason: str = ""
        self._emergency_triggered_by: str = ""
        self._emergency_updated_at: float = 0.0
        self._shadow_hidden_streak: int = 0
        self._seen_shadow_hidden_keys: deque[str] = deque(maxlen=256)
        self._seen_shadow_hidden_set: set[str] = set()

        # Adaptive polling floors per channel (`step == 0` -> no raised floor)
        self._polling_floors: dict[str, dict[str, Any]] = {
            "comment_poll": {"step": 0, "floor_s": 0, "last_hit_at": 0.0, "last_relax_at": 0.0},
            "dm_poll": {"step": 0, "floor_s": 0, "last_hit_at": 0.0, "last_relax_at": 0.0},
        }

        # 5-minute request ring buffer: `(mono_ts, method, path)`
        self._request_ring: deque[tuple[float, str, str]] = deque(maxlen=1000)

        # Deduplicated owner alerts: `kind -> last_sent_ts`
        self._alert_last_sent: dict[str, float] = {}
        self._last_alert: dict[str, Any] = {"kind": "", "message": "", "at": 0.0}

    def set_alert_callback(
        self,
        callback: Callable[[str, str, dict[str, Any]], Awaitable[Any] | Any] | None,
    ) -> None:
        self._alert_callback = callback

    def update_config(self, config: Any) -> None:
        """Hot-reload risk thresholds from `BilibiliRiskConfig`, `WatchConfig`, or mapping."""
        if config is None:
            return
        if isinstance(config, Mapping):
            sub = config.get("bilibili_risk") if isinstance(config.get("bilibili_risk"), Mapping) else config
            auto_pause = sub.get("auto_pause_on_risk", self.auto_pause_on_risk)
            sh_thresh = sub.get("shadow_hidden_pause_threshold", self.shadow_hidden_pause_threshold)
            w_min = sub.get("write_max_per_minute", self.write_max_per_minute)
            w_day = sub.get("write_max_per_day", self.write_max_per_day)
            quiet = sub.get("local_quiet_hours", self.local_quiet_hours)
        else:
            risk_obj = getattr(config, "bilibili_risk", None) or config
            auto_pause = getattr(risk_obj, "auto_pause_on_risk", getattr(config, "bili_risk_auto_pause_on_risk", self.auto_pause_on_risk))
            sh_thresh = getattr(risk_obj, "shadow_hidden_pause_threshold", getattr(config, "bili_risk_shadow_hidden_pause_threshold", self.shadow_hidden_pause_threshold))
            w_min = getattr(risk_obj, "write_max_per_minute", getattr(config, "bili_risk_write_max_per_minute", self.write_max_per_minute))
            w_day = getattr(risk_obj, "write_max_per_day", getattr(config, "bili_risk_write_max_per_day", self.write_max_per_day))
            quiet = getattr(risk_obj, "local_quiet_hours", getattr(config, "bili_risk_local_quiet_hours", self.local_quiet_hours))

        self.auto_pause_on_risk = bool(auto_pause)
        self.shadow_hidden_pause_threshold = max(1, min(10, _safe_int(sh_thresh, 2)))
        self.write_max_per_minute = max(1, min(30, _safe_int(w_min, 8)))
        day_int = _safe_int(w_day, 60)
        self.write_max_per_day = -1 if day_int < 0 else max(1, day_int)
        try:
            self.local_quiet_hours = validate_local_quiet_hours(str(quiet or ""))
        except ValueError:
            self.local_quiet_hours = ""

    async def _store_get_pref(self, key: str, default: str = "") -> str:
        if self.store is None:
            return default
        getter = getattr(self.store, "get_ui_pref", None) or getattr(
            self.store, "get_ui_preference", None
        )
        if not callable(getter):
            return default
        val = getter(key, default)
        if inspect.isawaitable(val):
            val = await val
        return str(val if val is not None else default)

    async def _store_set_pref(self, key: str, value: str) -> None:
        if self.store is None:
            return
        setter = getattr(self.store, "set_ui_pref", None) or getattr(
            self.store, "set_ui_preference", None
        )
        if not callable(setter):
            return
        res = setter(key, value)
        if inspect.isawaitable(res):
            await res

    async def load_persisted_state(self) -> None:
        """Restore persisted emergency read-only, polling floors, and SQLite account cooldown."""
        if self.store is None:
            return
        try:
            raw_ro = await self._store_get_pref(EMERGENCY_RO_PREF_KEY, "")
            if raw_ro:
                obj = json.loads(str(raw_ro))
                if isinstance(obj, Mapping):
                    self._emergency_read_only = bool(obj.get("enabled", False))
                    self._emergency_reason = str(obj.get("reason") or "")[:200]
                    self._emergency_triggered_by = str(obj.get("triggered_by") or "")[:64]
                    self._emergency_updated_at = float(obj.get("updated_at") or 0.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Restoring emergency read-only preference skipped: %s", exc)

        try:
            raw_pf = await self._store_get_pref(POLLING_FLOOR_PREF_KEY, "")
            if raw_pf:
                obj = json.loads(str(raw_pf))
                if isinstance(obj, Mapping):
                    for ch in ("comment_poll", "dm_poll"):
                        entry = obj.get(ch)
                        if isinstance(entry, Mapping):
                            step = max(0, min(len(POLLING_FLOOR_STEPS_S), _safe_int(entry.get("step"), 0)))
                            floor_s = POLLING_FLOOR_STEPS_S[step - 1] if step > 0 else 0
                            self._polling_floors[ch] = {
                                "step": step,
                                "floor_s": floor_s,
                                "last_hit_at": float(entry.get("last_hit_at") or 0.0),
                                "last_relax_at": float(entry.get("last_relax_at") or 0.0),
                            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Restoring polling floor preference skipped: %s", exc)

        is_open = getattr(self.store, "is_circuit_open", None)
        if callable(is_open):
            try:
                res = await is_open(ACCOUNT_RISK_BREAKER_KEY)
                if isinstance(res, tuple) and len(res) >= 2 and res[0]:
                    now = float(self._clock())
                    if len(res) >= 3 and float(res[2] or 0.0) > 0.0:
                        self._account_cooldown_until = now + float(res[2])
                        self._account_cooldown_reason = str(res[1] or "")[:180]
                    else:
                        list_fn = getattr(self.store, "list_open_circuits", None)
                        if callable(list_fn):
                            for item in await list_fn() or ():
                                if str(item.get("key") or "") == ACCOUNT_RISK_BREAKER_KEY:
                                    rem_s = float(item.get("remaining_s") or 0.0)
                                    until = float(item.get("cooldown_until") or 0.0)
                                    if rem_s > 0.0:
                                        self._account_cooldown_until = now + rem_s
                                    elif until > now:
                                        self._account_cooldown_until = until
                                    self._account_cooldown_reason = str(item.get("reason") or res[1] or "")[:180]
                                    break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Restoring account risk breaker skipped: %s", exc)

    # ------------------------------------------------------------------
    # Emergency Read-Only Mode & Owner Alerts
    # ------------------------------------------------------------------

    def is_emergency_read_only(self) -> tuple[bool, str]:
        if self._emergency_read_only:
            return True, self._emergency_reason or "紧急只读模式已开启"
        return False, ""

    async def set_emergency_read_only(
        self,
        enabled: bool,
        *,
        reason: str = "",
        triggered_by: str = "manual",
        auto_triggered: bool = False,
    ) -> dict[str, Any]:
        now = float(self._clock())
        self._emergency_read_only = bool(enabled)
        self._emergency_reason = str(reason or "").strip()[:200] if enabled else ""
        self._emergency_triggered_by = (
            str(triggered_by or ("auto" if auto_triggered else "manual")).strip()[:64]
            if enabled
            else ""
        )
        self._emergency_updated_at = now
        if not enabled:
            self._shadow_hidden_streak = 0

        try:
            payload = json.dumps(
                {
                    "enabled": self._emergency_read_only,
                    "reason": self._emergency_reason,
                    "triggered_by": self._emergency_triggered_by,
                    "updated_at": self._emergency_updated_at,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            await self._store_set_pref(EMERGENCY_RO_PREF_KEY, payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Persisting emergency read-only state failed: %s", exc)

        logger.warning(
            "Bilibili emergency read-only mode %s (triggered_by=%s, reason=%s)",
            "ENABLED" if self._emergency_read_only else "DISABLED",
            self._emergency_triggered_by or "manual",
            self._emergency_reason or "cleared",
        )
        return {
            "emergency_read_only": self._emergency_read_only,
            "emergency_reason": self._emergency_reason,
            "emergency_triggered_by": self._emergency_triggered_by,
            "emergency_updated_at": self._emergency_updated_at,
        }

    async def _emit_alert(self, kind: str, message: str, meta: dict[str, Any] | None = None) -> bool:
        now = float(self._clock())
        last_at = self._alert_last_sent.get(kind, 0.0)
        if last_at > 0.0 and (now - last_at) < ALERT_DEDUP_WINDOW_S:
            return False
        self._alert_last_sent[kind] = now
        clean_msg = str(message or "").strip()[:300]
        self._last_alert = {"kind": kind, "message": clean_msg, "at": now}
        if callable(self._alert_callback):
            try:
                res = self._alert_callback(kind, clean_msg, dict(meta or {}))
                if inspect.isawaitable(res):
                    await res
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Bilibili risk owner alert callback failed (fail-open, kind=%s): %s", kind, exc)
        return True

    # ------------------------------------------------------------------
    # Shared Account Cooldown Bus (+ 10s Burst Merge) & Visibility Hooks
    # ------------------------------------------------------------------

    def is_cooling_down(self, channel: str = "") -> tuple[bool, float, str]:
        """Return `(cooling_down, remaining_seconds, reason)` for the shared account bus."""
        _ = channel
        now = float(self._clock())
        if self._account_cooldown_until > now:
            rem = round(self._account_cooldown_until - now, 1)
            return True, rem, self._account_cooldown_reason or "account_risk_cooldown"
        if self._account_cooldown_until > 0.0:
            self._account_cooldown_until = 0.0
            self._account_cooldown_reason = ""
        return False, 0.0, ""

    async def record_risk_event(
        self,
        source: str,
        code: int | str,
        *,
        detail: str = "",
        channel: str = "",
        is_write: bool = False,
    ) -> dict[str, Any]:
        """Record a Bilibili risk/rate-limit/captcha/auth event into the shared account bus."""
        now = float(self._clock())
        code_int = _safe_int(code, 0)
        eff_channel = str(channel or source or "").strip().lower()
        clean_detail = str(detail or "").strip()[:140]
        reason = f"{source}:code_{code_int}" + (f"({clean_detail})" if clean_detail else "")
        top_eps = self.top_recent_requests(window_s=RECENT_REQUEST_WINDOW_S, limit=8)

        cooldown_s = 0.0
        merged_burst = False
        auto_paused = False
        alert_sent = False

        if code_int in _RATE_LIMIT_CODES:
            if self._last_risk_burst_ts > 0.0 and (now - self._last_risk_burst_ts) <= BURST_MERGE_WINDOW_S:
                # Within 10s burst merge window: extend current step without double-escalating
                merged_burst = True
                idx = max(0, min(len(ACCOUNT_BACKOFF_STEPS_S) - 1, max(1, self._account_backoff_streak) - 1))
                cooldown_s = ACCOUNT_BACKOFF_STEPS_S[idx]
            else:
                if self._last_risk_event_ts > 0.0 and (now - self._last_risk_event_ts) >= BACKOFF_RESET_QUIET_S:
                    self._account_backoff_streak = 0
                self._account_backoff_streak += 1
                self._consecutive_risk_events += 1
                self._last_risk_burst_ts = now
                idx = max(0, min(len(ACCOUNT_BACKOFF_STEPS_S) - 1, self._account_backoff_streak - 1))
                cooldown_s = ACCOUNT_BACKOFF_STEPS_S[idx]
            if eff_channel in _DM_CHANNELS and cooldown_s < DM_INITIAL_BACKOFF_S:
                cooldown_s = DM_INITIAL_BACKOFF_S
            self._last_risk_event_ts = now

            # Raise adaptive polling floor for poll channels
            poll_ch = ""
            if eff_channel in _POLL_CHANNELS:
                poll_ch = eff_channel
            elif "dm" in eff_channel:
                poll_ch = "dm_poll"
            elif "comment" in eff_channel or "msgfeed" in eff_channel:
                poll_ch = "comment_poll"
            if poll_ch and not merged_burst:
                await self._raise_polling_floor(poll_ch, now=now)

            if top_eps:
                top_summary = ", ".join(f"{e['method']} {e['path']}x{e['count']}" for e in top_eps[:5])
                logger.warning(
                    "Bilibili account risk bus hit (%s, streak=%d, burst_merged=%s, cooldown=%.0fs) — recent 5m top: %s",
                    reason,
                    self._account_backoff_streak,
                    merged_burst,
                    cooldown_s,
                    top_summary,
                )
            if not merged_burst and self._consecutive_risk_events >= 3:
                alert_sent = await self._emit_alert(
                    "risk_burst",
                    f"B 站账号连续触发风控限流（{reason}，冷却 {int(cooldown_s)} 秒），已自动共享静默保护。",
                    {"code": code_int, "source": source, "cooldown_s": cooldown_s, "top_endpoints": top_eps[:5]},
                )

        elif code_int == 12015:
            cooldown_s = CAPTCHA_12015_COOLDOWN_S
            self._last_risk_event_ts = now
            self._consecutive_risk_events += 1
            if self.auto_pause_on_risk:
                await self.set_emergency_read_only(
                    True,
                    reason="触发 B 站评论验证码拦截 (12015)",
                    triggered_by="captcha_12015",
                    auto_triggered=True,
                )
                auto_paused = True
            alert_sent = await self._emit_alert(
                "captcha_12015",
                "B 站发评触发验证码拦截 (12015)，已自动切入紧急只读并冷却 30 分钟，请在控制台确认后再恢复读写。",
                {"code": 12015, "source": source, "auto_paused": auto_paused},
            )

        elif code_int in _AUTH_CODES:
            cooldown_s = AUTH_EXPIRED_COOLDOWN_S
            self._last_risk_event_ts = now
            alert_sent = await self._emit_alert(
                "auth_expired",
                f"B 站账号登录态失效 ({code_int})，已暂停写操作冷却 60 分钟，请前往控制台重新扫码登录。",
                {"code": code_int, "source": source},
            )

        if cooldown_s > 0.0:
            new_until = now + cooldown_s
            if new_until > self._account_cooldown_until:
                self._account_cooldown_until = new_until
                self._account_cooldown_reason = reason[:180]
            open_cb = getattr(self.store, "open_circuit", None) if self.store is not None else None
            if callable(open_cb):
                try:
                    await open_cb(
                        ACCOUNT_RISK_BREAKER_KEY,
                        reason=self._account_cooldown_reason,
                        cooldown_seconds=max(1, int(self._account_cooldown_until - now)),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Persisting account risk circuit failed: %s", exc)

        return {
            "cooldown_s": cooldown_s,
            "merged_burst": merged_burst,
            "backoff_streak": self._account_backoff_streak,
            "auto_paused": auto_paused,
            "alert_sent": alert_sent,
            "is_write": bool(is_write),
            "top_endpoints": top_eps,
        }

    def record_healthy_call(self) -> None:
        """Reset consecutive non-burst risk alert counter after a clean Bilibili response."""
        self._consecutive_risk_events = 0

    async def record_visibility_outcome(
        self,
        status: str,
        *,
        source: str = "comment_interact",
        remote_state: int | None = None,
        bvid: str = "",
        rpid: int | str = 0,
        dedup_key: str = "",
    ) -> dict[str, Any]:
        """Track consecutive `shadow_hidden (state=17)` outcomes and auto-pause when threshold hit."""
        norm = str(status or "").strip().lower()
        auto_paused = False
        alert_sent = False
        deduplicated = False

        rpid_int = _safe_int(rpid, 0)
        eff_key = str(dedup_key or "").strip()[:120]
        if not eff_key and rpid_int > 0:
            eff_key = f"{str(source or 'comment').strip().lower()}:{rpid_int}"

        if norm == "visible":
            self._shadow_hidden_streak = 0
        elif norm == "shadow_hidden" or remote_state == 17:
            if eff_key and eff_key in self._seen_shadow_hidden_set:
                deduplicated = True
            else:
                if eff_key:
                    if len(self._seen_shadow_hidden_keys) == self._seen_shadow_hidden_keys.maxlen:
                        evicted = self._seen_shadow_hidden_keys.popleft()
                        self._seen_shadow_hidden_set.discard(evicted)
                    self._seen_shadow_hidden_keys.append(eff_key)
                    self._seen_shadow_hidden_set.add(eff_key)
                self._shadow_hidden_streak += 1
                if self.auto_pause_on_risk and self._shadow_hidden_streak >= self.shadow_hidden_pause_threshold:
                    reason = (
                        f"连续 {self._shadow_hidden_streak} 条 B 站评论被判仅自己可见"
                        + (f" (state={remote_state})" if remote_state is not None else "")
                    )
                    await self.set_emergency_read_only(
                        True,
                        reason=reason,
                        triggered_by="shadow_hidden",
                        auto_triggered=True,
                    )
                    auto_paused = True
                    alert_sent = await self._emit_alert(
                        "shadow_hidden_streak",
                        f"{reason}（来源：{source}），已自动切入紧急只读暂停外发评论/私信，看片与读取不受影响。",
                        {
                            "source": source,
                            "shadow_hidden_streak": self._shadow_hidden_streak,
                            "remote_state": remote_state,
                            "bvid": str(bvid or "")[:32],
                        },
                    )

        return {
            "shadow_hidden_streak": self._shadow_hidden_streak,
            "threshold": self.shadow_hidden_pause_threshold,
            "auto_paused": auto_paused,
            "alert_sent": alert_sent,
            "deduplicated": deduplicated,
        }

    # ------------------------------------------------------------------
    # Adaptive Polling Floor Ladder (8 steps: 60..1800s)
    # ------------------------------------------------------------------

    async def _persist_polling_floors(self) -> None:
        try:
            await self._store_set_pref(
                POLLING_FLOOR_PREF_KEY,
                json.dumps(self._polling_floors, ensure_ascii=False, separators=(",", ":")),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Persisting polling floors failed: %s", exc)

    async def _raise_polling_floor(self, channel: str, *, now: float | None = None) -> int:
        ch = "dm_poll" if "dm" in str(channel or "").lower() else "comment_poll"
        ts = float(self._clock()) if now is None else float(now)
        slot = self._polling_floors.setdefault(
            ch, {"step": 0, "floor_s": 0, "last_hit_at": 0.0, "last_relax_at": 0.0}
        )
        next_step = min(len(POLLING_FLOOR_STEPS_S), int(slot["step"]) + 1)
        slot["step"] = next_step
        slot["floor_s"] = POLLING_FLOOR_STEPS_S[next_step - 1]
        slot["last_hit_at"] = ts
        slot["last_relax_at"] = ts
        await self._persist_polling_floors()
        return int(slot["floor_s"])

    def effective_poll_interval(self, channel: str, base_seconds: float) -> float:
        """Return `max(base_seconds, current_adaptive_floor)` for `comment_poll` or `dm_poll`."""
        ch = "dm_poll" if "dm" in str(channel or "").lower() else "comment_poll"
        slot = self._polling_floors.get(ch) or {}
        floor_s = int(slot.get("floor_s") or 0)
        return float(max(float(base_seconds), float(floor_s)))

    async def maybe_relax_polling_floor(self, channel: str) -> int:
        """Relax polling floor down by 1 step after 6 continuous hours (`21600s`) without rate-limit hits."""
        ch = "dm_poll" if "dm" in str(channel or "").lower() else "comment_poll"
        slot = self._polling_floors.get(ch)
        if not slot or int(slot.get("step") or 0) <= 0:
            return 0
        now = float(self._clock())
        ref_ts = max(float(slot.get("last_hit_at") or 0.0), float(slot.get("last_relax_at") or 0.0))
        if ref_ts > 0.0 and (now - ref_ts) >= POLLING_RELAX_WINDOW_S:
            new_step = max(0, int(slot["step"]) - 1)
            slot["step"] = new_step
            slot["floor_s"] = POLLING_FLOOR_STEPS_S[new_step - 1] if new_step > 0 else 0
            slot["last_relax_at"] = now
            await self._persist_polling_floors()
        return int(slot["floor_s"])

    # ------------------------------------------------------------------
    # 5-Minute Request Ring Buffer Attribution
    # ------------------------------------------------------------------

    def record_request(self, method: str, url_or_path: str) -> None:
        m = str(method or "GET").strip().upper()[:12] or "GET"
        p = normalize_request_path(url_or_path)
        self._request_ring.append((float(self._mono()), m, p))

    def top_recent_requests(
        self,
        *,
        window_s: float = RECENT_REQUEST_WINDOW_S,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        now_m = float(self._mono())
        cutoff = now_m - max(1.0, float(window_s))
        while self._request_ring and self._request_ring[0][0] < cutoff:
            self._request_ring.popleft()
        counts: Counter[tuple[str, str]] = Counter()
        for ts, method, path in self._request_ring:
            if ts >= cutoff:
                counts[(method, path)] += 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1], kv[0][0]))
        return [
            {"method": m, "path": p, "count": int(c)}
            for (m, p), c in ranked[: max(1, int(limit))]
        ]

    # ------------------------------------------------------------------
    # Outbound Comment Validation Proxy & Local Quiet Hours
    # ------------------------------------------------------------------

    @staticmethod
    def validate_outbound_comment(
        text: str,
        *,
        recent_texts: Sequence[str] = (),
        max_chars: int = 300,
        dice_threshold: float = OUTBOUND_DICE_THRESHOLD,
    ) -> dict[str, Any]:
        return validate_outbound_comment(
            text,
            recent_texts=recent_texts,
            max_chars=max_chars,
            dice_threshold=dice_threshold,
        )

    def is_local_quiet_hours(self, now: datetime | float | None = None) -> tuple[bool, str]:
        """Return `(in_quiet_hours, window_str)` for standalone mode (supports overnight windows)."""
        if not self.local_quiet_hours:
            return False, ""
        try:
            parsed = parse_local_quiet_hours(self.local_quiet_hours)
        except ValueError:
            return False, ""
        if parsed is None:
            return False, ""
        start_min, end_min = parsed
        tz = _resolve_tz(self.tz_name)
        if isinstance(now, datetime):
            dt = now.astimezone(tz) if now.tzinfo is not None else now.replace(tzinfo=tz)
        elif isinstance(now, (int, float)):
            dt = datetime.fromtimestamp(float(now), tz=tz)
        else:
            dt = datetime.fromtimestamp(float(self._clock()), tz=tz)
        cur_min = dt.hour * 60 + dt.minute
        if start_min < end_min:
            active = start_min <= cur_min < end_min
        else:
            # Overnight window, e.g. 23:30-07:00
            active = cur_min >= start_min or cur_min < end_min
        return active, (self.local_quiet_hours if active else "")

    # ------------------------------------------------------------------
    # Reset & Unified Snapshot Projection for `GET /status`
    # ------------------------------------------------------------------

    async def reset_all(self, *, clear_emergency_read_only: bool = False) -> dict[str, Any]:
        """Clear shared account cooldown bus, streaks, and adaptive polling floors."""
        self._account_cooldown_until = 0.0
        self._account_cooldown_reason = ""
        self._account_backoff_streak = 0
        self._last_risk_burst_ts = 0.0
        self._last_risk_event_ts = 0.0
        self._consecutive_risk_events = 0
        self._shadow_hidden_streak = 0
        self._seen_shadow_hidden_keys.clear()
        self._seen_shadow_hidden_set.clear()
        for ch in ("comment_poll", "dm_poll"):
            self._polling_floors[ch] = {"step": 0, "floor_s": 0, "last_hit_at": 0.0, "last_relax_at": 0.0}
        await self._persist_polling_floors()

        reset_cb = getattr(self.store, "reset_circuit", None) if self.store is not None else None
        if callable(reset_cb):
            try:
                await reset_cb(ACCOUNT_RISK_BREAKER_KEY)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Resetting account risk circuit failed: %s", exc)

        if clear_emergency_read_only and self._emergency_read_only:
            await self.set_emergency_read_only(False, reason="", triggered_by="reset")

        return {"cleared": True, "emergency_read_only": self._emergency_read_only}

    async def get_snapshot(
        self,
        *,
        store: Any | None = None,
        comment_client: Any | None = None,
        http_client: Any | None = None,
        dm_adapter: Any | None = None,
    ) -> dict[str, Any]:
        """Build the locked `bili_risk` projection for `GET /status`."""
        eff_store = store or self.store
        now = float(self._clock())
        cooling, acct_rem_s, acct_reason = self.is_cooling_down()
        in_quiet, _ = self.is_local_quiet_hours(now)

        # Polling floors projection
        pf_out: dict[str, dict[str, Any]] = {}
        for ch in ("comment_poll", "dm_poll"):
            slot = self._polling_floors.get(ch) or {}
            step = int(slot.get("step") or 0)
            floor_s = int(slot.get("floor_s") or 0)
            ref_ts = max(float(slot.get("last_hit_at") or 0.0), float(slot.get("last_relax_at") or 0.0))
            clean_h = round(max(0.0, now - ref_ts) / 3600.0, 2) if (step > 0 and ref_ts > 0.0) else 0.0
            pf_out[ch] = {"floor_s": floor_s, "step": step, "clean_hours": clean_h}

        # Global write budget projection from SQLite
        write_budget = {
            "minute_used": 0,
            "minute_limit": self.write_max_per_minute,
            "day_used": 0,
            "day_limit": self.write_max_per_day,
        }
        budget_fn = getattr(eff_store, "get_bili_write_budget_snapshot", None) if eff_store is not None else None
        if callable(budget_fn):
            try:
                snap = await budget_fn(
                    max_per_minute=self.write_max_per_minute,
                    max_per_day=self.write_max_per_day,
                    tz_name=self.tz_name,
                )
                if isinstance(snap, Mapping):
                    write_budget = {
                        "minute_used": int(snap.get("minute_used", 0) or 0),
                        "minute_limit": int(snap.get("minute_limit", self.write_max_per_minute)),
                        "day_used": int(snap.get("day_used", 0) or 0),
                        "day_limit": int(snap.get("day_limit", self.write_max_per_day)),
                    }
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Reading bili_write_budget snapshot failed: %s", exc)

        # Collect active cooldowns across all 4 layers
        active_cooldowns: list[dict[str, Any]] = []
        if cooling:
            active_cooldowns.append(
                {
                    "layer": "account_bus",
                    "key": ACCOUNT_RISK_BREAKER_KEY,
                    "label": "B 站账号共享风控总线",
                    "remaining_s": round(acct_rem_s, 1),
                    "reason": acct_reason,
                }
            )

        # Layer 2: HTTP EndpointRiskGate
        risk_gate = getattr(http_client, "risk_gate", None) if http_client is not None else None
        gate_snap_fn = getattr(risk_gate, "snapshot", None) or getattr(risk_gate, "status", None)
        if callable(gate_snap_fn):
            try:
                g_map = gate_snap_fn()
                if isinstance(g_map, Mapping):
                    for g_key, g_val in g_map.items():
                        if isinstance(g_val, Mapping) and float(g_val.get("remaining_s", 0.0) or 0.0) > 0.0:
                            active_cooldowns.append(
                                {
                                    "layer": "http_endpoint_gate",
                                    "key": f"http:{g_key}",
                                    "label": f"读接口分组 · {g_key}",
                                    "remaining_s": round(float(g_val["remaining_s"]), 1),
                                    "reason": f"strikes={int(g_val.get('strikes', 0) or 0)}",
                                }
                            )
            except Exception:
                pass

        # Layer 3: Comment client endpoint cooldowns
        cc_snap_fn = getattr(comment_client, "snapshot_cooldowns", None) if comment_client is not None else None
        if callable(cc_snap_fn):
            try:
                c_list = cc_snap_fn()
                if isinstance(c_list, list):
                    for item in c_list:
                        if isinstance(item, Mapping) and float(item.get("remaining_s", 0.0) or 0.0) > 0.0:
                            ep = str(item.get("key") or item.get("endpoint") or "comment")
                            active_cooldowns.append(
                                {
                                    "layer": "comment_client",
                                    "key": f"comment:{ep}",
                                    "label": f"评论接口 · {ep}",
                                    "remaining_s": round(float(item["remaining_s"]), 1),
                                    "reason": str(item.get("reason") or ""),
                                }
                            )
            except Exception:
                pass

        # Layer 4: DM adapter rate-limit cooldown
        if dm_adapter is not None:
            dm_snap_fn = getattr(dm_adapter, "snapshot_rate_limit", None)
            if callable(dm_snap_fn):
                try:
                    dm_info = dm_snap_fn()
                    if isinstance(dm_info, Mapping) and float(dm_info.get("remaining_s", 0.0) or 0.0) > 0.0:
                        active_cooldowns.append(
                            {
                                "layer": "dm_adapter",
                                "key": "dm_adapter:rate_limit",
                                "label": "B 站私信适配器",
                                "remaining_s": round(float(dm_info["remaining_s"]), 1),
                                "reason": str(dm_info.get("reason") or "dm_rate_limited"),
                            }
                        )
                except Exception:
                    pass

        return {
            "emergency_read_only": self._emergency_read_only,
            "emergency_reason": self._emergency_reason,
            "emergency_triggered_by": self._emergency_triggered_by,
            "emergency_updated_at": self._emergency_updated_at,
            "account_cooldown_remaining_s": round(acct_rem_s, 1) if cooling else 0.0,
            "account_cooldown_reason": acct_reason if cooling else "",
            "account_backoff_streak": self._account_backoff_streak,
            "shadow_hidden_streak": self._shadow_hidden_streak,
            "shadow_hidden_threshold": self.shadow_hidden_pause_threshold,
            "auto_pause_on_risk": self.auto_pause_on_risk,
            "local_quiet_hours": self.local_quiet_hours,
            "in_local_quiet_hours": in_quiet,
            "polling_floors": pf_out,
            "write_budget": write_budget,
            "active_cooldowns": active_cooldowns,
            "recent_top_endpoints": self.top_recent_requests(window_s=RECENT_REQUEST_WINDOW_S, limit=8),
            "last_alert": dict(self._last_alert),
        }


__all__ = [
    "ACCOUNT_BACKOFF_STEPS_S",
    "ACCOUNT_RISK_BREAKER_KEY",
    "ALERT_DEDUP_WINDOW_S",
    "AUTH_EXPIRED_COOLDOWN_S",
    "BACKOFF_RESET_QUIET_S",
    "BURST_MERGE_WINDOW_S",
    "CAPTCHA_12015_COOLDOWN_S",
    "DM_INITIAL_BACKOFF_S",
    "EMERGENCY_RO_PREF_KEY",
    "OUTBOUND_DICE_THRESHOLD",
    "POLLING_FLOOR_PREF_KEY",
    "POLLING_FLOOR_STEPS_S",
    "POLLING_RELAX_WINDOW_S",
    "RECENT_REQUEST_WINDOW_S",
    "BilibiliRiskHub",
    "compute_char_bigram_dice",
    "normalize_request_path",
    "parse_local_quiet_hours",
    "validate_local_quiet_hours",
    "validate_outbound_comment",
]
