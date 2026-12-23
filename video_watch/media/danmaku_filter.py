"""Pure, zero-dependency high-SNR danmaku purifier for video understanding prompts."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# Matches optional leading timestamp prefixes like "[01:23] text" or "[1:02:03] text".
_LEADING_TS_RE = re.compile(
    r"^\s*\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.\d+)?\]\s*(.+?)\s*$"
)

# Pure digits/symbols (e.g., "666", "2333", "11111", "!!!", "???").
_PURE_NUM_OR_SYMBOL_RE = re.compile(r"^[\d\s\W_]+$", re.UNICODE)

# Repeated multi-char phrase collapse (e.g., "梦开始的地方梦开始的地方" -> "梦开始的地方").
_REPEATED_PHRASE_RE = re.compile(
    r"(.{2,}?)(?:[\s,，!！。\.?？~～、·]*\1){1,}",
    re.UNICODE,
)

# Excessive single-character elongation (e.g., "啊啊啊啊啊啊" -> "啊啊啊").
_LONG_CHAR_RUN_RE = re.compile(r"([^\W\d_])\1{3,}", re.UNICODE)

# Laughter patterns normalized to a single canonical bucket "哈哈哈".
_LAUGH_RE = re.compile(
    r"^(?:"
    r"哈{2,}"
    r"|(?:ha){2,}h*"
    r"|h{3,}"
    r"|w{3,}"
    r"|233+"
    r"|嘿{3,}"
    r"|嘻{3,}"
    r"|噗哈+"
    r"|xswl"
    r")$",
    re.IGNORECASE,
)

# Low-signal chatter patterns dropped when high-volume (> 200 items).
# Genuine fan appreciation / rewatch signals ("二刷", "三刷", "回来重温", "完结撒花") are
# intentionally preserved so frequency clustering compresses them (e.g. `回来重温×38`).
_LOW_SIGNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Check-in / front-row / arrival spam
    re.compile(
        r"^(?:(?:每日|日常|今日)?(?:打卡|签到|报到|报道|前排|第一|第二|第三|沙发|板凳|地板|占座|来了|来啦|我来了|刚来|热乎的?|新鲜的?|火钳刘明|火前留名|路过|围观|冒泡|报数|已阅)(?:围观|打卡|签到|报到|占座|报数|留名|名)?)$"
    ),
    # Archaeology / year-check spam
    re.compile(
        r"(?:考古|几年了|还有人吗|还有人看吗|还有人在吗|还在看吗|20\d{2}年?还有人|20\d{2}打卡|20\d{2}签到)"
    ),
    # Timestamp-jump / generic sign-off spam
    re.compile(
        r"^(?:(?:感谢)?(?:空降|指路)(?:成功|失败|[\d:：分秒\.]{0,8})|乾杯|干杯|合影(?:留念)?|留念|下次一定|白嫖|已?三连|一键三连|催更|投币|点赞|收藏)$"
    ),
    # Pure number chatter like 666, 2333, 999, 111
    re.compile(r"^(?:6+|233+|1+|9+|8+|7+|5+|0+)$"),
)

# Characters stripped from edges / ignored when computing Jaccard similarity.
_TRIM_PUNCT = " \t\r\n!！?？。.,，、;；:：~～…·-_—()（）[]【】<>《》\"'“”‘’"
_STRIP_FOR_SIM_RE = re.compile(r"[\s\W_]+", re.UNICODE)

_HIGH_VOLUME_THRESHOLD = 200
_WINDOW_SECONDS = 30
_MAX_PEAK_WINDOWS = 3
_TOP_LINES_PER_WINDOW = 4
_MAX_GLOBAL_EXTRA_LINES = 5
_SHORT_MERGE_MAX_LEN = 12
_SHORT_JACCARD_THRESHOLD = 0.6


@dataclass(slots=True)
class _ParsedEntry:
    timestamp_s: float | None
    raw_text: str
    norm_text: str
    order: int


@dataclass(slots=True)
class _MergedBucket:
    canonical: str
    sim_chars: frozenset[str]
    count: int
    first_order: int


def _format_mmss(seconds: float) -> str:
    sec = max(0, int(seconds))
    mins, rem = divmod(sec, 60)
    return f"{mins:02d}:{rem:02d}"


def _extract_entry(item: Any) -> tuple[float | None, str]:
    """Extract `(timestamp_s | None, raw_text)` from a string, tuple, dict, or object."""
    if item is None:
        return None, ""

    if isinstance(item, str):
        s = item.strip()
        if not s:
            return None, ""
        m = _LEADING_TS_RE.match(s)
        if m:
            hrs = int(m.group(1) or 0)
            mins = int(m.group(2))
            secs = int(m.group(3))
            return float(hrs * 3600 + mins * 60 + secs), m.group(4).strip()
        return None, s

    if isinstance(item, (tuple, list)) and len(item) >= 2:
        first, second = item[0], item[1]
        ts: float | None = None
        text = ""
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            ts = max(0.0, float(first))
            text = str(second or "").strip()
        elif isinstance(second, (int, float)) and not isinstance(second, bool):
            ts = max(0.0, float(second))
            text = str(first or "").strip()
        else:
            try:
                ts = max(0.0, float(first))
                text = str(second or "").strip()
            except (TypeError, ValueError):
                text = str(first or "").strip()
        return ts, text

    if isinstance(item, Mapping):
        raw_ts = item.get("timestamp_s", item.get("time", item.get("at", item.get("ts"))))
        ts_val: float | None = None
        if raw_ts is not None and not isinstance(raw_ts, bool):
            try:
                ts_val = max(0.0, float(raw_ts))
            except (TypeError, ValueError):
                ts_val = None
        text = str(item.get("text") or item.get("content") or "").strip()
        return ts_val, text

    # Generic object with attributes like `.timestamp_s`/`.time`/`.at` and `.text`/`.content`
    text_attr = getattr(item, "text", None)
    if text_attr is None:
        text_attr = getattr(item, "content", None)
    if text_attr is not None:
        ts_val = None
        for attr in ("timestamp_s", "timestamp", "time", "at", "sec"):
            raw_ts = getattr(item, attr, None)
            if raw_ts is not None and not isinstance(raw_ts, bool):
                try:
                    ts_val = max(0.0, float(raw_ts))
                    break
                except (TypeError, ValueError):
                    continue
        return ts_val, str(text_attr).strip()

    return None, str(item).strip()


def _basic_clean(text: str) -> str:
    """Normalize unicode width, whitespace, case, and edge punctuation."""
    s = unicodedata.normalize("NFKC", text or "")
    s = " ".join(s.split()).strip()
    s = s.strip(_TRIM_PUNCT)
    return s.lower()


def _is_low_signal_chatter(cleaned: str) -> bool:
    """Return True if a cleaned danmaku line is generic low-SNR chatter."""
    if not cleaned:
        return True
    if _PURE_NUM_OR_SYMBOL_RE.match(cleaned):
        return True
    compact = re.sub(r"[\s\W_]+", "", cleaned, flags=re.UNICODE)
    if not compact:
        return True
    if _PURE_NUM_OR_SYMBOL_RE.match(compact):
        return True
    collapsed_compact = _REPEATED_PHRASE_RE.sub(r"\1", compact)
    for cand in (compact, collapsed_compact):
        for pat in _LOW_SIGNAL_PATTERNS:
            if pat.search(cand):
                return True
    return False


def normalize_danmaku_text(text: str) -> str:
    """Normalize punctuation/case, collapse repeated phrases, and group laughs."""
    cleaned = _basic_clean(text)
    if not cleaned:
        return ""

    # Group pure laugh variants first ("哈哈哈" / "hhh" / "www" / "233" -> "哈哈哈").
    compact = re.sub(r"[\s\W_]+", "", cleaned, flags=re.UNICODE)
    if compact and _LAUGH_RE.match(compact):
        return "哈哈哈"

    # Collapse repeated multi-character phrases (e.g. "梦开始的地方梦开始的地方" -> "梦开始的地方").
    prev = None
    collapsed = cleaned
    while prev != collapsed:
        prev = collapsed
        collapsed = _REPEATED_PHRASE_RE.sub(r"\1", collapsed)

    # Collapse long runs of the same single character (e.g. "啊啊啊啊啊" -> "啊啊啊").
    collapsed = _LONG_CHAR_RUN_RE.sub(r"\1\1\1", collapsed)
    collapsed = collapsed.strip(_TRIM_PUNCT).strip()

    # Re-check laugh after collapsing repeated substrings (e.g. "哈哈哈哈" -> "哈哈" -> "哈哈哈").
    compact_after = re.sub(r"[\s\W_]+", "", collapsed, flags=re.UNICODE)
    if compact_after and _LAUGH_RE.match(compact_after):
        return "哈哈哈"

    return collapsed


def _sim_charset(text: str) -> frozenset[str]:
    stripped = _STRIP_FOR_SIM_RE.sub("", text)
    return frozenset(stripped)


def char_jaccard(a: str, b: str) -> float:
    """Compute character-set Jaccard similarity between two normalized strings."""
    set_a = _sim_charset(a)
    set_b = _sim_charset(b)
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0


def _merge_lines(entries: list[_ParsedEntry]) -> list[_MergedBucket]:
    """Count exact duplicates and merge short near-duplicate lines (len <= 12, Jaccard >= 0.6)."""
    exact_counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for entry in entries:
        key = entry.norm_text
        if not key:
            continue
        exact_counts[key] = exact_counts.get(key, 0) + 1
        if key not in first_seen:
            first_seen[key] = entry.order

    # Process highest-frequency lines first (shorter core stems break ties so concise forms become canonical).
    ordered_keys = sorted(
        exact_counts.keys(),
        key=lambda k: (-exact_counts[k], len(k), first_seen[k]),
    )

    buckets: list[_MergedBucket] = []
    for key in ordered_keys:
        cnt = exact_counts[key]
        order = first_seen[key]
        cset = _sim_charset(key)
        merged = False
        if len(key) <= _SHORT_MERGE_MAX_LEN and cset:
            for bucket in buckets:
                if len(bucket.canonical) <= _SHORT_MERGE_MAX_LEN and bucket.sim_chars:
                    union_len = len(cset | bucket.sim_chars)
                    if union_len > 0 and (len(cset & bucket.sim_chars) / union_len) >= _SHORT_JACCARD_THRESHOLD:
                        bucket.count += cnt
                        if order < bucket.first_order:
                            bucket.first_order = order
                        merged = True
                        break
        if not merged:
            buckets.append(
                _MergedBucket(
                    canonical=key,
                    sim_chars=cset,
                    count=cnt,
                    first_order=order,
                )
            )

    buckets.sort(key=lambda b: (-b.count, b.first_order))
    return buckets


def _bucket_matches_shown(bucket: _MergedBucket, shown: list[_MergedBucket]) -> bool:
    for prev in shown:
        if bucket.canonical == prev.canonical:
            return True
        if (
            len(bucket.canonical) <= _SHORT_MERGE_MAX_LEN
            and len(prev.canonical) <= _SHORT_MERGE_MAX_LEN
            and bucket.sim_chars
            and prev.sim_chars
        ):
            union_len = len(bucket.sim_chars | prev.sim_chars)
            if union_len > 0 and (len(bucket.sim_chars & prev.sim_chars) / union_len) >= _SHORT_JACCARD_THRESHOLD:
                return True
    return False


def _format_bucket(bucket: _MergedBucket) -> str:
    if bucket.count > 1:
        return f"{bucket.canonical}×{bucket.count}"
    return bucket.canonical


def _join_within_cap(lines: list[str], max_chars: int) -> str:
    """Join lines cleanly without exceeding `max_chars`."""
    cap = max(1, int(max_chars))
    out: list[str] = []
    used = 0
    for line in lines:
        if not line:
            continue
        sep_len = 1 if out else 0
        if used + sep_len + len(line) <= cap:
            out.append(line)
            used += sep_len + len(line)
        else:
            remaining = cap - used - sep_len
            if not out:
                return (line[: max(1, cap - 1)].rstrip() + "…") if cap > 1 else line[:1]
            if remaining >= 10:
                out.append(line[: remaining - 1].rstrip() + "…")
            break
    return "\n".join(out)


def purify_danmaku(
    items: Iterable[Any],
    *,
    max_chars: int = 600,
) -> str:
    """Purify raw or timestamped danmaku into a compact, high-SNR summary block.

    - Accepts raw strings (including ``"[MM:SS] text"``), ``(timestamp_s, text)`` tuples,
      mappings, or objects with timestamp/text attributes.
    - When ``len(items) > 200``, filters out low-signal chatter (pure numbers like
      ``666``/``233``, check-ins like 打卡/签到/前排/来了, archaeology like 考古/几年了,
      and generic sign-offs like 空降/指路/乾杯/合影).
    - Normalizes punctuation/case, collapses repeated phrases, groups laughs into ``哈哈哈``,
      and merges short near-duplicate lines (``len <= 12``, char Jaccard ``>= 0.6``).
    - When timestamps exist, partitions into 30s windows, picks up to 3 non-adjacent
      highest-density peak windows (``[MM:SS-MM:SS]`` + top 4 lines each) plus up to 5
      overall most-repeated lines not yet shown.
    - Caps output cleanly at ``max_chars`` (default 600).
    """
    raw_list = list(items or ())
    if not raw_list or max_chars <= 0:
        return ""

    high_volume = len(raw_list) > _HIGH_VOLUME_THRESHOLD
    parsed: list[_ParsedEntry] = []
    for idx, raw_item in enumerate(raw_list):
        ts, raw_text = _extract_entry(raw_item)
        if not raw_text:
            continue
        cleaned = _basic_clean(raw_text)
        if not cleaned:
            continue
        if high_volume and _is_low_signal_chatter(cleaned):
            continue
        norm = normalize_danmaku_text(raw_text)
        if not norm:
            continue
        parsed.append(
            _ParsedEntry(
                timestamp_s=ts,
                raw_text=raw_text,
                norm_text=norm,
                order=idx,
            )
        )

    if not parsed:
        return ""

    timed_entries = [e for e in parsed if e.timestamp_s is not None]
    output_lines: list[str] = []

    if timed_entries:
        # Group timed entries into 30s windows.
        windows: dict[int, list[_ParsedEntry]] = {}
        for entry in timed_entries:
            assert entry.timestamp_s is not None
            win_idx = int(entry.timestamp_s // _WINDOW_SECONDS)
            windows.setdefault(win_idx, []).append(entry)

        # Pick up to 3 non-adjacent highest-density peak windows.
        ranked_windows = sorted(
            windows.keys(),
            key=lambda w: (-len(windows[w]), w),
        )
        picked_windows: list[int] = []
        for w in ranked_windows:
            if all(abs(w - chosen) > 1 for chosen in picked_windows):
                picked_windows.append(w)
                if len(picked_windows) >= _MAX_PEAK_WINDOWS:
                    break
        picked_windows.sort()

        shown_buckets: list[_MergedBucket] = []
        for w in picked_windows:
            start_label = _format_mmss(w * _WINDOW_SECONDS)
            end_label = _format_mmss((w + 1) * _WINDOW_SECONDS)
            win_buckets = _merge_lines(windows[w])[:_TOP_LINES_PER_WINDOW]
            if not win_buckets:
                continue
            shown_buckets.extend(win_buckets)
            rendered = " / ".join(_format_bucket(b) for b in win_buckets)
            output_lines.append(f"[{start_label}-{end_label}] {rendered}")

        # Add up to 5 overall most-repeated lines not yet shown in peak windows.
        global_buckets = _merge_lines(parsed)
        extra_buckets: list[_MergedBucket] = []
        for bucket in global_buckets:
            if bucket.count < 2:
                continue
            if _bucket_matches_shown(bucket, shown_buckets):
                continue
            extra_buckets.append(bucket)
            shown_buckets.append(bucket)
            if len(extra_buckets) >= _MAX_GLOBAL_EXTRA_LINES:
                break

        if extra_buckets:
            rendered_extra = " / ".join(_format_bucket(b) for b in extra_buckets)
            output_lines.append(f"[全片高频] {rendered_extra}")
    else:
        # Untimed mode: merge & render top lines concisely.
        global_buckets = _merge_lines(parsed)
        for bucket in global_buckets[:18]:
            output_lines.append(f"- {_format_bucket(bucket)}")

    return _join_within_cap(output_lines, max_chars=max_chars)
