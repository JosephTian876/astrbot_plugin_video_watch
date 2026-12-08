"""Bilibili sponsored ad-read segment detector and stripper for transcripts/subtitles."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

# Leading timestamp pattern on subtitle lines like "[01:23] ..."
_TS_PREFIX_RE = re.compile(r"^\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s*")

# Sentence & clause splitters for unpunctuated or single-paragraph STT transcripts.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，、；,;])\s*")

# Video titles about ads/marketing/reviews bypass ad stripping so genuine review content is never misclassified.
_EXEMPT_TOPIC_TITLE_KEYWORDS: tuple[str, ...] = ("广告", "营销", "推广", "测评")

# Strong markers indicating explicit sponsored ad-reads / purchase CTAs on Bilibili.
_STRONG_AD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("蓝链", re.compile(r"蓝链|蓝色链接|小蓝链")),
    ("置顶评论领券", re.compile(r"置顶评论.{0,8}(?:领券|链接|下单|购买|福利|优惠)|评论区置顶.{0,8}(?:链接|领券|下单)")),
    ("评论区链接", re.compile(r"(?:评论区|简介区?|下方|左下角|置顶).{0,6}(?:链接|蓝链|领券|购买|下单|下载|商品)")),
    ("点击下方链接购买", re.compile(r"(?:点击|戳|点开).{0,6}(?:下方|评论区|置顶|左下角|简介).{0,8}(?:链接|购买|下单|领券|下载|查看)")),
    ("赞助声明", re.compile(r"(?:本(?:期|次)?视频|本期内容|今天(?:这期)?视频).{0,10}(?:由|感谢).{1,24}(?:赞助|大力支持|倾情支持|支持播出|独家冠名)")),
    ("感谢赞助", re.compile(r"感谢.{1,20}(?:赞助|大力支持|金主爸爸|品牌方)")),
    ("恰饭声明", re.compile(r"(?:接下来|下面)是(?:恰饭|广告|广子|赞助|商单)|插入一条(?:广告|赞助|恰饭)|本期(?:是)?(?:恰饭|商单|商业推广)")),
    ("专属优惠码", re.compile(r"专属(?:优惠码|折扣码|口令|链接|福利|优惠价|粉丝价|券)|报我(?:的)?(?:名字|暗号|口令)|找客服报.{1,10}(?:领|减|送)")),
    ("口令下单", re.compile(r"(?:复制|输入|搜索).{0,6}(?:口令|暗号|兑换码|礼包码|优惠码)|(?:淘宝|天猫|京东|拼多多|抖音商城|微信)搜.{1,16}(?:旗舰店|领券|下单|购买)")),
    ("扫码下单", re.compile(r"扫码(?:下单|购买|领取|预约|下载|试听)|小黄车|购物车(?:链接|下单)")),
)

# Explicit whole-video sponsored declaration tags in non-exempt metadata.
_PURE_AD_META_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("纯恰饭标注", re.compile(r"(?:【|\[|#)(?:纯广|商单恰饭|恰饭|商单)(?:】|\]|#|\s|$)")),
    ("纯广告声明", re.compile(r"(?:本视频为|这是一条)(?:纯)?(?:广告|商业推广|品牌推广|恰饭)")),
)

# Weak commercial markers (only extend a span anchored by >= 1 strong marker).
_WEAK_AD_KEYWORDS: tuple[str, ...] = (
    "领券",
    "立减",
    "券后",
    "优惠券",
    "大额券",
    "满减",
    "限时折扣",
    "限时优惠",
    "粉丝福利",
    "粉丝专属",
    "粉丝价",
    "活动价",
    "到手价",
    "秒杀价",
    "百亿补贴",
    "买一送一",
    "下单",
    "拍下",
    "进店",
    "旗舰店",
    "官方店",
    "品牌方",
    "金主",
    "商单",
    "恰饭",
    "广子",
    "同款链接",
    "商品链接",
    "购买链接",
    "评论区",
    "置顶",
    "运费险",
    "七天无理由",
    "免费试用",
    "试听课",
    "免费领",
    "赠品",
    "礼盒装",
    "优惠码",
    "兑换码",
    "礼包码",
    "报暗号",
    "找客服",
    "扫码",
)

_PURE_AD_RATIO_THRESHOLD = 0.65
_SHORT_LINE_MAX_CHARS = 70
_LONG_CHUNK_SUBSPLIT_CHARS = 120
_MAX_AD_SPAN_CHARS = 240


@dataclass(slots=True)
class AdFilterResult:
    """Result of Bilibili sponsored ad-read detection and stripping."""

    text: str
    lines: list[str]
    original_lines: list[str] = field(default_factory=list)
    removed_lines: list[str] = field(default_factory=list)
    removed_count: int = 0
    total_count: int = 0
    removed_ratio: float = 0.0
    is_pure_ad: bool = False
    matched_markers: list[str] = field(default_factory=list)
    reason: str = ""


def _subsplit_long_chunk(chunk: str, *, max_chunk_chars: int = _LONG_CHUNK_SUBSPLIT_CHARS) -> list[str]:
    """Sub-split long (>120 char) unpunctuated STT blocks on clause punctuation before scoring."""
    s = chunk.strip()
    if not s:
        return []
    if len(s) <= max_chunk_chars:
        return [s]
    clauses = [p.strip() for p in _CLAUSE_SPLIT_RE.split(s) if p.strip()]
    if len(clauses) > 1:
        return clauses
    # Fallback: if still an unpunctuated >120-char block with spaces, split on spaces into ~80-char slices.
    if " " in s:
        words = s.split()
        out: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for w in words:
            add = len(w) + (1 if buf else 0)
            if buf and buf_len + add > 80:
                out.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += add
        if buf:
            out.append(" ".join(buf))
        if len(out) > 1:
            return out
    return [s]


def _split_input_lines(text_or_lines: str | Sequence[str] | None) -> list[str]:
    if text_or_lines is None:
        return []
    raw_chunks: list[str] = []
    if isinstance(text_or_lines, str):
        raw = text_or_lines.strip()
        if not raw:
            return []
        raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        for ln in raw_lines:
            if len(ln) > _LONG_CHUNK_SUBSPLIT_CHARS:
                sentences = [p.strip() for p in _SENTENCE_SPLIT_RE.split(ln) if p.strip()]
                raw_chunks.extend(sentences or [ln])
            elif len(raw_lines) == 1:
                sentences = [p.strip() for p in _SENTENCE_SPLIT_RE.split(ln) if p.strip()]
                raw_chunks.extend(sentences or [ln])
            else:
                raw_chunks.append(ln)
    else:
        for item in text_or_lines:
            s = str(item or "").strip()
            if not s:
                continue
            if len(s) > _LONG_CHUNK_SUBSPLIT_CHARS:
                sentences = [p.strip() for p in _SENTENCE_SPLIT_RE.split(s) if p.strip()]
                raw_chunks.extend(sentences or [s])
            else:
                raw_chunks.append(s)

    out: list[str] = []
    for chunk in raw_chunks:
        out.extend(_subsplit_long_chunk(chunk))
    return out


def _strip_ts(line: str) -> str:
    return _TS_PREFIX_RE.sub("", line).strip()


def _detect_strong_markers(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in _STRONG_AD_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def _detect_weak_markers(text: str) -> list[str]:
    hits: list[str] = []
    for kw in _WEAK_AD_KEYWORDS:
        if kw in text:
            hits.append(kw)
    return hits


def _find_contiguous_spans(flags: list[bool]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    n = len(flags)
    i = 0
    while i < n:
        if flags[i]:
            start = i
            while i < n and flags[i]:
                i += 1
            spans.append((start, i))
        else:
            i += 1
    return spans


def _is_exempt_topic_title(title: str) -> str:
    cleaned = (title or "").strip()
    if not cleaned:
        return ""
    for kw in _EXEMPT_TOPIC_TITLE_KEYWORDS:
        if kw in cleaned:
            return kw
    return ""


def _trim_span_to_char_cap(
    start: int,
    end: int,
    *,
    bodies: list[str],
    strong_per_line: list[list[str]],
    max_span_chars: int,
) -> set[int]:
    """Keep a contiguous subset of indices in `[start, end)` anchored on strong markers within `max_span_chars`."""
    span_len = sum(len(bodies[i]) for i in range(start, end))
    if span_len <= max_span_chars:
        return set(range(start, end))

    # Start from strong-marker lines that individually fit inside max_span_chars.
    strong_indices = [i for i in range(start, end) if strong_per_line[i] and len(bodies[i]) <= max_span_chars]
    if not strong_indices:
        # Even the single strong-marker chunk exceeds max_span_chars (unpunctuated wall) -> do not wipe!
        return set()

    keep_removed: set[int] = set()
    used_chars = 0
    for idx in strong_indices:
        clen = len(bodies[idx])
        if used_chars + clen <= max_span_chars:
            keep_removed.add(idx)
            used_chars += clen

    # Expand outward around strong anchors while staying within max_span_chars.
    left = min(keep_removed) - 1
    right = max(keep_removed) + 1
    while left >= start or right < end:
        progressed = False
        if right < end and right not in keep_removed:
            clen = len(bodies[right])
            if used_chars + clen <= max_span_chars:
                keep_removed.add(right)
                used_chars += clen
                progressed = True
            right += 1
        if left >= start and left not in keep_removed:
            clen = len(bodies[left])
            if used_chars + clen <= max_span_chars:
                keep_removed.add(left)
                used_chars += clen
                progressed = True
            left -= 1
        if not progressed and left < start and right >= end:
            break
    return keep_removed


def filter_sponsored_segments(
    text_or_lines: str | Sequence[str] | None,
    *,
    title: str = "",
    desc: str = "",
    pure_ad_ratio: float = _PURE_AD_RATIO_THRESHOLD,
    max_span_chars: int = _MAX_AD_SPAN_CHARS,
) -> AdFilterResult:
    """Detect and strip Bilibili sponsored ad-read segments from transcripts or subtitles.

    Safeguards:
    - Topic-exemption: if ``title`` indicates an ad/marketing/review topic (``广告``/``营销``/``推广``/``测评``),
      bypass ad stripping so legitimate review videos are never misclassified as ``is_pure_ad``.
    - Unpunctuated STT protection: sub-splits chunks ``> 120`` chars on ``，、；,;`` before scoring.
    - Strong-anchor requirement: only removes contiguous spans containing ``>= 1`` strong ad marker
      (never pure weak-marker spans).
    - Span char cap: caps each removed contiguous ad span to ``<= max_span_chars`` (default 240)
      unless the whole video is classified as ``is_pure_ad``.
    - Pure-ad safety valve: when ``removed_ratio >= pure_ad_ratio`` (default 0.65), sets
      ``is_pure_ad=True`` and leaves original text/lines intact for caller skip & quota refund.
    """
    is_single_line_str = isinstance(text_or_lines, str) and "\n" not in text_or_lines.strip()
    original_lines = _split_input_lines(text_or_lines)
    original_text = (
        text_or_lines if isinstance(text_or_lines, str) else "\n".join(original_lines)
    )

    exempt_kw = _is_exempt_topic_title(title)
    if exempt_kw:
        return AdFilterResult(
            text=original_text,
            lines=list(original_lines),
            original_lines=original_lines,
            removed_lines=[],
            removed_count=0,
            total_count=len(original_lines),
            removed_ratio=0.0,
            is_pure_ad=False,
            matched_markers=[],
            reason=f"topic_exempt:{exempt_kw}",
        )

    meta_combined = f"{title or ''}\n{desc or ''}".strip()
    meta_pure_hits: list[str] = []
    if meta_combined:
        for name, pat in _PURE_AD_META_PATTERNS:
            if pat.search(meta_combined):
                meta_pure_hits.append(name)
    meta_strong_hits = _detect_strong_markers(meta_combined) if meta_combined else []
    meta_weak_hits = _detect_weak_markers(meta_combined) if meta_combined else []

    if not original_lines:
        is_meta_pure = bool(meta_pure_hits) or (
            bool(meta_strong_hits)
            and len(meta_weak_hits) >= 2
            and bool(title)
            and any(k in (title or "") for k in ("恰饭", "商单", "好物推荐", "种草", "领券", "必买", "开箱福利"))
        )
        markers = list(dict.fromkeys([*meta_pure_hits, *meta_strong_hits]))
        return AdFilterResult(
            text="",
            lines=[],
            original_lines=[],
            removed_lines=[],
            removed_count=0,
            total_count=0,
            removed_ratio=1.0 if is_meta_pure else 0.0,
            is_pure_ad=is_meta_pure,
            matched_markers=markers,
            reason="pure_ad_metadata" if is_meta_pure else "",
        )

    n = len(original_lines)
    bodies = [_strip_ts(line) for line in original_lines]
    strong_per_line: list[list[str]] = [_detect_strong_markers(b) for b in bodies]
    weak_per_line: list[list[str]] = [_detect_weak_markers(b) for b in bodies]
    is_short: list[bool] = [len(b) <= _SHORT_LINE_MAX_CHARS for b in bodies]

    flagged: list[bool] = [False] * n

    # Pass 1: Strong single-line markers and dense weak hits on short lines.
    for i in range(n):
        if strong_per_line[i]:
            flagged[i] = True
        elif is_short[i] and len(weak_per_line[i]) >= 2:
            flagged[i] = True

    # Pass 2: Expand by 1 line around strong ad anchors if adjacent line carries weak commercial cues.
    strong_indices = [i for i in range(n) if strong_per_line[i]]
    for idx in strong_indices:
        for neighbor in (idx - 1, idx + 1):
            if 0 <= neighbor < n and not flagged[neighbor] and is_short[neighbor] and weak_per_line[neighbor]:
                flagged[neighbor] = True

    # Pass 3: Bridge single short connector sandwiched between two flagged lines.
    for i in range(1, n - 1):
        if not flagged[i] and flagged[i - 1] and flagged[i + 1] and len(bodies[i]) <= 45:
            flagged[i] = True

    # Pass 4: Enforce strong-anchor invariant — NEVER strip a pure weak-marker span!
    for span_start, span_end in _find_contiguous_spans(flagged):
        if not any(strong_per_line[i] for i in range(span_start, span_end)):
            for i in range(span_start, span_end):
                flagged[i] = False

    total_chars = sum(max(1, len(b)) for b in bodies)
    raw_removed_chars = sum(max(1, len(bodies[i])) for i in range(n) if flagged[i])
    raw_removed_ratio = (raw_removed_chars / total_chars) if total_chars > 0 else 0.0

    # Pure-ad determination BEFORE applying per-span cap (pure ads keep original intact).
    is_pure_ad = False
    reason = ""
    if raw_removed_ratio >= pure_ad_ratio:
        is_pure_ad = True
        reason = f"ad_ratio_exceeded:{raw_removed_ratio:.2f}>={pure_ad_ratio:.2f}"
    elif meta_pure_hits and (raw_removed_ratio >= 0.30 or bool(meta_strong_hits)):
        is_pure_ad = True
        reason = f"pure_ad_declared:{meta_pure_hits[0]}"

    if not is_pure_ad and max_span_chars > 0:
        # Cap each contiguous removed ad span to <= max_span_chars (default 240).
        capped_flags = [False] * n
        for span_start, span_end in _find_contiguous_spans(flagged):
            kept_removed_indices = _trim_span_to_char_cap(
                span_start,
                span_end,
                bodies=bodies,
                strong_per_line=strong_per_line,
                max_span_chars=max_span_chars,
            )
            for idx in kept_removed_indices:
                capped_flags[idx] = True
        flagged = capped_flags

    removed_lines = [original_lines[i] for i in range(n) if flagged[i]]
    kept_lines = [original_lines[i] for i in range(n) if not flagged[i]]
    removed_chars = sum(max(1, len(bodies[i])) for i in range(n) if flagged[i])
    removed_ratio = (removed_chars / total_chars) if total_chars > 0 else 0.0

    all_markers: list[str] = []
    for i in range(n):
        if flagged[i]:
            all_markers.extend(strong_per_line[i])
            all_markers.extend(weak_per_line[i])
    if is_pure_ad:
        all_markers.extend(meta_pure_hits)
    unique_markers = list(dict.fromkeys(all_markers))

    if is_pure_ad:
        # Leave original text/lines intact so caller can inspect, skip & refund quota!
        return AdFilterResult(
            text=original_text,
            lines=list(original_lines),
            original_lines=original_lines,
            removed_lines=removed_lines,
            removed_count=len(removed_lines),
            total_count=n,
            removed_ratio=round(removed_ratio, 4),
            is_pure_ad=True,
            matched_markers=unique_markers,
            reason=reason,
        )

    cleaned_text = "".join(kept_lines) if is_single_line_str else "\n".join(kept_lines)
    return AdFilterResult(
        text=cleaned_text,
        lines=kept_lines,
        original_lines=original_lines,
        removed_lines=removed_lines,
        removed_count=len(removed_lines),
        total_count=n,
        removed_ratio=round(removed_ratio, 4),
        is_pure_ad=False,
        matched_markers=unique_markers,
        reason="sponsored_segment_stripped" if removed_lines else "",
    )
