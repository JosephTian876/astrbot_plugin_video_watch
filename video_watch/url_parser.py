"""Unified Douyin + Bilibili URL, share-copy, BV/av, and QQ Mini-Program JSON card extractor."""

from __future__ import annotations

import html
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .models import MediaHint, MediaPlatform, MediaRef

# Douyin numeric snowflake IDs (15-22 ASCII digits)
_AWEME_ID_RE = re.compile(r"^[0-9]{15,22}$")

# Bilibili BV IDs (BV + 10 base58 alphanumeric chars) & av IDs
_BVID_RE = re.compile(r"^BV[0-9A-Za-z]{10}$")
_AVID_RE = re.compile(r"^av([0-9]{1,12})$", re.IGNORECASE)
_OPUS_ID_RE = re.compile(r"^[0-9]{10,24}$")

# Generic URL matcher for Douyin & Bilibili domains (exclude backslashes from double-escaped JSON)
_DOUYIN_URL_RE = re.compile(
    r"https?://(?:[a-zA-Z0-9-]+\.)?(?:douyin\.com|iesdouyin\.com)/[^\s<>\"'`\\\u3000\u3002\uff0c\uff01\uff1f\uff1b\uff1a\u3010\u3011\uff08\uff09\u300a\u300b\u201c\u201d\u2018\u2019]+",
    re.IGNORECASE,
)
_BILI_URL_RE = re.compile(
    r"https?://(?:(?:[a-zA-Z0-9-]+\.)?bilibili\.com|b23\.tv|bili2233\.cn)/[^\s<>\"'`\\\u3000\u3002\uff0c\uff01\uff1f\uff1b\uff1a\u3010\u3011\uff08\uff09\u300a\u300b\u201c\u201d\u2018\u2019]+",
    re.IGNORECASE,
)

# Standalone BV IDs & bare av IDs (>= 3 digits to avoid matching AV1/AV01 codec names)
_BARE_BVID_RE = re.compile(r"(?<![A-Za-z0-9/._-])(BV1[0-9A-Za-z]{9})(?![A-Za-z0-9])")
_BARE_AVID_RE = re.compile(
    r"(?<![A-Za-z0-9/._-])av([1-9][0-9]{2,11})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Bilibili QQ/WeChat mini-program relative page routes (e.g. pages/video/video?bvid=... or .html?avid=...)
_BILI_MINIAPP_PATH_RE = re.compile(
    r"pages/video/video(?:\.html)?\?[^\s<>\"'`\\\u3000]+",
    re.IGNORECASE,
)
_GENERIC_HTTP_URL_RE = re.compile(
    r"https?://[^\s<>\"'`\\\u3000\u3002\uff0c\uff01\uff1f\uff1b\uff1a\u3010\u3011\uff08\uff09\u300a\u300b\u201c\u201d\u2018\u2019]+",
    re.IGNORECASE,
)
_WRAPPER_URL_QUERY_KEYS: frozenset[str] = frozenset(
    ("pfurl", "url", "target", "redirect", "jumpurl", "jump_url", "qqdocurl", "u")
)

# Douyin path patterns
_DOUYIN_PATH_PATTERNS: tuple[tuple[re.Pattern[str], MediaHint], ...] = (
    (re.compile(r"/(?:share/)?video/([0-9]{15,22})(?:/|$)"), "video"),
    (re.compile(r"/(?:share/)?note/([0-9]{15,22})(?:/|$)"), "note"),
    (re.compile(r"/(?:share/)?slides/([0-9]{15,22})(?:/|$)"), "note"),
)
_DOUYIN_SHORT_HOSTS: frozenset[str] = frozenset(("v.douyin.com", "jx.douyin.com"))
_DOUYIN_HOST_SUFFIXES: tuple[str, ...] = ("douyin.com", "iesdouyin.com")
_DOUYIN_ID_QUERY_KEYS: tuple[str, ...] = ("modal_id", "vid", "aweme_id", "item_ids")

# Bilibili path patterns
_BILI_VIDEO_BV_RE = re.compile(r"/video/(BV[0-9A-Za-z]{10})(?:/|$)")
_BILI_VIDEO_AV_RE = re.compile(r"/video/av([0-9]{1,12})(?:/|$)", re.IGNORECASE)
_BILI_OPUS_RE = re.compile(r"/(?:opus|dynamic)/([0-9]{10,24})(?:/|$)")
_BILI_T_DYNAMIC_RE = re.compile(r"^/([0-9]{10,24})(?:/|$)")
_BILI_SHORT_HOSTS: frozenset[str] = frozenset(("b23.tv", "bili2233.cn"))

_TRAILING_PUNCT = ".,;:!?)]}>\"'\\"

_CARD_URL_KEYS: frozenset[str] = frozenset(
    (
        "qqdocurl",
        "jumpurl",
        "jump_url",
        "url",
        "weburl",
        "web_url",
        "pfurl",
        "path",
        "targeturl",
        "target_url",
        "preview",
        "desc",
        "title",
        "prompt",
        "content",
        "shareurl",
        "share_url",
        "uri",
        "jump_uri",
        "actiondata",
        "action_data",
        "xml",
    )
)
_CARD_TITLE_KEYS: tuple[str, ...] = ("desc", "title", "prompt")
_GENERIC_CARD_TITLES: frozenset[str] = frozenset(
    (
        "哔哩哔哩",
        "bilibili",
        "b站",
        "抖音",
        "douyin",
        "[qq小程序]哔哩哔哩",
        "[qq小程序]抖音",
        "qq小程序",
        "微信小程序",
    )
)
_CQ_JSON_RE = re.compile(r"\[CQ:json,[^\]]*data=([^\]]+)\]", re.IGNORECASE)
_CQ_XML_RE = re.compile(r"\[CQ:xml,[^\]]*data=([^\]]+)\]", re.IGNORECASE)
_XML_TITLE_TAG_RE = re.compile(r"<title[^>]*>([^<]{1,200})</title>", re.IGNORECASE)
_XML_BRIEF_ATTR_RE = re.compile(r'\b(?:brief|summary)\s*=\s*"([^"]{1,200})"', re.IGNORECASE)
_CARD_PREFIX_NOISE_RE = re.compile(r"^(?:\[(?:qq小程序|微信小程序|分享|卡片)\]\s*)+", re.IGNORECASE)


def is_valid_aweme_id(aweme_id: str | None) -> bool:
    """Strictly validate a numeric Douyin aweme_id (ASCII digits, 15-22 chars)."""
    if not isinstance(aweme_id, str):
        return False
    return bool(_AWEME_ID_RE.fullmatch(aweme_id.strip()))


def is_valid_bvid(bvid: str | None) -> bool:
    """Strictly validate a Bilibili BV ID (`BV` + 10 alphanumeric chars)."""
    if not isinstance(bvid, str):
        return False
    return bool(_BVID_RE.fullmatch(bvid.strip()))


def is_valid_avid(value: str | int | None) -> bool:
    """Validate a Bilibili av ID (`av12345` or positive integer)."""
    if isinstance(value, int):
        return 0 < value < 10**12
    if not isinstance(value, str):
        return False
    return bool(_AVID_RE.fullmatch(value.strip()))


def is_valid_media_id(platform: MediaPlatform, media_id: str | None) -> bool:
    if not isinstance(media_id, str) or not media_id.strip():
        return False
    cleaned = media_id.strip()
    if platform == "douyin":
        return is_valid_aweme_id(cleaned)
    return is_valid_bvid(cleaned) or is_valid_avid(cleaned) or bool(_OPUS_ID_RE.fullmatch(cleaned))


def _clean_matched_url(raw_url: str) -> str:
    cleaned = html.unescape(raw_url.strip()).replace("\\/", "/")
    while cleaned and cleaned[-1] in _TRAILING_PUNCT:
        cleaned = cleaned[:-1]
    return cleaned


def _is_douyin_host(host: str) -> bool:
    host_l = host.lower().split(":", 1)[0]
    return any(
        host_l == suffix or host_l.endswith("." + suffix)
        for suffix in _DOUYIN_HOST_SUFFIXES
    )


def _is_bili_host(host: str) -> bool:
    host_l = host.lower().split(":", 1)[0]
    return (
        host_l in _BILI_SHORT_HOSTS
        or host_l == "bilibili.com"
        or host_l.endswith(".bilibili.com")
    )


def parse_douyin_url(
    url: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> MediaRef | None:
    """Parse a single Douyin URL into a MediaRef(platform='douyin')."""
    cleaned = _clean_matched_url(url)
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if not host or not _is_douyin_host(host):
        return None

    path = parsed.path or ""
    query = parse_qs(parsed.query)

    for pattern, hint in _DOUYIN_PATH_PATTERNS:
        m = pattern.search(path)
        if m and is_valid_aweme_id(m.group(1)):
            return MediaRef(
                platform="douyin",
                raw_url=cleaned,
                media_id=m.group(1),
                media_hint=hint,
                source=source,
                title_hint=title_hint.strip(),
            )

    for key in _DOUYIN_ID_QUERY_KEYS:
        values = query.get(key)
        if not values:
            continue
        for candidate in values:
            candidate_str = candidate.strip()
            if is_valid_aweme_id(candidate_str):
                hint: MediaHint = "note" if "/note" in path or "/slides" in path else "video"
                return MediaRef(
                    platform="douyin",
                    raw_url=cleaned,
                    media_id=candidate_str,
                    media_hint=hint,
                    source=source,
                    title_hint=title_hint.strip(),
                )

    if host in _DOUYIN_SHORT_HOSTS and len(path.strip("/")) >= 3:
        return MediaRef(
            platform="douyin",
            raw_url=cleaned,
            media_id=None,
            media_hint="unknown",
            source=source,
            title_hint=title_hint.strip(),
        )

    if host == "jingxuan.douyin.com" and len(path.strip("/")) >= 3:
        return MediaRef(
            platform="douyin",
            raw_url=cleaned,
            media_id=None,
            media_hint="unknown",
            source=source,
            title_hint=title_hint.strip(),
        )

    return None


def parse_bilibili_url(
    url: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> MediaRef | None:
    """Parse a single Bilibili URL (b23.tv, video/BV, video/av, opus) into a MediaRef."""
    cleaned = _clean_matched_url(url)
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if not host or not _is_bili_host(host):
        return None

    path = parsed.path or ""
    query = parse_qs(parsed.query)
    page_num = 1
    if query.get("p"):
        try:
            page_num = max(1, int(query["p"][0]))
        except (TypeError, ValueError):
            page_num = 1

    # 1. Short links: b23.tv/xxx or bili2233.cn/xxx (note: b23.tv/BV... directly encodes BV!)
    if host in _BILI_SHORT_HOSTS:
        slug = path.strip("/").split("/", 1)[0]
        if is_valid_bvid(slug):
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=slug,
                media_hint="video",
                source=source,
                title_hint=title_hint.strip(),
                page_num=page_num,
            )
        m_av = _AVID_RE.fullmatch(slug)
        if m_av:
            aid_int = int(m_av.group(1))
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=f"av{aid_int}",
                media_hint="video",
                source=source,
                title_hint=title_hint.strip(),
                page_num=page_num,
                aid=aid_int,
            )
        if len(slug) >= 4:
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=None,
                media_hint="unknown",
                source=source,
                title_hint=title_hint.strip(),
                page_num=page_num,
            )
        return None

    # 2. Direct video BV URL
    m_bv = _BILI_VIDEO_BV_RE.search(path)
    if m_bv:
        return MediaRef(
            platform="bilibili",
            raw_url=cleaned,
            media_id=m_bv.group(1),
            media_hint="video",
            source=source,
            title_hint=title_hint.strip(),
            page_num=page_num,
        )

    # 3. Direct video av URL
    m_av = _BILI_VIDEO_AV_RE.search(path)
    if m_av:
        aid_int = int(m_av.group(1))
        return MediaRef(
            platform="bilibili",
            raw_url=cleaned,
            media_id=f"av{aid_int}",
            media_hint="video",
            source=source,
            title_hint=title_hint.strip(),
            page_num=page_num,
            aid=aid_int,
        )

    # 4. Opus / Dynamic URL
    m_opus = _BILI_OPUS_RE.search(path)
    if m_opus:
        return MediaRef(
            platform="bilibili",
            raw_url=cleaned,
            media_id=m_opus.group(1),
            media_hint="opus",
            source=source,
            title_hint=title_hint.strip(),
        )
    if host == "t.bilibili.com":
        m_t = _BILI_T_DYNAMIC_RE.search(path)
        if m_t:
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=m_t.group(1),
                media_hint="opus",
                source=source,
                title_hint=title_hint.strip(),
            )

    # 5. Query param bvid/aid fallback
    for q_bv in query.get("bvid", ()):
        if is_valid_bvid(q_bv):
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=q_bv.strip(),
                media_hint="video",
                source=source,
                title_hint=title_hint.strip(),
                page_num=page_num,
            )
    for q_aid in (*query.get("aid", ()), *query.get("avid", ())):
        if q_aid.isdigit() and int(q_aid) > 0:
            aid_int = int(q_aid)
            return MediaRef(
                platform="bilibili",
                raw_url=cleaned,
                media_id=f"av{aid_int}",
                media_hint="video",
                source=source,
                title_hint=title_hint.strip(),
                page_num=page_num,
                aid=aid_int,
            )

    return None


def parse_media_url(
    url: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> MediaRef | None:
    """Parse a Douyin or Bilibili URL into a MediaRef."""
    ref = parse_douyin_url(url, source=source, title_hint=title_hint)
    if ref is not None:
        return ref
    return parse_bilibili_url(url, source=source, title_hint=title_hint)


def _dedupe_refs(refs: list[MediaRef]) -> list[MediaRef]:
    seen: dict[str, MediaRef] = {}
    ordered: list[MediaRef] = []
    for ref in refs:
        key = ref.canonical_key
        existing = seen.get(key)
        if existing is None:
            seen[key] = ref
            ordered.append(ref)
        else:
            if not existing.title_hint and ref.title_hint:
                existing.title_hint = ref.title_hint
            if existing.media_hint == "unknown" and ref.media_hint != "unknown":
                existing.media_hint = ref.media_hint
    return ordered


def _unescape_cq_param(raw: str) -> str:
    cleaned = (
        raw.replace("&#44;", ",")
        .replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace("&amp;", "&")
    )
    return html.unescape(cleaned)


def _extract_xml_title(raw_xml: str) -> str:
    if not raw_xml or not isinstance(raw_xml, str):
        return ""
    for pattern in (_XML_TITLE_TAG_RE, _XML_BRIEF_ATTR_RE):
        for m in pattern.finditer(raw_xml):
            cand = " ".join(html.unescape(m.group(1)).split()).strip()
            cand = _CARD_PREFIX_NOISE_RE.sub("", cand).strip()
            if cand and not cand.startswith("http") and not _is_generic_card_title(cand):
                return cand[:160]
    return ""


def _extract_wrapped_query_urls(raw_url: str) -> list[str]:
    """Decode percent-encoded target URLs nested in QQ redirect wrappers (e.g. `pfurl=`)."""
    cleaned = _clean_matched_url(raw_url)
    if "?" not in cleaned:
        return []
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return []
    if not parsed.query:
        return []
    out: list[str] = []
    query = parse_qs(parsed.query, keep_blank_values=False)
    for key, values in query.items():
        if key.lower() not in _WRAPPER_URL_QUERY_KEYS:
            continue
        for val in values[:4]:
            cur = str(val or "").strip()
            if not cur:
                continue
            for _ in range(2):
                unq = unquote(cur)
                if unq == cur:
                    break
                cur = unq
            low = cur.lower()
            if (
                "douyin" in low
                or "iesdouyin" in low
                or "bilibili" in low
                or "b23.tv" in low
                or "bili2233.cn" in low
                or "pages/video/video" in low
                or "bv1" in low
            ):
                out.append(cur)
    return out


def extract_media_refs_from_text(
    text: str,
    *,
    source: str = "text",
    title_hint: str = "",
    _depth: int = 0,
) -> list[MediaRef]:
    """Extract all valid Douyin and Bilibili references from text, share copy, CQ-json, or CQ-xml."""
    if not text or not isinstance(text, str) or _depth > 2:
        return []

    refs: list[MediaRef] = []

    for cq_match in _CQ_JSON_RE.finditer(text):
        raw_cq = _unescape_cq_param(cq_match.group(1))
        refs.extend(extract_media_refs_from_json_card(raw_cq))

    for xml_match in _CQ_XML_RE.finditer(text):
        raw_xml = _unescape_cq_param(xml_match.group(1))
        refs.extend(extract_media_refs_from_xml_card(raw_xml))

    normalized = html.unescape(text).replace("\\/", "/")

    # Collect URL matches in source text order across both platforms.
    url_spans: list[tuple[int, MediaRef]] = []
    bvid_seen_in_urls: set[str] = set()
    aid_seen_in_urls: set[int] = set()

    for match in _DOUYIN_URL_RE.finditer(normalized):
        parsed = parse_douyin_url(match.group(0), source=source, title_hint=title_hint)
        if parsed is not None:
            url_spans.append((match.start(), parsed))

    for match in _BILI_URL_RE.finditer(normalized):
        parsed = parse_bilibili_url(match.group(0), source=source, title_hint=title_hint)
        if parsed is not None:
            url_spans.append((match.start(), parsed))
            if parsed.media_id and is_valid_bvid(parsed.media_id):
                bvid_seen_in_urls.add(parsed.media_id)
            if parsed.aid > 0:
                aid_seen_in_urls.add(parsed.aid)

    # Decode QQ redirect/wrapper URLs (e.g. `c.pc.qq.com/middlem.html?pfurl=https%3A%2F%2F...`).
    if _depth < 2 and "?" in normalized:
        for match in _GENERIC_HTTP_URL_RE.finditer(normalized):
            raw_url = match.group(0)
            if "?" not in raw_url:
                continue
            for nested_val in _extract_wrapped_query_urls(raw_url):
                nested_refs = extract_media_refs_from_text(
                    nested_val,
                    source=source,
                    title_hint=title_hint,
                    _depth=_depth + 1,
                )
                for nref in nested_refs:
                    url_spans.append((match.start(), nref))
                    if nref.media_id and is_valid_bvid(nref.media_id):
                        bvid_seen_in_urls.add(nref.media_id)
                    if nref.aid > 0:
                        aid_seen_in_urls.add(nref.aid)

    # Also detect Bilibili mini-program relative paths like `pages/video/video?bvid=...` or `?avid=...`.
    for match in _BILI_MINIAPP_PATH_RE.finditer(normalized):
        raw_path = _clean_matched_url(match.group(0))
        q_str = raw_path.split("?", 1)[1] if "?" in raw_path else ""
        q = parse_qs(q_str)
        page_num = 1
        if q.get("p"):
            try:
                page_num = max(1, int(q["p"][0]))
            except (TypeError, ValueError):
                page_num = 1
        matched_ref: MediaRef | None = None
        for q_bv in q.get("bvid", ()):
            if is_valid_bvid(q_bv):
                bv_clean = q_bv.strip()
                if bv_clean not in bvid_seen_in_urls:
                    bvid_seen_in_urls.add(bv_clean)
                    matched_ref = MediaRef(
                        platform="bilibili",
                        raw_url=f"https://www.bilibili.com/video/{bv_clean}",
                        media_id=bv_clean,
                        media_hint="video",
                        source=source,
                        title_hint=title_hint.strip(),
                        page_num=page_num,
                    )
                break
        if matched_ref is None:
            for q_aid in (*q.get("avid", ()), *q.get("aid", ())):
                if q_aid.isdigit() and int(q_aid) > 0:
                    aid_int = int(q_aid)
                    if aid_int not in aid_seen_in_urls:
                        aid_seen_in_urls.add(aid_int)
                        matched_ref = MediaRef(
                            platform="bilibili",
                            raw_url=f"https://www.bilibili.com/video/av{aid_int}",
                            media_id=f"av{aid_int}",
                            media_hint="video",
                            source=source,
                            title_hint=title_hint.strip(),
                            page_num=page_num,
                            aid=aid_int,
                        )
                    break
        if matched_ref is not None:
            url_spans.append((match.start(), matched_ref))

    # Also detect bare BV IDs (e.g., "帮我看一下 BV1GJ411x7h7") not already captured inside a URL.
    for match in _BARE_BVID_RE.finditer(normalized):
        bvid = match.group(1)
        if bvid in bvid_seen_in_urls:
            continue
        bvid_seen_in_urls.add(bvid)
        url_spans.append(
            (
                match.start(),
                MediaRef(
                    platform="bilibili",
                    raw_url=f"https://www.bilibili.com/video/{bvid}",
                    media_id=bvid,
                    media_hint="video",
                    source=source,
                    title_hint=title_hint.strip(),
                ),
            )
        )

    # Also detect bare av IDs (e.g., "帮我看下 av170001") not already captured inside a URL.
    for match in _BARE_AVID_RE.finditer(normalized):
        aid_int = int(match.group(1))
        if aid_int in aid_seen_in_urls:
            continue
        aid_seen_in_urls.add(aid_int)
        url_spans.append(
            (
                match.start(),
                MediaRef(
                    platform="bilibili",
                    raw_url=f"https://www.bilibili.com/video/av{aid_int}",
                    media_id=f"av{aid_int}",
                    media_hint="video",
                    source=source,
                    title_hint=title_hint.strip(),
                    aid=aid_int,
                ),
            )
        )

    url_spans.sort(key=lambda pair: pair[0])
    refs.extend(ref for _, ref in url_spans)
    return _dedupe_refs(refs)


def _decode_json_value(value: Any, *, max_depth: int = 3) -> Any:
    current = value
    for _ in range(max_depth):
        if isinstance(current, str):
            stripped = html.unescape(current).strip()
            if (stripped.startswith("{") and stripped.endswith("}")) or (
                stripped.startswith("[") and stripped.endswith("]")
            ):
                try:
                    current = json.loads(stripped)
                    continue
                except json.JSONDecodeError:
                    break
        break
    return current


def _is_generic_card_title(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    return low in _GENERIC_CARD_TITLES


def _collect_card_title(obj: Mapping[str, Any]) -> str:
    """Prefer descriptive `desc` over generic platform names like `哔哩哔哩` or `[QQ小程序]哔哩哔哩`."""
    fallback_generic = ""
    for key in _CARD_TITLE_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = val.strip()
            if cleaned.startswith("http"):
                continue
            if not _is_generic_card_title(cleaned):
                return cleaned[:160]
            if not fallback_generic:
                fallback_generic = cleaned[:160]
    return fallback_generic


def _walk_json_card(
    node: Any,
    refs: list[MediaRef],
    *,
    inherited_title: str = "",
    depth: int = 0,
) -> None:
    if depth > 12 or node is None:
        return
    if isinstance(node, str):
        decoded = _decode_json_value(node, max_depth=2)
        if decoded is not node:
            _walk_json_card(decoded, refs, inherited_title=inherited_title, depth=depth + 1)
            return
        refs.extend(
            extract_media_refs_from_text(
                node, source="qq_json", title_hint=inherited_title
            )
        )
        return
    if isinstance(node, Mapping):
        local_candidate = _collect_card_title(node)
        if local_candidate and (not _is_generic_card_title(local_candidate) or not inherited_title):
            local_title = local_candidate
        else:
            local_title = inherited_title
        for key, val in node.items():
            key_l = str(key).lower()
            if isinstance(val, str):
                val_l = val.lower()
                if (
                    key_l in _CARD_URL_KEYS
                    or "douyin" in val_l
                    or "bilibili" in val_l
                    or "b23.tv" in val_l
                    or "bili2233.cn" in val_l
                    or "pages/video/video" in val_l
                    or val.strip().startswith("{")
                ):
                    _walk_json_card(val, refs, inherited_title=local_title, depth=depth + 1)
            elif isinstance(val, (Mapping, list, tuple)):
                _walk_json_card(val, refs, inherited_title=local_title, depth=depth + 1)
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _walk_json_card(item, refs, inherited_title=inherited_title, depth=depth + 1)


def _collapse_card_duplicate_shortlinks(refs: list[MediaRef]) -> list[MediaRef]:
    """Within a single JSON card, drop redundant shortlinks when an explicit bvid/avid/aweme_id exists."""
    explicit_platforms: dict[str, list[MediaRef]] = {}
    for ref in refs:
        if not ref.is_short_link:
            explicit_platforms.setdefault(ref.platform, []).append(ref)

    collapsed: list[MediaRef] = []
    for ref in refs:
        if ref.is_short_link and ref.platform in explicit_platforms:
            # Propagate descriptive title_hint to the explicit ref if needed, then drop redundant shortlink.
            if ref.title_hint and not _is_generic_card_title(ref.title_hint):
                target = explicit_platforms[ref.platform][0]
                if not target.title_hint or _is_generic_card_title(target.title_hint):
                    target.title_hint = ref.title_hint
            continue
        collapsed.append(ref)
    return collapsed


def extract_media_refs_from_json_card(
    raw_data: str | Mapping[str, Any] | Any,
) -> list[MediaRef]:
    """Extract Douyin and Bilibili references from QQ Mini-Program / StructMsg JSON cards."""
    if raw_data is None:
        return []
    decoded = _decode_json_value(raw_data, max_depth=3)
    refs: list[MediaRef] = []
    _walk_json_card(decoded, refs)
    return _collapse_card_duplicate_shortlinks(_dedupe_refs(refs))


def extract_media_refs_from_xml_card(
    raw_data: str | Mapping[str, Any] | Any,
) -> list[MediaRef]:
    """Extract Douyin and Bilibili references from QQ XML cards."""
    if raw_data is None:
        return []
    xml_text = ""
    if isinstance(raw_data, Mapping):
        for key in ("data", "xml", "text", "content"):
            val = raw_data.get(key)
            if isinstance(val, str) and val.strip():
                xml_text = val
                break
    elif isinstance(raw_data, str):
        xml_text = raw_data
    if not xml_text.strip():
        return []
    unescaped = _unescape_cq_param(xml_text)
    xml_title = _extract_xml_title(unescaped)
    refs = extract_media_refs_from_text(unescaped, source="qq_xml", title_hint=xml_title)
    return _collapse_card_duplicate_shortlinks(_dedupe_refs(refs))


def _iter_chain_items(chain: Any) -> list[Any]:
    if chain is None:
        return []
    if isinstance(chain, (list, tuple)):
        return list(chain)
    inner = getattr(chain, "chain", None)
    if isinstance(inner, (list, tuple)):
        return list(inner)
    return []


def _extract_from_segment(seg: Any, refs: list[MediaRef], *, depth: int = 0) -> None:
    if seg is None or depth > 4:
        return

    if isinstance(seg, str):
        refs.extend(extract_media_refs_from_text(seg, source="text"))
        return

    if isinstance(seg, Mapping):
        seg_type = str(seg.get("type", "")).lower()
        data = seg.get("data", seg)
        if seg_type == "json":
            refs.extend(extract_media_refs_from_json_card(data))
            return
        if seg_type == "xml":
            refs.extend(extract_media_refs_from_xml_card(data))
            return
        if seg_type == "share":
            if isinstance(data, Mapping):
                title = _collect_card_title(data)
                for key in ("url", "qqdocurl", "jumpUrl", "targetUrl", "content"):
                    val = data.get(key)
                    if isinstance(val, str):
                        refs.extend(
                            extract_media_refs_from_text(
                                val, source="share_card", title_hint=title
                            )
                        )
            return
        if seg_type == "reply":
            if isinstance(data, Mapping):
                for key in ("message_str", "text", "raw"):
                    val = data.get(key)
                    if isinstance(val, str):
                        refs.extend(extract_media_refs_from_text(val, source="reply"))
                    elif isinstance(val, Mapping):
                        _extract_from_segment(val, refs, depth=depth + 1)
                for child in _iter_chain_items(data.get("chain") or data.get("message")):
                    _extract_from_segment(child, refs, depth=depth + 1)
            return
        for key in ("text", "url", "data", "content"):
            val = seg.get(key)
            if isinstance(val, str):
                refs.extend(extract_media_refs_from_text(val, source="text"))
        return

    cls_name = type(seg).__name__.lower()
    seg_type_attr = str(getattr(seg, "type", "") or "").lower()

    if cls_name == "json" or seg_type_attr == "json" or seg_type_attr.endswith(".json"):
        payload = getattr(seg, "data", None)
        refs.extend(extract_media_refs_from_json_card(payload))
        return

    if cls_name == "xml" or seg_type_attr == "xml" or seg_type_attr.endswith(".xml"):
        payload = (
            getattr(seg, "data", None)
            or getattr(seg, "xml", None)
            or getattr(seg, "text", None)
        )
        refs.extend(extract_media_refs_from_xml_card(payload))
        return

    if cls_name == "share" or seg_type_attr == "share" or seg_type_attr.endswith(".share"):
        title = str(getattr(seg, "title", "") or getattr(seg, "content", "") or "").strip()
        for attr in ("url", "content", "data"):
            val = getattr(seg, attr, None)
            if isinstance(val, str):
                refs.extend(
                    extract_media_refs_from_text(
                        val, source="share_card", title_hint=title
                    )
                )
            elif isinstance(val, Mapping):
                refs.extend(extract_media_refs_from_json_card(val))
        return

    if cls_name == "reply" or seg_type_attr == "reply" or seg_type_attr.endswith(".reply"):
        for attr in ("message_str", "text", "raw"):
            val = getattr(seg, attr, None)
            if isinstance(val, str):
                refs.extend(extract_media_refs_from_text(val, source="reply"))
            elif isinstance(val, Mapping):
                _extract_from_segment(val, refs, depth=depth + 1)
        for child in _iter_chain_items(
            getattr(seg, "chain", None) or getattr(seg, "message", None)
        ):
            _extract_from_segment(child, refs, depth=depth + 1)
        return

    for attr in ("text", "url", "data"):
        val = getattr(seg, attr, None)
        if isinstance(val, str) and val:
            if val.strip().startswith("{"):
                refs.extend(extract_media_refs_from_json_card(val))
            elif val.strip().startswith("<"):
                refs.extend(extract_media_refs_from_xml_card(val))
            else:
                refs.extend(extract_media_refs_from_text(val, source="text"))
        elif isinstance(val, Mapping):
            refs.extend(extract_media_refs_from_json_card(val))


def _extract_from_raw_onebot_payload(raw_payload: Any, refs: list[MediaRef]) -> None:
    """Fallback reader for raw OneBot11 payloads (recovers `xml`/`json`/`share` segments dropped by adapter)."""
    if raw_payload is None:
        return
    if isinstance(raw_payload, str):
        if "[CQ:json" in raw_payload or "[CQ:xml" in raw_payload:
            refs.extend(extract_media_refs_from_text(raw_payload, source="raw_cq"))
        return

    raw_segments = None
    raw_cq_str = None
    if isinstance(raw_payload, Mapping):
        raw_segments = raw_payload.get("message")
        raw_cq_str = raw_payload.get("raw_message")
    else:
        raw_segments = getattr(raw_payload, "message", None)
        raw_cq_str = getattr(raw_payload, "raw_message", None)

    if isinstance(raw_segments, (list, tuple)):
        for seg in raw_segments:
            if isinstance(seg, Mapping):
                st = str(seg.get("type", "")).lower()
                if st in ("json", "xml", "share", "reply"):
                    _extract_from_segment(seg, refs)
    elif isinstance(raw_segments, str):
        if "[CQ:json" in raw_segments or "[CQ:xml" in raw_segments:
            refs.extend(extract_media_refs_from_text(raw_segments, source="raw_cq"))

    if isinstance(raw_cq_str, str) and ("[CQ:json" in raw_cq_str or "[CQ:xml" in raw_cq_str):
        refs.extend(extract_media_refs_from_text(raw_cq_str, source="raw_cq"))


def _clean_card_title(raw: str, *, max_chars: int = 80) -> str:
    cleaned = " ".join(html.unescape(str(raw or "")).split()).strip()
    cleaned = _CARD_PREFIX_NOISE_RE.sub("", cleaned).strip()
    if not cleaned or cleaned.startswith("http") or _is_generic_card_title(cleaned):
        return ""
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _extract_title_from_json_card(raw_data: Any, *, max_chars: int = 80) -> str:
    decoded = _decode_json_value(raw_data, max_depth=3)
    if not isinstance(decoded, Mapping):
        return ""
    meta = decoded.get("meta")
    if isinstance(meta, Mapping):
        for subkey in ("detail_1", "news", "music", "video", "contact"):
            sub = meta.get(subkey)
            if isinstance(sub, Mapping):
                for tkey in ("desc", "title", "tag"):
                    val = sub.get(tkey)
                    if isinstance(val, str):
                        cand = _clean_card_title(val, max_chars=max_chars)
                        if cand:
                            return cand
        for sub in meta.values():
            if isinstance(sub, Mapping):
                cand = _clean_card_title(_collect_card_title(sub), max_chars=max_chars)
                if cand:
                    return cand
    for tkey in ("desc", "title", "prompt"):
        val = decoded.get(tkey)
        if isinstance(val, str):
            cand = _clean_card_title(val, max_chars=max_chars)
            if cand:
                return cand
    return ""


def _extract_title_from_segment(seg: Any, *, max_chars: int = 80, depth: int = 0) -> str:
    if seg is None or depth > 4:
        return ""
    if isinstance(seg, Mapping):
        st = str(seg.get("type", "")).lower()
        data = seg.get("data", seg)
        if st == "json":
            return _extract_title_from_json_card(data, max_chars=max_chars)
        if st == "xml":
            xml_text = data.get("data") if isinstance(data, Mapping) else data
            if isinstance(xml_text, str):
                return _clean_card_title(_extract_xml_title(_unescape_cq_param(xml_text)), max_chars=max_chars)
            return ""
        if st == "share" and isinstance(data, Mapping):
            return _clean_card_title(_collect_card_title(data), max_chars=max_chars)
        if st == "reply" and isinstance(data, Mapping):
            for child in _iter_chain_items(data.get("chain") or data.get("message")):
                found = _extract_title_from_segment(child, max_chars=max_chars, depth=depth + 1)
                if found:
                    return found
        return ""

    cls_name = type(seg).__name__.lower()
    seg_type_attr = str(getattr(seg, "type", "") or "").lower()
    if cls_name == "json" or seg_type_attr == "json" or seg_type_attr.endswith(".json"):
        return _extract_title_from_json_card(getattr(seg, "data", None), max_chars=max_chars)
    if cls_name == "xml" or seg_type_attr == "xml" or seg_type_attr.endswith(".xml"):
        payload = getattr(seg, "data", None) or getattr(seg, "xml", None) or getattr(seg, "text", None)
        if isinstance(payload, str):
            return _clean_card_title(_extract_xml_title(_unescape_cq_param(payload)), max_chars=max_chars)
        return ""
    if cls_name == "share" or seg_type_attr == "share" or seg_type_attr.endswith(".share"):
        for attr in ("title", "content"):
            val = getattr(seg, attr, None)
            if isinstance(val, str):
                cand = _clean_card_title(val, max_chars=max_chars)
                if cand:
                    return cand
        return ""
    if cls_name == "reply" or seg_type_attr == "reply" or seg_type_attr.endswith(".reply"):
        for child in _iter_chain_items(
            getattr(seg, "chain", None) or getattr(seg, "message", None)
        ):
            found = _extract_title_from_segment(child, max_chars=max_chars, depth=depth + 1)
            if found:
                return found
    return ""


def extract_card_title_from_event(event: Any, *, max_chars: int = 80) -> str:
    """Extract a concise, non-generic video card title from Json/Share/Xml/Reply/raw_message."""
    if event is None:
        return ""

    segments: list[Any] = []
    message_obj = getattr(event, "message_obj", None)
    if message_obj is not None:
        raw_message = getattr(message_obj, "message", None)
        if isinstance(raw_message, (list, tuple)):
            segments.extend(raw_message)

    get_messages = getattr(event, "get_messages", None)
    if callable(get_messages):
        try:
            segs = get_messages()
        except Exception:
            segs = None
        if isinstance(segs, (list, tuple)):
            segments.extend(segs)

    for seg in segments:
        found = _extract_title_from_segment(seg, max_chars=max_chars)
        if found:
            return found

    for raw_payload in (
        getattr(message_obj, "raw_message", None) if message_obj is not None else None,
        getattr(event, "raw_message", None),
    ):
        if raw_payload is None:
            continue
        raw_segs = (
            raw_payload.get("message")
            if isinstance(raw_payload, Mapping)
            else getattr(raw_payload, "message", None)
        )
        if isinstance(raw_segs, (list, tuple)):
            for seg in raw_segs:
                found = _extract_title_from_segment(seg, max_chars=max_chars)
                if found:
                    return found
        raw_cq = (
            raw_payload.get("raw_message")
            if isinstance(raw_payload, Mapping)
            else getattr(raw_payload, "raw_message", None)
        )
        if isinstance(raw_cq, str):
            for m in _CQ_JSON_RE.finditer(raw_cq):
                found = _extract_title_from_json_card(_unescape_cq_param(m.group(1)), max_chars=max_chars)
                if found:
                    return found
            for m in _CQ_XML_RE.finditer(raw_cq):
                found = _clean_card_title(_extract_xml_title(_unescape_cq_param(m.group(1))), max_chars=max_chars)
                if found:
                    return found

    return ""


def extract_media_refs_from_event(event: Any) -> list[MediaRef]:
    """Safely duck-type an AstrBot AstrMessageEvent to extract all Douyin + Bilibili refs."""
    if event is None:
        return []

    refs: list[MediaRef] = []

    message_str = getattr(event, "message_str", None)
    if isinstance(message_str, str) and message_str:
        refs.extend(extract_media_refs_from_text(message_str, source="text"))

    message_obj = getattr(event, "message_obj", None)
    if message_obj is not None:
        raw_message = getattr(message_obj, "message", None)
        if isinstance(raw_message, (list, tuple)):
            for seg in raw_message:
                _extract_from_segment(seg, refs)
        elif isinstance(raw_message, str):
            refs.extend(extract_media_refs_from_text(raw_message, source="text"))

        raw_str = getattr(message_obj, "message_str", None)
        if isinstance(raw_str, str) and raw_str and raw_str != message_str:
            refs.extend(extract_media_refs_from_text(raw_str, source="text"))

        raw_payload = getattr(message_obj, "raw_message", None)
        if raw_payload is not None:
            _extract_from_raw_onebot_payload(raw_payload, refs)

    event_raw = getattr(event, "raw_message", None)
    if event_raw is not None and (
        message_obj is None or event_raw is not getattr(message_obj, "raw_message", None)
    ):
        _extract_from_raw_onebot_payload(event_raw, refs)

    get_messages = getattr(event, "get_messages", None)
    if callable(get_messages):
        try:
            segs = get_messages()
        except Exception:
            segs = None
        if isinstance(segs, (list, tuple)):
            for seg in segs:
                _extract_from_segment(seg, refs)

    return _dedupe_refs(refs)


# Backward-compatible helpers
def extract_douyin_refs_from_text(
    text: str, *, source: str = "text", title_hint: str = ""
) -> list[MediaRef]:
    return [
        r
        for r in extract_media_refs_from_text(text, source=source, title_hint=title_hint)
        if r.platform == "douyin"
    ]


def extract_douyin_refs_from_event(event: Any) -> list[MediaRef]:
    return [r for r in extract_media_refs_from_event(event) if r.platform == "douyin"]


# Convenience aliases
extract_video_refs_from_text = extract_media_refs_from_text
extract_video_refs_from_event = extract_media_refs_from_event


def parse_single_url(
    url_or_id: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> MediaRef | None:
    """Parse a single Douyin/Bilibili URL, bare BV/av ID, or share snippet into a MediaRef."""
    cleaned = (url_or_id or "").strip()
    if not cleaned:
        return None
    direct = parse_media_url(cleaned, source=source, title_hint=title_hint)
    if direct is not None:
        return direct
    if is_valid_bvid(cleaned):
        return MediaRef(
            platform="bilibili",
            raw_url=f"https://www.bilibili.com/video/{cleaned}",
            media_id=cleaned,
            media_hint="video",
            source=source,
            title_hint=title_hint.strip(),
        )
    m_av = _AVID_RE.fullmatch(cleaned)
    if m_av:
        aid_int = int(m_av.group(1))
        return MediaRef(
            platform="bilibili",
            raw_url=f"https://www.bilibili.com/video/av{aid_int}",
            media_id=f"av{aid_int}",
            media_hint="video",
            source=source,
            title_hint=title_hint.strip(),
            aid=aid_int,
        )
    if is_valid_aweme_id(cleaned):
        return MediaRef(
            platform="douyin",
            raw_url=f"https://www.douyin.com/video/{cleaned}",
            media_id=cleaned,
            media_hint="video",
            source=source,
            title_hint=title_hint.strip(),
        )
    refs = extract_media_refs_from_text(cleaned, source=source, title_hint=title_hint)
    return refs[0] if refs else None


class UrlDebounceCache:
    """Short-TTL in-memory debounce cache to prevent duplicate handling of burst shares."""

    def __init__(
        self,
        ttl_seconds: float = 15.0,
        *,
        max_size: int = 512,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_size = max(16, int(max_size))
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, float] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        if self.ttl_seconds <= 0:
            self._entries.clear()
            return
        expired = [k for k, exp in self._entries.items() if exp <= now]
        for k in expired:
            self._entries.pop(k, None)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    @staticmethod
    def _make_key(key: str, scope: str) -> str:
        return f"{scope}::{key}" if scope else key

    def is_recent(self, key: str, *, scope: str = "") -> bool:
        now = self._clock()
        self._evict_expired(now)
        full_key = self._make_key(key, scope)
        exp = self._entries.get(full_key)
        return exp is not None and exp > now

    def check_and_mark(self, key: str, *, scope: str = "") -> bool:
        if self.ttl_seconds <= 0:
            return False
        now = self._clock()
        self._evict_expired(now)
        full_key = self._make_key(key, scope)
        exp = self._entries.get(full_key)
        if exp is not None and exp > now:
            self._entries.move_to_end(full_key)
            return True
        self._entries[full_key] = now + self.ttl_seconds
        self._entries.move_to_end(full_key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)
        return False

    def clear(self) -> None:
        self._entries.clear()
