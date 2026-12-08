"""Async SQLite (WAL) persistence for unified Douyin + Bilibili watch store & legacy migration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

from .models import (
    VALID_PLATFORMS,
    VALID_VIDEO_STATES,
    VALID_WATCHLIST_STATES,
    VideoDigest,
    WatchConfig,
    WatchlistItem,
    make_media_key,
)

RETRY_BACKOFF_SECONDS: tuple[int, ...] = (3_600, 21_600, 86_400)  # 1h, 6h, 24h
MAX_RETRY_ATTEMPTS: int = 3
DEFAULT_WATCHLIST_TTL_SECONDS: int = 3 * 86_400  # 3 days
MAX_PENDING_WATCHLIST_ITEMS: int = 20

SELF_BROWSED_SOURCE_PREFIXES: tuple[str, ...] = (
    "rcmd",
    "popular",
    "zone",
    "search",
    "feed",
    "hot_search",
    "proactive",
)
EXEMPT_SKIP_SOURCES: frozenset[str] = frozenset(
    ("watchlist", "reactive", "frequent_up", "manual", "web_sandbox")
)

_NORM_SPACE_RE = re.compile(r"\s+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_SPLIT_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_STOP_CHARS = frozenset(
    "的了呢吗啊吧呀哦哈嗯你我他她它在是有和也都就很把被给让去来到着过么这那"
)
_CJK_STOP_BIGRAMS = frozenset(
    {
        "什么",
        "怎么",
        "这个",
        "那个",
        "一下",
        "可以",
        "不是",
        "没有",
        "今天",
        "明天",
        "昨天",
        "现在",
        "知道",
        "觉得",
        "真的",
        "还是",
        "就是",
        "我们",
        "你们",
        "他们",
        "已经",
        "刚才",
        "最近",
        "视频",
        "一下",
        "喜欢",
        "看看",
        "感觉",
    }
)
_BVID_EXTRACT_RE = re.compile(r"\b(BV[0-9A-Za-z]{10})\b")
_AWEME_EXTRACT_RE = re.compile(r"\b(\d{15,22})\b")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    media_key TEXT PRIMARY KEY,
    platform TEXT NOT NULL DEFAULT 'douyin',
    media_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('discovered','watched','shared','skipped','failed')),
    media_type TEXT NOT NULL DEFAULT 'video',
    source_channel TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    author_id TEXT NOT NULL DEFAULT '',
    author_name TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    desc TEXT NOT NULL DEFAULT '',
    share_url TEXT NOT NULL DEFAULT '',
    mode_used TEXT NOT NULL DEFAULT '',
    digest_json TEXT,
    last_error TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL,
    shared_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_videos_platform_updated
    ON videos (platform, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_videos_state_retry
    ON videos (state, next_retry_at);
CREATE INDEX IF NOT EXISTS idx_videos_content_hash
    ON videos (content_hash);
CREATE INDEX IF NOT EXISTS idx_videos_updated_at
    ON videos (updated_at DESC);

CREATE TABLE IF NOT EXISTS daily_usage (
    date TEXT PRIMARY KEY,
    watches INTEGER NOT NULL DEFAULT 0,
    shares INTEGER NOT NULL DEFAULT 0,
    tokens_est INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS circuit_breaker (
    key TEXT PRIMARY KEY,
    reason TEXT NOT NULL DEFAULT '',
    opened_at REAL NOT NULL,
    cooldown_until REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL DEFAULT 'bilibili',
    media_key TEXT NOT NULL DEFAULT '',
    target_ref TEXT NOT NULL,
    title_hint TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    recommender TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','done','skipped','expired')),
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_watchlist_state_created
    ON watchlist (state, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_watchlist_expires
    ON watchlist (state, expires_at);

CREATE TABLE IF NOT EXISTS watch_taste (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_key TEXT NOT NULL,
    platform TEXT NOT NULL DEFAULT 'bilibili',
    tname TEXT NOT NULL DEFAULT '',
    up_mid TEXT NOT NULL DEFAULT '',
    up_name TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    self_score REAL,
    source_tag TEXT NOT NULL DEFAULT '',
    watched_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_watch_taste_watched_at
    ON watch_taste (watched_at DESC);
CREATE INDEX IF NOT EXISTS idx_watch_taste_up_mid
    ON watch_taste (up_mid, watched_at DESC);
CREATE INDEX IF NOT EXISTS idx_watch_taste_media_key
    ON watch_taste (media_key);

CREATE TABLE IF NOT EXISTS replied_comments (
    rpid INTEGER PRIMARY KEY,
    feed_kind TEXT NOT NULL DEFAULT 'at',
    oid INTEGER NOT NULL DEFAULT 0,
    bvid TEXT NOT NULL DEFAULT '',
    sender_mid TEXT NOT NULL DEFAULT '',
    sender_name TEXT NOT NULL DEFAULT '',
    incoming_text TEXT NOT NULL DEFAULT '',
    reply_text TEXT NOT NULL DEFAULT '',
    decision TEXT NOT NULL DEFAULT 'reply',
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_replied_comments_created_at
    ON replied_comments (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_replied_comments_decision_created
    ON replied_comments (decision, created_at DESC);
"""


@dataclass(slots=True)
class BudgetStatus:
    """Result of checking daily soft/hard usage caps."""

    allowed: bool
    soft_exceeded: bool
    hard_exceeded: bool
    reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)


def make_content_hash(author: str, desc: str) -> str:
    """Compute a stable Layer-2 dedup hash from author and normalized description."""
    norm_author = _NORM_SPACE_RE.sub(" ", (author or "").strip().lower())
    norm_desc = _NORM_SPACE_RE.sub(" ", (desc or "").strip().lower())
    if not norm_author and not norm_desc:
        return ""
    payload = f"{norm_author}\x1f{norm_desc}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _is_self_browsed_source(source_tag: str) -> bool:
    """Return True only for self-discovered browse sources (never watchlist/reactive/frequent_up/manual)."""
    tag = str(source_tag or "").strip().lower()
    if not tag:
        return False
    base = tag.split(":", 1)[0].strip()
    if tag in EXEMPT_SKIP_SOURCES or base in EXEMPT_SKIP_SOURCES:
        return False
    return base in SELF_BROWSED_SOURCE_PREFIXES or any(
        tag.startswith(prefix) for prefix in SELF_BROWSED_SOURCE_PREFIXES
    )


def _extract_match_tokens(text: str) -> set[str]:
    """Zero-dependency tokenizer combining ASCII words and filtered CJK 2-grams."""
    raw = str(text or "").strip().lower()
    if not raw:
        return set()
    tokens: set[str] = set()
    for word in _ASCII_WORD_RE.findall(raw):
        if len(word) >= 2:
            tokens.add(word)
    for run in _CJK_SPLIT_RE.findall(raw):
        # Split CJK run on ultra-common 1-char particles to keep content bigrams sharp
        buf: list[str] = []
        segments: list[str] = []
        for ch in run:
            if ch in _CJK_STOP_CHARS:
                if buf:
                    segments.append("".join(buf))
                    buf = []
            else:
                buf.append(ch)
        if buf:
            segments.append("".join(buf))
        for seg in segments:
            if len(seg) < 2:
                continue
            for idx in range(len(seg) - 1):
                bg = seg[idx : idx + 2]
                if bg not in _CJK_STOP_BIGRAMS:
                    tokens.add(bg)
    return tokens


def compute_text_relevance(query_text: str, doc_text: str) -> float:
    """Compute lightweight [0.0, 1.0] CJK 2-gram + word token overlap score."""
    q_tokens = _extract_match_tokens(query_text)
    d_tokens = _extract_match_tokens(doc_text)
    if not q_tokens or not d_tokens:
        return 0.0
    inter = q_tokens & d_tokens
    if not inter:
        return 0.0
    q_cov = len(inter) / len(q_tokens)
    dice = (2.0 * len(inter)) / (len(q_tokens) + len(d_tokens))
    return round(min(1.0, 0.85 * q_cov + 0.15 * dice), 4)


def _infer_watchlist_platform_and_key(
    target_ref: str,
    platform: str = "",
    media_key: str = "",
) -> tuple[str, str]:
    cleaned_ref = str(target_ref or "").strip()
    cleaned_key = str(media_key or "").strip()
    plat = str(platform or "").strip().lower()

    if not plat:
        if cleaned_key.startswith("douyin:") or any(
            tok in cleaned_ref.lower() for tok in ("douyin.com", "iesdouyin.com", "v.douyin")
        ):
            plat = "douyin"
        elif cleaned_key.startswith("bilibili:") or any(
            tok in cleaned_ref.lower() for tok in ("bilibili.com", "b23.tv", "bili2233.cn")
        ) or _BVID_EXTRACT_RE.search(cleaned_ref):
            plat = "bilibili"
        else:
            plat = "bilibili"
    if plat not in VALID_PLATFORMS and plat != "auto":
        plat = "bilibili"

    if not cleaned_key:
        bv_match = _BVID_EXTRACT_RE.search(cleaned_ref)
        if bv_match:
            cleaned_key = make_media_key("bilibili", bv_match.group(1))
            plat = "bilibili"
        elif plat == "douyin":
            aweme_match = _AWEME_EXTRACT_RE.search(cleaned_ref)
            if aweme_match:
                cleaned_key = make_media_key("douyin", aweme_match.group(1))
    return plat, cleaned_key[:160]


def _local_tzinfo(tz_name: str = "Asia/Shanghai") -> Any:
    """Resolve Asia/Shanghai tzinfo with zero-tzdata UTC+8 fallback (matching bridge.py)."""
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


def _default_date_str() -> str:
    return datetime.now(_local_tzinfo()).strftime("%Y-%m-%d")


def _split_media_key(
    media_key_or_id: str,
    platform: str | None = None,
) -> tuple[str, str, str]:
    """Normalize `(media_key, platform, media_id)` from either composite key or raw ID."""
    raw = (media_key_or_id or "").strip()
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if prefix.lower() in VALID_PLATFORMS and rest:
            plat = prefix.lower()
            return f"{plat}:{rest}", plat, rest
    plat = (platform or "douyin").strip().lower()
    if plat not in VALID_PLATFORMS:
        plat = "douyin"
    return make_media_key(plat, raw), plat, raw


def migrate_legacy_douyin_data(
    legacy_data_dir: str | Path,
    new_data_dir: str | Path,
) -> dict[str, Any]:
    """Idempotently migrate legacy `astrbot_plugin_douyin_watch` data into `video_watch`.

    Preserves:
    - `browser_profile/` (live Edge persistent login profile)
    - `dm_peer_map.json` (Douyin peer UID <-> friend nickname mapping)
    - `douyin_watch.sqlite3` -> `video_watch.sqlite3` (rows prefixed with `douyin:`)
    """
    legacy_dir = Path(legacy_data_dir)
    new_dir = Path(new_data_dir)
    result: dict[str, Any] = {
        "migrated": False,
        "already_migrated": False,
        "legacy_found": legacy_dir.is_dir(),
        "browser_profile_copied": False,
        "peer_map_copied": False,
        "videos_imported": 0,
        "usage_imported": 0,
        "breakers_imported": 0,
    }
    if not legacy_dir.is_dir():
        return result

    new_dir.mkdir(parents=True, exist_ok=True)
    marker_file = new_dir / ".migrated_from_douyin_watch.json"
    if marker_file.is_file():
        result["already_migrated"] = True
        return result

    # 1. Copy Edge persistent browser profile if not yet present in new_dir
    for profile_name in ("browser_profile", "edge_profile"):
        src_profile = legacy_dir / profile_name
        dst_profile = new_dir / profile_name
        if src_profile.is_dir() and not dst_profile.exists():
            shutil.copytree(src_profile, dst_profile, dirs_exist_ok=True)
            result["browser_profile_copied"] = True

    # 2. Copy dm_peer_map.json if absent in new_dir
    src_map = legacy_dir / "dm_peer_map.json"
    dst_map = new_dir / "dm_peer_map.json"
    if src_map.is_file() and not dst_map.exists():
        shutil.copy2(src_map, dst_map)
        result["peer_map_copied"] = True

    # 3. Migrate legacy SQLite rows (INSERT OR IGNORE -> never overwrites newer entries)
    src_db = legacy_dir / "douyin_watch.sqlite3"
    dst_db = new_dir / "video_watch.sqlite3"
    if src_db.is_file():
        old_conn = sqlite3.connect(str(src_db))
        old_conn.row_factory = sqlite3.Row
        new_conn = sqlite3.connect(str(dst_db))
        try:
            new_conn.execute("PRAGMA journal_mode=WAL;")
            new_conn.executescript(_SCHEMA_SQL)

            # Videos table
            old_tables = {
                str(r[0])
                for r in old_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "videos" in old_tables:
                for row in old_conn.execute("SELECT * FROM videos").fetchall():
                    row_d = dict(row)
                    aweme_id = str(row_d.get("aweme_id") or "").strip()
                    if not aweme_id:
                        continue
                    mkey = make_media_key("douyin", aweme_id)
                    digest_raw = row_d.get("digest_json")
                    author_name = ""
                    title = str(row_d.get("desc") or "")
                    share_url = f"https://www.douyin.com/{'note' if row_d.get('media_type') == 'note' else 'video'}/{aweme_id}"
                    mode_used = ""
                    if digest_raw:
                        try:
                            d_obj = json.loads(str(digest_raw))
                            if isinstance(d_obj, dict):
                                d_obj.setdefault("platform", "douyin")
                                d_obj.setdefault("media_id", aweme_id)
                                d_obj.setdefault("media_key", mkey)
                                author_name = str(d_obj.get("author_name") or "")
                                title = str(d_obj.get("title_or_desc") or title)
                                share_url = str(d_obj.get("share_url") or share_url)
                                mode_used = str(d_obj.get("mode_used") or "")
                                digest_raw = json.dumps(d_obj, ensure_ascii=False)
                        except json.JSONDecodeError:
                            pass

                    cur = new_conn.execute(
                        """
                        INSERT OR IGNORE INTO videos (
                            media_key, platform, media_id, state, media_type, source_channel,
                            content_hash, author_id, author_name, title, desc, share_url,
                            mode_used, digest_json, last_error, attempts, next_retry_at,
                            shared_at, created_at, updated_at
                        ) VALUES (?, 'douyin', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mkey,
                            aweme_id,
                            str(row_d.get("state") or "discovered"),
                            str(row_d.get("media_type") or "video"),
                            str(row_d.get("source_channel") or ""),
                            str(row_d.get("content_hash") or ""),
                            str(row_d.get("author_id") or ""),
                            author_name,
                            title[:500],
                            str(row_d.get("desc") or "")[:500],
                            share_url,
                            mode_used,
                            digest_raw,
                            str(row_d.get("last_error") or ""),
                            int(row_d.get("attempts") or 0),
                            row_d.get("next_retry_at"),
                            row_d.get("shared_at"),
                            float(row_d.get("created_at") or time.time()),
                            float(row_d.get("updated_at") or time.time()),
                        ),
                    )
                    if cur.rowcount > 0:
                        result["videos_imported"] += 1

            if "daily_usage" in old_tables:
                for row in old_conn.execute("SELECT * FROM daily_usage").fetchall():
                    cur = new_conn.execute(
                        """
                        INSERT OR IGNORE INTO daily_usage (date, watches, shares, tokens_est)
                        VALUES (?, ?, ?, ?)
                        """,
                        (row["date"], row["watches"], row["shares"], row["tokens_est"]),
                    )
                    if cur.rowcount > 0:
                        result["usage_imported"] += 1

            if "circuit_breaker" in old_tables:
                for row in old_conn.execute("SELECT * FROM circuit_breaker").fetchall():
                    cur = new_conn.execute(
                        """
                        INSERT OR IGNORE INTO circuit_breaker (key, reason, opened_at, cooldown_until)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            row["key"],
                            row["reason"],
                            row["opened_at"],
                            row["cooldown_until"],
                        ),
                    )
                    if cur.rowcount > 0:
                        result["breakers_imported"] += 1

            new_conn.commit()
        finally:
            old_conn.close()
            new_conn.close()

    result["migrated"] = True
    marker_payload = {
        "migrated_at": time.time(),
        "legacy_dir": str(legacy_dir),
        **result,
    }
    marker_file.write_text(
        json.dumps(marker_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


class WatchStore:
    """Async SQLite store managing unified multi-platform video state, caches, quotas, and breakers."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], float] | None = None,
        date_fn: Callable[[], str] | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._clock = clock or time.time
        self._date_fn = date_fn or _default_date_str
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> WatchStore:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def initialize(self) -> None:
        async with self._lock:
            if self._conn is not None:
                return
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            await conn.executescript(_SCHEMA_SQL)
            await conn.commit()
            self._conn = conn

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("WatchStore is not initialized; call await store.initialize() first.")
        return self._conn

    # ------------------------------------------------------------------
    # Video State Machine
    # ------------------------------------------------------------------

    async def record_discovered(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        media_type: str = "video",
        source_channel: str = "",
        content_hash: str = "",
        author_id: str = "",
        author_name: str = "",
        title: str = "",
        desc: str = "",
        share_url: str = "",
    ) -> bool:
        mkey, plat, mid = _split_media_key(media_key_or_id, platform)
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                """
                INSERT OR IGNORE INTO videos (
                    media_key, platform, media_id, state, media_type, source_channel,
                    content_hash, author_id, author_name, title, desc, share_url,
                    mode_used, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, ?, ?, 'discovered', ?, ?, ?, ?, ?, ?, ?, ?, '', NULL, '', 0, NULL, NULL, ?, ?)
                """,
                (
                    mkey,
                    plat,
                    mid,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    content_hash,
                    author_id,
                    author_name[:120],
                    (title or desc)[:500],
                    desc[:500],
                    share_url,
                    now,
                    now,
                ),
            )
            await conn.commit()
            return cur.rowcount > 0

    mark_discovered = record_discovered

    async def mark_watched(
        self,
        media_key_or_id: str,
        digest: VideoDigest,
        *,
        platform: str | None = None,
        content_hash: str = "",
        source_channel: str = "",
        author_id: str = "",
    ) -> bool:
        if not getattr(digest, "cacheable", True) or getattr(digest, "is_pure_ad", False):
            return False
        mkey, plat, mid = _split_media_key(
            media_key_or_id, platform or digest.platform
        )
        now = self._clock()
        digest_json = digest.to_json()
        effective_hash = content_hash or make_content_hash(
            digest.author_name, digest.title_or_desc
        )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    media_key, platform, media_id, state, media_type, source_channel,
                    content_hash, author_id, author_name, title, desc, share_url,
                    mode_used, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, ?, ?, 'watched', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', 0, NULL, NULL, ?, ?)
                ON CONFLICT(media_key) DO UPDATE SET
                    state = CASE WHEN videos.state = 'shared' THEN 'shared' ELSE 'watched' END,
                    media_type = excluded.media_type,
                    source_channel = CASE WHEN excluded.source_channel != '' THEN excluded.source_channel ELSE videos.source_channel END,
                    content_hash = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE videos.content_hash END,
                    author_id = CASE WHEN excluded.author_id != '' THEN excluded.author_id ELSE videos.author_id END,
                    author_name = CASE WHEN excluded.author_name != '' THEN excluded.author_name ELSE videos.author_name END,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE videos.title END,
                    desc = CASE WHEN excluded.desc != '' THEN excluded.desc ELSE videos.desc END,
                    share_url = CASE WHEN excluded.share_url != '' THEN excluded.share_url ELSE videos.share_url END,
                    mode_used = excluded.mode_used,
                    digest_json = excluded.digest_json,
                    last_error = '',
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    mkey,
                    plat,
                    mid,
                    digest.media_type,
                    source_channel,
                    effective_hash,
                    author_id or getattr(digest, "up_mid", ""),
                    digest.author_name[:120],
                    digest.title_or_desc[:500],
                    digest.title_or_desc[:500],
                    digest.share_url,
                    digest.mode_used,
                    digest_json,
                    now,
                    now,
                ),
            )
            await conn.commit()
        return True

    async def save_digest(
        self,
        digest_or_key: VideoDigest | str,
        digest: VideoDigest | None = None,
        *,
        platform: str | None = None,
        content_hash: str = "",
        source_channel: str = "",
        author_id: str = "",
    ) -> bool:
        """Persist a VideoDigest into cache; refuses non-cacheable or pure-ad digests."""
        if isinstance(digest_or_key, VideoDigest):
            target_digest = digest_or_key
            key = target_digest.media_key or target_digest.media_id
        else:
            if digest is None:
                raise ValueError("save_digest requires a VideoDigest instance")
            target_digest = digest
            key = digest_or_key
        if not getattr(target_digest, "cacheable", True) or getattr(
            target_digest, "is_pure_ad", False
        ):
            return False
        return await self.mark_watched(
            key,
            target_digest,
            platform=platform or target_digest.platform,
            content_hash=content_hash,
            source_channel=source_channel or getattr(target_digest, "source_tag", ""),
            author_id=author_id or getattr(target_digest, "up_mid", ""),
        )

    async def mark_shared(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        digest: VideoDigest | None = None,
        content_hash: str = "",
    ) -> None:
        mkey, plat, mid = _split_media_key(
            media_key_or_id, platform or (digest.platform if digest else None)
        )
        now = self._clock()
        digest_json = (
            digest.to_json()
            if (
                digest is not None
                and getattr(digest, "cacheable", True)
                and not getattr(digest, "is_pure_ad", False)
            )
            else None
        )
        media_type = digest.media_type if digest is not None else "video"
        title = digest.title_or_desc[:500] if digest is not None else ""
        author_name = digest.author_name[:120] if digest is not None else ""
        share_url = digest.share_url if digest is not None else ""
        mode_used = digest.mode_used if digest is not None else ""
        effective_hash = content_hash or (
            make_content_hash(digest.author_name, digest.title_or_desc)
            if digest is not None
            else ""
        )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    media_key, platform, media_id, state, media_type, source_channel,
                    content_hash, author_id, author_name, title, desc, share_url,
                    mode_used, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, ?, ?, 'shared', ?, '', ?, '', ?, ?, ?, ?, ?, ?, '', 0, NULL, ?, ?, ?)
                ON CONFLICT(media_key) DO UPDATE SET
                    state = 'shared',
                    digest_json = COALESCE(excluded.digest_json, videos.digest_json),
                    content_hash = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE videos.content_hash END,
                    author_name = CASE WHEN excluded.author_name != '' THEN excluded.author_name ELSE videos.author_name END,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE videos.title END,
                    share_url = CASE WHEN excluded.share_url != '' THEN excluded.share_url ELSE videos.share_url END,
                    mode_used = CASE WHEN excluded.mode_used != '' THEN excluded.mode_used ELSE videos.mode_used END,
                    shared_at = excluded.shared_at,
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    mkey,
                    plat,
                    mid,
                    media_type,
                    effective_hash,
                    author_name,
                    title,
                    title,
                    share_url,
                    mode_used,
                    digest_json,
                    now,
                    now,
                    now,
                ),
            )
            await conn.commit()

    async def mark_skipped(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        reason: str = "",
        media_type: str = "video",
        source_channel: str = "",
        content_hash: str = "",
        desc: str = "",
    ) -> None:
        mkey, plat, mid = _split_media_key(media_key_or_id, platform)
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    media_key, platform, media_id, state, media_type, source_channel,
                    content_hash, author_id, author_name, title, desc, share_url,
                    mode_used, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, ?, ?, 'skipped', ?, ?, ?, '', '', ?, ?, '', '', NULL, ?, 0, NULL, NULL, ?, ?)
                ON CONFLICT(media_key) DO UPDATE SET
                    state = 'skipped',
                    last_error = excluded.last_error,
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    mkey,
                    plat,
                    mid,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    content_hash,
                    desc[:500],
                    desc[:500],
                    reason[:500],
                    now,
                    now,
                ),
            )
            await conn.commit()

    async def mark_failed(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        error: str = "",
        max_attempts: int = MAX_RETRY_ATTEMPTS,
        media_type: str = "video",
        source_channel: str = "",
    ) -> tuple[int, float | None, bool]:
        mkey, plat, mid = _split_media_key(media_key_or_id, platform)
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                "SELECT attempts FROM videos WHERE media_key = ?", (mkey,)
            )
            row = await cur.fetchone()
            prev_attempts = int(row["attempts"]) if row is not None else 0
            attempts = prev_attempts + 1

            exhausted = attempts >= max_attempts
            if exhausted:
                next_retry_at: float | None = None
            else:
                backoff_idx = min(attempts - 1, len(RETRY_BACKOFF_SECONDS) - 1)
                next_retry_at = now + RETRY_BACKOFF_SECONDS[backoff_idx]

            await conn.execute(
                """
                INSERT INTO videos (
                    media_key, platform, media_id, state, media_type, source_channel,
                    content_hash, author_id, author_name, title, desc, share_url,
                    mode_used, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, ?, ?, 'failed', ?, ?, '', '', '', '', '', '', '', NULL, ?, ?, ?, NULL, ?, ?)
                ON CONFLICT(media_key) DO UPDATE SET
                    state = 'failed',
                    last_error = excluded.last_error,
                    attempts = excluded.attempts,
                    next_retry_at = excluded.next_retry_at,
                    updated_at = excluded.updated_at
                """,
                (
                    mkey,
                    plat,
                    mid,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    error[:500],
                    attempts,
                    next_retry_at,
                    now,
                    now,
                ),
            )
            await conn.commit()
            return attempts, next_retry_at, exhausted

    async def get_video(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
    ) -> dict[str, Any] | None:
        mkey, _, _ = _split_media_key(media_key_or_id, platform)
        conn = self._require_conn()
        cur = await conn.execute("SELECT * FROM videos WHERE media_key = ?", (mkey,))
        row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def list_videos(
        self,
        *,
        state: str | None = None,
        platform: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if state is not None:
            if state not in VALID_VIDEO_STATES:
                raise ValueError(f"Invalid video state: {state!r}")
            clauses.append("state = ?")
            params.append(state)
        if platform is not None and platform != "all":
            if platform not in VALID_PLATFORMS:
                raise ValueError(f"Invalid platform: {platform!r}")
            clauses.append("platform = ?")
            params.append(platform)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        cur = await conn.execute(
            f"SELECT * FROM videos {where} ORDER BY updated_at DESC LIMIT ?",
            tuple(params),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_history(
        self,
        *,
        platform: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Return clean Visual Dashboard history cards (watched/shared/failed/skipped)."""
        rows = await self.list_videos(platform=platform, limit=limit)
        items: list[dict[str, Any]] = []
        for row in rows:
            summary = ""
            author = str(row.get("author_name") or "")
            title = str(row.get("title") or row.get("desc") or "")
            share_url = str(row.get("share_url") or "")
            mode_used = str(row.get("mode_used") or "")
            digest_raw = row.get("digest_json")
            if digest_raw:
                try:
                    d_obj = json.loads(str(digest_raw))
                    if isinstance(d_obj, dict):
                        summary = str(d_obj.get("summary") or "")
                        author = author or str(d_obj.get("author_name") or "")
                        title = title or str(d_obj.get("title_or_desc") or "")
                        share_url = share_url or str(d_obj.get("share_url") or "")
                        mode_used = mode_used or str(d_obj.get("mode_used") or "")
                except json.JSONDecodeError:
                    pass
            items.append(
                {
                    "media_key": str(row["media_key"]),
                    "platform": str(row["platform"]),
                    "media_id": str(row["media_id"]),
                    "title": title,
                    "author": author,
                    "summary": summary,
                    "state": str(row["state"]),
                    "mode_used": mode_used,
                    "share_url": share_url,
                    "updated_at": float(row["updated_at"]),
                }
            )
        return items

    async def list_retryable_videos(
        self,
        *,
        limit: int = 20,
        max_attempts: int = MAX_RETRY_ATTEMPTS,
    ) -> list[dict[str, Any]]:
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT * FROM videos
            WHERE state = 'failed'
              AND attempts < ?
              AND next_retry_at IS NOT NULL
              AND next_retry_at <= ?
            ORDER BY next_retry_at ASC
            LIMIT ?
            """,
            (max_attempts, now, max(1, int(limit))),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 3-Layer Deduplication & Digest Cache
    # ------------------------------------------------------------------

    async def is_duplicate(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        content_hash: str = "",
        blocked_states: tuple[str, ...] = ("watched", "shared", "skipped"),
        respect_failed_backoff: bool = True,
        max_attempts: int = MAX_RETRY_ATTEMPTS,
        share_cooldown_seconds: float | None = None,
    ) -> tuple[bool, str]:
        mkey, _, _ = _split_media_key(media_key_or_id, platform)
        now = self._clock()
        conn = self._require_conn()

        cur = await conn.execute(
            "SELECT state, attempts, next_retry_at, shared_at FROM videos WHERE media_key = ?",
            (mkey,),
        )
        row = await cur.fetchone()
        if row is not None:
            state = str(row["state"])
            if state in blocked_states:
                return True, f"layer1_media_key:{state}"
            if state == "failed" and respect_failed_backoff:
                attempts = int(row["attempts"])
                next_retry_at = row["next_retry_at"]
                if attempts >= max_attempts:
                    return True, "layer1_failed_exhausted"
                if next_retry_at is not None and float(next_retry_at) > now:
                    return True, "layer1_failed_backoff"
            if share_cooldown_seconds is not None and row["shared_at"] is not None:
                if now - float(row["shared_at"]) < share_cooldown_seconds:
                    return True, "layer3_recently_shared"

        if content_hash:
            cur2 = await conn.execute(
                """
                SELECT media_key, state, shared_at FROM videos
                WHERE content_hash = ?
                  AND media_key != ?
                  AND state IN ('watched', 'shared')
                LIMIT 1
                """,
                (content_hash, mkey),
            )
            dup_row = await cur2.fetchone()
            if dup_row is not None:
                return True, f"layer2_content_hash:{dup_row['media_key']}"

        return False, ""

    async def get_cached_digest(
        self,
        media_key_or_id: str,
        *,
        platform: str | None = None,
        ttl_seconds: int = 86_400,
    ) -> VideoDigest | None:
        mkey, _, _ = _split_media_key(media_key_or_id, platform)
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT digest_json, updated_at FROM videos WHERE media_key = ?",
            (mkey,),
        )
        row = await cur.fetchone()
        if row is None or not row["digest_json"]:
            return None
        updated_at = float(row["updated_at"])
        if ttl_seconds > 0 and (now - updated_at) > ttl_seconds:
            return None
        try:
            parsed = VideoDigest.from_json(str(row["digest_json"]))
        except (ValueError, TypeError):
            return None
        if not getattr(parsed, "cacheable", True) or getattr(parsed, "is_pure_ad", False):
            return None
        return parsed

    # ------------------------------------------------------------------
    # Daily Usage & Soft/Hard Caps
    # ------------------------------------------------------------------

    async def increment_usage(
        self,
        *,
        watches: int = 0,
        shares: int = 0,
        tokens_est: int = 0,
        date_str: str | None = None,
    ) -> dict[str, int]:
        day = date_str or self._date_fn()
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO daily_usage (date, watches, shares, tokens_est)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    watches = daily_usage.watches + excluded.watches,
                    shares = daily_usage.shares + excluded.shares,
                    tokens_est = daily_usage.tokens_est + excluded.tokens_est
                """,
                (day, max(0, int(watches)), max(0, int(shares)), max(0, int(tokens_est))),
            )
            await conn.commit()
            cur = await conn.execute(
                "SELECT watches, shares, tokens_est FROM daily_usage WHERE date = ?",
                (day,),
            )
            row = await cur.fetchone()
            return {
                "watches": int(row["watches"]) if row else 0,
                "shares": int(row["shares"]) if row else 0,
                "tokens_est": int(row["tokens_est"]) if row else 0,
            }

    async def refund_usage(
        self,
        *,
        watches: int = 0,
        shares: int = 0,
        date_str: str | None = None,
    ) -> dict[str, int]:
        """Refund daily watch/share count (e.g. when a watched video turns out to be a pure ad)."""
        day = date_str or self._date_fn()
        w_dec = max(0, int(watches))
        s_dec = max(0, int(shares))
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE daily_usage
                SET watches = MAX(0, watches - ?),
                    shares = MAX(0, shares - ?)
                WHERE date = ?
                """,
                (w_dec, s_dec, day),
            )
            await conn.commit()
            cur = await conn.execute(
                "SELECT watches, shares, tokens_est FROM daily_usage WHERE date = ?",
                (day,),
            )
            row = await cur.fetchone()
            return {
                "watches": int(row["watches"]) if row else 0,
                "shares": int(row["shares"]) if row else 0,
                "tokens_est": int(row["tokens_est"]) if row else 0,
            }

    async def get_daily_usage(self, date_str: str | None = None) -> dict[str, int]:
        day = date_str or self._date_fn()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT watches, shares, tokens_est FROM daily_usage WHERE date = ?",
            (day,),
        )
        row = await cur.fetchone()
        if row is None:
            return {"watches": 0, "shares": 0, "tokens_est": 0}
        return {
            "watches": int(row["watches"]),
            "shares": int(row["shares"]),
            "tokens_est": int(row["tokens_est"]),
        }

    async def check_daily_budget(
        self,
        config: WatchConfig,
        *,
        for_share: bool = False,
        date_str: str | None = None,
    ) -> BudgetStatus:
        usage = await self.get_daily_usage(date_str=date_str)
        watches = usage["watches"]
        shares = usage["shares"]
        tokens = usage["tokens_est"]

        soft_reasons: list[str] = []
        hard_reasons: list[str] = []

        if config.daily_watch_hard_cap > 0 and watches >= config.daily_watch_hard_cap:
            hard_reasons.append(
                f"watches_hard_cap({watches}/{config.daily_watch_hard_cap})"
            )
        elif config.daily_watch_soft_cap > 0 and watches >= config.daily_watch_soft_cap:
            soft_reasons.append(
                f"watches_soft_cap({watches}/{config.daily_watch_soft_cap})"
            )

        if config.daily_token_hard_cap > 0 and tokens >= config.daily_token_hard_cap:
            hard_reasons.append(
                f"tokens_hard_cap({tokens}/{config.daily_token_hard_cap})"
            )
        elif config.daily_token_soft_cap > 0 and tokens >= config.daily_token_soft_cap:
            soft_reasons.append(
                f"tokens_soft_cap({tokens}/{config.daily_token_soft_cap})"
            )

        if for_share and (
            config.daily_share_cap <= 0 or shares >= config.daily_share_cap
        ):
            hard_reasons.append(
                f"shares_cap({shares}/{max(0, config.daily_share_cap)})"
            )

        hard_exceeded = bool(hard_reasons)
        soft_exceeded = bool(soft_reasons) or hard_exceeded
        reason = "; ".join(hard_reasons or soft_reasons)
        return BudgetStatus(
            allowed=not hard_exceeded,
            soft_exceeded=soft_exceeded,
            hard_exceeded=hard_exceeded,
            reason=reason,
            usage=usage,
        )

    # ------------------------------------------------------------------
    # Circuit Breaker
    # ------------------------------------------------------------------

    async def open_circuit(
        self,
        key: str,
        reason: str,
        *,
        cooldown_seconds: int = 3_600,
    ) -> float:
        now = self._clock()
        cooldown_until = now + max(1, int(cooldown_seconds))
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO circuit_breaker (key, reason, opened_at, cooldown_until)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    reason = excluded.reason,
                    opened_at = excluded.opened_at,
                    cooldown_until = excluded.cooldown_until
                """,
                (key, reason[:500], now, cooldown_until),
            )
            await conn.commit()
        return cooldown_until

    async def is_circuit_open(self, key: str) -> tuple[bool, str, float]:
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT reason, cooldown_until FROM circuit_breaker WHERE key = ?",
            (key,),
        )
        row = await cur.fetchone()
        if row is None:
            return False, "", 0.0
        cooldown_until = float(row["cooldown_until"])
        remaining = cooldown_until - now
        if remaining > 0:
            return True, str(row["reason"]), remaining
        return False, "", 0.0

    async def reset_circuit(self, key: str) -> None:
        async with self._lock:
            conn = self._require_conn()
            await conn.execute("DELETE FROM circuit_breaker WHERE key = ?", (key,))
            await conn.commit()

    async def reset_all_circuits(self) -> None:
        async with self._lock:
            conn = self._require_conn()
            await conn.execute("DELETE FROM circuit_breaker")
            await conn.commit()

    async def list_open_circuits(self) -> list[dict[str, Any]]:
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT key, reason, opened_at, cooldown_until
            FROM circuit_breaker
            WHERE cooldown_until > ?
            ORDER BY cooldown_until ASC
            """,
            (now,),
        )
        rows = await cur.fetchall()
        return [
            {
                "key": str(r["key"]),
                "reason": str(r["reason"]),
                "opened_at": float(r["opened_at"]),
                "cooldown_until": float(r["cooldown_until"]),
                "remaining_s": round(max(0.0, float(r["cooldown_until"]) - now), 1),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Watchlist (User-Recommended Queue, 3-Day TTL, Max 20 Pending)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_watchlist_item(row: Any) -> WatchlistItem:
        return WatchlistItem(
            id=int(row["id"]),
            platform=str(row["platform"] or "bilibili"),
            media_key=str(row["media_key"] or ""),
            target_ref=str(row["target_ref"] or ""),
            title_hint=str(row["title_hint"] or ""),
            note=str(row["note"] or ""),
            recommender=str(row["recommender"] or ""),
            state=str(row["state"] or "pending"),
            created_at=float(row["created_at"]),
            expires_at=float(row["expires_at"]),
        )

    async def expire_stale_watchlist(self) -> int:
        """Mark expired pending watchlist items as `expired` and return count updated."""
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                """
                UPDATE watchlist
                SET state = 'expired', updated_at = ?
                WHERE state = 'pending' AND expires_at > 0 AND expires_at <= ?
                """,
                (now, now),
            )
            await conn.commit()
            return int(cur.rowcount or 0)

    async def add_watchlist_item(
        self,
        target_ref: str,
        *,
        platform: str = "",
        media_key: str = "",
        title_hint: str = "",
        note: str = "",
        recommender: str = "",
        ttl_seconds: int = DEFAULT_WATCHLIST_TTL_SECONDS,
        max_pending: int = MAX_PENDING_WATCHLIST_ITEMS,
    ) -> WatchlistItem:
        """Add or refresh a user-recommended item in the watchlist (deduped, capped at max_pending)."""
        cleaned_target = str(target_ref or "").strip()
        if not cleaned_target:
            raise ValueError("target_ref must not be empty")
        plat, norm_mkey = _infer_watchlist_platform_and_key(
            cleaned_target, platform=platform, media_key=media_key
        )
        now = self._clock()
        expires_at = now + max(60, int(ttl_seconds))
        cap = max(1, int(max_pending))

        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE watchlist
                SET state = 'expired', updated_at = ?
                WHERE state = 'pending' AND expires_at > 0 AND expires_at <= ?
                """,
                (now, now),
            )

            # Dedupe active pending entry by media_key (when present) or target_ref
            if norm_mkey:
                cur = await conn.execute(
                    """
                    SELECT * FROM watchlist
                    WHERE state = 'pending' AND (media_key = ? OR target_ref = ?)
                    ORDER BY id DESC LIMIT 1
                    """,
                    (norm_mkey, cleaned_target),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM watchlist
                    WHERE state = 'pending' AND target_ref = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (cleaned_target,),
                )
            existing = await cur.fetchone()
            if existing is not None:
                new_title = title_hint.strip()[:200] or str(existing["title_hint"] or "")
                new_note = note.strip()[:300] or str(existing["note"] or "")
                new_rec = recommender.strip()[:80] or str(existing["recommender"] or "")
                new_mkey = norm_mkey or str(existing["media_key"] or "")
                await conn.execute(
                    """
                    UPDATE watchlist
                    SET platform = ?, media_key = ?, title_hint = ?, note = ?,
                        recommender = ?, expires_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        plat,
                        new_mkey,
                        new_title,
                        new_note,
                        new_rec,
                        expires_at,
                        now,
                        int(existing["id"]),
                    ),
                )
                await conn.commit()
                cur2 = await conn.execute(
                    "SELECT * FROM watchlist WHERE id = ?", (int(existing["id"]),)
                )
                refreshed = await cur2.fetchone()
                return self._row_to_watchlist_item(refreshed)

            # Evict oldest pending entries if at/above cap
            cur_cnt = await conn.execute(
                "SELECT id FROM watchlist WHERE state = 'pending' ORDER BY created_at ASC, id ASC"
            )
            pending_ids = [int(r["id"]) for r in await cur_cnt.fetchall()]
            overflow = len(pending_ids) - (cap - 1)
            if overflow > 0:
                evict_ids = pending_ids[:overflow]
                placeholders = ",".join("?" for _ in evict_ids)
                await conn.execute(
                    f"DELETE FROM watchlist WHERE id IN ({placeholders})",
                    tuple(evict_ids),
                )

            cur_ins = await conn.execute(
                """
                INSERT INTO watchlist (
                    platform, media_key, target_ref, title_hint, note,
                    recommender, state, reason, created_at, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', '', ?, ?, ?)
                """,
                (
                    plat,
                    norm_mkey,
                    cleaned_target[:300],
                    title_hint.strip()[:200],
                    note.strip()[:300],
                    recommender.strip()[:80],
                    now,
                    expires_at,
                    now,
                ),
            )
            await conn.commit()
            new_id = int(cur_ins.lastrowid or 0)
            cur_new = await conn.execute("SELECT * FROM watchlist WHERE id = ?", (new_id,))
            row = await cur_new.fetchone()
            return self._row_to_watchlist_item(row)

    async def list_watchlist(
        self,
        state: str | None = "pending",
        *,
        include_expired: bool = False,
        limit: int = 50,
    ) -> list[WatchlistItem]:
        """List watchlist items (always expiring stale pending rows first for consistency)."""
        await self.expire_stale_watchlist()
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if state is not None and state != "all":
            if state not in VALID_WATCHLIST_STATES:
                raise ValueError(f"Invalid watchlist state: {state!r}")
            clauses.append("state = ?")
            params.append(state)
        elif not include_expired:
            clauses.append("state != 'expired'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = (
            "ORDER BY created_at ASC, id ASC"
            if state == "pending"
            else "ORDER BY updated_at DESC, id DESC"
        )
        params.append(max(1, int(limit)))
        cur = await conn.execute(
            f"SELECT * FROM watchlist {where} {order} LIMIT ?",
            tuple(params),
        )
        rows = await cur.fetchall()
        return [self._row_to_watchlist_item(r) for r in rows]

    async def pop_next_watchlist_item(self) -> WatchlistItem | None:
        """Return the oldest active pending watchlist item (caller marks done/skipped after watching)."""
        await self.expire_stale_watchlist()
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT * FROM watchlist
            WHERE state = 'pending'
            ORDER BY created_at ASC, id ASC
            LIMIT 1
            """
        )
        row = await cur.fetchone()
        return self._row_to_watchlist_item(row) if row is not None else None

    async def mark_watchlist_state(
        self,
        item_id: int,
        state: str,
        reason: str = "",
    ) -> bool:
        """Transition a watchlist item to `pending|done|skipped|expired`."""
        cleaned_state = str(state or "").strip().lower()
        if cleaned_state not in VALID_WATCHLIST_STATES:
            raise ValueError(f"Invalid watchlist state: {state!r}")
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                """
                UPDATE watchlist
                SET state = ?, reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (cleaned_state, str(reason or "")[:300], now, int(item_id)),
            )
            await conn.commit()
            return int(cur.rowcount or 0) > 0

    async def delete_watchlist_item(self, item_id: int) -> bool:
        """Permanently delete a watchlist item by ID."""
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute("DELETE FROM watchlist WHERE id = ?", (int(item_id),))
            await conn.commit()
            return int(cur.rowcount or 0) > 0

    # ------------------------------------------------------------------
    # Watch Taste Tracking, UP Skip Filter & 24h Frequency Counts
    # ------------------------------------------------------------------

    async def record_watch_taste(
        self,
        media_key: str,
        *,
        platform: str = "bilibili",
        tname: str = "",
        up_mid: str = "",
        up_name: str = "",
        title: str = "",
        self_score: float | None = None,
        source_tag: str = "",
        watched_at: float | None = None,
    ) -> int:
        """Record a watched item's zone, creator, self_score, and source_tag for taste learning."""
        mkey, plat, _ = _split_media_key(media_key, platform)
        ts = self._clock() if watched_at is None else float(watched_at)
        clamped_score: float | None = None
        if self_score is not None and not isinstance(self_score, bool):
            try:
                num = float(self_score)
                if num == num:
                    clamped_score = round(max(1.0, min(10.0, num)), 2)
            except (TypeError, ValueError):
                clamped_score = None

        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                """
                INSERT INTO watch_taste (
                    media_key, platform, tname, up_mid, up_name, title,
                    self_score, source_tag, watched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mkey,
                    plat,
                    str(tname or "").strip()[:60],
                    str(up_mid or "").strip()[:64],
                    str(up_name or "").strip()[:120],
                    str(title or "").strip()[:200],
                    clamped_score,
                    str(source_tag or "").strip()[:80],
                    ts,
                ),
            )
            await conn.commit()
            return int(cur.lastrowid or 0)

    async def get_recent_taste_summary(self, days: int = 7) -> dict[str, Any]:
        """Summarize recent watch zones, average scores, liked/disliked zones, and recent items."""
        now = self._clock()
        cutoff = now - max(1, int(days)) * 86_400.0
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT media_key, platform, tname, up_mid, up_name, title,
                   self_score, source_tag, watched_at
            FROM watch_taste
            WHERE watched_at >= ?
            ORDER BY watched_at DESC
            """,
            (cutoff,),
        )
        rows = await cur.fetchall()

        zone_buckets: dict[str, dict[str, Any]] = {}
        all_scores: list[float] = []
        recent_items: list[dict[str, Any]] = []

        for r in rows:
            score = float(r["self_score"]) if r["self_score"] is not None else None
            if score is not None:
                all_scores.append(score)
            zone = str(r["tname"] or "").strip() or (
                "抖音" if str(r["platform"] or "") == "douyin" else "未分区"
            )
            bucket = zone_buckets.setdefault(zone, {"count": 0, "scores": []})
            bucket["count"] += 1
            if score is not None:
                bucket["scores"].append(score)

            if len(recent_items) < 15:
                recent_items.append(
                    {
                        "media_key": str(r["media_key"]),
                        "platform": str(r["platform"]),
                        "tname": str(r["tname"] or ""),
                        "up_mid": str(r["up_mid"] or ""),
                        "up_name": str(r["up_name"] or ""),
                        "title": str(r["title"] or ""),
                        "self_score": score,
                        "source_tag": str(r["source_tag"] or ""),
                        "watched_at": float(r["watched_at"]),
                    }
                )

        zones: list[dict[str, Any]] = []
        liked: list[str] = []
        disliked: list[str] = []
        for tname, info in zone_buckets.items():
            scores = info["scores"]
            avg = round(sum(scores) / len(scores), 2) if scores else None
            zones.append(
                {
                    "tname": tname,
                    "count": int(info["count"]),
                    "scored_count": len(scores),
                    "avg_score": avg,
                }
            )
            if avg is not None:
                if avg >= 7.5:
                    liked.append(tname)
                elif avg <= 4.5:
                    disliked.append(tname)

        zones.sort(
            key=lambda z: (
                z["avg_score"] if z["avg_score"] is not None else -1.0,
                z["count"],
            ),
            reverse=True,
        )
        overall_avg = round(sum(all_scores) / len(all_scores), 2) if all_scores else None

        summary_text = ""
        if rows:
            head = (
                f"近{days}天看过{len(rows)}条（均分{overall_avg:.1f}）"
                if overall_avg is not None
                else f"近{days}天看过{len(rows)}条"
            )
            parts = [head]
            if liked:
                liked_bits = [
                    f"{z['tname']}({z['avg_score']:.1f}分/{z['count']}条)"
                    for z in zones
                    if z["tname"] in liked
                ][:4]
                parts.append("偏爱：" + "、".join(liked_bits))
            if disliked:
                disliked_bits = [
                    f"{z['tname']}({z['avg_score']:.1f}分/{z['count']}条)"
                    for z in zones
                    if z["tname"] in disliked
                ][:3]
                parts.append("兴致偏低：" + "、".join(disliked_bits))
            elif not liked and zones:
                top_bits = [f"{z['tname']}({z['count']}条)" for z in zones[:4]]
                parts.append("常看：" + "、".join(top_bits))
            summary_text = "；".join(parts)

        return {
            "days": int(days),
            "total_count": len(rows),
            "scored_count": len(all_scores),
            "avg_score": overall_avg,
            "zones": zones,
            "liked": liked,
            "disliked": disliked,
            "recent_items": recent_items,
            "summary_text": summary_text,
        }

    async def get_skipped_ups(
        self,
        *,
        window_days: int = 14,
        min_videos: int = 3,
        max_avg: float = 4.0,
        skip_days: int = 30,
    ) -> dict[str, dict[str, Any]]:
        """Identify UPs to temporarily skip based purely on self-browsed low scores.

        Only counts self-browsed sources (`rcmd`/`popular`/`zone`/`search`/`feed`/`hot_search`),
        NEVER `watchlist`/`reactive`/`frequent_up`/`manual`.
        """
        now = self._clock()
        lookback_s = (max(1, int(skip_days)) + max(1, int(window_days))) * 86_400.0
        cutoff = now - lookback_s
        window_s = max(1, int(window_days)) * 86_400.0
        skip_s = max(1, int(skip_days)) * 86_400.0
        min_v = max(1, int(min_videos))

        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT up_mid, up_name, self_score, source_tag, watched_at
            FROM watch_taste
            WHERE up_mid != ''
              AND self_score IS NOT NULL
              AND watched_at >= ?
            ORDER BY watched_at DESC
            """,
            (cutoff,),
        )
        rows = await cur.fetchall()

        by_up: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            src = str(r["source_tag"] or "")
            if not _is_self_browsed_source(src):
                continue
            mid = str(r["up_mid"] or "").strip()
            if not mid:
                continue
            by_up.setdefault(mid, []).append(
                {
                    "up_name": str(r["up_name"] or ""),
                    "self_score": float(r["self_score"]),
                    "watched_at": float(r["watched_at"]),
                }
            )

        skipped: dict[str, dict[str, Any]] = {}
        for mid, entries in by_up.items():
            # Entries are already sorted newest-first
            latest_ts = entries[0]["watched_at"]
            skip_until = latest_ts + skip_s
            if skip_until <= now:
                continue
            window_start = latest_ts - window_s
            in_window = [e for e in entries if e["watched_at"] >= window_start]
            if len(in_window) < min_v:
                continue
            avg_score = sum(e["self_score"] for e in in_window) / len(in_window)
            if avg_score <= float(max_avg):
                skipped[mid] = {
                    "up_mid": mid,
                    "up_name": next((e["up_name"] for e in in_window if e["up_name"]), ""),
                    "count": len(in_window),
                    "avg_score": round(avg_score, 2),
                    "last_watched_at": latest_ts,
                    "skip_until": skip_until,
                }
        return skipped

    async def get_recent_up_counts(self, hours: int = 24) -> dict[str, int]:
        """Count how many times each UP (`up_mid`) was watched in the last `hours` hours."""
        now = self._clock()
        cutoff = now - max(1, int(hours)) * 3600.0
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT up_mid, COUNT(*) AS cnt
            FROM watch_taste
            WHERE up_mid != '' AND watched_at >= ?
            GROUP BY up_mid
            """,
            (cutoff,),
        )
        rows = await cur.fetchall()
        return {str(r["up_mid"]): int(r["cnt"]) for r in rows if str(r["up_mid"]).strip()}

    # ------------------------------------------------------------------
    # Relevance-Gated Watch Recall (CJK 2-gram + Word Overlap)
    # ------------------------------------------------------------------

    async def query_relevant_watches(
        self,
        query_text: str,
        *,
        hours: int = 72,
        min_score: float = 0.28,
        limit: int = 2,
        exclude_media_keys: set[str] | None = None,
        self_browsed_only: bool = True,
        min_age_seconds: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Find recent watched videos relevant to `query_text` via lightweight token overlap."""
        q = str(query_text or "").strip()
        if not q or limit <= 0:
            return []
        q_tokens = _extract_match_tokens(q)
        if not q_tokens:
            return []

        now = self._clock()
        cutoff = now - max(1, int(hours)) * 3600.0
        max_ts = now - max(0.0, float(min_age_seconds))
        excluded = exclude_media_keys or set()

        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT media_key, platform, media_id, state, source_channel,
                   author_name, title, desc, digest_json, updated_at
            FROM videos
            WHERE state IN ('watched', 'shared')
              AND updated_at >= ?
              AND updated_at <= ?
            ORDER BY updated_at DESC
            LIMIT 80
            """,
            (cutoff, max_ts),
        )
        rows = await cur.fetchall()

        scored: list[tuple[float, float, dict[str, Any]]] = []
        for r in rows:
            mkey = str(r["media_key"] or "")
            if mkey in excluded:
                continue
            src = str(r["source_channel"] or "").strip().lower()
            if self_browsed_only and not (
                src.startswith("proactive") or _is_self_browsed_source(src)
            ):
                continue

            title = str(r["title"] or r["desc"] or "")
            author = str(r["author_name"] or "")
            summary = ""
            impression = ""
            tname = ""
            tags: list[str] = []
            raw_digest = r["digest_json"]
            if raw_digest:
                try:
                    d_obj = json.loads(str(raw_digest))
                    if isinstance(d_obj, dict):
                        summary = str(d_obj.get("summary") or "")
                        impression = str(d_obj.get("impression") or "")
                        tname = str(d_obj.get("tname") or "")
                        title = title or str(d_obj.get("title_or_desc") or "")
                        author = author or str(d_obj.get("author_name") or "")
                        raw_tags = d_obj.get("tags") or []
                        if isinstance(raw_tags, list):
                            tags = [str(t) for t in raw_tags if t]
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass

            doc_text = " ".join(
                bit for bit in (title, summary, impression, tname, author, " ".join(tags)) if bit
            )
            score = compute_text_relevance(q, doc_text)
            if score < float(min_score):
                continue

            updated_at = float(r["updated_at"])
            scored.append(
                (
                    score,
                    updated_at,
                    {
                        "media_key": mkey,
                        "platform": str(r["platform"] or "douyin"),
                        "media_id": str(r["media_id"] or ""),
                        "state": str(r["state"] or "watched"),
                        "source_channel": src,
                        "title": title,
                        "author_name": author,
                        "summary": summary,
                        "impression": impression,
                        "tname": tname,
                        "tags": tags,
                        "digest_json": raw_digest,
                        "updated_at": updated_at,
                        "relevance_score": score,
                    },
                )
            )

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[: max(1, int(limit))]]

    # ------------------------------------------------------------------
    # Bilibili Comment @ / Reply Interaction Ledger (rpid dedup & cap)
    # ------------------------------------------------------------------

    async def is_comment_handled(self, rpid: int | str) -> bool:
        """Return True if a Bilibili comment `rpid` has already been handled/replied/skipped."""
        try:
            rpid_int = int(rpid)
        except (TypeError, ValueError):
            return False
        if rpid_int <= 0:
            return False
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT 1 FROM replied_comments WHERE rpid = ? LIMIT 1",
            (rpid_int,),
        )
        return (await cur.fetchone()) is not None

    async def record_comment_interaction(
        self,
        rpid: int | str,
        *,
        feed_kind: str = "at",
        oid: int = 0,
        bvid: str = "",
        sender_mid: str = "",
        sender_name: str = "",
        incoming_text: str = "",
        reply_text: str = "",
        decision: str = "reply",
        reason: str = "",
        created_at: float | None = None,
    ) -> bool:
        """Persist a handled Bilibili comment interaction keyed by unique `rpid`."""
        try:
            rpid_int = int(rpid)
        except (TypeError, ValueError):
            return False
        if rpid_int <= 0:
            return False
        ts = self._clock() if created_at is None else float(created_at)
        norm_kind = "reply" if str(feed_kind or "").strip().lower() == "reply" else "at"
        norm_dec = str(decision or "reply").strip().lower()[:32] or "reply"
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO replied_comments (
                    rpid, feed_kind, oid, bvid, sender_mid, sender_name,
                    incoming_text, reply_text, decision, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rpid) DO UPDATE SET
                    reply_text = CASE WHEN excluded.reply_text != '' THEN excluded.reply_text ELSE replied_comments.reply_text END,
                    decision = excluded.decision,
                    reason = excluded.reason
                """,
                (
                    rpid_int,
                    norm_kind,
                    max(0, int(oid or 0)),
                    str(bvid or "").strip()[:32],
                    str(sender_mid or "").strip()[:64],
                    str(sender_name or "").strip()[:120],
                    str(incoming_text or "").strip()[:400],
                    str(reply_text or "").strip()[:400],
                    norm_dec,
                    str(reason or "").strip()[:240],
                    ts,
                ),
            )
            await conn.commit()
        return True

    async def count_comment_replies_today(self, *, date_str: str | None = None) -> int:
        """Count actually posted comment replies (`decision = 'reply'`) for today (local Asia/Shanghai day)."""
        day = str(date_str or self._date_fn()).strip()
        tz = _local_tzinfo()
        try:
            dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=tz)
            day_start = dt.timestamp()
            day_end = (dt + timedelta(days=1)).timestamp()
        except ValueError:
            now = self._clock()
            day_start = now - 86_400.0
            day_end = now + 1.0
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM replied_comments
            WHERE decision = 'reply'
              AND created_at >= ?
              AND created_at < ?
            """,
            (day_start, day_end),
        )
        row = await cur.fetchone()
        return int(row["cnt"]) if row is not None else 0

    async def list_comment_interactions(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent Bilibili comment @/reply interaction records (newest first)."""
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT rpid, feed_kind, oid, bvid, sender_mid, sender_name,
                   incoming_text, reply_text, decision, reason, created_at
            FROM replied_comments
            ORDER BY created_at DESC, rpid DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        )
        rows = await cur.fetchall()
        return [
            {
                "rpid": int(r["rpid"]),
                "feed_kind": str(r["feed_kind"]),
                "oid": int(r["oid"]),
                "bvid": str(r["bvid"]),
                "sender_mid": str(r["sender_mid"]),
                "sender_name": str(r["sender_name"]),
                "incoming_text": str(r["incoming_text"]),
                "reply_text": str(r["reply_text"]),
                "decision": str(r["decision"]),
                "reason": str(r["reason"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]
