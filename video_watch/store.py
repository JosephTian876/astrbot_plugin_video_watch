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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from .models import (
    VALID_PLATFORMS,
    VALID_VIDEO_STATES,
    VideoDigest,
    WatchConfig,
    make_media_key,
)

RETRY_BACKOFF_SECONDS: tuple[int, ...] = (3_600, 21_600, 86_400)  # 1h, 6h, 24h
MAX_RETRY_ATTEMPTS: int = 3

_NORM_SPACE_RE = re.compile(r"\s+")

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


def _default_date_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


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
    ) -> None:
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
                    author_id,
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
        digest_json = digest.to_json() if digest is not None else None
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
            return VideoDigest.from_json(str(row["digest_json"]))
        except (ValueError, TypeError):
            return None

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
