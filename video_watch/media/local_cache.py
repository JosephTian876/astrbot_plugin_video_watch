"""Bounded temporary LRU media file cache with TTL expiry and async SingleFlight dedup.

Designed primarily to eliminate redundant re-downloads when follow-up tools such as
`rewatch_video_segment` inspect a video within 15 minutes of watching it.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrbot.api import logger

DEFAULT_MEDIA_CACHE_MAX_BYTES: int = 256 * 1024 * 1024  # 256 MiB
DEFAULT_MEDIA_CACHE_TTL_SECONDS: float = 900.0  # 15 minutes
_STALE_TMP_GRACE_SECONDS: float = 60.0


@dataclass(slots=True)
class _CacheEntry:
    path: Path
    size_bytes: int
    created_at: float
    last_access_at: float


def _normalize_cache_key(media_key: str) -> str:
    return str(media_key or "").strip().lower()


def _safe_suffix(suffix: str) -> str:
    raw = str(suffix or ".mp4").strip().lower()
    if not raw.startswith("."):
        raw = f".{raw}"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch == ".")
    return cleaned if len(cleaned) >= 2 and len(cleaned) <= 12 else ".mp4"


def _atomic_replace(src: Path, dst: Path) -> None:
    """Atomically publish `src` onto `dst`, retrying briefly on transient Windows locks."""
    last_err: OSError | None = None
    for attempt in range(4):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(0.02 * (attempt + 1))
    if last_err is not None:
        raise last_err


class LocalMediaCache:
    """Bounded temporary on-disk LRU media cache (`<= 256 MiB`, `15 min` TTL) + SingleFlight."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        max_total_bytes: int = DEFAULT_MEDIA_CACHE_MAX_BYTES,
        ttl_seconds: float = DEFAULT_MEDIA_CACHE_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_total_bytes = max(0, int(max_total_bytes))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock or time.time
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._total_bytes: int = 0
        self._inflight: dict[str, asyncio.Task[tuple[Path, bool]]] = {}
        self._closed: bool = False
        self._sweep_orphans_on_init()

    def _sweep_orphans_on_init(self) -> None:
        """Clear leftover temporary files from prior process runs without failing startup."""
        if not self.cache_dir.is_dir():
            return
        for item in self.cache_dir.iterdir():
            if not item.is_file():
                continue
            try:
                item.unlink(missing_ok=True)
            except OSError:
                continue

    def _path_for_key(self, norm_key: str, *, suffix: str = ".mp4") -> Path:
        digest = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"mc_{digest}{_safe_suffix(suffix)}"

    def _remove_entry(self, norm_key: str) -> bool:
        entry = self._entries.pop(norm_key, None)
        if entry is None:
            return False
        self._total_bytes = max(0, self._total_bytes - entry.size_bytes)
        try:
            entry.path.unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def _is_expired(self, entry: _CacheEntry, now: float) -> bool:
        return self.ttl_seconds <= 0.0 or (now - entry.created_at) >= self.ttl_seconds

    def prune(self) -> int:
        """Evict expired entries first, then oldest LRU entries until within `max_total_bytes`."""
        now = self._clock()
        removed = 0

        expired_keys = [
            key for key, entry in self._entries.items() if self._is_expired(entry, now)
        ]
        for key in expired_keys:
            if self._remove_entry(key):
                removed += 1

        while self._total_bytes > self.max_total_bytes and self._entries:
            oldest_key = next(iter(self._entries))
            if self._remove_entry(oldest_key):
                removed += 1

        # Sweep abandoned temp staging files left behind by hard crashes.
        if self.cache_dir.is_dir():
            wall_now = time.time()
            for item in self.cache_dir.glob(".tmp_*.part"):
                try:
                    st = item.stat()
                    if wall_now - st.st_mtime >= _STALE_TMP_GRACE_SECONDS:
                        item.unlink(missing_ok=True)
                except OSError:
                    continue
        return removed

    def get(self, media_key: str) -> Path | None:
        """Return a valid cached file path for `media_key` (refreshing LRU), or `None` on miss/expiry."""
        if self._closed or self.max_total_bytes <= 0 or self.ttl_seconds <= 0.0:
            return None
        norm_key = _normalize_cache_key(media_key)
        if not norm_key:
            return None

        entry = self._entries.get(norm_key)
        if entry is None:
            return None

        now = self._clock()
        if self._is_expired(entry, now):
            self._remove_entry(norm_key)
            return None

        try:
            if not entry.path.is_file() or entry.path.stat().st_size <= 0:
                self._remove_entry(norm_key)
                return None
        except OSError:
            self._remove_entry(norm_key)
            return None

        entry.last_access_at = now
        self._entries.move_to_end(norm_key)
        try:
            os.utime(entry.path, None)
        except OSError:
            pass
        return entry.path

    def put(
        self,
        media_key: str,
        src_path: str | Path,
        *,
        suffix: str | None = None,
    ) -> Path | None:
        """Atomically copy `src_path` into the LRU cache.

        Files larger than `max_total_bytes` bypass the cache cleanly and return `None`
        without evicting existing cached entries.
        """
        if self._closed or self.max_total_bytes <= 0 or self.ttl_seconds <= 0.0:
            return None
        norm_key = _normalize_cache_key(media_key)
        if not norm_key:
            return None

        src = Path(src_path)
        try:
            if not src.is_file():
                return None
            size = src.stat().st_size
        except OSError:
            return None

        if size <= 0:
            return None
        if size > self.max_total_bytes:
            logger.debug(
                "LocalMediaCache bypassing oversized file for %s (%d > %d bytes)",
                norm_key,
                size,
                self.max_total_bytes,
            )
            return None

        eff_suffix = _safe_suffix(suffix if suffix is not None else (src.suffix or ".mp4"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dst = self._path_for_key(norm_key, suffix=eff_suffix)

        try:
            same_file = dst.exists() and os.path.samefile(src, dst)
        except OSError:
            same_file = False

        if not same_file:
            tmp_path = self.cache_dir / f".tmp_{dst.stem}_{uuid.uuid4().hex[:8]}.part"
            try:
                shutil.copyfile(src, tmp_path)
                _atomic_replace(tmp_path, dst)
            except Exception as exc:
                logger.debug("LocalMediaCache atomic write failed for %s: %s", norm_key, exc)
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return None

        now = self._clock()
        prev = self._entries.pop(norm_key, None)
        if prev is not None:
            self._total_bytes = max(0, self._total_bytes - prev.size_bytes)
            if prev.path != dst:
                try:
                    prev.path.unlink(missing_ok=True)
                except OSError:
                    pass

        self._entries[norm_key] = _CacheEntry(
            path=dst,
            size_bytes=size,
            created_at=now,
            last_access_at=now,
        )
        self._total_bytes += size
        self.prune()
        return dst

    async def aput(
        self,
        media_key: str,
        src_path: str | Path,
        *,
        suffix: str | None = None,
    ) -> Path | None:
        """Async wrapper around `put()` that offloads file I/O to a worker thread."""
        return await asyncio.to_thread(self.put, media_key, src_path, suffix=suffix)

    async def get_or_fetch(
        self,
        media_key: str,
        fetcher: Callable[[], Awaitable[Path]],
        *,
        suffix: str | None = None,
    ) -> tuple[Path, bool]:
        """Return `(path, from_cache)` with async SingleFlight dedup for concurrent misses.

        If multiple coroutines request the same `media_key` concurrently while it is missing,
        `fetcher` runs only once. Files exceeding `max_total_bytes` bypass caching cleanly.
        """
        norm_key = _normalize_cache_key(media_key)
        cached = self.get(norm_key)
        if cached is not None:
            return cached, True

        if self._closed or not norm_key:
            fetched = Path(await fetcher())
            return fetched, False

        existing_task = self._inflight.get(norm_key)
        if existing_task is not None:
            shared_path, was_cached = await asyncio.shield(existing_task)
            if was_cached:
                refreshed = self.get(norm_key)
                if refreshed is not None:
                    return refreshed, True
                if shared_path.is_file():
                    return shared_path, True
            # Oversize bypass (>max_total_bytes) or already evicted: fetch cleanly into caller's own workdir.
            fetched = Path(await fetcher())
            return fetched, False

        async def _leader_run() -> tuple[Path, bool]:
            fetched_path = Path(await fetcher())
            stored = await self.aput(norm_key, fetched_path, suffix=suffix)
            if stored is not None:
                return stored, True
            return fetched_path, False

        task = asyncio.create_task(_leader_run())
        self._inflight[norm_key] = task
        try:
            result_path, _was_cached = await asyncio.shield(task)
            return result_path, False
        finally:
            if self._inflight.get(norm_key) is task:
                self._inflight.pop(norm_key, None)

    def stats(self) -> dict[str, Any]:
        """Return a lightweight diagnostic snapshot of the cache state."""
        return {
            "entries": len(self._entries),
            "total_bytes": self._total_bytes,
            "max_total_bytes": self.max_total_bytes,
            "ttl_seconds": self.ttl_seconds,
            "inflight": len(self._inflight),
            "closed": self._closed,
        }

    def cleanup(self) -> int:
        """Delete all cached media files and reset internal tracking."""
        removed = 0
        for key in list(self._entries.keys()):
            if self._remove_entry(key):
                removed += 1
        self._entries.clear()
        self._total_bytes = 0
        if self.cache_dir.is_dir():
            for item in self.cache_dir.iterdir():
                if not item.is_file():
                    continue
                try:
                    item.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
        return removed

    def close(self) -> int:
        """Mark the cache closed and remove all temporary cached media files on plugin unload."""
        self._closed = True
        self._inflight.clear()
        return self.cleanup()
