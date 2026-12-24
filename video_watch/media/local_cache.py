"""Bounded temporary LRU media file cache with TTL expiry and async SingleFlight dedup.

Designed primarily to eliminate redundant re-downloads when follow-up tools such as
`rewatch_video_segment` inspect a video within 15 minutes of watching it.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import shutil
import threading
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
    if not raw or "/" in raw or "\\" in raw:
        return ".mp4"
    if not raw.startswith("."):
        raw = f".{raw}"
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch == ".")
    if (
        cleaned.startswith(".")
        and cleaned.count(".") == 1
        and 2 <= len(cleaned) <= 12
    ):
        return cleaned
    return ".mp4"


def _fetcher_accepts_staging_dir(fetcher: Callable[..., Awaitable[Path]]) -> bool:
    """Return True when `fetcher` accepts a positional `staging_dir: Path` argument."""
    try:
        sig = inspect.signature(fetcher)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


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
        self._staging_dir = self.cache_dir / ".staging"
        self.max_total_bytes = max(0, int(max_total_bytes))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._total_bytes: int = 0
        self._inflight: dict[str, asyncio.Task[tuple[Path, bool]]] = {}
        self._active_staging_dirs: set[Path] = set()
        self._closed: bool = False
        self._sweep_orphans_on_init()

    def _sweep_orphans_on_init(self) -> None:
        """Clear leftover temporary files and staging dirs from prior process runs without failing startup."""
        with self._lock:
            if not self.cache_dir.is_dir():
                return
            for item in self.cache_dir.iterdir():
                if item.is_file():
                    try:
                        item.unlink(missing_ok=True)
                    except OSError:
                        continue
            if self._staging_dir.is_dir():
                shutil.rmtree(self._staging_dir, ignore_errors=True)

    def _alloc_staging_dir(self) -> Path:
        staging = self._staging_dir / f"sf_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._active_staging_dirs.add(staging)
        return staging

    def _sweep_stale_staging_dirs(self, *, force_all: bool = False) -> None:
        if not self._staging_dir.is_dir():
            return
        with self._lock:
            active = set(self._active_staging_dirs)
        wall_now = time.time()
        try:
            items = list(self._staging_dir.iterdir())
        except OSError:
            return
        for item in items:
            if not force_all and item in active:
                continue
            if not force_all:
                try:
                    st = item.stat()
                    if wall_now - st.st_mtime < _STALE_TMP_GRACE_SECONDS:
                        continue
                except OSError:
                    continue
            shutil.rmtree(item, ignore_errors=True)
        if force_all:
            shutil.rmtree(self._staging_dir, ignore_errors=True)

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
        with self._lock:
            now = self._clock()
            removed = 0

            expired_keys = [
                key for key, entry in list(self._entries.items()) if self._is_expired(entry, now)
            ]
            for key in expired_keys:
                if self._remove_entry(key):
                    removed += 1

            while self._total_bytes > self.max_total_bytes and self._entries:
                oldest_key = next(iter(self._entries))
                if self._remove_entry(oldest_key):
                    removed += 1

        # Sweep abandoned temp staging files & stale staging dirs outside the index lock.
        if self.cache_dir.is_dir():
            wall_now = time.time()
            for item in self.cache_dir.glob(".tmp_*.part"):
                try:
                    st = item.stat()
                    if wall_now - st.st_mtime >= _STALE_TMP_GRACE_SECONDS:
                        item.unlink(missing_ok=True)
                except OSError:
                    continue
            self._sweep_stale_staging_dirs(force_all=False)
        return removed

    def get(self, media_key: str) -> Path | None:
        """Return a valid cached file path for `media_key` (refreshing LRU), or `None` on miss/expiry."""
        with self._lock:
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
            target_path = entry.path

        try:
            os.utime(target_path, None)
        except OSError:
            pass
        return target_path

    def put(
        self,
        media_key: str,
        src_path: str | Path,
        *,
        suffix: str | None = None,
    ) -> Path | None:
        """Atomically copy `src_path` into the LRU cache.

        Files larger than `max_total_bytes` bypass the cache cleanly and return `None`
        without evicting existing cached entries. Slow file copy executes outside `self._lock`.
        """
        with self._lock:
            if self._closed or self.max_total_bytes <= 0 or self.ttl_seconds <= 0.0:
                return None
            max_bytes = self.max_total_bytes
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
        if size > max_bytes:
            logger.debug(
                "LocalMediaCache bypassing oversized file for %s (%d > %d bytes)",
                norm_key,
                size,
                max_bytes,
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

        with self._lock:
            if self._closed:
                try:
                    dst.unlink(missing_ok=True)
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

    async def _invoke_direct_fetcher(
        self,
        fetcher: Callable[..., Awaitable[Path]],
        *,
        uses_staging: bool,
        fallback_dir: Path | None,
    ) -> Path:
        if not uses_staging:
            return Path(await fetcher())
        if fallback_dir is not None:
            await asyncio.to_thread(fallback_dir.mkdir, parents=True, exist_ok=True)
            return Path(await fetcher(fallback_dir))
        staging = self._alloc_staging_dir()
        try:
            await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=True)
            return Path(await fetcher(staging))
        finally:
            with self._lock:
                self._active_staging_dirs.discard(staging)

    async def get_or_fetch(
        self,
        media_key: str,
        fetcher: Callable[..., Awaitable[Path]],
        *,
        suffix: str | None = None,
        fallback_dir: Path | None = None,
    ) -> tuple[Path, bool]:
        """Return `(path, from_cache)` with async SingleFlight dedup for concurrent misses.

        If multiple coroutines request the same `media_key` concurrently while it is missing,
        `fetcher` runs only once. When `fetcher` accepts a `staging_dir: Path` argument, the
        leader downloads into an isolated cache-owned `.staging` directory cleaned in `_leader_run`'s
        `finally`, so cancelling the leader while followers await `asyncio.shield(task)` never
        deletes an in-flight download directory. Files exceeding `max_total_bytes` bypass caching cleanly.
        """
        norm_key = _normalize_cache_key(media_key)
        cached = self.get(norm_key)
        if cached is not None:
            return cached, True

        uses_staging = _fetcher_accepts_staging_dir(fetcher)
        with self._lock:
            closed = self._closed
            existing_task = self._inflight.get(norm_key) if (norm_key and not closed) else None

        if closed or not norm_key:
            fetched = await self._invoke_direct_fetcher(
                fetcher, uses_staging=uses_staging, fallback_dir=fallback_dir
            )
            return fetched, False

        if existing_task is not None:
            shared_path, was_cached = await asyncio.shield(existing_task)
            if was_cached:
                refreshed = self.get(norm_key)
                if refreshed is not None:
                    return refreshed, True
                if shared_path.is_file():
                    return shared_path, True
            # Oversize bypass (>max_total_bytes) or already evicted: fetch cleanly into caller's own workdir.
            fetched = await self._invoke_direct_fetcher(
                fetcher, uses_staging=uses_staging, fallback_dir=fallback_dir
            )
            return fetched, False

        task_holder: list[asyncio.Task[tuple[Path, bool]]] = []

        async def _leader_run() -> tuple[Path, bool]:
            staging_dir: Path | None = None
            keep_staging = False
            try:
                if uses_staging:
                    staging_dir = self._alloc_staging_dir()
                    await asyncio.to_thread(staging_dir.mkdir, parents=True, exist_ok=True)
                    fetched_path = Path(await fetcher(staging_dir))
                else:
                    fetched_path = Path(await fetcher())
                stored = await self.aput(norm_key, fetched_path, suffix=suffix)
                if stored is not None:
                    return stored, True
                if staging_dir is not None and fetched_path.is_file():
                    try:
                        in_staging = fetched_path.resolve().is_relative_to(staging_dir.resolve())
                    except (OSError, ValueError):
                        in_staging = False
                    if in_staging:
                        if fallback_dir is not None and fallback_dir.is_dir():
                            moved = fallback_dir / fetched_path.name
                            await asyncio.to_thread(shutil.move, str(fetched_path), str(moved))
                            return moved, False
                        keep_staging = True
                return fetched_path, False
            finally:
                if staging_dir is not None:
                    with self._lock:
                        self._active_staging_dirs.discard(staging_dir)
                    if not keep_staging:
                        try:
                            await asyncio.to_thread(shutil.rmtree, staging_dir, True)
                        except BaseException:
                            shutil.rmtree(staging_dir, ignore_errors=True)
                with self._lock:
                    if task_holder and self._inflight.get(norm_key) is task_holder[0]:
                        self._inflight.pop(norm_key, None)

        task = asyncio.create_task(_leader_run())
        task_holder.append(task)

        def _consume_unretrieved(done_task: asyncio.Task[tuple[Path, bool]]) -> None:
            if not done_task.cancelled():
                try:
                    done_task.exception()
                except BaseException:
                    pass

        task.add_done_callback(_consume_unretrieved)
        with self._lock:
            self._inflight[norm_key] = task

        result_path, _was_cached = await asyncio.shield(task)
        return result_path, False

    def stats(self) -> dict[str, Any]:
        """Return a lightweight diagnostic snapshot of the cache state."""
        with self._lock:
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
        with self._lock:
            removed = 0
            for key in list(self._entries.keys()):
                if self._remove_entry(key):
                    removed += 1
            self._entries.clear()
            self._total_bytes = 0
            force_staging = self._closed or not self._active_staging_dirs
        if self.cache_dir.is_dir():
            for item in self.cache_dir.iterdir():
                if not item.is_file():
                    continue
                try:
                    item.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
            self._sweep_stale_staging_dirs(force_all=force_staging)
        return removed

    def close(self) -> int:
        """Mark the cache closed and remove all temporary cached media files on plugin unload."""
        with self._lock:
            self._closed = True
            self._inflight.clear()
            self._active_staging_dirs.clear()
        removed = self.cleanup()
        if self._staging_dir.is_dir():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        return removed
