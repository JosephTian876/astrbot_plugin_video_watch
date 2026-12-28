"""Fail-open text embedding helper probing AstrBot host embedding providers (v1.3.0, Issue #3).

Designed to be zero-dependency and completely fail-open:
- Returns ``None`` cleanly when no embedding provider is configured, input text is empty,
  a call times out, or the host provider raises any exception.
- Never raises to callers and never emits warning/error log spam.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import inspect
import math
import time
from typing import Any

from astrbot.api import logger

from ..usage_tracker import record_llm_call

DEFAULT_EMBED_TIMEOUT_S = 10.0
DEFAULT_EMBED_MAX_CHARS = 2000


def _provider_matches_id(provider: Any, provider_id: str) -> bool:
    target = provider_id.strip()
    if not target:
        return True
    meta_fn = getattr(provider, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            pid = str(getattr(meta, "id", "") or "").strip()
            if pid == target:
                return True
        except Exception:
            pass
    for attr in ("provider_id", "id", "name"):
        val = getattr(provider, attr, None)
        if isinstance(val, str) and val.strip() == target:
            return True
    return False


def _has_embedding_callable(obj: Any) -> bool:
    if obj is None:
        return False
    return any(
        callable(getattr(obj, name, None))
        for name in ("get_embedding", "get_embeddings", "embed")
    )


async def _maybe_await(value: Any, *, timeout_s: float) -> Any:
    if inspect.isawaitable(value):
        return await asyncio.wait_for(value, timeout=timeout_s)
    return value


async def _resolve_embedding_providers(
    context: Any,
    *,
    provider_id: str = "",
    timeout_s: float = DEFAULT_EMBED_TIMEOUT_S,
) -> list[Any]:
    """Discover candidate embedding providers from an AstrBot Context without raising."""
    if context is None:
        return []

    candidates: list[Any] = []
    seen_ids: set[int] = set()

    def _add(item: Any) -> None:
        if item is None or not _has_embedding_callable(item):
            return
        obj_id = id(item)
        if obj_id in seen_ids:
            return
        seen_ids.add(obj_id)
        candidates.append(item)

    def _add_many(items: Any) -> None:
        if items is None:
            return
        if isinstance(items, Mapping):
            for val in items.values():
                _add(val)
            return
        if isinstance(items, (list, tuple, set)):
            for val in items:
                _add(val)

    # 1. Explicit provider_id lookup first if requested
    wanted_id = str(provider_id or "").strip()
    if wanted_id:
        get_by_id = getattr(context, "get_provider_by_id", None)
        if callable(get_by_id):
            try:
                found = await _maybe_await(get_by_id(wanted_id), timeout_s=timeout_s)
                _add(found)
            except Exception as exc:
                logger.debug(
                    "Embedding provider lookup by id=%r failed: %s",
                    wanted_id,
                    f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
                )

    # 2. Current/using embedding provider accessor (if exposed by host or facade)
    for attr in ("get_using_embedding_provider_async", "get_using_embedding_provider"):
        fn = getattr(context, attr, None)
        if callable(fn):
            try:
                found = await _maybe_await(fn(), timeout_s=timeout_s)
                _add(found)
            except Exception as exc:
                logger.debug(
                    "Embedding provider probe %s failed: %s",
                    attr,
                    f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
                )

    # 3. Standard AstrBot host Context API: get_all_embedding_providers()
    get_all = getattr(context, "get_all_embedding_providers", None)
    if callable(get_all):
        try:
            all_provs = await _maybe_await(get_all(), timeout_s=timeout_s)
            _add_many(all_provs)
        except Exception as exc:
            logger.debug(
                "get_all_embedding_providers() failed: %s",
                f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
            )

    # 4. Fallback to provider_manager.embedding_provider_insts
    pm = getattr(context, "provider_manager", None)
    if pm is not None:
        try:
            _add_many(getattr(pm, "embedding_provider_insts", None))
        except Exception as exc:
            logger.debug(
                "provider_manager.embedding_provider_insts probe failed: %s",
                f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
            )

    # 5. Final fallback: context itself directly implements embedding methods (e.g., direct adapter)
    if not candidates and _has_embedding_callable(context):
        _add(context)

    if wanted_id and candidates:
        matched = [p for p in candidates if _provider_matches_id(p, wanted_id)]
        if matched:
            return matched

    return candidates


def _validate_vector(raw: Any) -> list[float] | None:
    """Validate that `raw` is a non-empty sequence of finite, non-boolean floats."""
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        return None
    if hasattr(raw, "tolist") and callable(raw.tolist):
        try:
            raw = raw.tolist()
        except Exception:
            return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return None
    if len(raw) == 0:
        return None

    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            try:
                if isinstance(item, bool):
                    return None
                val = float(item)
            except (TypeError, ValueError):
                return None
        else:
            val = float(item)
        if not math.isfinite(val):
            return None
        out.append(val)
    return out


async def _invoke_provider(
    provider: Any,
    text: str,
    *,
    timeout_s: float,
) -> list[float] | None:
    """Invoke a single embedding provider candidate and validate its output vector."""
    get_embedding = getattr(provider, "get_embedding", None)
    if callable(get_embedding):
        raw = await _maybe_await(get_embedding(text), timeout_s=timeout_s)
        vec = _validate_vector(raw)
        if vec is not None:
            return vec

    get_embeddings = getattr(provider, "get_embeddings", None)
    if callable(get_embeddings):
        raw_batch = await _maybe_await(get_embeddings([text]), timeout_s=timeout_s)
        if (
            isinstance(raw_batch, Sequence)
            and not isinstance(raw_batch, (str, bytes, bytearray))
            and len(raw_batch) > 0
        ):
            vec = _validate_vector(raw_batch[0])
            if vec is not None:
                return vec

    embed_fn = getattr(provider, "embed", None)
    if callable(embed_fn):
        raw = await _maybe_await(embed_fn(text), timeout_s=timeout_s)
        vec = _validate_vector(raw)
        if vec is not None:
            return vec

    return None


def _extract_embedding_identity(provider: Any, fallback_provider_id: str = "") -> tuple[str, str]:
    """Best-effort extract `(provider_id, model_name)` from an embedding provider."""
    pid = ""
    model = ""
    meta_fn = getattr(provider, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            pid = str(getattr(meta, "id", "") or "").strip()
            model = str(getattr(meta, "model", "") or "").strip()
        except Exception:
            pass
    cfg = getattr(provider, "provider_config", None)
    if isinstance(cfg, Mapping):
        pid = pid or str(cfg.get("id") or "").strip()
        m_cfg = cfg.get("model_config") if isinstance(cfg.get("model_config"), Mapping) else {}
        model = model or str(m_cfg.get("model") or cfg.get("model") or "").strip()
    if not pid:
        for attr in ("provider_id", "id", "name"):
            val = getattr(provider, attr, None)
            if isinstance(val, str) and val.strip():
                pid = val.strip()
                break
    if not model:
        for attr in ("model_name", "model"):
            val = getattr(provider, attr, None)
            if isinstance(val, str) and val.strip():
                model = val.strip()
                break
    return pid or str(fallback_provider_id or "").strip(), model


async def embed_text_fail_open(
    context: Any,
    text: str,
    *,
    provider_id: str = "",
    timeout_s: float = DEFAULT_EMBED_TIMEOUT_S,
    max_chars: int = DEFAULT_EMBED_MAX_CHARS,
) -> list[float] | None:
    """Generate an embedding vector via AstrBot's configured embedding provider, strictly fail-open.

    Returns ``None`` on empty text, missing provider, timeout, invalid output, or any error.
    Never raises and never emits warning/error log pollution.
    """
    try:
        if context is None or not isinstance(text, str):
            return None
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return None
        char_limit = max(1, int(max_chars))
        cleaned = cleaned[:char_limit]
        eff_timeout = max(0.1, float(timeout_s))

        providers = await _resolve_embedding_providers(
            context,
            provider_id=provider_id,
            timeout_s=eff_timeout,
        )
        if not providers:
            return None

        for provider in providers:
            p_id, m_name = _extract_embedding_identity(provider, fallback_provider_id=provider_id)
            t0 = time.perf_counter()
            try:
                vec = await _invoke_provider(provider, cleaned, timeout_s=eff_timeout)
                if vec is not None:
                    await record_llm_call(
                        scene="embedding_search",
                        call_kind="embedding",
                        provider_id=p_id,
                        model_name=m_name,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        status="ok",
                        meta={"chars": len(cleaned), "dim": len(vec)},
                    )
                    return vec
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await record_llm_call(
                    scene="embedding_search",
                    call_kind="embedding",
                    provider_id=p_id,
                    model_name=m_name,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    status="error",
                    error_type=type(exc).__name__,
                    meta={"chars": len(cleaned)},
                )
                logger.debug(
                    "Embedding provider %s failed (fail-open): %s",
                    type(provider).__name__,
                    f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
                )
        return None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug(
            "embed_text_fail_open unexpected failure (fail-open): %s",
            f"{type(exc).__name__}: {exc}" if str(exc).strip() else type(exc).__name__,
        )
        return None


def build_digest_embedding_text(
    digest: Any,
    *,
    max_chars: int = 1200,
) -> str:
    """Build a compact semantic text payload from a VideoDigest or dict for embedding."""
    if digest is None:
        return ""
    if isinstance(digest, Mapping):
        title = str(digest.get("title_or_desc") or digest.get("title") or "").strip()
        tname = str(digest.get("tname") or "").strip()
        summary = str(digest.get("summary") or "").strip()
        impression = str(digest.get("impression") or "").strip()
        tags = digest.get("tags") or ()
        comments = digest.get("notable_comments") or ()
    else:
        title = str(getattr(digest, "title_or_desc", "") or "").strip()
        tname = str(getattr(digest, "tname", "") or "").strip()
        summary = str(getattr(digest, "summary", "") or "").strip()
        impression = str(getattr(digest, "impression", "") or "").strip()
        tags = getattr(digest, "tags", ()) or ()
        comments = getattr(digest, "notable_comments", ()) or ()

    parts: list[str] = []
    if title:
        parts.append(title)
    if tname:
        parts.append(f"分区:{tname}")
    if summary:
        parts.append(summary)
    if impression and impression != summary:
        parts.append(impression)
    if isinstance(tags, (list, tuple)):
        clean_tags = [str(t).strip() for t in tags if str(t or "").strip()]
        if clean_tags:
            parts.append("标签:" + " ".join(clean_tags[:8]))
    if isinstance(comments, (list, tuple)):
        clean_comments = [str(c).strip() for c in comments if str(c or "").strip()]
        if clean_comments:
            parts.append("评论:" + "；".join(clean_comments[:3]))

    combined = " ".join(" ".join(parts).split()).strip()
    return combined[: max(1, int(max_chars))]


__all__ = [
    "DEFAULT_EMBED_MAX_CHARS",
    "DEFAULT_EMBED_TIMEOUT_S",
    "build_digest_embedding_text",
    "embed_text_fail_open",
]
