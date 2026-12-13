# -*- coding: utf-8 -*-
"""Cold-boot readiness guards for AstrBot provider lookups.

During AstrBot startup, plugins are instantiated and initialized before
`ProviderManager` finishes constructing LLM / STT providers. Probing
`context.get_using_provider()`, `context.get_using_provider_async()`,
`context.get_current_chat_provider_id()`, or `context.get_using_stt_provider()`
while the provider catalog is still empty causes AstrBot's `provider.manager`
to emit spurious ``Provider <id> was not found`` warnings on every boot.

These helpers let callers short-circuit cleanly while the host provider catalog
is still empty, while remaining fully compatible with minimal unit-test mocks
that only stub ``get_using_provider`` without ``provider_manager``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any


def _inspect_provider_manager_catalog(
    ctx: Any,
    *,
    insts_attr: str,
    check_inst_map: bool,
) -> bool | None:
    """Return True/False when `provider_manager` exposes a concrete catalog, else None."""
    pm = getattr(ctx, "provider_manager", None)
    if pm is None:
        return None
    insts = getattr(pm, insts_attr, None)
    inst_map = getattr(pm, "inst_map", None) if check_inst_map else None
    has_insts_field = isinstance(insts, (list, tuple, set))
    has_map_field = isinstance(inst_map, Mapping)
    if not has_insts_field and not has_map_field:
        return None
    return bool(has_insts_field and insts) or bool(has_map_field and inst_map)


def _close_unawaited(obj: Any) -> None:
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def host_chat_providers_ready(
    ctx: Any,
    *,
    astrbot_loaded: bool | None = None,
) -> bool:
    """Return True if it is safe to query AstrBot's active chat LLM provider synchronously."""
    if ctx is None:
        return False

    pm_ready = _inspect_provider_manager_catalog(
        ctx,
        insts_attr="provider_insts",
        check_inst_map=True,
    )
    if pm_ready is not None:
        return pm_ready

    get_all = getattr(ctx, "get_all_providers", None)
    if callable(get_all):
        try:
            raw = get_all()
            if inspect.isawaitable(raw):
                _close_unawaited(raw)
            elif isinstance(raw, (list, tuple, set)):
                return len(raw) > 0
        except Exception:
            pass

    if astrbot_loaded is False:
        return False
    return True


async def host_chat_providers_ready_async(
    ctx: Any,
    *,
    astrbot_loaded: bool | None = None,
) -> bool:
    """Async counterpart of :func:`host_chat_providers_ready`."""
    if ctx is None:
        return False

    pm_ready = _inspect_provider_manager_catalog(
        ctx,
        insts_attr="provider_insts",
        check_inst_map=True,
    )
    if pm_ready is not None:
        return pm_ready

    get_all = getattr(ctx, "get_all_providers", None)
    if callable(get_all):
        try:
            raw = get_all()
            if inspect.isawaitable(raw):
                raw = await raw
            if isinstance(raw, (list, tuple, set)):
                return len(raw) > 0
        except Exception:
            pass

    if astrbot_loaded is False:
        return False
    return True


def host_stt_providers_ready(
    ctx: Any,
    *,
    astrbot_loaded: bool | None = None,
) -> bool:
    """Return True if it is safe to query AstrBot's active STT provider without boot warnings."""
    if ctx is None:
        return False

    pm_ready = _inspect_provider_manager_catalog(
        ctx,
        insts_attr="stt_provider_insts",
        check_inst_map=False,
    )
    if pm_ready is not None:
        return pm_ready

    get_all_stt = getattr(ctx, "get_all_stt_providers", None)
    if callable(get_all_stt):
        try:
            raw = get_all_stt()
            if inspect.isawaitable(raw):
                _close_unawaited(raw)
            elif isinstance(raw, (list, tuple, set)):
                return len(raw) > 0
        except Exception:
            pass

    if astrbot_loaded is False:
        return False
    return True
