"""Opt-in Watch Together playback access bound to one private Companion window and one active video login."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..providers.bilibili.room_playback import lookup_playback

SCHEMA = "companion.together.media.v1"
WINDOW_KEYS = ("platform", "bot_id", "account_id", "user_id", "role_id", "window_id")
GRANT_SECONDS = 7200
GRANT_DURATIONS: dict[str, int | None] = {
    "2h": GRANT_SECONDS,
    "24h": 86_400,
    "never": None,
}
DEFAULT_DURATION = "2h"
OFFER_SECONDS = 120
PERSISTED_GRANTS_FILENAME = "room_media_grants.json"
_MAX_PERSISTED_GRANTS = 32


def _identifier(value: Any) -> bool:
    return type(value) is str and 0 < len(value) <= 1024 and value.strip() == value and value.isprintable()


def _window(api: Any, uid: str) -> tuple[str, ...] | None:
    """The companion owns account disambiguation. Never infer a target from a display name."""
    try:
        _, application, ctx = api.mobile_target_context(uid)
        scope = ctx.scope
        if (application is None or scope.kind.value != "private" or scope.native_scope_id != uid
                or ctx.actor.principal.native_account_id != uid):
            return None
        values = (scope.platform, scope.bot_id, scope.account_id, uid, ctx.role_binding.role.subject_id, ctx.key)
        if all(map(_identifier, values)):
            return values
    except Exception:
        # Old hosts, ambiguous private targets and disappearing accounts all decline.
        return None
    return None


def _role_display_name(api: Any, target: tuple[str, ...]) -> str:
    """Best-effort friendly role name for dashboard display (never leaks raw account/user IDs)."""
    if api is None:
        return ""
    _, _, account, uid, role_id, _ = target
    try:
        _, _, ctx = api.mobile_target_context(uid)
        role_obj = getattr(getattr(ctx, "role_binding", None), "role", None)
        for attr in ("display_name", "name", "title", "label"):
            val = getattr(role_obj, attr, None)
            if isinstance(val, str):
                cleaned = " ".join(val.split()).strip()[:32]
                if (
                    cleaned
                    and cleaned != role_id
                    and (len(uid) < 4 or uid not in cleaned)
                    and (len(account) < 4 or account not in cleaned)
                ):
                    return cleaned
    except Exception:
        return ""
    return ""


def _selector(secret: bytes, *values: Any) -> str:
    data = json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode()
    return hmac.new(secret, data, hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class _Grant:
    revision: int
    expires: float | None
    api: object | None
    duration_mode: str = DEFAULT_DURATION
    persistent: bool = False


class RoomMediaAccess:
    """Grants live only in this Star. Neither panels nor rooms ever receive account headers."""

    def __init__(self, plugin: Any) -> None:
        self.plugin = plugin
        self._login = None
        self._secret = secrets.token_bytes(32)
        self._revision = secrets.randbits(48) + 1
        self._grants: dict[tuple[str, ...], _Grant] = {}
        self._offers: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._closed = False
        self._loaded_store = False
        self._store_dir: Path | None = None

    def close(self) -> None:
        self._closed = True
        self._grants.clear()
        self._offers.clear()

    def _grants_path(self, auth: Any) -> Path | None:
        raw_dir = getattr(auth, "data_dir", None) if auth is not None else None
        if raw_dir is None:
            raw_dir = self._store_dir
        if raw_dir is None:
            return None
        try:
            path = Path(raw_dir)
        except TypeError:
            return None
        self._store_dir = path
        return path / PERSISTED_GRANTS_FILENAME

    def _delete_persisted(self, auth: Any) -> None:
        path = self._grants_path(auth)
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _save_persisted(self, auth: Any) -> None:
        path = self._grants_path(auth)
        if path is None:
            return
        persistent_targets = [
            list(target)
            for target, grant in sorted(self._grants.items())
            if grant.persistent and grant.expires is None
        ]
        if not persistent_targets or auth is None or not auth.is_logged_in() or auth.self_mid <= 0:
            self._delete_persisted(auth)
            return
        payload = {
            "version": 1,
            "owner_mid": int(auth.self_mid),
            "grants": persistent_targets[:_MAX_PERSISTED_GRANTS],
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f"{path.name}.{secrets.token_hex(6)}.tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        except OSError:
            pass

    def _load_persisted(self, auth: Any) -> None:
        path = self._grants_path(auth)
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self._delete_persisted(auth)
            return
        if (
            not isinstance(raw, dict)
            or raw.get("version") != 1
            or type(raw.get("owner_mid")) is not int
            or raw["owner_mid"] != int(auth.self_mid)
            or not isinstance(raw.get("grants"), list)
        ):
            # Account switched, schema invalid, or tampered store -> fail closed and purge.
            self._delete_persisted(auth)
            return
        restored: dict[tuple[str, ...], _Grant] = {}
        for entry in raw["grants"][:_MAX_PERSISTED_GRANTS]:
            if (
                isinstance(entry, list)
                and len(entry) == len(WINDOW_KEYS)
                and all(_identifier(part) for part in entry)
            ):
                target = tuple(entry)
                restored[target] = _Grant(
                    self._revision,
                    None,
                    None,
                    duration_mode="never",
                    persistent=True,
                )
        if restored:
            self._grants.update(restored)
        else:
            self._delete_persisted(auth)

    def _current(self):
        auth = self.plugin.bili_auth
        login = None
        if (not self._closed and getattr(auth, "login_generation", None) is not None
                and auth.is_logged_in() and auth.self_mid > 0):
            login = (auth.login_generation, auth.self_mid)
        if login != self._login:
            prev_login = self._login
            self._login = login
            self._secret = secrets.token_bytes(32)
            self._grants.clear()
            self._offers.clear()
            self._revision += 1
            if prev_login is not None:
                # Active session logged out or switched accounts -> purge persisted grants too.
                self._loaded_store = True
                self._delete_persisted(auth)
            elif login is not None and not self._loaded_store:
                self._loaded_store = True
                self._load_persisted(auth)
        return auth if login else None

    def _active(self, target):
        grant = self._grants.get(target)
        if grant and grant.expires is not None and grant.expires <= time.monotonic():
            del self._grants[target]
            self._revision += 1
            return None
        return grant

    def _options(self):
        auth = self._current()
        if auth is None:
            return None, {}
        api, _, _ = self.plugin.bridge.discover_api()
        # A disconnected companion may still have an existing grant to revoke.
        targets = set()
        for uid in self.plugin.bridge._discover_pairing_targets(api):
            target = _window(api, uid)
            if target:
                targets.add(target)
        active = {t: self._active(t) for t in sorted(targets | self._grants.keys())}
        return api, {
            _selector(self._secret, "panel", t, self._revision): (t, grant)
            for t, grant in active.items()
            if grant is not None or t in targets
        }

    def dashboard(self, action: str, selector: str = "", duration: str | None = None) -> dict | None:
        """Only the authenticated operator endpoint may create or revoke a grant."""
        api, options = self._options()
        auth = self._current()
        if action in ("grant", "revoke"):
            if not isinstance(selector, str) or selector not in options:
                return None
            target, grant = options[selector]
            if (grant is not None) != (action == "revoke"):
                return None
            if action == "grant":
                mode = DEFAULT_DURATION if duration in (None, "") else duration
                if type(mode) is not str or mode not in GRANT_DURATIONS:
                    return None
                ttl = GRANT_DURATIONS[mode]
                persistent = ttl is None
                expires = None if persistent else (time.monotonic() + ttl)
                self._revision += 1
                self._grants[target] = _Grant(
                    self._revision,
                    expires,
                    None if persistent else api,
                    duration_mode=mode,
                    persistent=persistent,
                )
            else:
                self._revision += 1
                del self._grants[target]
            self._save_persisted(auth)
            api, options = self._options()
        elif action != "list":
            return None
        targets = []
        for key, (target, grant) in options.items():
            platform, _, account, uid, role, _ = target
            role_display = _role_display_name(api, target)
            never_expire = bool(grant is not None and grant.expires is None)
            seconds_left = (
                0
                if (grant is None or grant.expires is None)
                else max(0, int(grant.expires - time.monotonic()))
            )
            label = (
                f"{role_display} · {platform} · 账号 …{account[-4:]} · 私聊 …{uid[-4:]} · {target[-1][:6]}"
                if role_display
                else f"{platform} · 账号 …{account[-4:]} · 私聊 …{uid[-4:]} · {role[:32]} · {target[-1][:6]}"
            )
            targets.append({
                "selector": key,
                "active": bool(grant),
                "label": label,
                "seconds_left": seconds_left,
                "duration_mode": grant.duration_mode if grant is not None else "",
                "never_expire": never_expire,
            })
        return {
            "available": self._login is not None,
            "targets": targets,
            "duration_options": list(GRANT_DURATIONS.keys()),
        }

    def binding(self, context: Any) -> dict | None:
        api, _, _ = self.plugin.bridge.discover_api()
        return self._binding(context, api)

    def _binding(self, context: Any, api: object) -> dict | None:
        if (not isinstance(context, dict) or context.get("schema") != SCHEMA
                or not _identifier(context.get("session_id")) or not self._current()):
            return None
        target = tuple(context.get(k) for k in WINDOW_KEYS)
        if not all(map(_identifier, target)):
            return None
        grant = self._active(target)
        if (
            grant is None
            or api is None
            or (grant.api is not None and api is not grant.api)
            or _window(api, target[3]) != target
        ):
            return None
        key = _selector(self._secret, "room", target, context["session_id"], grant.revision)
        now = time.monotonic()
        while self._offers and next(iter(self._offers.values()))[0] <= now:
            self._offers.popitem(last=False)
        if key not in self._offers:
            if len(self._offers) >= 256:
                self._offers.popitem(last=False)
            self._offers[key] = (now + OFFER_SECONDS, secrets.token_urlsafe(24))
        _, token = self._offers[key]
        return {"binding_id": token, "revision": grant.revision}

    async def resolve(self, *, context: dict, binding_id: str, revision: int, params: dict) -> dict | None:
        if (type(revision) is not int or type(binding_id) is not str or not isinstance(context, dict)
                or not isinstance(params, dict)):
            return None
        context, params = dict(context), dict(params)
        expected = {"binding_id": binding_id, "revision": revision}

        def current():
            api, _, _ = self.plugin.bridge.discover_api()
            return api if self._binding(context, api) == expected else None

        api = current()
        if api is None:
            return None
        risk_hub = getattr(self.plugin, "bili_risk_hub", None)
        if risk_hub is not None:
            try:
                sig = inspect.signature(lookup_playback)
                accepts_risk_hub = "risk_hub" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_risk_hub = False
            if accepts_risk_hub:
                result = await lookup_playback(
                    self.plugin.bili_auth, params, risk_hub=risk_hub
                )
            else:
                result = await lookup_playback(self.plugin.bili_auth, params)
        else:
            result = await lookup_playback(self.plugin.bili_auth, params)
        if current() is not api:
            return None
        return result
