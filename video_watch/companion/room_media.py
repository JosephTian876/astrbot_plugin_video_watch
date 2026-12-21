"""Short-lived opt-in for one private Companion window and one active video login."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from ..providers.bilibili.room_playback import lookup_playback

SCHEMA = "companion.together.media.v1"
WINDOW_KEYS = ("platform", "bot_id", "account_id", "user_id", "role_id", "window_id")
GRANT_SECONDS = 7200
OFFER_SECONDS = 120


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


def _selector(secret: bytes, *values: Any) -> str:
    data = json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode()
    return hmac.new(secret, data, hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class _Grant:
    revision: int
    expires: float
    api: object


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

    def close(self) -> None:
        self._closed = True
        self._grants.clear()
        self._offers.clear()

    def _current(self):
        auth = self.plugin.bili_auth
        login = None
        if (not self._closed and getattr(auth, "login_generation", None) is not None
                and auth.is_logged_in() and auth.self_mid > 0):
            login = (auth.login_generation, auth.self_mid)
        if login != self._login:
            self._login = login
            self._secret = secrets.token_bytes(32)
            self._grants.clear()
            self._offers.clear()
            self._revision += 1
        return auth if login else None

    def _active(self, target):
        grant = self._grants.get(target)
        if grant and grant.expires <= time.monotonic():
            del self._grants[target]
            self._revision += 1
            return None
        return grant

    def _options(self):
        if self._current() is None:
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

    def dashboard(self, action: str, selector: str = "") -> dict | None:
        """Only the authenticated operator endpoint may create or revoke a grant."""
        api, options = self._options()
        if action in ("grant", "revoke"):
            if not isinstance(selector, str) or selector not in options:
                return None
            target, grant = options[selector]
            if (grant is not None) != (action == "revoke"):
                return None
            self._revision += 1
            if grant:
                del self._grants[target]
            else:
                self._grants[target] = _Grant(self._revision, time.monotonic() + GRANT_SECONDS, api)
            api, options = self._options()
        elif action != "list":
            return None
        targets = []
        for key, (target, grant) in options.items():
            platform, _, account, uid, role, _ = target
            targets.append({
                "selector": key, "active": bool(grant),
                "label": f"{platform} · 账号 …{account[-4:]} · 私聊 …{uid[-4:]} · {role[:32]} · {target[-1][:6]}",
                "seconds_left": max(0, int(grant.expires - time.monotonic())) if grant else 0,
            })
        return {"available": self._login is not None, "targets": targets}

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
        if grant is None or api is not grant.api or _window(api, target[3]) != target:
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
        result = await lookup_playback(self.plugin.bili_auth, params)
        if current() is not api:
            return None
        return result
