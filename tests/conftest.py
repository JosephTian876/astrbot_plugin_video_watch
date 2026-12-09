"""Pytest bootstrap providing minimal `astrbot` API stubs when AstrBot is not installed.

Production modules import `from astrbot.api import logger` directly (required by AstrBot
Marketplace static security review). This conftest installs lightweight in-memory stubs
into `sys.modules` ONLY when the real `astrbot` package is unavailable.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any


def _install_minimal_astrbot_stubs() -> None:
    if "astrbot" in sys.modules:
        return
    if importlib.util.find_spec("astrbot") is not None:
        try:
            from astrbot.api import logger as _real_logger  # noqa: F401

            return
        except Exception:
            for key in list(sys.modules):
                if key == "astrbot" or key.startswith("astrbot."):
                    sys.modules.pop(key, None)

    class _StubLogger:
        """Minimal stand-in for `astrbot.api.logger` with zero stdlib `logging` usage."""

        def _emit(self, level: str, msg: Any, *args: Any, **_kwargs: Any) -> None:
            if args:
                try:
                    _ = str(msg) % args
                except Exception:
                    pass

        def debug(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("DEBUG", msg, *args, **kwargs)

        def info(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("INFO", msg, *args, **kwargs)

        def warning(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("WARNING", msg, *args, **kwargs)

        warn = warning

        def error(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("ERROR", msg, *args, **kwargs)

        def exception(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("ERROR", msg, *args, **kwargs)

        def critical(self, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit("CRITICAL", msg, *args, **kwargs)

        def log(self, level: Any, msg: Any, *args: Any, **kwargs: Any) -> None:
            self._emit(str(level), msg, *args, **kwargs)

    class _PermissionType:
        ADMIN = "admin"

    class _Filter:
        PermissionType = _PermissionType

        @staticmethod
        def on_llm_request(**_kw: Any):
            return lambda fn: fn

        @staticmethod
        def llm_tool(**_kw: Any):
            return lambda fn: fn

        @staticmethod
        def permission_type(*_a: Any, **_kw: Any):
            return lambda fn: fn

        @staticmethod
        def command_group(_name: str):
            def _dec(fn: Any) -> Any:
                def _cmd(*_a: Any, **_kw: Any):
                    return lambda sub: sub

                fn.command = _cmd
                return fn

            return _dec

    class _MsgComp:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs
            if args and isinstance(args[0], list):
                self.chain = list(args[0])
            elif args and isinstance(args[0], str):
                self.text = args[0]

        @classmethod
        def fromFileSystem(cls, path: str) -> Any:
            return cls(path=path)

        def __repr__(self) -> str:
            parts = [repr(a) for a in self.args] + [
                f"{k}={v!r}" for k, v in self.kwargs.items()
            ]
            return f"{self.__class__.__name__}({', '.join(parts)})"

    class _Star:
        def __init__(self, context: Any) -> None:
            self.context = context

    class _StarTools:
        @staticmethod
        def get_data_dir(name: str = "astrbot_plugin_video_watch") -> Path:
            p = Path("data") / "plugin_data" / name
            p.mkdir(parents=True, exist_ok=True)
            return p

    astrbot_mod = types.ModuleType("astrbot")
    astrbot_mod.__path__ = []  # type: ignore[attr-defined]
    api_mod = types.ModuleType("astrbot.api")
    api_mod.__path__ = []  # type: ignore[attr-defined]
    api_mod.AstrBotConfig = dict  # type: ignore[attr-defined]
    api_mod.logger = _StubLogger()  # type: ignore[attr-defined]

    event_mod = types.ModuleType("astrbot.api.event")
    event_mod.AstrMessageEvent = object  # type: ignore[attr-defined]
    event_mod.filter = _Filter  # type: ignore[attr-defined]

    msg_mod = types.ModuleType("astrbot.api.message_components")
    msg_mod.Image = _MsgComp  # type: ignore[attr-defined]
    msg_mod.Plain = _MsgComp  # type: ignore[attr-defined]
    msg_mod.Video = _MsgComp  # type: ignore[attr-defined]

    prov_mod = types.ModuleType("astrbot.api.provider")
    prov_mod.ProviderRequest = object  # type: ignore[attr-defined]

    star_mod = types.ModuleType("astrbot.api.star")
    star_mod.Context = object  # type: ignore[attr-defined]
    star_mod.Star = _Star  # type: ignore[attr-defined]
    star_mod.StarTools = _StarTools  # type: ignore[attr-defined]

    core_mod = types.ModuleType("astrbot.core")
    core_mod.__path__ = []  # type: ignore[attr-defined]
    core_msg_mod = types.ModuleType("astrbot.core.message")
    core_msg_mod.__path__ = []  # type: ignore[attr-defined]
    core_res_mod = types.ModuleType("astrbot.core.message.message_event_result")
    core_res_mod.MessageChain = _MsgComp  # type: ignore[attr-defined]

    astrbot_mod.api = api_mod  # type: ignore[attr-defined]
    astrbot_mod.core = core_mod  # type: ignore[attr-defined]
    api_mod.event = event_mod  # type: ignore[attr-defined]
    api_mod.message_components = msg_mod  # type: ignore[attr-defined]
    api_mod.provider = prov_mod  # type: ignore[attr-defined]
    api_mod.star = star_mod  # type: ignore[attr-defined]
    core_mod.message = core_msg_mod  # type: ignore[attr-defined]
    core_msg_mod.message_event_result = core_res_mod  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("astrbot", astrbot_mod),
        ("astrbot.api", api_mod),
        ("astrbot.api.event", event_mod),
        ("astrbot.api.message_components", msg_mod),
        ("astrbot.api.provider", prov_mod),
        ("astrbot.api.star", star_mod),
        ("astrbot.core", core_mod),
        ("astrbot.core.message", core_msg_mod),
        ("astrbot.core.message.message_event_result", core_res_mod),
    ):
        sys.modules[mod_name] = mod


_install_minimal_astrbot_stubs()
