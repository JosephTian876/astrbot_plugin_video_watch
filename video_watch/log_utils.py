"""Plugin-scoped logger helper compatible with AstrBot 4.29+ LogManager and standalone pytest.

In AstrBot 4.29+, `from astrbot.api import logger` routes records through
`LogManager.get_plugin_logger("<plugin_name>")`, which forwards to both `astrbot.log`
and the WebUI `LogBroker` console with the `[astrbot_plugin_video_watch]` plugin tag.
Plain `logging.getLogger(__name__)` calls inside submodules bypass `LogBroker` and
can be silently dropped depending on host logging setup.
"""

from __future__ import annotations

import logging
from typing import Any

PLUGIN_NAME = "astrbot_plugin_video_watch"


class _PluginLoggerProxy:
    """Forwards standard logging calls to AstrBot's plugin logger when running in host."""

    def __init__(self, module_name: str, plugin_name: str = PLUGIN_NAME) -> None:
        self._module_name = module_name
        self._plugin_name = plugin_name
        self._fallback = logging.getLogger(module_name)

    def _resolve(self) -> logging.Logger:
        try:
            from astrbot.core.log import LogManager  # type: ignore[import-not-found]

            if getattr(LogManager, "_configured", False):
                return LogManager.get_plugin_logger(self._plugin_name)
        except Exception:
            pass
        return self._fallback

    def debug(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().debug(msg, *args, **kwargs)

    def info(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().info(msg, *args, **kwargs)

    def warning(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().warning(msg, *args, **kwargs)

    def error(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().error(msg, *args, **kwargs)

    def exception(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().exception(msg, *args, **kwargs)

    def critical(self, msg: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stacklevel", 2)
        self._resolve().critical(msg, *args, **kwargs)

    def isEnabledFor(self, level: int) -> bool:
        return self._resolve().isEnabledFor(level)


def get_logger(name: str = PLUGIN_NAME) -> _PluginLoggerProxy:
    """Return a plugin-scoped logger that writes to AstrBot's log pipeline when hosted."""
    return _PluginLoggerProxy(name or PLUGIN_NAME)
