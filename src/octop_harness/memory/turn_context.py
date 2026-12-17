"""CAMPUS-CUSTOM: per-turn memory service selection for tools.

Memory tools (``memory_search`` / ``memory_get`` / ``memory_save``) are built
once at graph compile time. When per-turn namespaces are enabled, the
middleware binds the turn's ``MemoryService`` to a ``ContextVar`` around tool
execution; the proxy below delegates each tool call to that service (or falls
back to resolving from the current graph ``configurable``).
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from octop_harness.memory.runtime import MemoryRuntime

_CURRENT_SERVICE: ContextVar[Any | None] = ContextVar("octop_memory_turn_service", default=None)


def current_memory_service() -> Any | None:
    """The ``MemoryService`` bound to the running tool call, if any."""
    return _CURRENT_SERVICE.get()


def set_memory_turn_service(service: Any | None) -> Token[Any | None]:
    """Bind *service* to the current context; pair with :func:`reset_memory_turn_service`."""
    return _CURRENT_SERVICE.set(service)


def reset_memory_turn_service(token: Token[Any | None]) -> None:
    """Undo :func:`set_memory_turn_service`."""
    _CURRENT_SERVICE.reset(token)


class TurnRoutedService:
    """``MemoryService`` stand-in that routes each call to the turn's service."""

    def __init__(self, runtime: MemoryRuntime) -> None:
        self._runtime = runtime

    def _service(self) -> Any:
        service = current_memory_service()
        if service is not None:
            return service
        from octop_harness.middleware.runtime import current_configurable

        service = self._runtime.service_for_configurable(current_configurable(None))
        if service is None:
            raise RuntimeError("memory is not available for this turn")
        return service

    def search(self, *args: Any, **kwargs: Any) -> Any:
        return self._service().search(*args, **kwargs)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        return self._service().get(*args, **kwargs)

    def save(self, *args: Any, **kwargs: Any) -> Any:
        return self._service().save(*args, **kwargs)


__all__ = [
    "TurnRoutedService",
    "current_memory_service",
    "reset_memory_turn_service",
    "set_memory_turn_service",
]
