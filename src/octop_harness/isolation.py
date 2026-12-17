"""CAMPUS-CUSTOM: per-turn data-isolation extension points.

Two capabilities live here, advertised through :mod:`octop_harness.campus_capabilities`:

* **per-turn write root** — :class:`WriteRootMiddleware` reads the turn's
  ``configurable`` (see :func:`resolve_write_root`) and confines filesystem
  write tools to a workspace-relative subroot. Relative write paths land
  inside the root (``outbound/a.txt`` → ``users/42/outbound/a.txt``);
  absolute paths outside the root are rejected; reads are untouched; shell
  ``execute`` is refused while a write root is active because it could write
  anywhere on the host.

* **per-turn memory namespace** — :func:`resolve_memory_namespace` resolves
  the namespace from the same ``configurable``; it is consumed by
  :class:`octop_harness.memory.runtime.MemoryRuntime`.

Both resolvers receive a read-only mapping of the graph ``configurable``
(``user``, ``thread_id``, ``agent_id``, …). Returning ``None`` / blank keeps
the default behaviour (static namespace / unrestricted workspace). A resolver
that raises fails closed: the write is refused and the turn runs without
memory rather than sharing another user's store.
"""

from __future__ import annotations

import logging
import posixpath
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.middleware.runtime import current_configurable
from octop_harness.middleware.tool_paths import tool_base_name, tool_call_meta

logger = logging.getLogger(__name__)

__all__ = [
    "WriteRootMiddleware",
    "normalize_write_root",
    "resolve_memory_namespace",
    "resolve_write_root",
]

Resolver = Callable[[Mapping[str, Any]], str | None]

#: Filesystem tools whose path arguments are writes.
WRITE_TOOLS: frozenset[str] = frozenset(
    {"write_file", "append_file", "edit_file", "delete", "delete_file", "move_file"}
)
_PATH_KEYS: tuple[str, ...] = ("file_path", "path", "source", "destination")
_WINDOWS_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


def resolver_context(configurable: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only view handed to resolvers."""
    return MappingProxyType(dict(configurable))


def resolve_memory_namespace(
    resolver: Resolver,
    configurable: Mapping[str, Any],
    *,
    default: str,
) -> str:
    """Resolve the turn's memory namespace, falling back to *default*."""
    resolved = resolver(resolver_context(configurable))
    if resolved is None:
        return default
    text = str(resolved).strip()
    return text or default


def normalize_write_root(raw: str | None) -> str | None:
    """Normalise a resolver result to a workspace-relative directory.

    Empty / ``None`` / ``"."`` mean "unrestricted". Absolute paths, ``~``,
    drive letters and ``..`` escapes raise :class:`ValueError`.
    """
    if raw is None:
        return None
    text = str(raw).strip().replace("\\", "/")
    if not text:
        return None
    if text.startswith(("/", "~")) or _WINDOWS_ABS_RE.match(text):
        raise ValueError(f"write root must be workspace-relative: {raw!r}")
    norm = posixpath.normpath(text)
    if norm in ("", "."):
        return None
    if norm == ".." or norm.startswith("../"):
        raise ValueError(f"write root escapes the workspace: {raw!r}")
    return norm


def resolve_write_root(resolver: Resolver, configurable: Mapping[str, Any]) -> str | None:
    """Resolve and validate the turn's write root (``None`` = unrestricted)."""
    return normalize_write_root(resolver(resolver_context(configurable)))


def _is_absolute_path(raw: str) -> bool:
    text = raw.strip()
    return text.startswith(("/", "~")) or bool(_WINDOWS_ABS_RE.match(text))


def _within_root(path: str, root: str) -> bool:
    norm = posixpath.normpath(path.strip().replace("\\", "/")).lstrip("/")
    return norm == root or norm.startswith(root + "/")


def _confine_path(raw: str, root: str, workspace: Any) -> tuple[str | None, str | None]:
    """Return ``(rewritten, error)`` for one write-path argument."""
    if not _is_absolute_path(raw):
        joined = posixpath.normpath(posixpath.join(root, raw.replace("\\", "/")))
        if not _within_root(joined, root):
            return None, (
                f"Error: path {raw!r} leaves this turn's write scope ({root}/). "
                f"Use a relative path (it lands under {root}/)."
            )
        return joined, None

    if workspace is None:
        return None, "Error: cannot verify an absolute path without a bound workspace."
    try:
        fragment = workspace.present_path(workspace.resolve_path(raw))
    except Exception:
        logger.debug("campus: could not resolve write path %r", raw, exc_info=True)
        return None, f"Error: path {raw!r} is outside this turn's write scope ({root}/)."
    if not _within_root(fragment, root):
        return None, (
            f"Error: path {raw!r} is outside this turn's write scope ({root}/). "
            f"Use a relative path (it lands under {root}/)."
        )
    return raw, None


class WriteRootMiddleware(AgentMiddleware[Any, Any]):
    """Confine filesystem write tools to the turn's resolved write root."""

    def __init__(self, resolver: Resolver, *, workspace: Any = None) -> None:
        self._resolver = resolver
        self._workspace = workspace

    def _prepare(self, request: ToolCallRequest) -> ToolCallRequest | ToolMessage:  # noqa: PLR0911, PLR0912
        configurable = current_configurable(request)
        try:
            root = resolve_write_root(self._resolver, configurable)
        except Exception:
            logger.warning("campus: write-root resolver failed; refusing write", exc_info=True)
            tool_name, call_id = tool_call_meta(request)
            return ToolMessage(
                content="Error: this turn's write scope could not be resolved; writes are disabled.",
                name=tool_name or "tool",
                tool_call_id=call_id,
                status="error",
            )
        if root is None:
            return request
        tool_name, call_id = tool_call_meta(request)
        base = tool_base_name(tool_name)
        if base == "execute":
            return ToolMessage(
                content=(
                    f"Error: shell execution is not available while this turn is limited to writes inside {root}/."
                ),
                name=tool_name or "execute",
                tool_call_id=call_id,
                status="error",
            )
        if base not in WRITE_TOOLS:
            return request
        raw_args: Any = request.tool_call.get("args") or {}
        if not isinstance(raw_args, dict):
            return request
        new_args = dict(raw_args)
        changed = False
        for key in _PATH_KEYS:
            value = new_args.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            rewritten, error = _confine_path(value, root, self._workspace)
            if error is not None:
                return ToolMessage(
                    content=error,
                    name=tool_name or "tool",
                    tool_call_id=call_id,
                    status="error",
                )
            assert rewritten is not None
            if rewritten != value:
                new_args[key] = rewritten
                changed = True
        if not changed:
            return request
        new_call: ToolCall = {
            "name": tool_name,
            "args": new_args,
            "id": request.tool_call.get("id"),
        }
        if request.tool_call.get("type") == "tool_call":
            new_call["type"] = "tool_call"
        override = getattr(request, "override", None)
        if callable(override):
            updated = override(tool_call=new_call)
            if isinstance(updated, ToolCallRequest):
                return updated
        request.tool_call = new_call
        return request

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Any],
    ) -> Any:
        prepared = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        return handler(prepared)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        prepared = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        return await handler(prepared)
