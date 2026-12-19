"""CAMPUS-CUSTOM: per-turn data-isolation extension points.

Two capabilities live here, advertised through :mod:`octop_harness.campus_capabilities`:

* **per-turn scope** — :class:`WriteRootMiddleware` reads the turn's
  ``configurable`` (see :func:`resolve_write_root`) and confines filesystem
  read *and* write tools to a workspace-relative subroot. Relative paths land
  inside the root (``outbound/a.txt`` → ``users/42/outbound/a.txt``);
  absolute paths outside the root are rejected; path arguments are checked
  before the filesystem guard can re-anchor them (``base_dir`` included).
  Shell ``execute`` is refused while a scope is active. Builtin helpers that
  write files behind a tool body (media generation, desktop screenshots,
  ``.env`` tools, ``send_file_to_user``) follow the same scope through the
  context variable exposed by :func:`current_write_root`.
* **per-turn memory namespace** — :func:`resolve_memory_namespace` resolves
  the namespace from the same ``configurable``; it is consumed by
  :class:`octop_harness.memory.runtime.MemoryRuntime`.

Both resolvers receive a read-only mapping of the graph ``configurable``
(``user``, ``thread_id``, ``agent_id``, …). Returning ``None`` / blank keeps
the default behaviour (static namespace / unrestricted workspace). A resolver
that raises fails closed: the tool call is refused and the turn runs without
memory rather than sharing another user's store.
"""

from __future__ import annotations

import logging
import posixpath
import re
from collections.abc import Callable, Mapping
from contextvars import ContextVar, Token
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
    "READ_TOOLS",
    "WriteRootMiddleware",
    "confine_turn_path",
    "current_write_root",
    "normalize_write_root",
    "reset_write_root",
    "resolve_memory_namespace",
    "resolve_write_root",
    "set_write_root",
]

Resolver = Callable[[Mapping[str, Any]], str | None]

#: Filesystem tools whose path arguments are reads.
READ_TOOLS: frozenset[str] = frozenset({"read_file", "read_video_file", "ls", "glob", "grep"})
#: Filesystem tools whose path arguments are writes.
WRITE_TOOLS: frozenset[str] = frozenset(
    {"write_file", "append_file", "edit_file", "delete", "delete_file", "move_file"}
)
#: Extra builtin tools with a single workspace-relative path argument.
_EXTRA_PATH_KEYS: dict[str, tuple[str, ...]] = {
    "send_file_to_user": ("file_path", "path"),
    "read_env_file": ("file",),
    "write_env_file": ("file",),
    "browser_use": ("path",),
    "desktop_screenshot": ("path",),
}
_PATH_KEYS: tuple[str, ...] = ("file_path", "path", "source", "destination")
_PATHLESS_READ_DEFAULTS: frozenset[str] = frozenset({"ls", "glob", "grep"})
_WINDOWS_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")

_CURRENT_WRITE_ROOT: ContextVar[str | None] = ContextVar("octop_turn_write_root", default=None)


def current_write_root() -> str | None:
    """The active turn's workspace-relative scope root, or ``None``."""
    return _CURRENT_WRITE_ROOT.get()


def set_write_root(root: str | None) -> Token[str | None]:
    """Bind *root* to the current context; pair with :func:`reset_write_root`."""
    return _CURRENT_WRITE_ROOT.set(root)


def reset_write_root(token: Token[str | None]) -> None:
    """Undo :func:`set_write_root`."""
    _CURRENT_WRITE_ROOT.reset(token)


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


def _confine_path(raw: str, root: str, workspace: Any) -> tuple[str | None, str | None]:  # noqa: PLR0911
    """Return ``(rewritten, error)`` for one path argument."""
    if not _is_absolute_path(raw):
        candidate = posixpath.normpath(raw.replace("\\", "/").lstrip("/"))
        if _within_root(candidate, root):
            return candidate, None
        joined = posixpath.normpath(posixpath.join(root, raw.replace("\\", "/")))
        if not _within_root(joined, root):
            return None, (
                f"Error: path {raw!r} leaves this turn's scope ({root}/). Use a relative path (it lands under {root}/)."
            )
        return joined, None

    if workspace is None:
        return None, "Error: cannot verify an absolute path without a bound workspace."
    try:
        fragment = workspace.present_path(workspace.resolve_path(raw))
    except Exception:
        logger.debug("campus: could not resolve path %r", raw, exc_info=True)
        return None, f"Error: path {raw!r} is outside this turn's scope ({root}/)."
    if not _within_root(fragment, root):
        return None, (
            f"Error: path {raw!r} is outside this turn's scope ({root}/). Use a relative path (it lands under {root}/)."
        )
    return raw, None


def confine_turn_path(raw: str, workspace: Any, *, root: str | None = None) -> tuple[str | None, str | None]:
    """Confine *raw* to the active scope (or *root*) for builtin helpers."""
    active = root if root is not None else current_write_root()
    if not active:
        return raw, None
    return _confine_path(raw, active, workspace)


def _scope_base_dir(base_dir: str, root: str, workspace: Any) -> tuple[str | None, str | None]:
    """Resolve a tool call's ``base_dir`` to a root-relative fragment."""
    if not _is_absolute_path(base_dir):
        norm = posixpath.normpath(base_dir.strip().replace("\\", "/").lstrip("/"))
        if not _within_root(norm, root):
            return None, f"Error: base_dir {base_dir!r} leaves this turn's scope ({root}/)."
        return norm, None
    if workspace is None:
        return None, "Error: cannot verify base_dir without a bound workspace."
    try:
        fragment = workspace.present_path(workspace.resolve_path(base_dir))
    except Exception:
        logger.debug("campus: could not resolve base_dir %r", base_dir, exc_info=True)
        return None, f"Error: base_dir {base_dir!r} is outside this turn's scope ({root}/)."
    if not _within_root(fragment, root):
        return None, f"Error: base_dir {base_dir!r} leaves this turn's scope ({root}/)."
    return posixpath.normpath(fragment.lstrip("/")), None


class WriteRootMiddleware(AgentMiddleware[Any, Any]):
    """Confine filesystem/builtin tools to the turn's resolved workspace scope."""

    def __init__(
        self,
        resolver: Resolver,
        *,
        workspace: Any = None,
        blocked_tools: frozenset[str] = frozenset(),
    ) -> None:
        self._resolver = resolver
        self._workspace = workspace
        self.blocked_tools = frozenset(blocked_tools)

    def _error(self, request: ToolCallRequest, content: str, default_name: str = "tool") -> ToolMessage:
        tool_name, call_id = tool_call_meta(request)
        return ToolMessage(
            content=content,
            name=tool_name or default_name,
            tool_call_id=call_id,
            status="error",
        )

    def _prepare(self, request: ToolCallRequest) -> tuple[ToolCallRequest | ToolMessage, str | None]:  # noqa: PLR0911, PLR0912, PLR0915
        configurable = current_configurable(request)
        try:
            root = resolve_write_root(self._resolver, configurable)
        except Exception:
            logger.warning("campus: write-root resolver failed; refusing tool call", exc_info=True)
            return self._error(
                request,
                "Error: this turn's data scope could not be resolved; tool calls are disabled.",
            ), None
        if root is None:
            return request, None
        tool_name, _call_id = tool_call_meta(request)
        base = tool_base_name(tool_name)
        if base in self.blocked_tools:
            return self._error(
                request,
                f"Error: tool {base!r} is not available while this turn's data scope is {root}/.",
            ), None
        if base == "execute":
            return self._error(
                request,
                f"Error: shell execution is not available while this turn is limited to {root}/.",
                "execute",
            ), None
        path_keys = _EXTRA_PATH_KEYS.get(base)
        scoped_filesystem = base in READ_TOOLS or base in WRITE_TOOLS
        if path_keys is None and not scoped_filesystem:
            return request, root
        raw_args: Any = request.tool_call.get("args") or {}
        if not isinstance(raw_args, dict):
            return request, root
        new_args = dict(raw_args)
        changed = False
        keys = path_keys if path_keys is not None else _PATH_KEYS

        base_dir: str | None = None
        if scoped_filesystem:
            candidate = new_args.get("base_dir")
            if isinstance(candidate, str) and candidate.strip():
                base_dir = candidate.strip()
        if base_dir is not None:
            scoped_dir, error = _scope_base_dir(base_dir, root, self._workspace)
            if error is not None or scoped_dir is None:
                return self._error(request, error or "Error: invalid base_dir."), root
            new_args.pop("base_dir", None)
            changed = True
        else:
            scoped_dir = root

        has_path = any(isinstance(new_args.get(key), str) and new_args.get(key, "").strip() for key in keys)
        if not has_path and base in _PATHLESS_READ_DEFAULTS:
            new_args["path"] = root
            changed = True
            has_path = True

        for key in keys:
            value = new_args.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            raw = value.strip()
            if base_dir is not None and not _is_absolute_path(raw):
                assert scoped_dir is not None
                target = posixpath.normpath(posixpath.join(scoped_dir, raw.replace("\\", "/")))
                if not _within_root(target, root):
                    return self._error(
                        request,
                        f"Error: path {raw!r} leaves this turn's scope ({root}/).",
                    ), root
                if target != value:
                    new_args[key] = target
                    changed = True
                continue
            rewritten, error = _confine_path(raw, root, self._workspace)
            if error is not None:
                return self._error(request, error), root
            assert rewritten is not None
            if rewritten != value:
                new_args[key] = rewritten
                changed = True

        if not changed:
            return request, root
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
                return updated, root
        request.tool_call = new_call
        return request, root

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Any],
    ) -> Any:
        prepared, root = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        token = set_write_root(root)
        try:
            return handler(prepared)
        finally:
            reset_write_root(token)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        prepared, root = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        token = set_write_root(root)
        try:
            return await handler(prepared)
        finally:
            reset_write_root(token)
