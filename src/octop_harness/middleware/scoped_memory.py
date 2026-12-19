"""CAMPUS-CUSTOM: per-turn scoped USER.md / MEMORY.md loading.

The upstream deepagents memory middleware loads a static list of workspace
files into the thread state. On a shared agent those two user-maintained
documents belong to the agent owner, not to each student. When a turn has a
scoped root, load ``USER.md`` / ``MEMORY.md`` from that root instead while
keeping shared persona files (``AGENTS.md`` / ``SOUL.md``) workspace-level.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from deepagents.middleware.memory import MemoryMiddleware as DeepAgentsMemoryMiddleware
from deepagents.middleware.memory import MemoryStateUpdate

from octop_harness.isolation import resolve_write_root

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime

logger = logging.getLogger(__name__)

_SCOPED_DOCUMENTS = frozenset({"USER.md", "MEMORY.md"})


def _basename(path: str) -> str:
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


class ScopedMemoryMiddleware(DeepAgentsMemoryMiddleware):
    """Load USER.md / MEMORY.md from the turn's scope root when one is active."""

    def __init__(
        self,
        *args: Any,
        workspace: Any,
        write_root_resolver: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._scoped_workspace = workspace
        self._scoped_resolver = write_root_resolver

    def _split_sources(self) -> tuple[list[str], dict[str, str]]:
        shared: list[str] = []
        scoped: dict[str, str] = {}
        for source in self.sources:
            name = _basename(source)
            if name in _SCOPED_DOCUMENTS:
                scoped[source] = name
            else:
                shared.append(source)
        return shared, scoped

    def _root_for(self, config: RunnableConfig | None) -> tuple[bool, str | None]:
        configurable: Mapping[str, Any] = {}
        if isinstance(config, dict):
            raw = config.get("configurable")
            if isinstance(raw, dict):
                configurable = raw
        try:
            return True, resolve_write_root(self._scoped_resolver, configurable)
        except Exception:
            logger.warning("campus: scoped memory root resolution failed; skipping user docs", exc_info=True)
            return False, None

    def before_agent(self, state: Any, runtime: Runtime, config: RunnableConfig) -> Any:  # type: ignore[override]
        if "memory_contents" in state:
            return None
        ok, root = self._root_for(config)
        if ok and root is None:
            return super().before_agent(state, runtime, config)
        contents: dict[str, str] = {}
        shared, scoped = self._split_sources()
        if shared:
            results = self._backend.download_files(shared)
            for path, response in zip(shared, results, strict=True):
                if response.error is not None:
                    if response.error == "file_not_found":
                        continue
                    raise ValueError(f"Failed to download {path}: {response.error}")
                if response.content is not None:
                    contents[path] = response.content.decode("utf-8")
        if ok and root is not None:
            for source, name in scoped.items():
                data = self._scoped_workspace.download_bytes(f"{root}/{name}")
                if data is not None:
                    contents[source] = data.decode("utf-8")
        return MemoryStateUpdate(memory_contents=contents)

    async def abefore_agent(self, state: Any, runtime: Runtime, config: RunnableConfig) -> Any:  # type: ignore[override]
        if "memory_contents" in state:
            return None
        ok, root = self._root_for(config)
        if ok and root is None:
            return await super().abefore_agent(state, runtime, config)
        contents: dict[str, str] = {}
        shared, scoped = self._split_sources()
        if shared:
            results = await self._backend.adownload_files(shared)
            for path, response in zip(shared, results, strict=True):
                if response.error is not None:
                    if response.error == "file_not_found":
                        continue
                    raise ValueError(f"Failed to download {path}: {response.error}")
                if response.content is not None:
                    contents[path] = response.content.decode("utf-8")
        if ok and root is not None:
            for source, name in scoped.items():
                data = await self._scoped_workspace.adownload_bytes(f"{root}/{name}")
                if data is not None:
                    contents[source] = data.decode("utf-8")
        return MemoryStateUpdate(memory_contents=contents)
