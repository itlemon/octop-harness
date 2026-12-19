"""CAMPUS-CUSTOM: capabilities this campus build advertises to its host.

campus-octop probes ``CAPABILITIES`` (see its
``src/octop/campus/isolation/harness_capability.py``) before taking the
per-user data-isolation path. A plain upstream wheel does not ship this
module, so the probe refuses to run the per-user path on it instead of
silently falling back to one memory namespace / one writable workspace for
everybody.

Only set a capability to ``True`` when it is implemented and covered by tests.
"""

from __future__ import annotations

__all__ = ["CAPABILITIES"]

CAPABILITIES: dict[str, bool] = {
    # ``HarnessAgentConfig.memory_namespace_resolver`` resolves a namespace
    # per turn from the graph ``configurable`` (e.g. the turn's ``user``).
    "per_turn_memory_namespace": True,
    # ``HarnessAgentConfig.write_root_resolver`` confines filesystem write
    # tools to a workspace-relative subroot for the current turn.
    "per_turn_write_root": True,
    # Filesystem and builtin read/write tools are confined to the same root;
    # USER.md / MEMORY.md are loaded from the turn's scope root.
    "per_turn_read_scope": True,
    "per_turn_scoped_memory_documents": True,
}
