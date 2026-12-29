"""Runtime wiring for the structured ``octop-memory`` integration.

``HarnessAgent`` has several memory touchpoints: tools, middleware,
checkpointer reuse, and session-end extraction. This module keeps those
touchpoints behind one small component so the agent facade does not need to
know how ``Memory`` / ``MemoryService`` are assembled.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langgraph.channels.delta import DeltaChannel
from langgraph.graph.message import _messages_delta_reducer
from octop_memory import Memory, MemoryService

from octop_harness.builtin.tools.memory_tools import build_memory_tools
from octop_harness.memory.llm_client import HarnessAgentLLMClient
from octop_harness.memory.store import (
    MemoryIdentity,
    close_memory_resources,
    memory_identity,
    resolve_backend_config,
    shared_memory_store,
)
from octop_harness.middleware.memory import MemoryMiddleware

if TYPE_CHECKING:
    from octop_harness.backends.workspace import BackendWorkspace
    from octop_harness.config import HarnessAgentConfig
    from octop_harness.llm.factory import ChatModelFactory

logger = logging.getLogger(__name__)

_CHECKPOINT_MESSAGES_CHANNEL = DeltaChannel(lambda state, writes: _messages_delta_reducer(state, list(writes)), list)


class MemoryRuntime:
    """Per-agent memory wiring: tools, middleware, aux LLM.

    The ``Memory`` backend + checkpointer pool is process-shared for a given
    namespace + DSN/path (see ``octop_harness.memory.store``). Rebuilds swap
    this runtime and the graph; they do not open a second store.
    """

    def __init__(
        self,
        *,
        config: HarnessAgentConfig,
        workspace_path: Path,
        model_factory: ChatModelFactory,
        workspace: BackendWorkspace | None = None,
    ) -> None:
        self._config = config
        self._workspace_path = workspace_path
        self._workspace = workspace
        self._model_factory = model_factory
        self._memory: Memory | None = None
        self._memory_key: MemoryIdentity | None = None
        self._service: MemoryService | None = None
        self._middleware: MemoryMiddleware | None = None
        self._middleware_kwargs: dict[str, Any] | None = None
        self._llm_client: HarnessAgentLLMClient | None = None
        self._lifecycle_lock = threading.RLock()
        self._closed = False
        # Retired middleware can still have accepted work using this memory.
        self._live_middlewares: set[MemoryMiddleware] = set()
        # CAMPUS-CUSTOM: per-turn namespaces (``memory_namespace_resolver``).
        self._per_turn = config.memory_namespace_resolver is not None
        self._default_namespace = str(config.memory_namespace or config.name or "").strip() or "octop-harness"
        self._namespace_services: dict[str, MemoryService] = {}
        self._namespace_identities: dict[str, MemoryIdentity] = {}
        self._namespace_roots: dict[str, str | None] = {}

        if config.memory_enabled:
            self._memory = self._build_memory()
            self._llm_client = self._build_llm_client() if config.memory_aux_model_enabled else None
            self._service = self._make_service(self._memory)
        self._service_resolver = self.service_for_configurable if self._per_turn else None
        self._all_services = self.all_services if self._per_turn else None

    def _make_service(self, memory: Memory, *, root: str | None = None) -> MemoryService:
        workspace = self._workspace
        prefix = f"{root}/" if root else ""

        def _documents() -> dict[str, str]:
            if workspace is None:
                return {}
            return {
                name: (workspace.download_bytes(f"{prefix}{name}") or b"").decode("utf-8")
                for name in ("USER.md", "MEMORY.md")
            }

        return MemoryService(
            memory,
            llm=self._llm_client,
            config=_extraction_service_config(self._config),
            host="octop-harness",
            manual_documents_provider=_documents if workspace is not None else None,
        )

    def service_for_configurable(self, configurable: Mapping[str, Any]) -> MemoryService | None:
        """Return the ``MemoryService`` for this turn (CAMPUS-CUSTOM).

        Without ``memory_namespace_resolver`` this is the static service.
        With one, the namespace is resolved from *configurable* (e.g. the
        turn's ``user``); a resolver failure returns ``None`` so the turn runs
        without memory instead of sharing the default namespace.
        """
        if not self._per_turn:
            return self._service
        if self._closed or self._service is None:
            return None
        resolver = self._config.memory_namespace_resolver
        if resolver is None:  # pragma: no cover - guarded by _per_turn
            return self._service
        from octop_harness.isolation import resolve_memory_namespace, resolve_write_root

        try:
            namespace = resolve_memory_namespace(
                resolver,
                configurable,
                default=self._default_namespace,
            )
            root: str | None = None
            if self._config.write_root_resolver is not None:
                root = resolve_write_root(self._config.write_root_resolver, configurable)
        except Exception:
            logger.warning("campus: memory namespace resolver failed; skipping memory", exc_info=True)
            return None
        if namespace == self._default_namespace and root is None:
            return self._service
        return self._service_for_namespace(namespace, root=root)

    def _service_for_namespace(self, namespace: str, *, root: str | None = None) -> MemoryService | None:
        with self._lifecycle_lock:
            existing = self._namespace_services.get(namespace)
            if existing is not None:
                return existing
            try:
                identity = memory_identity(self._config, self._workspace_path, namespace=namespace)
                if identity is not None:

                    def _factory(ns: str = namespace) -> Memory:
                        return self._construct_memory(ns)

                    memory = shared_memory_store().acquire(identity, _factory)
                    self._namespace_identities[namespace] = identity
                else:
                    memory = self._construct_memory(namespace)
                service = self._make_service(memory, root=root)
            except Exception:
                logger.warning("campus: could not open memory namespace %s", namespace, exc_info=True)
                return None
            self._namespace_services[namespace] = service
            self._namespace_roots[namespace] = root
            return service

    def all_services(self) -> list[MemoryService]:
        """Default service plus every lazily resolved per-turn namespace."""
        services: list[MemoryService] = []
        seen: set[int] = set()
        for service in (self._service, *self._namespace_services.values()):
            if service is None or id(service) in seen:
                continue
            seen.add(id(service))
            services.append(service)
        return services

    @property
    def memory(self) -> Any | None:
        """The backing ``Memory`` instance, or ``None`` when disabled."""
        return self._memory

    @property
    def service(self) -> Any | None:
        """The bound ``MemoryService``, or ``None`` when memory is disabled."""
        return self._service

    @property
    def middleware(self) -> MemoryMiddleware | None:
        """The cached middleware instance, once built for the graph."""
        return self._middleware

    def build_tools(self) -> list[Any]:
        """Return service-backed memory tools for the agent tool list."""
        if self._service is None:
            return []
        if self._per_turn:
            from octop_harness.memory.turn_context import TurnRoutedService

            return list(build_memory_tools(TurnRoutedService(self)))  # type: ignore[arg-type]
        return list(build_memory_tools(self._service))

    def build_middleware(self) -> MemoryMiddleware | None:
        """Build ``MemoryMiddleware`` for memory capture and/or JSONL.

        ``MemoryMiddleware`` handles two concerns: the MemoryService lifecycle
        hooks and the daily JSONL session log. They can be toggled
        independently:

        * ``memory_enabled=False`` (or no service) -> JSONL only.
        * ``session_log_enabled=False`` -> MemoryService only.
        * Both off -> middleware skipped entirely (return ``None``).

        When Memory is on, JSONL additionally honors ``memory_jsonl_enabled``;
        when Memory is off, only ``session_log_enabled`` gates JSONL.
        """
        with self._lifecycle_lock:
            if self._closed:
                return None
            return self._build_middleware()

    def _build_middleware(self) -> MemoryMiddleware | None:
        cfg = self._config
        service = self._service
        if service is None and not cfg.session_log_enabled:
            return None

        jsonl_active = cfg.session_log_enabled and (service is None or cfg.memory_jsonl_enabled)
        jsonl_dir_cfg = cfg.memory_jsonl_dir if cfg.memory_jsonl_dir is not None else cfg.session_log_dir
        if jsonl_dir_cfg is None:
            prefix = str(cfg.system_files_path or "").strip()
            system = self._workspace_path / prefix if prefix else self._workspace_path
            jsonl_dir = system / "sessions"
        else:
            jsonl_dir = Path(jsonl_dir_cfg)
            if not jsonl_dir.is_absolute():
                jsonl_dir = self._workspace_path / jsonl_dir

        # Mutually exclusive automatic triggers: wire exactly one timer.
        extract_idle_seconds = 0.0
        extract_interval_seconds = 0.0
        if cfg.memory_extract_on_session_end:
            if cfg.memory_extract_trigger_mode == "interval":
                extract_interval_seconds = cfg.memory_extract_interval_seconds
            else:
                extract_idle_seconds = cfg.memory_extract_idle_seconds
        on_chat_model = self._llm_client.set_current_model if self._llm_client is not None else None
        # Slimming is host-scheduled (ADR-027). Default on when MemoryService
        # is bound; one-shot MemoryMiddleware() elsewhere stays off (0).
        maintenance_interval = 3600.0 if service is not None else 0.0
        kwargs: dict[str, Any] = {
            "service": service,
            "service_resolver": self._service_resolver,
            "all_services": self._all_services,
            "write_root_resolver": cfg.write_root_resolver,
            "recall_inject_enabled": cfg.memory_recall_inject_enabled,
            "capture_enabled": cfg.memory_capture_enabled,
            "extract_idle_seconds": extract_idle_seconds,
            "extract_interval_seconds": extract_interval_seconds,
            "jsonl_enabled": jsonl_active,
            "jsonl_dir": jsonl_dir if jsonl_active else None,
            "jsonl_max_bytes": cfg.session_log_max_bytes,
            "on_chat_model": on_chat_model,
            "maintenance_interval_seconds": maintenance_interval,
            "checkpoint_messages_channel": _CHECKPOINT_MESSAGES_CHANNEL,
            # Start the first maintenance pass shortly after binding.
            "maintenance_initial_delay_seconds": 1.0,
        }
        # The middleware owns live timers (maintenance, interval/idle extract)
        # and per-session state; none of it depends on the graph shape. A
        # recompile (MCP tool injection, subagent reload, bootstrap) must
        # therefore reuse the running instance: building a second one would
        # arm a duplicate hourly timer, and the dropped instance is kept alive
        # by its own ``threading.Timer`` — it re-arms forever, so every
        # recompile used to leak one more maintenance beat.
        previous = self._middleware
        if previous is not None and self._middleware_kwargs == kwargs:
            self._bind_manual_review_scheduler(previous)
            return previous
        self._middleware = MemoryMiddleware(**kwargs)
        self._live_middlewares.add(self._middleware)
        self._middleware_kwargs = kwargs
        if previous is not None:
            # Config actually changed — retire the old timers rather than
            # letting them run beside the new ones.
            previous.shutdown(on_idle=lambda: self._forget_middleware(previous))
        self._bind_manual_review_scheduler(self._middleware)
        return self._middleware

    def _forget_middleware(self, middleware: MemoryMiddleware) -> None:
        with self._lifecycle_lock:
            self._live_middlewares.discard(middleware)

    def _bind_manual_review_scheduler(self, middleware: MemoryMiddleware) -> None:
        """Point saves at this middleware's background review, when the service supports it."""
        service = self._service
        setter = getattr(service, "set_manual_review_scheduler", None) if service is not None else None
        if setter is not None:
            setter(middleware.schedule_manual_review)

    def end_session(
        self,
        session_id: str,
        *,
        background: bool = True,
    ) -> None:
        """Trigger MemoryService extraction for a finished logical session."""
        if not self._config.memory_extract_on_session_end:
            return
        if self._service is None:
            return
        middleware = self._middleware
        if middleware is None:
            middleware = self.build_middleware()
        if middleware is not None:
            middleware.end_session(session_id, background=background)

    def close(self) -> None:
        """Stop new work and release ``Memory`` once accepted workers finish.

        This is idempotent and does not wait for background work. The shared
        backend + checkpointer claim stays alive until all current and retired
        middleware workers finish, then closes when the last runtime lets go.
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            middlewares = list(self._live_middlewares)
            self._live_middlewares.clear()
            key, memory = self._memory_key, self._memory
            namespace_identities = list(self._namespace_identities.values())
            self._namespace_identities.clear()
            self._namespace_services.clear()
            self._namespace_roots.clear()
            self._memory_key = None
            self._memory = None
            self._service = None
            self._middleware = None
            self._middleware_kwargs = None
            self._llm_client = None

        def release_memory() -> None:
            if key is not None:
                shared_memory_store().release(key)
            elif memory is not None:
                close_memory_resources(memory)
            for identity in namespace_identities:
                shared_memory_store().release(identity)

        if not middlewares:
            release_memory()
            return

        remaining = len(middlewares)
        release_lock = threading.Lock()

        def on_idle() -> None:
            nonlocal remaining
            with release_lock:
                remaining -= 1
                last = remaining == 0
            if last:
                release_memory()

        for middleware in middlewares:
            middleware.shutdown(on_idle=on_idle)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):  # pragma: no cover - destructor must not raise
            self.close()

    def _build_memory(self) -> Memory:
        """Acquire the backing ``Memory``, sharing one per namespace + location.

        ``memory_backend`` may be a backend-type string, a dict spec
        (``{"type": "...", **kwargs}``), or a pre-built ``MemoryBackend``.
        SQLite defaults to a per-agent ``{workspace}/memory.sqlite``.
        Live backend instances are not shared.
        """
        identity = memory_identity(self._config, self._workspace_path)
        if identity is None:
            return self._construct_memory()
        self._memory_key = identity
        return shared_memory_store().acquire(identity, self._construct_memory)

    def _construct_memory(self, namespace: str | None = None) -> Memory:
        cfg = self._config
        spec = cfg.memory_backend
        namespace = namespace or cfg.memory_namespace or cfg.name

        if isinstance(spec, str):
            return Memory(
                namespace=namespace,
                backend=spec,
                backend_config=self._memory_backend_config(spec, cfg.memory_backend_config),
            )
        if isinstance(spec, dict):
            backend_type = spec.get("type", "sqlite")
            backend_config = {str(k): v for k, v in spec.items() if k != "type"}
            resolved_config = self._memory_backend_config(str(backend_type), backend_config)
            return Memory(namespace=namespace, backend=backend_type, backend_config=resolved_config)
        return Memory(namespace=namespace, backend=spec)

    def _memory_backend_config(
        self,
        backend_type: str,
        config: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Apply workspace-scoped defaults to the memory backend config."""
        return resolve_backend_config(self._config, self._workspace_path, backend_type, config)

    def _build_llm_client(self) -> HarnessAgentLLMClient | None:
        """Build the auxiliary LLM client used by extraction / promotion."""
        cfg = self._config
        aux = cfg.memory_aux_light_model or cfg.memory_aux_heavy_model
        default = cfg.default_model
        if aux is None and default is None:
            logger.info("memory aux LLM disabled: no aux / default model ref configured")
            return None
        try:
            return HarnessAgentLLMClient(
                self._model_factory,
                aux_model=aux,
                default_model=default,
                light_timeout_s=cfg.memory_aux_light_timeout_s,
                heavy_timeout_s=cfg.memory_aux_heavy_timeout_s,
                default_max_tokens=cfg.memory_aux_max_tokens,
                extra_body=cfg.memory_aux_extra_body,
                thinking=cfg.memory_aux_thinking,
                max_retries=cfg.memory_aux_max_retries,
                retry_backoff_s=cfg.memory_aux_retry_backoff_s,
                on_aux_usage=cfg.on_aux_usage,
            )
        except (ValueError, TypeError):  # pragma: no cover - defensive
            logger.warning(
                "memory aux LLM client construction failed; extraction will degrade",
                exc_info=True,
            )
            return None


def _extraction_service_config(config: HarnessAgentConfig) -> dict[str, Any] | None:
    """Extraction policy forwarded into octop-memory's ``extraction`` config.

    ``CandidateExtractor`` always sends its own ``max_tokens`` (default
    2048), so the host budget has to land in ``extraction.max_tokens``.
    Optional retention guidance lands in ``extraction.keep_rules`` and
    ``extraction.skip_rules``.
    """
    if (config.memory_extract_keep_rules or config.memory_extract_skip_rules) and not getattr(
        MemoryService, "supports_extraction_rules", False
    ):
        raise ValueError("Configured memory extraction rules require an octop-memory build with retention rule support")
    extraction: dict[str, Any] = {}
    if config.memory_extract_max_tokens is not None:
        extraction["max_tokens"] = config.memory_extract_max_tokens
    if config.memory_extract_keep_rules is not None:
        extraction["keep_rules"] = config.memory_extract_keep_rules
    if config.memory_extract_skip_rules is not None:
        extraction["skip_rules"] = config.memory_extract_skip_rules
    return {"extraction": extraction} if extraction else None


__all__ = ["MemoryRuntime"]
