"""Tests for the campus per-turn isolation extension points (proposal 0021)."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.campus_capabilities import CAPABILITIES
from octop_harness.config import HarnessAgentConfig, ModelConfig, ProviderConfig
from octop_harness.isolation import (
    WriteRootMiddleware,
    normalize_write_root,
    resolve_write_root,
)
from octop_harness.middleware.memory import MemoryMiddleware


def _request(name: str, args: dict[str, Any]) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": args, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )


def _workspace(tmp_path: Path) -> Any:
    root = tmp_path.resolve()

    def resolve_path(path: str) -> str:
        if path.startswith(str(root)):
            return path
        if path.startswith("/"):
            return str((root / path.lstrip("/")).resolve())
        return str((root / path).resolve())

    def present_path(path: str) -> str:
        return Path(path).resolve().relative_to(root).as_posix() or "."

    return SimpleNamespace(resolve_path=resolve_path, present_path=present_path)


class TestCapabilities:
    def test_both_capabilities_are_advertised(self) -> None:
        assert CAPABILITIES["per_turn_memory_namespace"] is True
        assert CAPABILITIES["per_turn_write_root"] is True
        assert all(isinstance(value, bool) for value in CAPABILITIES.values())


class TestConfig:
    def test_resolvers_round_trip_are_dropped(self, tmp_path: Path) -> None:
        cfg = HarnessAgentConfig(
            name="a",
            workspace_dir=tmp_path,
            memory_namespace_resolver=lambda _c: "ns",
            write_root_resolver=lambda _c: "users/1",
        )
        dumped = cfg.to_dict()
        assert "memory_namespace_resolver" not in dumped
        assert "write_root_resolver" not in dumped
        loaded = HarnessAgentConfig.from_dict(dumped)
        assert loaded.memory_namespace_resolver is None
        assert loaded.write_root_resolver is None
        assert loaded.memory_namespace == cfg.memory_namespace


class TestWriteRootHelpers:
    def test_normalize_accepts_relative(self) -> None:
        assert normalize_write_root("users/1") == "users/1"
        assert normalize_write_root("users/1/") == "users/1"
        assert normalize_write_root("./users/1") == "users/1"
        assert normalize_write_root("") is None
        assert normalize_write_root(None) is None
        assert normalize_write_root(".") is None

    @pytest.mark.parametrize("raw", ["/abs", "~/home", "C:/win", "users/../../etc", ".."])
    def test_normalize_rejects_escapes(self, raw: str) -> None:
        with pytest.raises(ValueError):
            normalize_write_root(raw)

    def test_resolver_receives_read_only_context(self) -> None:
        seen: list[Any] = []

        def resolver(context: Any) -> str:
            seen.append(context)
            return "users/7"

        assert resolve_write_root(resolver, {"user": "7"}) == "users/7"
        assert isinstance(seen[0], MappingProxyType)
        with pytest.raises(TypeError):
            seen[0]["user"] = "8"  # type: ignore[index]


class TestWriteRootMiddleware:
    def _mw(self, tmp_path: Path, resolver: Any) -> WriteRootMiddleware:
        return WriteRootMiddleware(resolver, workspace=_workspace(tmp_path))

    def test_relative_write_lands_inside_root(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/42")
        request = _request("write_file", {"file_path": "outbound/a.txt", "content": "x"})
        captured: dict[str, Any] = {}

        def handler(item: ToolCallRequest) -> ToolMessage:
            captured.update(item.tool_call["args"])
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert captured["file_path"] == "users/42/outbound/a.txt"

    def test_relative_edit_and_delete_are_confined(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        for name, args in (
            ("edit_file", {"file_path": "note.md"}),
            ("append_file", {"file_path": "note.md"}),
            ("delete", {"file_path": "note.md"}),
        ):
            seen: list[dict[str, Any]] = []

            def handler(
                item: ToolCallRequest,
                seen: list[dict[str, Any]] = seen,
                tool_name: str = name,
            ) -> ToolMessage:
                seen.append(dict(item.tool_call["args"]))
                return ToolMessage(content="ok", name=tool_name, tool_call_id="call-1")

            mw.wrap_tool_call(_request(name, args), handler)
            assert seen[0]["file_path"] == "users/1/note.md"

    def test_absolute_path_inside_root_is_allowed(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        raw = str((tmp_path / "users" / "1" / "a.txt").resolve())
        request = _request("write_file", {"file_path": raw, "content": "x"})
        seen: list[str] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(item.tool_call["args"]["file_path"])
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen == [raw]

    def test_absolute_path_outside_root_is_rejected(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        raw = str((tmp_path / "outbound" / "a.txt").resolve())
        request = _request("write_file", {"file_path": raw, "content": "x"})

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("outside-root write must not run")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "users/1" in str(result.content)

    def test_relative_escape_is_rejected(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("write_file", {"file_path": "../users/2/a.txt", "content": "x"})

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("escaping write must not run")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_read_tools_are_untouched(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("read_file", {"file_path": "users/2/a.txt"})
        seen: list[str] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(item.tool_call["args"]["file_path"])
            return ToolMessage(content="ok", name="read_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen == ["users/2/a.txt"]

    def test_shell_execute_is_blocked_while_scoped(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("execute", {"command": "echo hi > users/2/x"})

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("execute must not run under a write root")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_resolver_none_keeps_workspace_unrestricted(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: None)
        request = _request("write_file", {"file_path": "notes/a.txt", "content": "x"})
        seen: list[str] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(item.tool_call["args"]["file_path"])
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen == ["notes/a.txt"]

    def test_resolver_failure_fails_closed(self, tmp_path: Path) -> None:
        def boom(_c: Any) -> str:
            raise RuntimeError("bad context")

        mw = self._mw(tmp_path, boom)
        request = _request("write_file", {"file_path": "a.txt", "content": "x"})

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("write must not run when scope resolution fails")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_async_wrap_matches_sync(self, tmp_path: Path) -> None:
        import asyncio

        mw = self._mw(tmp_path, lambda _c: "users/3")
        request = _request("write_file", {"file_path": "a.txt", "content": "x"})
        seen: list[str] = []

        async def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(item.tool_call["args"]["file_path"])
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        asyncio.run(mw.awrap_tool_call(request, handler))
        assert seen == ["users/3/a.txt"]


class _SpyService:
    def __init__(self) -> None:
        self.capture_calls: list[dict[str, Any]] = []
        self.recall_calls: list[dict[str, Any]] = []
        self.extract_calls: list[str] = []

    def recall(self, query: str, **kwargs: Any) -> MagicMock:
        self.recall_calls.append({"query": query, **kwargs})
        return MagicMock(rendered="")

    def capture_turn(self, **kwargs: Any) -> dict[str, Any]:
        self.capture_calls.append(kwargs)
        return {"ok": True}

    def extract(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        self.extract_calls.append(session_id)
        return {}


class TestMemoryMiddlewarePerTurnService:
    def _runtime(self, user: str) -> MagicMock:
        runtime = MagicMock()
        runtime.config = {"configurable": {"thread_id": "t1", "user": user, "source": "test"}}
        return runtime

    def test_recall_and_capture_route_by_user(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage

        services = {"alice": _SpyService(), "bob": _SpyService()}
        default = _SpyService()
        mw = MemoryMiddleware(
            service=default,  # type: ignore[arg-type]
            service_resolver=lambda cfg: services.get(str(cfg.get("user")), default),  # type: ignore[arg-type]
            jsonl_enabled=False,
        )

        for user, text in (("alice", "alice fact"), ("bob", "bob fact")):
            runtime = self._runtime(user)
            user_msg = HumanMessage(content=text)
            ai_msg = AIMessage(content=f"reply to {text}")
            mw.before_model({"messages": [user_msg]}, runtime)
            mw.after_model({"messages": [user_msg, ai_msg]}, runtime)

        assert [c["user"] for c in services["alice"].capture_calls] == ["alice fact"]
        assert [c["user"] for c in services["bob"].capture_calls] == ["bob fact"]
        assert default.capture_calls == []
        assert len(services["alice"].recall_calls) == 1
        assert len(services["bob"].recall_calls) == 1

    def test_end_session_extracts_with_the_session_service(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage

        alice = _SpyService()
        bob = _SpyService()
        mw = MemoryMiddleware(
            service=_SpyService(),  # type: ignore[arg-type]
            service_resolver=lambda cfg: alice if cfg.get("user") == "alice" else bob,  # type: ignore[arg-type]
            jsonl_enabled=False,
        )
        runtime = self._runtime("alice")
        user_msg = HumanMessage(content="hi")
        mw.before_model({"messages": [user_msg]}, runtime)
        mw.after_model({"messages": [user_msg, AIMessage(content="hello")]}, runtime)
        mw.end_session("t1", background=False)
        assert alice.extract_calls == ["t1"]
        assert bob.extract_calls == []

    def test_resolver_failure_skips_memory_instead_of_sharing_default(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage

        def boom(_cfg: Any) -> Any:
            raise RuntimeError("resolver exploded")

        default = _SpyService()
        mw = MemoryMiddleware(
            service=default,  # type: ignore[arg-type]
            service_resolver=boom,
            jsonl_enabled=False,
        )
        runtime = self._runtime("alice")
        user_msg = HumanMessage(content="secret")
        mw.before_model({"messages": [user_msg]}, runtime)
        mw.after_model({"messages": [user_msg, AIMessage(content="ok")]}, runtime)
        assert default.capture_calls == []
        assert default.recall_calls == []


def _agent_config(tmp_path: Path, **overrides: Any) -> HarnessAgentConfig:
    return HarnessAgentConfig(
        name="test-agent",
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": True},
        providers=[
            ProviderConfig(id="p", base_url="https://x", api_key="k", models=[ModelConfig(id="m")]),
        ],
        memory_enabled=True,
        memory_backend={"type": "sqlite", "db_path": str(tmp_path / "mem.sqlite")},
        checkpointer=False,
        **overrides,
    )


class TestMemoryRuntimePerTurnNamespaces:
    def _make_agent(self, tmp_path: Path, **overrides: Any) -> Any:
        from octop_harness.agent import HarnessAgent

        cfg = _agent_config(tmp_path, **overrides)
        with (
            patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
            patch("deepagents.create_deep_agent", return_value=MagicMock()),
        ):
            return HarnessAgent(cfg)

    def test_two_users_get_isolated_namespaces(self, tmp_path: Path) -> None:
        agent = self._make_agent(
            tmp_path,
            memory_namespace_resolver=lambda cfg: f"agent_u{cfg.get('user')}",
        )
        runtime = agent._memory_runtime
        alice = runtime.service_for_configurable({"user": "1"})
        bob = runtime.service_for_configurable({"user": "2"})
        assert alice is not None and bob is not None
        assert alice is not bob
        assert alice.memory.namespace == "agent_u1"
        assert bob.memory.namespace == "agent_u2"

        alice.save("Alice is preparing for graduate school", topic="study")
        assert alice.search("graduate school", max_results=5)["hits"]
        assert bob.search("graduate school", max_results=5)["hits"] == []

    def test_resolver_blank_falls_back_to_static_namespace(self, tmp_path: Path) -> None:
        agent = self._make_agent(tmp_path, memory_namespace_resolver=lambda _cfg: None)
        runtime = agent._memory_runtime
        assert runtime.service_for_configurable({"user": "1"}) is runtime.service
        assert runtime.service_for_configurable({"user": "2"}) is runtime.service

    def test_resolver_failure_skips_memory_for_turn(self, tmp_path: Path) -> None:
        def boom(_cfg: Any) -> str:
            raise RuntimeError("no context")

        agent = self._make_agent(tmp_path, memory_namespace_resolver=boom)
        assert agent._memory_runtime.service_for_configurable({"user": "1"}) is None

    def test_memory_tools_use_turn_service(self, tmp_path: Path) -> None:
        from octop_harness.memory.turn_context import (
            reset_memory_turn_service,
            set_memory_turn_service,
        )

        agent = self._make_agent(
            tmp_path,
            memory_namespace_resolver=lambda cfg: f"agent_u{cfg.get('user')}",
        )
        runtime = agent._memory_runtime
        alice = runtime.service_for_configurable({"user": "1"})
        bob = runtime.service_for_configurable({"user": "2"})
        assert alice is not None and bob is not None
        tools = {getattr(t, "name", ""): t for t in runtime.build_tools()}
        token = set_memory_turn_service(alice)
        try:
            result = tools["memory_save"].invoke({"content": "Alice likes green tea", "topic": "drink"})
        finally:
            reset_memory_turn_service(token)
        assert "saved" in str(result).lower()
        assert alice.search("green tea", max_results=5)["hits"]
        assert bob.search("green tea", max_results=5)["hits"] == []

    def test_write_root_middleware_is_wired_before_guard(self, tmp_path: Path) -> None:
        from octop_harness.agent import HarnessAgent
        from octop_harness.middleware.filesystem_guard import FilesystemGuardMiddleware

        captured: dict[str, Any] = {}

        def fake_create(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return MagicMock()

        cfg = _agent_config(
            tmp_path,
            write_root_resolver=lambda cfg: f"users/{cfg.get('user')}",
            memory_namespace_resolver=lambda cfg: f"agent_u{cfg.get('user')}",
        )
        with (
            patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
            patch("deepagents.create_deep_agent", side_effect=fake_create),
        ):
            HarnessAgent(cfg)

        middleware = captured["middleware"]
        types = [type(m) for m in middleware]
        assert WriteRootMiddleware in types
        assert FilesystemGuardMiddleware in types
        assert types.index(WriteRootMiddleware) < types.index(FilesystemGuardMiddleware)
