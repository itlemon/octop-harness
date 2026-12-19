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

    def test_read_tools_are_confined_to_the_scope(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        for raw, expected in (
            ("notes/a.txt", "users/1/notes/a.txt"),
            ("users/2/a.txt", "users/1/users/2/a.txt"),
            ("users/1/own.txt", "users/1/own.txt"),
        ):
            request = _request("read_file", {"file_path": raw})
            seen: list[str] = []

            def handler(item: ToolCallRequest, seen: list[str] = seen) -> ToolMessage:
                seen.append(item.tool_call["args"]["file_path"])
                return ToolMessage(content="ok", name="read_file", tool_call_id="call-1")

            result = mw.wrap_tool_call(request, handler)
            assert isinstance(result, ToolMessage) and result.content == "ok"
            assert seen == [expected]

    def test_absolute_read_outside_scope_is_rejected(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        raw = str((tmp_path / "users" / "2" / "a.txt").resolve())
        request = _request("read_file", {"file_path": raw})

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("outside-root read must not run")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_pathless_reads_default_to_scope(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        for name in ("ls", "glob", "grep"):
            request = _request(name, {})
            seen: list[dict[str, Any]] = []

            def handler(
                item: ToolCallRequest,
                seen: list[dict[str, Any]] = seen,
                tool_name: str = name,
            ) -> ToolMessage:
                seen.append(dict(item.tool_call["args"]))
                return ToolMessage(content="ok", name=tool_name, tool_call_id="call-1")

            mw.wrap_tool_call(request, handler)
            assert seen[0]["path"] == "users/1"

    def test_base_dir_cannot_escape_scope(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        raw_args = {"file_path": "pwn.txt", "base_dir": "users/2", "content": "x"}
        request = _request("write_file", raw_args)

        def handler(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("base_dir escape must not run")

        result = mw.wrap_tool_call(request, handler)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_base_dir_inside_scope_is_rebased(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request(
            "write_file",
            {"file_path": "pwn.txt", "base_dir": "users/1/sub", "content": "x"},
        )
        seen: list[dict[str, Any]] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(dict(item.tool_call["args"]))
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen[0]["file_path"] == "users/1/sub/pwn.txt"
        assert "base_dir" not in seen[0]

    def test_desktop_screenshot_paths_are_confined(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request(
            "desktop_screenshot",
            {"path": "outbound/screenshots/shot.png"},
        )
        seen: list[dict[str, Any]] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(dict(item.tool_call["args"]))
            return ToolMessage(content="ok", name="desktop_screenshot", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen[0]["path"] == "users/1/outbound/screenshots/shot.png"

        escape = _request(
            "desktop_screenshot",
            {"path": "outbound/../../../users/2/pwn.png"},
        )

        def deny(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("escaping screenshot path must not run")

        result = mw.wrap_tool_call(escape, deny)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_desktop_screenshot_tool_rejects_relative_escape(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib

        ds = importlib.import_module("octop_harness.builtin.tools.desktop_screenshot")
        from octop_harness.backends.local_shell import LocalShellBackend
        from octop_harness.backends.workspace import BackendWorkspace
        from octop_harness.isolation import reset_write_root, set_write_root

        ws = BackendWorkspace(LocalShellBackend(root_dir=str(tmp_path), virtual_mode=False), str(tmp_path))

        def must_not_capture(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("an escaping screenshot path must not reach capture")

        monkeypatch.setattr(ds, "_run_capture", must_not_capture)
        tool = ds.build_desktop_screenshot_tool(ws)
        token = set_write_root("users/1")
        try:
            result = tool.invoke({"path": "outbound/../../../users/2/pwn.png"})
        finally:
            reset_write_root(token)
        assert isinstance(result, str)
        assert result.startswith("Error")
        assert not (tmp_path / "users" / "2" / "pwn.png").exists()

    def test_env_file_tools_are_scoped(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("write_env_file", {"file": ".env", "updates": {"A": "B"}})
        seen: list[dict[str, Any]] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(dict(item.tool_call["args"]))
            return ToolMessage(content="ok", name="write_env_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen[0]["file"] == "users/1/.env"

        escape = _request("read_env_file", {"file": "../users/2/.env"})

        def deny(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("env escape must not run")

        result = mw.wrap_tool_call(escape, deny)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_send_file_is_scoped(self, tmp_path: Path) -> None:
        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("send_file_to_user", {"file_path": "report.md"})
        seen: list[str] = []

        def handler(item: ToolCallRequest) -> ToolMessage:
            seen.append(item.tool_call["args"]["file_path"])
            return ToolMessage(content="ok", name="send_file_to_user", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen == ["users/1/report.md"]

        escape = _request("send_file_to_user", {"file_path": "../../users/2/a.md"})

        def deny(_item: ToolCallRequest) -> ToolMessage:
            raise AssertionError("send_file escape must not run")

        result = mw.wrap_tool_call(escape, deny)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_blocked_tools_are_refused_while_scoped(self, tmp_path: Path) -> None:
        mw = WriteRootMiddleware(
            lambda _c: "users/1",
            workspace=_workspace(tmp_path),
            blocked_tools=frozenset({"mcp__fs__write"}),
        )
        request = _request("mcp__fs__write", {"path": "/tmp/x"})
        result = mw.wrap_tool_call(request, lambda _r: ToolMessage(content="ok", name="t", tool_call_id="call-1"))
        assert isinstance(result, ToolMessage)
        assert result.status == "error"

    def test_scope_context_is_set_for_the_tool_call(self, tmp_path: Path) -> None:
        from octop_harness.isolation import current_write_root

        mw = self._mw(tmp_path, lambda _c: "users/1")
        request = _request("write_file", {"file_path": "a.txt", "content": "x"})
        seen: list[str | None] = []

        def handler(_item: ToolCallRequest) -> ToolMessage:
            seen.append(current_write_root())
            return ToolMessage(content="ok", name="write_file", tool_call_id="call-1")

        mw.wrap_tool_call(request, handler)
        assert seen == ["users/1"]
        assert current_write_root() is None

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


class TestScopedMemoryDocuments:
    def test_user_docs_are_loaded_from_scope(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from octop_harness.middleware.scoped_memory import ScopedMemoryMiddleware

        class _Backend:
            def download_files(self, paths: list[str]) -> list[Any]:
                return [SimpleNamespace(error=None, content=b"shared") for _ in paths]

        class _Ws:
            def download_bytes(self, path: str) -> bytes | None:
                table = {
                    "users/1/USER.md": b"alice profile",
                    "users/1/MEMORY.md": b"alice notes",
                }
                return table.get(path)

        mw = ScopedMemoryMiddleware(
            backend=_Backend(),
            sources=["/ws/AGENTS.md", "/ws/USER.md", "/ws/MEMORY.md"],
            system_prompt="<agent_memory>{agent_memory}</agent_memory>",
            workspace=_Ws(),
            write_root_resolver=lambda cfg: f"users/{cfg.get('user')}",
        )
        update = mw.before_agent({}, None, {"configurable": {"user": "1"}})
        contents = update["memory_contents"]
        assert contents["/ws/AGENTS.md"] == "shared"
        assert contents["/ws/USER.md"] == "alice profile"
        assert contents["/ws/MEMORY.md"] == "alice notes"

    def test_unscoped_turn_uses_upstream_loading(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from octop_harness.middleware.scoped_memory import ScopedMemoryMiddleware

        class _Backend:
            def download_files(self, paths: list[str]) -> list[Any]:
                return [SimpleNamespace(error=None, content=b"root") for _ in paths]

        class _Ws:
            def download_bytes(self, path: str) -> bytes | None:
                raise AssertionError("unscoped turn must not read a scoped file")

        mw = ScopedMemoryMiddleware(
            backend=_Backend(),
            sources=["/ws/USER.md"],
            system_prompt="<agent_memory>{agent_memory}</agent_memory>",
            workspace=_Ws(),
            write_root_resolver=lambda _cfg: None,
        )
        update = mw.before_agent({}, None, {"configurable": {"user": "1"}})
        assert update["memory_contents"] == {"/ws/USER.md": "root"}


class TestScopedJsonl:
    def test_jsonl_writes_under_user_root(self, tmp_path: Path) -> None:
        from langchain_core.messages import HumanMessage

        mw = MemoryMiddleware(
            service=None,
            jsonl_enabled=True,
            jsonl_dir=tmp_path / "sessions",
            write_root_resolver=lambda cfg: "users/1",
        )
        mw._write_jsonl([HumanMessage(content="hello")], {"user": "1", "thread_id": "t"})
        files = list((tmp_path / "sessions").rglob("*.jsonl"))
        assert len(files) == 1
        assert "users/1" in files[0].as_posix()
        assert not (tmp_path / "sessions").glob("*.jsonl") or list((tmp_path / "sessions").glob("*.jsonl")) == []


class TestScopedMediaOutput:
    def test_generated_media_lands_under_scope(self, tmp_path: Path) -> None:
        import asyncio

        from octop_harness.isolation import reset_write_root, set_write_root
        from octop_harness.media.artifacts import WorkspaceMediaArtifactStore
        from octop_harness.media.models import GeneratedMedia

        uploaded: list[str] = []

        class _Ws:
            def materialize_local(self, path: str) -> None:
                return None

            async def aupload_bytes(self, path: str, data: bytes) -> None:
                uploaded.append(path)

        store = WorkspaceMediaArtifactStore(_Ws(), output_dir="generated")  # type: ignore[arg-type]
        token = set_write_root("users/1")
        try:
            asyncio.run(
                store.store(
                    [GeneratedMedia(data=b"x", media_type="image/png", extension="png")],
                    kind="image",
                    prefix="img",
                )
            )
        finally:
            reset_write_root(token)
        assert uploaded and uploaded[0].startswith("users/1/generated/image/")
