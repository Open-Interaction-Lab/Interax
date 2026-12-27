from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from anyio import fail_after

from interax_work import TaskContext
from interax_work.applications import AgentApplication
from interax_work.config import InteraxConfig, ProviderConfig
from interax_work.harness.catalog import SessionCatalog
from interax_work.harness.service import SessionService
from interax_work.mcp import MCPServer
from interax_work.streaming import EventEmitter
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import CallbackExecutor, item
from .test_skill_runtime import root_config


class RecordingMCP:
    name = "recording"

    def __init__(self) -> None:
        self.owner: asyncio.Task[Any] | None = None
        self.closed = False
        self.listed = False

    async def __aenter__(self) -> RecordingMCP:
        self.owner = asyncio.current_task()
        return self

    async def __aexit__(self, *arguments: object) -> None:
        assert asyncio.current_task() is self.owner
        self.closed = True

    async def list_tools(self, *arguments: object, **options: object) -> list[Any]:
        assert self.owner is not None and not self.closed
        self.listed = True
        return []


async def test_session_mcp_connections_share_the_worker_lifetime(tmp_path: Path) -> None:
    servers: list[RecordingMCP] = []

    def mcp_factory() -> list[MCPServer]:
        server = RecordingMCP()
        servers.append(server)
        return [cast(MCPServer, server)]

    service = SessionService(
        root_config(), skill_root="skills", workspace_parent=tmp_path, mcp_factory=mcp_factory
    )
    try:
        first = await service.create_session("live-slides")
        await service.create_session("live-slides")
        assert len(servers) == 2
        assert servers[0].owner is not servers[1].owner
        await service.close_session(first.session_id)
        assert servers[0].closed
        assert not servers[1].closed
    finally:
        await service.close()
    assert all(server.closed for server in servers)


async def test_waiting_for_one_worker_to_close_does_not_block_another_session(
    tmp_path: Path,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowShutdown(RecordingMCP):
        async def __aexit__(self, *arguments: object) -> None:
            entered.set()
            await release.wait()
            await super().__aexit__(*arguments)

    servers = iter([SlowShutdown(), RecordingMCP()])
    service = SessionService(
        root_config(),
        skill_root="skills",
        workspace_parent=tmp_path,
        mcp_factory=lambda: [cast(MCPServer, next(servers))],
    )
    try:
        first = await service.create_session()
        second = await service.create_session()
        closing = asyncio.create_task(service.close_session(first.session_id))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            with fail_after(3):
                assert (
                    await service.open_session(second.session_id)
                ).session_id == second.session_id
                await service.close_session(second.session_id, cancel_pending=True)
        finally:
            release.set()
            await closing
    finally:
        await service.close()


async def test_unreadable_workspace_does_not_leave_worker_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = RecordingMCP()
    service = SessionService(
        root_config(),
        skill_root="skills",
        workspace_parent=tmp_path,
        mcp_factory=lambda: [cast(MCPServer, server)],
    )

    def unavailable(catalog: SessionCatalog, identity: str) -> None:
        raise OSError("workspace unavailable")

    try:
        session = await service.create_session()
        with monkeypatch.context() as fault:
            fault.setattr(SessionCatalog, "load", unavailable)
            with pytest.raises(OSError, match="workspace unavailable"):
                await service.close_session(session.session_id, cancel_pending=True)
            assert server.closed
    finally:
        await service.close()


async def test_session_service_initializes_skill_owned_workspaces(tmp_path: Path) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    try:
        first = await service.create_session("live-slides")
        second = await service.create_session("live-slides")
        assert first.session_id != second.session_id
        assert first.skill == "live-slides"
        assert len(list(tmp_path.glob("*/STATUS.md"))) == 2
        assert first.session_id in await service.status_text(first.session_id)
        assert {str(skill["name"]) for skill in service.skills()} == {
            "live-slides",
        }
    finally:
        await service.close()


async def test_new_delegation_yields_after_active_work_and_replans(tmp_path: Path) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()
    try:
        descriptor = await service.create_session("live-slides")
        runtime = cast(Any, service)._sessions[descriptor.session_id]
        agent = runtime.example.initialize()
        model = ScriptedModel(
            [
                [
                    assistant_message(
                        json.dumps(
                            {
                                "plan_items": [
                                    item("first", kind="body").model_dump(mode="json"),
                                    item("stale", kind="body", depends_on=("first",)).model_dump(
                                        mode="json"
                                    ),
                                ]
                            }
                        )
                    )
                ],
                [
                    assistant_message(
                        json.dumps(
                            {
                                "supersede": ["stale"],
                                "plan_items": [
                                    item("updated", kind="body", depends_on=("first",)).model_dump(
                                        mode="json"
                                    )
                                ],
                            }
                        )
                    )
                ],
            ]
        )
        agent.model = model

        async def execute(context: TaskContext, emit: EventEmitter) -> str:
            if context.item.id == "first":
                entered.set()
                await release.wait()
            context.workspace.write_file(f"{context.item.id}.py", "result = 1\n")
            return "verified"

        async def delegate(
            goal: str, *, request_id: str | None = None, conversation_language: str | None = None
        ):
            async for event in agent.run_streamed(
                request=goal,
                _request_id=request_id,
                executor=CallbackExecutor(execute),
            ):
                yield event

        runtime.example.delegate = delegate
        first_id = await service.delegate(descriptor.session_id, "Initial work")
        await asyncio.wait_for(entered.wait(), 3)
        second_id = await service.delegate(descriptor.session_id, "Replace stale work")
        snapshot = await service.status(descriptor.session_id)
        assert snapshot.stop_requested
        assert snapshot.request_history[-1].state == "received"
        release.set()
        await asyncio.wait_for(service.wait_idle(descriptor.session_id), 5)
        snapshot = await service.status(descriptor.session_id)
        assert [plan.status for plan in snapshot.plan_items] == ["done", "superseded", "done"]
        assert [record.request_id for record in snapshot.request_history] == [first_id, second_id]
        assert [record.state for record in snapshot.request_history] == ["superseded", "completed"]
        assert snapshot.run_state == "completed"
        assert not (agent.workspace_root / "stale.py").exists()
        model.assert_complete()
    finally:
        release.set()
        await service.close()


async def test_generic_session_only_receives_explicit_service_tools(tmp_path: Path) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    try:
        descriptor = await service.create_session()
        runtime = cast(Any, service)._sessions[descriptor.session_id]
        names = {getattr(tool, "name", None) for tool in runtime.example.initialize().tools}
        assert names.isdisjoint({"weather", "remotion_render"})
    finally:
        await service.close()


async def test_quick_session_streams_without_persistent_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import interax_work.harness.service as service_module

    model = ScriptedModel([[assistant_message("Quick answer")]])
    closed = asyncio.Event()

    class Provider:
        def get_model(self, name: str) -> ScriptedModel:
            return model

        async def aclose(self) -> None:
            closed.set()

    def build_provider(config: InteraxConfig) -> tuple[Provider, str]:
        return Provider(), "unit"

    monkeypatch.setattr(service_module, "build_provider", build_provider)
    server = RecordingMCP()
    service = SessionService(
        root_config(),
        skill_root="skills",
        workspace_parent=tmp_path,
        mcp_factory=lambda: [cast(MCPServer, server)],
    )
    try:
        events = [
            event
            async for event in service.quick_session("Reply quickly", conversation_language="zh")
        ]
        assert "conversation_language: zh" in (model.calls[0].system_instructions or "")
        assert any(event["type"] == "text_delta" for event in events)
        assert events[-1] == {"type": "completed", "output": "Quick answer"}
        assert closed.is_set()
        assert server.closed and server.listed
        assert list(tmp_path.iterdir()) == []
        assert model.calls[0].conversation_id is None
        assert model.calls[0].previous_response_id is None
        assert model.calls[0].model_settings.reasoning is not None
        assert model.calls[0].model_settings.reasoning.effort == "none"
        assert {getattr(tool, "name", "") for tool in model.calls[0].tools} == {
            "read_file",
            "edit_file",
            "write_file",
            "delete_file",
            "web_search",
        }
        model.assert_complete()
    finally:
        await service.close()


async def test_quick_session_receives_deepseek_native_web_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import interax_work.harness.service as service_module

    model = ScriptedModel([[assistant_message("Current answer")]])

    class Provider:
        def get_model(self, name: str) -> ScriptedModel:
            return model

        async def aclose(self) -> None:
            return None

    def build_provider(config: InteraxConfig) -> tuple[Provider, str]:
        return Provider(), "unit"

    monkeypatch.setattr(service_module, "build_provider", build_provider)
    config = InteraxConfig(
        default_provider="deepseek",
        providers={
            "deepseek": ProviderConfig(
                api_key="secret",
                base_url="https://api.deepseek.com",
                api="chat_completions",
                model="deepseek-flash",
            )
        },
    )
    service = SessionService(config, skill_root="skills", workspace_parent=tmp_path)
    try:
        events = [event async for event in service.quick_session("Who changed recently?")]
        assert events[-1] == {"type": "completed", "output": "Current answer"}
        tool_names = {getattr(tool, "name", "") for tool in model.calls[0].tools}
        assert {"web_search", "web_fetch"} <= tool_names
        assert "`web_search`" in (model.calls[0].system_instructions or "")
        assert "people" in (model.calls[0].system_instructions or "")
    finally:
        await service.close()


async def test_quick_session_uses_application_composition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import interax_work.harness.service as service_module
    from interax_work import function_tool

    model = ScriptedModel([[assistant_message("Application answer")]])

    class Provider:
        def get_model(self, name: str) -> ScriptedModel:
            return model

        async def aclose(self) -> None:
            return None

    def build_provider(config: object) -> tuple[Provider, str]:
        return Provider(), "unit"

    monkeypatch.setattr(service_module, "build_provider", build_provider)

    @function_tool
    def application_clock() -> str:
        """Return the application-owned clock value."""
        return "12:00"

    application = AgentApplication(
        name="clock-app",
        quick_instructions="Answer as the clock application.",
        quick_tools=(application_clock,),
    )
    service = SessionService(
        root_config(),
        skill_root="skills",
        workspace_parent=tmp_path,
        applications=(application,),
    )
    try:
        events = [
            event
            async for event in service.quick_session("What time is it?", application="clock-app")
        ]
        assert events[-1] == {"type": "completed", "output": "Application answer"}
        assert "Answer as the clock application." in (model.calls[0].system_instructions or "")
        assert "application_clock" in {getattr(tool, "name", "") for tool in model.calls[0].tools}
        with pytest.raises(KeyError, match="does not exist"):
            await anext(service.quick_session("unknown", application="missing"))
    finally:
        await service.close()
