"""Independent Session service using skill-local workflows and the migrated Runner."""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from interax_work.session import CodingSession

from ..applications import AgentApplication, ApplicationRegistry, default_registry
from ..capabilities import RuntimeCapabilities, build_runtime_capabilities
from ..coding_prompts import LANGUAGE_INSTRUCTIONS
from ..config import InteraxConfig, build_provider, build_web_runtime
from ..mcp.server import MCPServer
from ..models.openai_chatcompletions import OpenAIChatCompletionsModel
from ..plans import StatusDocument, StatusError, project_path
from ..skill_runtime import SessionExample
from ..skills import skill_catalog
from ..status import delivery_snapshot, file_lock, render_status
from ..status_view import StatusSnapshot
from ..streaming import _upstream_event
from ..task_agents import QuickAgent
from ..tool import Tool
from ..tools_extra import external_tools
from ..workspace import coding_tools
from .catalog import SessionCatalog, SessionDescriptor
from .quick import QuickContext

MCPFactory = Callable[[], Sequence[MCPServer]]
logger = logging.getLogger(__name__)


@dataclass
class _Command:
    goal: str = ""
    conversation_language: str | None = None
    request_id: str | None = None
    restore: tuple[int, str, int] | None = None
    restore_content: tuple[str, int] | None = None
    result: asyncio.Future[int] | None = None


@dataclass
class _SessionRuntime:
    example: SessionExample
    skill_name: str | None = None
    capabilities: RuntimeCapabilities | None = None
    queue: asyncio.Queue[_Command | None] = field(default_factory=asyncio.Queue)
    worker: asyncio.Task[None] | None = None
    ready: asyncio.Future[None] | None = None
    submission_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active: bool = False
    closed: bool = False

    async def drive(self) -> None:
        agent = self.example.initialize()
        ownership = AsyncExitStack()
        owned = False
        try:
            ownership.enter_context(
                file_lock(agent.workspace_root / ".interax/service.lock", blocking=False)
            )
            owned = True
            async with AsyncExitStack() as stack:
                document = await asyncio.to_thread(agent.read_status)
                if any(
                    record.state in {"received", "planning", "processing"}
                    for record in document.request_history
                ) or any(item.status == "processing" for item in document.plan_items):
                    await asyncio.to_thread(agent._session.recover_interrupted)
                for server in agent.mcp_servers:
                    await stack.enter_async_context(server)
                if self.ready is not None:
                    self.ready.set_result(None)
                while True:
                    command = await self.queue.get()
                    if command is None:
                        return
                    self.active = True
                    try:
                        if command.restore is not None:
                            revision = await self.example.restore_item(*command.restore)
                            if command.result is not None and not command.result.done():
                                command.result.set_result(revision)
                        elif command.restore_content is not None:
                            revision = await agent.restore_content_item(*command.restore_content)
                            if command.result is not None and not command.result.done():
                                command.result.set_result(revision)
                        else:
                            async for _ in self.example.delegate(
                                command.goal,
                                request_id=command.request_id,
                                conversation_language=command.conversation_language,
                            ):
                                pass
                    except BaseException as error:
                        if command.result is not None and not command.result.done():
                            command.result.set_exception(error)
                        if isinstance(error, asyncio.CancelledError):
                            raise
                        logger.exception("Session command failed")
                        if command.request_id is not None:
                            request_id = command.request_id
                            error_code = type(error).__name__
                            await asyncio.to_thread(agent._finish_request, request_id, "failed")
                            await asyncio.to_thread(
                                agent._session.store.update,
                                lambda document, request_id=request_id, error_code=error_code: {
                                    "errors": (
                                        *document.errors,
                                        StatusError(
                                            phase="delegation",
                                            error_code=error_code,
                                            message="Delegation failed; inspect server diagnostics",
                                            request_id=request_id,
                                        ),
                                    ),
                                },
                            )
                    finally:
                        self.active = False
                        self.queue.task_done()
        except BaseException as error:
            if self.ready is not None and not self.ready.done():
                self.ready.set_exception(error)
            raise
        finally:
            self.closed = True
            while not self.queue.empty():
                command = self.queue.get_nowait()
                if command is not None and command.result is not None and not command.result.done():
                    command.result.set_exception(RuntimeError("Session is closed"))
                self.queue.task_done()
            try:
                if owned:
                    document = await asyncio.to_thread(agent.read_status)
                    if any(
                        record.state in {"received", "planning", "processing"}
                        for record in document.request_history
                    ):
                        await asyncio.to_thread(agent._session.recover_interrupted)
            finally:
                try:
                    await self.example.close()
                finally:
                    try:
                        if self.capabilities is not None:
                            await self.capabilities.close()
                    finally:
                        await ownership.aclose()


class SessionService:
    """Own Session commands, capability lifetimes and independent single-turn calls."""

    def __init__(
        self,
        config: InteraxConfig,
        *,
        skill_root: str | Path,
        workspace_parent: str | Path,
        tools: Sequence[Tool] | None = None,
        mcp_factory: MCPFactory = tuple,
        applications: Sequence[AgentApplication] = (),
        application_registry: ApplicationRegistry | None = None,
    ) -> None:
        self.config = config
        self.skill_root = Path(skill_root).resolve()
        self.workspace_parent = Path(workspace_parent).resolve()
        self.tools = tuple(tools or ())
        self.mcp_factory = mcp_factory
        self.applications = application_registry or default_registry(self.skill_root)
        for application in applications:
            self.applications.register(application)
        self._sessions: dict[str, _SessionRuntime] = {}
        self._catalog = SessionCatalog(self.workspace_parent)
        self._opening: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._closed = False

    def skills(self) -> list[dict[str, object]]:
        return skill_catalog(self.skill_root)

    def applications_catalog(self) -> list[dict[str, Any]]:
        return self.applications.catalog()

    def _runtime(self, session_id: str) -> _SessionRuntime:
        if self._closed:
            raise RuntimeError("Session service is closed")
        runtime = self._sessions[session_id]
        if runtime.closed:
            raise RuntimeError("Session is closed")
        return runtime

    async def create_session(
        self,
        skill: str | None = None,
        *,
        agent_type: str = "streaming",
        application: str | None = None,
    ) -> SessionDescriptor:
        return await self._start_session(skill, agent_type=agent_type, application=application)

    async def _start_session(
        self,
        skill: str | None,
        *,
        agent_type: str,
        application: str | None = None,
        workspace: Path | None = None,
    ) -> SessionDescriptor:
        if self._closed:
            raise RuntimeError("Session service is closed")
        if agent_type not in {"streaming", "coding"}:
            raise ValueError("Session root type must be streaming or coding")
        for identity, label in ((skill, "Skill"), (application, "Application")):
            if (
                identity is not None
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", identity) is None
            ):
                raise ValueError(
                    f"{label} names require letters, numbers, dots, hyphens or underscores"
                )
        selected_application = self.applications.get(application or skill or "default")
        if skill is not None and selected_application.skill not in {None, skill}:
            raise ValueError("Application and Skill selections conflict")
        example = selected_application.create_example(
            self.config,
            skill_root=self.skill_root,
            workspace_parent=self.workspace_parent,
            agent_type=agent_type,
        )
        capabilities: RuntimeCapabilities | None = None
        runtime: _SessionRuntime | None = None
        try:
            example.workspace_root = workspace
            agent = await asyncio.to_thread(example.initialize)
            selected_application.configure_agent(agent)
            capability_config = selected_application.capabilities or self.config.capabilities
            capabilities = build_runtime_capabilities(
                capability_config,
                workspace_root=agent.workspace_root,
                chat_completions=isinstance(agent.model, OpenAIChatCompletionsModel),
            )
            if capabilities.tools:
                existing_tools = {getattr(tool, "name", None) for tool in agent.tools}
                agent.tools = [
                    *agent.tools,
                    *(
                        tool
                        for tool in capabilities.tools
                        if getattr(tool, "name", None) not in existing_tools
                    ),
                ]
            if capabilities.mcp_servers:
                agent.mcp_servers = [*agent.mcp_servers, *capabilities.mcp_servers]
            if capability_config.summaries():
                from ..plans import ConfigRecord

                agent._session.set_configuration(
                    [
                        ConfigRecord(
                            id=entry["id"],
                            item_id=f"config:{entry['id']}",
                            title=str(entry["title"]),
                            abstract=str(entry["abstract"]),
                            value=dict(entry["value"]),
                        )
                        for entry in capability_config.summaries()
                    ]
                )
            selected_skill = agent._load_skill()
            allowed_tools = (
                set(selected_skill.tools.public_tools) | set(selected_skill.tools.private_tools)
                if selected_skill
                else {getattr(tool, "name", None) for tool in self.tools}
            )
            agent.tools = [
                *agent.tools,
                *(
                    tool
                    for tool in self.tools
                    if getattr(tool, "name", None) in allowed_tools
                    and getattr(tool, "name", None)
                    not in {getattr(existing, "name", None) for existing in agent.tools}
                ),
            ]
            agent.mcp_servers = [*agent.mcp_servers, *self.mcp_factory()]
            runtime = _SessionRuntime(example, skill_name=skill, capabilities=capabilities)
            runtime.ready = asyncio.get_running_loop().create_future()
            runtime.worker = asyncio.create_task(runtime.drive())
            await runtime.ready
            document = await asyncio.to_thread(agent.read_status)
            if self._closed:
                raise RuntimeError("Session service is closed")
        except BaseException:
            if runtime is not None and runtime.worker is not None:
                runtime.worker.cancel()
                await asyncio.gather(runtime.worker, return_exceptions=True)
            await example.close()
            if capabilities is not None:
                await capabilities.close()
            raise
        session_id = document.session_id
        self._sessions[session_id] = runtime
        self._catalog.paths[session_id] = agent.workspace_root
        return SessionDescriptor.from_document(document)

    async def sessions(self) -> list[SessionDescriptor]:
        return await asyncio.to_thread(self._catalog.discover)

    async def open_session(self, session_id: str) -> SessionDescriptor:
        async with self._opening.setdefault(session_id, asyncio.Lock()):
            if self._closed:
                raise RuntimeError("Session service is closed")
            if session_id in self._sessions:
                runtime = self._sessions[session_id]
                if not runtime.closed:
                    return await asyncio.to_thread(self.session, session_id)
                if runtime.worker is not None:
                    await asyncio.gather(runtime.worker, return_exceptions=True)
                del self._sessions[session_id]
            path, saved = await asyncio.to_thread(self._catalog.load, session_id)
            return await self._start_session(
                saved.skill.name if saved.skill else None,
                agent_type=saved.agent_type,
                application=saved.application_name,
                workspace=path,
            )

    def session(self, session_id: str) -> SessionDescriptor:
        _, document = self._catalog.load(session_id)
        return SessionDescriptor.from_document(document)

    async def delegate(
        self, session_id: str, goal: str, *, conversation_language: str | None = None
    ) -> str:
        if not goal.strip() or len(goal) > 20_000:
            raise ValueError("Delegation requires 1 to 20000 characters")
        await self.open_session(session_id)
        runtime = self._runtime(session_id)
        async with runtime.submission_lock:
            if runtime.closed or self._closed:
                raise RuntimeError("Session is closed")
            agent = runtime.example.initialize()
            request_id = await asyncio.to_thread(
                agent.receive_delegation, goal, conversation_language=conversation_language
            )
            runtime.queue.put_nowait(
                _Command(
                    goal=goal.strip(),
                    request_id=request_id,
                    conversation_language=conversation_language,
                )
            )
            return request_id

    async def restore_item(self, session_id: str, page_id: int, item_id: str, revision: int) -> int:
        await self.open_session(session_id)
        runtime = self._runtime(session_id)
        async with runtime.submission_lock:
            if runtime.closed or self._closed:
                raise RuntimeError("Session is closed")
            agent = runtime.example.initialize()
            if runtime.active:
                await asyncio.to_thread(
                    agent._session.store.update, lambda _: {"stop_requested": True}
                )
            result: asyncio.Future[int] = asyncio.get_running_loop().create_future()
            runtime.queue.put_nowait(_Command(restore=(page_id, item_id, revision), result=result))
        return await asyncio.shield(result)

    async def restore_content_item(self, session_id: str, item_id: str, revision: int) -> int:
        await self.open_session(session_id)
        runtime = self._runtime(session_id)
        async with runtime.submission_lock:
            if runtime.closed or self._closed:
                raise RuntimeError("Session is closed")
            agent = runtime.example.initialize()
            if runtime.active:
                await asyncio.to_thread(
                    agent._session.store.update, lambda _: {"stop_requested": True}
                )
            result: asyncio.Future[int] = asyncio.get_running_loop().create_future()
            runtime.queue.put_nowait(_Command(restore_content=(item_id, revision), result=result))
        return await asyncio.shield(result)

    async def status_text(self, session_id: str) -> str:
        root, document = await asyncio.to_thread(self._catalog.load, session_id)
        path = root / "STATUS.md"
        if path.exists():
            return await asyncio.to_thread(path.read_text, encoding="utf-8")
        return render_status(document, root=root)

    async def status_source(self, session_id: str) -> tuple[Path, StatusDocument]:
        """Load a consistent persisted document and its workspace for artifact consumers."""
        return await asyncio.to_thread(self._catalog.load, session_id)

    async def delivery_snapshot(self, session_id: str) -> StatusSnapshot:
        """Return deliverable state with registered content resolved by Work."""
        root, document = await asyncio.to_thread(self._catalog.load, session_id)
        return await asyncio.to_thread(delivery_snapshot, document, root)

    async def status(self, session_id: str) -> StatusDocument:
        _, document = await asyncio.to_thread(self._catalog.load, session_id)
        return document

    async def render_file(self, session_id: str, relative: str) -> Path:
        root, snapshot = await asyncio.to_thread(self._catalog.load, session_id)
        relative = project_path(relative)
        board = snapshot.renderboard
        registered = {page.html_path for page in board.pages if page.status == "active"}
        registered.update(revision.html_path for item in board.items for revision in item.revisions)
        registered.update(
            entry.path
            for entry in snapshot.project_tree
            if entry.kind == "file" and entry.path.startswith("renderboard/assets/")
        )
        if snapshot.skill is not None:
            registered.update(template.path for template in snapshot.skill.page_templates)
        path = root / relative
        if (
            relative not in registered
            or not path.is_file()
            or not path.resolve().is_relative_to(root)
        ):
            raise FileNotFoundError(relative)
        current = path
        while current != root:
            if current.is_symlink():
                raise FileNotFoundError(relative)
            current = current.parent
        return path

    async def quick_session(
        self, goal: str, *, application: str | None = None, conversation_language: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Session service is closed")
        if not goal.strip() or len(goal) > 20_000:
            raise ValueError("Quick request requires 1 to 20000 characters")
        selected_application = self.applications.get(application or "default")
        provider, model_name = build_provider(self.config)
        model = provider.get_model(model_name)
        web_runtime = build_web_runtime(
            self.config.default_provider, self.config.providers[self.config.default_provider]
        )
        chat_completions = isinstance(model, OpenAIChatCompletionsModel)
        if web_runtime is None and not chat_completions:
            web_tools = external_tools({"web_search"}, chat_completions=False)
        else:
            web_tools = []
        temporary = tempfile.TemporaryDirectory(prefix="interax-quick-")
        context = QuickContext(Path(temporary.name))
        capabilities: RuntimeCapabilities | None = None
        try:
            async with AsyncExitStack() as stack:
                declared_capabilities = (
                    selected_application.capabilities or self.config.capabilities
                )
                capabilities = build_runtime_capabilities(
                    declared_capabilities,
                    workspace_root=context.root,
                    chat_completions=isinstance(model, OpenAIChatCompletionsModel),
                )
                servers = [*capabilities.mcp_servers, *self.mcp_factory()]
                for server in servers:
                    await stack.enter_async_context(server)
                tools = [
                    *coding_tools(),
                    *web_tools,
                    *self.tools,
                    *capabilities.tools,
                    *selected_application.quick_tools,
                ]
                instructions = selected_application.quick_instructions or (
                    "Answer this single request efficiently. Use the available host tools "
                    "and MCP capabilities when needed. Support concise results with tool "
                    "evidence."
                )
                if conversation_language:
                    instructions += (
                        f"\nconversation_language: {conversation_language}\n"
                        + LANGUAGE_INSTRUCTIONS
                    )
                agent = QuickAgent(
                    name="quick_session",
                    instructions=instructions,
                    model=model,
                    tools=list({getattr(tool, "name", ""): tool for tool in tools}.values()),
                    mcp_servers=servers,
                    web_runtime=web_runtime,
                )
                events = agent.stream(goal.strip(), context=context)
                try:
                    async for event in events:
                        if event.upstream_event is not None:
                            event_type, data = _upstream_event(event.upstream_event)
                            yield {"type": event_type, "data": data}
                        elif event.type == "result":
                            yield {"type": "completed", "output": str(event.value)}
                finally:
                    await events.aclose()
        finally:
            await context.close()
            temporary.cleanup()
            if capabilities is not None:
                await capabilities.close()
            await provider.aclose()

    async def wait_idle(self, session_id: str) -> None:
        await self._runtime(session_id).queue.join()

    async def close_session(self, session_id: str, *, cancel_pending: bool = False) -> None:
        """Stop commands and optionally require explicit retry before resuming unfinished work."""
        async with self._opening.setdefault(session_id, asyncio.Lock()):
            runtime = self._sessions.get(session_id)
            if runtime is not None:
                async with runtime.submission_lock:
                    runtime.closed = True
                    if runtime.worker is not None:
                        runtime.worker.cancel()
                        await asyncio.gather(runtime.worker, return_exceptions=True)
                    del self._sessions[session_id]
            # A failed workspace read must never leave its worker running.
            workspace = await asyncio.to_thread(self._catalog.workspace, session_id)
            if cancel_pending:
                # Persist the retry requirement before another command can reopen the workspace.
                def cancel_work() -> None:
                    with file_lock(workspace / ".interax/service.lock", blocking=False):
                        CodingSession(workspace).recover_interrupted(cancel_pending=True)

                await asyncio.to_thread(cancel_work)

    async def close(self) -> None:
        self._closed = True
        await asyncio.gather(*(self.close_session(identity) for identity in tuple(self._sessions)))
