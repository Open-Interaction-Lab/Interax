from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest

from interax_work import RenderboardOperation, TaskContext
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.skill_runtime import SessionExample
from interax_work.status import SessionBusyError
from interax_work.streaming import EventEmitter, SessionAgent
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import CallbackExecutor, internal_renderboard, internal_session, item
from .test_skill_runtime import root_config


def service(root: Path) -> SessionService:
    return SessionService(root_config(), skill_root="skills", workspace_parent=root)


async def test_history_status_reads_preserve_the_published_component_revision(
    tmp_path: Path,
) -> None:
    first = service(tmp_path)
    try:
        descriptor = await first.create_session()
        agent = cast(
            SessionAgent, cast(Any, first)._sessions[descriptor.session_id].example.initialize()
        )
        original = await first.status_text(descriptor.session_id)
        internal_session(agent).store.update(lambda _: {"progress": "Private model delta"})
        assert await first.status_text(descriptor.session_id) == original
        await first.close_session(descriptor.session_id)
        await first.open_session(descriptor.session_id)
        assert await first.status_text(descriptor.session_id) == original
    finally:
        await first.close()


@pytest.mark.parametrize("agent_type", ["streaming", "coding"])
async def test_restart_preserves_pages_revisions_and_passive_history(
    tmp_path: Path, agent_type: str
) -> None:
    first = service(tmp_path)
    descriptor = await first.create_session("live-slides", agent_type=agent_type)
    identity = descriptor.session_id
    agent = cast(Any, first)._sessions[identity].example.initialize()
    board = internal_renderboard(agent)
    board.apply(RenderboardOperation(action="create_page", pageid=1, title="Second page"))
    board.apply(
        RenderboardOperation(
            action="create_item", pageid=1, item_id="title", content="<h1>Original</h1>"
        )
    )
    board.apply(
        RenderboardOperation(
            action="update_item", pageid=1, item_id="title", content="<h1>Edited</h1>"
        )
    )
    board.apply(RenderboardOperation(action="hide_item", pageid=1, item_id="title"))
    before = agent.read_status()
    files = {
        entry.html_path: (agent.workspace_root / entry.html_path).read_bytes()
        for entry in before.renderboard.pages
    }
    await first.close()
    second = service(tmp_path)
    try:
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=create_app(second)), base_url="http://harness"
        )
        async with client:
            entries = (await client.get("/v1/sessions")).json()["sessions"]
            assert entries[0]["sessionId"] == identity
            assert entries[0]["createdAt"] == before.created_at
            assert entries[0]["agentType"] == agent_type
            assert (await client.get(entries[0]["statusUrl"])).status_code == 200
            for path, content in files.items():
                assert (
                    await client.get(f"/v1/sessions/{identity}/files/{path}")
                ).content == content
            assert not cast(Any, second)._sessions
            opened = await asyncio.gather(
                *(client.post(f"/v1/sessions/{identity}/open") for _ in range(3))
            )
            assert all(response.status_code == 200 for response in opened)
            assert len(cast(Any, second)._sessions) == 1
            assert (await second.status(identity)).model_dump() == before.model_dump()
            restored = await second.restore_item(identity, 1, "title", 0)
            assert restored == 2
            current = await second.status(identity)
            title = next(entry for entry in current.renderboard.items if entry.item_id == "title")
            assert title.hidden and title.active_revision == restored
            assert len(current.renderboard.pages) == 2
            assert len(list(tmp_path.glob("interax-agent-*"))) == 1
            assert (
                await client.get(f"/v1/sessions/{identity}/files/.interax/state.json")
            ).status_code == 404
    finally:
        await second.close()


async def test_delegation_reopens_original_text_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = service(tmp_path)
    descriptor = await first.create_session(agent_type="coding")
    identity = descriptor.session_id
    agent = cast(Any, first)._sessions[identity].example.initialize()
    root = agent.workspace_root
    previous = agent.receive_delegation("Remember the saved file")
    agent._begin_request("Remember the saved file", previous)
    agent._finish_request(previous)
    (root / "saved.txt").write_text("original output")
    await first.close()
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps({"plan_items": [item("continued").model_dump(mode="json")]})
                )
            ]
        ]
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        assert (context.session.root / "saved.txt").read_text() == "original output"
        context.workspace.write_file("continued.py", "result = 2\n")
        return "continued output"

    async def delegate(
        example: SessionExample,
        goal: str,
        *,
        request_id: str | None = None,
        conversation_language: str | None = None,
    ):
        restored = example.initialize()
        restored.model = model
        async for event in restored.run_streamed(
            request=goal, _request_id=request_id, executor=CallbackExecutor(execute)
        ):
            yield event

    monkeypatch.setattr(SessionExample, "delegate", delegate)
    second = service(tmp_path)
    try:
        request = await second.delegate(identity, "Continue using my saved file")
        await asyncio.wait_for(second.wait_idle(identity), 5)
        document = await second.status(identity)
        assert document.request_history[0].request_id == previous
        assert document.request_history[-1].request_id == request
        assert document.request_history[-1].state == "completed"
        assert document.agent_type == "coding" and not document.renderboard.enabled
        assert (root / "continued.py").read_text() == "result = 2\n"
        assert "Remember the saved file" in str(model.calls[0].input)
        model.assert_complete()
    finally:
        await second.close()


@pytest.mark.parametrize("abrupt", [False, True])
async def test_reopen_cancels_interrupted_requests_and_retains_inspection_requirement(
    tmp_path: Path,
    abrupt: bool,
) -> None:
    first = service(tmp_path)
    descriptor = await first.create_session()
    identity = descriptor.session_id
    agent = cast(Any, first)._sessions[identity].example.initialize()
    if abrupt:
        await first.close()
    request = agent.receive_delegation("Interrupted goal")
    agent._begin_request("Interrupted goal", request)
    agent._session._add_plan([item("interrupted")])
    agent._session.start_item("interrupted")
    queued = agent.receive_delegation("Queued goal")
    if not abrupt:
        await first.close()
    second = service(tmp_path)
    try:
        await second.open_session(identity)
        document = await second.status(identity)
        assert [entry.request_id for entry in document.request_history] == [request, queued]
        assert [entry.state for entry in document.request_history] == ["cancelled", "cancelled"]
        assert document.plan_items[0].status == "pending"
        assert document.plan_items[0].requires_retry
        assert document.active_request_id is None and not document.stop_requested
        assert document.process_state == "idle"
    finally:
        await second.close()


async def test_active_session_ownership_preserves_inflight_state(tmp_path: Path) -> None:
    first, second = service(tmp_path), service(tmp_path)
    try:
        descriptor = await first.create_session()
        agent = cast(Any, first)._sessions[descriptor.session_id].example.initialize()
        request = agent.receive_delegation("Active request")
        agent._begin_request("Active request", request)
        before = await first.status(descriptor.session_id)
        published = await first.status_text(descriptor.session_id)
        with pytest.raises(SessionBusyError):
            await second.open_session(descriptor.session_id)
        assert (await first.status(descriptor.session_id)).model_dump() == before.model_dump()
        assert await first.status_text(descriptor.session_id) == published
    finally:
        await second.close()
        await first.close()


async def test_passive_history_reads_work_with_skill_unavailable(tmp_path: Path) -> None:
    first = service(tmp_path / "work")
    descriptor = await first.create_session("live-slides")
    agent = cast(Any, first)._sessions[descriptor.session_id].example.initialize()
    internal_renderboard(agent)
    before = await first.status_text(descriptor.session_id)
    await first.close()
    second = SessionService(
        root_config(), skill_root=tmp_path / "missing-skills", workspace_parent=tmp_path / "work"
    )
    try:
        assert (await second.sessions())[0].session_id == descriptor.session_id
        assert await second.status_text(descriptor.session_id) == before
        path = await second.render_file(descriptor.session_id, "renderboard/pages/page-0.html")
        assert path.is_file()
        assert not cast(Any, second)._sessions
    finally:
        await second.close()


async def test_catalog_handles_corruption_symlinks_and_duplicate_identities(tmp_path: Path) -> None:
    first = service(tmp_path / "work")
    descriptor = await first.create_session()
    root = cast(Any, first)._sessions[descriptor.session_id].example.initialize().workspace_root
    await first.close()
    (tmp_path / "work" / "linked").symlink_to(root, target_is_directory=True)
    damaged = tmp_path / "work" / "damaged"
    damaged.mkdir()
    (damaged / "STATUS.md").write_text("broken")
    second = service(tmp_path / "work")
    try:
        assert [entry.session_id for entry in await second.sessions()] == [descriptor.session_id]
        with pytest.raises(KeyError):
            await second.open_session("../outside")
        shutil.copytree(root, tmp_path / "work" / "duplicate")
        assert await second.sessions() == []
        with pytest.raises(KeyError):
            await second.open_session(descriptor.session_id)
    finally:
        await second.close()
