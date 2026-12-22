from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import httpx2
import pytest
from openai import APIConnectionError
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import ValidationError

from interax_work import RenderboardOperation, StreamingAgent, TaskContext, function_tool
from interax_work.edits import TextPatch
from interax_work.items import TResponseStreamEvent
from interax_work.streaming import (  # pyright: ignore[reportPrivateUsage]
    EventEmitter,
    _generated_item_html,  # pyright: ignore[reportPrivateUsage]
)
from interax_work.testing import ModelStep, ScriptedModel, assistant_message, function_call
from interax_work.testing.model import ModelCall

from .helpers import CallbackExecutor, add_plan, internal_renderboard, internal_session, item


@pytest.mark.parametrize("include_page", [False, True])
async def test_planner_supports_implicit_pages_and_explicit_page_prerequisites(
    tmp_path: Path, include_page: bool
) -> None:
    page = item(
        "page",
        files=(),
        renderboard_operation=RenderboardOperation(action="create_page", pageid=1),
    )
    content = item(
        "content",
        files=(),
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=1, item_id="earth", content="<h1>Earth</h1>"
        ),
    )
    invalid = [page, content] if include_page else [content]
    corrected = [page, content.model_copy(update={"depends_on": ("page",)})]
    model = ScriptedModel(
        [
            [assistant_message(json.dumps({"plan_items": [entry.model_dump() for entry in batch]}))]
            for batch in ((invalid, corrected) if include_page else (invalid,))
        ]
    )
    agent = StreamingAgent(
        name="slides", model=model, workspace_parent=tmp_path, renderboard_mode="multi"
    )
    status = await agent.plan("Create an Earth slide on a new page")
    if include_page:
        assert len(model.calls) == 2
        assert "references unavailable Page 1" in str(model.calls[1].input)
        assert [entry.id for entry in status.plan_items] == ["page", "content"]
        assert status.plan_items[1].depends_on == ("page",)
    else:
        assert len(model.calls) == 1
        assert [entry.id for entry in status.plan_items] == ["content"]
        await agent.run()
        assert agent.read_status().renderboard.pages[1].pageid == 1
    model.assert_complete()


def test_generated_content_validates_before_operations() -> None:
    with pytest.raises(ValidationError, match="Content generation targets"):
        item(
            "invalid",
            files=(),
            generate_content=True,
            renderboard_operation=RenderboardOperation(action="create_page", pageid=1),
        )


def test_generated_content_enforces_skill_source_limit() -> None:
    planned = item(
        "visual",
        files=(),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="visual", content="<p>Preparing</p>"
        ),
    )
    assert _generated_item_html("<p>ok</p>", planned, "", max_chars=20) == "<p>ok</p>"
    with pytest.raises(ValueError, match="Skill limit is 20"):
        _generated_item_html("<p>too long for the configured limit</p>", planned, "", max_chars=20)


def test_generated_content_enforces_skill_source_tokens() -> None:
    planned = item(
        "visual",
        files=(),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="visual", content="<p>Preparing</p>"
        ),
    )
    assert _generated_item_html(
        '<p data-topic="score:update">ok</p>',
        planned,
        "",
        required_tokens=("score:update",),
        forbidden_tokens=("game-score",),
    )
    with pytest.raises(ValueError, match="missing required Skill source tokens: score:update"):
        _generated_item_html(
            '<p data-topic="game-score">ok</p>',
            planned,
            "",
            required_tokens=("score:update",),
        )
    with pytest.raises(ValueError, match="forbidden Skill source tokens: game-score"):
        _generated_item_html(
            '<p data-topic="score:update game-score">ok</p>',
            planned,
            "",
            forbidden_tokens=("game-score",),
        )


@pytest.mark.parametrize("action", ["create_item", "update_item"])
@pytest.mark.parametrize("explicit", [False, True])
async def test_planned_content_defaults_to_worker_generation(
    tmp_path: Path, action: Literal["create_item", "update_item"], explicit: bool
) -> None:
    planned = item(
        "visual",
        files=(),
        renderboard_operation=RenderboardOperation(
            action=action, pageid=0, item_id="visual", content="<p>Preparing content</p>"
        ),
    ).model_dump(mode="json")
    if not explicit:
        planned.pop("generate_content")
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": planned}))]]
    )
    agent = StreamingAgent(name="default-generation", model=model, workspace_parent=tmp_path)
    if action == "update_item":
        internal_renderboard(agent).apply(
            RenderboardOperation(
                action="create_item", pageid=0, item_id="visual", content="<p>Current content</p>"
            )
        )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        current = context.session.snapshot().renderboard.items[0]
        published = (context.session.root / current.html_path).read_text()
        if action == "update_item":
            assert published == "<p>Current content</p>"
        elif explicit:
            assert published == "<p>Preparing content</p>"
        else:
            assert published.startswith('<div class="interax-preparing">')
            assert "Implement visual" in published
        return (
            '{"edits":[{"old":"Current content","new":"Final content"}]}'
            if action == "update_item"
            else "<p>Final content</p>"
        )

    result = await agent.run(request="修改或创建内容", executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert result.status.plan_items[0].generate_content == (not explicit)
    entry = result.status.renderboard.items[0]
    assert (agent.workspace_root / entry.html_path).read_text() == (
        "<p>Preparing content</p>" if explicit else "<p>Final content</p>"
    )
    model.assert_complete()


@pytest.mark.parametrize(
    "output",
    [
        "<button>Add</button>",
        "```html\n<button>Add</button>\n```",
        "Here is the result:\n```html\n<button>Add</button>\n```\nExplanation follows.",
    ],
)
async def test_generated_item_publishes_early_content_and_progress(
    tmp_path: Path, output: str
) -> None:
    agent = StreamingAgent(name="visual", workspace_parent=tmp_path, progress_flush_interval=0.001)
    session = internal_session(agent)
    add_plan(
        session,
        [
            item(
                "visual",
                files=(),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=0,
                    item_id="visual",
                    content="<p>Preparing counter</p>",
                ),
            )
        ],
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        board = context.session.snapshot().renderboard
        assert "Preparing" in (context.session.root / board.items[0].html_path).read_text()
        await emit("text_delta", {"text": "Building counter"}, None)
        entered.set()
        await release.wait()
        return output

    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert agent.read_status().progress == "Building counter"
        assert agent.read_status().process_state == "processing"
    finally:
        release.set()
    result = await asyncio.wait_for(task, 5)
    assert result.completed
    entry = result.status.renderboard.items[0]
    assert len(entry.revisions) == 2
    assert (agent.workspace_root / entry.html_path).read_text() == "<button>Add</button>"


async def test_generated_edit_receives_existing_html_and_minimal_tools(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps({"edits": [{"old": "Preserved source", "new": "Changed content"}]})
                )
            ]
        ]
    )
    agent = StreamingAgent(name="edit", model=model, workspace_parent=tmp_path)
    internal_renderboard(agent).apply(
        RenderboardOperation(
            action="create_item", pageid=0, item_id="existing", content="<p>Preserved source</p>"
        )
    )
    add_plan(
        internal_session(agent),
        [
            item(
                "edit",
                files=(),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="update_item", pageid=0, item_id="existing", content="<p>Placeholder</p>"
                ),
            )
        ],
    )
    result = await agent.run()
    assert result.completed
    assert "Preserved source" in str(model.calls[0].input)
    assert "Placeholder" not in str(model.calls[0].input)
    assert model.calls[0].tools == []
    assert model.calls[0].model_settings.tool_choice == "none"
    assert '"edits"' in (model.calls[0].system_instructions or "")
    assert (agent.workspace_root / result.status.renderboard.items[0].html_path).read_text() == (
        "<p>Changed content</p>"
    )
    assert len(result.status.renderboard.items[0].revisions) == 2


async def test_generated_update_accepts_a_complete_replacement_fragment(
    tmp_path: Path,
) -> None:
    replacement = "<section><button>Replacement</button></section>"
    model = ScriptedModel([[assistant_message(replacement)]])
    agent = StreamingAgent(name="replace-edit", model=model, workspace_parent=tmp_path)
    prepare_existing_edit(agent)
    result = await agent.run()
    assert result.completed
    current = result.status.renderboard.items[0]
    assert current.active_revision == 1
    assert (agent.workspace_root / current.html_path).read_text() == replacement


async def test_stale_patch_retry_can_return_complete_replacement_html(
    tmp_path: Path,
) -> None:
    replacement = "<section><h2>Recovered replacement</h2></section>"
    model = ScriptedModel(
        [
            [assistant_message('{"edits":[{"old":"missing span","new":"Updated"}]}')],
            [assistant_message(replacement)],
        ]
    )
    agent = StreamingAgent(name="replace-retry", model=model, workspace_parent=tmp_path)
    prepare_existing_edit(agent)
    result = await agent.run()
    assert result.completed
    assert "complete replacement HTML" in str(model.calls[1].input)
    current = result.status.renderboard.items[0]
    assert (agent.workspace_root / current.html_path).read_text() == replacement


def prepare_existing_edit(agent: StreamingAgent, **changes: object) -> None:
    internal_renderboard(agent).apply(
        RenderboardOperation(
            action="create_item", pageid=0, item_id="existing", content="<p>Current source</p>"
        )
    )
    add_plan(
        internal_session(agent),
        [
            item(
                "edit",
                files=(),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="update_item", pageid=0, item_id="existing", content=""
                ),
                **changes,
            )
        ],
    )


def _silent_disconnect() -> APIConnectionError:
    request = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    return APIConnectionError(request=request)


async def _disconnect_without_output(
    _call: ModelCall,
) -> AsyncIterator[TResponseStreamEvent]:
    raise _silent_disconnect()
    yield


async def _disconnect_after_visible_text(
    _call: ModelCall,
) -> AsyncIterator[TResponseStreamEvent]:
    yield ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id="partial",
        output_index=0,
        content_index=0,
        delta="partial output",
        logprobs=[],
        sequence_number=0,
    )
    raise _silent_disconnect()


async def test_generated_empty_patch_completes_and_preserves_item_revision(tmp_path: Path) -> None:
    model = ScriptedModel([[assistant_message('{"edits":[]}')]])
    agent = StreamingAgent(name="already-satisfied", model=model, workspace_parent=tmp_path)
    prepare_existing_edit(agent)
    page = agent.read_status().renderboard.pages[0]
    result = await agent.run()
    assert result.completed
    assert result.status.plan_items[0].status == "done"
    current = result.status.renderboard.items[0]
    assert current.active_revision == 0
    assert len(current.revisions) == 1
    assert result.status.renderboard.pages[0].state_version == page.state_version
    assert (agent.workspace_root / current.html_path).read_text() == "<p>Current source</p>"
    assert len(model.calls) == 1
    with pytest.raises(ValidationError):
        TextPatch.model_validate_json('{"edits":[]}')


@pytest.mark.parametrize(
    "invalid",
    [
        '{"edits":',
        '{"edits":[{"old":"earlier placeholder","new":"Updated"}]}',
        '{"edits":[{"old":"p","new":"section"}]}',
    ],
)
async def test_generated_patch_validation_feedback_repairs_before_commit(
    tmp_path: Path, invalid: str
) -> None:
    fixed = '{"edits":[{"old":"Current source","new":"Updated"}]}'
    model = ScriptedModel([[assistant_message(invalid)], [assistant_message(fixed)]])
    agent = StreamingAgent(name="repair", model=model, workspace_parent=tmp_path)
    prepare_existing_edit(agent)
    events = [event async for event in agent.run_streamed()]
    status = agent.read_status()
    assert status.run_state == "completed"
    assert status.plan_items[0].attempts == 1
    assert len(status.renderboard.items[0].revisions) == 2
    assert (agent.workspace_root / status.renderboard.items[0].html_path).read_text() == (
        "<p>Updated</p>"
    )
    assert len([event for event in events if event.type == "generation_retry"]) == 1
    assert "validation failed" in str(model.calls[1].input)
    assert "Current source" in str(model.calls[1].input)
    assert status.errors[0].phase == "generation_validation"
    assert status.errors[0].plan_item_id == "edit"
    public = (agent.workspace_root / "STATUS.md").read_text()
    assert "Generation validation failed; retrying" in public
    assert invalid not in public
    model.assert_complete()


async def test_generation_repair_keeps_completed_tool_results_and_disables_tools(
    tmp_path: Path,
) -> None:
    calls = 0

    @function_tool
    def get_label() -> str:
        nonlocal calls
        calls += 1
        return "Updated"

    model = ScriptedModel(
        [
            [function_call("get_label", {}, call_id="label")],
            [assistant_message('{"edits":[{"old":"stale","new":"Updated"}]}')],
            [assistant_message('{"edits":[{"old":"Current source","new":"Updated"}]}')],
        ]
    )
    agent = StreamingAgent(
        name="tool-repair", model=model, tools=[get_label], workspace_parent=tmp_path
    )
    prepare_existing_edit(agent, generation_tools=("get_label",))
    assert (await agent.run()).completed
    assert calls == 1
    assert model.calls[2].tools == []
    assert model.calls[2].model_settings.tool_choice == "none"
    assert "function_call_output" in str(model.calls[2].input)
    model.assert_complete()


async def test_generated_worker_receives_declared_native_web_tools(tmp_path: Path) -> None:
    @function_tool(name_override="web_search")
    def web_search(query: str) -> str:
        """Search web pages."""
        return query

    @function_tool(name_override="web_fetch")
    def web_fetch(url: str) -> str:
        """Fetch one web page."""
        return url

    model = ScriptedModel([[assistant_message('{"edits":[]}')]])
    agent = StreamingAgent(
        name="web-generation",
        model=model,
        tools=[web_search, web_fetch],
        workspace_parent=tmp_path,
    )
    prepare_existing_edit(agent, worker_tools=("web_search", "web_fetch"))

    assert (await agent.run()).completed
    assert {tool.name for tool in model.calls[0].tools} == {"web_search", "web_fetch"}
    assert model.calls[0].model_settings.tool_choice != "none"
    model.assert_complete()


@pytest.mark.parametrize("retries", [0, 2])
async def test_generation_repair_exhaustion_preserves_existing_content(
    tmp_path: Path, retries: int
) -> None:
    model = ScriptedModel([[assistant_message("invalid JSON")]] * (retries + 1))
    agent = StreamingAgent(
        name="bounded-repair",
        model=model,
        max_generation_retries=retries,
        workspace_parent=tmp_path,
    )
    prepare_existing_edit(agent)
    result = await agent.run()
    assert result.status.run_state == "failed"
    assert result.status.plan_items[0].attempts == 1
    assert result.status.renderboard.items[0].active_revision == 0
    assert len(result.status.errors) == retries + 1
    assert result.status.errors[-1].plan_item_id == "edit"
    assert "edit:" in (result.status.run_error or "")
    model.assert_complete()


async def test_generation_provider_error_is_recorded_without_output_repair(tmp_path: Path) -> None:
    model = ScriptedModel([ModelStep(error=RuntimeError("Provider disconnected"))])
    agent = StreamingAgent(name="provider-error", model=model, workspace_parent=tmp_path)
    prepare_existing_edit(agent)
    result = await agent.run()
    assert result.status.run_state == "failed"
    assert result.status.errors[-1].message == "Provider disconnected"
    assert len(model.calls) == 1
    model.assert_complete()


async def test_generation_restarts_after_silent_connection_failure(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ModelStep.stream(_disconnect_without_output),
            [assistant_message('{"edits":[{"old":"Current source","new":"Recovered"}]}')],
        ]
    )
    agent = StreamingAgent(
        name="silent-recovery",
        model=model,
        max_generation_retries=1,
        workspace_parent=tmp_path,
    )
    prepare_existing_edit(agent)
    events = [event async for event in agent.run_streamed()]

    assert agent.read_status().run_state == "completed"
    assert len(model.calls) == 2
    assert len([event for event in events if event.type == "generation_retry"]) == 1
    current = agent.read_status().renderboard.items[0]
    assert current.active_revision == 1
    assert (agent.workspace_root / current.html_path).read_text() == "<p>Recovered</p>"
    model.assert_complete()


async def test_generation_does_not_restart_after_visible_stream_output(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ModelStep.stream(_disconnect_after_visible_text),
            [assistant_message('{"edits":[{"old":"Current source","new":"Must not commit"}]}')],
        ]
    )
    agent = StreamingAgent(
        name="visible-failure",
        model=model,
        max_generation_retries=1,
        workspace_parent=tmp_path,
    )
    prepare_existing_edit(agent)
    events = [event async for event in agent.run_streamed()]

    status = agent.read_status()
    assert status.run_state == "failed"
    assert "Connection error" in (status.run_error or "")
    assert len(model.calls) == 1
    assert model.remaining_steps == 1
    assert not [event for event in events if event.type == "generation_retry"]
    current = status.renderboard.items[0]
    assert current.active_revision == 0
    assert (agent.workspace_root / current.html_path).read_text() == "<p>Current source</p>"


async def test_generation_retry_exhaustion_preserves_existing_revision(tmp_path: Path) -> None:
    model = ScriptedModel([ModelStep.stream(_disconnect_without_output)] * 2)
    agent = StreamingAgent(
        name="silent-exhaustion",
        model=model,
        max_generation_retries=1,
        workspace_parent=tmp_path,
    )
    prepare_existing_edit(agent)
    result = await agent.run()

    assert result.status.run_state == "failed"
    assert len(model.calls) == 2
    assert result.status.renderboard.items[0].active_revision == 0
    assert (agent.workspace_root / result.status.renderboard.items[0].html_path).read_text() == (
        "<p>Current source</p>"
    )
    model.assert_complete()


async def test_generated_creation_corrects_plain_text_output(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [assistant_message("I have implemented the component.")],
            [assistant_message("<p>Ready</p>")],
        ]
    )
    agent = StreamingAgent(name="html-repair", model=model, workspace_parent=tmp_path)
    add_plan(
        internal_session(agent),
        [
            item(
                "create",
                files=(),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="create_item", pageid=0, item_id="new", content="<p>Preparing</p>"
                ),
            )
        ],
    )
    result = await agent.run()
    assert result.completed
    assert result.status.plan_items[0].attempts == 1
    assert len(result.status.renderboard.items[0].revisions) == 2
    model.assert_complete()


async def test_generated_empty_patch_checks_revision_after_execution(tmp_path: Path) -> None:
    agent = StreamingAgent(name="no-op-conflict", workspace_parent=tmp_path)
    prepare_existing_edit(agent)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        internal_renderboard(agent).apply(
            RenderboardOperation(
                action="update_item", pageid=0, item_id="existing", content="<p>Concurrent edit</p>"
            )
        )
        return '{"edits":[]}'

    result = await agent.run(executor=CallbackExecutor(execute))
    assert result.status.run_state == "failed"
    assert "revision changed" in (result.status.plan_items[0].last_error or "")
    current = result.status.renderboard.items[0]
    assert current.active_revision == 1
    assert (agent.workspace_root / current.html_path).read_text() == "<p>Concurrent edit</p>"


async def test_streamed_edit_omits_placeholder_and_recovers_persisted_contract(
    tmp_path: Path,
) -> None:
    plan = item(
        "edit",
        files=(),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="update_item", pageid=0, item_id="existing", content="placeholder"
        ),
    ).model_dump(mode="json")
    plan["renderboard_operation"].pop("content")
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": plan}))]]
    )
    agent = StreamingAgent(name="persisted-edit", model=model, workspace_parent=tmp_path)
    internal_renderboard(agent).apply(
        RenderboardOperation(
            action="create_item", pageid=0, item_id="existing", content="<p>Existing</p>"
        )
    )
    events = [event async for event in agent.plan_streamed("Edit the existing item")]
    assert events[-1].type == "planning_finished"
    persisted = agent.read_status().plan_items[0]
    assert persisted.renderboard_operation is not None
    assert persisted.renderboard_operation.content == ""
    assert agent.status_path.read().plan_items[0].id == "edit"


async def test_generated_create_retry_reuses_initial_item(tmp_path: Path) -> None:
    agent = StreamingAgent(name="retry", workspace_parent=tmp_path)
    add_plan(
        internal_session(agent),
        [
            item(
                "retry",
                files=(),
                generate_content=True,
                max_attempts=2,
                renderboard_operation=RenderboardOperation(
                    action="create_item", pageid=0, item_id="retry", content="<p>Preparing</p>"
                ),
            )
        ],
    )
    attempts = 0

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Transient generation failure")
        return "<p>Recovered</p>"

    result = await agent.run(executor=CallbackExecutor(execute))
    assert result.completed
    assert attempts == 2
    assert len(result.status.renderboard.items[0].revisions) == 2
