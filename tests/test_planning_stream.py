from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import httpx2
import pytest
from openai.types.responses import ResponseTextDeltaEvent
from openai.types.shared import Reasoning

from interax_work import RenderboardOperation, StreamingAgent, TaskContext, WorkflowContext
from interax_work import streaming as streaming_runtime
from interax_work.harness import SessionService
from interax_work.items import TResponseStreamEvent
from interax_work.model_settings import ModelSettings
from interax_work.plans import ComponentBounds, StatusDocument
from interax_work.status import parse_status
from interax_work.streaming import EventEmitter
from interax_work.testing import ModelCall, ModelStep, ScriptedModel, assistant_message
from interax_work.workflows import RoutedWorkflow, Workflow

from .helpers import CallbackExecutor, add_plan, internal_renderboard, internal_session, item
from .test_skill_runtime import root_config


def record(identity: str, **changes: Any) -> str:
    return json.dumps({"plan_item": item(identity, **changes).model_dump(mode="json")}) + "\n"


class PausedPlanner(ScriptedModel):
    def __init__(self, first: str, rest: str) -> None:
        super().__init__([[assistant_message(first + rest)]])
        self.first = first
        self.rest = rest
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream_response(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[TResponseStreamEvent]:
        try:
            async for event in super().stream_response(*args, **kwargs):
                if isinstance(event, ResponseTextDeltaEvent):
                    for start in range(0, len(self.first), 13):
                        yield event.model_copy(update={"delta": self.first[start : start + 13]})
                    await self.release.wait()
                    yield event.model_copy(update={"delta": self.rest})
                else:
                    yield event
        finally:
            self.closed.set()


def test_json_records_survive_every_token_boundary() -> None:
    payload = (
        '{"supersede":[]}\n'
        + record("first", instruction='Edit {"text":"hello"}, keep braces } and line\nbreaks.')
        + record("second", depends_on=("first",))
    )
    decoder = cast(Any, streaming_runtime)._PlanRecordDecoder()
    records = [record for character in payload for record in decoder.feed(character)]
    decoder.finish()
    assert len(records) == 3
    assert records[1]["plan_item"]["instruction"].endswith("line\nbreaks.")
    decoder.feed('{"plan_item":')
    with pytest.raises(ValueError, match="incomplete"):
        decoder.finish()


async def test_first_worker_finishes_while_planner_is_waiting(tmp_path: Path) -> None:
    model = PausedPlanner(
        '{"supersede":[]}\n' + record("first"), record("second", depends_on=("first",))
    )
    agent = StreamingAgent(name="pipeline", model=model, workspace_parent=tmp_path)
    first_done = asyncio.Event()
    seen: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        seen.append(context.item.id)
        if context.item.id == "first":
            assert not model.release.is_set()
        else:
            assert agent.read_status().plan_items[0].status == "done"
        return "complete"

    async def consume() -> list[str]:
        observed: list[str] = []
        async for event in agent.run_streamed(
            request="Implement two functions", executor=CallbackExecutor(execute)
        ):
            observed.append(event.type)
            if event.type == "plan_done" and event.plan_item_id == "first":
                first_done.set()
        return observed

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(first_done.wait(), 5)
        assert not task.done()
        assert len(agent.status_path.read().plan_items) == 1
        assert agent.read_status().run_state == "running"
    finally:
        model.release.set()
    observed = await asyncio.wait_for(task, 5)
    assert seen == ["first", "second"]
    assert observed.index("plan_started") < observed.index("planning_finished")
    assert observed.count("plan_added") == 2
    assert observed[-1] == "request_finished"
    assert agent.read_status().request_history[-1].state == "completed"
    assert model.closed.is_set()


async def test_supersede_commits_before_waiting_work_can_start(tmp_path: Path) -> None:
    model = PausedPlanner('{"supersede":["old"]}\n' + record("new"), record("last"))
    agent = StreamingAgent(name="replan", model=model, workspace_parent=tmp_path)
    add_plan(internal_session(agent), [item("old")])
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        model.release.set()
        return "complete"

    result = await asyncio.wait_for(
        agent.run(request="Replace old work", executor=CallbackExecutor(execute)), 5
    )
    assert result.completed
    assert result.status.plan_items[0].status == "superseded"
    assert executed == ["new", "last"]


async def test_stream_close_cancels_planning_and_worker(tmp_path: Path) -> None:
    model = PausedPlanner('{"supersede":[]}\n' + record("first"), record("second"))
    agent = StreamingAgent(name="cancel", model=model, workspace_parent=tmp_path)
    worker_closed = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        try:
            await asyncio.Event().wait()
            return "complete"
        finally:
            worker_closed.set()

    stream = agent.run_streamed(request="Implement work", executor=CallbackExecutor(execute))
    async for event in stream:
        if event.type == "plan_started":
            break
    await asyncio.wait_for(stream.aclose(), 5)
    assert model.closed.is_set()
    assert worker_closed.is_set()
    assert [plan.id for plan in agent.read_status().plan_items] == ["first"]
    assert agent.read_status().active_request_id is None


async def test_retry_continues_after_committed_item(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("first") + '{"plan_item":')],
            [assistant_message(record("second", depends_on=("first",)))],
        ]
    )
    agent = StreamingAgent(name="repair", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return "complete"

    result = await agent.run(request="Implement work", executor=CallbackExecutor(execute))
    assert result.completed
    assert executed == ["first", "second"]
    assert len(model.calls) == 2
    assert "committed_ids" in str(model.calls[1].input)


async def test_planning_continues_across_multiple_truncated_responses(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("first") + '{"plan_item":')],
            [assistant_message(record("second") + '{"plan_item":')],
            [assistant_message(record("third"))],
        ]
    )
    agent = StreamingAgent(name="continuation", model=model, workspace_parent=tmp_path)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "complete"

    result = await agent.run(request="Implement work", executor=CallbackExecutor(execute))
    assert result.completed
    assert [plan.id for plan in result.status.plan_items] == ["first", "second", "third"]
    assert len(model.calls) == 3


async def test_repair_accepts_repeated_committed_records_once(tmp_path: Path) -> None:
    prefix = '{"supersede":[]}\n' + record("first")
    model = ScriptedModel(
        [
            [assistant_message(prefix + '{"plan_item":')],
            [assistant_message(prefix + record("second", depends_on=("first",)))],
        ]
    )
    agent = StreamingAgent(name="idempotent-repair", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return "complete"

    events = [
        event
        async for event in agent.run_streamed(
            request="Implement work", executor=CallbackExecutor(execute)
        )
    ]
    assert executed == ["first", "second"]
    assert sum(event.type == "plan_added" for event in events) == 2
    assert agent.read_status().run_state == "completed"


async def test_continuation_reuses_committed_component_and_dependency(tmp_path: Path) -> None:
    operation = {
        "action": "create_item",
        "pageid": 0,
        "item_id": "heading",
        "content": "<h1>Heading</h1>",
    }
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record("heading", renderboard_operation=operation, files=())
                    + '{"plan_item":'
                )
            ],
            [
                assistant_message(
                    record(
                        "heading-repeated",
                        instruction="A revised description of the committed heading",
                        renderboard_operation=operation,
                        files=(),
                    )
                    + record("body", depends_on=("heading-repeated",))
                )
            ],
        ]
    )
    agent = StreamingAgent(name="component-continuation", model=model, workspace_parent=tmp_path)
    document = await agent.plan("Build a heading and body")
    assert [plan.id for plan in document.plan_items] == ["heading", "body"]
    assert document.plan_items[1].depends_on == ("heading",)


async def test_continuation_recognizes_committed_update_with_remapped_identity(
    tmp_path: Path,
) -> None:
    operation = {
        "action": "update_item",
        "pageid": 0,
        "item_id": "heading",
        "content": "<h1>Updated</h1>",
    }

    async def repeat_update(call: ModelCall) -> Any:
        committed = agent.read_status().plan_items[-1]
        assert committed.id != "heading"
        assert f'"committed_ids": ["{committed.id}"]' in str(call.input)
        return [
            assistant_message(
                record(
                    committed.id,
                    instruction="Reworded description of the committed update",
                    renderboard_operation=operation,
                    files=(),
                )
                + record("followup", depends_on=(committed.id,))
            )
        ]

    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record("heading", renderboard_operation=operation, files=())
                    + '{"plan_item":'
                )
            ],
            ModelStep.respond(repeat_update),
        ]
    )
    agent = StreamingAgent(name="continued-update", model=model, workspace_parent=tmp_path)
    internal_renderboard(agent).apply(
        RenderboardOperation(
            action="create_item", pageid=0, item_id="heading", content="<h1>Original</h1>"
        )
    )
    add_plan(internal_session(agent), [item("heading")])
    document = await agent.plan("Update heading and continue")
    assert len(document.plan_items) == 3
    assert document.plan_items[-1].depends_on == (document.plan_items[-2].id,)
    model.assert_complete()


async def test_plan_envelope_normalizes_resource_fields_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    proposed = item("first").model_dump(mode="json")
    resources = proposed.pop("resources")
    files = proposed.pop("files")
    record_data = {"plan_item": proposed, "files": files, "resources": resources}
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(record_data))]])
    agent = StreamingAgent(name="envelope", model=model, workspace_parent=tmp_path)
    document = await agent.plan("Implement the requested work")
    assert document.plan_items[0].files == item("first").files
    assert document.plan_items[0].resources == item("first").resources

    record_data["plan_item"]["resources"] = ["conflicting"]
    response = assistant_message('{"supersede":[]}\n' + json.dumps(record_data))
    invalid = StreamingAgent(
        name="conflict",
        model=ScriptedModel([[response], [response]]),
        workspace_parent=tmp_path,
        max_planning_retries=1,
    )
    with pytest.raises(ValueError, match="consistent resources"):
        await invalid.plan("Implement the requested work")
    assert invalid.read_status().plan_items == ()


async def test_repeated_item_changes_form_an_ordered_revision_chain(tmp_path: Path) -> None:
    first = item(
        "first",
        files=(),
        generate_content=False,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="shared", content="<p>First</p>"
        ),
    )
    second = item(
        "second",
        files=(),
        generate_content=False,
        renderboard_operation=RenderboardOperation(
            action="update_item", pageid=0, item_id="shared", content="<p>Second</p>"
        ),
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record("first", **first.model_dump(mode="json"))
                    + record("second", **second.model_dump(mode="json"))
                )
            ]
        ]
    )
    agent = StreamingAgent(
        name="one-revision",
        model=model,
        workspace_parent=tmp_path,
        max_planning_retries=0,
    )
    document = await agent.plan("Change the shared component twice")
    first, second = document.plan_items
    assert first.renderboard_operation is not None
    assert second.renderboard_operation is not None
    assert first.renderboard_operation.item_id == "shared"
    assert second.renderboard_operation.item_id == "shared"
    assert second.depends_on == (first.id,)
    assert second.status == "pending"


async def test_repeated_item_records_stream_with_serialized_dependencies(tmp_path: Path) -> None:
    operation = {
        "action": "create_item",
        "pageid": 0,
        "item_id": "shared",
        "content": "<p>Initial</p>",
    }
    update = {**operation, "action": "update_item", "content": "<p>Updated</p>"}
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record(
                        "first",
                        files=(),
                        generate_content=False,
                        renderboard_operation=operation,
                    )
                    + record(
                        "second",
                        files=(),
                        generate_content=False,
                        renderboard_operation=update,
                        depends_on=(),
                    )
                )
            ]
        ]
    )
    agent = StreamingAgent(name="serialized-stream", model=model, workspace_parent=tmp_path)
    added: list[str] = []
    async for event in agent.plan_streamed("Change the shared component twice"):
        if event.type == "plan_added":
            added.append(event.plan_item_id or "")
    document = agent.read_status()
    first, second = document.plan_items
    assert added == [first.id, second.id]
    assert second.depends_on == (first.id,)


async def test_non_answer_plan_requires_a_deliverable(tmp_path: Path) -> None:
    no_deliverable = json.dumps(
        {
            "plan_item": {
                "id": "empty",
                "kind": "module",
                "abstract": "An empty plan",
                "instruction": " ",
                "acceptance": ["No deliverable"],
                "generate_content": False,
            }
        }
    )
    corrected = json.dumps(
        {
            "plan_item": item(
                "stage",
                files=(),
                kind="module",
                generate_content=True,
                resources=("renderboard",),
                renderboard_operation={
                    "action": "create_item",
                    "pageid": 0,
                    "item_id": "stage",
                    "abstract": "A running animation stage",
                    "content": "<p>Preparing stage</p>",
                },
            ).model_dump(mode="json")
        }
    )
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + no_deliverable)],
            [assistant_message(corrected)],
        ]
    )
    agent = StreamingAgent(
        name="deliverable", model=model, workspace_parent=tmp_path, max_planning_retries=1
    )
    document = await agent.plan("Render animation")
    assert [entry.id for entry in document.plan_items] == ["stage"]
    assert "has no deliverable" in str(model.calls[1].input)


async def test_owned_file_plan_is_corrected_before_worker_execution(tmp_path: Path) -> None:
    proposed = item("first").model_dump(mode="json")
    proposed["files"].append({"path": "STATUS.md", "access": "write"})
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": proposed}))],
            [assistant_message(record("first"))],
        ]
    )
    agent = StreamingAgent(name="owned-path", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        assert [reference.path for reference in context.item.files] == ["first.py"]
        return "Delivered project work"

    result = await agent.run(
        request="Deliver work and report state", executor=CallbackExecutor(execute)
    )
    assert result.completed
    assert executed == ["first"]
    assert "Session-owned path STATUS.md" in str(model.calls[1].input)
    assert "automatically publishes" in str(model.calls[1].input)
    model.assert_complete()


async def test_invalid_visual_file_access_is_corrected_without_failing(
    tmp_path: Path,
) -> None:
    invalid = json.loads(record("arena", files=()))
    invalid["plan_item"].update(
        {
            "kind": "diagram",
            "files": [{"path": "notes.txt", "access": "write"}],
            "generate_content": True,
            "renderboard_operation": {
                "action": "create_item",
                "pageid": 0,
                "item_id": "arena",
                "abstract": "A playable arena",
                "bounds": {"x": 16, "y": 16, "width": 600, "height": 320},
            },
        }
    )
    corrected = json.loads(record("arena", files=()))
    corrected["plan_item"].update(
        {
            "kind": "diagram",
            "generate_content": True,
            "renderboard_operation": {
                "action": "create_item",
                "pageid": 0,
                "item_id": "arena",
                "abstract": "A playable arena",
                "bounds": {"x": 16, "y": 16, "width": 600, "height": 320},
            },
        }
    )
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps(invalid))],
            [assistant_message('{"supersede":[]}\n' + json.dumps(corrected))],
        ]
    )
    agent = StreamingAgent(
        name="visual-file-repair",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return (
            '<div data-control="left"><canvas></canvas>'
            '<button data-control="right"></button>'
            '<button data-control="jump"></button>'
            '<button data-control="restart"></button>'
            "<script>score:update; payload:{score:0}; "
            "score:update',payload:{score:0}; game:control; game:command</script></div>"
        )

    result = await agent.run(request="做一个可玩的小游戏", executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert "read-only source files" in str(model.calls[1].input)
    assert [entry.id for entry in result.status.plan_items] == ["arena"]
    model.assert_complete()


async def test_page_deletion_plan_is_not_counted_as_a_component(tmp_path: Path) -> None:
    plan = record(
        "delete-vpn-page",
        kind="body",
        files=(),
        worker_tools=(),
        generate_content=False,
        instruction="Delete Page 0 and preserve the C++ Page 1.",
        abstract="The VPN Page 0 is deleted and the C++ Page 1 remains active.",
        acceptance=("Page 0 is deleted", "Page 1 remains active"),
        renderboard_operation={"action": "delete_page", "pageid": 0},
    )
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + plan)]])
    agent = StreamingAgent(
        name="delete-root-page",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
        max_planning_retries=0,
    )
    board = internal_renderboard(agent)
    for identity, bounds in (
        ("vpn-heading", {"x": 16, "y": 16, "width": 1248, "height": 64}),
        ("vpn-stage", {"x": 16, "y": 96, "width": 1248, "height": 500}),
        ("vpn-caption", {"x": 16, "y": 612, "width": 1248, "height": 92}),
    ):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id=identity,
                content=f"<p>{identity}</p>",
                bounds=ComponentBounds.model_validate(bounds),
            )
        )
    board.create_page(1)
    board.create_item(1, "cpp-stage", "<p>C++</p>")

    document = await agent.plan("Delete the VPN page")

    assert [entry.id for entry in document.plan_items] == ["delete-vpn-page"]
    assert document.plan_items[0].renderboard_operation is not None
    assert document.plan_items[0].renderboard_operation.action == "delete_page"


async def test_visual_plan_drops_file_tools_without_declared_files(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record(
                        "stage-switch",
                        kind="module",
                        files=(),
                        worker_tools=("edit_file",),
                        generate_content=False,
                        renderboard_operation={
                            "action": "hide_item",
                            "pageid": 0,
                            "item_id": "stage",
                        },
                    )
                )
            ]
        ]
    )
    agent = StreamingAgent(
        name="visual-tools", model=model, workspace_parent=tmp_path, max_planning_retries=0
    )
    internal_renderboard(agent).create_item(0, "stage", "<p>Running</p>")

    document = await agent.plan("Hide the current stage")

    assert [entry.id for entry in document.plan_items] == ["stage-switch"]
    assert document.plan_items[0].worker_tools == ()


@pytest.mark.parametrize("supersede", [[], ["old"]])
async def test_planning_correction_receives_exact_committed_control(
    tmp_path: Path, supersede: list[str]
) -> None:
    control = {"supersede": supersede}

    async def repair(call: ModelCall) -> Any:
        assert json.dumps({"committed_control_record": control})[1:-1] in str(call.input)
        return [assistant_message(json.dumps(control))]

    model = ScriptedModel(
        [
            [assistant_message(json.dumps(control) + "\n" + record("first") + "}")],
            ModelStep.respond(repair),
        ]
    )
    agent = StreamingAgent(name="control-repair", model=model, workspace_parent=tmp_path)
    if supersede:
        add_plan(internal_session(agent), [item("old")])
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return "Completed the requested operation"

    result = await agent.run(request="Deliver work", executor=CallbackExecutor(execute))
    assert result.completed
    assert executed == ["first"]
    if supersede:
        assert result.status.plan_items[0].status == "superseded"
    model.assert_complete()


async def test_required_worker_tool_rejects_direct_answer_and_retries(tmp_path: Path) -> None:
    answer = {
        "plan_item": {
            "id": "answer",
            "kind": "answer",
            "title": "Answer",
            "abstract": "The delegation was handled directly.",
            "acceptance": ("The answer is complete",),
        }
    }
    worker = json.loads(record("implement"))
    worker["plan_item"]["worker_tools"] = ["delegate_coding_task"]
    prompts: list[str] = []

    async def repair(call: ModelCall) -> Any:
        prompts.append(str(call.input))
        return [assistant_message('{"supersede":[]}\n' + json.dumps(worker) + json.dumps(answer))]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps(answer))],
            ModelStep.respond(repair),
        ]
    )
    agent = StreamingAgent(
        name="required-worker",
        model=model,
        workspace_parent=tmp_path,
        required_worker_tools=("delegate_coding_task",),
    )
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return "Delegated work completed"

    result = await agent.run(request="Delegate implementation", executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert executed == ["implement"]
    assert result.status.plan_items[0].worker_tools == ("delegate_coding_task",)
    assert "emit the required worker planitem" in prompts[-1].lower()
    model.assert_complete()


async def test_explicit_output_file_rejects_fabricated_direct_answer(tmp_path: Path) -> None:
    answer = {
        "plan_item": {
            "id": "answer-file",
            "kind": "answer",
            "abstract": "Saved report.md",
            "acceptance": ("report.md contains the result",),
        }
    }
    worker = json.loads(record("write-report", files=()))
    worker["plan_item"] |= {
        "kind": "docs",
        "files": [{"path": "report.md", "access": "write"}],
        "worker_tools": ["write_file"],
    }
    prompts: list[str] = []

    async def repair(call: ModelCall) -> Any:
        prompts.append(str(call.input))
        return [assistant_message('{"supersede":[]}\n' + json.dumps(worker))]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps(answer))],
            ModelStep.respond(repair),
        ]
    )
    agent = StreamingAgent(name="explicit-output", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return "Wrote report.md"

    result = await agent.run(
        request="Save the result to report.md", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert executed == ["write-report"]
    assert result.status.plan_items[0].files[0].path == "report.md"
    assert "output files" in prompts[-1].lower()
    model.assert_complete()


async def test_single_explicit_output_binds_omitted_file_reference(tmp_path: Path) -> None:
    worker = json.loads(record("write-report", files=()))
    worker["plan_item"] |= {"kind": "docs", "worker_tools": ["write_file"]}
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(worker))]])
    agent = StreamingAgent(name="implicit-output", model=model, workspace_parent=tmp_path)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        assert [(reference.path, reference.access) for reference in context.item.files] == [
            ("report.md", "write")
        ]
        return "Wrote report.md"

    result = await agent.run(
        request="Save the result to report.md", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert result.status.request_history[-1].answer is None
    assert result.status.request_history[-1].abstract
    model.assert_complete()


async def test_completed_source_evidence_projects_request_answer(tmp_path: Path) -> None:
    worker = {
        "plan_item": {
            "id": "inspect-source",
            "kind": "test",
            "abstract": "Inspect the rendered counter source and report its initial value",
            "instruction": "Read the declared source file and report the counter behavior.",
            "acceptance": ["The answer cites the declared source"],
            "files": ["renderboard/items/page-0/counter/revision-1.html"],
            "worker_tools": ["read_file"],
        }
    }
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(worker))]])
    agent = StreamingAgent(name="evidence-answer", model=model, workspace_parent=tmp_path)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "The counter starts at zero and increments by one"

    result = await agent.run(
        request="Read the actual counter source and answer its initial value",
        executor=CallbackExecutor(execute),
    )
    assert result.completed, result.status.run_error
    request = result.status.request_history[-1]
    assert request.answer == "The counter starts at zero and increments by one"
    assert request.abstract == request.answer
    model.assert_complete()


async def test_source_evidence_accepts_read_only_shorthand(tmp_path: Path) -> None:
    worker = {
        "plan_item": {
            "id": "inspect-source",
            "kind": "test",
            "abstract": "Inspect the rendered counter source and report its initial value",
            "instruction": "Read the declared source file and report the counter behavior.",
            "acceptance": ["The answer cites the declared source"],
            "files": ["renderboard/items/page-0/counter/revision-1.html"],
            "worker_tools": ["read_file"],
        }
    }
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(worker))]])
    agent = StreamingAgent(name="source-evidence", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        assert context.item.files[0].access == "read"
        return "The counter starts at zero and increments by one"

    result = await agent.run(
        request="读取 counter 的实际 HTML 源码并回答初始值", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert executed == ["inspect-source"]
    assert result.status.plan_items[0].files[0].access == "read"
    model.assert_complete()


async def test_answer_with_read_evidence_becomes_a_worker(tmp_path: Path) -> None:
    answer = {
        "plan_item": {
            "id": "source-answer",
            "kind": "answer",
            "title": "Counter behavior",
            "abstract": "The counter starts at zero and increments by one.",
            "acceptance": ["The answer cites the declared source"],
            "files": [{"path": "counter.html", "access": "read"}],
            "worker_tools": ["read_file"],
        }
    }
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(answer))]])
    agent = StreamingAgent(name="answer-evidence", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        assert context.item.kind == "research"
        assert context.item.files[0].access == "read"
        assert "read_file" in context.item.worker_tools
        return "The counter starts at zero and increments by one."

    result = await agent.run(
        request="读取 counter 的实际源码并回答初始值", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert executed == ["source-answer"]
    assert result.status.plan_items[0].kind == "research"
    assert result.status.request_history[-1].answer == (
        "The counter starts at zero and increments by one."
    )
    model.assert_complete()


async def test_distinct_records_with_the_same_id_are_both_admitted(tmp_path: Path) -> None:
    first = {
        "plan_item": {
            "id": "report",
            "kind": "docs",
            "title": "Draft report",
            "abstract": "Draft the report structure",
            "instruction": "Write the report skeleton.",
            "acceptance": ["The skeleton exists"],
            "files": [{"path": "report.md", "access": "write"}],
            "worker_tools": ["write_file"],
        }
    }
    second = {
        "plan_item": {
            "id": "report",
            "kind": "docs",
            "title": "Expand report",
            "abstract": "Expand the report evidence",
            "instruction": "Add evidence to the existing report.",
            "acceptance": ["The evidence is included"],
            "files": [{"path": "report.md", "access": "write"}],
            "worker_tools": ["edit_file"],
        }
    }
    payload = '{"supersede":[]}\n' + json.dumps(first) + "\n" + json.dumps(second)
    model = ScriptedModel([[assistant_message(payload)]])
    agent = StreamingAgent(name="duplicate-id", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return context.item.abstract

    result = await agent.run(
        request="Write and expand report.md", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert len(result.status.plan_items) == 2
    assert len({item.id for item in result.status.plan_items}) == 2
    assert [item.status for item in result.status.plan_items] == ["done", "done"]
    assert executed == [item.id for item in result.status.plan_items]
    model.assert_complete()


async def test_dependent_answer_waits_for_source_evidence(tmp_path: Path) -> None:
    worker = {
        "plan_item": {
            "id": "inspect-source",
            "kind": "test",
            "abstract": "Inspect the counter source",
            "instruction": "Read the declared source and report its behavior.",
            "acceptance": ["The result cites the source"],
            "files": ["counter.html"],
            "worker_tools": ["read_file"],
        }
    }
    answer = {
        "plan_item": {
            "id": "answer-source",
            "kind": "answer",
            "abstract": "The counter starts at zero and increments by one.",
            "acceptance": ["The answer matches the inspected source"],
            "depends_on": ["inspect-source"],
        }
    }
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps(worker) + json.dumps(answer))]]
    )
    agent = StreamingAgent(name="source-answer", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        return context.item.abstract

    result = await agent.run(
        request="读取 counter 的实际源码并回答初始值和增量",
        executor=CallbackExecutor(execute),
    )
    assert result.completed, result.status.run_error
    assert executed == ["inspect-source"]
    assert [entry.status for entry in result.status.plan_items] == ["done", "done"]
    assert result.status.plan_items[1].depends_on == ("inspect-source",)
    assert result.status.plan_items[1].abstract == answer["plan_item"]["abstract"]
    model.assert_complete()


async def test_unknown_worker_tool_is_rejected_with_available_names(tmp_path: Path) -> None:
    worker = json.loads(record("write-report", files=()))
    worker["plan_item"] |= {
        "files": [{"path": "report.md", "access": "write"}],
        "worker_tools": ["missing_write_tool"],
    }
    prompts: list[str] = []

    async def repair(call: ModelCall) -> Any:
        prompts.append(str(call.input))
        worker["plan_item"]["worker_tools"] = ["write_file"]
        return [assistant_message('{"supersede":[]}\n' + json.dumps(worker))]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps(worker))],
            ModelStep.respond(repair),
        ]
    )
    agent = StreamingAgent(name="unknown-tool", model=model, workspace_parent=tmp_path)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "Wrote report.md"

    result = await agent.run(
        request="Save the result to report.md", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    assert "unavailable worker tools" in prompts[-1].lower()
    model.assert_complete()


@pytest.mark.parametrize("alias", ["worker", "task", "work"])
async def test_execution_role_alias_normalizes_to_contract_kind(tmp_path: Path, alias: str) -> None:
    worker = json.loads(record("implement"))
    worker["plan_item"]["kind"] = alias
    worker["plan_item"]["worker_tools"] = ["delegate_coding_task"]
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + json.dumps(worker))]])
    agent = StreamingAgent(
        name=f"kind-alias-{alias}",
        model=model,
        workspace_parent=tmp_path,
        required_worker_tools=("delegate_coding_task",),
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "Delegated work completed"

    result = await agent.run(request="Delegate implementation", executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert result.status.plan_items[0].kind == "module"
    assert result.status.plan_items[0].worker_tools == ("delegate_coding_task",)
    model.assert_complete()


@pytest.mark.parametrize("suggested_status", ["waiting", "processing", "done"])
async def test_planner_execution_metadata_is_owned_by_scheduler(
    tmp_path: Path, suggested_status: str
) -> None:
    proposed = item("first").model_dump(mode="json")
    proposed.update(status=suggested_status, attempts=100, result="claimed completion")
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": proposed}))]]
    )
    agent = StreamingAgent(name="execution-ownership", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        assert context.item.status == "processing"
        assert context.item.attempts == 1
        assert context.item.result is None
        executed.append(context.item.id)
        return "actual completion"

    result = await agent.run(request="Implement work", executor=CallbackExecutor(execute))
    assert result.completed
    assert executed == ["first"]
    assert result.status.plan_items[0].result == "actual completion"


async def test_planner_html_is_published_without_appended_request_terms(tmp_path: Path) -> None:
    content = '<div class="card"><h1>Solar system</h1></div>'
    operation = RenderboardOperation(
        action="create_item", pageid=0, item_id="title", content=content
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + record(
                        "title",
                        instruction="Create the Solar system title card",
                        files=(),
                        resources=("renderboard",),
                        generate_content=False,
                        renderboard_operation=operation,
                    )
                )
            ]
        ]
    )
    agent = StreamingAgent(name="verbatim-html", model=model, workspace_parent=tmp_path)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return content

    result = await agent.run(
        request="Create a Solar system card using Planets and Orbits",
        executor=CallbackExecutor(execute),
    )

    assert result.completed, result.status.run_error
    snapshot = parse_status(agent.status_path.read_text())
    published = next(entry for entry in snapshot.items if entry.id == "renderboard:0:title")
    assert published.revisions[0].content == content
    assert "request-focus" not in agent.status_path.read_text()


async def test_repeated_bounds_repairs_preserve_running_work(tmp_path: Path) -> None:
    started = asyncio.Event()
    repaired = asyncio.Event()

    def component(identity: str, bounds: ComponentBounds, kind: str) -> str:
        return record(
            identity,
            kind=kind,
            files=(),
            resources=("renderboard",),
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id=identity,
                content=f"<p>{identity}</p>",
                bounds=bounds,
            ),
        )

    arena = component("arena", ComponentBounds(x=16, y=104, width=832, height=488), "diagram")
    invalid = component("rules", ComponentBounds(x=16, y=696, width=1400, height=88), "body")
    still_invalid = component("rules", ComponentBounds(x=16, y=688, width=1400, height=56), "body")
    valid = component("rules", ComponentBounds(x=16, y=608, width=1248, height=96), "body")

    async def retry(call: ModelCall) -> Any:
        await started.wait()
        assert "bottom=784" in str(call.input)
        assert "y=[16, 704]" in str(call.input)
        return [assistant_message(still_invalid)]

    async def repair(call: ModelCall) -> Any:
        assert "bottom=744" in str(call.input)
        repaired.set()
        return [assistant_message(valid)]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + arena + invalid)],
            ModelStep.respond(retry),
            ModelStep.respond(repair),
        ]
    )
    agent = StreamingAgent(
        name="repair-layout",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
        renderboard_only=True,
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "arena":
            started.set()
            await repaired.wait()
            return (
                '<div data-control="left" data-control-side="left">'
                '<button data-control="right"></button>'
                '<button data-control="jump"></button>'
                '<button data-control="restart"></button>'
                "<script>score:update; payload:{score:0}; "
                "score:update',payload:{score:0}; game:control; game:command</script></div>"
            )
        return "<p>Completed component</p>"

    result = await asyncio.wait_for(
        agent.run(request="Build the game", executor=CallbackExecutor(execute)), 5
    )
    assert result.completed
    assert [(plan.id, plan.status, plan.attempts) for plan in result.status.plan_items] == [
        ("arena", "done", 1),
        ("rules", "done", 1),
    ]
    assert result.status.errors == ()
    model.assert_complete()


async def test_overlapping_item_reuses_a_free_skill_slot_without_retry(tmp_path: Path) -> None:
    arena = json.loads(
        record(
            "arena",
            kind="diagram",
            files=(),
            resources=("renderboard",),
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="arena",
                content="<p>arena</p>",
                bounds=ComponentBounds(x=16, y=104, width=832, height=488),
            ),
        )
    )
    wrong_rules = json.loads(
        record(
            "rules",
            kind="body",
            files=(),
            resources=("renderboard",),
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="rules",
                content="<p>rules</p>",
                bounds=ComponentBounds(x=16, y=104, width=1248, height=96),
            ),
        )
    )
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps(arena) + json.dumps(wrong_rules))]]
    )
    agent = StreamingAgent(
        name="auto-layout",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return (
            '<div data-control="left"><button data-control="right"></button>'
            '<button data-control="jump"></button><button data-control="restart"></button>'
            "<script>score:update; payload:{score:0}; score:update',payload:{score:0}; "
            "game:control; game:command</script></div>"
        )

    result = await agent.run(
        request="Build a game with visible rules", executor=CallbackExecutor(execute)
    )
    assert result.completed, result.status.run_error
    rules = next(entry for entry in result.status.renderboard.items if entry.item_id == "rules")
    assert rules.bounds == ComponentBounds(x=16, y=608, width=1248, height=96)
    model.assert_complete()


async def test_layout_slots_are_independent_for_each_page(tmp_path: Path) -> None:
    first_page = json.loads(
        record(
            "solar-title",
            kind="heading",
            files=(),
            resources=("renderboard",),
            pageid=0,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="solar-title",
                content="<h1>Solar System</h1>",
                bounds=ComponentBounds(x=72, y=112, width=1136, height=232),
                page_title="Solar System",
            ),
        )
    )
    second_page = json.loads(
        record(
            "earth-heading",
            kind="heading",
            files=(),
            resources=("renderboard",),
            pageid=1,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=1,
                item_id="earth-heading",
                content="<h1>Earth</h1>",
                bounds=ComponentBounds(x=72, y=40, width=1136, height=112),
                page_title="Earth",
            ),
        )
    )
    earth_facts = json.loads(
        record(
            "earth-facts",
            kind="body",
            files=(),
            resources=("renderboard",),
            pageid=1,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=1,
                item_id="earth-facts",
                content="<p>Liquid water and a protective atmosphere</p>",
                bounds=ComponentBounds(x=72, y=176, width=540, height=448),
            ),
        )
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps(first_page)
                    + json.dumps(second_page)
                    + json.dumps(earth_facts)
                )
            ]
        ]
    )
    agent = StreamingAgent(
        name="multi-page-layout",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return f"<article>{context.item.abstract}</article>"

    result = await agent.run(
        request="Create exactly two slides: Solar System and Earth.",
        executor=CallbackExecutor(execute),
    )

    assert result.completed, result.status.run_error
    heading = next(
        entry for entry in result.status.renderboard.items if entry.item_id == "earth-heading"
    )
    facts = next(
        entry for entry in result.status.renderboard.items if entry.item_id == "earth-facts"
    )
    assert heading.bounds == ComponentBounds(x=72, y=40, width=1136, height=112)
    assert facts.bounds == ComponentBounds(x=72, y=176, width=540, height=448)
    model.assert_complete()


async def test_page_title_routes_new_subject_to_a_new_page(tmp_path: Path) -> None:
    solar = json.loads(
        record(
            "solar-heading",
            kind="heading",
            files=(),
            resources=("renderboard",),
            pageid=0,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="solar-heading",
                content="<h1>Solar System</h1>",
                bounds=ComponentBounds(x=72, y=40, width=1136, height=112),
                page_title="Solar System",
            ),
        )
    )
    earth = json.loads(
        record(
            "earth-heading",
            kind="heading",
            files=(),
            resources=("renderboard",),
            pageid=0,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="earth-heading",
                content="<h1>Earth</h1>",
                bounds=ComponentBounds(x=72, y=40, width=1136, height=112),
                page_title="Earth",
            ),
        )
    )
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + json.dumps(solar) + json.dumps(earth))]]
    )
    agent = StreamingAgent(
        name="page-title-routing",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return f"<article>{context.item.abstract}</article>"

    result = await agent.run(request="Create two slides", executor=CallbackExecutor(execute))

    assert result.completed, result.status.run_error
    pages = result.status.renderboard.pages
    assert [(page.pageid, page.title) for page in pages] == [(0, "Solar System"), (1, "Earth")]
    earth_item = next(
        entry for entry in result.status.renderboard.items if entry.item_id == "earth-heading"
    )
    assert earth_item.pageid == 1
    model.assert_complete()


@pytest.mark.parametrize("overlap", [False, True])
async def test_page_reservations_survive_overlapping_and_queued_plans(
    tmp_path: Path, overlap: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def page(title: str, prefix: str) -> list[dict[str, Any]]:
        return [
            json.loads(
                record(
                    f"{prefix}-{kind}",
                    files=(),
                    kind=kind,
                    resources=("renderboard",),
                    generate_content=True,
                    renderboard_operation={
                        "action": "create_item",
                        "pageid": 0,
                        "item_id": kind,
                        "page_title": title,
                        "content": "<p>Preview</p>",
                        "bounds": bounds,
                    },
                )
            )["plan_item"]
            for kind, bounds in (
                ("heading", {"x": 72, "y": 40, "width": 1136, "height": 112}),
                ("body", {"x": 72, "y": 176, "width": 540, "height": 448}),
            )
        ]

    first = json.dumps({"plan_items": page("Mercury", "mercury") + page("Venus", "venus")})
    second = json.dumps({"plan_items": page("Earth", "earth")})
    first_model = ScriptedModel([[assistant_message(first)]])
    second_model = ScriptedModel([[assistant_message(second)]])
    agent = StreamingAgent(
        name="queued-pages",
        model=first_model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )
    other = StreamingAgent(
        name="other-pages",
        model=second_model,
        workspace_root_path=agent.workspace_root,
        skill_root=agent.skill_root,
        skill_name=agent.skill_name,
    )
    if overlap:
        barrier = threading.Barrier(2, timeout=5)
        original_lock = streaming_runtime.file_lock

        @contextmanager
        def synchronized_lock(path: Path) -> Generator[None]:
            if path.name == "plan.lock":
                barrier.wait()
            with original_lock(path):
                yield

        with monkeypatch.context() as patch:
            patch.setattr(streaming_runtime, "file_lock", synchronized_lock)
            await asyncio.gather(
                agent.plan("Create Mercury and Venus pages"),
                other.plan("Create an Earth page"),
            )
    else:
        await agent.plan("Create Mercury and Venus pages")
        await other.plan("Create an Earth page")

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return f"<article>{context.item.abstract}</article>"

    result = await agent.run(executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert {(entry.pageid, entry.item_id) for entry in result.status.renderboard.items} == {
        (pageid, kind) for pageid in range(3) for kind in ("heading", "body")
    }
    assert len(result.status.renderboard.pages) == 3
    assert {page.title for page in result.status.renderboard.pages} == {"Mercury", "Venus", "Earth"}
    first_model.assert_complete()
    second_model.assert_complete()


async def test_new_page_can_reuse_a_title_and_keep_its_components_together(tmp_path: Path) -> None:
    def records(prefix: str) -> str:
        return '{"supersede":[]}\n' + "".join(
            record(
                f"{prefix}-{kind}",
                kind=kind,
                files=(),
                resources=("renderboard",),
                generate_content=True,
                renderboard_operation={
                    "action": "create_item",
                    "pageid": 0,
                    "page_title": "Summary",
                    "item_id": kind,
                    "content": "<p>Summary</p>",
                    "bounds": bounds,
                },
            )
            for kind, bounds in (
                ("heading", {"x": 72, "y": 40, "width": 1136, "height": 112}),
                ("body", {"x": 72, "y": 176, "width": 540, "height": 448}),
            )
        )

    model = ScriptedModel([[assistant_message(records(prefix))] for prefix in ("first", "next")])
    agent = StreamingAgent(
        name="same-title",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return f"<article>{context.item.abstract}</article>"

    first = await agent.run(
        request="Summarize the first section", executor=CallbackExecutor(execute)
    )
    assert first.completed, first.status.run_error
    second = await agent.run(request="Add another summary page", executor=CallbackExecutor(execute))
    assert second.completed, second.status.run_error
    assert {(entry.pageid, entry.item_id) for entry in second.status.renderboard.items} == {
        (pageid, kind) for pageid in range(2) for kind in ("heading", "body")
    }


async def test_followup_updates_item_on_a_page_still_reserved_for_creation(tmp_path: Path) -> None:
    def item_record(identity: str, action: str, **fields: Any) -> str:
        return record(
            identity,
            kind="heading",
            files=(),
            resources=("renderboard",),
            depends_on=("heading",) if action == "update_item" else (),
            generate_content=False,
            renderboard_operation={
                "action": action,
                "pageid": 1,
                "item_id": "heading",
                "content": f"<h1>{identity}</h1>",
                "bounds": {"x": 72, "y": 40, "width": 1136, "height": 112},
                **fields,
            },
        )

    initial = item_record("heading", "create_item", page_title="New subject")
    update = item_record("revised", "update_item")
    model = ScriptedModel(
        [[assistant_message('{"supersede":[]}\n' + entry)] for entry in (initial, update)]
    )
    agent = StreamingAgent(
        name="update-reserved",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
        max_planning_retries=0,
    )
    await agent.plan("Add a new subject")
    await agent.plan("Update the heading of the new subject")

    result = await agent.run()
    assert result.completed, result.status.run_error
    assert [(entry.pageid, entry.item_id) for entry in result.status.renderboard.items] == [
        (1, "heading")
    ]
    updated = result.status.renderboard.items[0]
    assert updated.active_revision == 1
    assert updated.revisions[-1].plan_item_id == "revised"


async def test_renderboard_planner_allocates_from_earlier_queued_pages(tmp_path: Path) -> None:
    def plan(request: str, document: StatusDocument) -> tuple[RenderboardOperation, ...]:
        return (RenderboardOperation(action="create_page", title=request),)

    agent = StreamingAgent(
        name="callback-pages",
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        renderboard_planner=plan,
    )
    await agent.plan("First")
    await agent.plan("Second")

    result = await agent.run()
    assert result.completed, result.status.run_error
    assert {page.pageid: page.title for page in result.status.renderboard.pages if page.pageid} == {
        1: "First",
        2: "Second",
    }


@pytest.mark.parametrize("batch", [False, True])
async def test_titled_item_keeps_its_explicit_page_creation_dependency(
    tmp_path: Path, batch: bool
) -> None:
    page = record(
        "page",
        files=(),
        generate_content=False,
        renderboard_operation={"action": "create_page", "pageid": 1, "title": "Subject"},
    )
    heading = record(
        "heading",
        files=(),
        generate_content=False,
        depends_on=("page",),
        renderboard_operation={
            "action": "create_item",
            "pageid": 1,
            "item_id": "heading",
            "page_title": "Subject",
            "content": "<h1>Subject</h1>",
        },
    )
    proposal = (
        json.dumps({"plan_items": [json.loads(entry)["plan_item"] for entry in (page, heading)]})
        if batch
        else '{"supersede":[]}\n' + page + heading
    )
    model = ScriptedModel([[assistant_message(proposal)]])
    agent = StreamingAgent(
        name="explicit-page",
        model=model,
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        max_planning_retries=0,
    )

    result = await agent.run(request="Create a subject page with a heading")

    assert result.completed, result.status.run_error
    assert [(page.pageid, page.title) for page in result.status.renderboard.pages][1:] == [
        (1, "Subject"),
    ]
    assert [(entry.pageid, entry.item_id) for entry in result.status.renderboard.items] == [
        (1, "heading"),
    ]


async def test_batch_titled_item_listed_before_create_page_keeps_explicit_dependency(
    tmp_path: Path,
) -> None:
    existing = record(
        "intro",
        files=(),
        generate_content=False,
        renderboard_operation={
            "action": "create_item",
            "pageid": 0,
            "item_id": "intro",
            "page_title": "Subject",
            "content": "<p>Intro</p>",
        },
    )
    heading = record(
        "heading",
        files=(),
        generate_content=False,
        depends_on=("page",),
        renderboard_operation={
            "action": "create_item",
            "pageid": 1,
            "item_id": "heading",
            "page_title": "Subject",
            "content": "<h1>Subject</h1>",
        },
    )
    page = record(
        "page",
        files=(),
        generate_content=False,
        renderboard_operation={"action": "create_page", "pageid": 1, "title": "Subject"},
    )
    batch = json.dumps(
        {"plan_items": [json.loads(entry)["plan_item"] for entry in (heading, page)]}
    )
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + existing)],
            [assistant_message(batch)],
        ]
    )
    agent = StreamingAgent(
        name="batch-order-page",
        model=model,
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        max_planning_retries=0,
    )

    first = await agent.run(request="Add intro")
    assert first.completed, first.status.run_error
    second = await agent.run(request="Add a second Subject page")
    assert second.completed, second.status.run_error
    assert [(entry.pageid, entry.item_id) for entry in second.status.renderboard.items] == [
        (0, "intro"),
        (1, "heading"),
    ]


@pytest.mark.parametrize("with_title", [False, True])
async def test_followup_depends_only_on_the_item_that_makes_the_page_available(
    tmp_path: Path,
    with_title: bool,
) -> None:
    def component(identity: str, depends_on: tuple[str, ...] = ()) -> str:
        return record(
            identity,
            files=(),
            generate_content=False,
            depends_on=depends_on,
            renderboard_operation={
                "action": "create_item",
                "pageid": 1,
                "item_id": identity,
                "content": f"<p>{identity}</p>",
                **({"page_title": "Subject"} if with_title else {}),
            },
        )

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + component("heading") + component("body"))],
            [assistant_message('{"supersede":[]}\n' + component("note", ("heading",)))],
        ]
    )
    agent = StreamingAgent(
        name="continue-page",
        model=model,
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        max_planning_retries=0,
    )
    await agent.plan("Add heading and body")
    await agent.plan("Add a note")
    result = await agent.run()

    assert result.completed, result.status.run_error
    assert {(entry.pageid, entry.item_id) for entry in result.status.renderboard.items} == {
        (1, "heading"),
        (1, "body"),
        (1, "note"),
    }


@pytest.mark.parametrize("landed", [False, True])
async def test_active_page_item_identity_is_reserved_before_execution(tmp_path: Path, landed: bool):
    def component(identity: str, item_id: str) -> str:
        return '{"supersede":[]}\n' + record(
            identity,
            files=(),
            generate_content=False,
            renderboard_operation={
                "action": "create_item",
                "pageid": 1,
                "item_id": item_id,
                "content": f"<p>{identity}</p>",
            },
        )

    model = ScriptedModel(
        [
            [assistant_message(component("first", "note"))],
            [assistant_message(component("duplicate", "note"))],
            [assistant_message(component("distinct", "caption"))],
        ]
    )
    agent = StreamingAgent(
        name="active-page",
        model=model,
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        max_planning_retries=0,
    )
    internal_renderboard(agent).create_page(1)
    await agent.plan("Add a note")
    if landed:
        assert (await agent.run()).completed
    with pytest.raises(ValueError, match="Item note.*Page 1"):
        await agent.plan("Add another note under the same Item ID")
    await agent.plan("Add a caption")

    result = await agent.run()
    assert result.completed, result.status.run_error
    assert {(entry.pageid, entry.item_id) for entry in result.status.renderboard.items} == {
        (1, "note"),
        (1, "caption"),
    }


async def test_explicit_item_creation_cannot_claim_another_plans_unbuilt_page(
    tmp_path: Path,
) -> None:
    def records(identity: str, pageid: int) -> str:
        return '{"supersede":[]}\n' + record(
            identity,
            files=(),
            generate_content=False,
            renderboard_operation=RenderboardOperation(
                action="create_item", pageid=pageid, item_id="heading", content="<h1>Page</h1>"
            ),
        )

    model = ScriptedModel(
        [
            [assistant_message(records("first", 1))],
            [assistant_message(records("second", 1))],
            [assistant_message(records("second", 2))],
        ]
    )
    agent = StreamingAgent(
        name="explicit-page-reservation",
        model=model,
        workspace_parent=tmp_path,
        renderboard_mode="multi",
    )
    await agent.plan("Add the first page")
    await agent.plan("Add another page")

    result = await agent.run()
    assert result.completed, result.status.run_error
    # Parallel workers may publish the reserved pages in either completion order.
    assert sorted(entry.pageid for entry in result.status.renderboard.items) == [1, 2]
    assert "Page 1 is reserved" in str(model.calls[-1].input)


async def test_page_creation_without_pageid_allocates_unused_pages(tmp_path: Path) -> None:
    first = record(
        "projectile-page",
        kind="body",
        files=(),
        resources=("renderboard",),
        generate_content=False,
        renderboard_operation={
            "action": "create_page",
            "title": "Projectile motion",
            "abstract": "Projectile motion lesson page",
        },
    )
    second = record(
        "newton-page",
        kind="body",
        files=(),
        resources=("renderboard",),
        generate_content=False,
        renderboard_operation={
            "action": "create_page",
            "title": "Newton's second law",
            "abstract": "Newton's second law lesson page",
        },
    )
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + first + second)]])
    agent = StreamingAgent(
        name="allocated-pages",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    result = await agent.run(request="Teach two separate subjects")

    assert result.completed, result.status.run_error
    assert {page.pageid: page.title for page in result.status.renderboard.pages} == {
        0: "Presentation",
        1: "Projectile motion",
        2: "Newton's second law",
    }
    assert [
        plan.renderboard_operation.pageid
        for plan in result.status.plan_items
        if plan.renderboard_operation is not None
    ] == [1, 2]
    model.assert_complete()


async def test_page_creation_rejects_an_existing_page_identity(tmp_path: Path) -> None:
    duplicate = record(
        "duplicate-root",
        kind="body",
        files=(),
        resources=("renderboard",),
        generate_content=False,
        renderboard_operation={"action": "create_page", "pageid": 0},
    )
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + duplicate)]])
    agent = StreamingAgent(
        name="duplicate-page",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
        max_planning_retries=0,
    )

    with pytest.raises(ValueError, match="cannot create Page 0"):
        await agent.plan("Create another page")
    model.assert_complete()


async def test_page_title_routes_back_to_matching_existing_page(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps(
                        json.loads(
                            record(
                                "solar-heading",
                                kind="heading",
                                files=(),
                                resources=("renderboard",),
                                pageid=0,
                                generate_content=True,
                                renderboard_operation=RenderboardOperation(
                                    action="create_item",
                                    pageid=0,
                                    item_id="solar-heading",
                                    content="<h1>Solar System</h1>",
                                    bounds=ComponentBounds(x=72, y=40, width=1136, height=112),
                                    page_title="Solar System",
                                ),
                            )
                        )
                    )
                    + json.dumps(
                        json.loads(
                            record(
                                "earth-heading",
                                kind="heading",
                                files=(),
                                resources=("renderboard",),
                                pageid=0,
                                generate_content=True,
                                renderboard_operation=RenderboardOperation(
                                    action="create_item",
                                    pageid=0,
                                    item_id="earth-heading",
                                    content="<h1>Earth</h1>",
                                    bounds=ComponentBounds(x=72, y=40, width=1136, height=112),
                                    page_title="Earth",
                                ),
                            )
                        )
                    )
                )
            ],
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps(
                        json.loads(
                            record(
                                "earth-facts",
                                kind="body",
                                files=(),
                                resources=("renderboard",),
                                pageid=0,
                                generate_content=True,
                                renderboard_operation=RenderboardOperation(
                                    action="create_item",
                                    pageid=0,
                                    item_id="earth-facts",
                                    content="<p>Liquid water</p>",
                                    bounds=ComponentBounds(x=72, y=176, width=540, height=448),
                                    page_title="Earth",
                                ),
                            )
                        )
                    )
                )
            ],
        ]
    )
    agent = StreamingAgent(
        name="page-title-reuse",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return f"<article>{context.item.abstract}</article>"

    first = await agent.run(request="Create two slides", executor=CallbackExecutor(execute))
    assert first.completed, first.status.run_error
    second = await agent.run(
        request="Add Earth facts to the Earth slide", executor=CallbackExecutor(execute)
    )

    assert second.completed, second.status.run_error
    facts = next(
        entry for entry in second.status.renderboard.items if entry.item_id == "earth-facts"
    )
    assert facts.pageid == 1
    assert len(second.status.renderboard.pages) == 2
    model.assert_complete()


@pytest.mark.parametrize(
    ("language", "goal", "abstract"),
    [
        ("en", "做一页太阳系幻灯片", "Created the solar system heading"),
        ("zh", "做一份英文 PPT 介绍太阳系", "已创建太阳系标题"),
    ],
)
async def test_slide_language_reaches_workflow_planner_and_html_worker(
    tmp_path: Path, language: str, goal: str, abstract: str
) -> None:
    planned = {
        "id": "heading",
        "kind": "heading",
        "abstract": abstract,
        "instruction": "Show the subject",
        "acceptance": ["The title is visible"],
        "renderboard_operation": {
            "action": "create_item",
            "pageid": 0,
            "item_id": "heading",
            "bounds": {"x": 72, "y": 40, "width": 1136, "height": 112},
            "page_title": "Solar System",
        },
        "generate_content": True,
    }
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": planned}))],
            [assistant_message("<h1>Solar System</h1>")],
        ]
    )
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    try:
        session = await service.create_session("live-slides")
        example = cast(Any, service)._sessions[session.session_id].example
        example.initialize().model = model
        slides = example.build_workflow()
        contexts: list[WorkflowContext] = []

        class ObserveSlides(RoutedWorkflow):
            async def select(self, context: WorkflowContext) -> Workflow:
                contexts.append(context)
                return slides

        example.build_workflow = ObserveSlides
        await service.delegate(session.session_id, goal, conversation_language=language)
        await asyncio.wait_for(service.wait_idle(session.session_id), 5)
        assert contexts[0].conversation_language == language
        assert contexts[0].goal == goal
        model.assert_complete()
        for call, key in zip(model.calls, ("request", "original_request"), strict=True):
            content = call.input if isinstance(call.input, str) else call.input[0]["content"]
            payload = json.loads(content)
            assert payload["conversation_language"] == language
            assert payload[key] == goal
            instructions = call.system_instructions or ""
            assert "conversation_language" in instructions and "abstract" in instructions
            assert "explicitly" in instructions and "translation" in instructions
        status = await service.status(session.session_id)
        assert status.plan_items[0].abstract == abstract
        assert status.renderboard.pages[0].title == "Solar System"
        assert status.plan_items[0].status == "done", status.run_error
    finally:
        await service.close()


async def test_text_worker_uses_its_own_delegation_language(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("first", files=()))],
            [assistant_message("Done.")],
            [assistant_message('{"supersede":[]}\n' + record("second", files=()))],
            [assistant_message("已完成。")],
        ]
    )
    agent = StreamingAgent(name="text", model=model, workspace_parent=tmp_path)
    for language in ("en", None):
        result = await agent.run(request="完成任务", conversation_language=language)
        assert result.completed
        for call in model.calls[-2:]:
            content = call.input if isinstance(call.input, str) else call.input[0]["content"]
            assert json.loads(content)["conversation_language"] == language
            assert "conversation_language" in (call.system_instructions or "")
    model.assert_complete()


async def test_skill_contract_guides_planning_worker_and_published_item(tmp_path: Path) -> None:
    planned = {
        "id": "diagram",
        "kind": "diagram",
        "abstract": "Shows an orbital path",
        "instruction": "Draw an orbit.",
        "acceptance": ["The path is visible"],
        "renderboard_operation": {
            "action": "create_item",
            "pageid": 0,
            "item_id": "diagram",
            "content": "<canvas></canvas>",
            "bounds": {"x": 16, "y": 104, "width": 832, "height": 488},
        },
        "generate_content": True,
    }

    def generate(call: ModelCall) -> Any:
        assert '"assigned_item_kind"' in str(call.input)
        assert '"kind": "diagram"' in str(call.input)
        assert "one chart or diagram" in str(call.input)
        return [assistant_message('<svg aria-label="Orbit"><circle r="10" cx="20" cy="20"/></svg>')]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": planned}))],
            ModelStep.respond(generate),
        ]
    )
    agent = StreamingAgent(
        name="contract",
        model=model,
        workspace_parent=tmp_path,
        skill_root=Path(__file__).resolve().parents[1] / "skills",
        skill_name="live-slides",
    )
    result = await agent.run(request="画一个轨道图")

    assert result.completed, result.status.run_error
    system = model.calls[0].system_instructions or ""
    assert '"item_contract"' in system
    assert '"revision": "One revision is one complete rendered diagram' in str(system)
    assert '"abstract": "State what the diagram depicts' in system
    snapshot = parse_status(agent.status_path.read_text())
    item_status = next(entry for entry in snapshot.items if entry.id == "renderboard:0:diagram")
    assert item_status.contract_kind == "diagram"
    assert 'aria-label="Orbit"' in (item_status.revisions[-1].content or "")
    model.assert_complete()


async def test_planner_inherits_explicit_agent_reasoning(tmp_path: Path) -> None:
    answer = record("reply", kind="answer", files=(), abstract="The answer is four.")
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + answer)]])
    agent = StreamingAgent(
        name="reasoning",
        model=model,
        model_settings=ModelSettings(reasoning=Reasoning(effort="low")),
        workspace_parent=tmp_path,
    )
    await agent.plan("Answer directly")
    assert model.calls
    assert model.calls[0].model_settings.reasoning is not None
    assert model.calls[0].model_settings.reasoning.effort == "low"
    model.assert_complete()


async def test_skill_contract_rejects_unknown_kind_and_requires_explicit_abstract(
    tmp_path: Path,
) -> None:
    invalid_kind = {
        "id": "arena",
        "kind": "function",
        "abstract": "Created an arena",
        "instruction": "Build an arena",
    }
    missing_abstract = {
        "id": "arena",
        "kind": "diagram",
        "title": "Arena",
        "instruction": "Build an arena",
    }
    for proposal, message in (
        (invalid_kind, "outside the Skill Item contract"),
        (missing_abstract, "explicit abstract"),
    ):
        response = assistant_message('{"supersede":[]}\n' + json.dumps({"plan_item": proposal}))
        agent = StreamingAgent(
            name="contract-error",
            model=ScriptedModel([[response], [response]]),
            workspace_parent=tmp_path,
            skill_root=Path(__file__).resolve().parents[1] / "skills",
            skill_name="live-slides",
            max_planning_retries=0,
        )
        with pytest.raises(ValueError, match=message):
            await agent.plan("Build a game")


@pytest.mark.parametrize("keep_alive", [False, True])
async def test_exhausted_planning_drains_admitted_work(tmp_path: Path, keep_alive: bool) -> None:
    started = asyncio.Event()
    retry_requested = asyncio.Event()
    malformed = '{"plan_item":'

    async def reject(call: ModelCall) -> Any:
        await started.wait()
        retry_requested.set()
        return [assistant_message(malformed)]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("arena") + malformed)],
            ModelStep.respond(reject),
        ]
    )
    agent = StreamingAgent(
        name="drain",
        model=model,
        workspace_parent=tmp_path,
        max_planning_retries=1,
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        started.set()
        await retry_requested.wait()
        await asyncio.sleep(0.05)
        return "Completed independently of the rejected plan"

    async def consume() -> None:
        async for _ in agent.run_streamed(
            request="Build the game", executor=CallbackExecutor(execute), keep_alive=keep_alive
        ):
            pass

    with pytest.raises(ValueError, match="incomplete JSON"):
        await asyncio.wait_for(consume(), 5)
    status = agent.read_status()
    assert status.run_state == "failed"
    assert status.request_history[-1].state == "failed"
    assert status.plan_items[0].status == "done"
    assert status.plan_items[0].attempts == 1
    assert not status.plan_items[0].requires_retry
    assert status.errors[-1].phase == "planning"
    assert "incomplete JSON" in status.errors[-1].message
    model.assert_complete()


async def test_plan_record_normalizer_expands_domain_records(tmp_path: Path) -> None:
    """A workflow-owned normalizer turns one compact domain record into standard PlanItems."""

    def normalize(value: Any, document: Any) -> list[Any]:
        compact = cast("dict[str, Any]", value) if isinstance(value, dict) else {}
        if "module" not in compact:
            return [value]
        name = str(compact["module"])
        return [
            json.loads(record(name, files=(), instruction=f"Write {name}")),
            json.loads(record(f"{name}-tests", files=(), instruction=f"Test {name}")),
        ]

    model = ScriptedModel([[assistant_message('{"supersede":[]}\n{"module":"parser"}\n')]])
    agent = StreamingAgent(
        name="normalized-records",
        model=model,
        workspace_parent=tmp_path,
        plan_record_normalizer=normalize,
        plan_record_schema={"format": "NDJSON", "domain_record": {"module": "name"}},
    )

    document = await agent.plan("Build a parser")

    assert [entry.id for entry in document.plan_items] == ["parser", "parser-tests"]
    system_prompt = str(model.calls[0].system_instructions)
    assert '"domain_record": {"module": "name"}' in system_prompt
    assert '"work_record"' not in system_prompt
    model.assert_complete()


async def test_plan_record_normalizer_error_enters_bounded_correction(tmp_path: Path) -> None:
    def normalize(value: Any, document: Any) -> list[Any]:
        compact = cast("dict[str, Any]", value) if isinstance(value, dict) else {}
        if compact.get("module") == "":
            raise ValueError("module requires a name")
        if "module" in compact:
            return [json.loads(record(str(compact["module"]), files=(), instruction="Write it"))]
        return [value]

    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n{"module":""}\n')],
            [assistant_message('{"supersede":[]}\n{"module":"lexer"}\n')],
        ]
    )
    agent = StreamingAgent(
        name="normalized-correction",
        model=model,
        workspace_parent=tmp_path,
        plan_record_normalizer=normalize,
    )

    document = await agent.plan("Build a lexer")

    assert [entry.id for entry in document.plan_items] == ["lexer"]
    assert "module requires a name" in str(model.calls[1].input)
    model.assert_complete()


async def test_a_skill_whose_items_never_touch_files_takes_no_file_orders_from_the_request(
    tmp_path: Path,
) -> None:
    """Talking about reading or saving a file is not an order to read or save one."""
    request = "讲讲怎么读取文件内容，再讲怎么把结果保存到 notes.md"
    plan = '{"supersede":[]}\n' + record("explain")

    def asked(model: ScriptedModel) -> dict[str, Any]:
        sent = model.calls[0].input
        content = sent if isinstance(sent, str) else sent[0]["content"]
        return json.loads(content)["request_requirements"]

    def session(name: str, **options: Any) -> tuple[StreamingAgent, ScriptedModel]:
        model = ScriptedModel([[assistant_message(plan)] for _ in range(12)])
        agent = StreamingAgent(name=name, model=model, workspace_parent=tmp_path / name, **options)
        return agent, model

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "explained"

    held, model = session("held")
    with pytest.raises(ValueError, match="requested output files: notes.md"):
        await held.run(request=request, executor=CallbackExecutor(execute))
    assert asked(model) == {"explicit_output_files": ["notes.md"], "source_evidence": True}

    free, model = session("free", request_names_files=False)
    result = await free.run(request=request, executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    assert asked(model) == {"explicit_output_files": [], "source_evidence": False}


async def test_renderboard_items_on_one_page_run_sequentially(tmp_path: Path) -> None:
    agent = StreamingAgent(
        name="same-page-order",
        model=ScriptedModel([]),
        workspace_parent=tmp_path,
        max_concurrency=2,
    )
    add_plan(
        internal_session(agent),
        [
            item(
                "heading",
                files=(),
                resources=("renderboard",),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=0,
                    item_id="heading",
                    content="<div>placeholder</div>",
                ),
            ),
            item(
                "chart",
                files=(),
                resources=("renderboard",),
                generate_content=True,
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=0,
                    item_id="chart",
                    content="<div>placeholder</div>",
                ),
            ),
        ],
    )
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "heading":
            first_started.set()
            await release_first.wait()
            return "<h1>Profit</h1>"
        second_started.set()
        heading = next(
            entry
            for entry in context.session.snapshot().renderboard.items
            if entry.item_id == "heading"
        )
        assert (context.session.root / heading.html_path).read_text() == "<h1>Profit</h1>"
        return "<svg><title>Profit</title></svg>"

    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        try:
            await asyncio.wait_for(first_started.wait(), 5)
        except TimeoutError:
            result = await task
            pytest.fail(
                f"work did not start: {result.status.run_error}; {result.status.plan_items}"
            )
        await asyncio.sleep(0.05)
        assert not second_started.is_set()
    finally:
        release_first.set()
    result = await asyncio.wait_for(task, 5)

    assert result.completed, result.status.run_error
    assert second_started.is_set()


async def test_planning_retries_only_for_max_output_tokens_and_fails_on_content_filter(
    tmp_path: Path,
) -> None:
    from openai.types.responses import Response, ResponseIncompleteEvent
    from openai.types.responses.response import IncompleteDetails

    from interax_work.exceptions import ModelBehaviorError

    class IncompletePlanner(ScriptedModel):
        def __init__(self, reason: Literal["max_output_tokens", "content_filter"]) -> None:
            super().__init__([[assistant_message('{"supersede":[]}\n' + record("step-2"))]])
            self.reason: Literal["max_output_tokens", "content_filter"] = reason
            self.stream_calls = 0

        async def stream_response(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[TResponseStreamEvent]:
            self.stream_calls += 1
            if self.stream_calls == 1:
                yield ResponseTextDeltaEvent(
                    content_index=0,
                    delta='{"supersede":[]}\n' + record("step-1"),
                    item_id="msg-1",
                    logprobs=[],
                    output_index=0,
                    sequence_number=0,
                    type="response.output_text.delta",
                )
                response = Response(
                    id="resp-plan-inc",
                    created_at=0,
                    model="test-model",
                    object="response",
                    output=[],
                    parallel_tool_calls=False,
                    tool_choice="none",
                    tools=[],
                    status="incomplete",
                    incomplete_details=IncompleteDetails(reason=self.reason),
                )
                yield ResponseIncompleteEvent(
                    type="response.incomplete",
                    response=response,
                    sequence_number=1,
                )
                return
            async for event in super().stream_response(*args, **kwargs):
                yield event

    # max_output_tokens continues and admits remaining items.
    token_model = IncompletePlanner("max_output_tokens")
    token_agent = StreamingAgent(
        name="plan-max-tokens",
        model=token_model,
        workspace_parent=tmp_path / "tokens",
        max_planning_retries=2,
    )
    document = await token_agent.plan("Create two steps")
    assert token_model.stream_calls == 2
    assert [entry.id for entry in document.plan_items] == ["step-1", "step-2"]

    # content_filter does not retry and surfaces the terminal ModelBehaviorError immediately.
    filter_model = IncompletePlanner("content_filter")
    filter_agent = StreamingAgent(
        name="plan-content-filter",
        model=filter_model,
        workspace_parent=tmp_path / "filter",
        max_planning_retries=2,
    )
    with pytest.raises(ModelBehaviorError, match="content_filter"):
        await filter_agent.plan("Create two steps")
    assert filter_model.stream_calls == 1


async def test_planning_chatcmpl_content_filter_does_not_retry(tmp_path: Path) -> None:
    from openai import AsyncOpenAI

    from interax_work.exceptions import ModelBehaviorError
    from interax_work.models.openai_chatcompletions import OpenAIChatCompletionsModel

    seen_requests = 0

    async def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal seen_requests
        seen_requests += 1
        chunks: list[dict[str, Any]] = [
            {
                "id": "chat-plan-cf",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": '{"supersede":[]}\n' + record("step-1"),
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chat-plan-cf",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}],
            },
        ]
        payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=payload + "data: [DONE]\n\n",
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="gateway-model", openai_client=client)
        agent = StreamingAgent(
            name="plan-chatcmpl-content-filter",
            model=model,
            workspace_parent=tmp_path,
            max_planning_retries=2,
        )
        with pytest.raises(ModelBehaviorError, match="content_filter"):
            await agent.plan("Create two steps")

    assert seen_requests == 1
