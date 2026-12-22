from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from interax_work import (
    CodingAgent,
    FileRef,
    RenderboardOperation,
    SessionAgent,
    StreamingAgent,
    TaskContext,
)
from interax_work.streaming import EventEmitter
from interax_work.testing import ScriptedModel, assistant_message, function_call

from .helpers import CallbackExecutor, add_plan, internal_session, item
from .test_planning_stream import PausedPlanner


@pytest.mark.parametrize("agent_class", [StreamingAgent, CodingAgent])
@pytest.mark.parametrize("reopen", [False, True])
async def test_session_creates_board_for_later_visual_request(
    tmp_path: Path, agent_class: type[SessionAgent], reopen: bool
) -> None:
    visual = item(
        "render-letter",
        files=(FileRef(path="letter.md", access="read"),),
        resources=("renderboard",),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="letter", content="<p>排版中</p>"
        ),
    )
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + answer_record())],
            [
                assistant_message(
                    '{"supersede":[]}\n' + json.dumps({"plan_item": visual.model_dump(mode="json")})
                )
            ],
            [assistant_message('{"supersede":[]}\n' + answer_record(id="after-render"))],
        ]
    )
    agent = agent_class(name="adaptive", model=model, workspace_parent=tmp_path)
    await agent.run(request="6 × 7 是多少？")
    (agent.workspace_root / "letter.md").write_text("入党申请书\n我志愿加入中国共产党。")
    assert not agent.read_status().renderboard.enabled
    assert not (agent.workspace_root / "renderboard").exists()
    if reopen:
        agent = agent_class(name="adaptive", model=model, workspace_root_path=agent.workspace_root)

    async def render(context: TaskContext, emit: EventEmitter) -> str:
        assert FileRef(path="letter.md", access="read") in context.item.files
        assert agent.read_status().renderboard.enabled
        assert len(agent.read_status().renderboard.pages) == 1
        return "<article><h1>入党申请书</h1><p>我志愿加入中国共产党。</p></article>"

    result = await agent.run(request="把入党申请书渲染出来", executor=CallbackExecutor(render))
    assert result.completed, result.status.run_error
    board = result.status.renderboard
    assert board.enabled and len(board.pages) == len(board.items) == 1
    assert "我志愿加入" in (agent.workspace_root / board.items[0].html_path).read_text()
    await agent.run(request="6 × 7 是多少？")
    assert agent.read_status().renderboard == board
    revision = await agent.restore_item(0, "letter", board.items[0].active_revision)
    assert revision > board.items[0].active_revision
    restored = agent.read_status().renderboard
    reopened = agent_class(name="adaptive", model=model, workspace_root_path=agent.workspace_root)
    assert reopened.read_status().renderboard == restored
    cloned = reopened.clone(name="fresh")
    assert not cloned.read_status().renderboard.enabled
    assert not (cloned.workspace_root / "renderboard").exists()
    model.assert_complete()


async def test_concurrent_first_visual_operations_share_board(tmp_path: Path) -> None:
    agent = StreamingAgent(name="parallel", workspace_parent=tmp_path)
    await asyncio.gather(
        *(
            cast(Any, agent)._apply_renderboard_operation(
                RenderboardOperation(
                    action="create_item", pageid=0, item_id=identity, content=f"<p>{identity}</p>"
                )
            )
            for identity in ("first", "second", "third", "fourth")
        )
    )
    board = agent.read_status().renderboard
    assert len(board.pages) == 1
    assert {entry.item_id for entry in board.items} == {"first", "second", "third", "fourth"}
    assert all(len(entry.revisions) == 1 for entry in board.items)


async def test_visual_worker_receives_declared_source_lines(tmp_path: Path) -> None:
    visual = item(
        "render-file",
        files=(FileRef(path="letter.md", access="read", start_line=2, end_line=3),),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="letter", content="<p>排版中</p>"
        ),
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n' + json.dumps({"plan_item": visual.model_dump(mode="json")})
                )
            ],
            [assistant_message("<article>申请书正文</article>")],
        ]
    )
    agent = StreamingAgent(name="source", model=model, workspace_parent=tmp_path)
    (agent.workspace_root / "letter.md").write_text("前文\n申请书正文\n末段\n后文\n")
    result = await agent.run(request="渲染声明的申请书正文")
    assert result.completed, result.status.run_error
    worker = json.loads(model.calls[1].input[0]["content"])
    assert worker["source_files"] == {"letter.md": "申请书正文\n末段\n"}
    assert worker["original_request"] == "渲染声明的申请书正文"
    assert not model.calls[1].tools
    assert model.calls[1].model_settings.tool_choice == "none"
    model.assert_complete()


@pytest.mark.parametrize("agent_class", [StreamingAgent, CodingAgent])
async def test_worker_receives_full_original_delegation(
    tmp_path: Path, agent_class: type[SessionAgent]
) -> None:
    task = item("save-letter", instruction="保存申请书原文", kind="docs")
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n' + json.dumps({"plan_item": task.model_dump(mode="json")})
                )
            ],
            [assistant_message("已处理原文")],
        ]
    )
    agent = agent_class(name="original", model=model, workspace_parent=tmp_path)
    request = "保存以下原文：\n申请人：【姓名】\n独属于本次委托的完整正文。"
    result = await agent.run(request=request)
    assert result.completed, result.status.run_error
    worker = json.loads(model.calls[1].input[0]["content"])
    assert worker["original_request"] == request
    assert request not in worker["atomic_plan_item"]["instruction"]
    model.assert_complete()


@pytest.mark.parametrize("access", ["write", "delete"])
def test_visual_plan_sources_require_read_access(access: str) -> None:
    with pytest.raises(ValidationError, match="read-only source files"):
        item(
            "visual",
            files=({"path": "letter.md", "access": access},),
            renderboard_operation=RenderboardOperation(
                action="create_item", pageid=0, item_id="letter", content="<p>letter</p>"
            ),
        )


async def test_read_only_worker_inspects_original_document_with_scoped_tools(
    tmp_path: Path,
) -> None:
    task = item(
        "verify-letter",
        kind="docs",
        instruction="检查文档，报告需要修正的格式。",
        files=(FileRef(path="letter.md", access="read"),),
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n' + json.dumps({"plan_item": task.model_dump(mode="json")})
                )
            ],
            [function_call("read_file", {"path": "letter.md"}, call_id="read-letter")],
            [assistant_message("原文已保存，建议增加段落空行。")],
        ]
    )
    agent = CodingAgent(name="inspect-original", model=model, workspace_parent=tmp_path)
    source = "# 申请书\n申请人：【姓名】\n"
    path = agent.workspace_root / "letter.md"
    path.write_text(source)
    result = await agent.run(request="写申请书，并检查 Markdown 格式。")
    assert result.completed, result.status.run_error
    assert path.read_text() == source
    names = {tool.name for tool in model.calls[1].tools}
    assert "read_file" in names
    assert names.isdisjoint({"write_file", "edit_file", "delete_file"})
    worker_input = model.calls[2].input
    assert isinstance(worker_input, list)
    assert any(
        entry.get("type") == "function_call_output" and entry.get("output") == source
        for entry in cast(list[dict[str, Any]], worker_input)
    )
    assert "建议增加段落空行" in result.status.plan_items[0].abstract
    model.assert_complete()


def answer_record(**changes: Any) -> str:
    return (
        json.dumps(
            {
                "plan_item": {
                    "id": "answer",
                    "kind": "answer",
                    "title": "回答",
                    "abstract": "6 × 7 = 42。",
                    **changes,
                }
            }
        )
        + "\n"
    )


@pytest.mark.parametrize("agent_class", [StreamingAgent, CodingAgent])
async def test_direct_answer_uses_one_call_and_preserves_board(
    tmp_path: Path, agent_class: type[StreamingAgent] | type[CodingAgent]
) -> None:
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + answer_record())]])
    agent = agent_class(name="adaptive", model=model, workspace_parent=tmp_path)
    before = agent.read_status().renderboard

    async def unexpected(context: TaskContext, emit: EventEmitter) -> str:
        raise AssertionError("Direct answer invoked a worker")

    events = [
        event
        async for event in agent.run_streamed(
            request="6 × 7 是多少？", executor=CallbackExecutor(unexpected)
        )
    ]
    document = agent.read_status()
    assert document.run_state == "completed"
    assert document.plan_items[0].abstract == "6 × 7 = 42。"
    assert document.plan_items[0].status == "done"
    assert document.renderboard == before
    assert len(model.calls) == 1
    order = [event.type for event in events]
    assert order.index("plan_started") < order.index("plan_done")
    if agent_class is CodingAgent:
        assert order.index("planning_finished") < order.index("plan_started")
    model.assert_complete()


async def test_answer_visible_while_planning_stream_is_open(tmp_path: Path) -> None:
    model = PausedPlanner('{"supersede":[]}\n' + answer_record(), "")
    agent = StreamingAgent(name="stream-answer", model=model, workspace_parent=tmp_path)
    answered = asyncio.Event()

    async def consume() -> None:
        async for event in agent.run_streamed(request="给出答案"):
            if event.type == "plan_done":
                answered.set()

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(answered.wait(), 5)
        assert not task.done()
        assert agent.read_status().plan_items[0].abstract == "6 × 7 = 42。"
        assert "6 × 7 = 42。" in (agent.workspace_root / "STATUS.md").read_text()
    finally:
        model.release.set()
        await asyncio.wait_for(task, 5)


@pytest.mark.parametrize(
    "changes",
    [
        {"files": [{"path": "answer.py", "access": "write"}]},
        {"resources": ["workspace"]},
        {
            "renderboard_operation": {
                "action": "create_item",
                "pageid": 0,
                "item_id": "scene",
                "content": "<p>answer</p>",
            }
        },
    ],
)
def test_direct_answer_rejects_operations(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="Direct answers"):
        item("answer", **{"kind": "answer", "files": (), **changes})


async def test_mixed_answer_and_dependent_explanation(tmp_path: Path) -> None:
    visual = item(
        "visual",
        files=(),
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="scene", content="<p>42</p>"
        ),
    )
    explanation = item("explanation", kind="docs", files=(), depends_on=("visual",))
    payload = (
        '{"supersede":[]}\n'
        + answer_record()
        + json.dumps({"plan_item": visual.model_dump(mode="json")})
        + "\n"
        + json.dumps({"plan_item": explanation.model_dump(mode="json")})
    )
    model = ScriptedModel([[assistant_message(payload)]])
    agent = StreamingAgent(name="mixed", model=model, workspace_parent=tmp_path)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        visual_status = next(
            entry for entry in agent.read_status().plan_items if entry.id == "visual"
        )
        assert visual_status.status == "done"
        return "当前画面已显示 42。"

    await agent.run(request="回答并展示，再解释结果", executor=CallbackExecutor(execute))
    assert executed == ["explanation"]
    assert all(entry.status == "done" for entry in agent.read_status().plan_items)
    assert agent.read_status().plan_items[-1].abstract == "当前画面已显示 42。"


async def test_planning_retains_semantics_and_omits_generated_duplicates(tmp_path: Path) -> None:
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n' + answer_record())]])
    agent = StreamingAgent(name="context", model=model, workspace_parent=tmp_path)
    add_plan(
        internal_session(agent),
        [
            item(
                "old",
                abstract="Previous actual answer",
                files=(),
                renderboard_operation=RenderboardOperation(
                    action="create_item", pageid=0, item_id="old", content="duplicate-html"
                ),
            )
        ],
    )
    session = internal_session(agent)
    session.start_item("old")
    session.update_item(
        "old",
        expected="processing",
        status="done",
        result="duplicate-result",
        progress="duplicate-progress",
    )
    await agent.run(request="What happened previously?")
    context = str(model.calls[0].input)
    assert "Previous actual answer" in context
    assert "duplicate-result" not in context
    assert "duplicate-progress" not in context
    assert "duplicate-html" not in context
