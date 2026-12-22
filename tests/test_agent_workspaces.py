from __future__ import annotations

import asyncio
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from interax_work import StreamingAgent, TaskContext
from interax_work.session import CodingSession
from interax_work.streaming import EventEmitter
from interax_work.testing import ScriptedModel, assistant_message, function_call

from .helpers import (
    CallbackExecutor,
    add_plan,
    attach_session,
    create_session,
    internal_session,
    item,
)


def test_instances_create_isolated_workspaces_without_managing_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    framework = tmp_path / "framework"
    framework.mkdir()
    guide = framework / "README.md"
    guide.write_bytes(b"# SDK source\r\n")
    monkeypatch.chdir(framework)
    parent = tmp_path / "workspaces"
    first = StreamingAgent(name="same-name", workspace_parent=parent)
    second = StreamingAgent(name="same-name", workspace_parent=parent)
    assert first.workspace_root != second.workspace_root
    assert first.read_status().session_id != second.read_status().session_id
    for agent in (first, second):
        assert agent.workspace_root.parent == parent
        assert (agent.workspace_root / "STATUS.md").is_file()
        assert (agent.workspace_root / "README.md").is_file()
    assert guide.read_bytes() == b"# SDK source\r\n"
    assert sorted(path.name for path in framework.iterdir()) == ["README.md"]
    assert not (parent / "STATUS.md").exists()
    assert not (parent / "README.md").exists()


def test_default_workspace_is_not_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    agent = StreamingAgent(name="default")
    assert agent.workspace_root != tmp_path
    assert (agent.workspace_root / "STATUS.md").is_file()
    assert not list(tmp_path.iterdir())


def test_agent_exposes_status_observation_without_mutation_handles(tmp_path: Path) -> None:
    agent = StreamingAgent(name="boundary", workspace_parent=tmp_path)
    status_reader = agent.status_path
    assert str(status_reader) == str(agent.workspace_root / "STATUS.md")
    assert status_reader.read().session_id == agent.read_status().session_id
    assert not hasattr(status_reader, "write_text")
    assert not hasattr(status_reader, "unlink")
    assert not hasattr(status_reader, "write_bytes")
    assert not hasattr(status_reader, "write_text")
    assert not hasattr(agent, "session")
    assert not hasattr(agent, "renderboard")
    assert "session" not in inspect.signature(agent.run).parameters
    assert "session" not in inspect.signature(agent.run_streamed).parameters
    assert "session" not in inspect.signature(agent.plan).parameters
    assert "session" not in inspect.signature(agent.plan_streamed).parameters


def test_public_clone_allocates_a_new_workspace(tmp_path: Path) -> None:
    original = StreamingAgent(name="original", workspace_parent=tmp_path)
    cloned = original.clone(name="cloned")
    assert isinstance(cloned, StreamingAgent)
    assert cloned.workspace_root != original.workspace_root
    add_plan(internal_session(original), [item("only-original")])
    assert not cloned.read_status().plan_items


async def test_default_runs_keep_identical_task_ids_and_paths_isolated(tmp_path: Path) -> None:
    first = StreamingAgent(name="first", workspace_parent=tmp_path)
    second = StreamingAgent(name="second", workspace_parent=tmp_path)
    for agent in (first, second):
        add_plan(internal_session(agent), [item("value")])

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        context.workspace.write_file("value.py", str(context.application_context))
        return "done"

    results = await asyncio.gather(
        first.run(context="first", executor=CallbackExecutor(execute)),
        second.run(context="second", executor=CallbackExecutor(execute)),
    )
    assert all(result.completed for result in results)
    assert (first.workspace_root / "value.py").read_text() == "first"
    assert (second.workspace_root / "value.py").read_text() == "second"
    assert not (tmp_path / "STATUS.md").exists()


async def test_native_workers_use_owned_workspace_without_allocating_more(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "write_file",
                    {"path": "value.py", "content": "value = 7\n"},
                    call_id="write-value",
                )
            ],
            [assistant_message("Written")],
        ]
    )
    agent = StreamingAgent(name="native", model=model, workspace_parent=tmp_path)
    add_plan(internal_session(agent), [item("value")])
    assert (await agent.run()).completed
    assert (agent.workspace_root / "value.py").read_text() == "value = 7\n"
    assert list(tmp_path.iterdir()) == [agent.workspace_root]


async def test_agent_keeps_status_with_its_owned_session(tmp_path: Path) -> None:
    existing = create_session(tmp_path / "existing", plan_items=[item("value")])
    agent = StreamingAgent(name="resume", workspace_parent=tmp_path / "owned")

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        context.workspace.write_file("value.py", "resumed\n")
        return "done"

    attach_session(agent, existing)
    assert (await agent.run(executor=CallbackExecutor(execute))).completed
    assert agent.read_status().plan_items[0].status == "done"
    assert (agent.workspace_root / "value.py").read_text() == "resumed\n"


def test_index_script_requires_an_explicit_existing_workspace(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "environment" / "update_indexes.py"
    python_executable = str(Path(sys.executable).absolute())
    missing = subprocess.run(
        [python_executable, str(script)], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert missing.returncode == 2
    assert not list(tmp_path.iterdir())
    session = CodingSession.create(tmp_path / "workspace")
    (session.root / "new.py").write_text("value = 1\n")
    completed = subprocess.run(
        [python_executable, str(script), str(session.root)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert '"new.py"' in (session.root / "README.md").read_text()
    assert not (tmp_path / "STATUS.md").exists()
