"""Parent-owned, isolated CodingAgent work with explicit file handoff."""

from __future__ import annotations

import asyncio
import json
from typing import Literal

from .plans import ChildAgentStatus, project_path
from .run_context import RunContextWrapper
from .status import atomic_write, file_lock
from .streaming import EventEmitter, SessionAgent
from .tool import FunctionTool, function_tool
from .workspace import TaskContext


def _delegation_tool_error(_context: object, error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


async def delegate_coding_task(
    parent: SessionAgent,
    context: TaskContext,
    goal: str,
    *,
    input_files: tuple[str, ...] = (),
    output_files: tuple[str, ...] = (),
    emit: EventEmitter | None = None,
) -> str:
    """Solve a child task and import selected text files through parent workspace permissions."""
    if context.session is not parent._session or parent.child_depth >= parent.max_child_depth:
        raise ValueError("Child work requires the owning parent context and available depth")
    if not goal.strip():
        raise ValueError("Child work requires a goal")
    declared_writes = {
        reference.path for reference in context.item.files if reference.access == "write"
    }
    for path in output_files:
        normalized = project_path(path)
        if normalized not in declared_writes:
            raise PermissionError(
                f"Child output {normalized} requires write access in the owning PlanItem files"
            )
    inputs = {project_path(path): context.workspace.read_file(path) for path in input_files}
    baseline: dict[str, str | None] = {}
    for path in output_files:
        target = context.workspace._path(path, "write")
        baseline[path] = target.read_text(encoding="utf-8") if target.exists() else None
    child = parent.create_child_agent(
        name=f"{parent.name} / {context.item.title}",
        workspace_parent=parent.workspace_root / ".interax" / "children",
        instructions=(
            "Complete the delegated task in this isolated workspace. Inspect copied input files. "
            "Return the actual answer and evidence. Deliver requested output files at these paths: "
            + json.dumps(list(output_files))
            + ". The owning Agent automatically writes STATUS.md and task state. "
            "Declare every output path in the child PlanItem files with write access. "
            "Plan and edit those files; report evidence in the final answer. "
            "Use the declared worker tools for verification and describe the method used."
        ),
    )
    child.required_output_files = tuple(project_path(path) for path in output_files)
    identity = child.read_status().session_id
    record = ChildAgentStatus(
        session_id=identity,
        name=child.name,
        plan_item_id=context.item.id,
        status_path=(child.workspace_root / "STATUS.md")
        .relative_to(parent.workspace_root)
        .as_posix(),
        abstract=goal.strip()[: parent.answer_max_chars],
    )
    parent._session.store.update(lambda doc: {"child_agents": (*doc.child_agents, record)})

    def finish(state: Literal["completed", "failed", "cancelled"], abstract: str) -> None:
        parent._session.store.update(
            lambda doc: {
                "child_agents": tuple(
                    entry.model_copy(update={"state": state, "abstract": abstract})
                    if entry.session_id == identity
                    else entry
                    for entry in doc.child_agents
                )
            }
        )

    try:
        for path, content in inputs.items():
            atomic_write(child.workspace_root / path, content)
        child._session.refresh_index()
        stream = child.run_streamed(request=goal)
        try:
            async for event in stream:
                if emit is not None:
                    await emit("child_event", {"session_id": identity, "type": event.type}, None)
        finally:
            await stream.aclose()
        status = child.read_status()
        if status.run_state != "completed":
            raise RuntimeError(f"Child task {identity} failed before import: {status.run_error}")
        await child.wait_for_pending_file_operations()
        outputs: dict[str, str] = {}
        for path in output_files:
            target = child.workspace_root / path
            if not target.resolve().is_relative_to(child.workspace_root) or any(
                current.is_symlink() for current in (target, *target.parents)
            ):
                raise ValueError("Child outputs require regular workspace paths")
            outputs[path] = target.read_text(encoding="utf-8")

        def import_outputs() -> None:
            with file_lock(parent.workspace_root / ".interax" / "child-import.lock"):
                for path, before in baseline.items():
                    target = context.workspace._path(path, "write")
                    current = target.read_text(encoding="utf-8") if target.exists() else None
                    if current != before:
                        raise ValueError(f"Parent file changed during child work: {path}")
                for path, content in outputs.items():
                    context.workspace.write_file(path, content)

        await context.run_file_operation(import_outputs)
        answer = "\n".join(item.abstract for item in status.plan_items if item.status == "done")
        finish("completed", (answer or goal)[: parent.answer_max_chars])
        return json.dumps({"session_id": identity, "answer": answer, "files": list(outputs)})
    except asyncio.CancelledError:
        finish("cancelled", "Child task cancelled by its parent")
        raise
    except Exception:
        finish("failed", "Child task requires attention")
        raise


def coding_delegate_tool(parent: SessionAgent, emit: EventEmitter) -> FunctionTool:
    @function_tool(failure_error_function=_delegation_tool_error)
    async def delegate_coding_task_tool(
        wrapper: RunContextWrapper[TaskContext],
        goal: str,
        input_files: list[str],
        output_files: list[str],
    ) -> str:
        """Delegate substantial work to an isolated CodingAgent and import declared output files.

        Every output file must already be declared with write access in this PlanItem.
        """
        missing = [
            path
            for path in output_files
            if not any(
                reference.path == project_path(path) and reference.access == "write"
                for reference in wrapper.context.item.files
            )
        ]
        if missing:
            raise PermissionError(
                "Child output requires write access in the owning PlanItem files: "
                + ", ".join(missing)
            )
        return await delegate_coding_task(
            parent,
            wrapper.context,
            goal,
            input_files=tuple(input_files),
            output_files=tuple(output_files),
            emit=emit,
        )

    delegate_coding_task_tool.name = "delegate_coding_task"
    return delegate_coding_task_tool


def child_observation_tool(parent: SessionAgent) -> FunctionTool:
    @function_tool
    def read_child_agent(session_id: str, path: str = "STATUS.md") -> str:
        """Read a registered child's STATUS or project text file for parent composition."""
        return parent.read_child_file(session_id, path)

    return read_child_agent
