"""Bounded workspace tools implemented with the migrated SDK's function_tool."""

from __future__ import annotations

import asyncio
import difflib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .edits import TextEdit, TextPatch
from .plans import FileChange, _PlanItem, project_path
from .run_context import RunContextWrapper
from .session import CodingSession
from .status import atomic_write, file_lock
from .tool import FunctionTool, function_tool

OperationResult = TypeVar("OperationResult")


@dataclass
class TaskContext:
    session: CodingSession
    item: _PlanItem
    application_context: Any = None
    _file_tasks: set[asyncio.Task[Any]] = field(
        default_factory=lambda: set[asyncio.Task[Any]](), init=False, repr=False
    )

    async def run_file_operation(self, operation: Callable[[], OperationResult]) -> OperationResult:
        task = asyncio.create_task(asyncio.to_thread(operation))
        self._file_tasks.add(task)
        task.add_done_callback(self._finish_file_operation)
        return await asyncio.shield(task)

    def _finish_file_operation(self, task: asyncio.Task[Any]) -> None:
        self._file_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def wait_for_file_operations(self) -> None:
        if self._file_tasks:
            await asyncio.gather(*tuple(self._file_tasks), return_exceptions=True)

    @property
    def workspace(self) -> Workspace:
        return Workspace(self)


class Workspace:
    def __init__(self, context: TaskContext) -> None:
        self.context = context

    def _path(self, value: str, operation: str) -> Path:
        value = project_path(value)
        parts = Path(value).parts
        if any(part in {".interax", ".git"} for part in parts) or value == "STATUS.md":
            raise PermissionError("Session control files are scheduler-owned")
        reference = next((entry for entry in self.context.item.files if entry.path == value), None)
        if reference is None or (operation != "read" and reference.access != operation):
            raise PermissionError(f"Undeclared {operation} access: {value}")
        path = self.context.session.root / value
        current = self.context.session.root
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise PermissionError("Workspace paths require regular directory components")
        path.resolve().relative_to(self.context.session.root)
        return path

    def _abstract(self, path: str) -> str:
        """Use the planner's file-level abstract, then the PlanItem summary."""
        reference = next(
            (
                entry
                for entry in self.context.item.files
                if entry.path == project_path(path) and entry.abstract.strip()
            ),
            None,
        )
        return reference.abstract if reference is not None else self.context.item.abstract

    def read_file(self, path: str, *, start_line: int = 1, end_line: int | None = None) -> str:
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("Use one-based inclusive line ranges")
        target = self._path(path, "read")
        if target.exists():
            content = target.read_text(encoding="utf-8")
        else:
            reference = next(
                entry for entry in self.context.item.files if entry.path == project_path(path)
            )
            if reference.access != "write":
                raise FileNotFoundError(target)
            content = ""
        return "".join(content.splitlines(keepends=True)[start_line - 1 : end_line])

    def write_file(self, path: str, content: str) -> tuple[FileChange, ...]:
        target = self._path(path, "write")
        created = not target.exists()
        with file_lock(self.context.session.root / ".interax" / "tree.lock"):
            before = target.read_text(encoding="utf-8") if target.exists() else ""
            atomic_write(target, content)
            changes = self._changes(path, before, content, "write")
            if changes:
                self.context.session.record_changes(self.context.item.id, changes)
                self.context.session.record_file_revision(
                    path=path,
                    content=content,
                    deleted=False,
                    plan_item_id=self.context.item.id,
                    abstract=self._abstract(path),
                    operation="create" if created else "write",
                )
        self.context.session.refresh_index(item_id=self.context.item.id)
        return changes

    def delete_file(self, path: str) -> tuple[FileChange, ...]:
        target = self._path(path, "delete")
        if target.name == "README.md":
            raise PermissionError("Managed directories must keep their README.md")
        with file_lock(self.context.session.root / ".interax" / "tree.lock"):
            before = target.read_text(encoding="utf-8")
            target.unlink()
            changes = self._changes(path, before, "", "delete")
            self.context.session.record_changes(self.context.item.id, changes)
            self.context.session.record_file_revision(
                path=path,
                content=None,
                deleted=True,
                plan_item_id=self.context.item.id,
                abstract=self._abstract(path),
                operation="delete",
            )
        self.context.session.refresh_index(item_id=self.context.item.id)
        return changes

    def edit_file(
        self, path: str, edits: tuple[TextEdit, ...], *, expected_sha256: str | None = None
    ) -> tuple[FileChange, ...]:
        target = self._path(path, "write")
        with file_lock(self.context.session.root / ".interax" / "tree.lock"):
            before = target.read_bytes().decode("utf-8")
            after = TextPatch(edits=edits).apply(before, expected_sha256=expected_sha256)
            changes = self._changes(path, before, after, "write")
            if before != after:
                atomic_write(target, after)
                self.context.session.record_changes(self.context.item.id, changes)
                self.context.session.record_file_revision(
                    path=path,
                    content=after,
                    deleted=False,
                    plan_item_id=self.context.item.id,
                    abstract=self._abstract(path),
                    operation="edit",
                )
        self.context.session.refresh_index(item_id=self.context.item.id)
        return changes

    @staticmethod
    def _changes(path: str, before: str, after: str, operation: str) -> tuple[FileChange, ...]:
        changes: list[FileChange] = []
        for tag, old_start, old_end, new_start, new_end in difflib.SequenceMatcher(
            a=before.splitlines(keepends=True),
            b=after.splitlines(keepends=True),
            autojunk=False,
        ).get_opcodes():
            if tag == "equal":
                continue
            changes.append(
                FileChange(
                    path=path,
                    operation="delete" if operation == "delete" else "write",
                    start_line=new_start + 1 if new_start < new_end else None,
                    end_line=new_end if new_start < new_end else None,
                    before_start_line=old_start + 1 if old_start < old_end else None,
                    before_end_line=old_end if old_start < old_end else None,
                )
            )
        if not changes and before == after == "":
            changes.append(
                FileChange(path=path, operation="delete" if operation == "delete" else "write")
            )
        return tuple(changes)


def coding_tools() -> list[FunctionTool]:
    @function_tool
    async def edit_file(
        context: RunContextWrapper[TaskContext],
        path: str,
        edits: list[TextEdit],
        expected_sha256: str | None = None,
    ) -> str:
        """Apply exact unique old/new spans to an inspected file, preserving surrounding bytes."""
        changes = await context.context.run_file_operation(
            lambda: context.context.workspace.edit_file(
                path, tuple(edits), expected_sha256=expected_sha256
            )
        )
        return "\n".join(change.model_dump_json() for change in changes) or "Unchanged"

    @function_tool
    async def read_file(
        context: RunContextWrapper[TaskContext],
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        """Read a declared UTF-8 project file, using one-based inclusive line ranges."""
        return await context.context.run_file_operation(
            lambda: context.context.workspace.read_file(
                path, start_line=start_line, end_line=end_line
            ),
        )

    @function_tool
    async def write_file(context: RunContextWrapper[TaskContext], path: str, content: str) -> str:
        """Write a permitted UTF-8 file and return its observed file changes."""
        changes = await context.context.run_file_operation(
            lambda: context.context.workspace.write_file(path, content)
        )
        return "\n".join(change.model_dump_json() for change in changes) or "Unchanged"

    @function_tool
    async def delete_file(context: RunContextWrapper[TaskContext], path: str) -> str:
        """Delete one declared project file and preserve control files and indexes."""
        await context.context.run_file_operation(
            lambda: context.context.workspace.delete_file(path)
        )
        return f"Deleted {path}"

    return [read_file, edit_file, write_file, delete_file]
