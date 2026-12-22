"""Request-local workspace for the single-turn Agent's shared file tools."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from ..edits import TextEdit, TextPatch
from ..plans import FileChange, project_path
from ..status import atomic_write

Result = TypeVar("Result")


@dataclass(frozen=True)
class _Root:
    root: Path


class _Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, relative: str) -> Path:
        relative = project_path(relative)
        target = self.root / relative
        if any(part.startswith(".") for part in Path(relative).parts) or target.name == "STATUS.md":
            raise ValueError("Quick files require visible, request-local content paths")
        current = target
        while current != self.root:
            if current.is_symlink():
                raise ValueError("Quick file paths require regular components")
            current = current.parent
        return target

    def read_file(self, path: str, *, start_line: int = 1, end_line: int | None = None) -> str:
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("File ranges use inclusive one-based lines")
        return "".join(
            self.path(path)
            .read_text(encoding="utf-8")
            .splitlines(keepends=True)[start_line - 1 : end_line]
        )

    def write_file(self, path: str, content: str) -> tuple[FileChange, ...]:
        if len(content.encode()) > 1_000_000:
            raise ValueError("Quick text files have a 1MB limit")
        atomic_write(self.path(path), content)
        return (FileChange(path=path, operation="write"),)

    def delete_file(self, path: str) -> None:
        self.path(path).unlink()

    def edit_file(
        self, path: str, edits: tuple[TextEdit, ...], *, expected_sha256: str | None = None
    ) -> tuple[FileChange, ...]:
        target = self.path(path)
        before = target.read_bytes().decode("utf-8")
        after = TextPatch(edits=edits).apply(before, expected_sha256=expected_sha256)
        return self.write_file(path, after) if after != before else ()


@dataclass
class QuickContext:
    root: Path
    ephemeral: bool = field(default=True, init=False)
    _tasks: set[asyncio.Task[Any]] = field(default_factory=set, init=False)

    @property
    def session(self) -> _Root:
        return _Root(self.root)

    @property
    def workspace(self) -> _Workspace:
        return _Workspace(self.root)

    async def run_file_operation(self, operation: Callable[[], Result]) -> Result:
        task = asyncio.create_task(asyncio.to_thread(operation))
        self._tasks.add(task)
        task.add_done_callback(self._finish_operation)
        return await asyncio.shield(task)

    def _finish_operation(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def close(self) -> None:
        await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
