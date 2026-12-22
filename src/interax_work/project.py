"""One-level README indexes that preserve handwritten directory documentation."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .plans import FileChange, TreeEntry
from .status import atomic_write

INDEX_START = "<!-- interax:index:start -->"
INDEX_END = "<!-- interax:index:end -->"
IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".pyright",
        "node_modules",
        ".interax",
        ".tmp-dist",
        "dist",
        "build",
    }
)


def sync_project_tree(root: Path) -> tuple[tuple[TreeEntry, ...], tuple[FileChange, ...]]:
    entries: list[TreeEntry] = []
    changes: list[FileChange] = []
    for current, directories, _ in os.walk(root, followlinks=False):
        directory = Path(current)
        directories[:] = sorted(name for name in directories if name not in IGNORED_DIRECTORIES)
        readme = directory / "README.md"
        if readme.is_symlink():
            raise ValueError(f"Directory README requires a regular filesystem entry: {readme}")
        if readme.exists():
            with readme.open(encoding="utf-8", newline="") as stream:
                existing = stream.read()
        else:
            existing = ""
        children = sorted(
            {child.name for child in directory.iterdir() if child.name not in IGNORED_DIRECTORIES}
            | {"README.md"}
        )
        lines = [INDEX_START, "## Directory Index", ""]
        for name in children:
            child = directory / name
            kind = "symlink" if child.is_symlink() else "directory" if child.is_dir() else "file"
            lines.append(f"- {json.dumps(name, ensure_ascii=False)} — {kind}")
            entries.append(TreeEntry(path=child.relative_to(root).as_posix(), kind=kind))
        lines.append(INDEX_END)
        block = "\n".join(lines)
        if INDEX_START in existing or INDEX_END in existing:
            if existing.count(INDEX_START) != 1 or existing.count(INDEX_END) != 1:
                raise ValueError(f"Malformed README index markers: {readme}")
            start = existing.index(INDEX_START)
            end = existing.index(INDEX_END) + len(INDEX_END)
            if end < start:
                raise ValueError(f"Malformed README index ordering: {readme}")
            updated = existing[:start] + block + existing[end:]
        else:
            prefix = existing or f"# {directory.name}\n"
            separator = "" if prefix.endswith("\n\n") else "\n" if prefix.endswith("\n") else "\n\n"
            updated = prefix + separator + block + "\n"
        if updated != existing:
            atomic_write(readme, updated)
            changes.append(FileChange(path=readme.relative_to(root).as_posix(), operation="index"))
    return tuple(entries), tuple(changes)
