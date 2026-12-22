"""Discover persisted root Sessions from their existing workspace records."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..plans import StatusDocument
from ..status import StatusStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionDescriptor:
    session_id: str
    skill: str | None
    agent_type: str = "streaming"
    application: str | None = None
    title: str = ""
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_document(cls, document: StatusDocument) -> SessionDescriptor:
        return cls(
            document.session_id,
            document.skill.name if document.skill else None,
            document.agent_type,
            document.application_name,
            document.task.name if document.task else document.session_id,
            document.created_at,
            document.updated_at,
        )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "sessionId": self.session_id,
            "skill": self.skill,
            "agentType": self.agent_type,
            "application": self.application,
            "title": self.title,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }


class SessionCatalog:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.paths: dict[str, Path] = {}

    def discover(self) -> list[SessionDescriptor]:
        found: dict[str, Path] = {}
        records: dict[str, SessionDescriptor] = {}
        duplicates: set[str] = set()
        for path in sorted(self.root.iterdir()) if self.root.exists() else ():
            if path.is_symlink() or not path.is_dir():
                continue
            if not (path / "STATUS.md").exists() and not (path / ".interax/state.json").exists():
                continue
            try:
                document = StatusStore(path).read()
            except (OSError, ValueError):
                logger.warning("Skipping unreadable Session workspace: %s", path.name)
                continue
            identity = document.session_id
            if identity in found:
                duplicates.add(identity)
            found[identity] = path
            records[identity] = SessionDescriptor.from_document(document)
        self.paths = {
            identity: path for identity, path in found.items() if identity not in duplicates
        }
        return sorted(
            (record for identity, record in records.items() if identity not in duplicates),
            key=lambda record: (record.updated_at, record.session_id),
            reverse=True,
        )

    def load(self, identity: str) -> tuple[Path, StatusDocument]:
        if identity not in self.paths:
            self.discover()
        path = self.paths[identity]
        if path.is_symlink() or path.resolve().parent != self.root:
            raise KeyError(identity)
        document = StatusStore(path).read()
        if document.session_id != identity:
            raise KeyError(identity)
        return path, document

    def workspace(self, identity: str) -> Path:
        return self.load(identity)[0]
