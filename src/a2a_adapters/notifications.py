"""Durable notification Artifact construction; caller serializes task writes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from a2a.types import Artifact, Part, Task

EXTENSION = "urn:interax:a2a:notification-timeline:v1"
MEDIA_TYPE = "application/x-ndjson"
ARTIFACT_ID = "notifications"


def timeline(task: Task) -> Artifact | None:
    return next((a for a in task.artifacts if EXTENSION in a.extensions), None)


def append_notification(
    task: Task, level: str, text: str, references: tuple[str, ...] = (), *, english: bool = False
) -> tuple[Artifact, Artifact, bool]:
    if level not in {"info", "respond"} or not text.strip():
        raise ValueError("Notification requires info/respond and nonempty text")
    if not set(references) <= {a.artifact_id for a in task.artifacts}:
        raise ValueError("Referenced artifacts must already exist")
    existing = timeline(task)
    content = "".join(p.text for p in existing.parts) if existing else ""
    entry: dict[str, Any] = {
        "seq": content.count("\n") + 1,
        "level": level,
        "text": text,
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    if references:
        entry["artifacts"] = [{"artifactId": ref} for ref in references]
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    delta = Artifact(
        artifact_id=ARTIFACT_ID,
        name="Notifications" if english else "后台通知",
        extensions=[EXTENSION],
        parts=[Part(text=line, media_type=MEDIA_TYPE)],
    )
    full = Artifact()
    full.CopyFrom(delta)
    full.parts[0].text = content + line
    return full, delta, existing is not None
