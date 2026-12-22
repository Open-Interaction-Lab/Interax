"""Frontend reference data and model processing obligations."""

import json
from dataclasses import dataclass, field
from typing import Any

from interax_voice.backend.protocol import TERMINAL, state_name

REQUIRES_PROCESSING = TERMINAL | {"input_required", "auth_required"}


def reference_parts(parts: list[dict[str, Any]]) -> list[Any]:
    """Select textual/JSON reference data; retain file references without fetching URLs."""
    result = []
    for part in parts:
        media = part.get("mediaType", "text/plain" if "text" in part else "application/json")
        if media.startswith("text/") or media == "application/json" or media.endswith("+json"):
            if "text" in part:
                if media == "application/json" or media.endswith("+json"):
                    try:
                        result.append(json.loads(part["text"]))
                    except json.JSONDecodeError:
                        continue
                else:
                    result.append(part["text"])
            elif "data" in part:
                result.append(part["data"])
            elif "url" in part:
                result.append({"url": part["url"], "mediaType": media})
    return result


@dataclass
class Obligation:
    """One separately acknowledged request; references name current task artifacts."""

    identity: str
    reason: str
    text: Any
    artifacts: list[dict[str, str]] = field(default_factory=list)
    claimed_for_playback: bool = False


@dataclass
class TaskView:
    """Model reference data and processing progress for one (agent, task)."""

    task: dict[str, Any] = field(default_factory=dict)
    notifications: dict[int, dict[str, Any]] = field(default_factory=dict)
    timeline_id: str | None = None
    transition: int = 0
    pending: dict[str, Obligation] = field(default_factory=dict)
    reference: dict[str, Any] = field(default_factory=dict)

    def update(
        self,
        task: dict[str, Any],
        records: list[dict[str, Any]] | None = None,
        timeline_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Consume validated records and a matching Task; merge references before status."""
        decoded = {n["seq"]: n for n in (records or [])}
        previous = state_name(self.task)
        current = state_name(task)
        self.task = task
        self.reference = {
            "contextId": task["contextId"],
            "status": task.get("status", {}),
            "artifacts": {
                a["artifactId"]: reference_parts(a.get("parts", []))
                for a in task.get("artifacts", [])
                if a["artifactId"] != timeline_id
            },
        }
        added = [n for seq, n in decoded.items() if seq not in self.notifications]
        self.notifications = decoded
        self.timeline_id = timeline_id
        for record in added:
            if record.get("level") == "respond":
                identity = f"notice:{self.timeline_id}:{record['seq']}"
                self.pending[identity] = Obligation(
                    identity, "respond", record["text"], record.get("artifacts", [])
                )
        if current != previous:
            self.transition += 1
            if current in REQUIRES_PROCESSING:
                identity = f"state:{self.transition}:{current}"
                self.pending[identity] = Obligation(identity, current, task.get("status", {}))
        return added
