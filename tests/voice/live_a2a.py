"""Match the A2A messages delivered to the voice UI during live acceptance."""

from typing import Any

TERMINAL_STATES = {"completed", "failed", "canceled", "rejected"}


def accepted_submission(data: Any) -> dict[str, Any] | None:
    """Return an accepted Task identity, excluding direct replies and unrelated messages."""
    if not isinstance(data, dict) or data.get("type") != "a2a_submission":
        return None
    result = data.get("result")
    if not isinstance(result, dict) or result.get("status") != "accepted":
        return None
    if not all(
        isinstance(result.get(k), str) and result[k] for k in ("agent", "task_id", "context_id")
    ):
        return None
    return result


def task_update(data: Any, agent: str, task_id: str) -> dict[str, Any] | None:
    """Return a Task snapshot scoped by both Agent and Task identity."""
    if not isinstance(data, dict) or data.get("type") != "a2a_task" or data.get("agent") != agent:
        return None
    task = data.get("task")
    return task if isinstance(task, dict) and task.get("id") == task_id else None


def task_state(task: dict[str, Any]) -> str:
    """Normalize the state spelling used by A2A JSON snapshots."""
    return str(task.get("status", {}).get("state", "")).removeprefix("TASK_STATE_").lower()


def html_pages(data: Any, agent: str, task_id: str) -> list[dict[str, Any]]:
    """Return nonempty HTML pages for this Task's renderable HTML delivery."""
    if not isinstance(data, dict) or data.get("type") != "renderable_html":
        return []
    if data.get("agent") != agent or data.get("taskId") != task_id:
        return []
    collection = data.get("data")
    if not isinstance(collection, dict):
        return []
    return [
        p
        for p in collection.get("pages", [])
        # A page's HTML is sent once per connection; afterwards it is named by its key.
        if isinstance(p, dict)
        and (
            (isinstance(p.get("html"), str) and p["html"].strip())
            or (isinstance(p.get("htmlKey"), str) and p["htmlKey"])
        )
    ]
