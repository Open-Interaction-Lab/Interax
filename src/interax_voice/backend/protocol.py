"""Standard A2A Task state and reference validation."""

from typing import Any

from a2a.client.errors import A2AClientTimeoutError

TERMINAL = {"completed", "failed", "canceled", "rejected"}


class SendMessageTimeoutError(A2AClientTimeoutError):
    """The server may have accepted the message identified by message_id."""

    def __init__(self, message_id: str) -> None:
        super().__init__(f"Acceptance of A2A message {message_id} could not be confirmed")
        self.message_id = message_id


def state_name(task: dict[str, Any]) -> str:
    return (
        task.get("status", {})
        .get("state", "TASK_STATE_UNSPECIFIED")
        .removeprefix("TASK_STATE_")
        .lower()
    )


def validate_task_reference(
    task: dict[str, Any] | None, *, task_id: str = "", context_id: str = ""
) -> None:
    """Check supplied identity constraints without changing observation or consuming data.

    None means no cached Task is available; only the optional context argument is checked.
    Message results may be checked for context alone by leaving task_id empty.
    """
    if not isinstance(context_id, str):
        raise TypeError("Context ID must be a string")
    if context_id and not context_id.strip():
        raise ValueError("Context ID must not be whitespace")
    if task is None:
        return
    if task_id and task.get("id") != task_id:
        raise ValueError("A2A returned another Task")
    if context_id and task.get("contextId") != context_id:
        raise ValueError("A2A Task context does not match the requested context")


def message_ids(
    message: dict[str, Any], context_id: str = "", task_id: str = ""
) -> tuple[str, str]:
    """Resolve Message IDs before scope checks; reject conflicting outer arguments."""
    resolved = []
    for field, explicit in (("contextId", context_id), ("taskId", task_id)):
        value = message.get(field, "")
        if not isinstance(value, str):
            raise ValueError(f"{field} must be a string")
        if value and explicit and value != explicit:
            raise ValueError(f"Conflicting {field}")
        resolved.append(explicit or value)
    return resolved[0], resolved[1]
