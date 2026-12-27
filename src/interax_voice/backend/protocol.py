"""Standard A2A Task state and reference validation."""

from collections.abc import Mapping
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


def submission_snapshot(receipt: dict[str, Any], known: dict[str, Any] | None) -> dict[str, Any]:
    """Keep an observed terminal state when acceptance arrives late."""
    if known is not None:
        validate_task_reference(known, task_id=receipt["id"], context_id=receipt["contextId"])
        if state_name(known) in TERMINAL and state_name(receipt) not in TERMINAL:
            return known
    return receipt


def task_result(agent: str, task: dict[str, Any], *, submission: bool) -> dict[str, Any]:
    """Project a Task for both the model tool and the browser receipt."""
    state = state_name(task)
    status = "result"
    if submission:
        status = "error" if state in {"failed", "rejected"} else "accepted"
    return {
        "status": status,
        "agent": agent,
        "context_id": task["contextId"],
        "task_id": task["id"],
        "task_state": state,
    }


def operation_error(
    agent: str | None, arguments: Mapping[str, Any], error: Exception
) -> dict[str, Any]:
    """Keep credentials and URLs from transport exceptions out of tool and browser results."""
    result = {
        "status": "error",
        "agent": agent,
        "message": (
            "The A2A call could not be confirmed. Do not assume the Task failed "
            "or resend automatically; use get_task when its ID is known."
        ),
        "error_type": type(error).__name__,
    }
    if isinstance(error, SendMessageTimeoutError):
        result["request_id"] = error.message_id
        result["acceptance"] = "unconfirmed"
        if error.__cause__ is not None:
            result["error_type"] = type(error.__cause__).__name__
        for key in ("task_id", "context_id"):
            if arguments.get(key):
                result[key] = arguments[key]
    return result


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
