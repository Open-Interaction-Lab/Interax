"""Public Job fields shared by live events and conversation history."""

from typing import Any

from .store import Job


def job_view(job: Job) -> dict[str, Any]:
    """Project a saved Job into a chat card without internal reminder or backend data."""
    return job.model_dump(
        mode="json",
        include={
            "id",
            "title",
            "goal",
            "status",
            "notes",
            "created_at",
            "updated_at",
            "remind_at",
        },
    )
