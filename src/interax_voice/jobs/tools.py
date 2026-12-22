"""Pipecat tool bindings for local work records."""

import asyncio

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams
from pydantic import ValidationError

from interax_voice.jobs.store import CreateJob, JobChanges, JobReference, JobStore

_changes = JobChanges.model_json_schema()["properties"]
_changes["references"]["additionalProperties"] = JobReference.model_json_schema()
_changes["remind_in_seconds"]["description"] = (
    "Seconds from this call until a one-shot reminder (0 = when idle). "
    "Omit to preserve, null to clear. Reminders are handled while connected."
)
TOOLS = [
    FunctionSchema(
        name="create_job",
        description=(
            "Record a concrete pending intention or ongoing work. Reuse an existing Job for "
            "the same goal. Returns its stable job_id; does not execute backend work."
        ),
        properties={
            **CreateJob.model_json_schema()["properties"],
            "references": _changes["references"],
            "remind_in_seconds": _changes["remind_in_seconds"],
        },
        required=["title", "goal"],
    ),
    FunctionSchema(
        name="update_job",
        description=(
            "Replace fields that changed in a known Job. Archive when the user ends the work; "
            "this clears its reminder. Reopen with pending or active. Backend completion "
            "does not archive a Job, and this tool does not cancel or start backend work."
        ),
        properties={"job_id": {"type": "string"}, **_changes},
        required=["job_id"],
    ),
    FunctionSchema(
        name="get_job",
        description="Read one complete Job; omit job_id to list all Jobs, including archived ones.",
        properties={"job_id": {"type": "string"}},
        required=[],
    ),
]


class JobTools:
    """Bind independent local tools and finish accepted mutations during teardown."""

    def __init__(self, store: JobStore):
        self.store = store
        self._operations: set[asyncio.Task] = set()

    async def handle(self, params: FunctionCallParams) -> None:
        operation = asyncio.create_task(self._execute(params))
        self._operations.add(operation)
        operation.add_done_callback(self._operations.discard)
        result = await asyncio.shield(operation)
        await params.result_callback(result)

    async def _execute(self, params: FunctionCallParams) -> dict:
        args = dict(params.arguments)
        try:
            if params.function_name == "create_job":
                job = await self.store.create(**args)
            elif params.function_name in {"update_job", "get_job"}:
                job_id = args.pop("job_id", None)
                if params.function_name == "get_job" and job_id is None and not args:
                    return {"status": "result", "jobs": self.store.summaries()}
                if not isinstance(job_id, str) or not job_id:
                    raise ValueError("job_id must be an existing nonempty string")
                if params.function_name == "update_job":
                    job = await self.store.update(job_id, **args)
                elif not args:
                    job = self.store.get(job_id)
                else:
                    raise ValueError("Unknown get_job arguments")
            else:
                raise ValueError("Unknown Job tool")
            return {"status": "result", "job_id": job.id, "job": job.model_dump(mode="json")}
        except ValidationError as error:
            return {
                "status": "error",
                "message": "Invalid Job fields",
                "fields": [{"field": e["loc"], "reason": e["type"]} for e in error.errors()],
            }
        except ValueError as error:
            return {"status": "error", "message": str(error)}
        except Exception:
            return {
                "status": "error",
                "message": "Job could not be saved; read its state before retrying.",
            }

    async def close(self) -> None:
        """Wait for mutations that were already accepted by this connection."""
        await asyncio.gather(*self._operations, return_exceptions=True)
