"""Model-maintained work records, backend references and one-shot reminders."""

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from loguru import logger
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from interax_voice.model_work import LocalWork, ModelNotice


class JobReference(BaseModel):
    """A known backend reference recorded explicitly by the model."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    agent: str = Field(min_length=1)
    context_id: str | None = None
    task_id: str | None = None


class JobChanges(BaseModel):
    """Fields the model can explicitly replace, including optional reminder timing."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    title: str = Field(default="", min_length=1, max_length=200)
    goal: str = Field(default="", min_length=1, max_length=8000)
    status: Literal["pending", "active", "archived"] = Field(
        default="pending",
        description=(
            "pending: awaiting a decision; active: ongoing follow-up; "
            "archived: the user ended the overall work. Does not control backend Tasks."
        ),
    )
    notes: str = Field(default="", max_length=16000)
    references: dict[str, JobReference] = Field(
        default_factory=dict,
        description=(
            "Known backend references keyed by a label. Replace the whole map; omit to preserve."
        ),
    )
    remind_in_seconds: float | None = Field(default=None, ge=0, le=31536000, allow_inf_nan=False)


class CreateJob(JobChanges):
    """A new intention requires both a title and a goal."""

    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=8000)


class Job(BaseModel):
    """One user goal; remote execution state stays with the referenced Tasks."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=8000)
    status: Literal["pending", "active", "archived"] = "pending"
    notes: str = Field(default="", max_length=16000)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    remind_at: AwareDatetime | None = None
    reminder_id: str | None = None
    references: dict[str, dict[str, Any]] = Field(default_factory=dict)


class JobStore:
    """Own one conversation's Jobs; persist each mutation before publishing it locally.

    ``save`` receives an independent snapshot. ``clock`` returns an aware UTC datetime.
    Reads return copies. Mutations are serialized across model tools and turn completion.
    ``on_change`` receives each saved record; delivery errors leave the saved state intact.
    """

    def __init__(
        self,
        jobs: Sequence[Job] = (),
        *,
        save: Callable[[list[Job]], Awaitable[None]] | None = None,
        on_change: Callable[[Job], Awaitable[None]] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self._jobs = {job.id: job.model_copy(deep=True) for job in jobs}
        self._save, self._clock = save, clock
        self._listeners: list[Callable[[Job], Awaitable[None]]] = (
            [on_change] if on_change is not None else []
        )
        self._lock = asyncio.Lock()

    def add_listener(self, listener: Callable[[Job], Awaitable[None]]) -> Callable[[], None]:
        """Register a per-connection change listener and return an unsubscribe callback."""
        self._listeners.append(listener)

        def remove() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return remove

    def get(self, job_id: str) -> Job:
        """Read a known Job, including all model-maintained references."""
        if job_id not in self._jobs:
            raise ValueError("Unknown job_id; read the Jobs list first")
        return self._jobs[job_id].model_copy(deep=True)

    def summaries(self, *, archived: bool = True) -> list[dict[str, Any]]:
        """Return short records; full goals and notes are available through get()."""
        return [
            {
                "id": job.id,
                "title": job.title,
                "status": job.status,
                "goal": job.goal[:1000],
                "notes": job.notes[:1000],
                "truncated": len(job.goal) > 1000 or len(job.notes) > 1000,
                "remind_at": job.remind_at.isoformat() if job.remind_at else None,
                "references": [
                    {
                        key: ref[key]
                        for key in ("agent", "context_id", "task_id", "status")
                        if key in ref
                    }
                    for ref in job.references.values()
                ],
            }
            for job in self._jobs.values()
            if archived or job.status != "archived"
        ]

    async def _commit(self, job: Job) -> None:
        jobs = {**self._jobs, job.id: job}
        if self._save is not None:
            await self._save([j.model_copy(deep=True) for j in jobs.values()])
        self._jobs = jobs
        for listener in list(self._listeners):
            try:
                await listener(job.model_copy(deep=True))
            except Exception:
                logger.warning("Job saved but its UI update could not be delivered")

    def _remind(self, data: dict[str, Any], seconds: float | None) -> None:
        if seconds is not None and data["status"] == "archived":
            raise ValueError("Reopen the Job before setting a reminder")
        data["remind_at"] = (
            self._clock() + timedelta(seconds=seconds) if seconds is not None else None
        )
        data["reminder_id"] = uuid.uuid4().hex if seconds is not None else None

    async def create(self, **fields: Any) -> Job:
        """Create a local intention without starting backend work."""
        fields = CreateJob.model_validate(fields).model_dump(exclude_unset=True)
        async with self._lock:
            seconds = fields.pop("remind_in_seconds", None)
            now = self._clock()
            data = dict(fields, id=uuid.uuid4().hex, created_at=now, updated_at=now)
            data.setdefault("status", "pending")
            self._remind(data, seconds)
            job = Job.model_validate(data)
            await self._commit(job)
            return job.model_copy(deep=True)

    async def update(self, job_id: str, **fields: Any) -> Job:
        """Replace explicitly supplied model fields; omitted reminder timing is preserved."""
        fields = JobChanges.model_validate(fields).model_dump(exclude_unset=True)
        async with self._lock:
            job = self.get(job_id)
            data = job.model_dump()
            supplied = "remind_in_seconds" in fields
            seconds = fields.pop("remind_in_seconds", None)
            data.update(fields, updated_at=self._clock())
            if supplied:
                self._remind(data, seconds)
            if data["status"] == "archived":
                self._remind(data, None)
            job = Job.model_validate(data)
            await self._commit(job)
            return job.model_copy(deep=True)

    def local_work(self) -> LocalWork:
        """Read current model references and reminders due at the injected wall clock."""
        summaries = self.summaries(archived=False)
        notices = [
            ModelNotice(
                job.reminder_id,
                {
                    "reason": "job_reminder",
                    "job_id": job.id,
                    "title": job.title,
                    "remind_at": job.remind_at.isoformat(),
                },
            )
            for job in self._jobs.values()
            if job.status != "archived"
            and job.reminder_id
            and job.remind_at
            and job.remind_at <= self._clock()
        ]
        return LocalWork(
            "Jobs reference data: " + json.dumps(summaries, ensure_ascii=False)
            if summaries
            else "",
            notices,
        )

    async def acknowledge(self, identities: list[str]) -> None:
        """Consume only reminders handled by a completed, uninterrupted model turn."""
        async with self._lock:
            for current in list(self._jobs.values()):
                if current.reminder_id in identities:
                    job = current.model_copy(deep=True)
                    job.remind_at = job.reminder_id = None
                    job.updated_at = self._clock()
                    await self._commit(job)
