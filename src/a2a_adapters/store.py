"""SQLite protocol snapshots and private Interax identity mappings."""

from __future__ import annotations

from pathlib import Path

from a2a.server.context import ServerCallContext
from a2a.server.tasks import DatabaseTaskStore
from a2a.types import ListTasksRequest, Message, Task, TaskState
from google.protobuf.json_format import MessageToDict, MessageToJson
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import create_async_engine


class TaskWrite(ServerCallContext):
    """Only replace the task snapshot from which this update was derived."""

    timestamp: str
    saved: bool = False


class ArtifactWrite(TaskWrite):
    request_id: str


class AdapterTaskStore(DatabaseTaskStore):
    async def save(self, task: Task, context: ServerCallContext) -> None:
        if not isinstance(context, TaskWrite):
            await super().save(task, context)
            return

        model = self.task_model
        statement = (
            update(model)
            .where(
                model.id == task.id,
                model.owner == self.owner_resolver(context),
                model.status["timestamp"].as_string() == context.timestamp,
            )
            .values(
                last_updated=task.status.timestamp.ToDatetime(),
                status=MessageToDict(task.status),
                artifacts=[MessageToDict(artifact) for artifact in task.artifacts],
            )
        )
        if isinstance(context, ArtifactWrite):
            statement = statement.where(
                model.status["state"].as_string() == TaskState.Name(task.status.state),
                text(
                    "(SELECT request_id FROM adapter_delegations WHERE task_id=:task_id "
                    "ORDER BY seq DESC LIMIT 1) = :request_id"
                ).bindparams(task_id=task.id, request_id=context.request_id),
            )
        else:
            statement = statement.values(history=[MessageToDict(m) for m in task.history])
        async with self.engine.begin() as connection:
            result = await connection.execute(statement)
            context.saved = result.rowcount == 1


class AdapterStore:
    """Use the SDK TaskStore and a few adapter-owned tables in the same database."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{self.path}")
        self.tasks = AdapterTaskStore(self.engine)
        # This deployment has one credential/security boundary, not per-user identities.
        self.context = ServerCallContext()

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        await self.tasks.initialize()
        async with self.engine.begin() as connection:
            await connection.execute(text("PRAGMA journal_mode=WAL"))
            for statement in (
                "CREATE TABLE IF NOT EXISTS adapter_contexts "
                "(context_id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE, "
                "had_non_preparation BOOLEAN NOT NULL DEFAULT 0)",
                "CREATE TABLE IF NOT EXISTS adapter_pending_cleanup (session_id TEXT PRIMARY KEY)",
                "CREATE TABLE IF NOT EXISTS adapter_messages "
                "(message_id TEXT PRIMARY KEY, digest TEXT NOT NULL, task_id TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS adapter_delegations "
                "(seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, "
                "request_id TEXT NOT NULL UNIQUE)",
                "CREATE INDEX IF NOT EXISTS adapter_task_delegations "
                "ON adapter_delegations (task_id, seq)",
                "CREATE TABLE IF NOT EXISTS adapter_html_versions "
                "(html_id TEXT PRIMARY KEY, digest TEXT NOT NULL, version INTEGER NOT NULL)",
                "CREATE TABLE IF NOT EXISTS adapter_applications "
                "(context_id TEXT PRIMARY KEY, application TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS adapter_quick_receipts "
                "(message_id TEXT PRIMARY KEY, digest TEXT NOT NULL, "
                "state TEXT NOT NULL, response TEXT)",
            ):
                await connection.execute(text(statement))
            columns = await connection.execute(text("PRAGMA table_info(adapter_contexts)"))
            if not any(column["name"] == "had_non_preparation" for column in columns.mappings()):
                await connection.exec_driver_sql("BEGIN IMMEDIATE")
                await connection.execute(
                    text(
                        "ALTER TABLE adapter_contexts "
                        "ADD COLUMN had_non_preparation BOOLEAN NOT NULL DEFAULT 0"
                    )
                )

                await connection.execute(
                    text(
                        "UPDATE adapter_contexts SET had_non_preparation=1 "
                        "WHERE context_id IN ("
                        "SELECT tasks.context_id FROM tasks JOIN adapter_delegations "
                        "ON tasks.id=adapter_delegations.task_id)"
                    )
                )

    async def html_version(self, html_id: str, digest: str) -> int:
        """Advance a document version only when its published payload changes."""
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO adapter_html_versions VALUES (:id, :digest, 1) "
                    "ON CONFLICT(html_id) DO UPDATE SET "
                    "version=version + 1, digest=excluded.digest "
                    "WHERE digest != excluded.digest"
                ),
                {"id": html_id, "digest": digest},
            )
            value = await connection.scalar(
                text("SELECT version FROM adapter_html_versions WHERE html_id=:id"),
                {"id": html_id},
            )
        return int(value)

    async def needs_cleanup(self, session_id: str) -> bool:
        async with self.engine.connect() as connection:
            return bool(
                await connection.scalar(
                    text("SELECT 1 FROM adapter_pending_cleanup WHERE session_id=:id"),
                    {"id": session_id},
                )
            )

    async def set_cleanup_pending(self, session_id: str, pending: bool) -> None:
        statement = (
            "INSERT OR IGNORE INTO adapter_pending_cleanup VALUES (:id)"
            if pending
            else "DELETE FROM adapter_pending_cleanup WHERE session_id=:id"
        )
        async with self.engine.begin() as connection:
            await connection.execute(text(statement), {"id": session_id})

    async def session(self, context_id: str) -> str | None:
        async with self.engine.connect() as connection:
            value = await connection.scalar(
                text("SELECT session_id FROM adapter_contexts WHERE context_id=:id"),
                {"id": context_id},
            )
        return str(value) if value is not None else None

    async def add_context(
        self, context_id: str, session_id: str, application: str | None = None
    ) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO adapter_contexts (context_id, session_id) "
                    "VALUES (:context, :session)"
                ),
                {"context": context_id, "session": session_id},
            )
            if application is not None:
                await connection.execute(
                    text("INSERT INTO adapter_applications VALUES (:context, :application)"),
                    {"context": context_id, "application": application},
                )

    async def had_non_preparation(self, context_id: str) -> bool:
        async with self.engine.connect() as connection:
            return bool(
                await connection.scalar(
                    text("SELECT had_non_preparation FROM adapter_contexts WHERE context_id=:id"),
                    {"id": context_id},
                )
            )

    async def application(self, context_id: str) -> str | None:
        async with self.engine.connect() as connection:
            value = await connection.scalar(
                text("SELECT application FROM adapter_applications WHERE context_id=:context"),
                {"context": context_id},
            )
        return str(value) if value is not None else None

    async def quick_receipt(self, message_id: str) -> tuple[str, str, str | None] | None:
        async with self.engine.connect() as connection:
            row = (
                await connection.execute(
                    text(
                        "SELECT digest, state, response FROM adapter_quick_receipts "
                        "WHERE message_id=:id"
                    ),
                    {"id": message_id},
                )
            ).first()
        return (
            (str(row[0]), str(row[1]), str(row[2]) if row[2] is not None else None) if row else None
        )

    async def begin_quick(self, message_id: str, digest: str) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text("INSERT INTO adapter_quick_receipts VALUES (:id, :digest, 'running', NULL)"),
                {"id": message_id, "digest": digest},
            )

    async def finish_quick(self, message_id: str, response: Message | None) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE adapter_quick_receipts SET state=:state, response=:response "
                    "WHERE message_id=:id"
                ),
                {
                    "id": message_id,
                    "state": "completed" if response else "failed",
                    "response": MessageToJson(response) if response else None,
                },
            )

    async def interrupt_quick(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text("UPDATE adapter_quick_receipts SET state='failed' WHERE state='running'")
            )

    async def receipt(self, message_id: str) -> tuple[str, str] | None:
        async with self.engine.connect() as connection:
            row = (
                await connection.execute(
                    text("SELECT digest, task_id FROM adapter_messages WHERE message_id=:id"),
                    {"id": message_id},
                )
            ).first()
        return (str(row[0]), str(row[1])) if row else None

    async def remember(self, message_id: str, digest: str, task_id: str) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text("INSERT INTO adapter_messages VALUES (:message, :digest, :task)"),
                {"message": message_id, "digest": digest, "task": task_id},
            )

    async def link(
        self, task_id: str, request_id: str, context_id: str, *, is_preparation: bool
    ) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO adapter_delegations (task_id, request_id) VALUES (:task, :request)"
                ),
                {"task": task_id, "request": request_id},
            )
            if not is_preparation:
                await connection.execute(
                    text(
                        "UPDATE adapter_contexts SET had_non_preparation=1 "
                        "WHERE context_id=:id AND had_non_preparation=0"
                    ),
                    {"id": context_id},
                )

    async def all_tasks(self) -> list[Task]:
        tasks: list[Task] = []
        cursor = ""
        while True:
            page = await self.tasks.list(
                ListTasksRequest(page_size=100, page_token=cursor, include_artifacts=True),
                self.context,
            )
            tasks.extend(page.tasks)
            cursor = page.next_page_token
            if not cursor:
                return tasks

    async def close(self) -> None:
        await self.engine.dispose()
