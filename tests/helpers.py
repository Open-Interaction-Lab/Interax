from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from interax_work import FileRef, TaskContext
from interax_work import plans as plan_contracts
from interax_work.session import CodingSession
from interax_work.streaming import EventEmitter


def item(item_id: str, **changes: Any) -> Any:
    return cast(Any, plan_contracts)._PlanItem.model_validate(
        {
            "id": item_id,
            "title": f"Implement {item_id}",
            "abstract": f"Implement the {item_id} behavior",
            "kind": "function",
            "instruction": f"Implement only the {item_id} function.",
            "acceptance": (f"{item_id} has the requested behavior",),
            "files": (FileRef(path=f"{item_id}.py", access="write"),),
            **changes,
        }
    )


def create_session(root: Any, **kwargs: Any) -> CodingSession:
    return cast(Any, CodingSession)._create(root, **kwargs)


def add_plan(session: CodingSession, items: Any) -> Any:
    return cast(Any, session)._add_plan(items)


def attach_session(agent: Any, session: CodingSession) -> None:
    agent._session = session


def internal_session(agent: Any) -> CodingSession:
    return agent._session


def internal_renderboard(agent: Any) -> Any:
    return agent._ensure_renderboard()


class CallbackExecutor:
    def __init__(self, callback: Callable[[TaskContext, EventEmitter], Awaitable[str]]) -> None:
        self.callback = callback

    async def execute(self, context: TaskContext, emit: EventEmitter) -> str:
        return await self.callback(context, emit)
