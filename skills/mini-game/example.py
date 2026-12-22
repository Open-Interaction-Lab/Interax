"""Game app: route a playable build and targeted tuning from the current game state."""

from __future__ import annotations

from interax_work.skill_runtime import SkillExample
from interax_work.workflows import (
    STREAMED_ITEM_GENERATION,
    RoutedWorkflow,
    StreamingWorkflow,
    Workflow,
    WorkflowContext,
)


class GameWorkflow(RoutedWorkflow):
    async def select(self, context: WorkflowContext) -> Workflow:
        board = context.agent.read_status().renderboard
        items = tuple(item for item in board.items if not item.deleted)
        if not items:
            granularity = (
                "Create exactly one self-contained arena Item with a complete playable loop and "
                "an initial visible score of 0. It contains the requested keyboard and on-screen "
                "controls. Add heading, rules, a separate control panel, or a HUD only when the "
                "user explicitly asks for that separate surface. The first arena revision must "
                "already respond to input and fit the arena slot."
            )
        else:
            granularity = (
                "Preserve the working game. Identify the exact arena, controls, HUD, or rules "
                "Item that owns the requested change and create one new revision of that Item. "
                "Do not replace unrelated components. Keep all event topics and payload fields "
                "compatible with the current scene while changing the behavior."
            )
        return StreamingWorkflow(
            granularity=granularity
            + " The arena owns world state. Components exchange only the documented event "
            "envelope and payloads. A score or restart request must be visible and usable in "
            "the delivered game. Keep the first usable arena under the configured viewport. "
            + STREAMED_ITEM_GENERATION,
            max_items=context.agent.max_plan_items,
            concurrency=context.agent.max_concurrency,
            renderboard_only=False,
        )


class Example(SkillExample):
    def build_workflow(self) -> Workflow:
        return GameWorkflow()

    workflow = """A playable result is the first milestone. The host validates browser
interaction when it has that capability; otherwise acceptance descriptions state the concrete
keyboard, pointer, score, and restart checks. Each revision abstract names the new playable
behavior: for example, 'Added a Star button that raises the visible score from 0 to 1' or
'Kept the player on the starting platform and widened the next jump gap to a reachable distance'.
Do not report visual polish as gameplay behavior."""
