"""Animation app: choose browser animation or an explicitly requested rendered video."""

from __future__ import annotations

from interax_work import ClassificationCall
from interax_work.skill_runtime import SkillExample
from interax_work.workflows import (
    STREAMED_ITEM_GENERATION,
    RoutedWorkflow,
    StreamingWorkflow,
    Workflow,
    WorkflowContext,
)


class AnimationWorkflow(RoutedWorkflow):
    async def select(self, context: WorkflowContext) -> Workflow:
        goal = context.goal.lower()
        if any(term in goal for term in ("choose format", "自动选择格式")):
            medium = await ClassificationCall(context.agent, ("browser", "video")).run(
                "Choose the delivery medium for this request: " + context.goal
            )
        else:
            medium = (
                "video" if any(term in goal for term in ("mp4", "video", "视频")) else "browser"
            )
        context.values["medium"] = medium
        if medium == "video":
            granularity = (
                "Create one visible storyboard stage first, then render the requested video with "
                "the declared Remotion capability and place the result in a video Item. Keep the "
                "storyboard useful while rendering and report the tool result in the abstract."
            )
        else:
            granularity = (
                "Deliver one self-contained animated stage that runs immediately. Use the stage "
                "slot at full size and include the requested diagram, governing formula and "
                "explanation in that stage. Add separate heading or caption Items only when they "
                "improve the lesson. For multiple concepts, create one Page and one stable stage "
                "identity per concept. Within one concept, a later phase may replace or hide the "
                "previous stage when the successor is ready. Cover each requested subject in the "
                "planning stream and preserve the existing running scene during edits."
            )
        return StreamingWorkflow(
            granularity=granularity + " " + STREAMED_ITEM_GENERATION,
            max_items=context.agent.max_plan_items,
            concurrency=context.agent.max_concurrency,
            renderboard_only=False,
        )


class Example(SkillExample):
    def build_workflow(self) -> Workflow:
        return AnimationWorkflow()

    workflow = """Animation is observable behavior. The first scene appears quickly and is
already moving. Preserve the current visible scene while a subsequent scene or optional render
is prepared. Each abstract states the topic, the visible motion or teaching result, and any
playback control. Report a video tool's real output; state that a browser animation was delivered
when no video render was requested."""
