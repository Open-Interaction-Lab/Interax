"""Presentation app: choose page composition from an existing deck or a new subject."""

from __future__ import annotations

from interax_work import PlanProposal, StatusDocument
from interax_work.skill_runtime import SkillExample
from interax_work.workflows import (
    STREAMED_ITEM_GENERATION,
    RoutedWorkflow,
    StreamingWorkflow,
    Workflow,
    WorkflowContext,
)


class SlidesWorkflow(RoutedWorkflow):
    async def select(self, context: WorkflowContext) -> Workflow:
        board = context.agent.read_status().renderboard
        pages = tuple(page for page in board.pages if page.status == "active")
        if not pages:
            stage = "Create a first useful slide now. One Page has one subject. Put its heading "
            "and a concise body or diagram in separate Items so each can be edited later. Do "
            "not emit later slides before the first Page has a visible Item. When the request "
            "names several slides, continue the same planning response with the next Page as "
            "soon as the first Page has its visible heading; do not wait for execution to finish."
        elif any(
            term in context.goal.lower() for term in ("new page", "next slide", "新页", "第二页")
        ):
            stage = "Add a new Page for the newly requested subject through its first create_item. "
            "Keep existing Pages and their Item identities unchanged."
        else:
            stage = "Edit the existing Pages named by the request. Reuse the exact affected Item "
            "identity for each content change; preserve every unaffected slide and Item."
        return StreamingWorkflow(
            granularity=stage
            + " Use heading, body, diagram, formula, exercise, media, or interactive only when "
            "the slide needs that block. Use non-overlapping bounds and preserve a readable "
            "reading order. Set renderboard_operation.page_language to en or zh on the first "
            "Item of each Page, matching the requested slide language. Omit it on edits unless "
            "the slide language changes. A picture, formula, or interactive result is a separate "
            "Item when the user asks to change it independently. " + STREAMED_ITEM_GENERATION,
            max_items=context.agent.max_plan_items,
            concurrency=context.agent.max_concurrency,
            renderboard_only=False,
            plan_validator=validate_slide_plan,
        )


def validate_slide_plan(proposal: PlanProposal, document: StatusDocument) -> None:
    """Require named Page subjects and preserve Page identity for existing content."""
    board = document.renderboard
    page_titles = {page.pageid: page.title for page in board.pages}
    populated = {
        page.pageid
        for page in board.pages
        if page.status == "active"
        and any(
            item.pageid == page.pageid and not item.deleted and not item.hidden
            for item in board.items
        )
    }
    proposed_pages: set[int] = set()
    for item in proposal.items:
        operation = item.renderboard_operation
        if operation is None:
            continue
        if (
            operation.action == "create_item"
            and operation.pageid == 0
            and item.kind == "heading"
            and not operation.page_title
            and 0 not in populated
        ):
            raise ValueError(
                f"Plan item {item.id} opens the first slide without a page_title. "
                "Set page_title to the slide subject shown by this heading."
            )
        if operation.action == "create_page" and operation.pageid is not None:
            proposed_pages.add(operation.pageid)
        if (
            operation.action == "create_item"
            and operation.page_title
            and operation.pageid is not None
            and operation.pageid in populated
            and operation.pageid not in proposed_pages
            and " ".join(operation.page_title.split()).casefold()
            != " ".join(page_titles.get(operation.pageid, "").split()).casefold()
        ):
            raise ValueError(
                f"Plan item {item.id} targets populated Page {operation.pageid} with "
                f"page_title {operation.page_title!r}. A new slide subject requires a new "
                "pageid; publish its first create_item there with page_title. Existing Pages "
                "keep their title and Item identities."
            )


class Example(SkillExample):
    def build_workflow(self) -> Workflow:
        return SlidesWorkflow()

    workflow = """Presentation work stays editable. The first deliverable is a visible slide,
not a plan or an empty Page. Preserve Page order and the current selected Page unless the request
asks to replace or reorder content. Each Item revision's abstract names the visible block and the
new claim, diagram, media, or interaction it now presents."""
