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
        if not any(not item.deleted for item in board.items) and len(pages) <= 1:
            stage = (
                "Start on the empty first Page with a named, visible heading. Deliver the "
                "requested slides in order in this response. Separate editable blocks."
            )
        else:
            stage = (
                "Resolve slide numbers against active presentation order and match subjects "
                "against Page titles. A page number alone never requests creation. "
                "For a new topic or an additional slide, use create_item with an unused pageid "
                "and page_title. For a correction use update_item on the exact pageid and "
                "item_id. Preserve unrelated blocks, positions and Pages. Only delete explicitly "
                "requested Pages with one delete_page per target and generate_content=false."
            )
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
    named_pages = set(populated)
    for item in proposal.items:
        operation = item.renderboard_operation
        if operation is None:
            continue
        if (
            operation.action == "create_item"
            and operation.pageid is not None
            and operation.pageid not in named_pages
            and not operation.page_title
        ):
            raise ValueError(
                f"Plan item {item.id} opens a slide without a page_title. "
                "Set page_title to the slide subject shown by this heading."
            )
        if operation.pageid is None:
            continue
        if operation.action == "create_page" and operation.title:
            named_pages.add(operation.pageid)
            page_titles.setdefault(operation.pageid, operation.title)
        if (
            operation.action in {"create_item", "update_item"}
            and operation.page_title
            and operation.pageid in named_pages
            and " ".join(operation.page_title.split()).casefold()
            != " ".join(page_titles.get(operation.pageid, "").split()).casefold()
        ):
            raise ValueError(
                f"Plan item {item.id} targets populated Page {operation.pageid} with "
                f"page_title {operation.page_title!r}. A new slide subject requires a new "
                "pageid; publish its first create_item there with page_title. Existing Pages "
                "keep their title and Item identities."
            )

        if operation.action == "create_item" and operation.page_title:
            named_pages.add(operation.pageid)
            page_titles[operation.pageid] = operation.page_title


class Example(SkillExample):
    def build_workflow(self) -> Workflow:
        return SlidesWorkflow()

    workflow = """Presentation work stays editable. The first deliverable is a visible slide,
not a plan or an empty Page. Preserve Page order and the current selected Page unless the request
asks to replace or reorder content. Each Item revision's abstract names the visible block and the
new claim, diagram, media, or interaction it now presents."""
