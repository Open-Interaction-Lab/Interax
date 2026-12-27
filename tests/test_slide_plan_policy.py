from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from interax_work import (
    PlanProposal,
    ProposalPlanItem,
    RenderboardOperation,
    StatusDocument,
    StreamingAgent,
)

from .helpers import internal_renderboard


def slide_module() -> ModuleType:
    path = Path("skills/live-slides/example.py").resolve()
    spec = importlib.util.spec_from_file_location("interax_test_live_slides", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def proposal(item_id: str, *, pageid: int, page_title: str | None) -> PlanProposal:
    return PlanProposal(
        items=(
            ProposalPlanItem(
                id=item_id,
                title=item_id,
                instruction="Render the slide block",
                abstract="Render the slide block",
                kind="heading",
                acceptance=("The block is visible",),
                pageid=pageid,
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=pageid,
                    item_id=item_id,
                    content="<h1>Slide</h1>",
                    abstract="Render the slide block",
                    page_title=page_title,
                ),
            ),
        )
    )


def test_slide_policy_allows_initial_page_and_new_pageid() -> None:
    document = StatusDocument(session_id="slides")
    validate = slide_module().validate_slide_plan
    validate(proposal("title", pageid=0, page_title="Solar System"), document)
    validate(proposal("earth", pageid=1, page_title="Earth"), document)


def test_slide_policy_requires_first_heading_to_name_the_page() -> None:
    with pytest.raises(ValueError, match="without a page_title"):
        slide_module().validate_slide_plan(
            proposal("title", pageid=0, page_title=None), StatusDocument(session_id="slides")
        )


def test_slide_policy_rejects_renaming_page_after_content_exists(tmp_path: Path) -> None:
    agent = StreamingAgent(
        name="slides-policy",
        skill_root=Path("skills"),
        skill_name="live-slides",
        workspace_parent=tmp_path,
    )
    internal_renderboard(agent).create_item(0, "title", "<h1>Solar System</h1>")
    with pytest.raises(ValueError, match="requires a new pageid"):
        slide_module().validate_slide_plan(
            proposal("earth-title", pageid=0, page_title="Earth"), agent.read_status()
        )


def test_slide_policy_allows_repeating_current_page_title(tmp_path: Path) -> None:
    agent = StreamingAgent(
        name="slides-policy-repeat-title",
        skill_root=Path("skills"),
        skill_name="live-slides",
        workspace_parent=tmp_path,
    )
    internal_renderboard(agent).create_item(0, "title", "<h1>Solar System</h1>")
    page_title = agent.read_status().renderboard.pages[0].title
    slide_module().validate_slide_plan(
        proposal("subtitle", pageid=0, page_title=page_title), agent.read_status()
    )


def test_slide_policy_allows_page_creation_record_then_block() -> None:
    agent = StreamingAgent(
        name="slides-policy-page",
        skill_root=Path("skills"),
        skill_name="live-slides",
        workspace_parent=Path("/tmp/interax-slide-policy-page"),
    )
    internal_renderboard(agent).create_item(0, "title", "<h1>Solar System</h1>")
    proposal_value = proposal("earth-title", pageid=1, page_title="Earth")
    slide_module().validate_slide_plan(proposal_value, agent.read_status())


def test_two_subjects_cannot_share_a_new_slide() -> None:
    first = proposal("orbit", pageid=1, page_title="Orbit")
    second = proposal("gravity", pageid=1, page_title="Gravity")
    with pytest.raises(ValueError, match="requires a new pageid"):
        slide_module().validate_slide_plan(
            PlanProposal(items=first.items + second.items), StatusDocument(session_id="slides")
        )


def test_chart_edit_preserves_page_subject(tmp_path: Path) -> None:
    agent = StreamingAgent(
        name="edit", skill_root=Path("skills"), skill_name="live-slides", workspace_parent=tmp_path
    )
    board = internal_renderboard(agent)
    board.create_item(0, "chart", "<p>Revenue</p>")
    document = agent.read_status()
    plan = proposal("chart", pageid=0, page_title=None)
    operation = plan.items[0].renderboard_operation
    assert operation is not None
    edit = operation.model_copy(update={"action": "update_item", "content": "<p>Revenue ($)</p>"})
    validate = slide_module().validate_slide_plan
    for title in (None, "Different subject"):
        block = plan.items[0].model_copy(
            update={
                "kind": "diagram",
                "renderboard_operation": edit.model_copy(update={"page_title": title}),
            }
        )
        if title is None:
            validate(PlanProposal(items=(block,)), document)
        else:
            with pytest.raises(ValueError, match="requires a new pageid"):
                validate(PlanProposal(items=(block,)), document)
