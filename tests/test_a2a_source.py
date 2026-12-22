"""Delivery selection from real Interax plan and revision contracts."""

# ruff: noqa: E402 -- The A2A integration is an optional installation extra.
from pathlib import Path
from unittest.mock import AsyncMock, create_autospec

import pytest

pytest.importorskip("a2a")

from google.protobuf.json_format import MessageToDict

from a2a_adapters.artifacts import content_projection, page_changes
from a2a_adapters.source import read_snapshot
from interax_work.harness.service import SessionService
from interax_work.plans import (
    ItemRecord,
    ItemRevision,
    RenderboardItem,
    RenderboardPage,
    RenderboardRevision,
    RenderboardState,
    RequestRecord,
    StatusDocument,
)
from interax_work.status import StatusStore, delivery_snapshot
from tests.test_skill_runtime import root_config

from .helpers import item


@pytest.fixture
def document(tmp_path: Path) -> StatusDocument:
    (tmp_path / "page.html").write_text("<html>页面</html>")
    generation = item(
        "generate",
        kind="component",
        request_id="request",
        files=(),
        status="processing",
        generate_content=True,
        renderboard_operation={
            "action": "create_item",
            "pageid": 0,
            "item_id": "card",
            "content": "placeholder",
        },
    )
    return StatusDocument(
        session_id="session",
        request_history=(RequestRecord(request_id="request", input="制作页面"),),
        plan_items=(generation,),
        renderboard=RenderboardState(
            pages=(RenderboardPage(pageid=0, html_path="page.html", abstract="餐厅介绍"),),
            items=(
                RenderboardItem(
                    pageid=0,
                    item_id="card",
                    title="餐厅卡片",
                    abstract="餐厅信息",
                    html_path="card.html",
                    active_revision=0,
                    revisions=(
                        RenderboardRevision(
                            revision=0,
                            html_path="card.html",
                            abstract="餐厅信息",
                            plan_item_id="generate",
                            content="<div>计划占位内容</div>",
                        ),
                    ),
                ),
            ),
        ),
    )


def test_placeholder_then_generated_content_before_task_completion(
    document: StatusDocument,
    tmp_path: Path,
) -> None:
    before = content_projection(delivery_snapshot(document, tmp_path), "http://test/files")
    assert MessageToDict(before.artifacts["presentation"].parts[0].data)["pages"] == []
    component = document.renderboard.items[0]
    completed = document.model_copy(
        update={
            "plan_items": (document.plan_items[0].model_copy(update={"status": "done"}),),
            "renderboard": document.renderboard.model_copy(
                update={
                    "items": (
                        component.model_copy(
                            update={
                                "active_revision": 1,
                                "revisions": (
                                    *component.revisions,
                                    component.revisions[0].model_copy(
                                        update={
                                            "revision": 1,
                                            "content": "<h1>餐厅已生成</h1>",
                                        }
                                    ),
                                ),
                            }
                        ),
                    ),
                }
            ),
        }
    )
    after = content_projection(delivery_snapshot(completed, tmp_path), "http://test/files")
    assert completed.request_history[0].state == "received"
    assert len(MessageToDict(after.artifacts["presentation"].parts[0].data)["pages"]) == 1
    notice = page_changes(before.pages[("presentation", "0")], after.pages[("presentation", "0")])
    assert "已有可见内容" in notice and "餐厅信息" in notice
    # A new generating operation leaves the previous completed revision available.
    updating = completed.model_copy(
        update={
            "plan_items": (
                *completed.plan_items,
                document.plan_items[0].model_copy(
                    update={
                        "id": "update",
                        "status": "processing",
                    }
                ),
            ),
        }
    )
    assert not delivery_snapshot(updating, tmp_path).items[0].hidden


def test_direct_content_can_start_at_revision_zero(
    document: StatusDocument, tmp_path: Path
) -> None:
    direct = document.model_copy(
        update={
            "plan_items": (document.plan_items[0].model_copy(update={"generate_content": False}),),
        }
    )
    projection = content_projection(delivery_snapshot(direct, tmp_path), "http://test/files")
    assert projection.pages[("presentation", "0")].ready_content is not None


@pytest.mark.parametrize("state", ["pending", "processing", "superseded"])
def test_unsuccessful_generation_does_not_publish_placeholder(
    document: StatusDocument,
    tmp_path: Path,
    state: str,
) -> None:
    document = document.model_copy(
        update={
            "plan_items": (document.plan_items[0].model_copy(update={"status": state}),),
        }
    )
    assert delivery_snapshot(document, tmp_path).items[0].hidden


def test_research_files_and_worker_reports_are_not_delivered(document: StatusDocument) -> None:
    research = ItemRecord(
        id="file:research-notes.md",
        kind="file",
        abstract="内部资料",
        active_revision=1,
        revisions=(ItemRevision(revision=1, abstract="内部资料", content="原始研究资料" * 5000),),
    )
    document = document.model_copy(
        update={
            "items": (research,),
            "request_history": (
                document.request_history[0].model_copy(
                    update={
                        "state": "completed",
                        "answer": "Research finished; next step: build the page",
                    }
                ),
            ),
        }
    )
    snapshot = delivery_snapshot(document)
    assert snapshot.requests[0].answer is None
    assert (
        "content:file:research-notes.md"
        not in content_projection(snapshot, "http://test").artifacts
    )
    # A completed explicit answer remains available, including in mixed visual tasks.
    answered = document.model_copy(
        update={
            "plan_items": (
                *document.plan_items,
                item(
                    "old-answer",
                    kind="answer",
                    files=(),
                    request_id="old",
                    status="done",
                    abstract="旧答案",
                ),
                item(
                    "answer",
                    kind="answer",
                    files=(),
                    request_id="request",
                    status="done",
                    abstract="给用户的答案",
                ),
            )
        }
    )
    assert delivery_snapshot(answered).requests[0].answer == "给用户的答案"


async def test_adapter_obtains_work_delivery_snapshot(
    document: StatusDocument, tmp_path: Path
) -> None:
    snapshot = delivery_snapshot(document, tmp_path)
    service = create_autospec(SessionService, instance=True)
    service.delivery_snapshot = AsyncMock(return_value=snapshot)
    assert await read_snapshot(service, "session") is snapshot
    service.delivery_snapshot.assert_awaited_once_with("session")
    service.status_source.assert_not_called()


async def test_work_service_resolves_persisted_delivery_content(
    document: StatusDocument, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspaces" / "session"
    workspace.mkdir(parents=True)
    (workspace / "page.html").write_text("<h1>Work resolved content</h1>")
    StatusStore(workspace).initialize(document)
    service = SessionService(root_config(), workspace_parent=workspace.parent, skill_root="skills")
    try:
        snapshot = await service.delivery_snapshot("session")
        assert "<h1>Work resolved content</h1>" in snapshot.model_dump_json()
    finally:
        await service.close()
