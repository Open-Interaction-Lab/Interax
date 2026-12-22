"""Offline checks for the event matching used by live voice acceptance."""

import pytest

from tests.voice.live_a2a import (
    TERMINAL_STATES,
    accepted_submission,
    html_pages,
    task_state,
    task_update,
)


def test_acceptance_requires_a_task_and_context():
    result = {"status": "accepted", "agent": "a", "task_id": "t", "context_id": "c"}
    assert accepted_submission({"type": "a2a_submission", "result": result}) == result
    assert (
        accepted_submission({"type": "a2a_submission", "result": {**result, "status": "result"}})
        is None
    )
    assert (
        accepted_submission({"type": "a2a_submission", "result": {**result, "context_id": ""}})
        is None
    )
    assert accepted_submission({"type": "a2a_task", "result": result}) is None


@pytest.mark.parametrize(
    "state",
    ["completed", "failed", "canceled", "rejected", "working", "input_required", "auth_required"],
)
def test_task_matching_does_not_confuse_other_agents_or_tasks(state):
    task = {"id": "t", "status": {"state": "TASK_STATE_" + state.upper()}}
    data = {"type": "a2a_task", "agent": "a", "task": task}
    assert task_update(data, "a", "t") == task
    assert task_update(data, "b", "t") is None
    assert task_update(data, "a", "other") is None
    assert task_state(task) == state
    assert (state in TERMINAL_STATES) == (state in {"completed", "failed", "canceled", "rejected"})


def test_only_authored_pages_of_the_selected_task_count_as_html_delivery():
    page = {"id": "p", "html": "<h1>Ready</h1>"}
    data = {
        "type": "renderable_html",
        "agent": "a",
        "taskId": "t",
        "data": {"pages": [{"id": "blank", "html": " "}, page]},
    }
    assert html_pages(data, "a", "t") == [page]
    assert not html_pages(data, "b", "t")
    assert not html_pages(data, "a", "other")
    assert not html_pages({**data, "type": "renderable_html_error"}, "a", "t")
