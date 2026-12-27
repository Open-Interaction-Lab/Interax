"""Narration artifact projection through the application's A2A publisher."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager, closing
from pathlib import Path
from typing import Any, cast

import pytest

pytest.importorskip("a2a")
pytest.importorskip("pipecat")
pytest.importorskip("sqlalchemy")

from a2a.types import Task, TaskArtifactUpdateEvent, TaskState
from google.protobuf.json_format import MessageToDict
from interax_live_lecture.artifacts import EXTENSION as NARRATION_EXTENSION
from interax_live_lecture.artifacts import narration_steps
from interax_live_lecture.narration import Narration
from interax_live_lecture.narrator import _Track
from interax_live_lecture.publisher import NarrationPublisher

import a2a_adapters.runtime as adapter_runtime
from a2a_adapters.extensions import ArtifactPublisher
from a2a_adapters.runtime import AdapterRuntime
from a2a_adapters.store import AdapterStore
from interax_voice.backend.interface import BackendInterface
from interax_voice.config import A2AConfig
from interax_work.harness import SessionService
from interax_work.status_view import StatusSnapshot
from tests.test_a2a_adapter import (
    MemoryBackend,
    message,
    patch_memory_snapshots,
    presentation,
    set_page,
    terminal,
    wait_task,
)
from tests.test_a2a_adapter import (
    runtime_fixture as framework_runtime,
)


@pytest.fixture(autouse=True)
def controlled_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_memory_snapshots(monkeypatch)


@asynccontextmanager
async def runtime_fixture(path: Path) -> AsyncIterator[tuple[AdapterRuntime, MemoryBackend]]:
    async with framework_runtime(path, (NarrationPublisher(),)) as runtime:
        yield runtime


NARRATED = frozenset({NARRATION_EXTENSION})


def spoken_page(*steps: Any) -> str:
    """Item content the way a lecture slide carries what the voice says, step by step."""
    script = {
        "version": 1,
        "title": "t",
        "steps": [step if isinstance(step, dict) else {"say": step} for step in steps],
    }
    return (
        '<div class="lec"></div><script type="application/json" id="lecture-script">'
        f"{json.dumps(script, ensure_ascii=False)}</script>"
    )


def narration(task: Task) -> dict[str, Any] | None:
    artifact = next((a for a in task.artifacts if a.artifact_id == "narration"), None)
    if artifact is None:
        return None
    assert list(artifact.extensions) == [NARRATION_EXTENSION]
    return MessageToDict(artifact.parts[0].data)


def spoken(task: Task) -> list[tuple[str, int, str]]:
    data = narration(task)
    return [(s["pageId"], int(s["step"]), s["text"]) for s in (data or {}).get("steps", [])]


def complete_request(backend: MemoryBackend, session: str) -> None:
    snapshot = backend.snapshots[session]
    latest = snapshot.requests[-1].model_copy(update={"state": "completed", "abstract": "完成"})
    backend.snapshots[session] = snapshot.model_copy(
        update={"requests": (*snapshot.requests[:-1], latest)}
    )


async def test_narration_says_what_every_page_shows(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        set_page(backend, session, 1, text=spoken_page("先看结论。"))
        told = await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 2)
        # A frontend's model cannot look at the pages; it is told what each of them shows.
        assert cast(dict[str, Any], narration(told))["pages"] == [
            {"pageId": "0", "title": "页面 0", "shows": "完整元素摘要"},
            {"pageId": "1", "title": "页面 1", "shows": "完整元素摘要"},
        ]


async def test_narration_projects_a_readable_title_from_a_saved_page(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲条件概率"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("先看分母。"))
        snapshot = backend.snapshots[session]
        board = snapshot.renderboard
        saved = board.pages[0].model_copy(update={"title": r"条件概率：$15 \div 40$"})
        backend.snapshots[session] = snapshot.model_copy(
            update={"renderboard": board.model_copy(update={"pages": (saved,)})},
        )
        told = await wait_task(runtime, task.id, lambda t: narration(t) is not None)
        data = narration(told)
        assert data is not None
        assert data["pages"][0]["title"] == data["steps"][0]["pageTitle"] == "条件概率：15 ÷ 40"


async def test_narration_reference_does_not_republish_unchanged_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 1)
        repeated = asyncio.Event()
        unchanged_snapshot = backend.snapshots[session]
        read_snapshot = adapter_runtime.read_snapshot
        reads = 0

        async def observe(service: SessionService, session_id: str) -> StatusSnapshot:
            nonlocal reads
            snapshot = await read_snapshot(service, session_id)
            if snapshot is unchanged_snapshot:
                reads += 1
                if reads == 2:
                    repeated.set()
            return snapshot

        async with aclosing(runtime.watch(task.id)) as stream:
            first = await anext(stream)
            assert isinstance(first, Task)
            monkeypatch.setattr(adapter_runtime, "read_snapshot", observe)
            await asyncio.wait_for(repeated.wait(), timeout=5)
            # The second read runs under the runtime lock, through publication.
            async with runtime.lock:
                unchanged = await runtime.get(task.id)
                set_page(backend, session, 0, text=spoken_page("换一种讲法。"))
            event = await asyncio.wait_for(anext(stream), timeout=5)
            assert isinstance(event, TaskArtifactUpdateEvent)
            assert event.artifact.artifact_id == "presentation"
            assert MessageToDict(event.artifact.parts[0].data)["htmlVersion"] == (
                presentation(first)["htmlVersion"] + 1
            )

        data = narration(unchanged)
        assert data is not None and data["htmlId"] == presentation(first)["htmlId"]
        assert "htmlVersion" not in data
        assert presentation(unchanged)["htmlVersion"] == presentation(first)["htmlVersion"]

        complete_request(backend, session)
        done = await terminal(runtime, task.id)
        assert presentation(done)["htmlVersion"] == presentation(first)["htmlVersion"] + 1
        data = narration(done)
        assert data is not None and data["complete"] is True and "htmlVersion" not in data


async def test_narration_carries_the_record_a_page_was_drawn_from(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        record = '{"title":"a \\u003c b","points":[{"text":"结论"}]}'
        set_page(
            backend,
            session,
            0,
            text=spoken_page("开场。")
            + f'<script type="application/json" id="lecture-source">{record}</script>',
        )
        told = await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 1)
        assert cast(dict[str, Any], narration(told))["pages"] == [
            {
                "pageId": "0",
                "title": "页面 0",
                "shows": "完整元素摘要",
                "source": '{"title": "a < b", "points": [{"text": "结论"}]}',
            }
        ]


def test_a_page_put_in_the_middle_takes_back_nothing_that_was_published() -> None:
    def said(page: str, request: str) -> list[dict[str, Any]]:
        return [{"id": f"{page}:0", "pageId": page, "text": page, "requestId": request}]

    lecture = [("0", said("0", "r0")), ("1", said("1", "r0")), ("2", said("2", "r0"))]
    # A follow-up put page 7 after page 0; only its picture is there, its words are not.
    waiting = [lecture[0], ("7", None), *lecture[1:]]
    order = ["r0", "r1"]

    held = narration_steps(waiting, {}, complete=False, requests=order, waiting={"7": "r1"})
    assert [step["pageId"] for step in held] == ["0", "1", "2"]

    written = [lecture[0], ("7", said("7", "r1")), *lecture[1:]]
    told = narration_steps(written, {}, complete=False, requests=order, waiting={"7": "r1"})
    # What the lecture had published keeps its place; the new page's words come after it.
    assert [(step["pageId"], step.get("turn", 0)) for step in told] == [
        ("0", 0),
        ("1", 0),
        ("2", 0),
        ("7", 1),
    ]
    # A page of the lecture itself that is not written yet still holds back those after it.
    early = narration_steps([lecture[0], ("1", None), lecture[2]], {}, complete=False)
    assert [step["pageId"] for step in early] == ["0"]


async def test_narration_follows_the_pages_in_lecture_order(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        first = await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 1)
        data = narration(first)
        assert data is not None and data["complete"] is False
        assert data["htmlId"] == presentation(first)["htmlId"]
        assert data["steps"][0]["pageTitle"] == "页面 0" and data["steps"][0]["id"]
        # Page 2 is ready before page 1 has its script: it waits, so the order never changes.
        set_page(backend, session, 1, text="<p>正在生成</p>")
        set_page(backend, session, 2, text=spoken_page("", "第三页第一步。"))
        await asyncio.sleep(0.05)
        assert spoken(await runtime.get(task.id)) == [("0", 0, "开场。")]
        choice = [
            {"text": "甲", "right": False, "say": "不是这个。"},
            {"text": "乙", "right": True, "say": "答对了。"},
        ]
        set_page(
            backend,
            session,
            1,
            text=spoken_page("先看结论。", {"say": "选哪个？", "choice": choice}),
        )
        grown = await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 4)
        assert spoken(grown) == [
            ("0", 0, "开场。"),
            ("1", 0, "先看结论。"),
            ("1", 1, "选哪个？"),
            ("2", 1, "第三页第一步。"),
        ]
        steps = cast(dict[str, Any], narration(grown))["steps"]
        assert steps[2]["choice"] == choice and "choice" not in steps[1]
        assert steps[0]["id"] == cast(dict[str, Any], narration(first))["steps"][0]["id"]
        complete_request(backend, session)
        done = await terminal(runtime, task.id)
        assert cast(dict[str, Any], narration(done))["complete"] is True
        assert spoken(done) == spoken(grown)


async def test_a_later_task_narrates_only_what_it_adds_or_changes(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        set_page(backend, session, 1, text=spoken_page("先看结论。"))
        await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 2)
        complete_request(backend, session)
        await terminal(runtime, task.id)

        follow_up = cast(
            Task,
            await runtime.send(message("为什么要直角？", context_id=task.context_id), NARRATED),
        )
        set_page(backend, session, 1, text=spoken_page("先看结论，这次换个说法。"))
        set_page(backend, session, 2, text=spoken_page("因为只有直角才成立。"))
        added = await wait_task(runtime, follow_up.id, lambda t: len(spoken(t)) == 2)
        assert spoken(added) == [
            ("1", 0, "先看结论，这次换个说法。"),
            ("2", 0, "因为只有直角才成立。"),
        ]


async def test_each_preparation_task_publishes_all_available_pages(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, first.id)) == [("0", 0, "开场。")]

        second = cast(
            Task,
            await runtime.send(
                message(
                    "预备补充例子",
                    context_id=first.context_id,
                    metadata={"preparation": True, "narration_incremental": True},
                ),
                NARRATED,
            ),
        )
        # Existing pages are available for handoff while the second task is still working.
        current = await wait_task(runtime, second.id, lambda t: bool(spoken(t)))
        assert spoken(current) == [("0", 0, "开场。")]
        assert [page["id"] for page in presentation(current)["pages"]] == ["0"]

        set_page(backend, session, 1, text=spoken_page("看一个例子。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, second.id)) == [
            ("0", 0, "开场。"),
            ("1", 0, "看一个例子。"),
        ]


async def test_first_regular_task_after_preparation_narrates_retained_and_new_pages(
    tmp_path: Path,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        set_page(backend, session, 1, text=spoken_page("原来的结论。"))
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(message("按我的基础调整", context_id=prepared.context_id), NARRATED),
        )
        planning = await wait_task(
            runtime,
            formal.id,
            lambda task: any(article.artifact_id == "presentation" for article in task.artifacts),
        )
        assert spoken(planning) == []
        set_page(backend, session, 1, text=spoken_page("换个讲法。"))
        set_page(backend, session, 2, text=spoken_page("再看一个例子。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, formal.id)) == [
            ("0", 0, "开场。"),
            ("1", 0, "换个讲法。"),
            ("2", 0, "再看一个例子。"),
        ]

        followup = cast(
            Task, await runtime.send(message("再补一道题", context_id=formal.context_id), NARRATED)
        )
        set_page(backend, session, 3, text=spoken_page("补一道题。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, followup.id)) == [("3", 0, "补一道题。")]


@pytest.mark.parametrize("preparation_working", [True, False])
async def test_first_formal_revision_waits_for_the_rewritten_opening(
    tmp_path: Path,
    preparation_working: bool,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("旧开场。"))
        set_page(backend, session, 1, text=spoken_page("原结论。"))
        ready = await wait_task(runtime, prepared.id, lambda task: len(spoken(task)) == 2)
        assert spoken(ready)[0] == ("0", 0, "旧开场。")
        if not preparation_working:
            complete_request(backend, session)
            await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(
                message(
                    "重写首页并加例题",
                    context_id=prepared.context_id,
                    task_id=prepared.id if preparation_working else "",
                ),
                NARRATED,
            ),
        )
        assert (formal.id == prepared.id) == preparation_working
        assert not spoken(formal)

        set_page(backend, session, 2, text=spoken_page("新例题。"))
        partial = await wait_task(
            runtime,
            formal.id,
            lambda task: (
                any(a.artifact_id == "presentation" for a in task.artifacts)
                and len(presentation(task)["pages"]) == 3
            ),
        )
        assert not spoken(partial)
        current_request = backend.snapshots[session].requests[-1].request_id
        set_page(backend, session, 0, text=spoken_page("新开场。"), request_id=current_request)
        opening = await wait_task(
            runtime,
            formal.id,
            lambda task: bool(spoken(task)),
        )
        assert "新开场。" in presentation(opening)["pages"][0]["html"]
        assert spoken(opening) == [("0", 0, "新开场。")]
        assert not cast(dict[str, Any], narration(opening))["complete"]
        complete_request(backend, session)
        assert spoken(await terminal(runtime, formal.id)) == [
            ("0", 0, "新开场。"),
            ("1", 0, "原结论。"),
            ("2", 0, "新例题。"),
        ]


@pytest.mark.parametrize("adds_page", [False, True])
async def test_explicit_incremental_task_after_preparation_only_narrates_changes(
    tmp_path: Path, adds_page: bool
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        incremental = cast(
            Task,
            await runtime.send(
                message(
                    "准备补板",
                    context_id=prepared.context_id,
                    metadata={"narration_incremental": True},
                ),
                NARRATED,
            ),
        )
        if adds_page:
            set_page(backend, session, 1, text=spoken_page("补充例子。"))
        complete_request(backend, session)
        done = await terminal(runtime, incremental.id)
        if adds_page:
            assert spoken(done) == [("1", 0, "补充例子。")]
        else:
            assert not {"presentation", "narration"} & {a.artifact_id for a in done.artifacts}


async def test_failed_first_regular_delegation_leaves_prepared_pages_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        async def fail(session_id: str, goal: str) -> str:
            raise RuntimeError("failed to submit")

        with monkeypatch.context() as patch:
            patch.setattr(backend, "delegate", fail)
            failed = cast(
                Task,
                await runtime.send(message("开始讲课", context_id=prepared.context_id), NARRATED),
            )
        assert failed.status.state == TaskState.TASK_STATE_FAILED

        retry = cast(
            Task, await runtime.send(message("重新开始", context_id=prepared.context_id), NARRATED)
        )
        complete_request(backend, session)
        assert spoken(await terminal(runtime, retry.id)) == [("0", 0, "开场。")]


@pytest.mark.parametrize(
    ("preparation", "expected_steps"), [(True, [("0", 0, "开场。")]), ("true", [])]
)
async def test_message_appended_to_a_running_preparation_controls_context_history(
    tmp_path: Path, preparation: bool | str, expected_steps: list[tuple[str, int, str]]
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        steering = message("补充要求", task_id=prepared.id, metadata={"preparation": preparation})
        appended = cast(Task, await runtime.send(steering, NARRATED))
        assert appended.id == prepared.id
        received = next(m for m in appended.history if m.message_id == steering.message.message_id)
        assert MessageToDict(received.metadata)["preparation"] == preparation
        complete_request(backend, session)
        assert spoken(await terminal(runtime, prepared.id)) == [("0", 0, "开场。")]

        followup = cast(
            Task, await runtime.send(message("继续讲课", context_id=prepared.context_id), NARRATED)
        )
        complete_request(backend, session)
        assert spoken(await terminal(runtime, followup.id)) == expected_steps


@pytest.mark.parametrize("preparation", [True, False])
async def test_first_handoff_uses_page_order_with_adapter_history(
    tmp_path: Path,
    preparation: bool,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(
            Task, await runtime.send(message("准备开篇", metadata={"preparation": True}), NARRATED)
        )
        session, first, _ = backend.submissions[-1]
        set_page(backend, session, 0, text=spoken_page("开场。"), request_id=first)
        await runtime.send(
            message("新增例题", task_id=task.id, metadata={"preparation": preparation}), NARRATED
        )
        second = backend.submissions[-1][1]
        set_page(backend, session, 1, text=spoken_page("例题。"), request_id=second)
        complete_request(backend, session)
        snapshot = MessageToDict(await terminal(runtime, task.id))

    async with BackendInterface(config=A2AConfig()) as voice:
        receiver = Narration(voice)
        await receiver.start()
        heard = []

        async def collect(update):
            if update.data:
                heard.append(update)

        subscription = receiver.subscribe(collect)
        await voice._update_task("a", snapshot)
        await receiver.flush()
        await subscription.flush()
        (update,) = heard
        track = _Track(("a", task.id))
        track.steps = update.data["steps"]
        track.prepared_through = update.prepared_through
        first_step = track.next()
        assert first_step is not None and first_step["text"] == "开场。"
        await receiver.close()


async def test_legacy_context_with_a_delegation_keeps_its_delivery_baseline(tmp_path: Path) -> None:
    database = tmp_path / "state.sqlite3"
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = cast(Task, await runtime.send(message("讲第一课"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("已经交付。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, first.id)) == [("0", 0, "已经交付。")]

    with closing(sqlite3.connect(database)) as legacy, legacy:
        legacy.execute("ALTER TABLE adapter_contexts DROP COLUMN had_non_preparation")
    runtime = AdapterRuntime(
        cast(SessionService, backend),
        AdapterStore(database),
        artifact_publishers=(NarrationPublisher(),),
        public_url="http://test",
        poll_interval=0.01,
    )
    await runtime.start()
    try:
        task = cast(
            Task, await runtime.send(message("继续", context_id=first.context_id), NARRATED)
        )
        set_page(backend, session, 1, text=spoken_page("新增一页。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, task.id)) == [("1", 0, "新增一页。")]
    finally:
        await runtime.close()


async def test_context_history_survives_migration_and_restart(tmp_path: Path) -> None:
    database = tmp_path / "old.sqlite3"
    backend = MemoryBackend()
    session = (await backend.create_session()).session_id
    set_page(backend, session, 0, text=spoken_page("保留下来的页面。"))
    with closing(sqlite3.connect(database)) as legacy, legacy:
        legacy.execute(
            "CREATE TABLE adapter_contexts "
            "(context_id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE)"
        )
        legacy.execute("INSERT INTO adapter_contexts VALUES (?, ?)", ("old-context", session))

    for expected in ([("0", 0, "保留下来的页面。")], []):
        runtime = AdapterRuntime(
            cast(SessionService, backend),
            AdapterStore(database),
            artifact_publishers=(NarrationPublisher(),),
            public_url="http://test",
            poll_interval=0.01,
        )
        await runtime.start()
        try:
            task = cast(
                Task, await runtime.send(message("继续", context_id="old-context"), NARRATED)
            )
            complete_request(backend, session)
            assert spoken(await terminal(runtime, task.id)) == expected
        finally:
            await runtime.close()


async def test_snapshot_only_publisher_still_initializes(tmp_path: Path) -> None:
    class SnapshotOnlyPublisher:
        uri = NARRATION_EXTENSION
        description = NarrationPublisher.description
        media_type = NarrationPublisher.media_type
        project = NarrationPublisher().project

        def initialize(self, snapshot: StatusSnapshot) -> object:
            return NarrationPublisher().initialize(snapshot)

    publisher: ArtifactPublisher = SnapshotOnlyPublisher()
    async with framework_runtime(tmp_path, (publisher,)) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲课"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        complete_request(backend, session)
        assert spoken(await terminal(runtime, task.id)) == [("0", 0, "开场。")]


async def test_removal_only_task_publishes_narration_removals(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        original = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        for page_id in range(3):
            set_page(backend, session, page_id, text=spoken_page(f"第 {page_id + 1} 页。"))
        complete_request(backend, session)
        before = await terminal(runtime, original.id)
        assert len(spoken(before)) == 3

        removal = cast(
            Task,
            await runtime.send(message("删除两页", context_id=original.context_id), NARRATED),
        )
        for page_id in (0, 2):
            set_page(backend, session, page_id, deleted=True)
        complete_request(backend, session)
        after = await terminal(runtime, removal.id)
        data = narration(after)
        assert data is not None
        assert data["steps"] == []
        assert data["deletedPageIds"] == ["0", "2"]
        assert [page["pageId"] for page in data["pages"]] == ["1"]
        assert presentation(after)["htmlId"] == presentation(before)["htmlId"]
        assert [page["id"] for page in presentation(after)["pages"]] == ["1"]


async def test_what_a_follow_up_adds_to_a_running_task_is_marked_to_be_said_first(
    tmp_path: Path,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session, lecture, _ = backend.submissions[-1]
        set_page(backend, session, 0, text=spoken_page("开场。"), request_id=lecture)
        set_page(backend, session, 1, text=spoken_page("先看结论。"), request_id=lecture)
        await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 2)

        # The lecture is still being made when the learner asks for an example: same Task.
        same = cast(
            Task,
            await runtime.send(message("追问：加一道例题", context_id=task.context_id), NARRATED),
        )
        assert same.id == task.id
        asked = backend.submissions[-1][1]
        set_page(backend, session, 2, text=spoken_page("来看一道例题。"), request_id=asked)
        grown = await wait_task(runtime, task.id, lambda t: len(spoken(t)) == 3)

        steps = cast(dict[str, Any], narration(grown))["steps"]
        assert spoken(grown)[-1] == ("2", 0, "来看一道例题。")
        # The step says which of the Task's requests wrote it, so a speaker can take it first.
        assert [int(step.get("turn", 0)) for step in steps] == [0, 0, 1]
        assert all("requestId" not in step for step in steps)


async def test_a_page_that_never_gets_a_script_is_passed_over_at_the_end(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲讲勾股定理"), NARRATED))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text="<p>没有讲稿的页面</p>")
        set_page(backend, session, 1, text=spoken_page("第二页。"))
        await asyncio.sleep(0.05)
        assert narration(await runtime.get(task.id)) is None
        complete_request(backend, session)
        done = await terminal(runtime, task.id)
        assert spoken(done) == [("1", 0, "第二页。")]
        assert cast(dict[str, Any], narration(done))["complete"] is True


async def test_narration_is_only_published_to_a_client_that_enabled_it(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message("讲讲勾股定理"))
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("开场。"))
        complete_request(backend, session)
        done = await terminal(runtime, task.id)
        assert narration(done) is None
        assert [p["id"] for p in presentation(done)["pages"]] == ["0"]


@pytest.mark.parametrize("marker", ["【开课例子】", "[Opening example] "])
async def test_private_example_never_becomes_a_standalone_script(
    tmp_path: Path,
    marker: str,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(
                message(marker + "Regression", metadata={"preparation": True}), NARRATED
            ),
        )
        session, draft, _ = backend.submissions[-1]
        set_page(backend, session, 0, text=spoken_page("Private example."), request_id=draft)
        complete_request(backend, session)
        assert not spoken(await terminal(runtime, prepared.id))
        formal = cast(
            Task,
            await runtime.send(
                message("Teach regression.\n[Start lesson]", context_id=prepared.context_id),
                NARRATED,
            ),
        )
        request_id = backend.submissions[-1][1]
        set_page(backend, session, 0, text=spoken_page("Grade three."), request_id=request_id)
        complete_request(backend, session)
        assert spoken(await terminal(runtime, formal.id)) == [("0", 0, "Grade three.")]


def test_narration_model_reference_exposes_continuous_ready_prefix_and_monotonic_append() -> None:
    from interax_live_lecture.narration import model_reference

    from voice_intent.engine import _is_monotonic_append, _value_has_usable_content

    def make_artifact(
        steps: list[dict[str, Any]],
        pages: list[dict[str, str]],
        *,
        complete: bool,
    ) -> dict[str, Any]:
        return {
            "artifactId": "narration",
            "extensions": [NARRATION_EXTENSION],
            "parts": [
                {
                    "mediaType": "application/json",
                    "data": {
                        "narrationId": "urn:narration:bayes",
                        "htmlId": "urn:html:bayes",
                        "steps": steps,
                        "pages": pages,
                        "complete": complete,
                    },
                }
            ],
        }

    empty_ref = model_reference(make_artifact([], [], complete=False))
    assert empty_ref[0]["ready_pages"] == []
    assert empty_ref[0]["ready_prefix_count"] == 0
    assert empty_ref[0]["can_start_now"] is False
    assert empty_ref[0]["complete"] is False
    assert _value_has_usable_content(empty_ref) is False

    page0_steps = [
        {
            "id": "0:0:a",
            "pageId": "0",
            "pageTitle": "贝叶斯定理：用证据更新信念",
            "step": 0,
            "text": "开场。",
        }
    ]
    ref_p1 = model_reference(
        make_artifact(
            page0_steps,
            [{"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "shows": "封面"}],
            complete=False,
        )
    )
    assert [
        {k: v for k, v in entry.items() if k != "digest"} for entry in ref_p1[0]["ready_pages"]
    ] == [{"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "steps": 1}]
    assert isinstance(ref_p1[0]["ready_pages"][0]["digest"], str)
    assert len(ref_p1[0]["ready_pages"][0]["digest"]) == 12
    assert ref_p1[0]["ready_prefix_count"] == 1
    assert ref_p1[0]["can_start_now"] is True
    assert ref_p1[0]["complete"] is False
    assert _value_has_usable_content(ref_p1) is True

    # Bayes 25.2s snapshot: 3 ready pages (9 steps) + page 3 still generating, complete=False.
    bayes_3pages_steps = [
        *page0_steps,
        *[
            {
                "id": f"1:{i}:b",
                "pageId": "1",
                "pageTitle": "为什么直觉常常出错",
                "step": i,
                "text": f"步{i}",
            }
            for i in range(4)
        ],
        *[
            {
                "id": f"2:{i}:c",
                "pageId": "2",
                "pageTitle": "医疗检测中的假阳性陷阱",
                "step": i,
                "text": f"步{i}",
            }
            for i in range(4)
        ],
    ]
    bayes_pages_view = [
        {"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "shows": "封面"},
        {"pageId": "1", "title": "为什么直觉常常出错", "shows": "图解"},
        {"pageId": "2", "title": "医疗检测中的假阳性陷阱", "shows": "图解"},
        {"pageId": "3", "title": "公式解剖", "shows": "占位"},
    ]
    ref_p3 = model_reference(make_artifact(bayes_3pages_steps, bayes_pages_view, complete=False))
    assert [
        {k: v for k, v in entry.items() if k != "digest"} for entry in ref_p3[0]["ready_pages"]
    ] == [
        {"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "steps": 1},
        {"pageId": "1", "title": "为什么直觉常常出错", "steps": 4},
        {"pageId": "2", "title": "医疗检测中的假阳性陷阱", "steps": 4},
    ]
    assert ref_p3[0]["ready_pages"][0]["digest"] == ref_p1[0]["ready_pages"][0]["digest"]
    assert ref_p3[0]["ready_prefix_count"] == 3
    assert ref_p3[0]["steps"] == 9
    assert ref_p3[0]["can_start_now"] is True
    assert ref_p3[0]["complete"] is False
    assert _is_monotonic_append(ref_p1, ref_p3) is True

    ref_done = model_reference(
        make_artifact(bayes_3pages_steps, bayes_pages_view[:3], complete=True)
    )
    assert ref_done[0]["complete"] is True
    assert _is_monotonic_append(ref_p3, ref_done) is True

    # Mutating page 0 title breaks monotonic append so stale reports are rejected.
    mutated_steps = [{**page0_steps[0], "pageTitle": "改写后的封面"}]
    ref_mutated = model_reference(
        make_artifact(
            mutated_steps,
            [{"pageId": "0", "title": "改写后的封面", "shows": "封面"}],
            complete=False,
        )
    )
    assert _is_monotonic_append(ref_p1, ref_mutated) is False

    # A gap in the middle stops the continuous prefix at the first unready page.
    gap_ref = model_reference(
        make_artifact(
            [
                page0_steps[0],
                {"id": "2:0:c", "pageId": "2", "pageTitle": "第三页", "step": 0, "text": "后页。"},
            ],
            [
                {"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "shows": "封面"},
                {"pageId": "1", "title": "未就绪的第二页", "shows": "占位"},
                {"pageId": "2", "title": "第三页", "shows": "图解"},
            ],
            complete=False,
        )
    )
    assert [
        {k: v for k, v in entry.items() if k != "digest"} for entry in gap_ref[0]["ready_pages"]
    ] == [{"pageId": "0", "title": "贝叶斯定理：用证据更新信念", "steps": 1}]
    assert gap_ref[0]["ready_prefix_count"] == 1


async def test_formal_revision_publishes_finalized_opening_prefix_before_course_finishes(
    tmp_path: Path,
) -> None:
    from interax_work.status_view import PlanStatus

    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(
                message("准备贝叶斯预备课", metadata={"preparation": True}), NARRATED
            ),
        )
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, text=spoken_page("旧开场。"))
        set_page(backend, session, 1, text=spoken_page("旧机制。"))
        set_page(backend, session, 2, text=spoken_page("旧总结。"))
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(
                message("结合高中概率基础微调并加强医疗诊断例题", context_id=prepared.context_id),
                NARRATED,
            ),
        )
        formal_req = backend.submissions[-1][1]

        # While page 0's revised slide plan is still processing, nothing is published yet.
        snap = backend.snapshots[session]
        p0_processing = PlanStatus(
            id="p0-slide",
            title="重写开场",
            abstract="重写开场",
            status="processing",
            kind="slide",
            request_id=formal_req,
            pageid=0,
        )
        p1_canvas_processing = PlanStatus(
            id="p1-canvas",
            title="绘制第 2 页画板",
            abstract="绘制画板",
            status="processing",
            kind="canvas",
            request_id=formal_req,
            pageid=1,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, p0_processing, p1_canvas_processing)}
        )
        set_page(
            backend,
            session,
            0,
            text=spoken_page("新开场（高中医疗诊断版）。"),
            request_id=formal_req,
        )
        await asyncio.sleep(0.05)
        assert spoken(await runtime.get(formal.id)) == []

        # Once page 0's slide plan is done (even while canvas & page 1 are still working),
        # page 0 publishes immediately as a playable prefix with complete=False!
        snap = backend.snapshots[session]
        backend.snapshots[session] = snap.model_copy(
            update={
                "plan_items": tuple(
                    plan.model_copy(update={"status": "done"}) if plan.id == "p0-slide" else plan
                    for plan in snap.plan_items
                )
            }
        )
        early = await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 1)
        assert spoken(early) == [("0", 0, "新开场（高中医疗诊断版）。")]
        early_data = narration(early)
        assert early_data is not None and early_data["complete"] is False
        assert [p["pageId"] for p in early_data["pages"]] == ["0"]

        # When revised page 1's slide lands while page 1's canvas is still processing,
        # the playable prefix grows immediately to pages 0 and 1.
        set_page(
            backend,
            session,
            1,
            text=spoken_page("新机制（条件概率树）。"),
            request_id=formal_req,
        )
        grown = await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 2)
        assert spoken(grown) == [
            ("0", 0, "新开场（高中医疗诊断版）。"),
            ("1", 0, "新机制（条件概率树）。"),
        ]
        assert cast(dict[str, Any], narration(grown))["complete"] is False

        # Completing the request releases untouched trailing page 2 with complete=True.
        complete_request(backend, session)
        done = await terminal(runtime, formal.id)
        assert spoken(done) == [
            ("0", 0, "新开场（高中医疗诊断版）。"),
            ("1", 0, "新机制（条件概率树）。"),
            ("2", 0, "旧总结。"),
        ]
        assert cast(dict[str, Any], narration(done))["complete"] is True


async def test_late_preparation_write_without_formal_ownership_is_not_published_as_ready_prefix(
    tmp_path: Path,
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(
                message("准备贝叶斯预备课", metadata={"preparation": True}), NARRATED
            ),
        )
        session, prep_req = backend.submissions[-1][:2]
        set_page(backend, session, 0, text=spoken_page("预备初稿。"), request_id=prep_req)
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(
                message("改成医疗诊断案例重讲", context_id=prepared.context_id), NARRATED
            ),
        )
        formal_req = backend.submissions[-1][1]

        # A late write from the prior preparation request alters step IDs while the formal
        # request has no confirmed slide plan yet; it must NOT be mistaken for formal output.
        set_page(backend, session, 0, text=spoken_page("预备迟到改写。"), request_id=prep_req)
        await asyncio.sleep(0.06)
        assert spoken(await runtime.get(formal.id)) == []

        # Once the formal request itself writes page 0, the prefix publishes immediately.
        set_page(backend, session, 0, text=spoken_page("正式医疗案例开场。"), request_id=formal_req)
        early = await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 1)
        assert spoken(early) == [("0", 0, "正式医疗案例开场。")]


def test_narration_model_reference_digest_first_page_guard_and_invalid_empty() -> None:
    from interax_live_lecture.narration import model_reference

    from voice_intent.engine import _is_monotonic_append, _value_has_usable_content

    def make_artifact(
        steps: list[dict[str, Any]],
        pages: list[dict[str, Any]],
        *,
        complete: bool = False,
        heard_pages: list[str] | None = None,
        deleted_pages: list[str] | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "narrationId": "urn:narration:test",
            "htmlId": "urn:html:test",
            "steps": steps,
            "pages": pages,
            "complete": complete,
        }
        if heard_pages is not None:
            data["heardPageIds"] = heard_pages
        if deleted_pages is not None:
            data["deletedPageIds"] = deleted_pages
        return {
            "artifactId": "narration",
            "extensions": ["urn:interax:a2a:narration:v1"],
            "parts": [{"mediaType": "application/json", "data": data}],
        }

    # 1. Rewriting text or replacing step ID with the same title and step count breaks monotonic.
    base_pages = [{"pageId": "0", "title": "首页", "shows": "图解"}]
    ref_v1 = model_reference(
        make_artifact(
            [{"id": "0:0:aaa", "pageId": "0", "pageTitle": "首页", "step": 0, "text": "旧正文。"}],
            base_pages,
        )
    )
    ref_same_id_new_text = model_reference(
        make_artifact(
            [{"id": "0:0:aaa", "pageId": "0", "pageTitle": "首页", "step": 0, "text": "新正文。"}],
            base_pages,
        )
    )
    ref_new_id_same_text = model_reference(
        make_artifact(
            [{"id": "0:0:bbb", "pageId": "0", "pageTitle": "首页", "step": 0, "text": "旧正文。"}],
            base_pages,
        )
    )
    assert _is_monotonic_append(ref_v1, ref_same_id_new_text) is False
    assert _is_monotonic_append(ref_v1, ref_new_id_same_text) is False

    # 2. Missing opening page narration must report ready_pages=[] and can_start_now=False.
    missing_first = model_reference(
        make_artifact(
            [{"id": "1:0:b", "pageId": "1", "pageTitle": "第二页", "step": 0, "text": "第二页。"}],
            [
                {"pageId": "0", "title": "首页", "shows": "封面"},
                {"pageId": "1", "title": "第二页", "shows": "图解"},
            ],
        )
    )
    assert missing_first[0]["ready_pages"] == []
    assert missing_first[0]["can_start_now"] is False
    assert _value_has_usable_content(missing_first) is False

    # 3. Incremental task skips already-heard pages so the first incremental page is valid start.
    incremental = model_reference(
        make_artifact(
            [{"id": "1:0:b", "pageId": "1", "pageTitle": "补充例题", "step": 0, "text": "例题。"}],
            [
                {"pageId": "0", "title": "已讲首页", "shows": "封面"},
                {"pageId": "1", "title": "补充例题", "shows": "图解"},
            ],
            heard_pages=["0"],
        )
    )
    assert [p["pageId"] for p in incremental[0]["ready_pages"]] == ["1"]
    assert incremental[0]["can_start_now"] is True

    # 4. Deleted opening page skips to the first active page.
    deleted_first = model_reference(
        make_artifact(
            [{"id": "1:0:b", "pageId": "1", "pageTitle": "新首页", "step": 0, "text": "开场。"}],
            [
                {"pageId": "0", "title": "已删旧页", "shows": "旧"},
                {"pageId": "1", "title": "新首页", "shows": "新"},
            ],
            deleted_pages=["0"],
        )
    )
    assert [p["pageId"] for p in deleted_first[0]["ready_pages"]] == ["1"]
    assert deleted_first[0]["can_start_now"] is True

    # 5. Invalid narration artifact projects to empty list [] so wakeup is never consumed.
    invalid = {
        "artifactId": "narration",
        "extensions": ["urn:interax:a2a:narration:v1"],
        "parts": [{"mediaType": "application/json", "data": {"steps": "broken"}}],
    }
    assert model_reference(invalid) == []
    assert _value_has_usable_content(model_reference(invalid)) is False


async def test_formal_revision_rejects_stale_active_revision_even_when_page_had_done_plan(
    tmp_path: Path,
) -> None:
    from interax_work.status_view import PlanStatus

    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(
                message("准备贝叶斯预备课", metadata={"preparation": True}), NARRATED
            ),
        )
        session, prep_req = backend.submissions[-1][:2]
        set_page(backend, session, 0, text=spoken_page("预备初稿。"), request_id=prep_req)
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(
                message("按医疗案例改写开场", context_id=prepared.context_id), NARRATED
            ),
        )
        formal_req = backend.submissions[-1][1]

        # Formal request's page 0 slide plan is already marked done, yet the active revision on
        # page 0 was overwritten back to STALE by the older preparation request.
        snap = backend.snapshots[session]
        done_formal_p0 = PlanStatus(
            id="formal-p0-slide",
            title="正式开场",
            abstract="正式开场",
            status="done",
            kind="slide",
            request_id=formal_req,
            pageid=0,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, done_formal_p0)}
        )
        set_page(backend, session, 0, text=spoken_page("STALE"), request_id=prep_req)
        await asyncio.sleep(0.06)
        assert spoken(await runtime.get(formal.id)) == []

        # Only once the active revision on page 0 belongs to formal_req can it publish.
        set_page(backend, session, 0, text=spoken_page("正式医疗开场。"), request_id=formal_req)
        early = await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 1)
        assert spoken(early) == [("0", 0, "正式医疗开场。")]


async def test_pending_opening_page_without_item_blocks_first_and_revision_publish(
    tmp_path: Path,
) -> None:
    from interax_live_lecture.artifacts import narration_artifact, page_views
    from interax_live_lecture.narration import model_reference

    from interax_work.status_view import PlanStatus

    # 1. First publish: page 0 slide is pending with NO Renderboard Item yet, page 1 is written.
    async with runtime_fixture(tmp_path / "first") as (runtime, backend):
        task = cast(Task, await runtime.send(message("讲贝叶斯定理"), NARRATED))
        session, req_id = backend.submissions[-1][:2]
        snap = backend.snapshots[session]
        p0_pending = PlanStatus(
            id="p0-slide",
            title="首页开场",
            abstract="首页开场",
            status="pending",
            kind="slide",
            request_id=req_id,
            pageid=0,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, p0_pending)}
        )
        set_page(backend, session, 1, text=spoken_page("第二页先完成了。"), request_id=req_id)
        await asyncio.sleep(0.06)
        assert spoken(await runtime.get(task.id)) == []

        # Even if an artifact is assembled directly with page 1 steps + page_views(snapshot),
        # page 0's planned placeholder leads the order so model_reference refuses to start.
        views = page_views(backend.snapshots[session])
        assert [view["pageId"] for view in views] == ["0", "1"]
        direct_art = MessageToDict(
            narration_artifact(
                session,
                [
                    {
                        "id": "1:0:a",
                        "pageId": "1",
                        "pageTitle": "页面 1",
                        "step": 0,
                        "text": "第二页先完成了。",
                    }
                ],
                complete=False,
                pages=views,
            )
        )
        ref = model_reference(direct_art)
        assert ref[0]["ready_pages"] == []
        assert ref[0]["can_start_now"] is False

    # 2. Revision publish: page 0 has no item yet (pending slide plan), page 1 is finalized.
    async with runtime_fixture(tmp_path / "revision") as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(message("准备预备课", metadata={"preparation": True}), NARRATED),
        )
        session, prep_req = backend.submissions[-1][:2]
        set_page(backend, session, 1, text=spoken_page("预备第二页。"), request_id=prep_req)
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(message("补上开场并改写", context_id=prepared.context_id), NARRATED),
        )
        formal_req = backend.submissions[-1][1]
        snap = backend.snapshots[session]
        p0_pending = PlanStatus(
            id="formal-p0-slide",
            title="补写首页",
            abstract="补写首页",
            status="pending",
            kind="slide",
            request_id=formal_req,
            pageid=0,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, p0_pending)}
        )
        set_page(backend, session, 1, text=spoken_page("正式第二页。"), request_id=formal_req)
        await asyncio.sleep(0.06)
        assert spoken(await runtime.get(formal.id)) == []


def test_narration_rejects_boolean_step_index_across_protobuf_roundtrip() -> None:
    from a2a.types import Artifact, Part
    from google.protobuf.json_format import ParseDict
    from interax_live_lecture.narration import model_reference, narration_data

    part = Part(media_type="application/json")
    ParseDict(
        {
            "narrationId": "urn:narration:bool-step",
            "htmlId": "urn:html:bool-step",
            "steps": [
                {
                    "id": "0:true:abc",
                    "pageId": "0",
                    "pageTitle": "首页",
                    "step": True,
                    "text": "布尔步骤索引应被拒绝。",
                }
            ],
            "pages": [{"pageId": "0", "title": "首页", "shows": "封面"}],
            "complete": False,
        },
        part.data,
    )
    proto = Artifact(
        artifact_id="narration",
        name="讲述",
        extensions=[NARRATION_EXTENSION],
        parts=[part],
    )
    roundtripped = MessageToDict(proto)
    assert roundtripped["parts"][0]["data"]["steps"][0]["step"] is True
    with pytest.raises(ValueError, match="position on the page"):
        narration_data(roundtripped)
    assert model_reference(roundtripped) == []


async def test_formal_revision_completed_still_rejects_stale_prep_overwrite(
    tmp_path: Path,
) -> None:
    from interax_live_lecture.narration import model_reference

    from interax_work.status_view import PlanStatus

    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(
                message("准备贝叶斯预备课", metadata={"preparation": True}), NARRATED
            ),
        )
        session, prep_req = backend.submissions[-1][:2]
        set_page(backend, session, 0, text=spoken_page("预备初稿。"), request_id=prep_req)
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(
                message("按正式深度重写首页", context_id=prepared.context_id), NARRATED
            ),
        )
        formal_req = backend.submissions[-1][1]
        snap = backend.snapshots[session]
        done_formal_p0 = PlanStatus(
            id="formal-p0-slide",
            title="正式首页",
            abstract="正式首页",
            status="done",
            kind="slide",
            request_id=formal_req,
            pageid=0,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, done_formal_p0)}
        )
        set_page(backend, session, 0, text=spoken_page("正式首页"), request_id=formal_req)
        early = await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 1)
        assert spoken(early) == [("0", 0, "正式首页")]

        # Old preparation request overwrites page 0 back to STALE, then formal completes.
        set_page(backend, session, 0, text=spoken_page("STALE"), request_id=prep_req)
        complete_request(backend, session)
        finished = await terminal(runtime, formal.id)
        assert spoken(finished) == []
        narration_art = next(a for a in finished.artifacts if a.artifact_id == "narration")
        ref = model_reference(MessageToDict(narration_art))
        assert ref[0]["ready_pages"] == []
        assert ref[0]["can_start_now"] is False


async def test_formal_revision_completed_blocks_stale_p0_but_preserves_untouched_p1(
    tmp_path: Path,
) -> None:
    from interax_live_lecture.narration import model_reference

    from interax_work.status_view import PlanStatus

    async with runtime_fixture(tmp_path) as (runtime, backend):
        prepared = cast(
            Task,
            await runtime.send(message("准备两页预备课", metadata={"preparation": True}), NARRATED),
        )
        session, prep_req = backend.submissions[-1][:2]
        set_page(backend, session, 0, text=spoken_page("预备首页。"), request_id=prep_req)
        set_page(backend, session, 1, text=spoken_page("保留第二页。"), request_id=prep_req)
        complete_request(backend, session)
        await terminal(runtime, prepared.id)

        formal = cast(
            Task,
            await runtime.send(message("只重写第 0 页", context_id=prepared.context_id), NARRATED),
        )
        formal_req = backend.submissions[-1][1]
        snap = backend.snapshots[session]
        done_formal_p0 = PlanStatus(
            id="formal-p0-slide",
            title="正式首页",
            abstract="正式首页",
            status="done",
            kind="slide",
            request_id=formal_req,
            pageid=0,
        )
        backend.snapshots[session] = snap.model_copy(
            update={"plan_items": (*snap.plan_items, done_formal_p0)}
        )
        set_page(backend, session, 0, text=spoken_page("正式首页"), request_id=formal_req)
        await wait_task(runtime, formal.id, lambda t: len(spoken(t)) == 1)

        # Old preparation request clobbers page 0 with STALE, then formal completes.
        # STALE must stay blocked while untouched page 1 keeps its narration steps.
        set_page(backend, session, 0, text=spoken_page("STALE"), request_id=prep_req)
        complete_request(backend, session)
        finished = await terminal(runtime, formal.id)
        assert spoken(finished) == [("1", 0, "保留第二页。")]
        narration_art = next(a for a in finished.artifacts if a.artifact_id == "narration")
        ref = model_reference(MessageToDict(narration_art))
        assert [p["pageId"] for p in ref[0]["ready_pages"]] == ["1"]
