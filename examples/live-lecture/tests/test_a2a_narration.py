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
        set_page(backend, session, 0, text=spoken_page("新开场。"))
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
