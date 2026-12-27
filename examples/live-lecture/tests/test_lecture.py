from __future__ import annotations

import importlib.util
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from interax_live_lecture.page_commands import DELETE_PAGES, DELETE_PAGES_EN

from interax_work import (
    PlanProposal,
    ProposalPlanItem,
    RenderboardOperation,
    StatusDocument,
    StreamingAgent,
    WorkflowContext,
)
from interax_work.skills import load_skill
from interax_work.testing import ScriptedModel, assistant_message
from tests.helpers import internal_renderboard

ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = Path(__file__).resolve().parents[1]
SKILL = "live-lecture"

TITLE_PAGE: dict[str, Any] = {
    "title": "勾股定理",
    "layout": "title",
    "sub": "直角三角形三条边的关系",
    "say": "今天用三步讲清勾股定理：它说了什么，为什么成立，怎么用。",
}
POINTS_PAGE: dict[str, Any] = {
    "title": "定理说了什么",
    "layout": "points",
    "say": "先看结论。",
    "points": [
        {"text": "直角边 a、b，斜边 c", "say": "夹着直角的两条边叫直角边，对着直角的那条叫斜边。"},
        {"text": "a² + b² = c²", "say": "两条直角边各自平方再相加，正好等于斜边的平方。"},
    ],
    "figure": {"draw": "一个直角三角形，三条边外侧各立一个正方形，标出面积"},
}


def lecture_module(*, shortest: int | None = 1) -> ModuleType:
    """The Skill's module. Scripted lessons are a page or two long, so the rule that sends a
    cut-off lecture back is off unless a test asks for it as shipped (``shortest=None``)."""
    path = APP_ROOT / "skills" / SKILL / "example.py"
    spec = importlib.util.spec_from_file_location("interax_test_live_lecture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    if shortest is not None:
        # The module is loaded from its file, so the checker knows none of its names.
        vars(module)["SHORTEST_LECTURE"] = shortest
    return module


def lecture_agent(tmp_path: Path, **kwargs: Any) -> StreamingAgent:
    return StreamingAgent(
        name="lecture",
        workspace_parent=tmp_path,
        skill_root=APP_ROOT / "skills",
        skill_name=SKILL,
        renderboard_mode="multi",
        **kwargs,
    )


def item_source(agent: StreamingAgent, pageid: int, item_id: str) -> str:
    entry = next(
        item
        for item in agent.read_status().renderboard.items
        if item.pageid == pageid and item.item_id == item_id and not item.deleted
    )
    return (agent.workspace_root / entry.html_path).read_text(encoding="utf-8")


def plan_items(records: Any) -> list[dict[str, Any]]:
    return [cast("dict[str, Any]", entry)["plan_item"] for entry in records]


@pytest.mark.parametrize(
    ("target", "removed"),
    [("4,2", {2, 4}), ("2,99", set()), ("0,1,2,3,4", set())],
)
@pytest.mark.parametrize("prefix", [DELETE_PAGES, DELETE_PAGES_EN])
async def test_delete_pages_by_id_without_replanning(
    tmp_path: Path, target: str, removed: set[int], prefix: str
) -> None:
    model = ScriptedModel([])
    agent = lecture_agent(tmp_path, model=model)
    board = internal_renderboard(agent)
    for page_id in range(5):
        if page_id:
            board.create_page(page_id)
        board.create_item(page_id, "slide", f"<p>{page_id}</p>")

    workflow = lecture_module().LectureWorkflow()
    goal = f"{prefix}{target}" + ("\n【课程】cs1501【课程结束】" if prefix == DELETE_PAGES else "")
    with nullcontext() if removed else pytest.raises(ValueError, match="page"):
        async for _ in workflow.run(WorkflowContext(agent, goal)):
            pass

    state = agent.read_status()
    assert state.request_history[-1].state == ("completed" if removed else "failed")
    assert {page.pageid for page in state.renderboard.pages if page.status == "deleted"} == removed
    assert agent.renderboard_planner is None
    model.assert_complete()


async def test_adding_pages_after_deletion_allocates_fresh_ids(tmp_path: Path) -> None:
    original = [{"page": TITLE_PAGE | {"title": f"原课件第 {i} 页"}} for i in range(1, 5)]
    additional = [{"page": TITLE_PAGE | {"title": f"新课件第 {i} 页"}} for i in range(1, 3)]
    model = ScriptedModel(
        [
            [
                assistant_message(
                    "\n".join(json.dumps(record) for record in [{"supersede": []}, *pages])
                )
            ]
            for pages in (original, additional)
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = lecture_module().LectureWorkflow()
    for goal in ("直接讲勾股定理", DELETE_PAGES + "2,3", "新增两页来解释"):
        async for _ in workflow.run(WorkflowContext(agent, goal)):
            pass
        status = agent.read_status()
        assert status.run_state == "completed", status.run_error

    pages = status.renderboard.pages
    assert [page.pageid for page in pages if page.status == "active"] == [0, 1, 4, 5]
    assert [page.pageid for page in pages if page.status == "deleted"] == [2, 3]
    model.assert_complete()


def test_lecture_contracts_declare_spoken_slide_and_overlaid_figure() -> None:
    skill = load_skill(APP_ROOT / "skills" / SKILL)
    assert [entry.kind for entry in skill.items.kinds][:2] == ["slide", "figure"]
    assert skill.tools.page_mode == "multi"
    canvas = skill.visual.canvas
    assert canvas is not None and canvas.allow_overlap
    assert (canvas.width, canvas.height) == (1280, 720)
    assert skill.visual.layout["slide"].model_dump() == {
        "x": 0,
        "y": 0,
        "width": 1280,
        "height": 720,
    }
    assert {"figure-right", "figure-scene", "figure-full", "figure-wide"} <= set(
        skill.visual.layout
    )


def test_page_record_expands_into_a_slide_and_its_figure() -> None:
    module = lecture_module()
    records = module.normalize_record({"page": POINTS_PAGE}, StatusDocument(session_id="lecture"))

    slide, figure = plan_items(records)
    assert (slide["kind"], figure["kind"]) == ("slide", "figure")
    assert slide["generate_content"] is True and figure["generate_content"] is True
    assert slide["renderboard_operation"] == {
        "action": "create_item",
        "item_id": "slide",
        "title": "定理说了什么",
        "abstract": slide["abstract"],
        "page_title": "定理说了什么",
        "page_language": "zh",
        "bounds": {"x": 0, "y": 0, "width": 1280, "height": 720},
        "z_index": 0,
    }
    assert "直角边 a、b，斜边 c" in slide["abstract"]
    assert json.loads(slide["instruction"])["points"][1]["text"] == "a² + b² = c²"
    operation = figure["renderboard_operation"]
    assert (operation["item_id"], operation["page_title"], operation["z_index"]) == (
        "figure",
        "定理说了什么",
        1,
    )
    assert (
        operation["bounds"]
        == load_skill(APP_ROOT / "skills" / SKILL).visual.layout["figure-right"].model_dump()
    )
    assert "三条边外侧各立一个正方形" in figure["instruction"]
    assert figure["id"] == f"{slide['id']}-figure"


def test_title_page_is_one_small_slide_record() -> None:
    module = lecture_module()
    records = module.normalize_record({"page": TITLE_PAGE}, StatusDocument(session_id="lecture"))
    (slide,) = plan_items(records)
    assert slide["id"] == "p1"
    assert slide["renderboard_operation"]["page_title"] == "勾股定理"


def test_standard_records_pass_through_unchanged() -> None:
    module = lecture_module()
    document = StatusDocument(session_id="lecture")
    control: dict[str, Any] = {"supersede": []}
    answer = {"plan_item": {"id": "answer", "kind": "answer"}}
    assert list(module.normalize_record(control, document)) == [control]
    assert list(module.normalize_record(answer, document)) == [answer]


def test_existing_page_title_replaces_that_page(tmp_path: Path) -> None:
    module = lecture_module()
    agent = lecture_agent(tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="slide",
            content="<p>old</p>",
            page_title="定理说了什么",
        )
    )

    records = module.normalize_record({"page": POINTS_PAGE}, agent.read_status())

    slide, figure = plan_items(records)
    assert slide["renderboard_operation"]["action"] == "update_item"
    assert slide["renderboard_operation"]["pageid"] == 0
    assert "page_title" not in slide["renderboard_operation"]
    assert figure["renderboard_operation"]["action"] == "create_item"
    assert figure["renderboard_operation"]["pageid"] == 0


@pytest.mark.parametrize(
    ("change", "layout", "says"),
    [
        # A layout without its content gives way to one the page can fill.
        ({"points": []}, "title", "先看结论。"),
        ({"layout": "poster"}, "points", "先看结论。"),
        # What a voice cannot say is taken out of the narration.
        ({"say": "看 **这里** 的公式"}, "points", "看 这里 的公式"),
        ({"say": "详见 https://example.com"}, "points", "详见"),
    ],
)
def test_a_page_record_that_is_not_as_asked_is_put_right_instead_of_refused(
    change: dict[str, Any], layout: str, says: str
) -> None:
    """A refusal would restart the whole plan and can end a live lecture."""
    module = lecture_module()
    page = {key: value for key, value in POINTS_PAGE.items() if key != "figure"} | change

    (slide,) = plan_items(
        module.normalize_record({"page": page}, StatusDocument(session_id="lecture"))
    )

    written = json.loads(slide["instruction"])
    assert (written["layout"], written["say"]) == (layout, says)


def test_a_title_page_given_a_figure_becomes_a_figure_page() -> None:
    module = lecture_module()

    slide, figure = plan_items(
        module.normalize_record(
            {"page": TITLE_PAGE | {"figure": {"draw": "一个直角三角形和三个正方形"}}},
            StatusDocument(session_id="lecture"),
        )
    )

    assert json.loads(slide["instruction"])["layout"] == "figure"
    assert figure["kind"] == "figure"


def test_a_page_with_nothing_to_say_is_left_out_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()

    with caplog.at_level("WARNING"):
        records = module.normalize_record(
            {"page": {"title": "空页", "layout": "points", "points": []}},
            StatusDocument(session_id="lecture"),
        )

    assert list(records) == []
    assert any("空页" in record.getMessage() for record in caplog.records)


def test_slide_marks_reveal_steps_and_carries_its_narration() -> None:
    module = lecture_module()
    spec = module.parse_page(POINTS_PAGE | {"title": "a < b & c"})
    source = module.render_slide(spec, number=2, style="/*css*/", runtime="/*js*/")

    assert source.startswith("<")
    assert "a &lt; b &amp; c" in source and "a < b & c" not in source.split("<script")[0]
    assert [f'data-step="{index}"' in source for index in range(3)] == [True, True, True]
    assert 'data-step="3"' not in source
    assert "has-figure" in source
    script = module.lecture_script(source)
    assert script == {
        "version": 1,
        "title": "a < b & c",
        "steps": [
            {"say": "先看结论。"},
            {"say": "夹着直角的两条边叫直角边，对着直角的那条叫斜边。"},
            {"say": "两条直角边各自平方再相加，正好等于斜边的平方。"},
        ],
    }


def test_slide_carries_the_record_it_was_drawn_from() -> None:
    module = lecture_module()
    spec = module.parse_page(POINTS_PAGE | {"title": "a < b"})
    source = module.render_slide(spec, number=2, style="/*css*/", runtime="/*js*/")

    carried = re.search(
        r'<script type="application/json" id="lecture-source">(.*?)</script>', source, re.DOTALL
    )
    assert carried is not None and "<" not in carried.group(1)
    assert module.parse_page(json.loads(carried.group(1))) == spec


@pytest.mark.parametrize(
    ("page", "steps"),
    [
        (TITLE_PAGE, 1),
        (
            {
                "title": "怎么用",
                "layout": "steps",
                "points": [
                    {"text": "认出直角", "say": "第一步，先确认这是一个直角三角形。"},
                    {"text": "代入两条已知边", "say": "第二步，把已经知道的两条边代进等式。"},
                    {"text": "开方得到第三边", "say": "最后开平方，第三条边就出来了。"},
                ],
            },
            4,
        ),
        (
            {
                "title": "直角与非直角",
                "layout": "compare",
                "left": {
                    "title": "直角三角形",
                    "items": ["a² + b² = c²"],
                    "say": "直角三角形里等式成立。",
                },
                "right": {
                    "title": "其他三角形",
                    "items": ["不相等"],
                    "say": "换成别的三角形就对不上了。",
                },
            },
            3,
        ),
        (
            {
                "title": "核心等式",
                "layout": "formula",
                "formula": {"text": "a² + b² = c²", "say": "a 方加 b 方等于 c 方。"},
                "points": [{"text": "c 是斜边", "say": "注意 c 一定是最长的那条斜边。"}],
            },
            3,
        ),
        (
            {
                "title": "面积拼图",
                "layout": "figure",
                "sub": "把两个小正方形拼进大正方形",
                "say": "这张图把证明画了出来。",
                "figure": {"draw": "四个全等直角三角形围成大正方形，中间留出小正方形"},
            },
            1,
        ),
    ],
)
def test_every_layout_renders_one_step_per_spoken_block(page: dict[str, Any], steps: int) -> None:
    module = lecture_module()
    spec = module.parse_page(page)
    source = module.render_slide(spec, number=1, style="", runtime="")
    script = module.lecture_script(source)
    assert script is not None and len(script["steps"]) == steps
    assert f"lec-{page['layout']}" in source
    assert all(f'data-step="{index}"' in source for index in range(1, steps))


def test_validator_requires_parsable_slides_on_their_stable_item() -> None:
    module = lecture_module()

    def proposal(kind: str, item_id: str, instruction: str) -> PlanProposal:
        return PlanProposal(
            items=(
                ProposalPlanItem(
                    id="p1",
                    title="勾股定理",
                    instruction=instruction,
                    abstract="勾股定理",
                    kind=kind,
                    acceptance=("visible",),
                    pageid=0,
                    renderboard_operation=RenderboardOperation(
                        action="create_item",
                        pageid=0,
                        item_id=item_id,
                        content="<p></p>",
                        page_title="勾股定理",
                    ),
                    generate_content=True,
                ),
            )
        )

    document = StatusDocument(session_id="lecture")
    module.validate_lecture_plan(proposal("slide", "slide", json.dumps(TITLE_PAGE)), document)
    with pytest.raises(ValueError, match="item_id"):
        module.validate_lecture_plan(proposal("slide", "hero", json.dumps(TITLE_PAGE)), document)
    with pytest.raises(ValueError, match="page record"):
        module.validate_lecture_plan(proposal("slide", "slide", "讲一下勾股定理"), document)
    with pytest.raises(ValueError, match="item_id"):
        module.validate_lecture_plan(proposal("figure", "diagram", "画一个三角形"), document)


async def test_scripted_lecture_delivers_pages_in_teaching_order(tmp_path: Path) -> None:
    module = lecture_module()
    records: list[dict[str, Any]] = [
        {"supersede": []},
        {"page": TITLE_PAGE},
        {"page": POINTS_PAGE},
    ]
    plan = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    figure = '<svg viewBox="0 0 536 472"><rect width="536" height="472" fill="#fffdf9"/></svg>'
    model = ScriptedModel([[assistant_message(plan)], [assistant_message(figure)]])
    agent = lecture_agent(tmp_path, model=model)
    generic_planner = agent.planning_instructions

    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "给我讲讲勾股定理")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [(entry.id, entry.kind) for entry in status.plan_items] == [
        ("p1", "slide"),
        ("p2", "slide"),
        ("p2-figure", "figure"),
    ]
    pages = [page for page in status.renderboard.pages if page.status == "active"]
    assert [page.title for page in pages] == ["勾股定理", "定理说了什么"]
    outline = module.lecture_outline(
        [(page.title, item_source(agent, page.pageid, "slide")) for page in pages]
    )
    assert [(step["page"], step["step"], step["say"]) for step in outline] == [
        ("勾股定理", 0, TITLE_PAGE["say"]),
        ("定理说了什么", 0, "先看结论。"),
        ("定理说了什么", 1, POINTS_PAGE["points"][0]["say"]),
        ("定理说了什么", 2, POINTS_PAGE["points"][1]["say"]),
    ]
    assert "<svg" in item_source(agent, 1, "figure")
    # A figure is kept exactly as drawn: anything appended counts against its size limit.
    assert item_source(agent, 1, "figure") == figure
    planner_prompt = model.calls[0].system_instructions or ""
    assert "spoken lecture" in planner_prompt
    assert '"page_record"' in planner_prompt and '"work_record"' not in planner_prompt
    assert agent.planning_instructions == generic_planner
    model.assert_complete()


async def test_a_lecture_about_reading_files_is_not_an_order_to_read_one(tmp_path: Path) -> None:
    """The learner's words name the subject; nothing in them binds the plan to project files."""
    module = lecture_module()
    records: tuple[dict[str, Any], ...] = ({"supersede": []}, {"page": TITLE_PAGE})
    plan = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    model = ScriptedModel([[assistant_message(plan)]])
    agent = lecture_agent(tmp_path, model=model)
    goal = "讲讲 Python 怎么读取文件内容，再讲怎么把结果保存到 notes.md"

    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [page.title for page in status.renderboard.pages] == [TITLE_PAGE["title"]]
    assert agent.request_names_files
    model.assert_complete()


def test_only_the_clips_a_request_is_about_are_offered() -> None:
    module = lecture_module()
    if not module.CLIPS:
        pytest.skip("this checkout ships no course clips")

    about_pointers = [
        clip.id
        for clip in module.clips_for(
            "给大一学生讲讲 C++ 的指针和引用有什么区别", module.ALL_COURSES
        )
    ]

    assert 0 < len(about_pointers) <= module.CLIPS_OFFERED
    assert any(clip_id.startswith("07-") for clip_id in about_pointers)
    # A course on programming has nothing to show for a lesson in geometry.
    assert module.clips_for("我初二，给我讲讲勾股定理", module.ALL_COURSES) == []


def test_a_request_names_a_clip_however_it_spaces_or_hyphenates_the_name() -> None:
    module = lecture_module()

    assert module.names_one_of("讲讲hifigan 声码器", ["HiFi-GAN"])
    assert module.names_one_of("Wav2Vec2.0 是什么", ["wav2vec 2.0"])
    assert not module.names_one_of("讲讲声码器", ["HiFi-GAN"])


def test_a_request_that_lists_courses_is_offered_the_clips_of_those_courses_only() -> None:
    module = lecture_module()

    asked = "讲讲指针和引用的区别"
    offered = module.clips_for(asked, module.ALL_COURSES)
    assert offered
    # The host's list is not the learner's words: it does not change what the request is about.
    assert (
        module.clips_for(f"{asked}\n【课程】cs1501【课程结束】", frozenset({"cs1501"})) == offered
    )
    # A learner who loaded another course, or none, is taught without these clips.
    assert module.clips_for(asked, frozenset({"a-course-with-no-clips"})) == []
    assert module.clips_for(asked, frozenset()) == []
    assert module.material_for(asked, frozenset(), {}) is None
    assert module.courses_of(f"{asked}\n【课程】cs1501, robot-nav【课程结束】") == {
        "cs1501",
        "robot-nav",
    }


def test_a_page_that_says_what_a_stretch_of_a_clip_says_is_that_stretch() -> None:
    module = lecture_module()
    clip = next(clip for clip in module.CLIPS.values() if len(clip.steps) >= 6)
    told = clip.steps[1:5]
    page = module.PageSpec(
        title=clip.title,
        layout="points",
        points=[{"text": step.text[:60], "say": step.say} for step in told],
    )

    shown = module.with_material(page, module.ALL_COURSES, {})
    assert shown.layout == "demo" and shown.demo.clip == clip.id
    # The page is narrated with the steps of the stretch, not with the whole clip.
    assert 1 <= shown.demo.first <= 2 and len(shown.demo.steps()) < len(clip.steps)
    assert any(step in told for step in shown.demo.steps())
    # A clip the lecture has shown is not shown again, and a title page stays a title page.
    again = module.with_material(page, module.ALL_COURSES, {clip.id: range(1, len(clip.steps) + 1)})
    assert again.demo is None or again.demo.clip != clip.id
    cover = module.PageSpec(title=clip.title, layout="title", say="今天我们来讲这个主题。")
    assert module.with_material(cover, module.ALL_COURSES, {}) is cover


def test_a_clip_is_shown_a_few_steps_at_a_time_and_no_step_twice() -> None:
    module = lecture_module()
    clip = max(module.CLIPS.values(), key=lambda clip: len(clip.steps))
    longest = module.STRETCH_STEPS[1]
    assert len(clip.steps) > longest
    page = module.PageSpec(
        title=clip.title, layout="demo", say="我们来看它是怎么一步步做的。", demo={"clip": clip.id}
    )

    # The planner asked for the clip whole; the page shows a short stretch of it.
    first = module.with_material(page, module.ALL_COURSES, {})
    assert first.demo.clip == clip.id and len(first.demo.steps()) <= longest
    shown = range(first.demo.first, first.demo.last + 1)
    # A later page of the same clip takes other steps.
    second = module.with_material(page, module.ALL_COURSES, {clip.id: shown})
    assert not set(shown) & set(range(second.demo.first, second.demo.last + 1))
    # A stretch the planner chose itself, short and not yet shown, is left as it is.
    chosen = module.PageSpec(
        title=clip.title,
        layout="demo",
        say="再往下看两步。",
        demo={"clip": clip.id, "first": 2, "last": 3},
    )
    assert module.with_material(chosen, module.ALL_COURSES, {}) is chosen


def test_a_lecture_shows_a_few_stretches_with_talk_between_them() -> None:
    module = lecture_module()
    clip = max(module.CLIPS.values(), key=lambda clip: len(clip.steps))
    page = module.PageSpec(
        title=clip.title, layout="demo", say="接着往下看。", demo={"clip": clip.id}
    )

    # Right after another stretch, past the lecture's share, or with no step left: left out.
    assert module.with_material(page, module.ALL_COURSES, {}, follows_a_stretch=True) is None
    full = module.SHOWN_STRETCHES
    assert module.with_material(page, module.ALL_COURSES, {}, shown_stretches=full) is None
    every_step = {clip.id: range(1, len(clip.steps) + 1)}
    assert module.with_material(page, module.ALL_COURSES, every_step) is None


def test_a_page_on_what_no_clip_teaches_stays_as_written() -> None:
    module = lecture_module()
    page = module.PageSpec(
        title="四旋翼的俯仰",
        layout="points",
        points=[
            {
                "text": "前后两对桨的推力差产生俯仰力矩",
                "say": "前面的桨慢一点，后面的桨快一点，机身就低头。",
            },
            {"text": "总推力不变，高度就不变", "say": "一快一慢加起来没变，所以飞机不会掉高度。"},
        ],
    )

    assert module.with_material(page, module.ALL_COURSES, {}) is page


def test_a_stretch_of_a_clip_is_read_back_from_its_mark() -> None:
    module = lecture_module()
    clip = next(clip for clip in module.CLIPS.values() if len(clip.steps) >= 6)
    demo = module.Demo(clip=clip.id, first=3, last=5)

    assert demo.steps() == clip.steps[2:5]
    name, steps, skipped = module._stretch_read(clip.id + module._stretch_mark(demo))
    assert (name, steps, skipped) == (clip.id, clip.steps[2:5], 2)
    assert module._stretch_read(clip.id) == (clip.id, clip.steps, 0)
    with pytest.raises(ValueError, match="steps of the clip, in order"):
        module.Demo(clip=clip.id, first=5, last=len(clip.steps) + 1)


def test_an_animation_made_here_may_be_adapted_from_a_clip() -> None:
    module = lecture_module()
    clip_id = next(iter(module.CLIPS))
    beats = [{"text": "指针换了指向", "say": "现在让指针指向另一个变量。"}]

    adapted = module.Demo(animate="指针改指另一个变量", beats=beats, adapts=clip_id)
    assert adapted.adapts == clip_id
    with pytest.raises(ValueError, match="not one of the ready-made animations"):
        module.Demo(animate="指针改指另一个变量", beats=beats, adapts="no-such-clip")
    with pytest.raises(ValueError, match="belong to an animate demo"):
        module.Demo(build="学习者拖动滑块看地址变化", adapts=clip_id)


def test_flow_and_scene_format_latex_formulas_instead_of_raw_source() -> None:
    module = lecture_module()
    plain = module._plain(r"已动：用 f=\mu N")
    assert "μ" in plain and r"\mu" not in plain
    flow = module.Flow(
        nodes=[
            {"id": "a", "text": "是否已相对滑动", "say": "先看有没有动。"},
            {"id": "b", "text": r"已动：用 f=\mu N", "say": "动了就用滑动摩擦公式。"},
        ],
        edges=[{"from": "a", "to": "b", "label": r"$\theta > 0$"}],
    )
    svg, count = module._flow_svg(flow, 1, wide=False, words=module._STRINGS["zh"])
    assert count == 2
    assert r"\mu" not in svg and "μ" in svg
    assert r"\theta" not in svg and "θ" in svg

    scene = module.Scene(
        boxes=[
            {"id": "known", "name": "$G_y$", "value": r"$mg\cos\theta$", "group": "已知"},
            {"id": "eq", "name": r"$N-mg\cos\theta=0$", "value": "$N$", "group": "列式"},
        ]
    )
    payload = module._scene_payload(scene, [], 1)
    assert r"$mg\cos\theta$" in payload["rendered"]
    assert "$G_y$" in payload["rendered"]
    assert "<svg" in payload["rendered"][r"$mg\cos\theta$"]
    assert "θ" in payload["plain"][r"$mg\cos\theta$"]
    scene_css = (
        Path(__file__).resolve().parents[1] / "skills/live-lecture/materials/scene/scene.css"
    ).read_text(encoding="utf-8")
    assert ".mx {" in scene_css


async def test_english_workflow_uses_session_language_and_skips_chinese_clips(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    page = {"title": "Pointers", "layout": "title", "say": "Let's talk about pointers."}
    plan = '{"supersede":[]}\n' + json.dumps({"page": page})
    model = ScriptedModel([[assistant_message(plan)]])
    agent = lecture_agent(tmp_path, model=model)
    goal = "Explain pointers. Start directly.\n【课程】cs1501【课程结束】"
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, goal, conversation_language="en")
    ):
        pass
    prompt = model.calls[0].system_instructions or ""
    assert "plain Chinese" not in prompt
    assert "English" in prompt and "lead.label" in prompt
    assert all(clip.shows not in prompt for clip in module.CLIPS.values())
    assert 'lang="en"' in item_source(agent, 0, "slide")
    model.assert_complete()


def test_usable_page_keeps_and_truncates_long_figure_and_demo_prompts() -> None:
    module = lecture_module()
    medium_draw = (
        "画一幅枫桥夜泊全景图，远景西沉寒月与寒山寺，中景江岸枫树与点点渔火，近景孤舟愁客。"
    ) * 10
    assert 400 < len(medium_draw) < 800
    page = module.usable_page(
        {
            "title": "黑板全景：枫桥夜泊图",
            "layout": "figure",
            "say": "这幅图把诗里的远中近景一次铺在黑板上。",
            "figure": {"draw": medium_draw},
        }
    )
    assert page is not None
    assert page.figure is not None
    assert page.figure.draw == medium_draw

    oversized = "细节层次分明的水墨构图，冷暖对比清晰。" * 60
    assert len(oversized) > 800
    trimmed_fig = module.usable_page(
        {
            "title": "超长图示说明",
            "layout": "figure",
            "say": "即使图示说明写长了也不会把整页丢掉。",
            "figure": {"draw": oversized},
        }
    )
    assert trimmed_fig is not None and trimmed_fig.figure is not None
    assert len(trimmed_fig.figure.draw) == 800

    trimmed_demo = module.usable_page(
        {
            "title": "超长演示说明",
            "layout": "demo",
            "say": "交互演示说明超长时同样安全截断。",
            "demo": {"build": oversized},
        }
    )
    assert trimmed_demo is not None and trimmed_demo.demo is not None
    assert trimmed_demo.demo.build is not None and len(trimmed_demo.demo.build) == 800


@pytest.mark.asyncio
async def test_check_animation_fragment_catches_step_runtime_error() -> None:
    module = lecture_module()
    broken = (
        '<main class="anim-card"><div class="stage" id="stage"><div id="sky"></div></div></main>'
        "<script>"
        "function lerp(a,b,t){return a+(b-a)*t;}"
        "function rgb(c){return c.map(function(v){return Math.round(v);}).join(',');}"
        "CS.mount({stage:'#stage',steps:[{caption:'step 1',"
        "apply(){rgb(lerp([92,107,115],[14,24,30],0.3));}}]});"
        "</script>"
    )
    error = await module._check_animation_fragment(broken)
    assert error is not None
    assert "TypeError" in error

    valid = (
        '<main class="anim-card"><div class="stage" id="stage">'
        '<svg viewBox="0 0 800 320"><circle id="moon" cx="100" cy="80" r="24"/></svg>'
        "</div></main>"
        "<script>"
        "var moon=document.getElementById('moon');"
        "CS.mount({stage:'#stage',steps:[{caption:'step 1',"
        "apply(stage){CS.setClass(stage,'s1',true);moon.style.opacity='0.8';}}]});"
        "</script>"
    )
    assert await module._check_animation_fragment(valid) is None


def test_animate_brief_template_formats_cleanly() -> None:
    module = lecture_module()
    rendered = module.ANIMATE_BRIEF.format(
        animate="展示月落乌啼到夜半钟声的画面层次",
        captions="1. 月轮西沉\n2. 寒山寺钟声",
        count=2,
        width=920,
        height=380,
    )
    assert "CS.mount(" in rendered
    assert "under 16000 characters" in rendered
    assert ".layer { opacity: 0 }" in rendered
