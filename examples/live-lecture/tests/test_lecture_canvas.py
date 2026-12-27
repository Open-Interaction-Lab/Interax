from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Literal

import pytest
from interax_live_lecture import canvas_guard as lecture_canvas_guard
from test_lecture import item_source, lecture_agent, lecture_module, plan_items

from interax_work import (
    PlanProposal,
    ProposalPlanItem,
    RenderboardOperation,
    StatusDocument,
    WorkflowContext,
)
from interax_work.skills import load_skill
from interax_work.testing import ScriptedModel, assistant_message, function_call
from tests.helpers import internal_renderboard

APP_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = APP_ROOT / "skills" / "live-lecture"
SLIDE_CSS_PATH = SKILL_DIR / "materials" / "slide.css"

STEP_ATTR = re.compile(r'data-step="(\d+)"')
BLACKBOARD_HEXES = ("#1d3a30", "#254a3d", "#f6d66b", "#26493d", "#17302a", "#12261f")
ALL_THEMES = ("editorial", "storybook", "blueprint", "studio", "chalkboard")

CANVAS_WITH_POINTS: dict[str, Any] = {
    "title": "光合作用全景机制",
    "layout": "canvas",
    "sub": "光反应与暗反应如何在叶绿体里接力",
    "say": "这张自由画板带你从头看清植物如何把阳光变成糖。",
    "canvas": {
        "brief": (
            "整页 1280x720 叶绿体剖面与能量流信息图：左侧类囊体吸收光能分解水并释放氧气，"
            "右侧叶绿体基质进行卡尔文循环固定二氧化碳合成葡萄糖，按步进逐区高亮能量传递路径。"
        ),
        "interactive": False,
    },
    "points": [
        {"text": "光反应在类囊体捕获光能", "say": "第一步，叶绿素吸收太阳光，把水分解并释放氧气。"},
        {"text": "生成 ATP 与 NADPH 供能", "say": "第二步，光能被打包进能量载体，送往叶绿体基质。"},
        {
            "text": "暗反应固定二氧化碳成糖",
            "say": "第三步，卡尔文循环利用这些能量把二氧化碳组装成葡萄糖。",
        },
    ],
}

CANVAS_SAY_ONLY: dict[str, Any] = {
    "title": "水循环动态全景",
    "layout": "canvas",
    "sub": "海洋、云层与陆地之间的水分接力",
    "say": "太阳加热海面引发蒸发，水汽在高空凝结成云，再以降水回到陆地汇入江海。",
    "canvas": {
        "brief": (
            "整页 1280x720 水循环横幅情境插画，展现太阳照射海洋蒸发、水汽上升凝结成云、"
            "降雨落到山川并经河流回流海洋的闭环箭头。"
        ),
        "interactive": True,
    },
}


def current_slide_css() -> str:
    return SLIDE_CSS_PATH.read_text(encoding="utf-8")


def canvas_guard_module():
    """Return the typed canvas_guard module from the application package."""
    return lecture_canvas_guard


def step_numbers(rendered: str) -> list[int]:
    """Return every data-step integer present in the rendered slide markup."""
    markup = rendered.split('<script type="application/json"', 1)[0]
    return [int(value) for value in STEP_ATTR.findall(markup)]


def test_skill_contracts_declare_canvas_kind_slot_and_layout() -> None:
    module = lecture_module()
    skill = load_skill(SKILL_DIR)

    canvas_kind = skill.items.for_kind("canvas")
    assert canvas_kind is not None
    assert "canvas" in canvas_kind.identity
    assert canvas_kind.max_generated_chars == 48000

    assert "canvas-full" in skill.visual.layout
    assert skill.visual.layout["canvas-full"].model_dump() == {
        "x": 0,
        "y": 0,
        "width": 1280,
        "height": 720,
    }
    guidance = skill.visual.component_guidance.casefold()
    for legacy in (*BLACKBOARD_HEXES, "#f2eee0", "blackboard", "chalk"):
        assert legacy not in guidance

    catalogue = json.loads((SKILL_DIR / "layouts.json").read_text(encoding="utf-8"))["layouts"]
    canvas_entry = next((entry for entry in catalogue if entry["name"] == "canvas"), None)
    assert canvas_entry is not None
    assert canvas_entry["points"] == [0, 5]
    assert canvas_entry["items"] == [
        {"item": "slide", "made_by": "template"},
        {"item": "canvas", "made_by": "worker", "slot": "canvas-full"},
    ]
    assert [entry["name"] for entry in catalogue] == list(module.Layout.__args__)
    assert "canvas_page" in module.RECORD_SCHEMA
    assert module.CANVAS_KIND == "canvas"
    assert module.CANVAS_ITEM == "canvas"


def test_canvas_spec_and_page_validation_rules() -> None:
    module = lecture_module()

    spec_pts = module.parse_page(CANVAS_WITH_POINTS)
    assert spec_pts.layout == "canvas"
    assert spec_pts.canvas is not None
    assert spec_pts.canvas.interactive is False
    assert spec_pts.figure_slot() == "canvas-full"
    assert len(spec_pts.narration()) == 4
    assert "光反应在类囊体捕获光能" in spec_pts.summary()

    spec_say = module.parse_page(CANVAS_SAY_ONLY)
    assert spec_say.layout == "canvas"
    assert spec_say.canvas is not None and spec_say.canvas.interactive is True
    assert spec_say.figure_slot() == "canvas-full"
    assert spec_say.narration() == (CANVAS_SAY_ONLY["say"],)

    # Missing canvas on canvas layout is rejected.
    with pytest.raises(ValueError, match="canvas"):
        module.parse_page(
            {"title": "缺少画板描述", "layout": "canvas", "say": "这里没有画板字段。"}
        )

    # Brief shorter than 10 chars or longer than 800 chars is rejected.
    with pytest.raises(ValueError, match="canvas|10"):
        module.parse_page(
            {
                "title": "简报过短",
                "layout": "canvas",
                "say": "简报太短应该被拒绝。",
                "canvas": {"brief": "画太阳"},
            }
        )
    with pytest.raises(ValueError, match="canvas|800"):
        module.parse_page(
            {
                "title": "简报过长",
                "layout": "canvas",
                "say": "简报超长应该被拒绝。",
                "canvas": {"brief": "图" * 801},
            }
        )

    # Canvas page with neither say nor points has no narration and is rejected.
    with pytest.raises(ValueError, match="say"):
        module.parse_page(
            {
                "title": "无讲稿画板",
                "layout": "canvas",
                "canvas": {"brief": "整页展示太阳系行星轨道比例与自转方向示意图"},
            }
        )

    # Title page forbids canvas.
    with pytest.raises(ValueError, match="title"):
        module.parse_page(
            {
                "title": "封面禁挂画板",
                "layout": "title",
                "sub": "快路径封面",
                "say": "欢迎来到本节课。",
                "canvas": {"brief": "企图在封面页附加全页自由画板动画"},
            }
        )

    # Non-canvas layouts forbid canvas.
    with pytest.raises(ValueError, match="canvas"):
        module.parse_page(
            {
                "title": "要点页不能混画板",
                "layout": "points",
                "points": [{"text": "要点一", "say": "第一条要点。"}],
                "canvas": {"brief": "企图在要点页同时挂整页自由画板"},
            }
        )

    # Canvas page cannot mix figure, demo, or formula.
    with pytest.raises(ValueError, match="canvas"):
        module.parse_page(
            dict(
                CANVAS_WITH_POINTS,
                figure={"draw": "额外的配图不应该和自由画板混用"},
            )
        )


def test_title_guard_strips_canvas_and_repair_handles_canvas_edge_cases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()

    # Title page guard: strips canvas and logs a warning while preserving fast-path title layout.
    with caplog.at_level("WARNING"):
        repaired_title = module.usable_page(
            {
                "title": "宇宙探索第一课",
                "layout": "title",
                "sub": "从太阳系出发",
                "say": "今天我们一起认识太阳系。",
                "canvas": {"brief": "全页星空背景与旋转行星动画封面"},
            }
        )
    assert repaired_title is not None
    assert repaired_title.layout == "title"
    assert repaired_title.canvas is None
    assert repaired_title.sub == "从太阳系出发"
    assert repaired_title.say == "今天我们一起认识太阳系。"
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)

    # Overlong brief (> 800 chars) is safely clipped to 800 chars in usable_page.
    oversized_brief = "整页展示热力学循环与能量转化细节，" * 80
    assert len(oversized_brief) > 800
    clipped = module.usable_page(
        dict(CANVAS_SAY_ONLY, canvas={"brief": oversized_brief, "interactive": True})
    )
    assert clipped is not None and clipped.canvas is not None
    assert clipped.layout == "canvas"
    assert len(clipped.canvas.brief) == 800
    assert clipped.canvas.interactive is True

    # Missing/too-short canvas with points degrades cleanly to points layout.
    degraded = module.usable_page(
        {
            "title": "画板降级为要点",
            "layout": "canvas",
            "canvas": {"brief": "太短"},
            "points": [
                {"text": "回退要点一", "say": "当画板简报不可用时自动退回要点页。"},
                {"text": "回退要点二", "say": "保证讲课流不会中断。"},
            ],
        }
    )
    assert degraded is not None
    assert degraded.layout == "points"
    assert degraded.canvas is None
    assert len(degraded.points) == 2

    # More than 5 points on a canvas page paginates the remainder onto a continuation points page.
    overflow = module.parse_page(
        dict(
            CANVAS_WITH_POINTS,
            theme="storybook",
            points=[
                {"text": f"环节 {idx}", "say": f"这是第 {idx} 个环节的讲解。"}
                for idx in range(1, 8)
            ],
        )
    )
    parts = overflow.pages()
    assert len(parts) == 2
    assert (parts[0].layout, len(parts[0].points), parts[0].theme) == ("canvas", 5, "storybook")
    assert parts[0].canvas is not None
    assert (parts[1].layout, len(parts[1].points), parts[1].theme) == ("points", 2, "storybook")
    assert parts[1].canvas is None


@pytest.mark.parametrize("theme_name", ALL_THEMES)
def test_canvas_fallback_slide_renders_clean_structured_content_with_no_slot_placeholder(
    theme_name: str,
) -> None:
    module = lecture_module()
    css = current_slide_css()

    # Case 1: canvas page with points -> same-theme point cards, NO dashed .slot placeholder.
    spec_pts = module.parse_page(dict(CANVAS_WITH_POINTS, theme=theme_name))
    html_pts = module.render_slide(spec_pts, number=2, style=css, runtime="")
    markup_pts = html_pts.split('<script type="application/json"', 1)[0]
    assert f'data-theme="{theme_name}"' in markup_pts
    assert "lec-canvas" in markup_pts
    assert 'class="slot' not in markup_pts
    assert "图示绘制中" not in markup_pts
    assert "演示生成中" not in markup_pts
    assert "has-figure" not in markup_pts
    assert "光反应在类囊体捕获光能" in markup_pts
    assert step_numbers(html_pts) == [0, 1, 2, 3]
    script_pts = module.lecture_script(html_pts)
    assert script_pts is not None
    assert [entry["say"] for entry in script_pts["steps"]] == list(spec_pts.narration())
    carried_pts = module.lecture_source(html_pts)
    assert carried_pts is not None and carried_pts["layout"] == "canvas"

    # Case 2: canvas page without points -> callout-style heading + sub/say summary, NO .slot.
    spec_say = module.parse_page(dict(CANVAS_SAY_ONLY, theme=theme_name))
    html_say = module.render_slide(spec_say, number=3, style=css, runtime="")
    markup_say = html_say.split('<script type="application/json"', 1)[0]
    assert f'data-theme="{theme_name}"' in markup_say
    assert "lec-canvas" in markup_say
    assert "callout-hero" in markup_say
    assert CANVAS_SAY_ONLY["sub"] in markup_say
    assert CANVAS_SAY_ONLY["say"] in markup_say
    assert 'class="slot' not in markup_say
    assert "图示绘制中" not in markup_say
    assert "演示生成中" not in markup_say
    assert step_numbers(html_say) == [0]
    script_say = module.lecture_script(html_say)
    assert script_say is not None
    assert [entry["say"] for entry in script_say["steps"]] == [CANVAS_SAY_ONLY["say"]]

    if theme_name != "chalkboard":
        for rendered in (html_pts, html_say):
            lowered = rendered.casefold()
            for legacy in BLACKBOARD_HEXES:
                assert legacy not in lowered

    # Canvas without points and without sub still renders say cleanly in callout-hero.
    bare_say = module.parse_page(
        {
            "title": "纯开场摘要画板",
            "layout": "canvas",
            "theme": theme_name,
            "say": "即使没有要点和副标题，底层降级页也会清晰呈现这段开场摘要。",
            "canvas": {"brief": "整页展示一段核心概念图解与视觉隐喻，帮助理解主旨"},
        }
    )
    html_bare = module.render_slide(bare_say, number=4, style=css, runtime="")
    markup_bare = html_bare.split('<script type="application/json"', 1)[0]
    assert "callout-hero" in markup_bare
    assert "即使没有要点和副标题" in markup_bare
    assert 'class="slot' not in markup_bare
    assert step_numbers(html_bare) == [0]


def test_normalize_record_expands_canvas_into_dual_layer_slide_and_worker() -> None:
    module = lecture_module()
    doc = StatusDocument(session_id="canvas-norm")

    records = module.normalize_record(
        {"page": CANVAS_WITH_POINTS},
        doc,
        default_theme="storybook",
    )
    slide, canvas = plan_items(records)

    assert (slide["kind"], canvas["kind"]) == ("slide", "canvas")
    assert slide["generate_content"] is True and canvas["generate_content"] is True
    assert slide["renderboard_operation"]["item_id"] == "slide"
    assert slide["renderboard_operation"]["z_index"] == 0
    assert slide["renderboard_operation"]["bounds"] == {
        "x": 0,
        "y": 0,
        "width": 1280,
        "height": 720,
    }
    assert json.loads(slide["instruction"])["theme"] == "storybook"

    assert canvas["id"] == f"{slide['id']}-canvas"
    assert canvas["max_attempts"] == 2
    canvas_op = canvas["renderboard_operation"]
    assert (
        canvas_op["action"],
        canvas_op["item_id"],
        canvas_op["page_title"],
        canvas_op["z_index"],
    ) == ("create_item", "canvas", "光合作用全景机制", 1)
    assert canvas_op["bounds"] == {"x": 0, "y": 0, "width": 1280, "height": 720}
    assert "叶绿体剖面" in canvas["abstract"]

    instruction = canvas["instruction"]
    assert "storybook" in instruction
    assert "light" in instruction.casefold()
    assert "--bg:#fffaf0" in instruction
    assert "光合作用全景机制" in instruction
    assert "4 steps total" in instruction
    assert "step 0" in instruction
    assert "step 1" in instruction and "光反应在类囊体捕获光能" in instruction
    assert "step 2" in instruction and "生成 ATP 与 NADPH 供能" in instruction
    assert "step 3" in instruction and "暗反应固定二氧化碳成糖" in instruction
    assert "data-step" in instruction
    assert "window.__lectureCue" in instruction
    assert "http://" in instruction or "external" in instruction.casefold()
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in instruction.casefold()

    # Interactive canvas with say only (no points) includes interaction guidance and 1 step total.
    say_records = module.normalize_record(
        {"page": CANVAS_SAY_ONLY},
        doc,
        default_theme="studio",
    )
    _, interactive_canvas = plan_items(say_records)
    interactive_inst = interactive_canvas["instruction"]
    assert "studio" in interactive_inst
    assert "1 step total" in interactive_inst
    assert "水循环动态全景" in interactive_inst
    assert (
        "interactive" in interactive_inst.casefold() or "interaction" in interactive_inst.casefold()
    )

    # CANVAS_BRIEF template itself has no hardcoded blackboard hexes or chalk wording,
    # and instructs workers to keep non-overlapping bands with the header visible.
    brief_lower = module.CANVAS_BRIEF.casefold()
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in brief_lower
    assert "blackboard" not in brief_lower and "chalk" not in brief_lower
    assert "overlap" in brief_lower and "header" in brief_lower


def test_normalize_record_strips_canvas_from_title_page_for_fast_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()
    with caplog.at_level("WARNING"):
        records = module.normalize_record(
            {
                "page": {
                    "title": "封面快路径",
                    "layout": "title",
                    "sub": "零等待首讲",
                    "say": "欢迎开始今天的课程。",
                    "canvas": {"brief": "不应该出现在封面上的整页自由画板动画"},
                }
            },
            StatusDocument(session_id="title-guard"),
            default_theme="storybook",
        )
    (slide,) = plan_items(records)
    assert slide["kind"] == "slide"
    parsed = json.loads(slide["instruction"])
    assert parsed["layout"] == "title"
    assert "canvas" not in parsed
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)


def test_normalize_record_updates_and_deletes_canvas_on_page_revision(tmp_path: Path) -> None:
    module = lecture_module()
    agent = lecture_agent(tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="slide",
            content="<p>old slide</p>",
            page_title="光合作用全景机制",
        )
    )
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="canvas",
            content="<p>old canvas</p>",
        )
    )

    # Re-emitting as canvas updates both slide and canvas on page 0.
    updated_records = module.normalize_record({"page": CANVAS_WITH_POINTS}, agent.read_status())
    u_slide, u_canvas = plan_items(updated_records)
    u_slide_op = u_slide["renderboard_operation"]
    u_canvas_op = u_canvas["renderboard_operation"]
    assert (u_slide_op["action"], u_slide_op["pageid"]) == ("update_item", 0)
    assert (u_canvas_op["action"], u_canvas_op["pageid"]) == ("update_item", 0)

    # Re-emitting the same title as a points page updates slide and deletes stale z=1 canvas.
    replaced_records = module.normalize_record(
        {
            "page": {
                "title": "光合作用全景机制",
                "layout": "points",
                "points": [{"text": "改用要点展示", "say": "这一页改用结构化要点讲解。"}],
            }
        },
        agent.read_status(),
    )
    r_slide, r_delete = plan_items(replaced_records)
    assert r_slide["renderboard_operation"]["action"] == "update_item"
    assert r_delete["kind"] == "canvas"
    assert r_delete["generate_content"] is False
    assert r_delete["renderboard_operation"] == {
        "action": "delete_item",
        "pageid": 0,
        "item_id": "canvas",
    }


def test_validate_lecture_plan_enforces_stable_canvas_item_id() -> None:
    module = lecture_module()
    document = StatusDocument(session_id="canvas-validate")

    def proposal(item_id: str) -> PlanProposal:
        return PlanProposal(
            items=(
                ProposalPlanItem(
                    id="p2-canvas",
                    title="光合作用全景机制 · 画板",
                    instruction="Build a 1280x720 canvas.",
                    abstract="光合作用全景机制",
                    kind="canvas",
                    acceptance=("visible",),
                    pageid=1,
                    renderboard_operation=RenderboardOperation(
                        action="create_item",
                        pageid=1,
                        item_id=item_id,
                        content="<p></p>",
                        page_title="光合作用全景机制",
                    ),
                    generate_content=True,
                ),
            )
        )

    module.validate_lecture_plan(proposal("canvas"), document)
    with pytest.raises(ValueError, match="item_id"):
        module.validate_lecture_plan(proposal("board"), document)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node for JS checks")

VALID_CANVAS_FRAGMENT = (
    "<style>.scene-grid{display:grid;grid-template-columns:1fr 1fr;gap:24px;padding:40px;}"
    ".panel{background:var(--card);border:1px solid var(--line);"
    "border-radius:16px;padding:24px;}</style>"
    '<section class="scene-grid">'
    '<header data-step="0"><h1>光合作用能量路径</h1></header>'
    '<div class="panel" data-step="1"><svg viewBox="0 0 420 180" width="100%" height="180">'
    '<circle cx="70" cy="90" r="42" fill="var(--series-1)"/>'
    '<text x="130" y="96" font-size="18" fill="var(--ink)">类囊体光反应捕获阳光</text></svg></div>'
    '<div class="panel" data-step="2">ATP 与 NADPH 将光能稳定运送到叶绿体基质。</div>'
    '<div class="panel" data-step="3">卡尔文循环利用能量将二氧化碳转化为葡萄糖。</div>'
    "</section>"
)

VALID_CANVAS_FENCED = f"```html\n{VALID_CANVAS_FRAGMENT}\n```"

DEFECTIVE_EXTERNAL_URL = (
    '<section style="padding:40px">'
    "<h1>加载外部资源的非法画板</h1>"
    "<p>这段文本足够长，用来确保不是因为内容为空被拦截，而是命中外链校验。</p>"
    '<script src="https://cdn.example.com/chart.min.js"></script>'
    "</section>"
)

DEFECTIVE_BLANK = '<div style="width:1280px;height:720px"></div>'

DEFECTIVE_JS_SYNTAX = (
    '<section style="padding:40px">'
    "<h1>带语法错误脚本的画板</h1>"
    "<p>这段说明文字超过八十字符，专门用来验证脚本语法错误会触发宿主的校验与重试流程。</p>"
    "<script>const energy = 1; const energy = 2;</script>"
    "</section>"
)

DEFECTIVE_JS_RUNTIME = (
    '<section style="padding:40px">'
    "<h1>带运行期错误脚本的画板</h1>"
    "<p>这段说明文字超过八十字符，专门用来验证首屏脚本抛异常会触发宿主的干跑校验与重试。</p>"
    "<script>nonExistentCanvasRenderer();</script>"
    "</section>"
)


def _planned(*records: dict[str, Any]) -> list[Any]:
    lines: list[dict[str, Any]] = [{"supersede": []}, *records]
    return [assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))]


async def test_workflow_canvas_happy_path_wraps_theme_cue_bridge_and_keeps_title_fast_path(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {
            "audience": "小学六年级",
            "known": "知道植物需要阳光",
            "style": "popular",
            "gaps": [],
        }
    }
    cover_with_stray_canvas = {
        "page": {
            "title": "植物的阳光工厂",
            "layout": "title",
            "sub": "一堂看懂光合作用的科普课",
            "say": "今天我们一起走进叶片里的阳光工厂。",
            "canvas": {"brief": "封面不应该触发全页自由画板生成，必须被宿主剥离"},
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover_with_stray_canvas, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FENCED)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    with caplog.at_level("WARNING"):
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "我六年级，直接给我讲讲光合作用")
        ):
            pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [(item.id, item.kind) for item in status.plan_items] == [
        ("p1", "slide"),
        ("p2", "slide"),
        ("p2-canvas", "canvas"),
    ]
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)

    # Page 0 cover stays fast-path title slide with no canvas item.
    page0_items = [
        entry.item_id
        for entry in status.renderboard.items
        if entry.pageid == 0 and not entry.deleted
    ]
    assert page0_items == ["slide"]
    cover_html = item_source(agent, 0, "slide")
    assert 'data-theme="storybook"' in cover_html.split("<style>", 1)[0]
    assert "lec-title" in cover_html.split("<style>", 1)[0]

    # Page 1 z=0 slide is same-theme fallback with no dashed .slot and complete narration.
    slide_html = item_source(agent, 1, "slide")
    assert 'data-theme="storybook"' in slide_html.split("<style>", 1)[0]
    assert "lec-canvas" in slide_html.split("<style>", 1)[0]
    assert 'class="slot' not in slide_html.split('<script type="application/json"', 1)[0]
    script = module.lecture_script(slide_html)
    assert script is not None and len(script["steps"]) == 4

    # Page 1 z=1 canvas is validated, wrapped with theme tokens + cue bridge + fit + page_source.
    canvas_html = item_source(agent, 1, "canvas")
    assert "```" not in canvas_html
    assert 'id="lecture-canvas-theme"' in canvas_html
    assert "--bg:#fffaf0" in canvas_html
    assert "--color-bg:#fffaf0" in canvas_html
    assert 'id="lecture-canvas-host"' in canvas_html
    assert "lecture-canvas-fade-in" in canvas_html
    assert 'id="lecture-canvas-root"' in canvas_html
    assert 'data-step-count="4"' in canvas_html
    assert "interax-component-event" in canvas_html and "lecture:cue" in canvas_html
    assert "光合作用能量路径" in canvas_html
    carried = module.lecture_source(canvas_html)
    assert carried is not None and "canvas" in carried
    assert "<style>" not in carried["canvas"]
    assert "光合作用能量路径" in carried["canvas"]
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in canvas_html.casefold()
    model.assert_complete()


@pytest.mark.parametrize(
    ("defective", "error_hint", "requires_node"),
    [
        (DEFECTIVE_EXTERNAL_URL, "external", False),
        (DEFECTIVE_BLANK, "visible", False),
        (DEFECTIVE_JS_SYNTAX, "syntax", True),
        (DEFECTIVE_JS_RUNTIME, "runtime", True),
    ],
)
async def test_workflow_canvas_retries_with_error_feedback_and_recovers(
    tmp_path: Path,
    defective: str,
    error_hint: str,
    requires_node: bool,
) -> None:
    if requires_node and shutil.which("node") is None:
        pytest.skip("needs node for JS syntax and dry-run checks")

    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "学过生物基础", "style": "theory", "gaps": []}
    }
    cover = {
        "page": {
            "title": "细胞能量转换",
            "layout": "title",
            "sub": "蓝图视角解析机制",
            "say": "今天我们系统拆解能量转换。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(defective)],
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_item = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_item.status == "done"
    assert canvas_item.attempts == 2

    # Second worker call received the specific validation error feedback from attempt 1.
    retry_payload = json.dumps(model.calls[2].input, ensure_ascii=False, default=str).casefold()
    assert error_hint in retry_payload

    # Theme (blueprint from theory) and step count (4) were preserved across retry.
    canvas_html = item_source(agent, 1, "canvas")
    assert "--bg:#eef4fb" in canvas_html
    assert 'data-step-count="4"' in canvas_html
    assert "光合作用能量路径" in canvas_html
    model.assert_complete()


async def test_workflow_canvas_exhausted_retries_falls_back_silently_to_z0_slide(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()
    learner = {
        "learner": {"audience": "初中生", "known": "零基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "能量转化导论",
            "layout": "title",
            "sub": "从阳光到化学能",
            "say": "我们开始讲能量转化。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(DEFECTIVE_EXTERNAL_URL)],
            [assistant_message(DEFECTIVE_BLANK)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    with caplog.at_level("WARNING"):
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "我初二，直接讲能量转化")
        ):
            pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_item = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_item.status == "done"
    assert canvas_item.attempts == 2
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)

    # z=1 canvas is silent transparent non-blocking fallback with no visible error text.
    canvas_html = item_source(agent, 1, "canvas")
    assert canvas_html == guard.SILENT_CANVAS_FALLBACK
    assert 'data-canvas-fallback="silent"' in canvas_html
    assert "pointer-events:none" in canvas_html
    assert "失败" not in canvas_html and "出错" not in canvas_html

    # z=0 slide remains completely intact, readable, and narrated in the course theme.
    slide_html = item_source(agent, 1, "slide")
    assert 'data-theme="editorial"' in slide_html.split("<style>", 1)[0]
    assert "光反应在类囊体捕获光能" in slide_html
    script = module.lecture_script(slide_html)
    assert script is not None and len(script["steps"]) == 4
    model.assert_complete()


async def test_workflow_canvas_respects_max_generated_chars_on_trim_and_oversize_fallback(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()
    learner = {
        "learner": {"audience": "大学生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "超长容量测试",
            "layout": "title",
            "sub": "上限校验",
            "say": "开始测试。",
        }
    }

    # Subcase A: ~27k fragment fits under 48k wrapped, trims page_source cleanly without failing.
    near_limit_fragment = (
        '<section style="padding:32px"><h1>大画板信息图</h1>'
        + "".join(
            f'<p data-step="1">第 {i:03d} 条详细图注说明能量流动与系统反馈结构。</p>'
            for i in range(600)
        )
        + "</section>"
    )
    assert 24000 < len(near_limit_fragment) < 35000
    model_a = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_SAY_ONLY}),
            [assistant_message(near_limit_fragment)],
        ]
    )
    agent_a = lecture_agent(tmp_path / "trim", model=model_a)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent_a, "直接开始测试")):
        pass
    assert agent_a.read_status().run_state == "completed", agent_a.read_status().run_error
    stored_a = item_source(agent_a, 1, "canvas")
    assert len(stored_a) <= 48000
    assert "大画板信息图" in stored_a
    carried_a = module.lecture_source(stored_a)
    assert carried_a is not None and carried_a["canvas"].endswith("…")
    model_a.assert_complete()

    # Subcase B: raw <48k but >48k after host wrapping -> retries once, then falls back silently.
    oversized_after_wrap = (
        '<section style="padding:32px"><h1>超大画板</h1>'
        + ("<p>这是超长节点内容用于验证四万八千字符上限拦截与降级机制。</p>" * 1300)
        + "</section>"
    )
    assert 44500 < len(oversized_after_wrap) < 48000
    model_b = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_SAY_ONLY}),
            [assistant_message(oversized_after_wrap)],
            [assistant_message(oversized_after_wrap)],
        ]
    )
    agent_b = lecture_agent(tmp_path / "oversize", model=model_b)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent_b, "直接开始测试")):
        pass
    assert agent_b.read_status().run_state == "completed", agent_b.read_status().run_error
    assert item_source(agent_b, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    retry_msg = json.dumps(model_b.calls[2].input, ensure_ascii=False, default=str)
    assert "48000" in retry_msg
    model_b.assert_complete()


async def test_workflow_followup_and_short_supplement_support_canvas_with_theme_inheritance(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "小学五年级", "known": "知道水流", "style": "popular", "gaps": []}
    }
    turn1 = _planned(
        learner,
        {
            "page": {
                "title": "地球的水世界",
                "layout": "title",
                "sub": "从海洋到云端",
                "say": "今天一起探索地球上的水。",
            }
        },
        {
            "page": {
                "title": "水的三态",
                "layout": "points",
                "points": [{"text": "液态、气态与固态", "say": "水会随着温度在三种形态间切换。"}],
            }
        },
    )
    turn2_followup = _planned({"page": CANVAS_SAY_ONLY})
    turn3_override = _planned(
        {
            "page": dict(
                CANVAS_WITH_POINTS,
                title="深色极客看能量循环",
                theme="深色极客风",
            )
        }
    )
    model = ScriptedModel(
        [
            turn1,
            turn2_followup,
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            turn3_override,
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path / "followup", model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我五年级，直接讲地球上的水")):
        pass
    p0_before = item_source(agent, 0, "slide")
    p1_before = item_source(agent, 1, "slide")

    # Follow-up canvas page inherits storybook theme.
    followup_goal = "追问（学习者在讲到《水的三态》这一页时提出）：能画一张水循环全景图吗？"
    async for _ in workflow.run(WorkflowContext(agent, followup_goal)):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    p2_slide_before = item_source(agent, 2, "slide")
    p2_canvas_before = item_source(agent, 2, "canvas")
    assert 'data-theme="storybook"' in p2_slide_before.split("<style>", 1)[0]
    assert "--bg:#fffaf0" in p2_canvas_before

    # Mid-course theme override affects only the new canvas page; earlier pages stay intact.
    override_goal = (
        "追问（学习者在讲到《水循环动态全景》这一页时提出）：换成深色极客风再画一张能量循环"
    )
    async for _ in workflow.run(WorkflowContext(agent, override_goal)):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    assert 'data-theme="studio"' in item_source(agent, 3, "slide").split("<style>", 1)[0]
    assert "--bg:#0d111a" in item_source(agent, 3, "canvas")
    assert item_source(agent, 0, "slide") == p0_before
    assert item_source(agent, 1, "slide") == p1_before
    assert item_source(agent, 2, "slide") == p2_slide_before
    assert item_source(agent, 2, "canvas") == p2_canvas_before
    model.assert_complete()

    # Short supplement (【简短补充】) allows canvas directly without a title page.
    supp_model = ScriptedModel(
        [
            _planned({"page": dict(CANVAS_SAY_ONLY, theme="blueprint")}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    supp_agent = lecture_agent(tmp_path / "supplement", model=supp_model)
    async for _ in workflow.run(
        WorkflowContext(supp_agent, "【简短补充】用实验蓝图画一张水循环示意图")
    ):
        pass
    assert supp_agent.read_status().run_state == "completed", supp_agent.read_status().run_error
    assert 'data-theme="blueprint"' in item_source(supp_agent, 0, "slide").split("<style>", 1)[0]
    assert "--bg:#eef4fb" in item_source(supp_agent, 0, "canvas")
    supp_model.assert_complete()


async def test_workflow_drops_handwritten_raw_canvas_plan_item_cleanly(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()
    raw_canvas = {
        "plan_item": {
            "id": "hand-canvas",
            "kind": "canvas",
            "title": "手写画板项",
            "abstract": "不应直接放行",
            "instruction": "<div>raw</div>",
            "acceptance": ["visible"],
        }
    }
    valid_cover = {
        "page": {
            "title": "稳健规划测试",
            "layout": "title",
            "sub": "忽略手写 canvas plan_item",
            "say": "规划器误发原始画板项时不会打断课程。",
        }
    }
    model = ScriptedModel([_planned(raw_canvas, valid_cover)])
    agent = lecture_agent(tmp_path, model=model)
    with caplog.at_level("WARNING"):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "直接讲稳健规划")):
            pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [(item.id, item.kind) for item in status.plan_items] == [("p1", "slide")]
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)
    model.assert_complete()


def test_skill_md_lifts_visual_caps_and_guides_themes_layouts_and_canvas_ratios() -> None:
    skill_md = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    lowered = skill_md.casefold()

    # Old hard caps are removed.
    assert "up to four pages" not in lowered
    assert "neither of the first two" not in lowered

    # Bespoke art_direction + all 5 backwards-compatible preset themes are documented.
    assert "art_direction" in lowered
    for theme_name in ALL_THEMES:
        assert theme_name in lowered
    assert "theme" in lowered

    # Hybrid Visual-First page composition (host backbone + selective 2-3 canvas showcase).
    for layout_name in ("cards", "timeline", "callout", "split", "canvas"):
        assert f"`{layout_name}`" in skill_md
    assert "page 2" in lowered or "second page" in lowered
    assert "65%" in skill_md and "80%" in skill_md
    assert "20%" in skill_md and "35%" in skill_md
    assert "adjacent" in lowered or "consecutive" in lowered
    fast_paths = (
        "`plot`",
        "`flow`",
        "`forces`",
        "`circuit`",
        "`lens`",
        "`light`",
        "`derive`",
        "`code`",
        "`quiz`",
    )
    for fast_path in fast_paths:
        assert fast_path in skill_md

    # config.toml raises max_concurrency to 8 and sets max_tokens = 16384.
    config_toml = (SKILL_DIR / "config.toml").read_text(encoding="utf-8")
    assert "max_concurrency = 8" in config_toml
    assert "max_tokens = 16384" in config_toml
    assert "`sketch`" in skill_md
    assert "surface" in lowered and "omit" in lowered


async def test_planning_instructions_and_record_schema_guide_themes_variety_and_canvas(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    instructions = module.PLANNING_INSTRUCTIONS
    lowered = instructions.casefold()

    # Learner record and page fields document bespoke art_direction + preset theme overrides.
    for theme_name in ALL_THEMES:
        assert theme_name in lowered
    assert '"art_direction"' in instructions
    assert "- art_direction:" in instructions
    assert '"theme"' in instructions
    assert "- theme:" in instructions

    # Hybrid Visual-First target, layout variety, and instant Page 1/2 latency boundaries.
    assert "65%" in instructions and "80%" in instructions
    assert "20%" in instructions and "35%" in instructions
    assert "page 2" in lowered or "second page" in lowered
    assert "adjacent" in lowered or "consecutive" in lowered
    for layout_name in ("cards", "timeline", "callout", "split", "canvas"):
        assert layout_name in lowered

    # CANVAS_BRIEF enforces visual-first >= 60% rule and forbids generic card stacks/bullet lists.
    canvas_brief_lower = module.CANVAS_BRIEF.casefold()
    assert "60%" in canvas_brief_lower
    assert "bullet" in canvas_brief_lower or "card stack" in canvas_brief_lower
    assert "art direction" in canvas_brief_lower

    # RECORD_SCHEMA exposes compact bespoke art_direction (omitting auto-derived surface/ink/muted)
    # + preset theme and guides layout selection across host layouts and selective canvas.
    learner_schema = module.RECORD_SCHEMA["learner_record"]["learner"]
    assert "art_direction" in learner_schema
    assert {
        "name",
        "mood",
        "mode",
        "bg",
        "accent",
        "palette",
        "typography",
        "motif",
    } <= set(learner_schema["art_direction"])
    for omitted in ("surface", "ink", "muted"):
        assert omitted not in learner_schema["art_direction"]
    assert "theme" in learner_schema
    for theme_name in ALL_THEMES:
        assert theme_name in learner_schema["theme"]
    page_schema = module.RECORD_SCHEMA["page_record"]["page"]
    assert "canvas" in page_schema["layout"] and "timeline" in page_schema["layout"]
    assert "sketch" in page_schema["canvas"]
    assert "theme" in page_schema
    assert "art_direction" in page_schema
    for schema_key in ("cards_page", "timeline_page", "callout_page", "split_page", "canvas_page"):
        assert schema_key in module.RECORD_SCHEMA
    assert "sketch" in module.RECORD_SCHEMA["canvas_page"]["page"]["canvas"]

    # ON_SCENE does not prevent programming lectures from using the new layouts or canvas.
    for layout_name in ("cards", "timeline", "callout", "split", "canvas"):
        assert layout_name in module.ON_SCENE

    # Workflow passes the updated planning instructions + schema to the model on a new lecture.
    ask = {
        "ask": {
            "say": "开始之前先了解一下你的年级和基础。",
            "questions": [
                {"q": "你现在在什么阶段？", "options": ["小学", "初中", "高中", "大学或工作"]}
            ],
        }
    }
    model = ScriptedModel([_planned(ask)])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "给我讲讲光的散射")):
        pass
    sent = (model.calls[0].system_instructions or "") + json.dumps(
        model.calls[0].input, ensure_ascii=False, default=str
    )
    expected_tokens = (
        "art_direction",
        "storybook",
        "editorial",
        "blueprint",
        "studio",
        "chalkboard",
        "canvas_page",
        "Hybrid Visual-First",
    )
    for token in expected_tokens:
        assert token in sent
    model.assert_complete()


async def test_canvas_pending_placeholder_is_hidden_while_worker_runs_and_shown_when_ready(
    tmp_path: Path,
) -> None:
    import asyncio

    module = lecture_module()
    worker_started = asyncio.Event()
    release_worker = asyncio.Event()

    class PausingCanvasModel(ScriptedModel):
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            call_index = len(self.calls)
            base_stream = super().stream_response(*args, **kwargs)

            async def gated() -> Any:
                if call_index == 1:
                    worker_started.set()
                    await release_worker.wait()
                async for event in base_stream:
                    yield event

            return gated()

    learner = {
        "learner": {"audience": "小学六年级", "known": "零基础", "style": "popular", "gaps": []}
    }
    cover = {
        "page": {
            "title": "等待期间隐藏占位测试",
            "layout": "title",
            "sub": "先展示同主题降级页",
            "say": "我们开始讲课。",
        }
    }
    model = PausingCanvasModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)

    async def drive() -> None:
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "我六年级，直接讲光合作用")
        ):
            pass

    runner = asyncio.create_task(drive())
    try:
        await asyncio.wait_for(worker_started.wait(), timeout=10)
        status_pending = agent.read_status()
        canvas_pending = next(
            entry
            for entry in status_pending.renderboard.items
            if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
        )
        assert canvas_pending.hidden is True
        page1_pending = (agent.workspace_root / "renderboard/pages/page-1.html").read_text(
            encoding="utf-8"
        )
        canvas_iframe_match = re.search(r'<iframe[^>]*data-item-id="canvas"[^>]*>', page1_pending)
        assert canvas_iframe_match is not None
        assert "display:none" in canvas_iframe_match.group(0)
        page1_record = next(p for p in status_pending.renderboard.pages if p.pageid == 1)
        assert all(item_id != "canvas" for item_id, _ in page1_record.selected_items)
    finally:
        release_worker.set()
    await asyncio.wait_for(runner, timeout=15)

    status_done = agent.read_status()
    assert status_done.run_state == "completed", status_done.run_error
    canvas_done = next(
        entry
        for entry in status_done.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_done.hidden is False
    page1_done = (agent.workspace_root / "renderboard/pages/page-1.html").read_text(
        encoding="utf-8"
    )
    canvas_iframe_done = re.search(r'<iframe[^>]*data-item-id="canvas"[^>]*>', page1_done)
    assert canvas_iframe_done is not None
    assert "display:none" not in canvas_iframe_done.group(0)
    assert "光合作用能量路径" in item_source(agent, 1, "canvas")
    model.assert_complete()


async def test_canvas_update_item_applies_json_patch_cleanly_without_double_wrapping(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "画板局部更新测试",
            "layout": "title",
            "sub": "验证 JSON 补丁不破坏画板",
            "say": "我们来看画板更新。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            # Revision 1: valid empty JSON patch preserves existing canvas cleanly.
            _planned({"page": dict(CANVAS_WITH_POINTS, theme="blueprint")}),
            [assistant_message('{"edits": []}')],
            # Revision 2: localized JSON patch updates fragment text and re-wraps once.
            _planned({"page": dict(CANVAS_WITH_POINTS, theme="studio")}),
            [
                assistant_message(
                    json.dumps(
                        {
                            "edits": [
                                {
                                    "old": "<h1>光合作用能量路径</h1>",
                                    "new": "<h1>光合作用能量路径（精修版）</h1>",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                )
            ],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass
    assert agent.read_status().run_state == "completed"

    async for _ in workflow.run(WorkflowContext(agent, "把《光合作用全景机制》这一页换成蓝图风")):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    after_empty_patch = item_source(agent, 1, "canvas")
    assert 'data-canvas-fallback="silent"' not in after_empty_patch
    assert "光合作用能量路径" in after_empty_patch
    assert "--bg:#eef4fb" in after_empty_patch
    assert after_empty_patch.count('id="lecture-canvas-root"') == 1
    assert after_empty_patch.count('http-equiv="Content-Security-Policy"') == 1

    async for _ in workflow.run(
        WorkflowContext(agent, "把《光合作用全景机制》这一页标题改精修版并换极客风")
    ):
        pass
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    after_text_patch = item_source(agent, 1, "canvas")
    assert 'data-canvas-fallback="silent"' not in after_text_patch
    assert "光合作用能量路径（精修版）" in after_text_patch
    assert "--bg:#0d111a" in after_text_patch
    assert after_text_patch.count('id="lecture-canvas-root"') == 1
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is False
    model.assert_complete()


async def test_canvas_failure_makes_at_most_two_model_calls_total_and_hides_item(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()
    learner = {
        "learner": {"audience": "初中生", "known": "零基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "调用预算测试",
            "layout": "title",
            "sub": "至多两次模型调用",
            "say": "开始测试。",
        }
    }
    # Only 1 planner + 2 non-HTML worker replies; if inner retries ran, ScriptedModel would exhaust.
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message("plain text response 1 without html")],
            [assistant_message("plain text response 2 without html")],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我初二，直接讲能量")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert len(model.calls) == 3  # 1 planner + 2 worker calls total
    canvas_plan = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_plan.attempts == 2
    assert canvas_plan.status == "done"
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    model.assert_complete()


async def test_canvas_worker_runtime_exception_degrades_silently_without_failing_lecture(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()

    class FailingWorkerModel(ScriptedModel):
        def __init__(self, responses: Any) -> None:
            super().__init__(responses)
            self.worker_failures = 0

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            if len(self.calls) >= 1:
                self.worker_failures += 1

                async def fail_stream() -> Any:
                    if False:
                        yield None
                    raise RuntimeError("upstream 503 service unavailable")

                return fail_stream()
            return super().stream_response(*args, **kwargs)

    learner = {"learner": {"audience": "高中生", "known": "有基础", "style": "theory", "gaps": []}}
    cover = {
        "page": {
            "title": "服务异常静默降级",
            "layout": "title",
            "sub": "单页画板异常不中断整课",
            "say": "开始讲课。",
        }
    }
    model = FailingWorkerModel([_planned(learner, cover, {"page": CANVAS_WITH_POINTS})])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_plan = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_plan.status == "done"
    assert canvas_plan.attempts == 2
    assert model.worker_failures == 2
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    assert "光反应在类囊体捕获光能" in item_source(agent, 1, "slide")


async def test_canvas_update_failure_hides_previously_visible_canvas(tmp_path: Path) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "更新失败隐藏画板",
            "layout": "title",
            "sub": "重试耗尽隐藏上层",
            "say": "开始讲课。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            _planned({"page": dict(CANVAS_WITH_POINTS, theme="studio")}),
            [assistant_message(DEFECTIVE_BLANK)],
            [assistant_message(DEFECTIVE_EXTERNAL_URL)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()
    async for _ in workflow.run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass
    assert (
        next(
            entry
            for entry in agent.read_status().renderboard.items
            if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
        ).hidden
        is False
    )

    async for _ in workflow.run(WorkflowContext(agent, "把《光合作用全景机制》这一页换极客风")):
        pass
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    model.assert_complete()


async def test_example_script_checks_kill_and_wait_subprocess_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    module = lecture_module()

    class CancelTrackedProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0
            self.wait_calls = 0
            self.started = asyncio.Event()

        async def communicate(self) -> tuple[bytes, bytes]:
            self.started.set()
            await asyncio.sleep(60)
            return b"", b""

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

        async def wait(self) -> int:
            self.wait_calls += 1
            return -9

    for label, coro_factory in (
        ("_script_fault", lambda: module._script_fault("const x = 1;", False)),
        ("_script_stops", lambda: module._script_stops("<div id='a'></div>", ["const x = 1;"])),
    ):
        proc = CancelTrackedProcess()

        async def fake_exec(
            *_args: object,
            _proc: CancelTrackedProcess = proc,
            **_kwargs: object,
        ) -> CancelTrackedProcess:
            return _proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        task = asyncio.create_task(coro_factory())
        await proc.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.kill_calls == 1, f"{label} did not kill subprocess on cancel"
        assert proc.wait_calls == 1, f"{label} did not await subprocess on cancel"


async def test_new_lecture_first_page_with_canvas_layout_degrades_to_fast_path(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "小学六年级", "known": "零基础", "style": "popular", "gaps": []}
    }
    first_page_canvas = dict(CANVAS_WITH_POINTS, title="误标为画板的首页")
    second_page_canvas = dict(CANVAS_SAY_ONLY, title="第二页允许自由画板")
    model = ScriptedModel(
        [
            _planned(learner, {"page": first_page_canvas}, {"page": second_page_canvas}),
            # Only page 1 spawns a canvas worker; page 0 must stay fast-path slide only!
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    with caplog.at_level("WARNING"):
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "我六年级，直接讲光合作用")
        ):
            pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [(item.id, item.kind) for item in status.plan_items] == [
        ("p1", "slide"),
        ("p2", "slide"),
        ("p2-canvas", "canvas"),
    ]
    page0_items = [
        entry.item_id
        for entry in status.renderboard.items
        if entry.pageid == 0 and not entry.deleted
    ]
    assert page0_items == ["slide"]
    assert any("canvas" in record.getMessage().casefold() for record in caplog.records)
    model.assert_complete()


async def test_canvas_update_item_handles_html_fenced_empty_json_patch_cleanly(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "围栏补丁更新测试",
            "layout": "title",
            "sub": "html 围栏内 JSON 补丁不能覆盖原画板",
            "say": "开始讲课。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            _planned({"page": dict(CANVAS_WITH_POINTS, theme="blueprint")}),
            [assistant_message('```html\n{"edits": []}\n```')],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass
    assert agent.read_status().run_state == "completed"

    async for _ in workflow.run(WorkflowContext(agent, "把《光合作用全景机制》这一页换成蓝图风")):
        pass
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    updated_canvas = item_source(agent, 1, "canvas")
    assert "光合作用能量路径" in updated_canvas
    assert '{"edits": []}' not in updated_canvas
    assert "--bg:#eef4fb" in updated_canvas
    assert updated_canvas.count('id="lecture-canvas-root"') == 1
    model.assert_complete()


async def test_canvas_unregistered_tool_calls_stay_within_two_worker_model_calls_total(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()
    learner = {
        "learner": {"audience": "初中生", "known": "零基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "未知工具预算测试",
            "layout": "title",
            "sub": "严格不超过两次模型调用",
            "say": "开始讲课。",
        }
    }
    # Exactly 1 planner + 2 worker calls; if canvas_worker allowed >1 turn, ScriptedModel runs out.
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [function_call("nonexistent_canvas_tool", {"x": 1}, call_id="call-1")],
            [function_call("nonexistent_canvas_tool", {"x": 2}, call_id="call-2")],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我初二，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert len(model.calls) == 3  # 1 planner + 2 worker calls total
    canvas_plan = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_plan.attempts == 2
    assert canvas_plan.status == "done"
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    model.assert_complete()


async def test_zero_canvas_lecture_performs_zero_status_reads_on_plan_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    pages = [
        {
            "page": {
                "title": "零画板性能测试",
                "layout": "title",
                "sub": "验证不读状态盘",
                "say": "开场白。",
            }
        },
        *[
            {
                "page": {
                    "title": f"结构化第 {idx} 页",
                    "layout": "points",
                    "say": f"第 {idx} 页开场。",
                    "points": [{"text": f"核心要点 {idx}", "say": f"讲解第 {idx} 页要点。"}],
                }
            }
            for idx in range(1, 6)
        ],
    ]
    model = ScriptedModel([_planned(learner, *pages)])
    agent = lecture_agent(tmp_path, model=model)

    total_reads = 0
    orig_read_status = agent.read_status

    def spy_read_status() -> Any:
        nonlocal total_reads
        total_reads += 1
        return orig_read_status()

    monkeypatch.setattr(agent, "read_status", spy_read_status)
    seen_plan_done = 0
    async for event in module.LectureWorkflow().run(
        WorkflowContext(agent, "我高二，直接讲力学基础")
    ):
        if event.type == "plan_done":
            seen_plan_done += 1

    assert seen_plan_done == 6
    # Only the single initial status check at workflow entry is needed; zero per-plan_done reads.
    assert total_reads == 1, f"expected 1 read_status call, got {total_reads}"
    assert orig_read_status().run_state == "completed"
    model.assert_complete()


async def test_new_lecture_first_page_strips_canvas_figure_and_demo_for_fast_path(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "小学六年级", "known": "零基础", "style": "popular", "gaps": []}
    }
    first_page_overloaded = {
        **CANVAS_WITH_POINTS,
        "title": "首页同时含画板配图和演示",
        "figure": {"draw": "画一张复杂的叶绿体示意图"},
        "demo": {"build": "做一个互动叶绿体模拟演示"},
    }
    second_page_points = {
        "title": "第二页正文",
        "layout": "points",
        "say": "第二页正文。",
        "points": [{"text": "光合作用场所", "say": "光合作用发生在叶绿体里。"}],
    }
    # Only 1 model call (Planner): Page 0 must spawn ZERO workers.
    model = ScriptedModel(
        [_planned(learner, {"page": first_page_overloaded}, {"page": second_page_points})]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我六年级，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [(item.id, item.kind) for item in status.plan_items] == [
        ("p1", "slide"),
        ("p2", "slide"),
    ]
    page0_items = [
        entry.item_id
        for entry in status.renderboard.items
        if entry.pageid == 0 and not entry.deleted
    ]
    assert page0_items == ["slide"]
    assert len(model.calls) == 1
    model.assert_complete()


async def test_canvas_redraw_hides_stale_canvas_while_worker_runs_and_reveals_when_done(
    tmp_path: Path,
) -> None:
    import asyncio

    module = lecture_module()
    redraw_started = asyncio.Event()
    release_redraw = asyncio.Event()

    class PausingRedrawModel(ScriptedModel):
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            call_index = len(self.calls)
            base_stream = super().stream_response(*args, **kwargs)

            async def gated() -> Any:
                # Calls 0-1: initial planner+canvas; Calls 2-3: redraw planner+canvas.
                if call_index == 3:
                    redraw_started.set()
                    await release_redraw.wait()
                async for event in base_stream:
                    yield event

            return gated()

    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "重绘隐藏旧画板测试",
            "layout": "title",
            "sub": "验证重绘期间底页可见",
            "say": "开始讲课。",
        }
    }
    updated_canvas_page = {
        **CANVAS_WITH_POINTS,
        "theme": "studio",
        "points": [
            {"text": "新版底页要点一", "say": "这是新版底页要点一。"},
            {"text": "新版底页要点二", "say": "这是新版底页要点二。"},
        ],
    }
    updated_canvas_html = VALID_CANVAS_FRAGMENT.replace("光合作用能量路径", "光合作用能量路径·新版")
    model = PausingRedrawModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            _planned({"page": updated_canvas_page}),
            [assistant_message(updated_canvas_html)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass
    assert (
        next(
            entry
            for entry in agent.read_status().renderboard.items
            if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
        ).hidden
        is False
    )

    async def run_redraw() -> None:
        async for _ in workflow.run(
            WorkflowContext(agent, "把《光合作用全景机制》这一页换极客风并更新内容")
        ):
            pass

    runner = asyncio.create_task(run_redraw())
    try:
        await asyncio.wait_for(redraw_started.wait(), timeout=10)
        status_mid = agent.read_status()
        canvas_mid = next(
            entry
            for entry in status_mid.renderboard.items
            if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
        )
        assert canvas_mid.hidden is True, "stale canvas must stay hidden while redraw Worker runs"
    finally:
        release_redraw.set()
    await asyncio.wait_for(runner, timeout=15)

    status_done = agent.read_status()
    assert status_done.run_state == "completed", status_done.run_error
    canvas_done = next(
        entry
        for entry in status_done.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_done.hidden is False
    assert "光合作用能量路径·新版" in item_source(agent, 1, "canvas")
    model.assert_complete()


async def test_canvas_repeated_timeout_degrades_silently_without_failing_lecture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    module = lecture_module()
    guard = canvas_guard_module()

    class SlowCanvasModel(ScriptedModel):
        def __init__(self, responses: Any) -> None:
            super().__init__(responses)
            self.worker_timeouts = 0

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            if len(self.calls) >= 1:
                self.worker_timeouts += 1

                async def hang() -> Any:
                    if False:
                        yield None
                    await asyncio.sleep(10)

                return hang()
            return super().stream_response(*args, **kwargs)

    orig_page_records = module._page_records

    def short_timeout_page_records(*args: Any, **kwargs: Any) -> list[Any]:
        records = orig_page_records(*args, **kwargs)
        for entry in records:
            plan = entry.get("plan_item") if isinstance(entry, dict) else None
            if isinstance(plan, dict) and plan.get("kind") == module.CANVAS_KIND:
                plan["timeout_seconds"] = 0.35
        return records

    monkeypatch.setattr(module, "_page_records", short_timeout_page_records)

    learner = {"learner": {"audience": "高中生", "known": "有基础", "style": "theory", "gaps": []}}
    cover = {
        "page": {
            "title": "超时静默降级测试",
            "layout": "title",
            "sub": "连续超时不中断整课",
            "say": "开始讲课。",
        }
    }
    model = SlowCanvasModel([_planned(learner, cover, {"page": CANVAS_WITH_POINTS})])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_plan = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_plan.status == "done"
    assert canvas_plan.attempts == 2
    assert model.worker_timeouts == 2
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    assert "光反应在类囊体捕获光能" in item_source(agent, 1, "slide")


async def test_zero_canvas_lecture_with_new_figure_skips_existing_html_status_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "新建配图不重复读盘",
            "layout": "title",
            "sub": "验证 create_item 跳过旧 HTML 查询",
            "say": "开场白。",
        }
    }
    points_with_figure = {
        "page": {
            "title": "牛顿第二定律图示",
            "layout": "points",
            "say": "这一页带有一张新建普通配图。",
            "points": [{"text": "合外力与加速度成正比", "say": "加速度与合外力方向一致。"}],
            "figure": {"draw": "画一张小车受力示意图"},
        }
    }
    figure_svg = (
        '<svg viewBox="0 0 400 260"><rect width="400" height="260" fill="#f8fafc"/>'
        '<circle cx="200" cy="130" r="60" fill="#2563eb"/></svg>'
    )
    model = ScriptedModel(
        [
            _planned(learner, cover, points_with_figure),
            [assistant_message(figure_svg)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)

    total_reads = 0
    orig_read_status = agent.read_status

    def spy_read_status() -> Any:
        nonlocal total_reads
        total_reads += 1
        return orig_read_status()

    monkeypatch.setattr(agent, "read_status", spy_read_status)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲牛顿定律")):
        pass

    # Expected: 1 read at workflow entry + 1 read in _split_figure_step;
    # 0 reads in _existing_item_html because figure action is create_item.
    assert total_reads == 2, f"expected 2 read_status calls for new figure, got {total_reads}"
    assert orig_read_status().run_state == "completed"
    model.assert_complete()


@pytest.mark.parametrize(
    ("timeout_seconds", "cleanup_seconds"),
    [
        (0.5, 0.18),
        (2.4, 1.2),
    ],
)
async def test_canvas_repeated_timeout_with_slow_cancel_cleanup_degrades_silently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_seconds: float,
    cleanup_seconds: float,
) -> None:
    import asyncio

    module = lecture_module()
    guard = canvas_guard_module()

    class SlowCleanupCanvasModel(ScriptedModel):
        def __init__(self, responses: Any) -> None:
            super().__init__(responses)
            self.worker_timeouts = 0
            self.cleanups_finished = 0

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            if len(self.calls) >= 1:
                self.worker_timeouts += 1

                async def hang_with_slow_cleanup() -> Any:
                    if False:
                        yield None
                    try:
                        await asyncio.sleep(30)
                    finally:
                        await asyncio.sleep(cleanup_seconds)
                        self.cleanups_finished += 1

                return hang_with_slow_cleanup()
            return super().stream_response(*args, **kwargs)

    orig_page_records = module._page_records

    def bounded_timeout_records(*args: Any, **kwargs: Any) -> list[Any]:
        records = orig_page_records(*args, **kwargs)
        for entry in records:
            plan = entry.get("plan_item") if isinstance(entry, dict) else None
            if isinstance(plan, dict) and plan.get("kind") == module.CANVAS_KIND:
                plan["timeout_seconds"] = timeout_seconds
        return records

    monkeypatch.setattr(module, "_page_records", bounded_timeout_records)

    learner = {"learner": {"audience": "高中生", "known": "有基础", "style": "theory", "gaps": []}}
    cover = {
        "page": {
            "title": "慢清理超时降级测试",
            "layout": "title",
            "sub": "异步清理超过冗余窗口仍静默降级",
            "say": "开始讲课。",
        }
    }
    model = SlowCleanupCanvasModel([_planned(learner, cover, {"page": CANVAS_WITH_POINTS})])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    canvas_plan = next(item for item in status.plan_items if item.kind == "canvas")
    assert canvas_plan.status == "done"
    assert canvas_plan.attempts == 2
    assert model.worker_timeouts == 2
    assert model.cleanups_finished == 2
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    assert "光反应在类囊体捕获光能" in item_source(agent, 1, "slide")


def test_canvas_brief_and_planning_enforce_cue_entry_svg_transform_and_fallback() -> None:
    module = lecture_module()
    brief = module.CANVAS_BRIEF
    assert "addEventListener('message'" in brief
    assert "window.__lectureCue" in brief
    assert 'transform="translate(...)"' in brief
    assert "CSS transform" in brief
    assert "z-index > 0" in brief

    skill_text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert "interactive: true" in skill_text
    assert "static" in skill_text and "fallback" in skill_text
    assert "static slide" in module.PLANNING_INSTRUCTIONS


async def test_exhausted_canvas_fallback_marks_z0_slide_and_redraw_recovery_clears_it(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    guard = canvas_guard_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "降级状态同步测试",
            "layout": "title",
            "sub": "验证底页静态兜底标注与重绘恢复",
            "say": "开始测试。",
        }
    }
    interactive_canvas_page = {
        **CANVAS_WITH_POINTS,
        "canvas": {**CANVAS_WITH_POINTS["canvas"], "interactive": True},
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": interactive_canvas_page}),
            [assistant_message(DEFECTIVE_EXTERNAL_URL)],
            [assistant_message(DEFECTIVE_BLANK)],
            # Turn 2: redraw succeeds and recovers from static fallback.
            _planned({"page": dict(interactive_canvas_page, theme="blueprint")}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass
    assert agent.read_status().run_state == "completed"
    assert item_source(agent, 1, "canvas") == guard.SILENT_CANVAS_FALLBACK

    fallback_slide = item_source(agent, 1, "slide")
    assert 'data-canvas-state="static-fallback"' in fallback_slide.split("<style>", 1)[0]
    fallback_source = module.lecture_source(fallback_slide)
    assert fallback_source is not None
    assert fallback_source["canvas_fallback"] == "static"
    assert fallback_source["canvas"]["interactive"] is False
    assert "静态要点底页" in fallback_source["canvas_fallback_note"]
    fallback_script = module.lecture_script(fallback_slide)
    assert fallback_script is not None and len(fallback_script["steps"]) == 4

    async for _ in workflow.run(WorkflowContext(agent, "把《光合作用全景机制》换蓝图风重绘一次")):
        pass
    assert agent.read_status().run_state == "completed"
    assert 'data-canvas-fallback="silent"' not in item_source(agent, 1, "canvas")

    recovered_slide = item_source(agent, 1, "slide")
    assert 'data-canvas-state="static-fallback"' not in recovered_slide.split("<style>", 1)[0]
    recovered_source = module.lecture_source(recovered_slide)
    assert recovered_source is not None
    assert "canvas_fallback" not in recovered_source
    assert "canvas_fallback_note" not in recovered_source
    model.assert_complete()


async def test_stale_plan_done_cannot_unhide_superseded_canvas_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from interax_work import StreamingEvent, StreamingWorkflow

    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "版本绑定测试",
            "layout": "title",
            "sub": "过时 plan_done 不能误亮错误版本",
            "say": "开始。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    orig_run = StreamingWorkflow.run

    async def run_with_superseded_canvas_revision(
        self: StreamingWorkflow, context: WorkflowContext
    ):
        async for event in orig_run(self, context):
            if (
                event.type == "plan_done"
                and event.plan_item_id
                and event.plan_item_id.endswith("-canvas")
            ):
                # Simulate a newer hidden preparing revision superseding the completed plan item
                # right before the stale plan_done event reaches sync_canvas_visibility.
                board = internal_renderboard(agent)
                board.apply(
                    RenderboardOperation(
                        action="update_item",
                        pageid=1,
                        item_id="canvas",
                        content='<div class="interax-preparing">重绘中</div>',
                        hidden=True,
                        plan_item_id="newer-plan-id",
                    )
                )
                yield StreamingEvent(
                    type="plan_done",
                    session_id=event.session_id,
                    status_seq=event.status_seq,
                    plan_item_id=event.plan_item_id,
                    data=event.data,
                )
                continue
            yield event

    monkeypatch.setattr(StreamingWorkflow, "run", run_with_superseded_canvas_revision)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲光合作用")):
        pass

    status = agent.read_status()
    canvas_rb = next(
        entry
        for entry in status.renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert canvas_rb.hidden is True
    assert "interax-preparing" in item_source(agent, 1, "canvas")
    model.assert_complete()


async def test_tiered_canvas_worker_budgets_timeouts_priorities_and_lane_protection(
    tmp_path: Path,
) -> None:
    import asyncio

    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "分层调度封面",
            "layout": "title",
            "sub": "验证双档预算、超时、优先级与并发保护",
            "say": "今天我们来验证分层画板调度。",
        }
    }

    def make_canvas_page(idx: int, *, interactive: bool) -> dict[str, Any]:
        return {
            "page": {
                "title": f"画板页 {idx}",
                "layout": "canvas",
                "say": f"这是第 {idx} 页的开场讲解。",
                "canvas": {
                    "brief": (
                        f"第 {idx} 页 1280x720 专属概念图与"
                        f"{'交互控件' if interactive else '静态矢量图示'}"
                    ),
                    "interactive": interactive,
                },
                "points": [
                    {"text": f"要点 {idx}-1", "say": f"第 {idx} 页第一步讲解。"},
                    {"text": f"要点 {idx}-2", "say": f"第 {idx} 页第二步讲解。"},
                ],
            }
        }

    # 1. Verify _page_records priority ordering, tiered timeouts, and prompt length budgets.
    doc = StatusDocument(session_id="tiered-budget")
    p1_items = plan_items(module._page_records(module.parse_page(cover["page"]), doc, 1))
    p2_items = plan_items(
        module._page_records(
            module.parse_page(make_canvas_page(2, interactive=False)["page"]), doc, 2
        )
    )
    p3_items = plan_items(
        module._page_records(
            module.parse_page(make_canvas_page(3, interactive=True)["page"]), doc, 3
        )
    )
    p5_items = plan_items(
        module._page_records(
            module.parse_page(make_canvas_page(5, interactive=False)["page"]), doc, 5
        )
    )
    p6_items = plan_items(
        module._page_records(
            module.parse_page(make_canvas_page(6, interactive=True)["page"]), doc, 6
        )
    )
    p7_items = plan_items(
        module._page_records(
            module.parse_page(make_canvas_page(7, interactive=False)["page"]), doc, 7
        )
    )

    slides = [p1_items[0], p2_items[0], p3_items[0], p5_items[0], p6_items[0], p7_items[0]]
    canvases = [p2_items[1], p3_items[1], p5_items[1], p6_items[1], p7_items[1]]

    # StreamingWorkflow sorts by -priority (higher value runs first):
    # every slide > early canvases (P2 > P3) > late canvases (P5 > P6 > P7).
    assert min(s["priority"] for s in slides) > max(c["priority"] for c in canvases)
    assert canvases[0]["priority"] > canvases[1]["priority"] > canvases[2]["priority"]
    assert canvases[2]["priority"] > canvases[3]["priority"] > canvases[4]["priority"]

    # Tiered timeouts: 35s standard vs 60s interactive.
    assert canvases[0]["timeout_seconds"] == 35.0
    assert canvases[1]["timeout_seconds"] == 60.0
    assert canvases[2]["timeout_seconds"] == 35.0
    assert canvases[3]["timeout_seconds"] == 60.0

    # Tiered compact prompt length guidance replaces old 40000-char instruction.
    assert "5,000-10,000" in canvases[0]["instruction"]
    assert "40000" not in canvases[0]["instruction"]
    assert "10,000-16,000" in canvases[1]["instruction"]
    assert "40000" not in canvases[1]["instruction"]

    # 2. End-to-end LectureWorkflow: verify two-tier max_tokens (8192 vs 16384) and that
    #    6 queued canvases cap concurrent heavy workers at 4 via 4-lane depends_on chains
    #    while NEVER starving slides.
    four_active = asyncio.Event()
    release_workers = asyncio.Event()
    active_workers = 0
    max_active_workers = 0
    call_counter = 0
    worker_calls_meta: list[tuple[str, int | None]] = []

    class GatedConcurrencyModel(ScriptedModel):
        def stream_response(
            self,
            system_instructions: Any,
            input: Any,
            model_settings: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            nonlocal call_counter
            call_index = call_counter
            call_counter += 1
            base_stream = super().stream_response(
                system_instructions, input, model_settings, *args, **kwargs
            )

            async def gated() -> Any:
                nonlocal active_workers, max_active_workers
                if call_index >= 1:
                    prompt_blob = json.dumps(input, ensure_ascii=False, default=str)
                    worker_calls_meta.append((prompt_blob, model_settings.max_tokens))
                    active_workers += 1
                    max_active_workers = max(max_active_workers, active_workers)
                    if active_workers >= 4:
                        four_active.set()
                    try:
                        await release_workers.wait()
                        async for event in base_stream:
                            yield event
                    finally:
                        active_workers -= 1
                    return
                async for event in base_stream:
                    yield event

            return gated()

    six_canvas_pages = [
        make_canvas_page(2, interactive=False),
        make_canvas_page(3, interactive=True),
        make_canvas_page(4, interactive=False),
        make_canvas_page(5, interactive=True),
        make_canvas_page(6, interactive=False),
        make_canvas_page(7, interactive=True),
    ]
    model = GatedConcurrencyModel(
        [
            _planned(learner, cover, *six_canvas_pages),
            *([assistant_message(VALID_CANVAS_FRAGMENT)] for _ in range(6)),
        ]
    )
    agent = lecture_agent(tmp_path, model=model, max_concurrency=8)

    async def run_lecture() -> None:
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "我高二，直接讲分层调度与并发保护")
        ):
            pass

    runner = asyncio.create_task(run_lecture())
    try:
        await asyncio.wait_for(four_active.wait(), timeout=10)
        # Allow event loop ticks so all ready slides finish while 4 heavy canvases remain paused.
        for _ in range(40):
            mid = agent.read_status()
            done_slides = [
                item for item in mid.plan_items if item.kind == "slide" and item.status == "done"
            ]
            if len(done_slides) == 7:
                break
            await asyncio.sleep(0.05)
        mid = agent.read_status()
        done_slides = [
            item for item in mid.plan_items if item.kind == "slide" and item.status == "done"
        ]
        assert len(done_slides) == 7, (
            "all 7 slides must finish without starvation while 4 canvases are busy; "
            f"got {len(done_slides)}"
        )
        assert max_active_workers <= 4, f"heavy canvas concurrency exceeded 4: {max_active_workers}"
    finally:
        release_workers.set()
    await asyncio.wait_for(runner, timeout=20)

    final_status = agent.read_status()
    assert final_status.run_state == "completed", final_status.run_error
    assert max_active_workers == 4

    # Verify each worker call received its exact tiered max_tokens budget.
    assert len(worker_calls_meta) == 6
    standard_tokens = [tokens for blob, tokens in worker_calls_meta if "静态矢量图示" in blob]
    interactive_tokens = [tokens for blob, tokens in worker_calls_meta if "交互控件" in blob]
    assert standard_tokens == [8192, 8192, 8192]
    assert interactive_tokens == [16384, 16384, 16384]

    # Verify plan_items persisted tiered timeouts, priorities, and 4-lane depends_on chaining.
    plan_by_id = {item.id: item for item in final_status.plan_items}
    assert plan_by_id["p2-canvas"].timeout_seconds == 35.0
    assert plan_by_id["p3-canvas"].timeout_seconds == 60.0
    assert (
        plan_by_id["p2"].priority
        > plan_by_id["p2-canvas"].priority
        > plan_by_id["p5-canvas"].priority
    )
    assert plan_by_id["p2-canvas"].depends_on == ()
    assert plan_by_id["p3-canvas"].depends_on == ()
    assert plan_by_id["p4-canvas"].depends_on == ()
    assert plan_by_id["p5-canvas"].depends_on == ()
    assert plan_by_id["p6-canvas"].depends_on == ("p2-canvas",)
    assert plan_by_id["p7-canvas"].depends_on == ("p3-canvas",)
    model.assert_complete()


async def test_canvas_sketch_parsing_repair_rendering_step_binding_and_theme_inheritance(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    css = current_slide_css()
    compact_art = {
        "name": "贝叶斯暖纸实验室",
        "mode": "light",
        "bg": "#f6f1e7",
        "accent": "#b5331d",
        "palette": ["#1d5d7a", "#2f6f4e"],
        "typography": "serif",
        "motif": "温润宣纸与细坐标",
        "mood": "清晰克制的数学手账感",
    }

    # 1. Regions sketch (Bayes 100 -> 30 -> 9 nested sample space) with points & art direction.
    bayes_page: dict[str, Any] = {
        "title": "贝叶斯条件概率：样本空间从 100 缩到 30",
        "layout": "canvas",
        "sub": "新证据把关注范围从全体人群缩小到阳性子集",
        "say": "先别急着背公式，我们先看人群是怎么一步步缩小的。",
        "art_direction": compact_art,
        "canvas": {
            "brief": "整页可视化贝叶斯 100 人方阵缩小到 30 位阳性再聚焦 9 位真阳性的面积比例图",
            "interactive": False,
            "sketch": {
                "kind": "regions",
                "items": [
                    {
                        "label": "全部样本空间",
                        "value": "100 人",
                        "sub": "初始全体受检者",
                        "step": 1,
                        "tone": "series-2",
                    },
                    {
                        "label": "检测阳性子集",
                        "value": "30 人",
                        "sub": "得到新证据后的新分母",
                        "step": 2,
                        "tone": "series-3",
                    },
                    {
                        "label": "真正患病命中",
                        "value": "9 人 (30%)",
                        "sub": "$P(病|阳) = 9/30$",
                        "step": 3,
                        "tone": "accent",
                    },
                ],
                "caption": "条件概率本质上是把分母从 100 缩小到 30",
            },
        },
        "points": [
            {"text": "先看全体 100 人样本空间", "say": "一开始我们面对一百位受检者。"},
            {"text": "阳性证据把范围缩到 30 人", "say": "得知检测阳性后，只需在这三十人里看。"},
            {
                "text": "其中 9 人真患病，占比 30%",
                "say": "三十人里有九人真患病，所以后验概率是百分之三十。",
            },
        ],
    }
    bayes_spec = module.parse_page(bayes_page)
    assert bayes_spec.canvas is not None and bayes_spec.canvas.sketch is not None
    assert bayes_spec.canvas.sketch.kind == "regions"
    bayes_html = module.render_slide(bayes_spec, number=2, style=css, runtime="")
    bayes_markup = bayes_html.split('<script type="application/json"', 1)[0]
    assert 'data-theme="custom"' in bayes_markup
    assert "has-sketch" in bayes_markup
    assert 'class="canvas-first-frame"' in bayes_markup
    assert 'data-sketch-kind="regions"' in bayes_markup
    assert "100 人" in bayes_markup and "30 人" in bayes_markup and "9 人 (30%)" in bayes_markup
    assert 'data-step="1"' in bayes_markup
    assert 'data-step="2"' in bayes_markup
    assert 'data-step="3"' in bayes_markup
    assert "--bg:#f6f1e7" in bayes_html
    assert "var(--accent)" in bayes_markup and "var(--series-2)" in bayes_markup
    assert "条件概率本质上是把分母从 100 缩小到 30" in bayes_markup
    assert 'class="slot' not in bayes_markup

    # 2. Nodes sketch (Ohm's law circuit loop) with directed links and dark theme.
    ohm_page: dict[str, Any] = {
        "title": "欧姆定律闭合回路节点图",
        "layout": "canvas",
        "say": "电流沿着闭合回路流过每个元件。",
        "theme": "studio",
        "canvas": {
            "brief": (
                "深色科技电路回路图，展示 12V 电源、开关、6 欧电阻与 2 安电流表的能量与电流关系"
            ),
            "interactive": False,
            "sketch": {
                "kind": "nodes",
                "items": [
                    {
                        "label": "直流电源",
                        "value": "12 V",
                        "sub": "提供电势差",
                        "step": 1,
                        "tone": "accent",
                    },
                    {
                        "label": "控制开关",
                        "value": "闭合",
                        "sub": "导通回路",
                        "step": 1,
                        "tone": "series-2",
                    },
                    {
                        "label": "定值电阻",
                        "value": "6 Ω",
                        "sub": "阻碍电流",
                        "step": 2,
                        "tone": "series-3",
                    },
                    {
                        "label": "电流表",
                        "value": "2 A",
                        "sub": "I = U / R",
                        "step": 3,
                        "tone": "series-4",
                    },
                ],
                "links": [
                    {"from": 0, "to": 1, "label": "输出电压"},
                    {"from": 1, "to": 2, "label": "流经电阻"},
                    {"from": 2, "to": 3, "label": "测得电流"},
                    {"from": 3, "to": 0, "label": "回流负极"},
                ],
                "caption": "电压 12V 除以电阻 6Ω 得到稳定电流 2A",
            },
        },
        "points": [
            {"text": "12V 电源经闭合开关供能", "say": "电源在回路两端建立十二伏电压。"},
            {"text": "6Ω 电阻决定电流阻碍大小", "say": "电阻越大，同等电压下电流越小。"},
            {"text": "电流表读数为 2A", "say": "用十二伏除以六欧，得到两安电流。"},
        ],
    }
    ohm_spec = module.parse_page(ohm_page)
    ohm_html = module.render_slide(ohm_spec, number=2, style=css, runtime="")
    ohm_markup = ohm_html.split('<script type="application/json"', 1)[0]
    assert 'data-theme="studio"' in ohm_markup
    assert 'data-sketch-kind="nodes"' in ohm_markup
    assert 'id="sketch-arrow"' in ohm_markup
    assert "直流电源" in ohm_markup and "12 V" in ohm_markup and "6 Ω" in ohm_markup
    assert "输出电压" in ohm_markup and "回流负极" in ohm_markup

    # 3. Bars sketch (prior -> posterior comparison) in solo say-only mode (no points -> step 0).
    bars_page: dict[str, Any] = {
        "title": "先验与后验概率对照",
        "layout": "canvas",
        "say": "加入新观测后，后验概率从百分之十跃升至百分之五十三。",
        "theme": "storybook",
        "canvas": {
            "brief": "明快绘本风格的概率标尺对照图，对比先验、似然与后验比例变化",
            "interactive": False,
            "sketch": {
                "kind": "bars",
                "items": [
                    {"label": "先验概率", "value": "10%", "sub": "检测前估计", "tone": "series-2"},
                    {"label": "检测灵敏度", "value": "90%", "sub": "真阳性率", "tone": "series-3"},
                    {"label": "后验概率", "value": "53%", "sub": "更新后信念", "tone": "accent"},
                ],
                "caption": "单次高灵敏度检测显著拉升后验概率",
            },
        },
    }
    bars_spec = module.parse_page(bars_page)
    bars_html = module.render_slide(bars_spec, number=3, style=css, runtime="")
    bars_markup = bars_html.split('<script type="application/json"', 1)[0]
    assert "canvas-first-frame is-solo" in bars_markup
    assert 'data-sketch-kind="bars"' in bars_markup
    assert "先验概率" in bars_markup and "53%" in bars_markup
    assert "canvas-sketch-summary" in bars_markup
    # Solo mode has only step 0 narration, so all sketch bars bind to step 0 (immediately visible).
    assert 'data-step="1"' not in bars_markup

    # 4. Graceful repair: top-level sketch folds into canvas; bad sketch drops cleanly.
    folded = module.usable_page(
        {
            "title": "顶层草图自动归位",
            "layout": "canvas",
            "say": "测试顶层 sketch 兼容修复。",
            "canvas": {"brief": "展示两阶段对照示意图与步进高亮说明"},
            "sketch": {
                "kind": "nodes",
                "items": [
                    {"label": "输入", "value": 10},
                    {"label": "输出", "value": 20},
                ],
                "links": [
                    {"from": "输入", "to": "输出", "label": "翻倍"},
                    {"from": 0, "to": 0, "label": "非法自环会被滤掉"},
                    {"from": 0, "to": 99, "label": "越界边会被滤掉"},
                ],
            },
        }
    )
    assert folded is not None and folded.canvas is not None and folded.canvas.sketch is not None
    assert len(folded.canvas.sketch.links) == 1
    assert folded.canvas.sketch.links[0].source == 0
    assert folded.canvas.sketch.links[0].target == 1

    bad_sketch_dropped = module.usable_page(
        {
            "title": "坏草图不拖垮画板页",
            "layout": "canvas",
            "say": "即使草图不合法，画板页本身也必须保留。",
            "canvas": {
                "brief": "展示能量守恒过程的完整动态画板示意图",
                "sketch": {"kind": "unknown_kind", "items": [{"label": "只有一个"}]},
            },
            "points": [{"text": "总能量保持不变", "say": "能量只会转化不会凭空消失。"}],
        }
    )
    assert bad_sketch_dropped is not None and bad_sketch_dropped.layout == "canvas"
    assert bad_sketch_dropped.canvas is not None and bad_sketch_dropped.canvas.sketch is None

    # 5. End-to-end workflow: sketch renders on z=0 immediately and worker sees anchor summary;
    #    on canvas silent fallback, the z=0 sketch slide remains a rich visual teaching page.
    cover = {
        "page": {
            "title": "贝叶斯思维入门",
            "layout": "title",
            "sub": "用面积直觉看懂条件概率",
            "say": "今天我们用直观的面积图来理解贝叶斯定理。",
        }
    }
    learner = {
        "learner": {
            "audience": "高中生",
            "known": "懂基础分数与百分比",
            "style": "framework",
            "art_direction": compact_art,
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": bayes_page}),
            [assistant_message(DEFECTIVE_EXTERNAL_URL)],
            [assistant_message(DEFECTIVE_BLANK)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我高二，直接讲贝叶斯条件概率")
    ):
        pass
    assert agent.read_status().run_state == "completed"
    worker_prompt = json.dumps(model.calls[1].input, ensure_ascii=False, default=str)
    assert "First-frame visual anchor (regions)" in worker_prompt
    assert "全部样本空间 (100 人)" in worker_prompt
    z0_slide = item_source(agent, 1, "slide")
    assert 'data-sketch-kind="regions"' in z0_slide
    assert 'data-canvas-state="static-fallback"' in z0_slide.split("<style>", 1)[0]
    model.assert_complete()


async def test_canvas_noop_empty_patch_restores_visibility_after_same_topic_redraw(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "同内容空补丁恢复测试",
            "layout": "title",
            "sub": "空补丁重绘不应让画板永久隐藏",
            "say": "开始。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            _planned({"page": CANVAS_WITH_POINTS}),
            [assistant_message('{"edits": []}')],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，讲光合作用")):
        pass
    first_canvas = next(
        entry
        for entry in agent.read_status().renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert first_canvas.hidden is False
    rev_before = first_canvas.active_revision

    # Redraw the same page; worker returns {"edits": []} so bytes are identical.
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "修改光合作用全景机制这一页的画板")
    ):
        pass
    after_canvas = next(
        entry
        for entry in agent.read_status().renderboard.items
        if entry.pageid == 1 and entry.item_id == "canvas" and not entry.deleted
    )
    assert after_canvas.active_revision == rev_before
    assert after_canvas.hidden is False
    model.assert_complete()


async def test_canvas_four_lane_concurrency_never_exceeds_limit_after_early_completion(
    tmp_path: Path,
) -> None:
    import asyncio

    from interax_work.plans import _PlanItem

    module = lecture_module()

    # 1. Static lane assignment: when lane 1 (c2) finishes early, c5 MUST still chain onto c2
    #    so c6 reconstructs lane 1 as occupied and chains onto a pending lane instead of launching
    #    a 5th concurrent canvas.
    def _mk_canvas_item(
        item_id: str,
        *,
        status: Literal["pending", "processing", "done", "superseded"],
        depends_on: tuple[str, ...] = (),
    ) -> _PlanItem:
        return _PlanItem(
            id=item_id,
            title=item_id,
            abstract=item_id,
            instruction="canvas",
            kind=module.CANVAS_KIND,
            acceptance=("ok",),
            status=status,
            request_id="req-1",
            depends_on=depends_on,
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item", pageid=0, item_id="canvas", content="<p>x</p>"
            ),
        )

    c1 = _mk_canvas_item("c1", status="processing")
    c2 = _mk_canvas_item("c2", status="done")
    c3 = _mk_canvas_item("c3", status="processing")
    c4 = _mk_canvas_item("c4", status="processing")
    doc5 = StatusDocument(
        session_id="lanes", active_request_id="req-1", plan_items=(c1, c2, c3, c4)
    )
    dep5 = module._canvas_lane_dependency(doc5, exclude_id="c5")
    assert dep5 == "c2"

    c5 = _mk_canvas_item("c5", status="processing", depends_on=(dep5,))
    doc6 = StatusDocument(
        session_id="lanes", active_request_id="req-1", plan_items=(c1, c2, c3, c4, c5)
    )
    dep6 = module._canvas_lane_dependency(doc6, exclude_id="c6")
    # Every lane now has 1 processing item, so c6 MUST depend on an active item (never None or c2).
    assert dep6 in {"c1", "c3", "c4", "c5"}

    # 2. Live 6-canvas workflow concurrency stress test: even when canvas 2 completes early,
    #    at most 4 canvas workers ever execute concurrently.
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "并发压测封面",
            "layout": "title",
            "sub": "验证 4 通道上限不被击穿",
            "say": "开始。",
        }
    }

    def canvas_page(idx: int) -> dict[str, Any]:
        return {
            "page": {
                "title": f"压测页 {idx}",
                "layout": "canvas",
                "say": f"第 {idx} 页。",
                "canvas": {"brief": f"第 {idx} 页独立概念矢量图与步进说明", "interactive": False},
                "points": [{"text": f"点 {idx}", "say": f"讲第 {idx} 页。"}],
            }
        }

    in_flight = 0
    max_in_flight = 0
    started_count = 0
    fast_done = asyncio.Event()
    release_slow = asyncio.Event()

    async def slow_canvas_response(call: Any) -> list[Any]:
        nonlocal in_flight, max_in_flight, started_count
        in_flight += 1
        started_count += 1
        my_order = started_count
        max_in_flight = max(max_in_flight, in_flight)
        try:
            if my_order == 2:
                fast_done.set()
                return [assistant_message(VALID_CANVAS_FRAGMENT)]
            await fast_done.wait()
            await asyncio.sleep(0.04)
            release_slow.set()
            await release_slow.wait()
            return [assistant_message(VALID_CANVAS_FRAGMENT)]
        finally:
            in_flight -= 1

    from interax_work.testing import ModelStep

    pages = [canvas_page(i) for i in range(1, 7)]
    model = ScriptedModel(
        [
            _planned(learner, cover, *pages),
            *(ModelStep.respond(slow_canvas_response) for _ in range(6)),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    agent.max_concurrency = 8
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，讲六页自由画板")):
        pass
    assert max_in_flight <= module.HEAVY_VISUAL_LANES
    assert max_in_flight >= 2
    model.assert_complete()


def test_canvas_interactive_flag_is_pinned_per_item_across_same_page_revision(
    tmp_path: Path,
) -> None:
    from interax_work.plans import _PlanItem

    module = lecture_module()
    agent = lecture_agent(tmp_path)
    executor = module.LectureExecutor(WorkflowContext(agent, "test"))

    static_slide_spec = {
        "title": "同页修订测试",
        "layout": "canvas",
        "say": "静态初版。",
        "canvas": {"brief": "初版静态几何示意图", "interactive": False},
    }
    interactive_slide_spec = {
        "title": "同页修订测试",
        "layout": "canvas",
        "say": "交互修订版。",
        "canvas": {"brief": "修订版可拖动参数交互画板", "interactive": True},
    }
    p1_slide = _PlanItem(
        id="p1",
        title="同页修订测试",
        abstract="初版",
        instruction=json.dumps(static_slide_spec, ensure_ascii=False),
        kind=module.SLIDE_KIND,
        acceptance=("ok",),
        pageid=0,
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="slide", content="<p>1</p>"
        ),
    )
    p1_canvas = _PlanItem(
        id="p1-canvas",
        title="同页修订测试 · 画板",
        abstract="初版画板",
        instruction="Interaction: craft bespoke non-template visual storytelling",
        kind=module.CANVAS_KIND,
        acceptance=("ok",),
        pageid=0,
        timeout_seconds=module.CANVAS_STANDARD_TIMEOUT_SECONDS,
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="canvas", content="<p>c1</p>"
        ),
    )
    p2_slide = _PlanItem(
        id="p2",
        title="同页修订测试",
        abstract="交互版",
        instruction=json.dumps(interactive_slide_spec, ensure_ascii=False),
        kind=module.SLIDE_KIND,
        acceptance=("ok",),
        pageid=0,
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="update_item", pageid=0, item_id="slide", content="<p>2</p>"
        ),
    )
    p2_canvas = _PlanItem(
        id="p2-canvas",
        title="同页修订测试 · 画板",
        abstract="交互版画板",
        instruction="Interaction: light offline interaction is requested",
        kind=module.CANVAS_KIND,
        acceptance=("ok",),
        pageid=0,
        timeout_seconds=module.CANVAS_INTERACTIVE_TIMEOUT_SECONDS,
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="update_item", pageid=0, item_id="canvas", content="<p>c2</p>"
        ),
    )
    status = StatusDocument(
        session_id="same-page-rev",
        plan_items=(p1_slide, p1_canvas, p2_slide, p2_canvas),
    )
    # p1-canvas MUST stay static even though p2 (on the same pageid=0) is interactive.
    assert executor._canvas_is_interactive(p1_canvas, status=status) is False
    assert executor._canvas_is_interactive(p2_canvas, status=status) is True


def test_bars_sketch_zero_negative_missing_values_and_regions_composited_contrast() -> None:
    from interax_live_lecture import themes as lecture_themes

    module = lecture_module()
    css = current_slide_css()

    # 1. Zero value renders strictly width="0.0" (never 50% / half bar).
    zero_spec = module.parse_page(
        {
            "title": "零值对照",
            "layout": "canvas",
            "say": "对比零值与满值。",
            "canvas": {
                "brief": "对比基线零值与实验组结果的数值柱状图",
                "sketch": {
                    "kind": "bars",
                    "items": [
                        {"label": "对照组", "value": "0%", "tone": "series-2"},
                        {"label": "实验组", "value": "100%", "tone": "accent"},
                    ],
                },
            },
        }
    )
    zero_markup = module.render_slide(zero_spec, number=1, style=css, runtime="").split(
        '<script type="application/json"', 1
    )[0]
    zero_bar_match = re.search(
        r'<rect class="sketch-shape" data-bar-sign="zero"[^>]*\swidth="([^"]+)"',
        zero_markup,
    )
    assert zero_bar_match is not None and float(zero_bar_match.group(1)) == 0.0

    # 2. Negative values render bidirectional bars around a zero baseline without abs() folding.
    signed_spec = module.parse_page(
        {
            "title": "正负收益率对照",
            "layout": "canvas",
            "say": "亏损在零轴左侧，盈利在零轴右侧。",
            "canvas": {
                "brief": "展示亏损、持平与盈利的双向有符号柱状图",
                "sketch": {
                    "kind": "bars",
                    "items": [
                        {"label": "熊市回撤", "value": "-20%", "tone": "err"},
                        {"label": "持平基线", "value": "0%", "tone": "series-2"},
                        {"label": "牛市收益", "value": "+40%", "tone": "ok"},
                    ],
                },
            },
        }
    )
    signed_markup = module.render_slide(signed_spec, number=2, style=css, runtime="").split(
        '<script type="application/json"', 1
    )[0]
    axis_match = re.search(r'<line x1="([^"]+)"[^>]*data-zero-axis="true"', signed_markup)
    assert axis_match is not None
    zero_axis_x = float(axis_match.group(1))
    neg_match = re.search(
        r'<rect class="sketch-shape" data-bar-sign="negative" x="([^"]+)"[^>]*\swidth="([^"]+)"',
        signed_markup,
    )
    pos_match = re.search(
        r'<rect class="sketch-shape" data-bar-sign="positive" x="([^"]+)"[^>]*\swidth="([^"]+)"',
        signed_markup,
    )
    assert neg_match is not None and pos_match is not None
    neg_x, neg_w = float(neg_match.group(1)), float(neg_match.group(2))
    pos_x, pos_w = float(pos_match.group(1)), float(pos_match.group(2))
    assert neg_x + neg_w == pytest.approx(zero_axis_x, abs=0.2)
    assert pos_x == pytest.approx(zero_axis_x, abs=0.2)
    assert pos_w > neg_w > 0.0

    # 3. Missing values across all items use ordered capsules and NEVER fabricate percentages.
    missing_spec = module.parse_page(
        {
            "title": "无数值顺序对照",
            "layout": "canvas",
            "say": "按步骤比较三个阶段。",
            "canvas": {
                "brief": "按阶段对比概念层次，无具体数值",
                "sketch": {
                    "kind": "bars",
                    "items": [
                        {"label": "概念引入", "sub": "直觉建立"},
                        {"label": "公式推导", "sub": "核心关系"},
                        {"label": "实战应用", "sub": "迁移验证"},
                    ],
                },
            },
        }
    )
    missing_markup = module.render_slide(missing_spec, number=3, style=css, runtime="").split(
        '<script type="application/json"', 1
    )[0]
    assert "sketch-bar-capsule" in missing_markup
    for fabricated in ("88%", "72%", "56%", "50%"):
        assert fabricated not in missing_markup

    # 4. Composited WCAG contrast >= 4.5:1 for regions inner tinted fills across all themes.
    def _mix(bg_hex: str, tint_hex: str, alpha: float) -> str:
        r1, g1, b1 = int(bg_hex[1:3], 16), int(bg_hex[3:5], 16), int(bg_hex[5:7], 16)
        r2, g2, b2 = int(tint_hex[1:3], 16), int(tint_hex[3:5], 16), int(tint_hex[5:7], 16)
        return (
            f"#{round(r1 * (1 - alpha) + r2 * alpha):02x}"
            f"{round(g1 * (1 - alpha) + g2 * alpha):02x}"
            f"{round(b1 * (1 - alpha) + b2 * alpha):02x}"
        )

    def _resolve_hex(expr: str, sv: dict[str, str], backdrop: str | None = None) -> str:
        cleaned = expr.strip()
        if cleaned.startswith("var(") and cleaned.endswith(")"):
            cleaned = sv[cleaned[4:-1].strip()]
        if cleaned.startswith("#"):
            return cleaned
        rgba = re.match(
            r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$",
            cleaned,
        )
        assert rgba is not None, f"unexpected color format: {cleaned!r}"
        solid = f"#{int(rgba.group(1)):02x}{int(rgba.group(2)):02x}{int(rgba.group(3)):02x}"
        if rgba.group(4) is not None and backdrop is not None:
            return _mix(backdrop, solid, float(rgba.group(4)))
        return solid

    regions_page: dict[str, Any] = {
        "title": "嵌套区域对比度校验",
        "layout": "canvas",
        "say": "检查三层嵌套区域文字在着色底上的对比度。",
        "canvas": {
            "brief": "三层嵌套区域图解展示逐层缩小范围",
            "sketch": {
                "kind": "regions",
                "items": [
                    {"label": "全集", "value": "100%", "sub": "外层说明", "tone": "series-1"},
                    {"label": "子集", "value": "40%", "sub": "中层说明", "tone": "series-2"},
                    {"label": "核心", "value": "12%", "sub": "内层17px小字", "tone": "accent"},
                ],
            },
        },
        "points": [{"text": "逐层聚焦", "say": "逐层缩小观察范围。"}],
    }
    compact_light = lecture_themes.parse_art_direction(
        {
            "name": "浅色高对比",
            "bg": "#f7f5f0",
            "accent": "#2557b8",
            "palette": ["#2557b8", "#0f766e"],
        }
    )
    assert compact_light is not None
    visuals = [
        *(lecture_themes.get_theme(name) for name in ALL_THEMES),
        lecture_themes.compile_art_direction(compact_light),
    ]
    for visual in visuals:
        spec = module.parse_page(regions_page)
        rendered = module.render_slide(
            spec,
            number=1,
            style=css,
            runtime="",
            theme=visual.name if visual.art_direction is None else None,
            art_direction=visual.art_direction,
        ).split('<script type="application/json"', 1)[0]
        groups = re.findall(
            r'<g class="sketch-item sketch-region"[^>]*>.*?</g>', rendered, re.DOTALL
        )
        assert len(groups) == 3
        bg_hex = _resolve_hex(visual.slide_vars["--bg"], visual.slide_vars)
        card_hex = _resolve_hex(visual.slide_vars["--card"], visual.slide_vars, backdrop=bg_hex)
        for group in groups:
            rect_match = re.search(
                r'<rect class="sketch-shape"[^>]*fill="([^"]+)" fill-opacity="([^"]+)"',
                group,
            )
            assert rect_match is not None
            tint_hex = _resolve_hex(rect_match.group(1), visual.slide_vars, backdrop=card_hex)
            alpha = float(rect_match.group(2))
            for text_match in re.finditer(
                r'<text class="sketch-(?:label|value|sub)"([^>]*)style="fill:([^"]+)"',
                group,
            ):
                attrs_before, fill_expr = text_match.group(1), text_match.group(2)
                pill_match = re.search(r'data-pill-alpha="([^"]+)"', attrs_before)
                effective_alpha = float(pill_match.group(1)) if pill_match else alpha
                effective_bg = _mix(card_hex, tint_hex, effective_alpha)
                fg_hex = _resolve_hex(fill_expr, visual.slide_vars, backdrop=effective_bg)
                ratio = lecture_themes.contrast_ratio(fg_hex, effective_bg)
                assert ratio >= 4.5, (
                    f"{visual.name} fg={fg_hex} on composited={effective_bg} "
                    f"(alpha={effective_alpha}) contrast={ratio:.2f}"
                )


def test_bars_sketch_unicode_minus_leading_dot_and_double_layer_capsule_contrast() -> None:
    from interax_live_lecture import themes as lecture_themes

    module = lecture_module()
    css = current_slide_css()

    # 1. Unicode minus (− / –) and omitted leading-zero decimals (-.5 / +.5) parse as signed bars.
    unicode_signed_spec = module.parse_page(
        {
            "title": "Unicode负号与小数",
            "layout": "canvas",
            "say": "支持排版负号和省略前导零的小数。",
            "canvas": {
                "brief": "展示 Unicode 负号与无前导零小数的双向柱状图",
                "sketch": {
                    "kind": "bars",
                    "items": [
                        {"label": "排版负号", "value": "−20%", "tone": "err"},
                        {"label": "省略零负小数", "value": "-.5", "tone": "warn"},
                        {"label": "省略零正小数", "value": "+.5", "tone": "ok"},
                    ],
                },
            },
        }
    )
    markup = module.render_slide(unicode_signed_spec, number=1, style=css, runtime="").split(
        '<script type="application/json"', 1
    )[0]
    assert "sketch-bar-capsule" not in markup
    axis_match = re.search(r'<line x1="([^"]+)"[^>]*data-zero-axis="true"', markup)
    assert axis_match is not None
    zero_axis_x = float(axis_match.group(1))
    neg_bars = re.findall(
        r'<rect class="sketch-shape" data-bar-sign="negative" x="([^"]+)"[^>]*\swidth="([^"]+)"',
        markup,
    )
    pos_bars = re.findall(
        r'<rect class="sketch-shape" data-bar-sign="positive" x="([^"]+)"[^>]*\swidth="([^"]+)"',
        markup,
    )
    assert len(neg_bars) == 2
    assert len(pos_bars) == 1
    for neg_x_s, neg_w_s in neg_bars:
        neg_x, neg_w = float(neg_x_s), float(neg_w_s)
        assert neg_w > 0.0
        assert neg_x + neg_w == pytest.approx(zero_axis_x, abs=0.2)
    pos_x, pos_w = float(pos_bars[0][0]), float(pos_bars[0][1])
    assert pos_x == pytest.approx(zero_axis_x, abs=0.2)
    assert pos_w > 0.0

    # 2. No-value bars capsule circled index badges must satisfy >= 4.5:1 contrast over the TRUE
    #    two-layer composited backdrop (card + 10% capsule tint + 18% circle tint), including
    #    chalkboard and every built-in/custom theme.
    def _mix(bg_hex: str, tint_hex: str, alpha: float) -> str:
        r1, g1, b1 = int(bg_hex[1:3], 16), int(bg_hex[3:5], 16), int(bg_hex[5:7], 16)
        r2, g2, b2 = int(tint_hex[1:3], 16), int(tint_hex[3:5], 16), int(tint_hex[5:7], 16)
        return (
            f"#{round(r1 * (1 - alpha) + r2 * alpha):02x}"
            f"{round(g1 * (1 - alpha) + g2 * alpha):02x}"
            f"{round(b1 * (1 - alpha) + b2 * alpha):02x}"
        )

    def _resolve_hex(expr: str, sv: dict[str, str], backdrop: str | None = None) -> str:
        cleaned = expr.strip()
        if cleaned.startswith("var(") and cleaned.endswith(")"):
            cleaned = sv[cleaned[4:-1].strip()]
        if cleaned.startswith("#"):
            return cleaned
        rgba = re.match(
            r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$",
            cleaned,
        )
        assert rgba is not None, f"unexpected color format: {cleaned!r}"
        solid = f"#{int(rgba.group(1)):02x}{int(rgba.group(2)):02x}{int(rgba.group(3)):02x}"
        if rgba.group(4) is not None and backdrop is not None:
            return _mix(backdrop, solid, float(rgba.group(4)))
        return solid

    capsule_page: dict[str, Any] = {
        "title": "胶囊双层合成对比度",
        "layout": "canvas",
        "say": "验证黑板及全主题胶囊圆徽章序号的双层叠加对比度。",
        "canvas": {
            "brief": "展示四步定性层次对比胶囊",
            "sketch": {
                "kind": "bars",
                "items": [
                    {"label": "阶段一", "sub": "基线", "tone": "accent"},
                    {"label": "阶段二", "sub": "演化", "tone": "series-1"},
                    {"label": "阶段三", "sub": "拐点", "tone": "series-2"},
                    {"label": "阶段四", "sub": "结论", "tone": "ok"},
                ],
            },
        },
        "points": [{"text": "四阶段对比", "say": "依次对比四个阶段。"}],
    }
    visuals = [lecture_themes.get_theme(name) for name in ALL_THEMES]
    assert any(v.name == "chalkboard" for v in visuals)
    for visual in visuals:
        spec = module.parse_page(capsule_page)
        rendered = module.render_slide(
            spec,
            number=1,
            style=css,
            runtime="",
            theme=visual.name,
        ).split('<script type="application/json"', 1)[0]
        capsules = re.findall(
            r'<g class="sketch-item sketch-bar sketch-bar-capsule"[^>]*>.*?</g>',
            rendered,
            re.DOTALL,
        )
        assert len(capsules) == 4
        bg_hex = _resolve_hex(visual.slide_vars["--bg"], visual.slide_vars)
        card_hex = _resolve_hex(visual.slide_vars["--card"], visual.slide_vars, backdrop=bg_hex)
        for group in capsules:
            outer_match = re.search(
                r'<rect class="sketch-shape"[^>]*fill="([^"]+)" fill-opacity="([^"]+)"',
                group,
            )
            circle_match = re.search(
                r'<circle[^>]*fill="([^"]+)" fill-opacity="([^"]+)"',
                group,
            )
            badge_text_match = re.search(
                r'<text class="sketch-value"[^>]*style="fill:([^"]+)"[^>]*>\d+</text>',
                group,
            )
            assert (
                outer_match is not None
                and circle_match is not None
                and badge_text_match is not None
            )
            outer_tint = _resolve_hex(outer_match.group(1), visual.slide_vars, backdrop=card_hex)
            layer1 = _mix(card_hex, outer_tint, float(outer_match.group(2)))
            circle_tint = _resolve_hex(circle_match.group(1), visual.slide_vars, backdrop=layer1)
            layer2 = _mix(layer1, circle_tint, float(circle_match.group(2)))
            fg_hex = _resolve_hex(badge_text_match.group(1), visual.slide_vars, backdrop=layer2)
            ratio = lecture_themes.contrast_ratio(fg_hex, layer2)
            assert ratio >= 4.5, (
                f"{visual.name} capsule badge fg={fg_hex} on double-composited={layer2} "
                f"contrast={ratio:.2f} (< 4.5)"
            )


async def test_stale_fallback_sync_cannot_stamp_slide_after_concurrent_canvas_commit(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "画板底页原子竞态测试",
            "layout": "title",
            "sub": "并发提交新画板后旧回退不得污染底页",
            "say": "开始测试。",
        }
    }
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(DEFECTIVE_EXTERNAL_URL)],
            [assistant_message(DEFECTIVE_BLANK)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    board = agent._ensure_renderboard()  # pyright: ignore[reportPrivateUsage]
    orig_apply = board.apply
    injected_concurrent_canvas = False

    def racing_apply(operation: RenderboardOperation, **kwargs: Any) -> str:
        nonlocal injected_concurrent_canvas
        if (
            not injected_concurrent_canvas
            and operation.action == "update_item"
            and operation.pageid == 1
            and operation.item_id == module.SLIDE_ITEM
            and 'data-canvas-state="static-fallback"' in (operation.content or "")
        ):
            injected_concurrent_canvas = True
            # Simulate a concurrent visible canvas revision landing right before the stale
            # fallback marker acquires renderboard.lock.
            orig_apply(
                RenderboardOperation(
                    action="update_item",
                    pageid=1,
                    item_id=module.CANVAS_ITEM,
                    content=VALID_CANVAS_FRAGMENT,
                    hidden=False,
                )
            )
        return orig_apply(operation, **kwargs)

    board.apply = racing_apply  # type: ignore[method-assign]
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我高二，直接讲画板原子性")):
        pass

    assert injected_concurrent_canvas is True
    final_items = {
        (entry.pageid, entry.item_id): entry for entry in agent.read_status().renderboard.items
    }
    canvas_item = final_items[(1, module.CANVAS_ITEM)]
    assert canvas_item.active_revision == 2
    assert canvas_item.hidden is False
    slide_html = item_source(agent, 1, module.SLIDE_ITEM)
    assert 'data-canvas-state="static-fallback"' not in slide_html.split("<style>", 1)[0]
    assert "canvas_fallback" not in slide_html
    model.assert_complete()


async def test_canvas_four_lane_cap_enforced_across_overlapping_requests(
    tmp_path: Path,
) -> None:
    import asyncio

    from interax_work.plans import _PlanItem
    from interax_work.testing import ModelStep

    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }

    def canvas_page(index: int) -> dict[str, Any]:
        return {
            "page": {
                "title": f"跨请求画板第 {index} 页",
                "layout": "canvas",
                "say": f"这是跨请求第 {index} 页的讲解。",
                "canvas": {
                    "brief": f"第 {index} 页几何结构示意图，清晰呈现关系",
                    "interactive": False,
                },
                "points": [{"text": f"要点 {index}", "say": f"展开第 {index} 页。"}],
            }
        }

    in_flight = 0
    max_in_flight = 0
    four_started = asyncio.Event()
    release_wave = asyncio.Event()

    async def gated_canvas_response(call: Any) -> list[Any]:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= 4:
            four_started.set()
        try:
            await asyncio.wait_for(four_started.wait(), timeout=2.0)
            await asyncio.sleep(0.03)
            release_wave.set()
            await release_wave.wait()
            return [assistant_message(VALID_CANVAS_FRAGMENT)]
        finally:
            in_flight -= 1

    req2_pages = [canvas_page(i) for i in range(5, 9)]
    model = ScriptedModel(
        [
            _planned(learner, *req2_pages),
            *(ModelStep.respond(gated_canvas_response) for _ in range(8)),
        ]
    )
    agent = lecture_agent(tmp_path, model=model, max_concurrency=8)

    # Pre-seed Request 1 with 4 pending canvases on pages 1..4 so Request 2 overlaps with them.
    board = agent._ensure_renderboard()  # pyright: ignore[reportPrivateUsage]
    req1_canvases: list[_PlanItem] = []
    for idx in range(1, 5):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=idx,
                item_id=module.SLIDE_ITEM,
                page_title=f"请求一页面 {idx}",
                content=f'<div class="lec"><h1>请求一页面 {idx}</h1></div>',
            )
        )
        req1_canvases.append(
            _PlanItem(
                id=f"r1-p{idx}-canvas",
                title=f"请求一画板 {idx}",
                abstract=f"请求一画板 {idx}",
                instruction="Interaction: craft bespoke non-template visual storytelling",
                kind=module.CANVAS_KIND,
                acceptance=("valid canvas",),
                request_id="req-1",
                pageid=idx,
                priority=module._visual_priority(idx),
                timeout_seconds=module.CANVAS_STANDARD_TIMEOUT_SECONDS,
                generate_content=True,
                resources=("renderboard",),
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=idx,
                    item_id=module.CANVAS_ITEM,
                    content='<div class="interax-preparing">生成中</div>',
                    hidden=True,
                    z_index=1,
                ),
            )
        )
    agent._session.store.update(  # pyright: ignore[reportPrivateUsage]
        lambda doc: {"plan_items": (*doc.plan_items, *req1_canvases)}
    )

    # Direct unit assertion: with active_request_id set to a new request, _canvas_lane_dependency
    # still sees Request 1's 4 pending canvases and chains onto them.
    seeded_doc = agent.read_status().model_copy(update={"active_request_id": "req-2"})
    assert module._canvas_lane_dependency(seeded_doc, exclude_id="p5-canvas") == "r1-p1-canvas"

    # End-to-end 4 + 4 = 8 execution under max_concurrency=8 must strictly cap concurrency <= 4.
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我高二，继续补充四页新画板")
    ):
        pass

    final_doc = agent.read_status()
    assert final_doc.run_state == "completed", final_doc.run_error
    done_canvases = [
        item
        for item in final_doc.plan_items
        if item.kind == module.CANVAS_KIND and item.status == "done"
    ]
    assert len(done_canvases) == 8
    assert max_in_flight <= module.HEAVY_VISUAL_LANES, (
        f"cross-request canvas concurrency exceeded 4: {max_in_flight}"
    )
    assert max_in_flight == module.HEAVY_VISUAL_LANES
    model.assert_complete()


async def test_canvas_timeout_detached_cleanup_still_caps_open_model_streams_at_four(
    tmp_path: Path,
) -> None:
    """Timed-out canvas streams in detached cleanup must still count toward the 4-stream cap."""
    import asyncio

    from interax_work.plans import _PlanItem
    from interax_work.testing import ModelStep
    from interax_work.workflows import WorkflowContext

    module = lecture_module()
    learner = {
        "learner": {
            "audience": "高二学生",
            "known": "学过基础概念",
            "style": "framework",
            "gaps": [],
        }
    }

    def canvas_page(num: int) -> dict[str, Any]:
        return {
            "page": {
                "title": f"后续画板 {num}",
                "layout": "canvas",
                "say": f"第 {num} 页开场说明。",
                "canvas": {
                    "brief": f"第 {num} 页精简画板构图",
                    "interactive": False,
                },
                "points": [{"text": f"要点 {num}", "say": f"讲清第 {num} 页要点。"}],
            }
        }

    open_streams = 0
    max_open_streams = 0
    slow_cleanup_started = 0
    release_cleanup = asyncio.Event()

    async def slow_cancel_stream(_request: Any) -> list[Any]:
        nonlocal open_streams, max_open_streams, slow_cleanup_started
        open_streams += 1
        max_open_streams = max(max_open_streams, open_streams)
        try:
            await asyncio.sleep(10.0)
            return [assistant_message(VALID_CANVAS_FRAGMENT)]
        except asyncio.CancelledError:
            slow_cleanup_started += 1
            if slow_cleanup_started >= module.HEAVY_VISUAL_LANES:
                asyncio.get_running_loop().call_later(0.35, release_cleanup.set)
            await release_cleanup.wait()
            raise
        finally:
            open_streams -= 1

    async def fast_canvas_stream(_request: Any) -> list[Any]:
        nonlocal open_streams, max_open_streams
        open_streams += 1
        max_open_streams = max(max_open_streams, open_streams)
        try:
            await asyncio.sleep(0.02)
            return [assistant_message(VALID_CANVAS_FRAGMENT)]
        finally:
            open_streams -= 1

    req2_pages = [canvas_page(i) for i in range(5, 9)]
    model = ScriptedModel(
        [
            _planned(learner, *req2_pages),
            *(ModelStep.respond(slow_cancel_stream) for _ in range(4)),
            *(ModelStep.respond(fast_canvas_stream) for _ in range(4)),
        ]
    )
    agent = lecture_agent(tmp_path, model=model, max_concurrency=8)
    board = agent._ensure_renderboard()  # pyright: ignore[reportPrivateUsage]
    req1_canvases: list[_PlanItem] = []
    for idx in range(1, 5):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=idx,
                item_id=module.SLIDE_ITEM,
                page_title=f"超时页面 {idx}",
                content=f'<div class="lec"><h1>超时页面 {idx}</h1></div>',
            )
        )
        req1_canvases.append(
            _PlanItem(
                id=f"r1-timeout-p{idx}-canvas",
                title=f"超时画板 {idx}",
                abstract=f"超时画板 {idx}",
                instruction="Interaction: craft bespoke non-template visual storytelling",
                kind=module.CANVAS_KIND,
                acceptance=("valid canvas",),
                request_id="req-1",
                pageid=idx,
                priority=module._visual_priority(idx) + 50,
                max_attempts=1,
                timeout_seconds=0.8,
                generate_content=True,
                resources=("renderboard",),
                renderboard_operation=RenderboardOperation(
                    action="create_item",
                    pageid=idx,
                    item_id=module.CANVAS_ITEM,
                    content='<div class="interax-preparing">生成中</div>',
                    hidden=True,
                    z_index=1,
                ),
            )
        )
    agent._session.store.update(  # pyright: ignore[reportPrivateUsage]
        lambda doc: {"plan_items": (*doc.plan_items, *req1_canvases)}
    )

    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我高二，继续补充四页新画板")
    ):
        pass

    final_doc = agent.read_status()
    assert final_doc.run_state == "completed", final_doc.run_error
    done_canvases = [
        item
        for item in final_doc.plan_items
        if item.kind == module.CANVAS_KIND and item.status == "done"
    ]
    assert len(done_canvases) == 8
    assert max_open_streams <= module.HEAVY_VISUAL_LANES, (
        f"open canvas streams during timeout cleanup exceeded 4: {max_open_streams}"
    )
    model.assert_complete()
