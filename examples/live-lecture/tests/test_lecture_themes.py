from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from interax_live_lecture import themes as lecture_themes
from test_lecture import item_source, lecture_agent, lecture_module, plan_items

from interax_work import StatusDocument, WorkflowContext
from interax_work.testing import ScriptedModel, assistant_message

APP_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = APP_ROOT / "skills" / "live-lecture"

BLACKBOARD_HEXES = ("#1d3a30", "#254a3d", "#f6d66b")

REQUIRED_SLIDE_VARS = (
    "--bg",
    "--bg-pattern",
    "--ink",
    "--muted",
    "--accent",
    "--accent-soft",
    "--accent-ink",
    "--line",
    "--card",
    "--card-shadow",
    "--series-1",
    "--series-2",
    "--series-3",
    "--series-4",
    "--ok",
    "--ok-soft",
    "--err",
    "--err-soft",
    "--warn",
    "--warn-soft",
    "--code-bg",
    "--code-ink",
    "--code-kw",
    "--code-str",
    "--code-num",
    "--code-com",
    "--font-head",
    "--font-body",
    "--font-mono",
    "--radius-card",
    "--radius-slot",
)

REQUIRED_ANIM_VARS = (
    "--color-bg",
    "--color-surface",
    "--color-surface-2",
    "--color-surface-sunken",
    "--color-border",
    "--color-border-strong",
    "--color-text",
    "--color-text-soft",
    "--color-text-faint",
    "--color-accent",
    "--color-accent-soft",
    "--color-ok",
    "--color-ok-soft",
    "--color-warn",
    "--color-warn-soft",
    "--color-err",
    "--color-err-soft",
    "--color-mem",
    "--color-mem-soft",
    "--code-bg",
    "--code-text",
    "--code-line-active",
    "--code-comment",
    "--code-kw",
    "--code-num",
    "--code-str",
    "--font-sans",
    "--font-mono",
)


def themes_module():
    """Return the typed lecture themes module from the application package."""
    return lecture_themes


def test_five_named_themes_provide_complete_distinct_tokens() -> None:
    themes = themes_module()
    expected = ("editorial", "storybook", "blueprint", "studio", "chalkboard")
    assert themes.THEME_NAMES == expected
    assert set(themes.THEMES) == set(expected)

    backgrounds: set[str] = set()
    accents: set[str] = set()
    polarities: dict[str, str] = {}
    for name in expected:
        spec = themes.get_theme(name)
        assert spec.name == name
        polarities[name] = spec.polarity
        slide_css = themes.slide_tokens_css(name)
        anim_css = themes.anim_tokens_css(name)
        for token in REQUIRED_SLIDE_VARS:
            assert token in spec.slide_vars and spec.slide_vars[token].strip()
            assert f"{token}:" in slide_css
        for token in REQUIRED_ANIM_VARS:
            assert token in spec.anim_vars and spec.anim_vars[token].strip()
            assert f"{token}:" in anim_css
        backgrounds.add(spec.slide_vars["--bg"].casefold())
        accents.add(spec.slide_vars["--accent"].casefold())
        if name != "chalkboard":
            combined = (slide_css + "\n" + anim_css).casefold()
            for legacy in BLACKBOARD_HEXES:
                assert legacy not in combined

    assert len(backgrounds) == 5
    assert len(accents) == 5
    assert polarities == {
        "editorial": "light",
        "storybook": "light",
        "blueprint": "light",
        "studio": "dark",
        "chalkboard": "dark",
    }


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("editorial", "editorial"),
        ("杂志风", "editorial"),
        ("学术暖纸", "editorial"),
        ("storybook", "storybook"),
        ("绘本", "storybook"),
        ("趣味科普风", "storybook"),
        ("blueprint", "blueprint"),
        ("实验蓝图", "blueprint"),
        ("网格图纸", "blueprint"),
        ("studio", "studio"),
        ("深色极客风", "studio"),
        ("科技暗黑", "studio"),
        ("chalkboard", "chalkboard"),
        ("黑板风", "chalkboard"),
        ("深色黑板", "chalkboard"),
        ("粉笔板书", "chalkboard"),
        ("", None),
        (None, None),
        ("nonexistent-theme", None),
    ],
)
def test_theme_alias_normalization(written: str | None, expected: str | None) -> None:
    themes = themes_module()
    assert themes.normalize_theme(written) == expected


def test_default_theme_mapping_for_learner_style() -> None:
    themes = themes_module()
    assert themes.default_theme_for_style("popular") == "storybook"
    assert themes.default_theme_for_style("framework") == "editorial"
    assert themes.default_theme_for_style("theory") == "blueprint"
    assert themes.default_theme_for_style(None) == "editorial"
    assert themes.resolve_theme(None, style="popular") == "storybook"
    assert themes.resolve_theme("黑板", style="popular") == "chalkboard"
    assert themes.resolve_theme(None, "极客风", style="theory") == "studio"


@pytest.mark.parametrize("kind", ["figure", "demo", "animate", "canvas"])
def test_worker_brief_matches_theme_without_leaking_blackboard_to_other_themes(
    kind: lecture_themes.BriefKind,
) -> None:
    themes = themes_module()
    for name in themes.THEME_NAMES:
        brief = themes.worker_brief(name, kind=kind)
        spec = themes.get_theme(name)
        assert name in brief
        assert spec.polarity in brief.casefold()
        if name != "chalkboard":
            lowered = brief.casefold()
            for legacy in BLACKBOARD_HEXES:
                assert legacy not in lowered
            assert "blackboard" not in lowered
            assert "chalk" not in lowered
        else:
            assert "#254a3d" in brief.casefold() or "var(--color-surface)" in brief


def test_page_html_is_neutral_and_transparent_without_blackboard_hexes() -> None:
    page_html = (SKILL_DIR / "materials" / "page.html").read_text(encoding="utf-8")
    lowered = page_html.casefold()
    for legacy in (*BLACKBOARD_HEXES, "#f2eee0"):
        assert legacy not in lowered
    assert "background: transparent" in lowered


def test_slide_css_is_deblackboarded_and_differentiates_five_theme_skeletons() -> None:
    slide_css = (SKILL_DIR / "materials" / "slide.css").read_text(encoding="utf-8")
    lowered = slide_css.casefold()
    # Default theme tokens live solely in themes.py, not duplicated in slide.css.
    assert ":root" not in lowered
    for legacy in (*BLACKBOARD_HEXES, "#26493d", "#17302a", "#12261f", "--chalk-"):
        assert legacy not in lowered
    for token in (
        "var(--bg)",
        "var(--bg-pattern)",
        "var(--card-shadow)",
        "var(--font-head)",
        "var(--font-body)",
        "var(--font-mono)",
        "var(--radius-card)",
        "var(--radius-slot)",
        "var(--ok)",
        "var(--err)",
        "var(--code-bg)",
        "var(--code-kw)",
    ):
        assert token in slide_css
    for name in ("editorial", "storybook", "blueprint", "studio", "chalkboard"):
        marker = f'[data-theme="{name}"]'
        assert marker in slide_css
        assert f"{marker}.lec-title" in slide_css or f"{marker} .lec-title" in slide_css
        assert f"{marker} .lec-head" in slide_css
        assert f"{marker} .pt" in slide_css


def test_visual_json_removes_blackboard_hardcoding() -> None:
    visual = json.loads((SKILL_DIR / "visual.json").read_text(encoding="utf-8"))
    guidance = visual["component_guidance"].casefold()
    for legacy in (*BLACKBOARD_HEXES, "#f2eee0", "blackboard", "chalk"):
        assert legacy not in guidance
    assert {
        "slide",
        "figure-right",
        "figure-scene",
        "figure-full",
        "figure-wide",
        "canvas-full",
    } <= set(visual["layout"])


DRAWN_PAGES: dict[str, dict[str, Any]] = {
    "plot": {
        "title": "二次函数图像",
        "layout": "plot",
        "say": "先看抛物线和直线。",
        "plot": {
            "x": [-3, 3],
            "curves": [
                {"fn": "x**2", "label": "y = x²", "say": "抛物线开口向上。"},
                {"fn": "2*x + 1", "label": "y = 2x + 1", "say": "直线斜率是二。"},
            ],
            "marks": [{"x": 1, "y": 1, "label": "(1, 1)", "say": "看这个交点附近。"}],
        },
    },
    "flow": {
        "title": "二分查找流程",
        "layout": "flow",
        "flow": {
            "nodes": [
                {"id": "a", "text": "取中点", "say": "先取区间中点。"},
                {"id": "b", "text": "比较大小", "say": "把中点值和目标比较。"},
            ],
            "edges": [{"from": "a", "to": "b", "label": "下一步"}],
        },
    },
    "forces": {
        "title": "斜面受力分析",
        "layout": "forces",
        "forces": {
            "surface": "incline",
            "angle": 30,
            "body": "木块",
            "arrows": [
                {"name": "G", "toward": "down", "size": 1.2, "say": "重力竖直向下。"},
                {"name": "N", "toward": "normal", "size": 1.0, "say": "支持力垂直斜面。"},
                {"name": "f", "toward": "up-slope", "size": 0.6, "say": "摩擦力沿斜面向上。"},
            ],
        },
    },
    "circuit": {
        "title": "串联电路图",
        "layout": "circuit",
        "circuit": {
            "main": [
                {"part": "battery", "say": "电源提供电压。"},
                {"part": "switch", "label": "S", "closed": True, "say": "开关闭合。"},
                {"part": "bulb", "label": "L1", "say": "灯泡发光。"},
            ]
        },
    },
    "lens": {
        "title": "凸透镜成像",
        "layout": "lens",
        "lens": {
            "kind": "convex",
            "f": 10,
            "u": 30,
            "unit": "cm",
            "object": "蜡烛",
            "rays": [
                {"through": "parallel", "say": "平行光过焦点。"},
                {"through": "centre", "say": "过光心方向不变。"},
            ],
            "image": {"say": "成倒立缩小实像。"},
        },
    },
    "light": {
        "title": "光的折射",
        "layout": "light",
        "light": {
            "kind": "refract",
            "angle": 45,
            "n1": 1.0,
            "n2": 1.33,
            "media": ["空气", "水"],
            "steps": [
                {"show": "incident", "say": "光线斜射入水中。"},
                {"show": "normal", "say": "画出法线。"},
                {"show": "refracted", "say": "折射光线向法线偏折。"},
            ],
        },
    },
}


def test_learner_and_page_spec_normalize_theme_aliases_and_preserve_on_split() -> None:
    module = lecture_module()
    learner = module.Learner.model_validate(
        {"audience": "小学生", "known": "无", "style": "popular", "theme": "黑板风"}
    )
    assert learner.theme == "chalkboard"
    unknown_learner = module.Learner.model_validate(
        {"audience": "高中生", "known": "无", "style": "theory", "theme": "mystery"}
    )
    assert unknown_learner.theme is None

    page = module.parse_page(
        {
            "title": "测试分页主题继承",
            "layout": "points",
            "theme": "绘本风",
            "points": [
                {"text": f"要点 {index}", "say": f"这是第 {index} 条要点。"}
                for index in range(1, 7)
            ],
        }
    )
    assert page.theme == "storybook"
    parts = page.pages()
    assert len(parts) == 2
    assert [part.theme for part in parts] == ["storybook", "storybook"]


def test_render_slide_applies_default_and_named_themes_cleanly() -> None:
    module = lecture_module()
    slide_css = (SKILL_DIR / "materials" / "slide.css").read_text(encoding="utf-8")

    default_spec = module.parse_page(
        {"title": "默认主题封面", "layout": "title", "sub": "副标题", "say": "开始讲课。"}
    )
    default_html = module.render_slide(default_spec, number=1, style=slide_css, runtime="")
    assert 'data-theme="editorial"' in default_html.split("<style>", 1)[0]
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in default_html.casefold()

    for name in ("editorial", "storybook", "blueprint", "studio", "chalkboard"):
        spec = module.parse_page(
            {
                "title": f"{name} 封面",
                "layout": "title",
                "sub": "主题校验",
                "say": "检查主题渲染。",
                "theme": name,
            }
        )
        rendered = module.render_slide(spec, number=1, style=slide_css, runtime="")
        markup = rendered.split("<style>", 1)[0]
        assert f'data-theme="{name}"' in markup
        assert "--bg:" in rendered and "--series-1:" in rendered
        if name != "chalkboard":
            lowered = rendered.casefold()
            for legacy in BLACKBOARD_HEXES:
                assert legacy not in lowered


@pytest.mark.parametrize("theme_name", ["editorial", "storybook", "blueprint"])
@pytest.mark.parametrize("chart_kind", list(DRAWN_PAGES))
def test_all_six_drawn_charts_have_no_blackboard_hexes_on_light_themes(
    theme_name: str, chart_kind: str
) -> None:
    module = lecture_module()
    slide_css = (SKILL_DIR / "materials" / "slide.css").read_text(encoding="utf-8")
    spec = module.parse_page(DRAWN_PAGES[chart_kind] | {"theme": theme_name})
    rendered = module.render_slide(spec, number=2, style=slide_css, runtime="")
    assert f'data-theme="{theme_name}"' in rendered.split("<style>", 1)[0]
    assert "<svg" in rendered
    lowered = rendered.casefold()
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in lowered
    if chart_kind in {"plot", "forces", "lens", "light"}:
        assert "var(--series-1)" in rendered


def test_briefs_and_demo_constants_have_no_hardcoded_blackboard_colours() -> None:
    module = lecture_module()
    for text in (
        module.FIGURE_BRIEF,
        module.DEMO_BRIEF,
        module.ANIMATE_BRIEF,
        module._DEMO_GUARD,
        module._DEMO_NOTICE,
        " ".join(module._CURVE_COLOURS),
    ):
        lowered = text.casefold()
        for legacy in BLACKBOARD_HEXES:
            assert legacy not in lowered
    for brief in (module.FIGURE_BRIEF, module.DEMO_BRIEF, module.ANIMATE_BRIEF):
        lowered = brief.casefold()
        assert "blackboard" not in lowered and "chalk" not in lowered
    assert module._CURVE_COLOURS == (
        "var(--series-1)",
        "var(--series-2)",
        "var(--series-3)",
        "var(--series-4)",
    )


def test_normalize_record_injects_active_theme_into_worker_briefs_and_scene() -> None:
    module = lecture_module()
    doc = StatusDocument(session_id="theme-briefs")

    fig_records = module.normalize_record(
        {
            "page": {
                "title": "太阳系配图",
                "layout": "figure",
                "say": "看看八大行星的排列。",
                "figure": {"draw": "太阳和八大行星按轨道排开"},
            }
        },
        doc,
        default_theme="storybook",
    )
    slide, figure = plan_items(fig_records)
    assert json.loads(slide["instruction"])["theme"] == "storybook"
    assert "storybook" in figure["instruction"]
    assert "light" in figure["instruction"].casefold()
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in figure["instruction"].casefold()

    demo_records = module.normalize_record(
        {
            "page": {
                "title": "斜抛互动实验",
                "layout": "demo",
                "say": "拖动滑块改变初速度。",
                "demo": {"build": "斜抛运动仿真，可调初速度和角度"},
            }
        },
        doc,
        default_theme="blueprint",
    )
    _, demo = plan_items(demo_records)
    assert "blueprint" in demo["instruction"]
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in demo["instruction"].casefold()

    anim_records = module.normalize_record(
        {
            "page": {
                "title": "交换变量动画",
                "layout": "demo",
                "say": "看两个变量怎么交换。",
                "demo": {
                    "animate": "两个变量借助临时盒子交换值",
                    "beats": [{"text": "先存进临时变量", "say": "把第一个数放进临时盒子。"}],
                },
            }
        },
        doc,
        default_theme="studio",
    )
    _, anim = plan_items(anim_records)
    assert "studio" in anim["instruction"]
    assert "dark" in anim["instruction"].casefold()
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in anim["instruction"].casefold()

    scene_records = module.normalize_record(
        {
            "page": {
                "title": "栈帧变化",
                "layout": "points",
                "points": [{"text": "变量入栈", "say": "把变量放进栈里。", "values": {"a": "9"}}],
                "scene": {"boxes": [{"id": "a", "name": "int a", "value": "5"}]},
            }
        },
        doc,
        default_theme="editorial",
    )
    _, scene_item = plan_items(scene_records)
    payload = json.loads(scene_item["instruction"].removeprefix(module.SCENE_INSTRUCTION))
    assert payload["theme"] == "editorial"


def _planned(*records: dict[str, Any]) -> list[Any]:
    lines: list[dict[str, Any]] = [{"supersede": []}, *records]
    return [assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))]


SIMPLE_ANIM = (
    '<main class="anim-card"><div class="stage" id="stage">'
    '<div class="mem-cell" id="a">5</div></div></main>'
    "<script>CS.mount({stage:'#stage',steps:[{caption:'第一步',apply(){}}]});</script>"
)


async def test_workflow_persists_explicit_learner_theme_and_themes_scene_and_animation(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {
            "audience": "大一计算机学生",
            "known": "写过基础循环",
            "style": "framework",
            "gaps": [],
            "theme": "深色极客风",
        }
    }
    cover = {
        "page": {
            "title": "指针入门",
            "layout": "title",
            "sub": "内存与地址",
            "say": "欢迎学习指针。",
        }
    }
    scene_page = {
        "page": {
            "title": "变量在栈里",
            "layout": "points",
            "points": [{"text": "a 存在栈上", "say": "变量 a 放在栈里。", "values": {"a": "9"}}],
            "scene": {"boxes": [{"id": "a", "name": "int a", "value": "5"}]},
        }
    }
    anim_page = {
        "page": {
            "title": "指针改值动画",
            "layout": "demo",
            "say": "看指针怎么修改目标。",
            "demo": {
                "animate": "展示指针指向变量并修改值",
                "beats": [{"text": "第一步", "say": "先指向变量 a。"}],
            },
        }
    }
    model = ScriptedModel(
        [_planned(learner, cover, scene_page, anim_page), [assistant_message(SIMPLE_ANIM)]]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我大一，用深色极客风给我讲讲指针")
    ):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error

    cover_html = item_source(agent, 0, "slide")
    script = module.lecture_script(cover_html)
    assert script is not None and script["learner"]["theme"] == "studio"
    assert 'data-theme="studio"' in cover_html.split("<style>", 1)[0]
    assert 'data-theme="studio"' in item_source(agent, 1, "slide").split("<style>", 1)[0]
    assert 'data-theme="studio"' in item_source(agent, 2, "slide").split("<style>", 1)[0]

    scene_html = item_source(agent, 1, "demo")
    assert "--color-bg:#0d111a" in scene_html and "--color-accent:#38bdf8" in scene_html
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in scene_html.casefold()

    anim_html = item_source(agent, 2, "demo")
    assert "--color-bg:#0d111a" in anim_html and "--color-accent:#38bdf8" in anim_html
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in anim_html.casefold()
    model.assert_complete()


@pytest.mark.parametrize(
    ("style", "expected_theme"),
    [("popular", "storybook"), ("framework", "editorial"), ("theory", "blueprint")],
)
async def test_workflow_maps_default_theme_from_learner_style_across_slide_and_scene(
    tmp_path: Path, style: str, expected_theme: str
) -> None:
    module = lecture_module()
    learner = {"learner": {"audience": "学习者", "known": "零基础", "style": style, "gaps": []}}
    cover = {"page": {"title": "课程封面", "layout": "title", "sub": "导论", "say": "我们开始。"}}
    body = {
        "page": {
            "title": "核心概念",
            "layout": "points",
            "points": [{"text": "观察状态", "say": "先看初始状态。", "values": {"x": "2"}}],
            "scene": {"boxes": [{"id": "x", "name": "x", "value": "1"}]},
        }
    }
    model = ScriptedModel([_planned(learner, cover, body)])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "直接讲核心概念")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    for pageid in (0, 1):
        slide_html = item_source(agent, pageid, "slide")
        assert f'data-theme="{expected_theme}"' in slide_html.split("<style>", 1)[0]
        for legacy in BLACKBOARD_HEXES:
            assert legacy not in slide_html.casefold()
    scene_html = item_source(agent, 1, "demo")
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in scene_html.casefold()
    assert module._taught_theme(agent) == expected_theme
    model.assert_complete()


async def test_followup_inherits_theme_and_mid_course_override_preserves_spoken_pages(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "小学五年级", "known": "知道行星", "style": "popular", "gaps": []}
    }
    turn1 = _planned(
        learner,
        {
            "page": {
                "title": "太阳系之旅",
                "layout": "title",
                "sub": "八大行星",
                "say": "欢迎来到太阳系。",
            }
        },
        {
            "page": {
                "title": "地球和火星",
                "layout": "points",
                "points": [{"text": "火星是红色的", "say": "火星表面富含氧化铁所以发红。"}],
            }
        },
    )
    turn2 = _planned(
        {
            "page": {
                "title": "木星有多大",
                "layout": "points",
                "points": [{"text": "太阳系最大行星", "say": "木星体积可以装下一千多个地球。"}],
            }
        }
    )
    turn3 = _planned(
        {
            "page": {
                "title": "黑板算轨道周期",
                "layout": "points",
                "theme": "黑板风",
                "points": [{"text": "离太阳越远转得越慢", "say": "轨道越靠外公转周期越长。"}],
            }
        },
        {
            "page": {
                "title": "顺便看土星环",
                "layout": "points",
                "points": [{"text": "冰块与岩石碎屑", "say": "土星环主要由冰块构成。"}],
            }
        },
    )
    turn4 = _planned(
        {
            "page": {
                "title": "易错点补充",
                "layout": "points",
                "points": [{"text": "冥王星是矮行星", "say": "冥王星现在归类为矮行星。"}],
            }
        }
    )
    model = ScriptedModel([turn1, turn2, turn3, turn4])
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我五年级，直接讲讲太阳系")):
        pass
    p0_before = item_source(agent, 0, "slide")
    p1_before = item_source(agent, 1, "slide")
    assert 'data-theme="storybook"' in p0_before.split("<style>", 1)[0]
    assert 'data-theme="storybook"' in p1_before.split("<style>", 1)[0]

    async for _ in workflow.run(
        WorkflowContext(agent, "追问（学习者在讲到《地球和火星》这一页时提出）：木星有多大？")
    ):
        pass
    prompt_turn2 = (model.calls[1].system_instructions or "") + json.dumps(
        model.calls[1].input, ensure_ascii=False, default=str
    )
    assert "storybook" in prompt_turn2
    p2_before = item_source(agent, 2, "slide")
    assert 'data-theme="storybook"' in p2_before.split("<style>", 1)[0]

    async for _ in workflow.run(
        WorkflowContext(agent, "追问（学习者在讲到《木星有多大》这一页时提出）：换成黑板风讲讲轨道")
    ):
        pass
    # New pages adopt chalkboard; previously spoken pages remain untouched in storybook.
    assert 'data-theme="chalkboard"' in item_source(agent, 3, "slide").split("<style>", 1)[0]
    assert 'data-theme="chalkboard"' in item_source(agent, 4, "slide").split("<style>", 1)[0]
    assert item_source(agent, 0, "slide") == p0_before
    assert item_source(agent, 1, "slide") == p1_before
    assert item_source(agent, 2, "slide") == p2_before
    assert module._taught_theme(agent) == "chalkboard"

    async for _ in workflow.run(
        WorkflowContext(agent, "追问（学习者在讲到《顺便看土星环》这一页时提出）：补充易错点")
    ):
        pass
    prompt_turn4 = (model.calls[3].system_instructions or "") + json.dumps(
        model.calls[3].input, ensure_ascii=False, default=str
    )
    assert "chalkboard" in prompt_turn4
    assert 'data-theme="chalkboard"' in item_source(agent, 5, "slide").split("<style>", 1)[0]
    assert item_source(agent, 0, "slide") == p0_before
    assert item_source(agent, 1, "slide") == p1_before
    assert item_source(agent, 2, "slide") == p2_before
    model.assert_complete()


async def test_mid_course_single_page_revision_override_becomes_active_theme(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "高中生", "known": "学过受力", "style": "framework", "gaps": []}
    }
    turn1 = _planned(
        learner,
        {
            "page": {
                "title": "牛顿定律",
                "layout": "title",
                "sub": "力学基础",
                "say": "开始讲牛顿定律。",
            }
        },
        {
            "page": {
                "title": "受力步骤",
                "layout": "points",
                "points": [{"text": "先找重力", "say": "受力分析先画重力。"}],
            }
        },
        {
            "page": {
                "title": "本课小结",
                "layout": "points",
                "points": [{"text": "合力决定加速度", "say": "合力等于质量乘以加速度。"}],
            }
        },
    )
    turn2 = _planned(
        {
            "page": {
                "title": "受力步骤",
                "layout": "points",
                "theme": "blueprint",
                "points": [{"text": "先画坐标轴再画力", "say": "用蓝图风重讲受力步骤。"}],
            }
        }
    )
    model = ScriptedModel([turn1, turn2])
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "我高一，直接讲牛顿定律")):
        pass
    p0_before = item_source(agent, 0, "slide")
    p2_before = item_source(agent, 2, "slide")

    async for _ in workflow.run(WorkflowContext(agent, "把《受力步骤》这一页换成蓝图风重做")):
        pass
    assert 'data-theme="blueprint"' in item_source(agent, 1, "slide").split("<style>", 1)[0]
    assert item_source(agent, 0, "slide") == p0_before
    assert item_source(agent, 2, "slide") == p2_before
    assert module._taught_theme(agent) == "blueprint"
    model.assert_complete()


async def test_light_theme_interactive_demo_notice_and_guard_have_no_blackboard_hexes(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {"learner": {"audience": "小学生", "known": "零基础", "style": "popular", "gaps": []}}
    cover = {
        "page": {
            "title": "杠杆原理",
            "layout": "title",
            "sub": "跷跷板的秘密",
            "say": "看看跷跷板怎么平衡。",
        }
    }
    demo_page = {
        "page": {
            "title": "调节力臂",
            "layout": "demo",
            "say": "拖一拖滑块看杠杆平衡。",
            "demo": {"build": "可调节支点和砝码位置的杠杆平衡演示"},
        }
    }
    broken = "<div>没有脚本的演示</div>"
    model = ScriptedModel(
        [
            _planned(learner, cover, demo_page),
            [assistant_message(broken)],
            [assistant_message(broken)],
            [assistant_message(broken)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我五年级，直接讲杠杆原理")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    notice_html = item_source(agent, 1, "demo")
    assert "--bg:#fffaf0" in notice_html
    assert "演示" in notice_html
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in notice_html.casefold()
    model.assert_complete()


def _wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two #rrggbb colours."""

    def _channel(value: float) -> float:
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    def _luminance(hex_color: str) -> float:
        raw = hex_color.strip().lstrip("#")
        r, g, b = (int(raw[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)

    l1, l2 = _luminance(fg_hex), _luminance(bg_hex)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _find_hardcoded_hex_color(css_text: str) -> re.Match[str] | None:
    """Detect hardcoded hex colors inside CSS declarations, ignoring selectors and url(#id)."""
    stripped = re.sub(r"/\*[\s\S]*?\*/", " ", css_text)
    hex_token = re.compile(
        r"(?<![A-Za-z0-9_-])#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})(?![A-Za-z0-9_-])"
    )
    for block in re.finditer(r"\{([^{}]*)\}", stripped):
        body = re.sub(r"url\([^)]*\)", "", block.group(1), flags=re.IGNORECASE)
        body = re.sub(r"""(['"])(?:\\.|(?!\1).)*\1""", "", body)
        for decl in body.split(";"):
            if ":" not in decl:
                continue
            _, value = decl.split(":", 1)
            hit = hex_token.search(value)
            if hit is not None:
                return hit
    return None


def test_anim_and_scene_css_use_semantic_variables_without_hardcoded_colours() -> None:
    anim_css = (SKILL_DIR / "materials" / "anim" / "anim.css").read_text(encoding="utf-8")
    scene_css = (SKILL_DIR / "materials" / "scene" / "scene.css").read_text(encoding="utf-8")

    # Neither stylesheet hardcodes raw oklch or hex colour declarations
    # (ID selectors, :has(#id), and url(#id) references stay allowed).
    assert _find_hardcoded_hex_color("#stage { color: var(--ink); }") is None
    assert (
        _find_hardcoded_hex_color(".scene:has(#abc) { fill: url(#face); color: var(--ink); }")
        is None
    )
    assert _find_hardcoded_hex_color(".card { color: #1d3a30; }") is not None
    assert _find_hardcoded_hex_color(".card { border-color: #fff; }") is not None
    for name, css in (("anim.css", anim_css), ("scene.css", scene_css)):
        assert "oklch(" not in css.casefold(), f"{name} still has hardcoded oklch colour"
        assert _find_hardcoded_hex_color(css) is None, f"{name} still has hardcoded hex colour"

    # Primary anim button & code line numbers bind to semantic theme tokens.
    assert "var(--color-accent-ink" in anim_css
    assert "var(--code-comment" in anim_css or "var(--color-text-faint" in anim_css

    # Scene panel frames cleanly in light themes using semantic border & radius tokens.
    assert "var(--radius-lg" in scene_css
    assert "var(--color-border)" in scene_css
    assert "opacity: .35" not in scene_css
    # Flat scenes with field labels keep enough gap so .scene-name never collides with .cell-name.
    assert ".scene.is-flat .scene-box:has(.cell-name)" in scene_css


def test_all_five_themes_meet_wcag_aa_contrast_for_slide_code_and_anim_pairs() -> None:
    themes = themes_module()
    for name in themes.THEME_NAMES:
        spec = themes.get_theme(name)
        sv = spec.slide_vars
        av = spec.anim_vars

        # Anim primary button foreground token exists in every theme.
        assert "--color-accent-ink" in av

        bg = sv["--bg"]
        card = sv["--card"] if sv["--card"].startswith("#") else "#ffffff"
        surface_alt = sv["--surface-alt"]
        code_bg = sv["--code-bg"]
        anim_surface = av["--color-surface"]
        anim_surface_2 = av["--color-surface-2"]

        pairs = (
            ("ink/bg", sv["--ink"], bg),
            ("muted/bg", sv["--muted"], bg),
            ("ink/card", sv["--ink"], card),
            ("muted/card", sv["--muted"], card),
            ("accent/card", sv["--accent"], card),
            ("accent-ink/accent", sv["--accent-ink"], sv["--accent"]),
            ("ok/card", sv["--ok"], card),
            ("err/card", sv["--err"], card),
            ("warn/card", sv["--warn"], card),
            ("series-1/card", sv["--series-1"], card),
            ("series-2/card", sv["--series-2"], card),
            ("series-3/card", sv["--series-3"], card),
            ("series-4/card", sv["--series-4"], card),
            ("series-1/surface-alt", sv["--series-1"], surface_alt),
            ("series-2/surface-alt", sv["--series-2"], surface_alt),
            ("series-3/surface-alt", sv["--series-3"], surface_alt),
            ("series-4/surface-alt", sv["--series-4"], surface_alt),
            ("code-ink/code-bg", sv["--code-ink"], code_bg),
            ("code-kw/code-bg", sv["--code-kw"], code_bg),
            ("code-str/code-bg", sv["--code-str"], code_bg),
            ("code-num/code-bg", sv["--code-num"], code_bg),
            ("code-com/code-bg", sv["--code-com"], code_bg),
            ("anim-text/surface", av["--color-text"], anim_surface),
            ("anim-soft/surface", av["--color-text-soft"], anim_surface),
            ("anim-faint/surface", av["--color-text-faint"], anim_surface),
            ("anim-accent/surface", av["--color-accent"], anim_surface),
            ("anim-accent-ink/accent", av["--color-accent-ink"], av["--color-accent"]),
            ("anim-ok/surface", av["--color-ok"], anim_surface),
            ("anim-err/surface", av["--color-err"], anim_surface),
            ("anim-warn/surface", av["--color-warn"], anim_surface),
            ("anim-warn/surface-2", av["--color-warn"], anim_surface_2),
            ("anim-mem/surface", av["--color-mem"], anim_surface),
        )
        for label, fg, surface in pairs:
            ratio = _wcag_contrast_ratio(fg, surface)
            assert ratio >= 4.5, f"{name} {label} ({fg} on {surface}) contrast {ratio:.2f} < 4.5"


def test_render_slide_persists_resolved_default_theme_in_lecture_script_learner() -> None:
    module = lecture_module()
    spec = module.parse_page(
        {
            "title": "电磁场基础",
            "layout": "title",
            "sub": "仅指定 style=theory 时默认映射蓝图",
            "say": "今天从麦克斯韦方程出发。",
            "learner": {"audience": "高中生", "known": "学过电场", "style": "theory"},
        }
    )
    rendered = module.render_slide(spec, number=1, style="", runtime="")
    script = module.lecture_script(rendered)
    assert script is not None
    assert script["learner"]["style"] == "theory"
    assert script["learner"]["theme"] == "blueprint"


async def test_workflow_sequential_theme_overrides_inherit_chronologically_latest_theme(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = lecture_module()
    monkeypatch.setattr(module, "SHORTEST_LECTURE", 2)

    def planned(*records: dict[str, Any]) -> list[Any]:
        lines: list[dict[str, Any]] = [{"supersede": []}, *records]
        return [
            assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))
        ]

    # Case A: page 3 revised to blueprint (rev 1), then page 2 revised to studio (rev 1);
    # next follow-up without explicit theme must inherit studio (not blueprint by higher pageid).
    learner = {
        "learner": {"audience": "大学生", "known": "有基础", "style": "framework", "gaps": []}
    }
    pages = [
        {"page": {"title": "开场封面", "layout": "title", "sub": "概览", "say": "开始讲课。"}},
        {
            "page": {
                "title": "第一章概念",
                "layout": "points",
                "points": [{"text": "概念一", "say": "这是第一章。"}],
            }
        },
        {
            "page": {
                "title": "第二章原理",
                "layout": "points",
                "points": [{"text": "原理二", "say": "这是第二章。"}],
            }
        },
        {
            "page": {
                "title": "第三章应用",
                "layout": "points",
                "points": [{"text": "应用三", "say": "这是第三章。"}],
            }
        },
    ]
    model_a = ScriptedModel(
        [
            planned(learner, *pages),
            planned(
                {
                    "page": {
                        "title": "第三章应用",
                        "layout": "points",
                        "theme": "blueprint",
                        "points": [{"text": "蓝图版应用", "say": "第三章换蓝图风。"}],
                    }
                }
            ),
            planned(
                {
                    "page": {
                        "title": "第二章原理",
                        "layout": "points",
                        "theme": "studio",
                        "points": [{"text": "极客版原理", "say": "第二章换深空极客风。"}],
                    }
                }
            ),
            planned(
                {
                    "page": {
                        "title": "追问细节",
                        "layout": "points",
                        "points": [{"text": "追问继承最新主题", "say": "追问应该继承极客风。"}],
                    }
                }
            ),
        ]
    )
    agent_a = lecture_agent(tmp_path / "case_a", model=model_a)
    wf = module.LectureWorkflow()
    async for _ in wf.run(
        WorkflowContext(agent_a, "我大二，直接讲古罗马建筑\n【课程】【课程结束】")
    ):
        pass
    assert agent_a.read_status().run_state == "completed", agent_a.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(agent_a, "把《第三章应用》这一页换成蓝图风\n【课程】【课程结束】")
    ):
        pass
    assert agent_a.read_status().run_state == "completed", agent_a.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(agent_a, "把《第二章原理》这一页换成深空极客风\n【课程】【课程结束】")
    ):
        pass
    assert agent_a.read_status().run_state == "completed", agent_a.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(
            agent_a,
            "追问（学习者在讲到《第二章原理》这一页时提出）：再补一页细节\n【课程】【课程结束】",
        )
    ):
        pass
    assert agent_a.read_status().run_state == "completed", agent_a.read_status().run_error
    assert 'data-theme="studio"' in item_source(agent_a, 4, "slide").split("<style>", 1)[0]
    model_a.assert_complete()

    # Case B: revise existing page 1 to studio (rev 1), then add NEW page 2 in chalkboard (rev 0);
    # next follow-up without explicit theme must inherit chalkboard (not studio by higher revision).
    model_b = ScriptedModel(
        [
            planned(learner, pages[0], pages[1]),
            planned(
                {
                    "page": {
                        "title": "第一章概念",
                        "layout": "points",
                        "theme": "studio",
                        "points": [{"text": "改版极客风", "say": "旧页改为深空极客风。"}],
                    }
                }
            ),
            planned(
                {
                    "page": {
                        "title": "新加黑板页",
                        "layout": "points",
                        "theme": "chalkboard",
                        "points": [{"text": "新页用黑板风", "say": "新增一页黑板风。"}],
                    }
                }
            ),
            planned(
                {
                    "page": {
                        "title": "再次追问",
                        "layout": "points",
                        "points": [{"text": "应继承黑板风", "say": "未指定主题时应继承黑板风。"}],
                    }
                }
            ),
        ]
    )
    agent_b = lecture_agent(tmp_path / "case_b", model=model_b)
    async for _ in wf.run(
        WorkflowContext(agent_b, "我大二，直接讲古罗马建筑\n【课程】【课程结束】")
    ):
        pass
    assert agent_b.read_status().run_state == "completed", agent_b.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(agent_b, "把《第一章概念》这一页换成极客风\n【课程】【课程结束】")
    ):
        pass
    assert agent_b.read_status().run_state == "completed", agent_b.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(
            agent_b,
            "追问（学习者在讲到《第一章概念》这一页时提出）：用黑板风补一页\n【课程】【课程结束】",
        )
    ):
        pass
    assert agent_b.read_status().run_state == "completed", agent_b.read_status().run_error
    async for _ in wf.run(
        WorkflowContext(
            agent_b,
            "追问（学习者在讲到《新加黑板页》这一页时提出）：继续讲一个例子\n【课程】【课程结束】",
        )
    ):
        pass
    assert agent_b.read_status().run_state == "completed", agent_b.read_status().run_error
    assert 'data-theme="chalkboard"' in item_source(agent_b, 3, "slide").split("<style>", 1)[0]
    model_b.assert_complete()


async def test_short_supplement_inherits_active_course_theme_across_contexts(
    tmp_path: Path,
) -> None:
    from interax_live_lecture.artifacts import course_theme, narration_artifact, page_views
    from interax_live_lecture.material import themed

    from interax_work.status_view import StatusSnapshot

    module = lecture_module()

    def planned(*records: dict[str, Any]) -> list[Any]:
        lines: list[dict[str, Any]] = [{"supersede": []}, *records]
        return [
            assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))
        ]

    # Main course uses non-default theme (storybook from popular).
    main_model = ScriptedModel(
        [
            planned(
                {
                    "learner": {
                        "audience": "小学五年级",
                        "known": "零基础",
                        "style": "popular",
                        "gaps": [],
                    }
                },
                {
                    "page": {
                        "title": "恐龙世界",
                        "layout": "title",
                        "sub": "中生代探险",
                        "say": "今天一起认识恐龙。",
                    }
                },
                {
                    "page": {
                        "title": "霸王龙",
                        "layout": "points",
                        "points": [{"text": "顶级掠食者", "say": "霸王龙是白垩纪的顶级掠食者。"}],
                    }
                },
            )
        ]
    )
    main_agent = lecture_agent(tmp_path / "main", model=main_model)
    wf = module.LectureWorkflow()
    async for _ in wf.run(WorkflowContext(main_agent, "我五年级，直接讲恐龙")):
        pass

    doc = main_agent.read_status()
    rb_content = {
        rev.html_path: (main_agent.workspace_root / rev.html_path).read_text(encoding="utf-8")
        for item in doc.renderboard.items
        for rev in item.revisions
    }
    snapshot = StatusSnapshot.from_document(doc, renderboard_content=rb_content)
    detected = course_theme(snapshot)
    assert detected == "storybook"
    from google.protobuf.json_format import MessageToDict

    artifact = narration_artifact(
        "sess-1", [], complete=True, pages=page_views(snapshot), theme=detected
    )
    assert MessageToDict(artifact.parts[0].data)["courseTheme"] == "storybook"

    # Independent Context short supplement carries the theme marker; Planner omits theme & learner.
    supp_model = ScriptedModel(
        [
            planned(
                {
                    "page": {
                        "title": "三角龙的角",
                        "layout": "points",
                        "points": [
                            {
                                "text": "三只角用来防御",
                                "say": "三角龙用头盾和三只角抵御天敌。",
                            }
                        ],
                    }
                }
            )
        ]
    )
    supp_agent = lecture_agent(tmp_path / "supplement", model=supp_model)
    supp_goal = f"【简短补充】讲讲三角龙怎么保护自己{themed(detected)}"
    async for _ in wf.run(WorkflowContext(supp_agent, supp_goal)):
        pass
    assert supp_agent.read_status().run_state == "completed", supp_agent.read_status().run_error
    supp_slide = item_source(supp_agent, 0, "slide")
    assert 'data-theme="storybook"' in supp_slide.split("<style>", 1)[0]
    assert "--bg:#fffaf0" in supp_slide
    # Preparation guidance documents inheriting session_context.theme via the theme marker.
    prep_guide = (APP_ROOT / "guidance" / "lecture-preparation.md").read_text(encoding="utf-8")
    assert "session_context.theme" in prep_guide
    assert "【主题】" in prep_guide
    main_model.assert_complete()
    supp_model.assert_complete()


async def test_follow_up_reemitting_learner_without_theme_preserves_explicit_course_theme(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    model = ScriptedModel(
        [
            _planned(
                {
                    "learner": {
                        "audience": "高中生",
                        "known": "基础物理",
                        "style": "framework",
                        "theme": "studio",
                    }
                },
                {
                    "page": {
                        "title": "电磁场入门",
                        "layout": "title",
                        "sub": "极客风主课",
                        "say": "我们开始讲电磁场。",
                    }
                },
                {
                    "page": {
                        "title": "麦克斯韦方程组",
                        "layout": "points",
                        "say": "看核心方程。",
                        "points": [{"text": "变化磁场生电场", "say": "变化磁场会产生感生电场。"}],
                    }
                },
            ),
            # Follow-up Planner re-emits learner with style="framework" and NO theme:
            # must preserve active "studio" theme rather than resetting to "editorial".
            _planned(
                {
                    "learner": {
                        "audience": "高中生",
                        "known": "基础物理",
                        "style": "framework",
                    }
                },
                {
                    "page": {
                        "title": "追问：位移电流",
                        "layout": "points",
                        "say": "补充位移电流的意义。",
                        "points": [
                            {"text": "补全安培环路定理", "say": "位移电流使方程组自洽对称。"}
                        ],
                    }
                },
            ),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    wf = module.LectureWorkflow()
    async for _ in wf.run(WorkflowContext(agent, "我高二，用极客风讲电磁场")):
        pass
    assert module._taught_theme(agent) == "studio"

    async for _ in wf.run(
        WorkflowContext(agent, "追问（学习者在讲到《麦克斯韦方程组》这一页时提出）：位移电流是什么")
    ):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    follow_slide = item_source(agent, 2, "slide")
    assert 'data-theme="studio"' in follow_slide.split("<style>", 1)[0]
    assert module._taught_theme(agent) == "studio"
    model.assert_complete()


def test_art_direction_parsing_hex_normalization_css_injection_rejection_and_aliases() -> None:
    from pydantic import ValidationError

    themes = themes_module()
    module = lecture_module()

    # Valid 3-digit & 6-digit hexes normalize cleanly.
    assert themes.normalize_hex("#Ab3") == "#aabb33"
    assert themes.normalize_hex("  #0A192F ") == "#0a192f"
    for bad in (
        "",
        "red",
        "#12",
        "#1234",
        "#12345678",
        "#fff; background:url(https://evil.example/x.png)",
        "url(https://evil.example/a.css)",
        "expression(alert(1))",
        None,
        123,
    ):
        assert themes.normalize_hex(bad) is None

    # Direct ArtDirection construction enforces strict hex validation.
    direct = themes.ArtDirection(
        name="深海生物发光图鉴",
        mood="幽暗海渊中漂浮着青色与珊瑚红发光水母",
        mode="dark",
        bg="#061",
        surface="#0d2638",
        ink="#e6f7ff",
        muted="#8cb8cc",
        accent="#0ef",
        palette=("#f66", "#5eead4"),
        typography="rounded",
        motif="水彩波纹与生物荧光微粒",
    )
    assert direct.bg == "#006611"
    assert direct.accent == "#00eeff"
    assert direct.palette == ("#ff6666", "#5eead4")

    with pytest.raises(ValidationError):
        themes.ArtDirection(
            name="注入测试",
            bg="#fff; background:url(https://evil.example/a.png)",
            surface="#ffffff",
            ink="#111111",
            muted="#555555",
            accent="#2244aa",
        )

    # parse_art_direction safely neutralizes individual bad/injected colors & infers mode from bg.
    sanitized = themes.parse_art_direction(
        {
            "name": "丝路敦煌暖金卷轴",
            "mood": "温润宣纸与朱砂印章",
            "bg": "#081826",
            "surface": "javascript:alert(1);url(https://evil.example/x)",
            "ink": "not-a-hex",
            "muted": "#abc",
            "accent": "#ff6b4a",
            "palette": ["#f59e0b", "url(https://evil.example)", "#2dd4bf"],
            "typography": "衬线",
            "motif": "温润宣纸与朱砂边线",
        }
    )
    assert sanitized is not None
    assert sanitized.mode == "dark"  # inferred from dark bg when mode omitted
    assert sanitized.typography == "serif"
    assert themes.normalize_hex(sanitized.surface) is not None
    assert themes.normalize_hex(sanitized.ink) is not None
    assert sanitized.muted == "#aabbcc"
    assert sanitized.palette == ("#f59e0b", "#2dd4bf")

    compiled = themes.compile_art_direction(sanitized)
    combined_css = (
        themes.slide_tokens_css(compiled)
        + "\n"
        + themes.anim_tokens_css(compiled)
        + "\n"
        + themes.theme_tokens_css(compiled)
    )
    for forbidden in ("javascript:", "https://", "evil.example", "url("):
        assert forbidden not in combined_css.casefold()

    assert themes.parse_art_direction({}) is None
    assert themes.parse_art_direction("not-a-dict") is None

    # Learner & PageSpec accept both "art_direction" and alias "design", preserving on page split.
    learner_alias = module.Learner.model_validate(
        {
            "audience": "大学生",
            "known": "基础微积分",
            "style": "framework",
            "design": {
                "name": "梯度地形等高线实验室",
                "mood": "建筑素描纸配等高线与朱砂路径",
                "mode": "light",
                "bg": "#f6f2e9",
                "surface": "#fffdf8",
                "ink": "#1f242d",
                "muted": "#596270",
                "accent": "#c2410c",
                "palette": ["#0f766e", "#1d4ed8"],
                "typography": "mono",
                "motif": "地形等高线与细坐标",
            },
        }
    )
    assert learner_alias.art_direction is not None
    assert learner_alias.art_direction.name == "梯度地形等高线实验室"

    page_alias = module.parse_page(
        {
            "title": "设计别名分页测试",
            "layout": "points",
            "design": learner_alias.art_direction.model_dump(mode="json"),
            "points": [
                {"text": f"要点 {idx}", "say": f"这是第 {idx} 条讲解。"} for idx in range(1, 7)
            ],
        }
    )
    assert page_alias.art_direction is not None
    parts = page_alias.pages()
    assert len(parts) == 2
    assert all(
        part.art_direction is not None and part.art_direction.name == "梯度地形等高线实验室"
        for part in parts
    )


@pytest.mark.parametrize(
    "raw_art",
    [
        {
            "name": "深海生物发光图鉴",
            "mood": "幽深海渊搭配荧光青与珊瑚红",
            "mode": "dark",
            "bg": "#061826",
            "surface": "#0d2638",
            "ink": "#e6f7ff",
            "muted": "#8cb8cc",
            "accent": "#00e5ff",
            "palette": ["#ff6b6b", "#5eead4", "#fbbf24"],
            "typography": "rounded",
            "motif": "水彩波纹与生物荧光微粒",
        },
        {
            "name": "低对比浅色灾难调色盘",
            "mood": "故意提供白底黄字测试自动 WCAG AA 修复",
            "mode": "light",
            "bg": "#ffffff",
            "surface": "#fdfdfd",
            "ink": "#ffee55",
            "muted": "#e5e5e5",
            "accent": "#ffff00",
            "palette": ["#ffe066", "#d9f99d"],
            "typography": "serif",
            "motif": "温润宣纸与朱砂边线",
        },
        {
            "name": "低对比深色灾难调色盘",
            "mood": "故意提供黑底黑字测试自动 WCAG AA 修复",
            "mode": "dark",
            "bg": "#0a0d14",
            "surface": "#0a0d14",
            "ink": "#0f1218",
            "muted": "#1e222b",
            "accent": "#0d1b3e",
            "palette": ["#112244", "#221133"],
            "typography": "mono",
            "motif": "地形等高线与细坐标",
        },
        {
            "name": "极性反转深色测试",
            "mood": "深色模式但误填白色背景",
            "mode": "dark",
            "bg": "#ffffff",
            "surface": "#f4f4f5",
            "ink": "#111111",
            "muted": "#555555",
            "accent": "#2563eb",
            "palette": ["#16a34a", "#dc2626"],
            "typography": "sans",
            "motif": "柔和渐变氛围",
        },
        {
            "name": "极性反转浅色测试",
            "mood": "浅色模式但误填纯黑背景",
            "mode": "light",
            "bg": "#05070c",
            "surface": "#0f172a",
            "ink": "#f8fafc",
            "muted": "#cbd5e1",
            "accent": "#38bdf8",
            "palette": ["#a78bfa", "#34d399"],
            "typography": "sans",
            "motif": "柔和渐变氛围",
        },
    ],
)
def test_compile_art_direction_enforces_wcag_aa_contrast_and_complete_tokens(
    raw_art: dict[str, Any],
) -> None:
    themes = themes_module()
    art = themes.parse_art_direction(raw_art)
    assert art is not None
    spec = themes.compile_art_direction(art)
    assert spec.name == "custom"
    assert spec.polarity == raw_art["mode"]
    assert spec.art_direction is not None

    sv = spec.slide_vars
    av = spec.anim_vars
    slide_css = themes.slide_tokens_css(spec)
    anim_css = themes.anim_tokens_css(spec)
    for token in REQUIRED_SLIDE_VARS:
        assert token in sv and sv[token].strip()
        assert f"{token}:" in slide_css
    for token in REQUIRED_ANIM_VARS:
        assert token in av and av[token].strip()
        assert f"{token}:" in anim_css
    assert "--color-accent-ink" in av

    bg = sv["--bg"]
    card = sv["--card"]
    surface_alt = sv["--surface-alt"]
    code_bg = sv["--code-bg"]
    anim_surface = av["--color-surface"]
    anim_surface_2 = av["--color-surface-2"]
    pairs = (
        ("ink/bg", sv["--ink"], bg),
        ("muted/bg", sv["--muted"], bg),
        ("ink/card", sv["--ink"], card),
        ("muted/card", sv["--muted"], card),
        ("accent/card", sv["--accent"], card),
        ("accent-ink/accent", sv["--accent-ink"], sv["--accent"]),
        ("ok/card", sv["--ok"], card),
        ("err/card", sv["--err"], card),
        ("warn/card", sv["--warn"], card),
        ("series-1/card", sv["--series-1"], card),
        ("series-2/card", sv["--series-2"], card),
        ("series-3/card", sv["--series-3"], card),
        ("series-4/card", sv["--series-4"], card),
        ("series-1/surface-alt", sv["--series-1"], surface_alt),
        ("series-2/surface-alt", sv["--series-2"], surface_alt),
        ("series-3/surface-alt", sv["--series-3"], surface_alt),
        ("series-4/surface-alt", sv["--series-4"], surface_alt),
        ("code-ink/code-bg", sv["--code-ink"], code_bg),
        ("code-kw/code-bg", sv["--code-kw"], code_bg),
        ("code-str/code-bg", sv["--code-str"], code_bg),
        ("code-num/code-bg", sv["--code-num"], code_bg),
        ("code-com/code-bg", sv["--code-com"], code_bg),
        ("anim-text/surface", av["--color-text"], anim_surface),
        ("anim-soft/surface", av["--color-text-soft"], anim_surface),
        ("anim-faint/surface", av["--color-text-faint"], anim_surface),
        ("anim-accent/surface", av["--color-accent"], anim_surface),
        ("anim-accent-ink/accent", av["--color-accent-ink"], av["--color-accent"]),
        ("anim-ok/surface", av["--color-ok"], anim_surface),
        ("anim-err/surface", av["--color-err"], anim_surface),
        ("anim-warn/surface", av["--color-warn"], anim_surface),
        ("anim-warn/surface-2", av["--color-warn"], anim_surface_2),
        ("anim-mem/surface", av["--color-mem"], anim_surface),
    )
    for label, fg, surface in pairs:
        ratio = _wcag_contrast_ratio(fg, surface)
        assert ratio >= 4.5, f"{art.name} {label} ({fg} on {surface}) contrast {ratio:.2f} < 4.5"

    for kind in ("figure", "demo", "animate", "canvas"):
        brief = themes.worker_brief(spec, kind=kind)  # type: ignore[arg-type]
        assert art.name in brief
        assert art.mode in brief.casefold()
        if art.motif:
            assert art.motif in brief


def test_render_slide_custom_art_direction_renders_cover_eyebrow_and_persists_metadata() -> None:
    module = lecture_module()
    slide_css = (SKILL_DIR / "materials" / "slide.css").read_text(encoding="utf-8")
    art = {
        "name": "丝路敦煌暖金卷轴",
        "mood": "温润宣纸底色与朱砂边线，像古籍绘卷展开历史脉络",
        "mode": "light",
        "bg": "#f6efe2",
        "surface": "#fffcf6",
        "ink": "#2b1d12",
        "muted": "#6c5643",
        "accent": "#b5331d",
        "palette": ["#1f6a6b", "#b87a1e", "#5b3f82"],
        "typography": "serif",
        "motif": "温润宣纸与朱砂边线",
    }
    cover = module.parse_page(
        {
            "title": "丝绸之路的商贸网络",
            "layout": "title",
            "sub": "从长安到地中海的文明走廊",
            "say": "今天我们一起沿着丝绸之路，看看东西方如何互通有无。",
            "learner": {
                "audience": "初中生",
                "known": "知道张骞出使西域",
                "style": "framework",
                "art_direction": art,
            },
        }
    )
    rendered = module.render_slide(cover, number=1, style=slide_css, runtime="")
    markup = rendered.split('<script type="application/json"', 1)[0]
    assert 'data-theme="custom"' in markup
    assert 'data-mode="light"' in markup
    assert 'data-typography="serif"' in markup
    assert '<p class="lec-eyebrow">丝路敦煌暖金卷轴</p>' in markup
    assert "--bg:#f6efe2" in rendered
    assert "--accent:#b5331d" in rendered
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in rendered.casefold()

    script = module.lecture_script(rendered)
    assert script is not None
    assert script["learner"]["art_direction"]["name"] == "丝路敦煌暖金卷轴"
    assert script["learner"]["art_direction"]["bg"] == "#f6efe2"
    source = module.lecture_source(rendered)
    assert source is not None
    assert source["art_direction"]["name"] == "丝路敦煌暖金卷轴"

    # Drawn charts under custom art_direction inherit the custom palette without blackboard hexes.
    plot_spec = module.parse_page(DRAWN_PAGES["plot"] | {"art_direction": art})
    plot_html = module.render_slide(plot_spec, number=2, style=slide_css, runtime="")
    assert 'data-theme="custom"' in plot_html.split("<style>", 1)[0]
    assert "--bg:#f6efe2" in plot_html
    assert "var(--series-1)" in plot_html
    for legacy in BLACKBOARD_HEXES:
        assert legacy not in plot_html.casefold()


async def test_workflow_custom_art_direction_inheritance_canvas_tokens_and_single_page_override(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    ocean_art = {
        "name": "深海生物发光图鉴",
        "mood": "幽暗海渊底色配合发光青与珊瑚红，突出深海生态分层",
        "mode": "dark",
        "bg": "#061826",
        "surface": "#0d2638",
        "ink": "#e6f7ff",
        "muted": "#8cb8cc",
        "accent": "#00e5ff",
        "palette": ["#ff6b6b", "#5eead4", "#fbbf24"],
        "typography": "rounded",
        "motif": "水彩波纹与生物荧光微粒",
    }
    canvas_fragment = (
        '<section style="padding:40px">'
        '<header data-step="0"><h1>深海发光带剖面</h1></header>'
        '<svg viewBox="0 0 800 400"><rect x="40" y="40" width="720" height="320" '
        'rx="20" fill="var(--card)" stroke="var(--accent)"/>'
        '<circle data-step="1" cx="260" cy="200" r="60" fill="var(--series-1)"/>'
        '<text x="360" y="210" fill="var(--ink)">生物荧光在两百米以下成为主要光源</text>'
        "</svg></section>"
    )
    turn1 = _planned(
        {
            "learner": {
                "audience": "小学六年级",
                "known": "喜欢海洋纪录片",
                "style": "popular",
                "gaps": [],
                "design": ocean_art,
            }
        },
        {
            "page": {
                "title": "深海奇观之旅",
                "layout": "title",
                "sub": "两百米以下的发光世界",
                "say": "今天我们潜入深海，看看没有阳光的世界怎么发光。",
            }
        },
        {
            "page": {
                "title": "阳光消失的海洋分层",
                "layout": "canvas",
                "say": "从海面往下每深两百米，光线和生物都会大变样。",
                "canvas": {
                    "brief": (
                        "全页深海垂直剖面场景图，展示表层阳光区、暮光带与午夜发光带的"
                        "光线衰减与典型发光生物"
                    ),
                    "interactive": False,
                },
                "points": [
                    {"text": "两百米以下进入暮光带", "say": "阳光很快被海水吸收，世界变暗。"}
                ],
            }
        },
        {
            "page": {
                "title": "荧光蛋白反应流程",
                "layout": "points",
                "points": [
                    {
                        "text": "荧光素与氧结合发光",
                        "say": "酶催化反应几乎不产热。",
                        "values": {"e": "发光"},
                    }
                ],
                "scene": {"boxes": [{"id": "e", "name": "荧光素", "value": "静息"}]},
            }
        },
    )
    turn2 = _planned(
        {
            "page": {
                "title": "深海热泉生态",
                "layout": "points",
                "points": [{"text": "靠化能合成维生", "say": "热泉细菌利用硫化物产生能量。"}],
            }
        }
    )
    turn3 = _planned(
        {
            "page": {
                "title": "黑板算水压公式",
                "layout": "points",
                "theme": "chalkboard",
                "points": [{"text": "每下潜十米增压一大气压", "say": "水深越深，压强线性增大。"}],
            }
        }
    )
    model = ScriptedModel([turn1, [assistant_message(canvas_fragment)], turn2, turn3])
    agent = lecture_agent(tmp_path, model=model)
    wf = module.LectureWorkflow()

    async for _ in wf.run(WorkflowContext(agent, "我六年级，直接给我讲讲深海生物发光")):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error

    # Page 0 cover: fast-path, zero workers, custom eyebrow + persisted learner art_direction.
    p0_before = item_source(agent, 0, "slide")
    assert 'data-theme="custom"' in p0_before.split("<style>", 1)[0]
    assert '<p class="lec-eyebrow">深海生物发光图鉴</p>' in p0_before
    assert "--bg:#061826" in p0_before
    p0_script = module.lecture_script(p0_before)
    assert p0_script is not None
    assert p0_script["learner"]["art_direction"]["name"] == "深海生物发光图鉴"

    # Page 1 canvas worker received bespoke art_direction brief and compiled custom CSS tokens.
    worker_prompt = json.dumps(model.calls[1].input, ensure_ascii=False, default=str)
    assert "深海生物发光图鉴" in worker_prompt
    assert "水彩波纹与生物荧光微粒" in worker_prompt
    assert "#061826" in worker_prompt
    p1_canvas_before = item_source(agent, 1, "canvas")
    assert "--bg:#061826" in p1_canvas_before
    assert "--color-bg:#061826" in p1_canvas_before

    # Page 2 scene inherits custom art_direction tokens.
    p2_scene_before = item_source(agent, 2, "demo")
    assert "--color-bg:#061826" in p2_scene_before
    assert "--color-accent:#00e5ff" in p2_scene_before

    taught_art = module._taught_art_direction(agent)
    assert taught_art is not None and taught_art.name == "深海生物发光图鉴"
    assert module._taught_theme(agent) is None

    # Turn 2 follow-up without explicit theme inherits custom art_direction.
    async for _ in wf.run(
        WorkflowContext(agent, "追问（学习者在讲到《荧光蛋白反应流程》这一页时提出）：深海热泉呢")
    ):
        pass
    prompt_turn2 = (model.calls[2].system_instructions or "") + json.dumps(
        model.calls[2].input, ensure_ascii=False, default=str
    )
    assert "深海生物发光图鉴" in prompt_turn2
    p3_before = item_source(agent, 3, "slide")
    assert 'data-theme="custom"' in p3_before.split("<style>", 1)[0]
    assert "--bg:#061826" in p3_before

    # Turn 3 explicit single-page theme="chalkboard" overrides art_direction for that page only.
    async for _ in wf.run(
        WorkflowContext(
            agent,
            "追问（学习者在讲到《深海热泉生态》这一页时提出）：用黑板风补一页算水压",
        )
    ):
        pass
    p4_slide = item_source(agent, 4, "slide")
    assert 'data-theme="chalkboard"' in p4_slide.split("<style>", 1)[0]
    assert "--bg:#1d3a30" in p4_slide
    # Previously narrated pages remain untouched in custom ocean art direction.
    assert item_source(agent, 0, "slide") == p0_before
    assert item_source(agent, 1, "canvas") == p1_canvas_before
    assert item_source(agent, 2, "demo") == p2_scene_before
    assert item_source(agent, 3, "slide") == p3_before
    assert module._taught_theme(agent) == "chalkboard"
    assert module._taught_art_direction(agent) is None
    model.assert_complete()


async def test_short_supplement_inherits_custom_art_direction_across_contexts(
    tmp_path: Path,
) -> None:
    from google.protobuf.json_format import MessageToDict
    from interax_live_lecture.artifacts import (
        course_art_direction,
        course_theme,
        narration_artifact,
        page_views,
    )
    from interax_live_lecture.material import designed

    from interax_work.status_view import StatusSnapshot

    module = lecture_module()
    dunhuang_art = {
        "name": "丝路敦煌暖金卷轴",
        "mood": "温润宣纸与朱砂印章",
        "mode": "light",
        "bg": "#f6efe2",
        "surface": "#fffcf6",
        "ink": "#2b1d12",
        "muted": "#6c5643",
        "accent": "#b5331d",
        "palette": ["#1f6a6b", "#b87a1e"],
        "typography": "serif",
        "motif": "温润宣纸与朱砂边线",
    }
    main_model = ScriptedModel(
        [
            _planned(
                {
                    "learner": {
                        "audience": "高中生",
                        "known": "学过古代史",
                        "style": "framework",
                        "art_direction": dunhuang_art,
                    }
                },
                {
                    "page": {
                        "title": "敦煌壁画艺术",
                        "layout": "title",
                        "sub": "千年石窟色彩密码",
                        "say": "一起走进敦煌石窟。",
                    }
                },
                {
                    "page": {
                        "title": "青金石颜料",
                        "layout": "points",
                        "points": [
                            {"text": "来自阿富汗的矿物蓝", "say": "青金石经丝路传入河西走廊。"}
                        ],
                    }
                },
            )
        ]
    )
    main_agent = lecture_agent(tmp_path / "main", model=main_model)
    wf = module.LectureWorkflow()
    async for _ in wf.run(WorkflowContext(main_agent, "我高二，直接讲敦煌壁画")):
        pass

    doc = main_agent.read_status()
    rb_content = {
        rev.html_path: (main_agent.workspace_root / rev.html_path).read_text(encoding="utf-8")
        for item in doc.renderboard.items
        for rev in item.revisions
    }
    snapshot = StatusSnapshot.from_document(doc, renderboard_content=rb_content)
    detected_art = course_art_direction(snapshot)
    assert detected_art is not None and detected_art.name == "丝路敦煌暖金卷轴"
    assert course_theme(snapshot) is None

    artifact = narration_artifact(
        "sess-custom",
        [],
        complete=True,
        pages=page_views(snapshot),
        theme=course_theme(snapshot),
        art_direction=detected_art,
    )
    payload = MessageToDict(artifact.parts[0].data)
    assert payload["courseArtDirection"]["name"] == "丝路敦煌暖金卷轴"
    assert "courseTheme" not in payload

    # Independent short supplement carrying 【设计】...【设计结束】 inherits custom art_direction.
    supp_model = ScriptedModel(
        [
            _planned(
                {
                    "page": {
                        "title": "飞天飘带技法",
                        "layout": "points",
                        "points": [{"text": "铁线描勾勒动感", "say": "画家用流畅曲线表现腾空感。"}],
                    }
                }
            )
        ]
    )
    supp_agent = lecture_agent(tmp_path / "supp", model=supp_model)
    art_marker = designed(detected_art.model_dump(mode="json"))
    supp_goal = f"【简短补充】讲讲飞天壁画的线条技法{art_marker}"
    async for _ in wf.run(WorkflowContext(supp_agent, supp_goal)):
        pass
    assert supp_agent.read_status().run_state == "completed", supp_agent.read_status().run_error
    supp_slide = item_source(supp_agent, 0, "slide")
    assert 'data-theme="custom"' in supp_slide.split("<style>", 1)[0]
    assert "--bg:#f6efe2" in supp_slide
    main_model.assert_complete()
    supp_model.assert_complete()


@pytest.mark.parametrize(
    ("compact_raw", "expected_mode"),
    [
        (
            {
                "name": "深海生物发光图鉴",
                "mode": "dark",
                "bg": "#061826",
                "accent": "#00e5ff",
                "palette": ["#ff6b6b", "#5eead4"],
                "typography": "rounded",
                "motif": "水彩波纹与生物荧光微粒",
                "mood": "幽暗海渊配发光荧光色",
            },
            "dark",
        ),
        (
            {
                "name": "丝路敦煌暖金卷轴",
                "mode": "light",
                "bg": "#f6efe2",
                "accent": "#b5331d",
                "palette": ["#1f6a6b", "#b87a1e"],
                "typography": "serif",
                "motif": "温润宣纸与朱砂边线",
            },
            "light",
        ),
        (
            {
                "name": "极简自动推断暗房",
                "bg": "#0c1322",
                "accent": "#38bdf8",
                "palette": ["#f59e0b"],
                "typography": "mono",
                "motif": "等高线与细坐标",
            },
            "dark",
        ),
        (
            {
                "name": "极简亮底高对比",
                "mode": "light",
                "bg": "#ffffff",
                "accent": "#ffff00",
                "typography": "sans",
            },
            "light",
        ),
    ],
)
def test_compact_art_direction_omitting_derivable_slots_compiles_to_wcag_aa(
    compact_raw: dict[str, Any],
    expected_mode: str,
) -> None:
    from pydantic import ValidationError

    themes = themes_module()
    # Direct ArtDirection and parse_art_direction both derive surface/ink/muted cleanly.
    direct = themes.ArtDirection.model_validate(compact_raw)
    parsed = themes.parse_art_direction(compact_raw)
    assert parsed is not None
    assert direct.mode == expected_mode
    assert parsed.mode == expected_mode
    for instance in (direct, parsed):
        assert themes.normalize_hex(instance.surface) is not None
        assert themes.normalize_hex(instance.ink) is not None
        assert themes.normalize_hex(instance.muted) is not None

        spec = themes.compile_art_direction(instance)
        assert spec.name == "custom"
        assert spec.polarity == expected_mode
        sv = spec.slide_vars
        av = spec.anim_vars
        bg = sv["--bg"]
        card = sv["--card"]
        surface_alt = sv["--surface-alt"]
        code_bg = sv["--code-bg"]
        anim_surface = av["--color-surface"]
        anim_surface_2 = av["--color-surface-2"]
        pairs = (
            ("ink/bg", sv["--ink"], bg),
            ("muted/bg", sv["--muted"], bg),
            ("ink/card", sv["--ink"], card),
            ("muted/card", sv["--muted"], card),
            ("accent/card", sv["--accent"], card),
            ("accent-ink/accent", sv["--accent-ink"], sv["--accent"]),
            ("ok/card", sv["--ok"], card),
            ("err/card", sv["--err"], card),
            ("warn/card", sv["--warn"], card),
            ("series-1/card", sv["--series-1"], card),
            ("series-2/card", sv["--series-2"], card),
            ("series-3/card", sv["--series-3"], card),
            ("series-4/card", sv["--series-4"], card),
            ("series-1/surface-alt", sv["--series-1"], surface_alt),
            ("series-2/surface-alt", sv["--series-2"], surface_alt),
            ("code-ink/code-bg", sv["--code-ink"], code_bg),
            ("anim-text/surface", av["--color-text"], anim_surface),
            ("anim-soft/surface", av["--color-text-soft"], anim_surface),
            ("anim-faint/surface", av["--color-text-faint"], anim_surface),
            ("anim-accent/surface", av["--color-accent"], anim_surface),
            ("anim-warn/surface-2", av["--color-warn"], anim_surface_2),
        )
        for label, fg, surface in pairs:
            ratio = _wcag_contrast_ratio(fg, surface)
            assert ratio >= 4.5, f"{instance.name} {label} ({fg} on {surface}) contrast {ratio:.2f}"

    # Direct ArtDirection still rejects explicit malformed optional hex values.
    with pytest.raises(ValidationError):
        themes.ArtDirection(
            name="非法显式色值",
            mode="light",
            bg="#f7f5f0",
            surface="url(https://evil.example/bg.png)",
            accent="#2557b8",
        )


@pytest.mark.parametrize(
    ("raw", "expected_mode"),
    [
        (
            {
                "name": "纯白黑墨紧凑主题",
                "bg": "#ffffff",
                "accent": "#000000",
                "palette": ["#000000", "#111111"],
            },
            "light",
        ),
        (
            {
                "name": "单色纯黑零色盘",
                "bg": "#ffffff",
                "accent": "#000000",
                "palette": [],
            },
            "light",
        ),
        (
            {
                "name": "纯黑底纯白强调色",
                "bg": "#000000",
                "accent": "#ffffff",
                "palette": ["#ffffff", "#808080"],
            },
            "dark",
        ),
    ],
)
def test_compact_theme_black_white_grayscale_short_palette_guarantees_four_series_slots(
    raw: dict[str, object], expected_mode: str
) -> None:
    themes = themes_module()
    parsed = themes.parse_art_direction(raw)
    direct = themes.ArtDirection.model_validate(raw)
    assert parsed is not None
    assert parsed.mode == expected_mode
    assert direct.mode == expected_mode
    for art in (parsed, direct):
        spec = themes.compile_art_direction(art)
        sv = spec.slide_vars
        series = [sv[f"--series-{i}"] for i in range(1, 5)]
        assert len(series) == 4
        assert len(set(series)) == 4
        for slot in series:
            assert themes.normalize_hex(slot) is not None
            for surface in (sv["--bg"], sv["--card"], sv["--surface-alt"]):
                assert _wcag_contrast_ratio(slot, surface) >= 4.5
