from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from test_lecture import item_source, lecture_agent, lecture_module, plan_items

from interax_work import StatusDocument, WorkflowContext
from interax_work.testing import ScriptedModel, assistant_message

APP_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = APP_ROOT / "skills" / "live-lecture"
SLIDE_CSS_PATH = SKILL_DIR / "materials" / "slide.css"
STEP_ATTR = re.compile(r'data-step="(\d+)"')
BLACKBOARD_HEXES = ("#1d3a30", "#254a3d", "#f6d66b", "#26493d", "#17302a", "#12261f")
ALL_THEMES = ("editorial", "storybook", "blueprint", "studio", "chalkboard")


def current_slide_css() -> str:
    return SLIDE_CSS_PATH.read_text(encoding="utf-8")


CARDS_PAGE_3: dict[str, Any] = {
    "title": "机器学习三范式",
    "layout": "cards",
    "say": "我们把机器学习拆成三种最常见的范式来对比。",
    "cards": [
        {
            "tag": "有标签",
            "title": "监督学习",
            "body": "给模型输入和标准答案，让它学会从特征预测目标，如分类和回归。",
            "say": "监督学习就像老师带着做题，每道题都有标准答案。",
        },
        {
            "tag": "无标签",
            "title": "无监督学习",
            "body": "只给原始数据，不给答案，让模型自己发现聚类结构和低维规律。",
            "say": "无监督学习没有标准答案，全靠模型自己把相似的样本归成一类。",
        },
        {
            "tag": "奖惩驱动",
            "title": "强化学习",
            "body": "智能体在环境里试错，通过累计奖励 $R_t$ 不断改进决策策略。",
            "say": "强化学习像学骑自行车，靠环境给的奖励和惩罚慢慢学会最优动作。",
        },
    ],
}


def step_numbers(rendered: str) -> list[int]:
    """Return every data-step integer present in the rendered slide markup."""
    markup = rendered.split('<script type="application/json"', 1)[0]
    return [int(value) for value in STEP_ATTR.findall(markup)]


def test_cards_parse_render_grid_classes_and_step_alignment() -> None:
    module = lecture_module()
    for count in (2, 3, 4):
        cards = [
            {
                "tag": f"维度{idx}",
                "title": f"核心概念 {idx}",
                "body": f"这是第 {idx} 张卡片的简明说明，用来展示网格排布。",
                "say": f"现在来看第 {idx} 张卡片讲的核心概念。",
            }
            for idx in range(1, count + 1)
        ]
        page = dict(CARDS_PAGE_3, cards=cards)
        spec = module.parse_page(page)
        assert spec.layout == "cards"
        assert len(spec.cards) == count
        assert spec.figure_slot() is None
        assert len(spec.narration()) == count + 1
        assert "核心概念 1" in spec.summary()

        rendered = module.render_slide(spec, number=2, style=current_slide_css(), runtime="")
        markup = rendered.split('<script type="application/json"', 1)[0]
        assert "lec-cards" in markup
        assert f"cards-n{count}" in markup
        assert step_numbers(rendered) == list(range(count + 1))

        script = module.lecture_script(rendered)
        assert script is not None
        assert [entry["say"] for entry in script["steps"]] == list(spec.narration())

    # Optional tag may be omitted cleanly and inline math renders inside body.
    no_tag_cards = [
        {"title": "概念甲", "body": "公式 $a^2+b^2=c^2$ 很清晰。", "say": "先看概念甲。"},
        {"title": "概念乙", "body": "没有标签也照常渲染。", "say": "再看概念乙。"},
    ]
    spec = module.parse_page(
        {"title": "双卡测试", "layout": "cards", "say": "看两张卡。", "cards": no_tag_cards}
    )
    rendered = module.render_slide(spec, number=2, style=current_slide_css(), runtime="")
    markup = rendered.split('<script type="application/json"', 1)[0]
    assert "card-tag" not in markup
    assert "lec-cards" in markup and "cards-n2" in markup


def test_cards_validation_and_repair_fallback_and_clipping() -> None:
    module = lecture_module()

    # parse_page rejects too few cards, too many cards, or overlong fields.
    with pytest.raises(ValueError, match="cards"):
        module.parse_page(dict(CARDS_PAGE_3, cards=CARDS_PAGE_3["cards"][:1]))
    with pytest.raises(ValueError, match="cards"):
        module.parse_page(
            dict(CARDS_PAGE_3, cards=[*CARDS_PAGE_3["cards"], *CARDS_PAGE_3["cards"][:2]])
        )
    with pytest.raises(ValueError, match="28"):
        module.parse_page(
            dict(
                CARDS_PAGE_3,
                cards=[
                    {**CARDS_PAGE_3["cards"][0], "title": "超" * 29},
                    CARDS_PAGE_3["cards"][1],
                ],
            )
        )
    with pytest.raises(ValueError, match="90"):
        module.parse_page(
            dict(
                CARDS_PAGE_3,
                cards=[
                    {**CARDS_PAGE_3["cards"][0], "body": "字" * 91},
                    CARDS_PAGE_3["cards"][1],
                ],
            )
        )
    with pytest.raises(ValueError, match="12"):
        module.parse_page(
            dict(
                CARDS_PAGE_3,
                cards=[
                    {**CARDS_PAGE_3["cards"][0], "tag": "标" * 13},
                    CARDS_PAGE_3["cards"][1],
                ],
            )
        )

    # usable_page clips overlong fields and trims 5 cards to 4.
    repaired = module.usable_page(
        {
            "title": "裁剪卡片测试",
            "layout": "cards",
            "cards": [
                {
                    "tag": "标" * 18,
                    "title": "题" * 35,
                    "body": "文" * 110,
                    "say": f"这是第 {idx} 张卡片。",
                }
                for idx in range(1, 6)
            ],
        }
    )
    assert repaired is not None
    assert repaired.layout == "cards"
    assert len(repaired.cards) == 4
    assert repaired.cards[0].tag is not None and len(repaired.cards[0].tag) <= 12
    assert len(repaired.cards[0].title) <= 28
    assert len(repaired.cards[0].body) <= 90

    # Missing required cards with points present falls back gracefully to points layout.
    degraded = module.usable_page(
        {
            "title": "卡片降级为要点",
            "layout": "cards",
            "points": [
                {"text": "要点一", "say": "这是第一条要点。"},
                {"text": "要点二", "say": "这是第二条要点。"},
            ],
        }
    )
    assert degraded is not None
    assert degraded.layout == "points"
    assert len(degraded.points) == 2

    # normalize_record produces a single fast-path slide item with RECORD_SCHEMA support.
    records = module.normalize_record({"page": CARDS_PAGE_3}, StatusDocument(session_id="cards"))
    (slide,) = plan_items(records)
    assert slide["kind"] == "slide"
    assert json.loads(slide["instruction"])["layout"] == "cards"
    assert "cards_page" in module.RECORD_SCHEMA


def _timeline_events(count: int) -> list[dict[str, Any]]:
    return [
        {
            "label": f"阶段 {idx}",
            "title": f"关键里程碑 {idx}",
            "detail": f"这是第 {idx} 个演进节点的简明说明，交代核心突破。",
            "say": f"来到第 {idx} 个阶段，这一步推动了关键转变。",
        }
        for idx in range(1, count + 1)
    ]


def test_timeline_parse_render_axis_orientation_and_step_alignment() -> None:
    module = lecture_module()
    for count, axis_class in (
        (3, "timeline-h"),
        (4, "timeline-h"),
        (5, "timeline-v"),
        (6, "timeline-v"),
    ):
        spec = module.parse_page(
            {
                "title": "互联网协议演进",
                "layout": "timeline",
                "say": "我们沿着时间轴看协议的演变。",
                "events": _timeline_events(count),
            }
        )
        assert spec.layout == "timeline"
        assert len(spec.events) == count
        assert spec.figure_slot() is None
        assert len(spec.narration()) == count + 1
        assert "阶段 1" in spec.summary() and "关键里程碑 1" in spec.summary()

        rendered = module.render_slide(spec, number=3, style=current_slide_css(), runtime="")
        markup = rendered.split('<script type="application/json"', 1)[0]
        assert "lec-timeline" in markup
        assert axis_class in markup
        assert f"timeline-n{count}" in markup
        assert step_numbers(rendered) == list(range(count + 1))

        script = module.lecture_script(rendered)
        assert script is not None
        assert [entry["say"] for entry in script["steps"]] == list(spec.narration())


def test_timeline_validation_and_repair_fallback_and_clipping() -> None:
    module = lecture_module()

    # parse_page enforces 3..6 events and field length limits.
    with pytest.raises(ValueError, match="events"):
        module.parse_page(
            {"title": "事件不足", "layout": "timeline", "events": _timeline_events(2)}
        )
    with pytest.raises(ValueError, match="events"):
        module.parse_page(
            {"title": "事件过多", "layout": "timeline", "events": _timeline_events(7)}
        )
    with pytest.raises(ValueError, match="16"):
        bad = _timeline_events(3)
        bad[0]["label"] = "年" * 17
        module.parse_page({"title": "标签过长", "layout": "timeline", "events": bad})
    with pytest.raises(ValueError, match="28"):
        bad = _timeline_events(3)
        bad[0]["title"] = "题" * 29
        module.parse_page({"title": "标题过长", "layout": "timeline", "events": bad})
    with pytest.raises(ValueError, match="72"):
        bad = _timeline_events(3)
        bad[0]["detail"] = "详" * 73
        module.parse_page({"title": "说明过长", "layout": "timeline", "events": bad})

    # usable_page clips overlong fields and trims 7 events to 6.
    oversized = [
        {
            "label": "期" * 22,
            "title": "题" * 36,
            "detail": "述" * 95,
            "say": f"第 {idx} 个阶段很关键。",
        }
        for idx in range(1, 8)
    ]
    repaired = module.usable_page(
        {"title": "裁剪时间轴", "layout": "timeline", "events": oversized}
    )
    assert repaired is not None
    assert repaired.layout == "timeline"
    assert len(repaired.events) == 6
    assert len(repaired.events[0].label) <= 16
    assert len(repaired.events[0].title) <= 28
    assert len(repaired.events[0].detail) <= 72

    # Missing or insufficient events with points falls back to points layout.
    degraded = module.usable_page(
        {
            "title": "时间轴降级",
            "layout": "timeline",
            "events": _timeline_events(2),
            "points": [
                {"text": "第一阶段", "say": "先看第一阶段。"},
                {"text": "第二阶段", "say": "再看第二阶段。"},
            ],
        }
    )
    assert degraded is not None
    assert degraded.layout == "points"
    assert len(degraded.points) == 2

    records = module.normalize_record(
        {"page": {"title": "时间轴入队", "layout": "timeline", "events": _timeline_events(3)}},
        StatusDocument(session_id="timeline"),
    )
    (slide,) = plan_items(records)
    assert slide["kind"] == "slide"
    assert json.loads(slide["instruction"])["layout"] == "timeline"
    assert "timeline_page" in module.RECORD_SCHEMA


CALLOUT_PAGE: dict[str, Any] = {
    "title": "能量守恒的核心结论",
    "layout": "callout",
    "say": "把前面所有实验收束成一句最关键的话。",
    "callout": {
        "kicker": "核心规律",
        "headline": "能量既不会凭空产生，也不会凭空消失",
        "detail": "它只会从一种形式转化为另一种形式，或者从一个物体转移到另一个物体。",
        "say": "记住这条铁律：宇宙里能量的总账永远守恒，只是换了马甲出现。",
    },
    "points": [
        {"text": "动能与势能可互相转化", "say": "高处落下的球把重力势能换成了动能。"},
        {"text": "摩擦生热并非能量消失", "say": "刹车停下来并不是能量没了，而是变成了热能。"},
    ],
}


def test_callout_parse_render_with_and_without_support_points() -> None:
    module = lecture_module()

    # With 2 support points: step 1 is callout, steps 2..3 are points.
    spec = module.parse_page(CALLOUT_PAGE)
    assert spec.layout == "callout"
    assert spec.callout is not None
    assert spec.figure_slot() is None
    assert len(spec.narration()) == 4
    assert spec.narration()[1] == CALLOUT_PAGE["callout"]["say"]
    assert spec.narration()[2] == CALLOUT_PAGE["points"][0]["say"]
    assert "核心规律" in spec.summary() and "能量既不会凭空产生" in spec.summary()

    rendered = module.render_slide(spec, number=4, style=current_slide_css(), runtime="")
    markup = rendered.split('<script type="application/json"', 1)[0]
    assert "lec-callout" in markup
    assert 'class="callout-hero" data-step="1"' in markup
    assert "callout-kicker" in markup and "callout-detail" in markup
    assert "callout-supports callout-s2" in markup
    assert step_numbers(rendered) == [0, 1, 2, 3]
    script = module.lecture_script(rendered)
    assert script is not None
    assert [entry["say"] for entry in script["steps"]] == list(spec.narration())

    # Standalone callout with no kicker, no detail, and 0 points.
    bare = module.parse_page(
        {
            "title": "一个震撼数字",
            "layout": "callout",
            "callout": {
                "headline": "光在一秒内可以绕地球赤道 7.5 圈",
                "say": "每秒三十万公里听着抽象，换算一下就是一秒绕地球七圈半。",
            },
        }
    )
    rendered_bare = module.render_slide(bare, number=5, style=current_slide_css(), runtime="")
    bare_markup = rendered_bare.split('<script type="application/json"', 1)[0]
    assert "callout-kicker" not in bare_markup
    assert "callout-detail" not in bare_markup
    assert "callout-supports" not in bare_markup
    assert step_numbers(rendered_bare) == [0, 1]

    # More than 3 support points overflow cleanly to a continuation points page.
    overflow = module.parse_page(
        dict(
            CALLOUT_PAGE,
            theme="blueprint",
            points=[
                {"text": f"支撑点 {idx}", "say": f"这是第 {idx} 条支撑。"} for idx in range(1, 5)
            ],
        )
    )
    parts = overflow.pages()
    assert len(parts) == 2
    assert (parts[0].layout, len(parts[0].points), parts[0].theme) == ("callout", 3, "blueprint")
    assert (parts[1].layout, len(parts[1].points), parts[1].theme) == ("points", 1, "blueprint")


def test_callout_validation_and_repair_fallback_and_clipping() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="callout"):
        module.parse_page(
            {
                "title": "缺主宣言",
                "layout": "callout",
                "points": [{"text": "支撑一", "say": "第一条支撑。"}],
            }
        )
    with pytest.raises(ValueError, match="18"):
        module.parse_page(
            dict(
                CALLOUT_PAGE,
                callout={**CALLOUT_PAGE["callout"], "kicker": "签" * 19},
            )
        )
    with pytest.raises(ValueError, match="80"):
        module.parse_page(
            dict(
                CALLOUT_PAGE,
                callout={**CALLOUT_PAGE["callout"], "headline": "论" * 81},
            )
        )
    with pytest.raises(ValueError, match="120"):
        module.parse_page(
            dict(
                CALLOUT_PAGE,
                callout={**CALLOUT_PAGE["callout"], "detail": "详" * 121},
            )
        )

    repaired = module.usable_page(
        {
            "title": "裁剪核心宣言",
            "layout": "callout",
            "callout": {
                "kicker": "标" * 25,
                "headline": "句" * 95,
                "detail": "释" * 140,
                "say": "这是裁剪后依然保留的核心结论。",
            },
        }
    )
    assert repaired is not None
    assert repaired.layout == "callout" and repaired.callout is not None
    assert repaired.callout.kicker is not None and len(repaired.callout.kicker) <= 18
    assert len(repaired.callout.headline) <= 80
    assert repaired.callout.detail is not None and len(repaired.callout.detail) <= 120

    # Missing callout with points present degrades to points layout.
    degraded = module.usable_page(
        {
            "title": "宣言降级",
            "layout": "callout",
            "points": [{"text": "回退要点", "say": "缺少宣言时退化为要点页。"}],
        }
    )
    assert degraded is not None
    assert degraded.layout == "points"
    assert len(degraded.points) == 1

    records = module.normalize_record({"page": CALLOUT_PAGE}, StatusDocument(session_id="callout"))
    (slide,) = plan_items(records)
    assert slide["kind"] == "slide"
    assert json.loads(slide["instruction"])["layout"] == "callout"
    assert "callout_page" in module.RECORD_SCHEMA


SPLIT_TEXT_RIGHT: dict[str, Any] = {
    "title": "经典实验与核心启发",
    "layout": "split",
    "say": "左边看三条观察，右边是实验的原话与细节。",
    "points": [
        {"text": "先观测现象再提出假设", "say": "第一步不是猜答案，而是把反常现象记下来。"},
        {"text": "控制单一变量做对照", "say": "每次只改一个条件，才能确定因果关系。"},
    ],
    "split": {
        "side": "right",
        "heading": "伽利略斜面笔记",
        "quote": "若没有阻力，沿水平面运动的小球会永远保持匀速直线运动。",
        "items": ["光滑铜球沿木槽滚下", "测量不同斜度下的滑行距离"],
        "say": "伽利略把斜面不断放平，用理想实验推翻了力是维持运动原因的旧观念。",
    },
}


def test_split_text_panel_left_and_right_step_and_narration_order() -> None:
    module = lecture_module()

    # side="right" -> points first (steps 1..2), focus panel last (step 3).
    right_spec = module.parse_page(SPLIT_TEXT_RIGHT)
    assert right_spec.layout == "split" and right_spec.split is not None
    assert right_spec.split.side == "right"
    assert right_spec.figure_slot() is None
    assert list(right_spec.narration()) == [
        SPLIT_TEXT_RIGHT["say"],
        SPLIT_TEXT_RIGHT["points"][0]["say"],
        SPLIT_TEXT_RIGHT["points"][1]["say"],
        SPLIT_TEXT_RIGHT["split"]["say"],
    ]
    assert "伽利略斜面笔记" in right_spec.summary() and "控制单一变量做对照" in right_spec.summary()

    right_html = module.render_slide(right_spec, number=6, style=current_slide_css(), runtime="")
    right_markup = right_html.split('<script type="application/json"', 1)[0]
    assert "lec-split" in right_markup and "split-right" in right_markup
    assert right_markup.index("split-points") < right_markup.index("split-panel")
    assert step_numbers(right_html) == [0, 1, 2, 3]
    right_script = module.lecture_script(right_html)
    assert right_script is not None
    assert [entry["say"] for entry in right_script["steps"]] == list(right_spec.narration())

    # side="left" -> focus panel first (step 1), points second (steps 2..3).
    left_page = dict(SPLIT_TEXT_RIGHT, split={**SPLIT_TEXT_RIGHT["split"], "side": "left"})
    left_spec = module.parse_page(left_page)
    assert list(left_spec.narration()) == [
        SPLIT_TEXT_RIGHT["say"],
        SPLIT_TEXT_RIGHT["split"]["say"],
        SPLIT_TEXT_RIGHT["points"][0]["say"],
        SPLIT_TEXT_RIGHT["points"][1]["say"],
    ]

    left_html = module.render_slide(left_spec, number=7, style=current_slide_css(), runtime="")
    left_markup = left_html.split('<script type="application/json"', 1)[0]
    assert "lec-split" in left_markup and "split-left" in left_markup
    assert left_markup.index("split-panel") < left_markup.index("split-points")
    assert step_numbers(left_html) == [0, 1, 2, 3]
    left_script = module.lecture_script(left_html)
    assert left_script is not None
    assert [entry["say"] for entry in left_script["steps"]] == list(left_spec.narration())


def test_split_with_optional_figure_supports_left_and_right_placement() -> None:
    module = lecture_module()
    doc = StatusDocument(session_id="split-figure")

    # Left-figure + right-text: figure panel is step 1, points are steps 2..3, bounds mirrored left.
    left_fig_page: dict[str, Any] = {
        "title": "细胞结构左图右文",
        "layout": "split",
        "theme": "storybook",
        "say": "先看左边的细胞剖面图，再拆解功能。",
        "figure": {"draw": "动物细胞剖面图，标出细胞膜、细胞质和细胞核"},
        "split": {
            "side": "left",
            "heading": "动物细胞剖面",
            "say": "左侧图示展示了细胞从外到内的三层基本结构。",
        },
        "points": [
            {"text": "细胞膜控制物质进出", "say": "最外层的细胞膜像门卫一样把关。"},
            {"text": "细胞核保存遗传信息", "say": "中央的细胞核是指挥中心。"},
        ],
    }
    spec_left = module.parse_page(left_fig_page)
    assert spec_left.figure_slot() == "figure-right"
    assert list(spec_left.narration()) == [
        left_fig_page["say"],
        left_fig_page["split"]["say"],
        left_fig_page["points"][0]["say"],
        left_fig_page["points"][1]["say"],
    ]

    html_left = module.render_slide(spec_left, number=8, style=current_slide_css(), runtime="")
    markup_left = html_left.split('<script type="application/json"', 1)[0]
    assert "has-figure-left" in markup_left
    assert 'slot-left split-figure-slot" data-step="1"' in markup_left
    assert "动物细胞剖面" in markup_left
    assert step_numbers(html_left) == [0, 1, 2, 3]

    records_left = module.normalize_record({"page": left_fig_page}, doc)
    slide_left, figure_left = plan_items(records_left)
    assert (slide_left["kind"], figure_left["kind"]) == ("slide", "figure")
    assert figure_left["renderboard_operation"]["bounds"] == {
        "x": 72,
        "y": 168,
        "width": 536,
        "height": 472,
    }
    assert "storybook" in figure_left["instruction"]

    # Right-figure + left-text: points are steps 1..2, figure panel is step 3, right bounds.
    right_fig_page: dict[str, Any] = dict(
        left_fig_page,
        title="细胞结构左文右图",
        split={"side": "right", "say": "右侧图示把这些结构位置串成一张总览。"},
    )
    spec_right = module.parse_page(right_fig_page)
    assert list(spec_right.narration()) == [
        right_fig_page["say"],
        right_fig_page["points"][0]["say"],
        right_fig_page["points"][1]["say"],
        right_fig_page["split"]["say"],
    ]
    html_right = module.render_slide(spec_right, number=9, style=current_slide_css(), runtime="")
    markup_right = html_right.split('<script type="application/json"', 1)[0]
    assert "has-figure" in markup_right and "has-figure-left" not in markup_right
    assert 'slot-right split-figure-slot" data-step="3"' in markup_right
    assert step_numbers(html_right) == [0, 1, 2, 3]

    records_right = module.normalize_record({"page": right_fig_page}, doc)
    _, figure_right = plan_items(records_right)
    assert figure_right["renderboard_operation"]["bounds"] == {
        "x": 672,
        "y": 168,
        "width": 536,
        "height": 472,
    }


def test_split_validation_pagination_and_repair_fallback() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="split"):
        module.parse_page(
            {
                "title": "缺少分栏面板",
                "layout": "split",
                "points": [{"text": "只有要点", "say": "缺少分栏配置。"}],
            }
        )
    with pytest.raises(ValueError, match="points"):
        module.parse_page(
            {
                "title": "缺少要点",
                "layout": "split",
                "split": {"side": "left", "heading": "面板", "say": "只有面板没有要点。"},
            }
        )
    with pytest.raises(ValueError, match="heading"):
        module.parse_page(
            {
                "title": "无图空面板",
                "layout": "split",
                "points": [{"text": "一条要点", "say": "这里有一条要点。"}],
                "split": {"side": "right", "say": "既没有文字内容也没有配图。"},
            }
        )
    with pytest.raises(ValueError, match="28"):
        module.parse_page(
            dict(
                SPLIT_TEXT_RIGHT,
                split={**SPLIT_TEXT_RIGHT["split"], "heading": "标" * 29},
            )
        )
    with pytest.raises(ValueError, match="120"):
        module.parse_page(
            dict(
                SPLIT_TEXT_RIGHT,
                split={**SPLIT_TEXT_RIGHT["split"], "quote": "引" * 121},
            )
        )
    with pytest.raises(ValueError, match="items"):
        module.parse_page(
            dict(
                SPLIT_TEXT_RIGHT,
                split={**SPLIT_TEXT_RIGHT["split"], "items": [f"条{i}" for i in range(6)]},
            )
        )

    # More than 4 points on split paginates the remainder to a continuation points page.
    overflow = module.parse_page(
        dict(
            SPLIT_TEXT_RIGHT,
            theme="studio",
            points=[{"text": f"要点 {i}", "say": f"第 {i} 条要点。"} for i in range(1, 6)],
        )
    )
    parts = overflow.pages()
    assert len(parts) == 2
    assert (parts[0].layout, len(parts[0].points), parts[0].theme) == ("split", 4, "studio")
    assert (parts[1].layout, len(parts[1].points), parts[1].theme) == ("points", 1, "studio")

    # usable_page clips overlong heading/quote/items and trims items to 5.
    repaired = module.usable_page(
        {
            "title": "裁剪分栏测试",
            "layout": "split",
            "points": [{"text": "要点一", "say": "先看要点一。"}],
            "split": {
                "side": "unknown",
                "heading": "标" * 40,
                "quote": "引" * 150,
                "items": [f"条目 {idx} " + "字" * 70 for idx in range(1, 8)],
                "say": "这是裁剪后的分栏解说。",
            },
        }
    )
    assert repaired is not None and repaired.layout == "split" and repaired.split is not None
    assert repaired.split.side == "right"
    assert repaired.split.heading is not None and len(repaired.split.heading) <= 28
    assert repaired.split.quote is not None and len(repaired.split.quote) <= 120
    assert repaired.split.items is not None and len(repaired.split.items) == 5
    assert all(len(item) <= 60 for item in repaired.split.items)

    # Missing split with points (even with figure) degrades gracefully to points layout.
    degraded = module.usable_page(
        {
            "title": "分栏降级测试",
            "layout": "split",
            "figure": {"draw": "一张结构示意图，标出输入与输出"},
            "points": [
                {"text": "要点甲", "say": "先讲要点甲。"},
                {"text": "要点乙", "say": "再讲要点乙。"},
            ],
        }
    )
    assert degraded is not None
    assert degraded.layout == "points"
    assert len(degraded.points) == 2
    assert degraded.figure is not None
    assert "split_page" in module.RECORD_SCHEMA


@pytest.mark.parametrize("theme_name", ALL_THEMES)
def test_all_four_new_layouts_adapt_cleanly_to_every_course_theme(theme_name: str) -> None:
    module = lecture_module()
    css = current_slide_css()
    samples: list[dict[str, Any]] = [
        dict(CARDS_PAGE_3, theme=theme_name),
        {
            "title": "时间轴主题校验",
            "layout": "timeline",
            "theme": theme_name,
            "say": "依次走过四个阶段。",
            "events": _timeline_events(4),
        },
        dict(CALLOUT_PAGE, theme=theme_name),
        dict(SPLIT_TEXT_RIGHT, theme=theme_name),
    ]
    for index, sample in enumerate(samples, start=2):
        spec = module.parse_page(sample)
        rendered = module.render_slide(spec, number=index, style=css, runtime="")
        markup = rendered.split('<script type="application/json"', 1)[0]
        assert f'data-theme="{theme_name}"' in markup
        assert f"lec-{spec.layout}" in markup
        script = module.lecture_script(rendered)
        assert script is not None
        assert len(step_numbers(rendered)) == len(script["steps"])
        if theme_name != "chalkboard":
            lowered = rendered.casefold()
            for legacy in BLACKBOARD_HEXES:
                assert legacy not in lowered


def test_slide_css_styles_all_four_layouts_across_five_themes_without_blackboard_hexes() -> None:
    css = current_slide_css()
    lowered = css.casefold()
    for legacy in (*BLACKBOARD_HEXES, "--chalk-"):
        assert legacy not in lowered

    for selector in (
        ".cards-n2",
        ".cards-n3",
        ".cards-n4",
        ".timeline-h",
        ".timeline-v",
        ".callout-hero",
        ".callout-supports",
        ".split-panel",
        ".slot-left",
        ".has-figure-left",
    ):
        assert selector in css

    for theme_name in ALL_THEMES:
        prefix = f'.lec[data-theme="{theme_name}"]'
        assert f"{prefix} .card" in css
        assert f"{prefix} .tl-node" in css
        assert f"{prefix} .callout-hero" in css
        assert f"{prefix} .split-panel" in css


def test_layouts_catalogue_exposes_four_new_structured_layouts() -> None:
    module = lecture_module()
    catalogue = json.loads((SKILL_DIR / "layouts.json").read_text(encoding="utf-8"))["layouts"]
    names = [entry["name"] for entry in catalogue]
    for added in ("cards", "timeline", "callout", "split"):
        assert added in names
    assert names == list(module.Layout.__args__)
    assert f"- layout: {' | '.join(names)}." in module.PLANNING_INSTRUCTIONS


def test_cross_layout_field_misuse_is_rejected_by_parse_page() -> None:
    module = lecture_module()
    with pytest.raises(ValueError, match="title"):
        module.parse_page(
            {
                "title": "封面不能带卡片",
                "layout": "title",
                "say": "开场白。",
                "cards": CARDS_PAGE_3["cards"][:2],
            }
        )
    with pytest.raises(ValueError, match="cards"):
        module.parse_page(
            {
                "title": "要点页不能混卡片",
                "layout": "points",
                "points": [{"text": "要点", "say": "一条要点。"}],
                "cards": CARDS_PAGE_3["cards"][:2],
            }
        )
    with pytest.raises(ValueError, match="callout"):
        module.parse_page(
            {
                "title": "要点页不能混宣言",
                "layout": "points",
                "points": [{"text": "要点", "say": "一条要点。"}],
                "callout": CALLOUT_PAGE["callout"],
            }
        )
    with pytest.raises(ValueError, match="split"):
        module.parse_page(
            dict(
                SPLIT_TEXT_RIGHT,
                demo={"build": "交互滑块模拟"},
            )
        )


async def test_workflow_renders_all_four_new_layouts_under_course_theme(tmp_path: Path) -> None:
    module = lecture_module()
    records: list[dict[str, Any]] = [
        {"supersede": []},
        {
            "learner": {
                "audience": "大学生",
                "known": "了解基础概念",
                "style": "framework",
                "theme": "blueprint",
            }
        },
        {
            "page": {
                "title": "现代计算演进概览",
                "layout": "title",
                "sub": "四类结构化快路径展示",
                "say": "今天用卡片、时间轴、宣言和分栏四种版式讲完主题。",
            }
        },
        {"page": CARDS_PAGE_3},
        {
            "page": {
                "title": "计算架构里程碑",
                "layout": "timeline",
                "say": "从早期主机到现代并行架构。",
                "events": _timeline_events(5),
            }
        },
        {"page": CALLOUT_PAGE},
        {"page": SPLIT_TEXT_RIGHT},
    ]
    model = ScriptedModel(
        [[assistant_message("\n".join(json.dumps(r, ensure_ascii=False) for r in records))]]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()
    async for _ in workflow.run(WorkflowContext(agent, "用蓝图风直接讲计算演进")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    for page_id, expected_layout in ((1, "cards"), (2, "timeline"), (3, "callout"), (4, "split")):
        source = item_source(agent, page_id, "slide")
        markup = source.split('<script type="application/json"', 1)[0]
        assert 'data-theme="blueprint"' in markup
        assert f"lec-{expected_layout}" in markup
        script = module.lecture_script(source)
        assert script is not None
        assert len(step_numbers(source)) == len(script["steps"])
        for legacy in BLACKBOARD_HEXES:
            assert legacy not in source.casefold()
    model.assert_complete()


def test_inline_math_length_limits_enforced_on_new_layout_short_fields() -> None:
    module = lecture_module()
    long_math = "$a+b+c+d+e+f+g+h+i+j+k+l+m+n+o+p=q$"  # 33 visible chars

    with pytest.raises(ValueError, match="28"):
        module.parse_page(
            {
                "title": "卡片超长公式测试",
                "layout": "cards",
                "cards": [
                    {"title": long_math, "body": "正文内容", "say": "第一张卡片。"},
                    {"title": "正常标题", "body": "正文内容", "say": "第二张卡片。"},
                ],
            }
        )

    with pytest.raises(ValueError, match="16"):
        module.parse_page(
            {
                "title": "时间轴超长公式测试",
                "layout": "timeline",
                "events": [
                    {"label": long_math, "title": "阶段一", "detail": "细节一", "say": "第一步。"},
                    {"label": "1950", "title": "阶段二", "detail": "细节二", "say": "第二步。"},
                    {"label": "1960", "title": "阶段三", "detail": "细节三", "say": "第三步。"},
                ],
            }
        )

    with pytest.raises(ValueError, match="18"):
        module.parse_page(
            {
                "title": "宣言超长公式测试",
                "layout": "callout",
                "callout": {"kicker": long_math, "headline": "核心结论", "say": "这是核心结论。"},
            }
        )

    with pytest.raises(ValueError, match="28"):
        module.parse_page(
            {
                "title": "分栏超长公式测试",
                "layout": "split",
                "split": {
                    "side": "right",
                    "heading": long_math,
                    "quote": "引语",
                    "say": "看右侧。",
                },
                "points": [{"text": "要点一", "say": "第一条要点。"}],
            }
        )

    # Concise inline math within the visible limits still parses cleanly.
    ok_cards = module.parse_page(
        {
            "title": "卡片短公式",
            "layout": "cards",
            "cards": [
                {"title": "质能 $E=mc^2$", "body": "能量和质量等价", "say": "第一张卡片。"},
                {"title": "勾股 $a^2+b^2=c^2$", "body": "直角三角形关系", "say": "第二张卡片。"},
            ],
        }
    )
    assert len(ok_cards.cards) == 2


async def test_workflow_split_figure_embeds_step_cue_reveal_bridge(tmp_path: Path) -> None:
    module = lecture_module()
    records: list[dict[str, Any]] = [
        {"supersede": []},
        {
            "learner": {
                "audience": "高中生",
                "known": "基础力学",
                "style": "framework",
                "theme": "editorial",
            }
        },
        {
            "page": {
                "title": "分栏配图时序测试",
                "layout": "title",
                "sub": "验证配图不提前揭示",
                "say": "我们来看分栏配图的揭示顺序。",
            }
        },
        {
            "page": {
                "title": "右图晚于两条要点",
                "layout": "split",
                "say": "先看两条要点，再看右侧配图。",
                "split": {"side": "right", "heading": "右侧实验图", "say": "现在看右侧配图。"},
                "figure": {"draw": "展示实验装置示意 SVG"},
                "points": [
                    {"text": "要点一", "say": "这是第一条要点。"},
                    {"text": "要点二", "say": "这是第二条要点。"},
                ],
            }
        },
        {
            "page": {
                "title": "左图早于两条要点",
                "layout": "split",
                "say": "先看左侧配图，再听解读。",
                "split": {"side": "left", "heading": "左侧原理图", "say": "先观察左侧配图。"},
                "figure": {"draw": "展示左侧原理示意 SVG"},
                "points": [
                    {"text": "解读一", "say": "第一条解读。"},
                    {"text": "解读二", "say": "第二条解读。"},
                ],
            }
        },
    ]
    sample_svg = (
        '<svg viewBox="0 0 536 472"><rect width="536" height="472" fill="var(--card)"/></svg>'
    )
    model = ScriptedModel(
        [
            [assistant_message("\n".join(json.dumps(r, ensure_ascii=False) for r in records))],
            [assistant_message(sample_svg)],
            [assistant_message(sample_svg)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "直接讲分栏配图\n【课程】【课程结束】")
    ):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    right_fig = item_source(agent, 1, "figure")
    left_fig = item_source(agent, 2, "figure")
    assert 'id="lecture-split-figure-cue"' in right_fig
    assert "const target=3;" in right_fig
    assert 'id="lecture-split-figure-cue"' in left_fig
    assert "const target=1;" in left_fig
    model.assert_complete()


def test_quiz_long_inline_formula_options_preserve_distinct_trailing_terms() -> None:
    module = lecture_module()
    opt_plus = r"$f(x) = a_1 x^4 + a_2 x^3 + a_3 x^2 + a_4 x + b_1 + b_2 + 1$"
    opt_minus = r"$f(x) = a_1 x^4 + a_2 x^3 + a_3 x^2 + a_4 x + b_1 + b_2 - 1$"
    assert len(module._plain(opt_plus)) > 48
    raw_quiz = {
        "title": "多项式末项辨析",
        "layout": "quiz",
        "say": "请选出常数项符号正确的表达式。",
        "quiz": {
            "ask": "下列哪个表达式与边界条件 $f(0)=1$ 一致？",
            "say": "代入零点检查常数项即可判断。",
            "options": [
                {"text": opt_plus, "why": "代入零点后常数项为正一。", "right": True},
                {"text": opt_minus, "why": "代入零点后常数项为负一。", "right": False},
            ],
        },
    }

    parsed = module.parse_page(raw_quiz)
    repaired = module.usable_page(raw_quiz)
    assert repaired is not None
    for spec in (parsed, repaired):
        assert spec.quiz is not None
        texts = {opt.text for opt in spec.quiz.options}
        assert len(texts) == 2
        assert any("+ 1$" in text for text in texts)
        assert any("- 1$" in text for text in texts)


async def test_converting_split_to_points_with_empty_patch_strips_split_figure_reveal_wrapper(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    sample_svg = (
        '<svg id="kept-fig" viewBox="0 0 536 472">'
        '<rect width="536" height="472" fill="var(--card)"/></svg>'
    )
    split_page = {
        "title": "实验装置拆解",
        "layout": "split",
        "say": "先讲两条要点，最后再看右侧装置图。",
        "split": {"side": "right", "heading": "右侧装置图", "say": "现在看右侧装置图。"},
        "figure": {"draw": "绘制实验装置示意 SVG"},
        "points": [
            {"text": "要点一", "say": "第一条要点。"},
            {"text": "要点二", "say": "第二条要点。"},
        ],
    }
    points_page = {
        "title": "实验装置拆解",
        "layout": "points",
        "say": "改为普通要点页，配图常显。",
        "figure": {"draw": "绘制实验装置示意 SVG"},
        "points": [
            {"text": "要点一", "say": "第一条要点。"},
            {"text": "要点二", "say": "第二条要点。"},
        ],
    }
    init_records = [
        {"supersede": []},
        {
            "learner": {
                "audience": "高中生",
                "known": "力学基础",
                "style": "framework",
                "theme": "editorial",
            }
        },
        {
            "page": {
                "title": "改版配图测试",
                "layout": "title",
                "sub": "split 改 points 清理揭示脚本",
                "say": "开始。",
            }
        },
        {"page": split_page},
    ]
    rev_records = [{"supersede": []}, {"page": points_page}]
    model = ScriptedModel(
        [
            [assistant_message("\n".join(json.dumps(r, ensure_ascii=False) for r in init_records))],
            [assistant_message(sample_svg)],
            [assistant_message("\n".join(json.dumps(r, ensure_ascii=False) for r in rev_records))],
            [assistant_message('{"edits": []}')],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()

    async for _ in workflow.run(WorkflowContext(agent, "直接讲实验装置\n【课程】【课程结束】")):
        pass
    assert 'id="lecture-split-figure-cue"' in item_source(agent, 1, "figure")

    async for _ in workflow.run(
        WorkflowContext(agent, "把《实验装置拆解》这一页改成普通要点版式，保留原图")
    ):
        pass
    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    converted_fig = item_source(agent, 1, "figure")
    assert 'id="kept-fig"' in converted_fig
    assert 'id="lecture-split-figure-style"' not in converted_fig
    assert 'id="lecture-split-figure-cue"' not in converted_fig
    model.assert_complete()
