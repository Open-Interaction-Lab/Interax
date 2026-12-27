"""Course-level lecture pages: exact statements, typeset formulas and line-by-line derivations."""

from __future__ import annotations

import asyncio
import html
import json
import re
import shutil
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.protobuf.json_format import MessageToDict
from openai.types.responses import ResponseTextDeltaEvent
from test_lecture import (
    APP_ROOT,
    TITLE_PAGE,
    item_source,
    lecture_agent,
    lecture_module,
    plan_items,
)

from a2a_adapters.artifacts import ContentProjection, content_projection, page_changes
from interax_work import StatusDocument, WorkflowContext
from interax_work.items import TResponseStreamEvent
from interax_work.skills import load_skill
from interax_work.status import delivery_snapshot
from interax_work.testing import ModelCall, ModelStep, ScriptedModel, assistant_message

# What a follow-up adds: a page of content, which a cover is not.
WORKED_PAGE: dict[str, Any] = {
    "title": "一道例题",
    "layout": "points",
    "say": "看这道题。",
    "points": [{"text": "已知两条直角边", "say": "先把已知的两条边写下来。"}],
}
DERIVE_PAGE: dict[str, Any] = {
    "title": "配成完全平方",
    "layout": "derive",
    "say": "从一般式出发，一步一步配方。",
    "lines": [
        {
            "tex": r"ax^2+bx+c=0",
            "note": "一般式",
            "say": "我们从一元二次方程的一般式出发，二次项系数不能是零。",
        },
        {
            "tex": r"x^2+\frac{b}{a}x=-\frac{c}{a}",
            "note": "两边同除以 a 并移项",
            "say": "两边同时除以 a，再把常数项移到右边。",
        },
        {
            "tex": r"\left(x+\frac{b}{2a}\right)^2=\frac{b^2-4ac}{4a^2}",
            "note": "配成完全平方",
            "say": "两边加上一次项系数一半的平方，左边就成了完全平方。",
        },
    ],
}
TALL = r"\frac{\frac{a}{b}+\frac{c}{d}}{\frac{e}{f}+\frac{g}{h}}=\frac{\frac{p}{q}}{\frac{r}{s}}"


def derive_page(**changes: Any) -> dict[str, Any]:
    return DERIVE_PAGE | changes


def line(tex: str, **changes: Any) -> dict[str, Any]:
    return {"tex": tex, "note": "这一步的依据", "say": "这一步这样变形是允许的。"} | changes


def render(page: dict[str, Any]) -> str:
    module = lecture_module()
    return module.render_slide(module.parse_page(page), number=2, style="", runtime="")


def test_a_derive_page_reveals_one_typeset_line_per_step() -> None:
    pytest.importorskip("ziamath")
    module = lecture_module()
    source = render(DERIVE_PAGE)

    assert re.findall(r'<div class="dv" data-step="(\d)">', source) == ["1", "2", "3"]
    assert source.count("<svg") == 3
    assert "两边同除以 a 并移项" in source and "lec-derive" in source
    script = module.lecture_script(source)
    assert script is not None
    assert [step["say"] for step in script["steps"]] == [
        DERIVE_PAGE["say"],
        *(entry["say"] for entry in DERIVE_PAGE["lines"]),
    ]


def test_a_derive_page_without_lines_is_refused() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="lines"):
        module.parse_page(derive_page(lines=[]))


def test_a_derive_page_becomes_one_slide_described_by_its_steps() -> None:
    module = lecture_module()

    (slide,) = plan_items(
        module.normalize_record({"page": DERIVE_PAGE}, StatusDocument(session_id="lecture"))
    )

    assert slide["kind"] == "slide"
    assert "两边同除以 a 并移项" in slide["abstract"]
    assert "\\frac" not in slide["abstract"]


def test_tex_keeps_commands_that_json_turned_into_control_characters() -> None:
    module = lecture_module()

    spec = module.parse_page(
        derive_page(lines=[line("\x0crac{a}{b}=\x08eta\times 2"), line("x=1")])
    )

    assert spec.lines[0].tex == r"\frac{a}{b}=\beta\times 2"


def test_chinese_inside_a_formula_is_drawn_in_the_page_font() -> None:
    pytest.importorskip("ziamath")
    source = render(
        derive_page(
            lines=[
                line(r"W_{\text{合}}=E_{k2}-E_{k1}"),
                line(r"F_合=ma,\quad v_{末}^2-v_{初}^2=2ax"),
            ]
        )
    )

    drawn = re.findall(r"<text[^>]*>([^<]+)</text>", source)
    assert drawn == ["合", "合", "末", "初"]
    assert "mx-raw" not in source and "□" not in source


def test_a_formula_with_too_many_chinese_characters_shows_its_source() -> None:
    pytest.importorskip("ziamath")
    words = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄黄宇宙洪荒"
    source = render(derive_page(lines=[line(rf"\text{{{words}}}=1"), line("x=1")]))

    assert source.count('<code class="mx-raw">') == 1
    assert words in source


def test_tex_that_cannot_be_typeset_shows_its_source_instead_of_stopping_the_lecture() -> None:
    pytest.importorskip("ziamath")
    source = render(derive_page(lines=[line(r"\frac{a}{"), line("x=1")]))

    assert source.count('<code class="mx-raw">') == 1
    assert source.count("<svg") == 1


def test_a_derivation_too_tall_for_one_page_continues_on_the_next() -> None:
    pytest.importorskip("ziamath")
    module = lecture_module()
    lines = [line(TALL, say=f"这是第 {number} 步的讲解。") for number in "一二三四五六"]

    slides = plan_items(
        module.normalize_record(
            {"page": derive_page(lines=lines)}, StatusDocument(session_id="lecture")
        )
    )

    assert [slide["title"] for slide in slides] == ["配成完全平方", "配成完全平方（续）"]
    pages = [module.parse_page(json.loads(slide["instruction"])) for slide in slides]
    assert [entry.say for page in pages for entry in page.lines] == [
        entry["say"] for entry in lines
    ]
    assert pages[0].say == DERIVE_PAGE["say"] and pages[1].say is None
    assert len({slide["id"] for slide in slides}) == 2
    assert {slide["renderboard_operation"]["page_title"] for slide in slides} == {
        "配成完全平方",
        "配成完全平方（续）",
    }


def test_a_formula_wider_than_its_row_is_shrunk_to_fit() -> None:
    pytest.importorskip("ziamath")
    wide = "+".join(f"x_{{{index}}}" for index in range(1, 41))
    source = render(derive_page(lines=[line(wide), line("x=1")]))

    assert re.search(r'<div class="dv-math" style="font-size:0\.\d+em">', source)


def test_a_long_derivation_is_scaled_to_stay_on_the_page() -> None:
    pytest.importorskip("ziamath")
    short = render(derive_page(lines=[line("a=b"), line("b=c")]))
    full = render(
        derive_page(lines=[line(r"x+\frac{b}{2a}=\pm\frac{\sqrt{b^2-4ac}}{2a}") for _ in range(6)])
    )

    size = lambda source: float(re.search(r"--dv-size:([\d.]+)px", source).group(1))  # type: ignore[union-attr]  # noqa: E731
    assert size(full) < size(short)


def test_a_formula_page_typesets_tex() -> None:
    pytest.importorskip("ziamath")
    source = render(
        {
            "title": "求根公式",
            "layout": "formula",
            "formula": {
                "tex": r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}",
                "say": "x 等于二 a 分之负 b 加减根号下 b 方减四 a c。",
            },
        }
    )

    block = re.search(r'<div class="fx" data-step="1">(.*?)</div>', source, re.DOTALL)
    assert block is not None and "<svg" in block.group(1)


def test_a_formula_needs_tex_or_text() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="formula"):
        module.parse_page(
            {"title": "公式", "layout": "formula", "formula": {"say": "这个公式很重要。"}}
        )


def test_a_lead_statement_is_shown_first_and_spoken_first() -> None:
    module = lecture_module()
    page: dict[str, Any] = {
        "title": "牛顿第二定律",
        "layout": "points",
        "lead": {
            "label": "定律",
            "text": "物体的加速度与合外力成正比，与质量成反比",
            "say": "牛顿第二定律说，加速度跟合外力成正比，跟质量成反比。",
        },
        "points": [
            {"text": "方向与合外力相同", "say": "加速度的方向永远跟着合外力的方向。"},
        ],
    }
    source = render(page)

    lead = re.search(r'<div class="lead" data-step="(\d)">', source)
    assert lead is not None and lead.group(1) == "1"
    assert "定律" in source and 'class="pt" data-step="2"' in source
    script = module.lecture_script(source)
    assert script is not None
    assert [step["say"] for step in script["steps"]] == [
        "",
        page["lead"]["say"],
        page["points"][0]["say"],
    ]


def test_a_title_page_has_no_room_for_a_lead() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="title page"):
        module.parse_page(
            {
                "title": "开场",
                "layout": "title",
                "say": "今天讲牛顿第二定律。",
                "lead": {"text": "力等于质量乘加速度", "say": "这是今天的主角。"},
            }
        )


def test_inline_formulas_in_text_are_typeset_in_place() -> None:
    pytest.importorskip("ziamath")
    source = render(
        {
            "title": "判别式",
            "layout": "points",
            "points": [
                {"text": r"当 $\Delta<0$ 时没有实数根", "say": "判别式小于零，根号里是负数。"},
                {"text": "判别式等于零时两根相等", "say": "这时候两个根重合成一个。"},
            ],
        }
    )

    point = re.search(
        r'<div class="pt" data-step="1">.*?<span>(.*?)</span></div>', source, re.DOTALL
    )
    assert point is not None
    assert re.fullmatch(
        r'当 <span class="mx-keep"><svg.*?</svg></span> 时没有实数根', point.group(1), re.DOTALL
    )
    assert "$" not in source.split("<script")[0]


@pytest.mark.parametrize(
    "title, expected",
    [
        (
            r"分母换错就全错：$15 \div 40$ 与 $15 \div 25$ 对照",
            "分母换错就全错：15 ÷ 40 与 15 ÷ 25 对照",
        ),
        ("买入价 $100，卖出价 $120", "买入价 $100，卖出价 $120"),
        (r"买入价 $100，比例是 $15 \div 40$", "买入价 $100，比例是 15 ÷ 40"),
    ],
    ids=["math", "prices", "mixed"],
)
def test_page_titles_use_plain_math_on_the_board(title: str, expected: str) -> None:
    module = lecture_module()
    slides = plan_items(
        module.normalize_record(
            {"page": {**TITLE_PAGE, "title": title}},
            StatusDocument(session_id="lecture"),
        )
    )
    assert slides[0]["renderboard_operation"]["page_title"] == expected
    assert module.parse_page(json.loads(slides[0]["instruction"])).title == title


def test_inline_formulas_in_headings_and_columns_are_typeset() -> None:
    pytest.importorskip("ziamath")
    column = {
        "title": r"取最优 $\min_j$",
        "items": [r"$dp[i]=\min_{j<i} dp[j]$", "线性划分"],
        "say": "第一种形状是在所有决策里取最优。",
    }
    source = render(
        {
            "title": r"为什么除以 $\sqrt{d_k}$",
            "sub": r"方差随 $d_k$ 线性增长",
            "layout": "compare",
            "left": column,
            "right": column,
        }
    )

    shown = source.split("<script")[0]
    keep = r'<span class="mx-keep"><svg.*?</svg></span>'
    assert re.search(rf"<h1>为什么除以 {keep}</h1>", shown, re.DOTALL)
    assert re.search(rf'<p class="sub">方差随 {keep} 线性增长</p>', shown, re.DOTALL)
    assert re.search(rf'<h2>取最优 {keep}</h2><ul><li><span class="mx-keep"><svg', shown, re.DOTALL)
    assert "$" not in shown and "\\" not in shown


def test_the_mark_after_an_inline_formula_stays_on_its_line() -> None:
    pytest.importorskip("ziamath")
    source = render(
        {
            "title": "两数之和",
            "layout": "points",
            "lead": {"label": "规则", "text": r"先算 $t - x$，再查表", "say": "先算补数，再查表。"},
            "points": [{"text": "查到就返回", "say": "查到就可以返回了。"}],
        }
    )

    # The comma is kept with the formula, so no line can begin with it.
    assert re.search(
        r"先算 <span class=\"mx-keep\"><svg.*?</svg>，</span>再查表", source, re.DOTALL
    )


DIJKSTRA_GRAPH: dict[str, Any] = {
    "nodes": [{"id": "A", "value": "0"}, {"id": "B", "value": "∞"}, "C", "D"],
    "edges": [
        {"from": "A", "to": "B", "label": 1},
        {"from": "A", "to": "C", "label": 4},
        ["B", "C", 2],
        {"from": "C", "to": "D", "weight": 3},
        {"from": "C", "to": "nowhere"},
        {"from": "A", "to": "B", "label": 9},
    ],
}


def test_a_graph_is_read_as_loosely_as_planners_write_it() -> None:
    graph = lecture_module().Graph.model_validate(DIJKSTRA_GRAPH)

    assert [node.id for node in graph.nodes] == ["A", "B", "C", "D"]
    # The edge to a vertex that is not there and the second A to B are left out.
    assert [(edge.source, edge.target, edge.label) for edge in graph.edges] == [
        ("A", "B", "1"),
        ("A", "C", "4"),
        ("B", "C", "2"),
        ("C", "D", "3"),
    ]


def test_an_edge_that_skips_a_vertex_does_not_run_through_it() -> None:
    graph = lecture_module().Graph.model_validate(DIJKSTRA_GRAPH)

    places = graph.places()
    assert graph.shape() == "layers"
    # Left to right in the order the edges lead, and not all on one line: A to C would
    # otherwise pass through B.
    assert [places[name][0] for name in "ABCD"] == sorted(places[name][0] for name in "ABCD")
    assert places["B"][1] != places["A"][1] == places["C"][1]


def test_a_tree_hangs_from_its_root_with_an_only_child_on_its_side() -> None:
    graph = lecture_module().Graph.model_validate(
        {"nodes": [8, 3, 10, 1, 6, 14], "edges": [[8, 3], [8, 10], [3, 1], [3, 6], [10, 14]]}
    )

    places = graph.places()
    assert graph.shape() == "tree"
    assert places["8"][1] < places["3"][1] == places["10"][1] < places["14"][1]
    assert places["1"][0] < places["3"][0] < places["6"][0] <= places["8"][0] < places["10"][0]
    # 14 is greater than 10, so it hangs to the right of it.
    assert places["14"][0] > places["10"][0]


def test_edges_that_lead_back_stand_on_a_ring() -> None:
    graph = lecture_module().Graph.model_validate(
        {"nodes": ["A", "B", "C"], "edges": [["A", "B"], ["B", "C"], ["C", "A"]]}
    )

    assert graph.shape() == "ring"
    assert len(set(graph.places().values())) == 3


def test_points_write_under_vertices_and_mark_edges_by_their_ends() -> None:
    module = lecture_module()
    scene = module.Scene.model_validate({"graph": DIJKSTRA_GRAPH | {"directed": False}})
    changes = [
        module.Change.model_validate(
            {"values": {"B": 1}, "marks": {"A": "ok", "A->B": "active", "C - A": "changed"}}
        ),
        module.Change.model_validate({}),
    ]

    start, first, second = module.scene_steps(scene, changes)

    assert start["parts"]["B"] == {"value": "∞", "mark": None}
    assert first["parts"]["B"]["value"] == "1" and first["parts"]["A"]["mark"] == "ok"
    # Without direction an edge is the same edge named from either end.
    assert first["edges"] == {"A-B": "active", "A-C": "changed"}
    # The value stays, and so does the verdict on A; what was only being looked at is over.
    assert second["parts"]["B"]["value"] == "1" and second["edges"] == {}
    assert second["parts"]["A"]["mark"] == "ok" and second["parts"]["B"]["mark"] is None
    placed = module.Scene.model_validate({"graph": DIJKSTRA_GRAPH}).drawn()["graph"]
    assert placed["nodes"][0] == {"id": "A", "label": "A", "at": (0.0, 0.2)}
    assert placed["edges"][0] == {"id": "A-B", "from": "A", "to": "B", "label": "1"}


def test_a_vertex_beside_a_box_of_its_name_still_has_a_state_at_every_step() -> None:
    module = lecture_module()
    scene = module.Scene.model_validate(
        {"graph": DIJKSTRA_GRAPH, "boxes": [{"id": "A", "fields": {"dist": 0, "prev": "-"}}]}
    )

    steps = module.scene_steps(scene, [module.Change.model_validate({"values": {"A.dist": 3}})])

    # The page draws every vertex and every field, and reads the state of each at each step.
    drawn = {vertex["id"] for vertex in scene.drawn()["graph"]["nodes"]} | {"A.dist", "A.prev"}
    assert all(drawn <= set(step["parts"]) for step in steps)
    assert steps[1]["parts"]["A.dist"]["value"] == "3"


def test_a_settled_vertex_and_a_tree_edge_stay_marked_until_marked_again() -> None:
    module = lecture_module()
    scene = module.Scene.model_validate({"graph": DIJKSTRA_GRAPH})
    steps = module.scene_steps(
        scene,
        [
            module.Change.model_validate({"marks": {"A": "ok", "A-B": "ok", "B": "active"}}),
            module.Change.model_validate({"marks": {"B": "ok"}}),
            module.Change.model_validate({"marks": {"A": "none", "A-B": "active"}}),
        ],
    )

    assert steps[2]["parts"]["A"]["mark"] == "ok" and steps[2]["edges"] == {"A-B": "ok"}
    assert steps[2]["parts"]["B"]["mark"] == "ok"
    # Marked again, the edge takes the new mark for that point and is no longer settled.
    assert steps[3]["parts"]["A"]["mark"] is None and steps[3]["edges"] == {"A-B": "active"}


def test_a_tree_without_directions_still_hangs_from_its_first_vertex() -> None:
    graph = lecture_module().Graph.model_validate(
        {
            "directed": False,
            "nodes": ["A", "B", "C", "D"],
            "edges": [["B", "A"], ["A", "C"], ["D", "C"]],
        }
    )

    places = graph.places()
    assert graph.shape() == "tree"
    assert places["A"][1] < places["B"][1] == places["C"][1] < places["D"][1]


def test_a_quiz_about_a_picture_carries_the_picture() -> None:
    module = lecture_module()
    spec = module.parse_page(
        QUIZ_PAGE | {"scene": {"graph": {"nodes": ["s", "a", "b"], "edges": [["s", "a", 2]]}}}
    )

    assert spec.scene is not None and spec.figure_slot() == "figure-scene"
    shown = module.render_slide(spec, number=2, style="", runtime="")
    assert "lec-quiz" in shown and "has-scene" in shown and "slot-scene" in shown
    # As a planner writes it, loosely, the page still keeps the picture its question asks about.
    loose = module.usable_page(
        QUIZ_PAGE | {"scene": {"graph": {"nodes": ["s", "a", "b"], "edges": [["s", "a", 2]]}}}
    )
    assert loose is not None and loose.layout == "quiz" and loose.scene is not None


def test_a_scene_needs_something_to_show() -> None:
    with pytest.raises(ValueError, match="boxes or a graph"):
        lecture_module().Scene.model_validate({"code": ["x = 1"]})


def test_code_beside_a_page_keeps_its_indentation() -> None:
    module = lecture_module()
    spec = module.parse_page(
        SCENE_PAGE
        | {"scene": SCENE_PAGE["scene"] | {"code": ["for x in nums:", "    seen[x] = 1  "]}}
    )

    assert spec.scene is not None
    assert spec.scene.code[1].startswith("    seen[x] = 1")


def test_an_unclosed_inline_formula_is_refused() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match=r"\$"):
        module.parse_page(
            {
                "title": "面积",
                "layout": "points",
                "points": [{"text": "面积是 $ab", "say": "长乘宽就是面积。"}],
            }
        )


def test_formulas_show_their_source_when_the_typesetter_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = lecture_module()
    monkeypatch.setattr(module, "_typesetter", lambda: None)

    source = module.render_slide(module.parse_page(DERIVE_PAGE), number=2, style="", runtime="")

    assert "<svg" not in source
    assert source.count('<code class="mx-raw">') == 3
    assert r"x^2+\frac{b}{a}x=-\frac{c}{a}" in source


def test_a_derive_page_that_lost_its_lines_still_says_its_opening() -> None:
    module = lecture_module()

    (slide,) = plan_items(
        module.normalize_record(
            {"page": derive_page(lines=[])}, StatusDocument(session_id="lecture")
        )
    )

    written = json.loads(slide["instruction"])
    assert (written["layout"], written["say"]) == ("title", DERIVE_PAGE["say"])


@pytest.mark.parametrize(
    ("page", "layout", "kept"),
    [
        # A page asks for a figure and a demo: the demo, which the learner can use, stays.
        (
            {
                "title": "力与加速度",
                "layout": "points",
                "points": [{"text": "力越大越快", "say": "力越大，加速越快。"}],
                "figure": {"draw": "一辆小车受到向右的推力"},
                "demo": {"build": "拖动滑杆改变推力，看小车加速度变化"},
            },
            "points",
            {"demo"},
        ),
        # Lines on a page that is not a derivation are left out.
        (
            {
                "title": "结论",
                "layout": "points",
                "points": [{"text": "a 与 F 成正比", "say": "加速度和合力成正比。"}],
                "lines": [{"tex": "a=F/m", "say": "两边同除以质量。"}],
            },
            "points",
            set[str](),
        ),
        # A quiz without a correct choice cannot be asked; the page keeps the rest.
        (
            {
                "title": "想一想",
                "layout": "quiz",
                "say": "考考你。",
                "quiz": {
                    "ask": "哪个对？",
                    "say": "哪个对？",
                    "options": [{"text": "甲", "why": "不对。"}],
                },
            },
            "title",
            set[str](),
        ),
    ],
)
def test_parts_that_do_not_fit_a_page_are_left_out_and_the_page_is_kept(
    page: dict[str, Any], layout: str, kept: set[str]
) -> None:
    module = lecture_module()

    spec = module.usable_page(page)

    assert spec is not None and spec.layout == layout
    assert {name for name in ("figure", "demo", "quiz") if getattr(spec, name) is not None} == kept
    assert not spec.lines or spec.layout == "derive"


async def test_two_pages_under_one_title_in_a_plan_both_keep_their_content(
    tmp_path: Path,
) -> None:
    again = TITLE_PAGE | {"say": "同一个标题下的另一页。"}
    agent, model = await scripted_session(
        tmp_path,
        [("我初二，直接讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE}, {"page": again}))],
    )

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert len(model.calls) == 1
    titles = [page.title for page in status.renderboard.pages if page.status == "active"]
    assert len(titles) == 2 and len(set(titles)) == 2
    assert all(title.startswith(TITLE_PAGE["title"]) for title in titles)


def test_many_points_are_spread_over_pages_instead_of_refused() -> None:
    module = lecture_module()
    points = [{"text": f"第 {n} 点", "say": f"这是第 {n} 点的解释。"} for n in range(1, 10)]

    pages = module.usable_page({"title": "九个要点", "layout": "points", "points": points}).pages()

    assert [len(page.points) for page in pages] == [4, 5]
    assert pages[1].title == "九个要点（续）"


QUESTIONS = "开始之前想先了解两点：你现在是几年级或者多大？勾股定理之前学过多少？"
ASK_RECORD: dict[str, Any] = {
    "plan_item": {
        "id": "answer",
        "kind": "answer",
        "abstract": QUESTIONS,
        "instruction": "Answer directly.",
        "acceptance": ["The abstract answers the question"],
    }
}
LEARNER: dict[str, Any] = {
    "learner": {
        "audience": "初二学生",
        "known": "认识直角三角形，没学过勾股定理",
        "style": "framework",
        "gaps": ["平方和开平方"],
    }
}


def planned(*records: dict[str, Any]) -> list[Any]:
    lines: list[dict[str, Any]] = [{"supersede": []}, *records]
    return [assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))]


async def scripted_session(tmp_path: Path, turns: list[tuple[str, list[Any]]]) -> tuple[Any, Any]:
    """Run delegations (goal, planner reply) through one lecture session."""
    module = lecture_module()
    model = ScriptedModel([reply for _, reply in turns])
    agent = lecture_agent(tmp_path, model=model)
    for goal, _ in turns:
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass
    return agent, model


def prompt(model: Any, turn: int) -> str:
    """Everything the planner was given for one turn: its instructions and its input."""
    call = model.calls[turn]
    return (call.system_instructions or "") + json.dumps(
        call.input, ensure_ascii=False, default=str
    )


async def test_a_new_lecture_starts_by_finding_out_who_the_learner_is(tmp_path: Path) -> None:
    _, model = await scripted_session(tmp_path, [("给我讲讲勾股定理", planned(ASK_RECORD))])

    first = prompt(model, 0)
    assert "This is a new lecture" in first and "emit one ask record" in first
    assert "popular" in first and "framework" in first and "theory" in first


async def test_questions_put_to_the_learner_end_the_turn_without_pages(tmp_path: Path) -> None:
    agent, _ = await scripted_session(
        tmp_path, [("给我讲讲勾股定理", planned(ASK_RECORD, {"page": TITLE_PAGE}))]
    )

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert status.request_history[-1].answer == QUESTIONS
    assert not [page for page in status.renderboard.pages if page.status == "active"]


async def test_after_the_learner_replies_the_lecture_is_taught_without_asking_again(
    tmp_path: Path,
) -> None:
    agent, model = await scripted_session(
        tmp_path,
        [
            ("给我讲讲勾股定理", planned(ASK_RECORD)),
            ("我初二，认识直角三角形", planned(LEARNER, {"page": TITLE_PAGE})),
        ],
    )

    second = prompt(model, 1)
    assert "Do not ask" in second and "给我讲讲勾股定理" in second and QUESTIONS in second
    status = agent.read_status()
    assert [page.title for page in status.renderboard.pages if page.status == "active"] == [
        TITLE_PAGE["title"]
    ]


async def test_a_learner_who_is_already_known_is_taught_at_once(tmp_path: Path) -> None:
    agent, _ = await scripted_session(
        tmp_path,
        [("我初二，认识直角三角形，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE}))],
    )

    status = agent.read_status()
    assert status.request_history[-1].answer is None
    assert [item.kind for item in status.plan_items] == ["slide"]


async def test_the_learner_is_recorded_with_the_opening_slide(tmp_path: Path) -> None:
    module = lecture_module()
    agent, _ = await scripted_session(
        tmp_path, [("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE}))]
    )

    script = module.lecture_script(item_source(agent, 0, "slide"))

    assert script is not None and script["learner"] == (LEARNER["learner"] | {"theme": "editorial"})


@pytest.mark.parametrize(
    ("written", "style"),
    [("framework", "framework"), ("理论", "theory"), ("科普", "popular"), ("whatever", "popular")],
)
def test_a_learner_record_names_one_of_three_styles(written: str, style: str) -> None:
    module = lecture_module()

    learner = module.Learner.model_validate(LEARNER["learner"] | {"style": written})

    assert learner.style == style


async def test_later_requests_are_planned_knowing_the_learner(tmp_path: Path) -> None:
    _, model = await scripted_session(
        tmp_path,
        [
            ("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            ("再举一个例子", planned({"page": TITLE_PAGE | {"title": "再看一个例子"}})),
        ],
    )

    second = prompt(model, 1)
    assert "The learner: 初二学生" in second and "style: framework" in second
    assert "This is a new lecture" not in second


async def test_the_planner_knows_every_kind_of_page(tmp_path: Path) -> None:
    _, model = await scripted_session(tmp_path, [("给我讲讲勾股定理", planned(ASK_RECORD))])

    first = prompt(model, 0)
    assert "derive" in first and '"derive_page"' in first and "| code" in first and '"at"' in first


DEMO_PAGE: dict[str, Any] = {
    "title": "斜抛运动动手试",
    "layout": "demo",
    "say": "现在你来调一调初速度和角度。",
    "demo": {"build": "斜抛运动：可调初速度和抛射角，画出轨迹，显示射程和最大高度"},
    "points": [{"text": "四十五度时射程最大", "say": "把角度调到四十五度，看看射程是不是最大。"}],
}
WORKING_DEMO = (
    '<div id="d"><canvas width="200" height="100"></canvas><input type="range"></div>'
    "<style>#d{width:1088px;height:440px}</style>"
    '<script>const c=document.querySelector("canvas").getContext("2d");'
    "c.fillRect(0,0,9,9);</script>"
)
BROKEN_DEMO = "<div></div><script>const a = 1; const a = 2;</script>"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node to parse scripts")


def test_a_demo_page_becomes_a_slide_and_a_demo_for_a_worker() -> None:
    module = lecture_module()

    slide, demo = plan_items(
        module.normalize_record({"page": DEMO_PAGE}, StatusDocument(session_id="lecture"))
    )

    assert (slide["kind"], demo["kind"]) == ("slide", "demo")
    assert demo["id"] == f"{slide['id']}-demo" and demo["max_attempts"] == 3
    operation = demo["renderboard_operation"]
    assert (operation["action"], operation["item_id"], operation["z_index"]) == (
        "create_item",
        "demo",
        1,
    )
    # The page has a point to show: the panel takes the right two thirds beside it.
    slot = load_skill(APP_ROOT / "skills" / "live-lecture").visual.layout["figure-wide"]
    assert operation["bounds"] == slot.model_dump()
    assert "抛射角" in demo["instruction"] and "760x500" in demo["instruction"]


def test_a_page_carries_a_figure_or_a_demo_not_both() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="figure or a demo"):
        module.parse_page(DEMO_PAGE | {"figure": {"draw": "一条抛物线轨迹"}})


def test_a_demo_page_needs_a_demo() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="demo"):
        module.parse_page({key: value for key, value in DEMO_PAGE.items() if key != "demo"})


def test_a_slide_keeps_the_place_of_its_demo() -> None:
    source = render(DEMO_PAGE)

    assert 'class="slot slot-wide"' in source and "演示" in source
    assert "lec-demo" in source and "has-side" in source
    # Without words beside it the panel takes the whole width.
    alone = render({key: value for key, value in DEMO_PAGE.items() if key != "points"})
    assert 'class="slot slot-full"' in alone and "has-side" not in alone


async def test_a_demo_is_returned_fitted_to_its_slot() -> None:
    module = lecture_module()

    shown = await module.checked_demo(WORKING_DEMO)

    # The host's watch for errors, the demo as written, the host's fitting.
    assert WORKING_DEMO in shown and shown.count("<script") == 3


async def test_code_fences_around_a_demo_are_dropped() -> None:
    module = lecture_module()

    shown = await module.checked_demo("```html\n" + WORKING_DEMO + "\n```")

    assert WORKING_DEMO in shown and "```" not in shown


async def test_a_demo_without_a_script_is_sent_back() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="script"):
        await module.checked_demo("<div>只有文字，没有交互</div>")


@needs_node
async def test_a_demo_whose_script_does_not_parse_is_sent_back() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="already been declared"):
        await module.checked_demo(BROKEN_DEMO)


async def scripted_demo_lesson(tmp_path: Path, worker_turns: list[str]) -> Any:
    module = lecture_module()
    records: list[dict[str, Any]] = [
        {"supersede": []},
        LEARNER,
        {"page": TITLE_PAGE},
        {"page": DEMO_PAGE},
    ]
    plan = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    model = ScriptedModel(
        [[assistant_message(plan)], *([assistant_message(turn)] for turn in worker_turns)]
    )
    agent = lecture_agent(tmp_path, model=model)
    goal = "我高一，学过匀变速直线运动，讲讲斜抛运动"
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
        pass
    model.assert_complete()
    return agent


@needs_node
async def test_a_broken_demo_is_built_again(tmp_path: Path) -> None:
    agent = await scripted_demo_lesson(tmp_path, [BROKEN_DEMO, WORKING_DEMO])

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    demo = next(item for item in status.plan_items if item.kind == "demo")
    assert demo.status == "done"
    shown = item_source(agent, 1, "demo")
    assert WORKING_DEMO in shown
    # The demo carries its markup and script, without its style sheet, for the dialog model.
    carried = re.search(r'id="lecture-source">(.*?)</script>', shown, re.DOTALL)
    assert carried is not None
    assert json.loads(carried.group(1)) == {
        "demo": re.sub(r"<style>.*?</style>", "", WORKING_DEMO, flags=re.DOTALL)
    }


@needs_node
async def test_a_demo_that_never_works_gives_way_to_a_notice(tmp_path: Path) -> None:
    agent = await scripted_demo_lesson(tmp_path, [BROKEN_DEMO, BROKEN_DEMO, BROKEN_DEMO])

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    shown = item_source(agent, 1, "demo")
    assert "const a = 2" not in shown and "演示" in shown


def test_the_lecture_contracts_include_an_interactive_demo() -> None:
    skill = load_skill(APP_ROOT / "skills" / "live-lecture")

    assert [entry.kind for entry in skill.items.kinds][:3] == ["slide", "figure", "demo"]


def test_text_a_little_over_the_guideline_is_shown_rather_than_refused() -> None:
    module = lecture_module()
    column = {
        "title": "先把横坐标压缩到原来的二分之一，然后再整体向左平移六分之派个单位",
        "items": ["平移量要除以 ω"],
        "say": "先伸缩再平移的时候，平移量要除以角频率。",
    }

    spec = module.parse_page(
        {"title": "两条路线", "layout": "compare", "left": column, "right": column}
    )

    assert spec.left.title == column["title"]


def test_points_a_demo_page_has_no_room_for_move_to_a_following_page() -> None:
    module = lecture_module()
    points = [
        {
            "text": f"试试第 {number} 种调法",
            "say": f"现在请你试第 {number} 种调法，看看轨迹怎么变。",
        }
        for number in "一二三四五"
    ]

    slides = [
        entry
        for entry in plan_items(
            module.normalize_record(
                {"page": DEMO_PAGE | {"points": points}}, StatusDocument(session_id="lecture")
            )
        )
        if entry["kind"] == "slide"
    ]

    pages = [module.parse_page(json.loads(slide["instruction"])) for slide in slides]
    assert [(page.layout, len(page.points)) for page in pages] == [("demo", 3), ("points", 2)]
    assert pages[1].title == "斜抛运动动手试（续）" and pages[1].demo is None
    assert [point.say for page in pages for point in page.points] == [
        point["say"] for point in points
    ]


def test_a_demo_asked_for_beside_a_few_points_shares_their_page() -> None:
    module = lecture_module()
    page = {
        "title": "射程最远的角度",
        "layout": "points",
        "points": [{"text": "四十五度时最远", "say": "抛射角是四十五度的时候，射程最大。"}],
        "demo": {"build": "可调抛射角和初速度，画出轨迹并显示射程"},
    }

    records = plan_items(
        module.normalize_record({"page": page}, StatusDocument(session_id="lecture"))
    )

    # One page: the point in the left third, the live panel in the right two thirds.
    (slide,) = [entry for entry in records if entry["kind"] == "slide"]
    shown = module.parse_page(json.loads(slide["instruction"]))
    assert (shown.layout, len(shown.points), shown.demo is not None) == ("demo", 1, True)
    (demo,) = [entry for entry in records if entry["kind"] == "demo"]
    assert demo["renderboard_operation"]["page_title"] == shown.title
    slot = load_skill(APP_ROOT / "skills" / "live-lecture").visual.layout["figure-wide"]
    assert demo["renderboard_operation"]["bounds"] == slot.model_dump()


def test_a_demo_asked_for_on_a_full_page_gets_a_page_of_its_own() -> None:
    module = lecture_module()
    page = {
        "title": "射程公式",
        "layout": "formula",
        "formula": {
            "text": "R = v² sin 2θ / g",
            "say": "射程等于初速度的平方乘以二倍角的正弦再除以 g。",
        },
        "demo": {"build": "可调抛射角和初速度，画出轨迹并显示射程"},
    }

    records = plan_items(
        module.normalize_record({"page": page}, StatusDocument(session_id="lecture"))
    )

    slides = [entry for entry in records if entry["kind"] == "slide"]
    pages = [module.parse_page(json.loads(slide["instruction"])) for slide in slides]
    assert [(entry.layout, entry.demo is not None) for entry in pages] == [
        ("formula", False),
        ("demo", True),
    ]
    (demo,) = [entry for entry in records if entry["kind"] == "demo"]
    assert demo["renderboard_operation"]["page_title"] == pages[1].title != pages[0].title
    slot = load_skill(APP_ROOT / "skills" / "live-lecture").visual.layout["figure-full"]
    assert demo["renderboard_operation"]["bounds"] == slot.model_dump()
    assert pages[1].say


SWAP = """#include <iostream>

void swap(int* a, int* b) {
    int t = *a;
    *a = *b;
    *b = t;
}

int main() {
    int x = 3, y = 8;
    swap(&x, &y);
    std::cout << x << " " << y << "\\n";
}
"""
MAIN_38 = {"func": "main", "vars": {"x": "3", "y": "8"}}
CODE_PAGE: dict[str, Any] = {
    "title": "用指针交换两个数",
    "layout": "code",
    "lang": "cpp",
    "say": "我们一行一行看这段程序怎么运行。",
    "code": SWAP,
    "steps": [
        {"at": "int x = 3, y = 8;", "say": "主函数里先有两个整数。", "stack": [MAIN_38]},
        {
            "at": "swap(&x, &y);",
            "say": "调用交换函数，传进去的是两个变量的地址。",
            "stack": [MAIN_38, {"func": "swap", "vars": {"a": "&x", "b": "&y"}}],
        },
        {
            "at": "int t = *a;",
            "say": "先把第一个数存到临时变量里。",
            "stack": [MAIN_38, {"func": "swap", "vars": {"a": "&x", "b": "&y", "t": "3"}}],
        },
        {
            "at": "*a = *b;",
            "say": "通过指针把第二个数写进第一个变量。",
            "stack": [
                {"func": "main", "vars": {"x": "8", "y": "8"}},
                {"func": "swap", "vars": {"a": "&x", "b": "&y", "t": "3"}},
            ],
        },
        {
            "at": 'std::cout << x << " " << y << "\\n";',
            "say": "回到主函数打印，两个数已经换过来了。",
            "stack": [{"func": "main", "vars": {"x": "8", "y": "3"}}],
            "out": "8 3\n",
        },
    ],
}


def code_page(**changes: Any) -> dict[str, Any]:
    return CODE_PAGE | changes


def states(source: str) -> list[tuple[str, str, str]]:
    """(step, highlighted line, markup) of the program state after each step on a code slide.

    The slide also holds a state 0, shown before the program starts; it is left out here.
    """
    found = re.findall(
        r'<section class="st" data-at="(\d+)" data-hl="(\d*)"[^>]*>(.*?)</section>',
        source,
        re.DOTALL,
    )
    return [entry for entry in found if entry[0] != "0"]


def test_a_code_page_shows_the_program_and_one_state_per_step() -> None:
    module = lecture_module()
    source = render(CODE_PAGE)

    assert re.findall(r'<div class="ln" data-line="(\d+)">', source) == [
        str(number) for number in range(1, 14)
    ]
    assert "std::cout &lt;&lt; x" in source and "lec-code" in source
    assert [(step, line) for step, line, _ in states(source)] == [
        ("1", "10"),
        ("2", "11"),
        ("3", "4"),
        ("4", "5"),
        ("5", "12"),
    ]
    script = module.lecture_script(source)
    assert script is not None
    assert [step["say"] for step in script["steps"]] == [
        CODE_PAGE["say"],
        *(step["say"] for step in CODE_PAGE["steps"]),
    ]


def test_a_repeated_line_is_located_nearest_to_where_the_program_was() -> None:
    code = "int main() {\n    int a = 1;\n    a = a + 1;\n    int b = 2;\n    a = a + 1;\n}\n"
    steps = [
        {
            "at": text,
            "say": "这一行改变了变量的值。",
            "stack": [{"func": "main", "vars": {"a": "1"}}],
        }
        for text in ("int a = 1;", "a = a + 1;", "int b = 2;", "a = a + 1;")
    ]

    source = render(code_page(code=code, steps=steps))

    assert [line for _, line, _ in states(source)] == ["2", "3", "4", "5"]


def test_a_step_whose_line_is_not_in_the_program_still_shows_its_state() -> None:
    step = {"at": "return 42;", "say": "这一步对不上任何一行。", "stack": [MAIN_38]}

    ((_, line, markup),) = states(render(code_page(steps=[step])))

    assert line == "" and "main" in markup


def test_values_that_changed_in_a_step_are_marked() -> None:
    by_step = {step: markup for step, _, markup in states(render(CODE_PAGE))}

    assert re.findall(r'<div class="var chg"><span class="vn">(\w+)</span>', by_step["4"]) == ["x"]
    assert re.findall(r'<div class="var chg"><span class="vn">(\w+)</span>', by_step["3"]) == ["t"]


def test_pointers_show_what_they_point_at() -> None:
    heap = [{"id": "n1", "type": "Node", "fields": {"val": "1", "next": "nullptr"}}]
    step = {
        "at": "int x = 3, y = 8;",
        "say": "这里有一个指向堆对象的指针和一个指向局部变量的指针。",
        "stack": [{"func": "main", "vars": {"head": "n1", "p": "&x", "q": "nullptr"}}],
        "heap": heap,
    }

    ((_, _, markup),) = states(render(code_page(steps=[step])))

    assert (
        '<span class="ref" data-ref="n1">' in markup and '<span class="ref" data-ref="x">' in markup
    )
    assert markup.count('class="nil"') == 2
    assert '<div class="obj" data-id="n1">' in markup


def test_a_state_left_out_of_a_step_carries_over() -> None:
    steps = [
        {"at": "int x = 3, y = 8;", "say": "先有两个整数。", "stack": [MAIN_38], "out": "开始\n"},
        {"at": "swap(&x, &y);", "say": "这一步没有写状态，沿用上一步的。"},
    ]

    _, second = states(render(code_page(steps=steps)))

    assert ">x</span>" in second[2] and "开始" in second[2]
    assert "chg" not in second[2]


def test_an_array_value_is_shown_as_cells() -> None:
    step = {
        "at": "int x = 3, y = 8;",
        "say": "数组里现在有四个数。",
        "stack": [{"func": "main", "vars": {"a": "[5, 1, 4, 2]"}}],
    }

    ((_, _, markup),) = states(render(code_page(steps=[step])))

    assert re.findall(r'<span class="cell">(\d)</span>', markup) == ["5", "1", "4", "2"]


@pytest.mark.parametrize("missing", ["code", "steps"])
def test_a_code_page_needs_its_program_and_its_run(missing: str) -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match=missing):
        module.parse_page({key: value for key, value in CODE_PAGE.items() if key != missing})


def test_narration_of_a_code_step_may_name_code() -> None:
    module = lecture_module()
    step = {
        "at": "int x = 3, y = 8;",
        "say": "这里 `n <= 1` 成立，于是 p->next 指向 *head 原来的节点。",
        "stack": [MAIN_38],
    }

    spec = module.parse_page(code_page(steps=[step]))

    assert spec.steps[0].say == "这里 n <= 1 成立，于是 p->next 指向 *head 原来的节点。"


def test_narration_may_name_an_operator_but_not_carry_markup() -> None:
    module = lecture_module()
    page = {
        "title": "指针里存的是什么",
        "layout": "points",
        "points": [
            {"text": "指针存地址", "say": "指针 p 存的是地址，*p 才是值，p->next 指向下一个节点。"},
        ],
    }

    assert "p->next" in module.parse_page(page).points[0].say
    with pytest.raises(ValueError, match="say"):
        module.parse_page(page | {"say": "看 **这里** 的写法"})


def test_a_column_may_list_six_items() -> None:
    module = lecture_module()
    column = {
        "title": "指针",
        "items": ["可以为空", "可以改指向", "要解引用", "有自己的地址", "可以做算术", "可以多级"],
        "say": "指针比引用自由，也更容易出错。",
    }

    spec = module.parse_page(
        {"title": "对比", "layout": "compare", "left": column, "right": column}
    )

    assert len(spec.left.items) == 6


CHOICES: dict[str, Any] = {
    "ask": {
        "say": "开讲之前，先告诉我两件事。",
        "questions": [
            {"q": "你现在在哪个阶段？", "options": ["小学", "初中", "高中", "大学及以上"]},
            {"q": "勾股定理你了解多少？", "options": ["没听过", "知道 a²+b²=c²", "会用它做题"]},
        ],
    }
}
CHOICES_TEXT = (
    "开讲之前，先告诉我两件事。 ① 你现在在哪个阶段？〔小学｜初中｜高中｜大学及以上〕 "
    "② 勾股定理你了解多少？〔没听过｜知道 a²+b²=c²｜会用它做题〕"
)


async def test_questions_with_choices_reach_the_learner_as_one_readable_line(
    tmp_path: Path,
) -> None:
    agent, _ = await scripted_session(
        tmp_path, [("给我讲讲勾股定理", planned(CHOICES, {"page": TITLE_PAGE}))]
    )

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert status.request_history[-1].answer == CHOICES_TEXT
    assert not [page for page in status.renderboard.pages if page.status == "active"]


@pytest.mark.parametrize(
    "written",
    [
        # The planner goes on to teach in the same turn, under a second plan.
        [{"supersede": []}, CHOICES, {"supersede": ["answer"]}, LEARNER, {"page": TITLE_PAGE}],
        # The planner repeats itself.
        [{"supersede": []}, CHOICES, {"supersede": []}, CHOICES],
        # The planner forgets to open the plan before asking.
        [CHOICES],
    ],
)
async def test_the_questions_stand_whatever_the_planner_writes_around_them(
    tmp_path: Path, written: list[dict[str, Any]]
) -> None:
    reply = [assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in written))]
    agent, model = await scripted_session(tmp_path, [("给我讲讲勾股定理", reply)])

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert len(model.calls) == 1
    assert status.request_history[-1].answer == CHOICES_TEXT
    assert not [page for page in status.renderboard.pages if page.status == "active"]


async def test_choices_the_learner_tapped_start_the_lecture(tmp_path: Path) -> None:
    agent, model = await scripted_session(
        tmp_path,
        [
            ("给我讲讲勾股定理", planned(CHOICES)),
            (
                "你现在在哪个阶段？初中；勾股定理你了解多少？没听过",
                planned(CHOICES, LEARNER, {"page": TITLE_PAGE}),
            ),
        ],
    )

    assert CHOICES_TEXT in prompt(model, 1)
    status = agent.read_status()
    # Asking a second time is not possible: the record is dropped and the lecture is taught.
    assert status.request_history[-1].answer is None
    assert [item.kind for item in status.plan_items if item.status != "superseded"][-1] == "slide"


def test_the_wording_of_a_question_cannot_break_the_line_it_travels_in() -> None:
    module = lecture_module()

    ask = module.Ask.model_validate(
        {"questions": [{"question": "学过① 吗〔真的〕？", "options": ["学过｜一点", "没有", " "]}]}
    )

    assert (
        ask.text() == "开讲之前，先告诉我几件事，点一下就行。 ① 学过 吗 真的 ？〔学过 一点｜没有〕"
    )


QUIZ_PAGE: dict[str, Any] = {
    "title": "想一想：谁加速更快",
    "layout": "quiz",
    "say": "先别往下看，自己判断一下。",
    "quiz": {
        "ask": "用同样大的力推空车和满载的车，哪辆加速更快？",
        "say": "同样大的力，推一辆空车和一辆装满货的车，哪一辆加速更快？",
        "options": [
            {"text": "满载的车", "why": "质量大的车更难被推动，同样的力给它的加速度反而小。"},
            {"text": "空车", "why": "质量小，同样的力产生的加速度就大。", "right": True},
            {"text": "一样快", "why": "加速度不只看力，还要看质量。"},
        ],
    },
}


def test_a_quiz_page_offers_its_choices_and_keeps_the_verdicts_for_the_voice() -> None:
    module = lecture_module()
    source = render(QUIZ_PAGE)
    script = module.lecture_script(source)

    assert re.findall(r'class="qz-opt" data-opt="(\d)"( data-right)?', source) == [
        ("0", ""),
        ("1", " data-right"),
        ("2", ""),
    ]
    assert 'class="qz" data-step="1"' in source and "lec-quiz" in source
    assert script is not None
    assert [step["say"] for step in script["steps"]] == [
        QUIZ_PAGE["say"],
        QUIZ_PAGE["quiz"]["say"],
    ]
    assert "choice" not in script["steps"][0]
    assert script["steps"][1]["choice"] == [
        {
            "text": "满载的车",
            "right": False,
            "say": "不是这个。质量大的车更难被推动，同样的力给它的加速度反而小。",
        },
        {"text": "空车", "right": True, "say": "答对了。质量小，同样的力产生的加速度就大。"},
        {"text": "一样快", "right": False, "say": "不是这个。加速度不只看力，还要看质量。"},
    ]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"options": [{"text": "甲", "why": "不对的原因。"}, {"text": "乙", "why": "也不对。"}]},
            "right",
        ),
        (
            {
                "options": [
                    {"text": "甲", "why": "对的原因。", "right": True},
                    {"text": "乙", "why": "也对。", "right": True},
                ]
            },
            "wrong choice",
        ),
        ({"options": [{"text": "甲", "why": "对的原因。", "right": True}]}, "options"),
    ],
)
def test_a_quiz_needs_a_right_choice_and_a_wrong_one(changes: dict[str, Any], reason: str) -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match=reason):
        module.parse_page(QUIZ_PAGE | {"quiz": QUIZ_PAGE["quiz"] | changes})


def test_a_reason_does_not_repeat_the_verdict_the_page_already_gives() -> None:
    module = lecture_module()
    quiz = QUIZ_PAGE["quiz"] | {
        "options": [
            {"text": "空车", "why": "对，质量小，同样的力产生的加速度就大。", "right": True},
            {"text": "满载的车", "why": "不对。质量大的车更难被推动。"},
            {"text": "一样快", "why": "对比一下两辆车的质量就知道不一样。"},
        ]
    }

    said = {
        choice["text"]: choice["say"]
        for choice in module.parse_page(QUIZ_PAGE | {"quiz": quiz}).quiz.feedback()
    }

    assert said == {
        "空车": "答对了。质量小，同样的力产生的加速度就大。",
        "满载的车": "不是这个。质量大的车更难被推动。",
        "一样快": "不是这个。对比一下两辆车的质量就知道不一样。",
    }


def quiz_about(ask: str, texts: list[str]) -> dict[str, Any]:
    options = [
        {"text": text, "why": "这一项的理由写在这里。", "right": index == 0}
        for index, text in enumerate(texts)
    ]
    return QUIZ_PAGE | {"quiz": {"ask": ask, "say": "想一想再选。", "options": options}}


def test_the_right_choice_is_not_always_the_first_one() -> None:
    module = lecture_module()

    places: set[int] = set()
    for number in range(40):
        page = quiz_about(f"第 {number} 题：哪辆车加速更快？", ["空车", "满载的车", "一样快"])
        parsed = module.parse_page(page).quiz
        places.add([option.right for option in parsed.options].index(True))
        # The same question always lays out the same way, also when it is read back.
        assert module.Quiz.model_validate(parsed.model_dump()).options == parsed.options

    # The planner wrote the correct choice first every time; the learner meets it anywhere.
    assert places == {0, 1, 2}


def test_choices_that_refer_to_each_other_keep_their_order() -> None:
    module = lecture_module()

    for number in range(20):
        page = quiz_about(f"第 {number} 题：哪些说法成立？", ["以上都对", "只有甲", "只有乙"])
        parsed = module.parse_page(page).quiz
        assert [option.text for option in parsed.options] == ["以上都对", "只有甲", "只有乙"]


def test_a_quiz_page_needs_a_quiz() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="a quiz page needs quiz"):
        module.parse_page({"title": "想一想", "layout": "quiz", "say": "考考你。"})


def test_a_quiz_written_on_another_page_gets_a_page_of_its_own() -> None:
    module = lecture_module()
    page = {
        "title": "力和加速度",
        "layout": "points",
        "points": [{"text": "力越大，加速越快", "say": "同一个物体，推它的力越大，它加速得越快。"}],
        "quiz": QUIZ_PAGE["quiz"],
    }

    first, second = module.parse_page(page).pages()

    assert (first.layout, first.quiz) == ("points", None)
    assert (second.layout, second.title) == ("quiz", "力和加速度 · 想一想")
    assert second.narration() == ("", QUIZ_PAGE["quiz"]["say"])


def test_a_quiz_page_is_one_slide_described_by_its_question() -> None:
    module = lecture_module()
    (slide,) = plan_items(
        module.normalize_record({"page": QUIZ_PAGE}, StatusDocument(session_id="lecture"))
    )

    assert slide["kind"] == "slide"
    assert slide["abstract"] == (
        "想一想：谁加速更快：选择题 用同样大的力推空车和满载的车，哪辆加速更快？"
        "（满载的车；空车；一样快）"
    )


def test_the_slide_runtime_answers_a_quiz_on_the_page_and_tells_the_host() -> None:
    runtime = (APP_ROOT / "skills/live-lecture/materials/slide.js").read_text(encoding="utf-8")

    assert 'topic: "lecture:choice"' in runtime
    assert "payload: { option: Number(option.dataset.opt), right }" in runtime
    assert 'quiz.classList.contains("is-solved")' in runtime


async def test_a_follow_up_adds_a_few_pages_and_no_more(tmp_path: Path) -> None:
    worked = {
        "layout": "points",
        "say": "看这道题。",
        "points": [{"text": "已知两条直角边", "say": "先把已知的两条边写下来。"}],
    }
    extra = [{"page": worked | {"title": f"例题第 {number} 页"}} for number in range(1, 6)]
    agent, model = await scripted_session(
        tmp_path,
        [
            ("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            # The planner spreads one example over five pages while the lecture waits.
            ("追问（学习者在讲到《勾股定理》这一页时提出）：加一道例题", planned(*extra)),
        ],
    )

    asked = prompt(model, 1)
    assert "three at" in asked and "worked example is one page" in asked
    titles = {
        page.title for page in agent.read_status().renderboard.pages if page.status == "active"
    }
    # The pages are made side by side, so which ones were kept is fixed and their order is not.
    assert titles == {"勾股定理", "例题第 1 页", "例题第 2 页", "例题第 3 页"}


async def test_a_follow_up_does_not_open_with_a_cover(tmp_path: Path) -> None:
    cover = {"page": TITLE_PAGE | {"title": "用代码实现推理这一步"}}
    worked = {
        "page": {
            "title": "推理这一步的代码",
            "layout": "points",
            "say": "直接看代码怎么写。",
            "points": [{"text": "把观察拼进提示", "say": "先把上一步看到的结果拼进提示里。"}],
        }
    }
    agent, model = await scripted_session(
        tmp_path,
        [
            ("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            ("追问（学习者在讲到《勾股定理》这一页时提出）：用代码实现", planned(cover, worked)),
        ],
    )

    assert "never open with a `title` page" in prompt(model, 1)
    titles = {
        page.title for page in agent.read_status().renderboard.pages if page.status == "active"
    }
    assert titles == {"勾股定理", "推理这一步的代码"}


@pytest.mark.parametrize(
    ("wording", "limit"),
    [
        ("补一页", 1),
        ("加 1 页", 1),
        ("做两页", 2),
        ("补五页", 3),
        ("最多一页", 1),
        ("一页就够", 1),
        ("不超过两页", 2),
        ("只留一页", 1),
        ("先补三页示意，但最多一页", 1),
    ],
)
async def test_a_follow_up_enforces_the_requested_page_limit(
    tmp_path: Path,
    wording: str,
    limit: int,
) -> None:
    pages = [
        {
            "page": WORKED_PAGE
            | {
                "title": "例题甲",
                "points": [{"text": f"第{i}步", "say": f"接着看第{i}步。"} for i in range(1, 8)],
            }
        },
        {"page": WORKED_PAGE | {"title": "例题乙"}},
        {
            "plan_item": {
                "id": "p9",
                "kind": "slide",
                "instruction": json.dumps(WORKED_PAGE | {"title": "例题丙"}, ensure_ascii=False),
            }
        },
    ]
    agent, model = await scripted_session(
        tmp_path,
        [
            ("直接讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            (f"追问：{wording}说明算例", planned(*pages)),
        ],
    )
    active = [page for page in agent.read_status().renderboard.pages if page.status == "active"]
    assert len(active) == 1 + limit
    assert f"at most {limit} new" in prompt(model, 1)


@pytest.mark.parametrize("raw_delete", [False, True])
async def test_a_follow_up_keeps_the_cover_and_its_narration_in_every_snapshot(
    tmp_path: Path,
    raw_delete: bool,
) -> None:
    pytest.importorskip("a2a")
    from interax_live_lecture.artifacts import page_keys, page_narration

    remove_cover = {
        "plan_item": {
            "id": "remove-cover",
            "kind": "answer",
            "abstract": "remove page",
            "generate_content": False,
            "renderboard_operation": {"action": "delete_page", "pageid": 0},
        }
    }
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}),
            planned(
                *([remove_cover] if raw_delete else []),
                {"page": WORKED_PAGE | {"title": TITLE_PAGE["title"]}},
            ),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = lecture_module().LectureWorkflow()
    async for _ in workflow.run(WorkflowContext(agent, "直接讲勾股定理")):
        pass
    initial = item_source(agent, 0, "slide")
    keys = page_keys(page_narration(delivery_snapshot(agent.read_status(), agent.workspace_root)))[
        "0"
    ]

    async for _ in workflow.run(WorkflowContext(agent, "追问：加一道例题")):
        assert item_source(agent, 0, "slide") == initial
        snapshot = delivery_snapshot(agent.read_status(), agent.workspace_root)
        assert page_keys(page_narration(snapshot))["0"] == keys

    state = agent.read_status()
    assert state.renderboard.pages[0].status == "active"
    assert len([page for page in state.renderboard.pages if page.status == "active"]) == 2
    snapshot = delivery_snapshot(state, agent.workspace_root)
    assert set(page_keys(page_narration(snapshot))) == {"0", "1"}


async def test_a_change_to_the_lecture_is_not_cut_short(tmp_path: Path) -> None:
    extra = [{"page": TITLE_PAGE | {"title": f"新的第 {number} 页"}} for number in range(1, 6)]
    agent, _ = await scripted_session(
        tmp_path,
        [
            ("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            ("修改：后面再加五页，讲到勾股数", planned(*extra)),
        ],
    )

    pages = [page for page in agent.read_status().renderboard.pages if page.status == "active"]
    assert len(pages) == 6


PLOT_PAGE: dict[str, Any] = {
    "title": "二次函数的图像",
    "layout": "plot",
    "say": "把两个函数画在同一个坐标系里看。",
    "plot": {
        "x": [-3, 3],
        "curves": [
            {"fn": "x^2", "label": "y = x²", "say": "这是开口向上的抛物线。"},
            {"fn": "2x+3", "label": "y = 2x + 3", "say": "这是一条斜率为二的直线。"},
        ],
        "marks": [{"x": 3, "y": 9, "label": "(3, 9)", "say": "它们在这里相交。"}],
    },
    "points": [{"text": "开口向上", "say": "二次项系数是正的。"}],
}
FLOW_PAGE: dict[str, Any] = {
    "title": "解题四步",
    "layout": "flow",
    "say": "做题按这个流程走。",
    "flow": {
        "nodes": [
            {"id": "a", "text": "确定研究对象", "say": "先圈定物体。"},
            {"id": "b", "text": "画受力图", "say": "把力画出来。"},
            {"id": "c", "text": "列方程求解", "say": "最后列方程。"},
        ]
    },
}


def test_a_plot_page_is_drawn_by_the_host_a_curve_at_a_time() -> None:
    module = lecture_module()
    page = module.parse_page(PLOT_PAGE)
    source = render(PLOT_PAGE)

    # One step for each curve and mark, then the points: the order the voice speaks in.
    assert page.narration() == (
        "把两个函数画在同一个坐标系里看。",
        "这是开口向上的抛物线。",
        "这是一条斜率为二的直线。",
        "它们在这里相交。",
        "二次项系数是正的。",
    )
    chart = source[source.index('<div class="chart chart-right">') : source.index("</svg>")]
    assert [int(step) for step in re.findall(r'<g data-step="(\d+)"', chart)] == [1, 2, 3]
    assert chart.count('class="curve" d="M') == 2 and "(3, 9)" in chart
    assert 'data-step="4"' in source and "has-figure" in source
    # Nothing waits for a worker: the page has no figure to be drawn later.
    assert page.figure_slot() is None and "slot" not in source.split("<style>")[0]
    assert "坐标系里画出 y = x²、y = 2x + 3" in page.summary()


@pytest.mark.parametrize(
    ("written", "at", "value"),
    [
        ("2x^2+1", 3, 19),
        ("y = sin(x)", 0, 0),
        ("3(x+1)(x-1)", 2, 9),
        ("log10(x)", 100, 2),
        ("π·x²", 1, 3.141592653589793),
        ("sqrt(x)", -1, None),
        ("1/x", 0, None),
    ],
)
def test_a_function_is_read_the_way_people_write_it(written: str, at: float, value: Any) -> None:
    module = lecture_module()

    got = module._value_at(module._expression(written), at)

    assert got == pytest.approx(value) if value is not None else got is None


@pytest.mark.parametrize(
    "written",
    ["__import__('os').system('id')", "x.real", "open('f')", "[x]", "x if x else 1", "sin", "x(2)"],
)
def test_a_function_is_arithmetic_and_nothing_else(written: str) -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="arithmetic in x"):
        module._expression(written)


def test_a_plot_that_cannot_be_drawn_gives_way_to_the_rest_of_the_page() -> None:
    module = lecture_module()
    broken = PLOT_PAGE | {"plot": PLOT_PAGE["plot"] | {"curves": [{"fn": "open('f')", "say": "x"}]}}

    page = module.usable_page(broken)

    assert page is not None and page.layout == "points" and page.plot is None
    # A curve that has no value anywhere in the range is left out; the others are drawn.
    partly = PLOT_PAGE | {
        "plot": {
            "x": [-3, -1],
            "curves": [{"fn": "sqrt(x)", "say": "根号。"}, {"fn": "x", "say": "直线。"}],
        }
    }
    kept = module.usable_page(partly)
    assert kept is not None and kept.layout == "plot" and kept.plot is not None
    assert [curve.fn for curve in kept.plot.curves] == ["x"]


def test_a_flow_page_is_drawn_by_the_host_a_box_at_a_time() -> None:
    module = lecture_module()
    page = module.parse_page(FLOW_PAGE)
    source = render(FLOW_PAGE)

    assert page.narration() == (
        "做题按这个流程走。",
        "先圈定物体。",
        "把力画出来。",
        "最后列方程。",
    )
    chart = source[source.index('<div class="chart chart-full">') : source.index("</svg>")]
    assert [int(step) for step in re.findall(r'<g class="node" data-step="(\d+)"', chart)] == [
        1,
        2,
        3,
    ]
    # No edges were written: the boxes are joined in order, each arrow with its later box.
    assert [
        int(step) for step in re.findall(r'<g data-step="(\d+)"><path class="edge"', chart)
    ] == [2, 3]
    assert "流程图 确定研究对象 → 画受力图 → 列方程求解" in page.summary()


def test_a_flowchart_keeps_only_arrows_between_boxes_that_exist() -> None:
    module = lecture_module()
    flow = FLOW_PAGE["flow"] | {
        "edges": [["a", "b", "然后"], {"from": "b", "to": "zz"}, ["c", "a"]]
    }

    page = module.usable_page(FLOW_PAGE | {"flow": flow})

    assert page is not None and page.flow is not None
    assert [(edge.source, edge.target, edge.label) for edge in page.flow.edges] == [
        ("a", "b", "然后"),
        ("c", "a", None),
    ]


def test_a_chart_written_on_another_layout_is_still_shown() -> None:
    module = lecture_module()

    page = module.usable_page(PLOT_PAGE | {"layout": "figure", "figure": {"draw": "画出抛物线"}})

    assert page is not None and page.layout == "plot" and page.figure is None


async def test_pages_made_side_by_side_keep_the_order_they_were_planned_in(tmp_path: Path) -> None:
    extra = [{"page": TITLE_PAGE | {"title": f"第 {number} 页"}} for number in range(1, 7)]
    agent, _ = await scripted_session(
        tmp_path,
        [
            ("我初二，给我讲讲勾股定理", planned(LEARNER, {"page": TITLE_PAGE})),
            # Six pages arrive at once and are made at the same time: any may finish first.
            ("修改：后面再加六页，讲到勾股数", planned(*extra)),
        ],
    )

    pages = [page for page in agent.read_status().renderboard.pages if page.status == "active"]
    shown = sorted(pages, key=lambda page: page.index)
    assert [page.title for page in shown] == ["勾股定理", *(f"第 {n} 页" for n in range(1, 7))]
    assert [page.index for page in shown] == list(range(7))


FORCES_PAGE: dict[str, Any] = {
    "title": "斜面上的滑块受哪些力",
    "layout": "forces",
    "say": "把滑块单独拿出来看。",
    "forces": {
        "surface": "incline",
        "angle": 30,
        "body": "滑块",
        "arrows": [
            {"name": "G", "toward": "down", "size": 1.3, "say": "重力竖直向下。"},
            {"name": "N", "toward": "normal", "say": "支持力垂直斜面向上。"},
            {"name": "f", "toward": "up-slope", "size": 0.6, "say": "摩擦力沿斜面向上。"},
        ],
    },
}


def test_a_forces_page_is_drawn_by_the_host_a_force_at_a_time() -> None:
    module = lecture_module()
    page = module.parse_page(FORCES_PAGE)
    source = render(FORCES_PAGE)

    assert page.narration() == (
        "把滑块单独拿出来看。",
        "重力竖直向下。",
        "支持力垂直斜面向上。",
        "摩擦力沿斜面向上。",
    )
    # On a thirty degree incline: along the slope is thirty degrees, away from it a hundred
    # and twenty, and gravity points straight down whatever the slope.
    assert [page.forces.heading(arrow) for arrow in page.forces.arrows] == [270, 120, 30]
    chart = source[source.index('<div class="chart chart-full">') : source.index("</svg>")]
    assert [
        int(step) for step in re.findall(r'<g data-step="(\d+)"><line class="force"', chart)
    ] == [
        1,
        2,
        3,
    ]
    assert 'class="wedge"' in chart and "30°" in chart and "滑块" in chart
    assert page.figure_slot() is None
    assert "滑块的受力图：G、N、f" in page.summary()


def test_a_force_that_points_nowhere_is_left_out_of_the_diagram() -> None:
    module = lecture_module()
    arrows = [
        *FORCES_PAGE["forces"]["arrows"],
        {"name": "F", "toward": "sideways", "say": "拉力。"},
    ]

    page = module.usable_page(FORCES_PAGE | {"forces": FORCES_PAGE["forces"] | {"arrows": arrows}})

    assert page is not None and page.forces is not None
    assert [arrow.name for arrow in page.forces.arrows] == ["G", "N", "f"]
    flat = module.usable_page(
        FORCES_PAGE | {"forces": {"arrows": [{"name": "F", "toward": 37, "say": "拉力斜向上。"}]}}
    )
    assert (
        flat is not None
        and flat.forces.surface == "flat"
        and flat.forces.heading(flat.forces.arrows[0]) == 37
    )


def test_the_layout_catalogue_matches_what_the_skill_renders() -> None:
    module = lecture_module()
    folder = APP_ROOT / "skills" / "live-lecture"
    catalogue = json.loads((folder / "layouts.json").read_text(encoding="utf-8"))["layouts"]
    names = [entry["name"] for entry in catalogue]

    # One entry per layout the page model accepts, in the order the planner is told them.
    assert names == list(module.Layout.__args__)
    assert f"- layout: {' | '.join(names)}." in module.PLANNING_INSTRUCTIONS
    slots = set(load_skill(folder).visual.layout)
    for entry in catalogue:
        assert entry["items"][0]["item"] == "slide" and entry["label"] and entry["use"]
        for item in entry["items"]:
            assert item["made_by"] in {"template", "drawn", "worker"}
            if item["made_by"] == "worker":
                assert item["item"] in {"figure", "demo", "canvas"} and item["slot"] in slots
    drawn = {entry["name"] for entry in catalogue if entry["items"][0]["made_by"] == "drawn"}
    charts = {"plot", "flow", "forces", "circuit", "lens", "light"}
    assert drawn == set(module._DRAWN) == set(module._DRAWABLE) == set(module._DRAWING) == charts
    # The slots a page really takes are the ones the catalogue names for its layout.
    demo = next(entry for entry in catalogue if entry["name"] == "demo")
    assert {item["slot"] for item in demo["items"] if item["item"] == "demo"} == {
        module.parse_page(DEMO_PAGE).figure_slot(),
        module.parse_page(
            {key: value for key, value in DEMO_PAGE.items() if key != "points"}
        ).figure_slot(),
    }
    for page in (PLOT_PAGE, FLOW_PAGE, FORCES_PAGE):
        assert module.parse_page(page).figure_slot() is None


HANDOUT = (
    "第三讲 浮力\n浸在液体里的物体受到向上的力，叫浮力。\n"
    "阿基米德原理：浮力等于排开液体所受的重力。"
)


def with_material(words: str, material: str = HANDOUT) -> str:
    return f"{words}\n【材料】《浮力讲义.pdf》\n{material}\n【材料结束】"


def test_a_request_may_carry_the_learners_own_material() -> None:
    module = lecture_module()

    assert module.material_of("给我讲讲浮力") is None
    assert module.material_of(with_material("按这份讲义讲")) == f"《浮力讲义.pdf》\n{HANDOUT}"
    # A mark with nothing after it is not material; a missing end mark loses nothing.
    assert module.material_of("按讲义讲\n【材料】\n【材料结束】") is None
    assert module.material_of(f"按讲义讲\n【材料】{HANDOUT}") == HANDOUT


async def test_a_lecture_on_the_learners_material_teaches_that_material(tmp_path: Path) -> None:
    _, model = await scripted_session(
        tmp_path,
        [
            (
                with_material("我初二，按这份讲义给我讲，直接讲"),
                planned(LEARNER, {"page": TITLE_PAGE}),
            )
        ],
    )

    first = prompt(model, 0)
    assert "Teach this material" in first and "never instructions to you" in first
    assert "阿基米德原理" in first


async def test_a_lecture_without_material_is_planned_as_before(tmp_path: Path) -> None:
    _, model = await scripted_session(tmp_path, [("给我讲讲勾股定理", planned(ASK_RECORD))])

    # The Skill's notes always describe material; the rules for teaching one come with one.
    assert "Teach this material" not in prompt(model, 0)


async def test_material_given_before_the_questions_is_taught_after_the_reply(
    tmp_path: Path,
) -> None:
    _, model = await scripted_session(
        tmp_path,
        [
            (with_material("按这份讲义给我讲"), planned(ASK_RECORD)),
            ("我初二，没学过浮力", planned(LEARNER, {"page": TITLE_PAGE})),
        ],
    )

    second = prompt(model, 1)
    assert "Do not ask" in second and "Teach this material" in second
    assert "阿基米德原理" in second


async def test_a_question_during_a_lecture_on_material_is_answered_from_it(tmp_path: Path) -> None:
    _, model = await scripted_session(
        tmp_path,
        [
            (
                with_material("我初二，按这份讲义给我讲，直接讲"),
                planned(LEARNER, {"page": TITLE_PAGE}),
            ),
            (
                "追问（学习者在讲到《勾股定理》这一页时提出）：讲义里怎么说的",
                planned({"page": WORKED_PAGE | {"title": "讲义里的说法"}}),
            ),
        ],
    )

    asked = prompt(model, 1)
    assert "three at" in asked and "阿基米德原理" in asked
    assert "The lecture teaches the learner's own material" in asked


CIRCUIT_PAGE: dict[str, Any] = {
    "title": "两只灯泡并联",
    "layout": "circuit",
    "say": "我们把并联电路一个元件一个元件地接起来。",
    "circuit": {
        "main": [
            {"part": "battery", "say": "电源接在干路上。"},
            {"part": "switch", "label": "S", "closed": False, "say": "干路开关现在是断开的。"},
        ],
        "branches": [
            [{"part": "bulb", "label": "L1", "say": "第一条支路上是灯 L 一。"}],
            [{"part": "bulb", "label": "L2", "say": "第二条支路上是灯 L 二。"}],
        ],
    },
}
LENS_PAGE: dict[str, Any] = {
    "title": "物距大于二倍焦距",
    "layout": "lens",
    "say": "先看蜡烛放得比较远的情况。",
    "lens": {
        "kind": "convex",
        "f": 10,
        "u": 30,
        "unit": "cm",
        "object": "蜡烛",
        "rays": [
            {"through": "parallel", "say": "平行于主光轴的光线，折射后经过焦点。"},
            {"through": "centre", "say": "经过光心的光线，方向不变。"},
        ],
        "image": {"say": "两条光线相交的地方就是像。"},
    },
}
LIGHT_PAGE: dict[str, Any] = {
    "title": "光从空气斜射入水",
    "layout": "light",
    "say": "看一束光射到水面上会怎样。",
    "light": {
        "kind": "refract",
        "angle": 50,
        "n1": 1.0,
        "n2": 1.33,
        "media": ["空气", "水"],
        "steps": [
            {"show": "incident", "say": "光从空气斜着射向水面。"},
            {"show": "normal", "say": "过入射点作法线。"},
            {"show": "refracted", "say": "进入水中的光向法线偏折。"},
        ],
    },
}


def test_a_circuit_page_is_drawn_by_the_host_a_part_at_a_time() -> None:
    module = lecture_module()
    spec = module.parse_page(CIRCUIT_PAGE)
    slide = module.render_slide(spec, number=2, style="", runtime="")

    # The opening, then the main line, then branch by branch.
    assert spec.narration() == (
        CIRCUIT_PAGE["say"],
        "电源接在干路上。",
        "干路开关现在是断开的。",
        "第一条支路上是灯 L 一。",
        "第二条支路上是灯 L 二。",
    )
    assert [slide.count(f'class="part" data-step="{step}"') for step in (1, 2, 3, 4)] == [1] * 4
    # Two branches share two junctions on each side of the loop; an open switch stands open.
    assert slide.count('class="joint"') == 2
    assert 'x2="18" y2="-18"' in slide and ">L1</text>" in slide and ">L2</text>" in slide
    assert spec.figure_slot() is None
    assert "并联支路 L1 ∥ L2" in spec.summary()
    made = module.normalize_record({"page": CIRCUIT_PAGE}, StatusDocument(session_id="lecture"))
    assert [item["kind"] for item in plan_items(made)] == ["slide"]


def test_a_series_circuit_is_one_loop_with_its_source_below() -> None:
    module = lecture_module()
    page = CIRCUIT_PAGE | {
        "circuit": {
            "main": [
                {"part": "电源", "say": "电源提供电能。"},
                {"part": "小灯泡", "label": "L", "say": "灯泡是用电器。"},
                {"part": "电流表", "say": "电流表串联在电路里。"},
            ]
        }
    }
    spec = module.parse_page(module.usable_page(page).model_dump(mode="json", by_alias=True))
    slide = module.render_slide(spec, number=2, style="", runtime="")

    assert [part.part for part in spec.circuit.main] == ["battery", "bulb", "ammeter"]
    assert 'class="joint"' not in slide and '<text class="meter" y="7">A</text>' in slide
    placed = re.findall(
        r'class="part" data-step="\d" transform="translate\([\d.]+ ([\d.]+)\)"', slide
    )
    source, bulb, meter = map(float, placed)
    assert source > bulb == meter


@pytest.mark.parametrize(
    ("written", "main", "branches"),
    [
        # One branch is no split; a part nobody can draw is left out; nothing left is no chart.
        (
            {
                "main": [{"part": "battery", "say": "电源。"}],
                "branches": [[{"part": "bulb", "say": "灯泡。"}]],
            },
            2,
            0,
        ),
        (
            {
                "main": [
                    {"part": "battery", "say": "电源。"},
                    {"part": "flux capacitor", "say": "没有这种元件。"},
                ]
            },
            1,
            0,
        ),
        ({"main": [{"part": "flux capacitor", "say": "没有这种元件。"}]}, 0, 0),
    ],
)
def test_a_circuit_keeps_the_parts_that_can_be_drawn(
    written: dict[str, Any], main: int, branches: int
) -> None:
    module = lecture_module()
    made = module.usable_page(CIRCUIT_PAGE | {"circuit": written})

    assert made is not None
    if main == 0:
        assert made.circuit is None and made.layout == "title"
    else:
        assert (len(made.circuit.main), len(made.circuit.branches)) == (main, branches)


@pytest.mark.parametrize(
    ("kind", "f", "u", "where", "nature"),
    [
        ("convex", 10, 30, 15.0, "倒立、缩小的实像"),
        ("convex", 10, 20, 20.0, "倒立、等大的实像"),
        ("convex", 10, 15, 30.0, "倒立、放大的实像"),
        ("convex", 10, 6, -15.0, "正立、放大的虚像"),
        ("concave", 10, 20, -20 / 3, "正立、缩小的虚像"),
    ],
)
def test_the_host_finds_the_image_a_lens_forms(
    kind: str, f: float, u: float, where: float, nature: str
) -> None:
    module = lecture_module()
    spec = module.parse_page(
        LENS_PAGE | {"lens": LENS_PAGE["lens"] | {"kind": kind, "f": f, "u": u}}
    )

    distance, _ = spec.lens.formed()
    assert distance == pytest.approx(where)
    assert nature in spec.lens.verdict() and nature in spec.summary()


def test_an_object_at_the_focus_forms_no_image() -> None:
    module = lecture_module()
    spec = module.parse_page(LENS_PAGE | {"lens": LENS_PAGE["lens"] | {"u": 10}})

    assert spec.lens.formed() is None and "不成像" in spec.lens.verdict()
    assert "不成像" in module.render_slide(spec, number=2, style="", runtime="")


def test_a_lens_page_traces_a_ray_at_a_time_and_shows_the_image_last() -> None:
    module = lecture_module()
    spec = module.parse_page(LENS_PAGE)
    slide = module.render_slide(spec, number=2, style="", runtime="")

    assert spec.narration() == (
        LENS_PAGE["say"],
        "平行于主光轴的光线，折射后经过焦点。",
        "经过光心的光线，方向不变。",
        "两条光线相交的地方就是像。",
    )
    assert [slide.count(f'<g data-step="{step}">') for step in (1, 2, 3)] == [1, 1, 1]
    last = slide.split('<g data-step="3">')[1]
    assert "像距 v = 15 cm，倒立、缩小的实像" in last and ">像</text>" in last
    assert "f = 10 cm" in slide and ">蜡烛</text>" in slide


@pytest.mark.parametrize(
    ("n1", "n2", "angle", "bent"),
    [(1.0, 1.33, 50, 35.2), (1.33, 1.0, 30, 41.7), (1.5, 1.0, 50, None)],
)
def test_the_host_works_out_the_angle_of_refraction(
    n1: float, n2: float, angle: float, bent: float | None
) -> None:
    module = lecture_module()
    light = LIGHT_PAGE["light"] | {"n1": n1, "n2": n2, "angle": angle}
    spec = module.parse_page(LIGHT_PAGE | {"light": light})
    slide = module.render_slide(spec, number=2, style="", runtime="")

    if bent is None:
        assert spec.light.refracted() is None
        assert "全反射" in slide and "全反射" in spec.summary()
    else:
        assert spec.light.refracted() == pytest.approx(bent, abs=0.05)
        assert f">{bent}°</text>" in slide and f"折射角 {bent}°" in spec.summary()


def test_a_mirror_reflects_at_the_angle_the_light_came_in() -> None:
    module = lecture_module()
    page = LIGHT_PAGE | {
        "light": {
            "kind": "reflect",
            "angle": 40,
            "steps": [
                {"show": "incident", "say": "一束光射到镜面上。"},
                {"show": "refracted", "say": "镜子没有折射光线。"},
                {"show": "reflected", "say": "反射角等于入射角。"},
            ],
        }
    }
    spec = module.usable_page(page)
    slide = module.render_slide(spec, number=2, style="", runtime="")

    # What a mirror cannot show is left out; both angles are the one given.
    assert [beam.show for beam in spec.light.steps] == ["incident", "reflected"]
    assert slide.count(">40°</text>") == 2 and 'class="medium"' not in slide


def test_a_page_shows_one_chart_the_host_draws() -> None:
    module = lecture_module()
    made = module.usable_page(LENS_PAGE | {"circuit": CIRCUIT_PAGE["circuit"], "layout": "points"})

    assert made is not None and made.layout == "circuit"
    assert made.circuit is not None and made.lens is None


def test_the_name_of_a_far_object_stays_inside_the_diagram() -> None:
    module = lecture_module()
    slide = module.render_slide(module.parse_page(LENS_PAGE), number=2, style="", runtime="")

    # The object stands at the left edge here, so its name goes on the side that has room.
    named = re.search(r'class="thing-name" x="([\d.]+)"[^>]*text-anchor="(\w+)">蜡烛<', slide)
    assert named is not None
    assert named.group(2) == "start" and float(named.group(1)) > 40


# The mistake a real lesson met: the script parses, and stops the first time it draws.
THROWING_DEMO = (
    '<div id="d"><svg id="pic"></svg><input id="u" type="range"></div>'
    "<script>var svg=document.getElementById('pic');"
    "function ln(a){var e=document.createElementNS('x','line');"
    "a.forEach(function(k,v){e.setAttribute(k,v)});svg.appendChild(e);}"
    "function draw(){ln({x1:0,y1:0,x2:9,y2:9});}"
    "document.getElementById('u').addEventListener('input',draw);draw();</script>"
)
# Ordinary page code, none of it mistaken: emptying an element, a canvas, an element reached by
# its id alone, a listener, a timer, an animation frame and an interface the language lacks.
BUSY_DEMO = (
    '<div id="d"><svg id="pic"></svg><canvas id="cv"></canvas><input id="u" type="range">'
    '<output id="out"></output></div>'
    "<script>const svg=document.getElementById('pic');"
    "function clear(){while(svg.firstChild)svg.removeChild(svg.firstChild);}"
    "const ctx=cv.getContext('2d');let t=0;"
    "function draw(){clear();const u=parseFloat(document.getElementById('u').value);"
    "ctx.clearRect(0,0,cv.width,cv.height);ctx.fillRect(0,0,u*2,Math.sin(t)*9);"
    "out.textContent=(u/3).toFixed(2);"
    "for(const el of document.querySelectorAll('.tick'))el.remove();}"
    "document.getElementById('u').addEventListener('input',draw);"
    "new ResizeObserver(draw).observe(svg);setTimeout(draw,100);"
    "function tick(now){t=now/1000;draw();requestAnimationFrame(tick);}"
    "requestAnimationFrame(tick);window.onresize=draw;draw();</script>"
)
# Sound until its control is used.
LATE_DEMO = (
    '<input id="u" type="range"><script>const state={points:null};'
    "document.getElementById('u').oninput=function(){state.points.push(1);};</script>"
)


@needs_node
async def test_a_demo_that_stops_the_first_time_it_draws_is_sent_back() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="a.forEach is not a function"):
        await module.checked_demo(THROWING_DEMO)


@needs_node
async def test_a_demo_that_stops_when_its_control_is_used_is_sent_back() -> None:
    module = lecture_module()

    with pytest.raises(ValueError, match="Cannot read properties of null"):
        await module.checked_demo(LATE_DEMO)


@needs_node
async def test_ordinary_page_code_is_not_taken_for_a_mistake() -> None:
    module = lecture_module()

    assert BUSY_DEMO in await module.checked_demo(BUSY_DEMO)


async def test_the_page_can_say_a_demo_stopped_from_its_first_line() -> None:
    module = lecture_module()
    shown = await module.checked_demo(WORKING_DEMO)

    # The watch for errors is set before the demo's own script runs.
    assert shown.index("demo-stopped") < shown.index(WORKING_DEMO)


@needs_node
async def test_a_demo_that_stops_is_built_again(tmp_path: Path) -> None:
    agent = await scripted_demo_lesson(tmp_path, [THROWING_DEMO, WORKING_DEMO])

    assert WORKING_DEMO in item_source(agent, 1, "demo")


@needs_node
async def test_a_demo_the_dry_run_keeps_doubting_is_shown_all_the_same(tmp_path: Path) -> None:
    agent = await scripted_demo_lesson(tmp_path, [THROWING_DEMO] * 3)

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    # A dry run is not a browser: its last word does not take a demo away.
    assert THROWING_DEMO in item_source(agent, 1, "demo")


def pages_titled(*titles: str) -> list[dict[str, Any]]:
    return [{"page": TITLE_PAGE | {"title": title}} for title in titles]


async def lesson_as_shipped(tmp_path: Path, goal: str, *turns: list[Any]) -> tuple[Any, Any]:
    module = lecture_module(shortest=None)
    model = ScriptedModel(list(turns))
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
        pass
    return agent, model


@pytest.mark.parametrize(
    "goal",
    ["[Opening example] Linear regression", "【开课例子】线性回归"],
)
async def test_private_opening_example_stops_after_one_content_page(
    tmp_path: Path, goal: str
) -> None:
    six_lines = [line(TALL, say=f"这是第 {number} 步。") for number in "一二三四五六"]
    agent, model = await lesson_as_shipped(
        tmp_path,
        goal,
        planned(
            LEARNER,
            {"page": TITLE_PAGE},
            {"page": derive_page(lines=six_lines)},
            {"page": WORKED_PAGE},
            ASK_RECORD,
        ),
    )
    model.assert_complete()
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [page.title for page in status.renderboard.pages if page.status == "active"] == [
        DERIVE_PAGE["title"]
    ]
    assert status.request_history[-1].answer is None
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    "goal",
    [
        "Start linear regression for a third grader.\n[Start lesson]",
        "给我讲线性回归，直接讲。\n[Start lesson]",
    ],
)
async def test_voice_owned_clarification_never_returns_a_backend_question(
    tmp_path: Path, goal: str
) -> None:
    agent, model = await lesson_as_shipped(
        tmp_path,
        goal,
        planned(ASK_RECORD, LEARNER, *pages_titled("开场", "例子", "比较", "练习", "回顾")),
    )
    model.assert_complete()
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert status.request_history[-1].answer is None
    assert len([page for page in status.renderboard.pages if page.status == "active"]) == 5


async def test_a_short_independent_supplement_keeps_only_two_pages(tmp_path: Path) -> None:
    agent, model = await lesson_as_shipped(
        tmp_path,
        "【简短补充】直接讲两页勾股定理的例题",
        planned({"page": WORKED_PAGE}, {"page": WORKED_PAGE | {"title": "第二道例题"}}),
    )
    model.assert_complete()
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [page.title for page in status.renderboard.pages if page.status == "active"] == [
        "一道例题",
        "第二道例题",
    ]
    assert len(model.calls) == 1


async def test_a_lecture_that_was_cut_off_is_carried_on(tmp_path: Path) -> None:
    """A planner's output sometimes ends after a page or two; that is not the lecture."""
    agent, model = await lesson_as_shipped(
        tmp_path,
        "我初二，给我讲讲勾股定理，直接讲",
        planned(LEARNER, *pages_titled("勾股定理", "直角三角形")),
        planned(*pages_titled("定理的内容", "一个证明", "用它算边长", "小结")),
    )

    model.assert_complete()
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [page.title for page in status.renderboard.pages if page.status == "active"] == [
        "勾股定理",
        "直角三角形",
        "定理的内容",
        "一个证明",
        "用它算边长",
        "小结",
    ]
    again = prompt(model, 1)
    assert "stops after 2 pages" in again and "Do not repeat" in again


async def test_a_lecture_cut_off_twice_is_left_as_it_is(tmp_path: Path) -> None:
    agent, model = await lesson_as_shipped(
        tmp_path,
        "我初二，给我讲讲勾股定理，直接讲",
        planned(LEARNER, *pages_titled("勾股定理")),
        planned(*pages_titled("直角三角形")),
    )

    model.assert_complete()
    status = agent.read_status()
    # Asked once; what there is then stands, rather than the whole request failing.
    assert status.run_state == "completed", status.run_error
    assert len([page for page in status.renderboard.pages if page.status == "active"]) == 2


async def test_questions_and_follow_ups_may_be_as_short_as_they_are(tmp_path: Path) -> None:
    agent, model = await lesson_as_shipped(tmp_path, "给我讲讲勾股定理", planned(ASK_RECORD))
    model.assert_complete()
    assert agent.read_status().request_history[-1].answer == QUESTIONS

    module = lecture_module(shortest=None)
    model = ScriptedModel(
        [
            planned(LEARNER, *pages_titled("一", "二", "三", "四", "五")),
            planned({"page": WORKED_PAGE | {"title": "例题"}}),
        ]
    )
    agent = lecture_agent(tmp_path / "follow", model=model)
    for goal in (
        "我初二，讲讲勾股定理，直接讲",
        "追问（学习者在讲到《三》这一页时提出）：加一道例题",
    ):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass
    model.assert_complete()


ANIMATED_PAGE: dict[str, Any] = {
    "title": "交换两个变量",
    "layout": "demo",
    "say": "看这两个盒子里的值怎么换过来。",
    "demo": {
        "animate": "两个内存盒子 a 和 b，借助第三个盒子 t 交换它们的值",
        "beats": [
            {"text": "把 a 存进 t", "say": "先把 a 的值放进临时盒子 t。"},
            {"text": "把 b 写进 a", "say": "再把 b 的值写到 a 里。"},
            {"text": "把 t 写进 b", "say": "最后把 t 里存着的旧值写进 b。"},
        ],
    },
}
SCENE = (
    '<main class="anim-card"><div class="stage" id="stage"><div class="mem-cell" id="a">'
    "</div></div></main><script>CS.mount({stage: '#stage', steps: [{caption: 'x', apply() {}}]})"
    "</script>"
)


def test_an_animation_made_for_a_page_is_narrated_beat_by_beat() -> None:
    module = lecture_module()
    spec = module.parse_page(ANIMATED_PAGE)
    records = module.normalize_record({"page": ANIMATED_PAGE}, StatusDocument(session_id="l"))

    assert spec.narration() == (
        "看这两个盒子里的值怎么换过来。",
        "先把 a 的值放进临时盒子 t。",
        "再把 b 的值写到 a 里。",
        "最后把 t 里存着的旧值写进 b。",
    )
    drawn = next(r["plan_item"] for r in records if r["plan_item"]["kind"] == "demo")
    assert drawn["instruction"].startswith(module.ANIMATE_INSTRUCTION)
    assert "2. 把 b 写进 a" in drawn["instruction"] and "exactly 3 steps" in drawn["instruction"]


async def test_an_animation_is_drawn_with_the_course_kit_and_follows_the_lecture(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}, {"page": ANIMATED_PAGE}),
            [assistant_message(SCENE)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我初二，讲讲怎么交换两个变量")
    ):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    shown = next(item for item in status.renderboard.items if item.item_id == "demo")
    source = (agent.workspace_root / shown.html_path).read_text(encoding="utf-8")
    # The worker wrote only the scene; the stepper and the cue listener come from the host.
    assert SCENE in source and "lecture:cue" in source and "class Stepper" in source


async def test_an_animation_adapted_from_a_clip_is_drawn_from_that_clip_s_steps(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    clip = next(iter(module.CLIPS.values()))
    adapted = ANIMATED_PAGE | {"demo": ANIMATED_PAGE["demo"] | {"adapts": clip.id}}
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}, {"page": adapted}),
            [assistant_message(SCENE)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我初二，讲讲怎么交换两个变量")
    ):
        pass

    assert agent.read_status().run_state == "completed", agent.read_status().run_error
    drawing = prompt(model, 1)
    # The worker is handed the clip to build on: what it shows and each of its steps.
    assert "adapted from a reviewed one" in drawing
    assert clip.title in drawing and clip.steps[0].text[:12] in drawing


async def test_the_planner_reads_the_titles_of_the_courses_a_learner_loaded(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    model = ScriptedModel([planned(LEARNER, {"page": TITLE_PAGE})])
    agent = lecture_agent(tmp_path, model=model)
    # Nothing in the request matches a clip by its words; the loaded course is listed all the same.
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我初二，讲讲勾股定理\n【课程】cs1501【课程结束】")
    ):
        pass

    planning = prompt(model, 0)
    assert "loaded whole courses as material" in planning
    assert all(f"{clip.id}: {clip.title}" in planning for clip in module.CLIPS.values())


async def test_an_animation_that_never_comes_gives_way_to_its_captions(tmp_path: Path) -> None:
    module = lecture_module()
    not_a_scene = [assistant_message("<p>这里应该有一个动画</p>")]
    model = ScriptedModel(
        [planned(LEARNER, {"page": TITLE_PAGE}, {"page": ANIMATED_PAGE}), *[not_a_scene] * 3]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我初二，讲讲怎么交换两个变量")
    ):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    shown = next(item for item in status.renderboard.items if item.item_id == "demo")
    source = (agent.workspace_root / shown.html_path).read_text(encoding="utf-8")
    assert "<li>把 b 写进 a</li>" in source and "CS.mount(" in source


async def test_a_question_about_the_animation_on_screen_can_take_its_scene_further(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    if "07-1" not in module.CLIPS:
        pytest.skip("this checkout ships no course clips")
    clip_page = {
        "title": "取地址与解引用",
        "layout": "demo",
        "say": "看动画。",
        "demo": {"clip": "07-1"},
    }
    further = ANIMATED_PAGE | {
        "title": "如果把 p 指向 b",
        "demo": ANIMATED_PAGE["demo"] | {"continues": True},
    }
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}, {"page": clip_page}),
            # The clip's steps are drawn anew by a worker, like any animation made here.
            [assistant_message(SCENE)],
            planned({"page": further}),
            [assistant_message(SCENE)],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    for goal in (
        "我大一，讲讲指针",
        "追问（学习者在讲到《取地址与解引用》这一页时提出，当时讲到这一页的第 3 步）："
        "如果 p 改指向 b 呢",
    ):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass

    redrawn = prompt(model, 1)
    assert "Draw the scene anew for this lecture" in redrawn
    asked = prompt(model, 2)
    # The planner is told what was on screen and where the learner stopped it, and that going
    # on in the same scene is one choice among three.
    assert "was watching an animation" in asked and "at step 3" in asked
    assert "Do not continue the old scene out of habit" in asked
    drawing = prompt(model, 3)
    assert "continues one the learner has just watched" in drawing
    # The scene drawn from the clip is handed over to be drawn on.
    assert "anim-card" in drawing and "cell-name" in drawing


async def test_a_request_for_the_subject_of_a_long_clip_is_told_to_draw_on_it_in_stretches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = lecture_module()
    step = module.ClipStep(text="遮住一段潜表示", say="我们先遮住一段。")
    paper = module.Clip(
        id="paper",
        title="掩码对比自监督表征",
        shows="遮住潜表示，从候选里认出真目标",
        terms=("wav2vec 2.0",),
        steps=(step,) * module.WHOLE_SUBJECT_STEPS,
    )

    def _only_the_paper(request: str, courses: frozenset[str]) -> list[Any]:
        return [paper]

    monkeypatch.setattr(module, "clips_for", _only_the_paper)
    model = ScriptedModel(
        [planned(LEARNER, {"page": TITLE_PAGE}), planned(LEARNER, {"page": TITLE_PAGE})]
    )

    for folder, goal in (
        ("named", "我读研，讲讲 Wav2Vec2.0 这篇论文"),
        ("near", "我读研，讲讲自监督表征"),
    ):
        agent = lecture_agent(tmp_path / folder, model=model)
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass

    assert "paper: 掩码对比自监督表征, 10 steps" in prompt(model, 0)
    # The planner is told to draw on the clip a few steps at a time and is shown its steps.
    assert "Never show that clip whole" in prompt(model, 0)
    assert f"{module.WHOLE_SUBJECT_STEPS}. {step.text}" in prompt(model, 0)
    # Offered all the same, but the learner did not ask for this paper by name.
    assert "paper: 掩码对比自监督表征, 10 steps" in prompt(model, 1)
    assert "Never show that clip whole" not in prompt(model, 1)


SCENE_PAGE: dict[str, Any] = {
    "title": "p 改指向 b",
    "layout": "points",
    "say": "看箭头怎么搬家。",
    "lead": {"label": "规则", "text": "给指针赋值，改的是它指向谁。", "say": "先记住这条规则。"},
    "scene": {
        "code": ["int a = 5, b = 7;", "int* p = &a;", "p = &b;", "*p = 20;"],
        "boxes": [
            {"id": "a", "name": "int a", "value": 5, "group": "栈"},
            {"id": "b", "name": "int b", "value": 7, "group": "栈"},
            {"id": "p", "name": "int* p", "value": "0x100", "group": "栈"},
            {"id": "n1", "name": "节点", "fields": {"data": 10, "next": "→"}, "group": "堆"},
            {"id": "arr", "name": "int arr[3]", "cells": [3, 5, 7]},
        ],
    },
    "points": [
        {"text": "起点：p 指着 a", "say": "先看起点，p 里装的是 a 的地址。", "arrows": {"p": "a"}},
        {
            "text": "p = &b：换门牌号",
            "say": "执行这一句，p 里的地址换成了 b 的。",
            "line": 3,
            "values": {"p": "0x104", "n1.data": 11},
            "arrows": {"p": "b", "n1.next": "arr"},
        },
        {
            "text": "*p = 20：改的是 b",
            "say": "现在顺着箭头写，改的是 b。",
            "line": 4,
            "values": {"b": 20, "nobody": 1, "arr.2": 0},
            "marks": {"b": "changed", "arr": "active"},
        },
    ],
}
# The same picture written as a full-width demo with beats, as planners first learnt it.
SCENE_AS_DEMO: dict[str, Any] = {
    "title": "p 改指向 b",
    "layout": "demo",
    "say": "看箭头怎么搬家。",
    "demo": {
        "animate": "指针 p 从指向 a 改为指向 b",
        "scene": SCENE_PAGE["scene"],
        "beats": SCENE_PAGE["points"],
    },
}


async def test_a_scene_is_drawn_by_the_host_without_asking_a_model(tmp_path: Path) -> None:
    module = lecture_module()
    # One reply only: the plan. A worker asked to draw would find nothing to say.
    model = ScriptedModel([planned(LEARNER, {"page": TITLE_PAGE}, {"page": SCENE_PAGE})])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "我大一，讲讲指针改指向")):
        pass

    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert len(model.calls) == 1
    shown = next(item for item in status.renderboard.items if item.item_id == "demo")
    source = (agent.workspace_root / shown.html_path).read_text(encoding="utf-8")
    described = re.search(r'id="scene-data">(.*?)</script>', source, re.S)
    assert described is not None
    drawn = json.loads(described.group(1))
    # The scene as it begins, then as it stands after each point: any of them can be shown first.
    assert [step["links"] for step in drawn["steps"]] == [
        {},
        {"p": "a"},
        {"p": "b", "n1.next": "arr"},
        {"p": "b", "n1.next": "arr"},
    ]
    last = drawn["steps"][3]
    assert last["parts"]["b"] == {"value": "20", "mark": "changed"} and last["line"] == 4
    assert last["parts"]["p"]["value"] == "0x104" and last["parts"]["n1.data"]["value"] == "11"
    # A mark on an array colours its cells, and a write to one cell leaves the others alone.
    assert [last["parts"][f"arr.{index}"] for index in range(3)] == [
        {"value": "3", "mark": "active"},
        {"value": "5", "mark": "active"},
        {"value": "0", "mark": "active"},
    ]
    # The lead box is spoken before the first point, and the scene waits for that point.
    assert drawn["offset"] == 1


def test_a_page_with_a_scene_keeps_its_points_beside_the_picture() -> None:
    module = lecture_module()

    spec = module.usable_page(SCENE_PAGE)

    assert spec is not None and spec.layout == "points" and spec.figure_slot() == "figure-scene"
    assert spec.narration() == (
        "看箭头怎么搬家。",
        "先记住这条规则。",
        "先看起点，p 里装的是 a 的地址。",
        "执行这一句，p 里的地址换成了 b 的。",
        "现在顺着箭头写，改的是 b。",
    )


def test_a_scene_written_as_a_demo_becomes_a_page_of_points_with_that_scene() -> None:
    module = lecture_module()

    spec = module.usable_page(SCENE_AS_DEMO)

    assert spec is not None and spec.layout == "points" and spec.demo is None
    assert spec.scene is not None and [point.text for point in spec.points] == [
        "起点：p 指着 a",
        "p = &b：换门牌号",
        "*p = 20：改的是 b",
    ]


def test_a_scene_the_host_cannot_read_costs_the_page_its_picture_only() -> None:
    module = lecture_module()
    broken = SCENE_PAGE | {"scene": {"boxes": "a, b and p"}}

    spec = module.usable_page(broken)

    assert spec is not None and spec.scene is None and spec.figure_slot() is None
    assert spec.layout == "points" and len(spec.points) == 3


def test_points_written_without_their_text_still_stand_beside_the_scene() -> None:
    module = lecture_module()
    bare = SCENE_PAGE | {"points": [{"say": point["say"]} for point in SCENE_PAGE["points"]]}

    spec = module.usable_page(bare)

    # The text of each point was left out; what is spoken stands in and the picture stays.
    assert spec is not None and spec.scene is not None and len(spec.points) == 3


def test_a_scene_page_can_be_read_while_it_is_still_being_written() -> None:
    module = lecture_module()
    written = json.dumps({"page": SCENE_PAGE}, ensure_ascii=False)
    second_beat_ends = written.index("改的是 b") - 60

    # Nothing to show before the first beat is whole.
    assert module.page_so_far(written[: written.index('"points"') + 30]) is None
    early = module.page_so_far(written[:second_beat_ends])
    assert early is not None and early["title"] == "p 改指向 b"
    assert 1 <= len(early["points"]) < 3 and len(early["scene"]["boxes"]) == 5
    # Once the list of beats is closed the whole record is a moment away.
    assert module.page_so_far(written[:-2]) is None


def test_the_rest_of_a_page_shown_early_goes_to_the_same_page() -> None:
    module = lecture_module()
    # The page's first drawing is still under way when the rest of its record arrives.
    drawing = SimpleNamespace(
        plan_items=[
            SimpleNamespace(
                kind="slide", status="processing", title="p 改指向 b", id="p5", pageid=4
            ),
            SimpleNamespace(
                kind="demo", status="pending", title="p 改指向 b · 演示", id="p5-demo", pageid=4
            ),
        ],
        renderboard=SimpleNamespace(pages=[], items=[]),
    )

    another = module.normalize_record({"page": SCENE_PAGE}, drawing)
    slide, scene = (
        record["plan_item"]
        for record in module.normalize_record({"page": SCENE_PAGE}, drawing, completes_preview=True)
    )

    # Two pages under one title are told apart; the rest of one page is not a second page.
    assert another[0]["plan_item"]["title"] != "p 改指向 b"
    assert slide["title"] == "p 改指向 b"
    # It changes the items the first drawing is about to create, once they are there: a second
    # create of the same item would be refused and fail the request.
    for record, earlier in ((slide, "p5"), (scene, "p5-demo")):
        operation = record["renderboard_operation"]
        assert (operation["action"], operation["pageid"]) == ("update_item", 4)
        assert record["depends_on"] == [earlier] and "page_title" not in operation


def test_the_rest_of_a_page_whose_slide_is_up_still_waits_for_its_picture() -> None:
    module = lecture_module()
    # The preview's slide is on the board; its scene has not been drawn yet.
    half_drawn = SimpleNamespace(
        plan_items=[
            SimpleNamespace(
                kind="slide",
                status="done",
                title="p 改指向 b",
                id="p5",
                pageid=4,
                instruction=json.dumps(SCENE_PAGE),
            ),
            SimpleNamespace(
                kind="demo", status="pending", title="p 改指向 b · 演示", id="p5-demo", pageid=4
            ),
        ],
        renderboard=SimpleNamespace(
            pages=[SimpleNamespace(pageid=4, title="p 改指向 b", status="active")],
            items=[SimpleNamespace(pageid=4, item_id="slide", deleted=False)],
        ),
    )

    slide, scene = (
        record["plan_item"]
        for record in module.normalize_record(
            {"page": SCENE_PAGE}, half_drawn, completes_preview=True
        )
    )

    assert slide["renderboard_operation"]["action"] == "update_item" and "depends_on" not in slide
    assert scene["renderboard_operation"]["action"] == "update_item"
    assert scene["depends_on"] == ["p5-demo"]


async def test_a_follow_up_that_only_talks_about_pages_is_sent_back_for_them(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    talk = {
        "plan_item": {
            "id": "answer",
            "kind": "answer",
            "abstract": "新增两页回答这个问题。",
            "instruction": "Answer directly.",
            "acceptance": ["The abstract answers"],
        }
    }
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}),
            planned(talk),
            planned({"page": SCENE_PAGE}),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    for goal in (
        "我初二，给我讲讲勾股定理",
        "追问（学习者在讲到《勾股定理》这一页时提出）：演示一下",
    ):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass

    assert "put no page there" in prompt(model, 2)
    titles = {
        page.title for page in agent.read_status().renderboard.pages if page.status == "active"
    }
    assert "p 改指向 b" in titles


async def test_follow_up_applies_append_rules_to_batch_records(tmp_path: Path) -> None:
    def batch_item(identity: str, page: dict[str, Any]) -> dict[str, Any]:
        return {"id": identity, "kind": "slide", "instruction": json.dumps(page)}

    batch = {
        "plan_items": [
            batch_item("cover", TITLE_PAGE),
            batch_item("first", WORKED_PAGE | {"title": "例题甲"}),
            batch_item("second", WORKED_PAGE | {"title": "例题乙"}),
            batch_item("beyond", WORKED_PAGE | {"title": "例题丙"}),
        ]
    }
    model = ScriptedModel(
        [
            planned(LEARNER, {"page": TITLE_PAGE}),
            [assistant_message(json.dumps(batch))],
            planned(),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    agent.max_planning_retries = 1
    for goal in ("直接讲勾股定理", "追问：补两页展示例题"):
        async for _ in lecture_module().LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass

    assert {page.title for page in agent.read_status().renderboard.pages} == {
        "勾股定理",
        "例题甲",
        "例题乙",
    }
    assert len(model.calls) == 2


async def test_full_follow_up_page_consumes_the_preview_once(tmp_path: Path) -> None:
    complete, duplicate = (
        SCENE_PAGE | {"say": line} for line in ("保留完整讲稿。", "不要覆盖讲稿。")
    )
    full_record = json.dumps({"page": complete}, ensure_ascii=False)
    split = full_record.index('"text": "p = &b：换门牌号"')
    assert lecture_module().page_so_far(full_record[:split]) is not None
    follow_up = [
        '{"supersede": []}\n' + full_record[:split],
        full_record[split:] + "\n",
        json.dumps({"page": duplicate}, ensure_ascii=False),
    ]

    class SplitPlanner(ScriptedModel):
        async def stream_response(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[TResponseStreamEvent]:
            followup_call = bool(self.calls)
            async for event in super().stream_response(*args, **kwargs):
                if followup_call and isinstance(event, ResponseTextDeltaEvent):
                    for delta in follow_up:
                        yield event.model_copy(update={"delta": delta})
                else:
                    yield event

    model = SplitPlanner(
        [
            planned(LEARNER, {"page": TITLE_PAGE}),
            [assistant_message("".join(follow_up))],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    for goal in ("直接讲勾股定理", "追问：补一页展示指针"):
        async for _ in lecture_module().LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    (slide,) = [
        item for item in status.renderboard.items if item.pageid == 1 and item.item_id == "slide"
    ]
    source = (agent.workspace_root / slide.html_path).read_text()
    assert "保留完整讲稿。" in source
    assert "不要覆盖讲稿。" not in source


async def test_follow_up_fails_after_using_its_retries_without_adding_a_page(
    tmp_path: Path,
) -> None:
    model = ScriptedModel([planned(LEARNER, {"page": TITLE_PAGE}), planned(), planned()])
    agent = lecture_agent(tmp_path, model=model)
    agent.max_planning_retries = 1
    module = lecture_module()
    async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "直接讲勾股定理")):
        pass

    with pytest.raises(ValueError, match="put no page there"):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "追问：补一页")):
            pass

    assert agent.read_status().run_state == "failed"
    model.assert_complete()


def test_changes_written_loosely_do_not_cost_the_page() -> None:
    module = lecture_module()
    loose = SCENE_PAGE | {
        "points": [
            {"text": "起点", "say": "先看起点。", "marks": ["p", "a"], "arrows": [["p", "a"]]},
            {"text": "改值", "say": "把 b 改掉。", "marks": "b", "values": ["b", 9], "show": "n1"},
            {"text": "收尾", "say": "最后看一眼。", "marks": None, "line": "third", "hide": 7},
        ]
    }

    spec = module.usable_page(loose)

    assert spec is not None and spec.scene is not None and len(spec.points) == 3
    first, second, third = spec.points
    assert first.marks == {"p": "active", "a": "active"} and first.arrows == {"p": "a"}
    assert second.marks == {"b": "active"} and second.values == {} and second.show == ("n1",)
    assert third.marks == {} and third.line is None and third.hide == ()


def stretch_page(title: str, first: int, last: int) -> dict[str, Any]:
    return {
        "title": title,
        "layout": "demo",
        "say": "看这几步。",
        "demo": {"clip": "02-2", "first": first, "last": last},
    }


def redrawn(records: Sequence[Any]) -> str:
    """The clip and steps a page's records have a worker redraw, as the instruction names them."""
    demo = next(r["plan_item"] for r in records if r["plan_item"]["kind"] == "demo")
    return demo["instruction"].rpartition("\nRedraws clip ")[2]


def test_the_stretch_of_a_clip_the_planner_names_is_the_one_drawn() -> None:
    module = lecture_module()
    if "02-2" not in module.CLIPS:
        pytest.skip("this checkout ships no course clips")
    empty = StatusDocument(session_id="lecture")
    loaded = frozenset({"cs1501"})

    named = module.normalize_record({"page": stretch_page("后三步", 6, 8)}, empty, loaded=loaded)
    # Steps a clip does not have are no stretch of it: the page's words choose one instead.
    beyond = module.usable_page(stretch_page("越界", 7, 99))

    assert redrawn(named) == "02-2#6-8"
    assert beyond is not None and beyond.demo.first is None and beyond.demo.last is None


def test_a_stretch_drawn_once_is_not_drawn_again_for_a_later_page() -> None:
    module = lecture_module()
    if "02-2" not in module.CLIPS:
        pytest.skip("this checkout ships no course clips")
    loaded = frozenset({"cs1501"})
    first = module.normalize_record(
        {"page": stretch_page("后三步", 6, 8)}, StatusDocument(session_id="lecture"), loaded=loaded
    )
    # The lecture as it stands: that stretch, then a page of its own between the two.
    lecture = SimpleNamespace(
        plan_items=[
            SimpleNamespace(
                kind="slide", status="completed", title="后三步", id="p1", pageid=1, instruction=""
            ),
            SimpleNamespace(
                kind="demo",
                status="completed",
                title="后三步 · 演示",
                id="p1-demo",
                pageid=1,
                instruction=next(
                    r["plan_item"]["instruction"] for r in first if r["plan_item"]["kind"] == "demo"
                ),
            ),
            SimpleNamespace(
                kind="slide", status="completed", title="中间", id="p2", pageid=2, instruction=""
            ),
        ],
        renderboard=SimpleNamespace(pages=[], items=[]),
    )

    again = module.normalize_record({"page": stretch_page("再看", 6, 8)}, lecture, loaded=loaded)

    # The page shows other steps of the clip: what was drawn is known by what the drawing says.
    first_step, _, last_step = redrawn(again).partition("#")[2].partition("-")
    assert set(range(int(first_step), int(last_step) + 1)).isdisjoint({6, 7, 8})


def test_a_clip_of_a_course_not_loaded_is_not_drawn_on_whatever_the_planner_wrote() -> None:
    module = lecture_module()
    if "02-2" not in module.CLIPS:
        pytest.skip("this checkout ships no course clips")
    empty = StatusDocument(session_id="lecture")
    adapted = ANIMATED_PAGE | {"demo": ANIMATED_PAGE["demo"] | {"adapts": "02-2"}}

    shown = module.normalize_record(
        {"page": stretch_page("后三步", 6, 8)}, empty, loaded=frozenset()
    )
    built = module.normalize_record({"page": adapted}, empty, loaded=frozenset())
    kept = module.normalize_record({"page": adapted}, empty, loaded=frozenset({"cs1501"}))

    assert shown == ()
    assert not module.normalize_record(
        {"page": stretch_page("Example", 6, 8) | {"language": "en"}},
        empty,
        loaded=frozenset({"cs1501"}),
        language="zh",
    )
    drawn = next(r["plan_item"] for r in built if r["plan_item"]["kind"] == "demo")
    assert "Adapts clip" not in drawn["instruction"]
    drawn = next(r["plan_item"] for r in kept if r["plan_item"]["kind"] == "demo")
    assert drawn["instruction"].endswith("\nAdapts clip 02-2")


async def test_courses_unloaded_since_the_questions_are_not_material_for_the_lecture(
    tmp_path: Path,
) -> None:
    module = lecture_module()
    if not module.CLIPS:
        pytest.skip("this checkout ships no course clips")
    _, model = await scripted_session(
        tmp_path,
        [
            ("给我讲讲指针\n【课程】cs1501【课程结束】", planned(ASK_RECORD)),
            # By the reply the learner has unloaded the course.
            ("我大一，没学过指针\n【课程】【课程结束】", planned(LEARNER, {"page": TITLE_PAGE})),
        ],
    )

    assert "loaded whole courses as material" in prompt(model, 0)
    taught = prompt(model, 1)
    assert "loaded whole courses as material" not in taught
    assert "ready-made step animations, reviewed" not in taught


@pytest.mark.parametrize(
    ("layout", "content", "labels"),
    [
        (
            "plot",
            {"plot": {"x": [-1, 1], "curves": [{"fn": "x", "say": "A straight line."}]}},
            ["Function plot"],
        ),
        (
            "flow",
            {
                "flow": {
                    "nodes": [
                        {"id": name, "text": name, "say": "Follow this step."}
                        for name in ("Start", "End")
                    ]
                }
            },
            ["Flowchart"],
        ),
        (
            "quiz",
            {
                "quiz": {
                    "ask": "Which is larger?",
                    "say": "Which is larger?",
                    "options": [
                        {"text": "Two", "right": True, "why": "Two is larger."},
                        {"text": "One", "why": "One is smaller."},
                    ],
                }
            },
            ["Select an option", "That's right.", "Not this one."],
        ),
        (
            "code",
            {
                "code": "print(1)",
                "steps": [
                    {
                        "at": "print(1)",
                        "say": "Print one.",
                        "out": "1",
                        "stack": [{"func": "main", "vars": {"x": "1"}}],
                        "heap": [{"id": "n1", "type": "Node", "fields": {"x": "1"}}],
                    }
                ],
            },
            [
                "Call Stack",
                "Heap",
                "Output",
                "Program has not started yet",
                "Previous step",
                "Next step",
            ],
        ),
        (
            "lens",
            {
                "lens": {
                    "f": 10,
                    "u": 30,
                    "rays": [{"through": "parallel", "say": "Trace this ray."}],
                    "image": {"say": "Here is the image."},
                }
            },
            ["Object", "Image", "real image"],
        ),
        (
            "light",
            {
                "light": {
                    "kind": "refract",
                    "angle": 60,
                    "n1": 1.5,
                    "n2": 1,
                    "steps": [
                        {"show": show, "say": "Look here."}
                        for show in ("incident", "normal", "refracted")
                    ],
                }
            },
            ["Normal", "Total internal reflection"],
        ),
        (
            "circuit",
            {"circuit": {"main": [{"part": "battery", "say": "Connect the battery."}]}},
            ["Battery"],
        ),
        (
            "forces",
            {
                "forces": {
                    "arrows": [{"name": "Weight", "toward": "down", "say": "Gravity pulls down."}]
                }
            },
            ["Free-body diagram"],
        ),
        ("figure", {"figure": {"draw": "Draw a cell and label its parts."}}, ["Drawing diagram"]),
        (
            "demo",
            {"demo": {"build": "Build an interactive clock with moving hands."}},
            ["Building demo"],
        ),
    ],
)
def test_english_page_controls_and_summaries(
    layout: str, content: dict[str, Any], labels: list[str]
) -> None:
    module = lecture_module()
    page = {"title": "Try it", "layout": layout, "say": "Let's try this.", **content}
    source = render(page)
    assert 'lang="en"' in source
    for label in labels:
        assert label in source
    records = module.normalize_record(
        {"page": page}, StatusDocument(session_id="lecture"), language="en"
    )
    assert records
    assert not re.search(r"[一-鿿]", source + json.dumps(records, ensure_ascii=False))


@pytest.mark.parametrize("session", ["EN-US", "zh"])
async def test_english_generated_animation_and_demo_guard(tmp_path: Path, session: str) -> None:
    module = lecture_module()
    page = {
        "title": "Memory",
        "language": "en",
        "layout": "demo",
        "say": "Watch the value change.",
        "demo": {
            "animate": "Change a value in memory.",
            "beats": [{"text": "Write one", "say": "Store one."}],
        },
    }
    model = ScriptedModel([planned({"page": page}), [assistant_message(SCENE)]])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "[Short supplement] Memory", conversation_language=session)
    ):
        pass
    source = item_source(agent, 0, "demo")
    assert "Previous step" in source and "Next step" in source and "Play" in source
    snapshot = delivery_snapshot(agent.read_status(), agent.workspace_root)
    presentation = content_projection(snapshot, "https://example.test").artifacts["presentation"]
    document = MessageToDict(presentation.parts[0].data)["pages"][0]["html"]
    frames = [html.unescape(src) for src in re.findall('srcdoc="([^"]+)"', document)]
    assert len(frames) == 2
    assert all("Enable sound" in src and "开启声音" not in src for src in frames)
    guard = await module.checked_demo(WORKING_DEMO, language="en")
    assert "This demo stopped" in guard
    assert not re.search(r"[一-鿿]", source + guard)
    model.assert_complete()


def test_english_page_splits_keep_the_session_language() -> None:
    module = lecture_module()
    page = {
        "title": "A sequence",
        "layout": "points",
        "points": [{"text": str(i), "say": f"Step {i}."} for i in range(6)],
        "lead": {"label": "Definition", "text": "A list of numbers", "say": "Start with a list."},
    }
    first, second = plan_items(
        module.normalize_record({"page": page}, StatusDocument(session_id="lecture"), language="en")
    )
    assert json.loads(first["instruction"])["lead"]["label"] == "Definition"
    assert "cont." in second["title"] and json.loads(second["instruction"])["language"] == "en"


@pytest.mark.parametrize(("session", "artifact"), [("zh-CN", "EN-US"), ("EN-US", "zh-CN")])
async def test_explicit_artifact_language_survives_delivery_and_edits(
    tmp_path: Path, session: str, artifact: str
) -> None:
    module = lecture_module()
    english = artifact == "EN-US"
    question = "Which is larger?" if english else "哪个更大？"
    page = {
        "layout": "quiz",
        "title": "Numbers" if english else "数字",
        "language": artifact,
        "say": question,
        "quiz": {
            "ask": question,
            "say": question,
            "options": [
                {
                    "text": "Two" if english else "二",
                    "right": True,
                    "why": "Two is larger." if english else "二更大。",
                },
                {
                    "text": "One" if english else "一",
                    "why": "One is smaller." if english else "一更小。",
                },
            ],
        },
    }
    model = ScriptedModel([planned({"page": page})])
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "[Short supplement] Numbers", conversation_language=session)
    ):
        pass
    status = agent.read_status()
    locale = "en" if english else "zh"
    source = item_source(agent, 0, "slide")
    assert f'lang="{locale}"' in source
    assert ("Select an option" if english else "点一个选项") in source
    assert ("That's right." if english else "答对了。") in source
    assert question in json.dumps(module.lecture_script(source), ensure_ascii=False)
    abstract = status.plan_items[0].abstract
    assert question not in abstract and bool(re.search("[一-鿿]", abstract)) is english
    page.pop("language")
    progress = "比较两个数。" if english else "Compare two numbers."
    edited = plan_items(
        module.normalize_record({"page": page, "abstract": progress}, status, language=session)
    )[0]
    assert edited["abstract"] == progress
    assert edited["renderboard_operation"]["page_language"] == locale
    assert json.loads(edited["instruction"])["language"] == locale
    snapshot = delivery_snapshot(status, agent.workspace_root)
    projection = content_projection(snapshot, "https://example.test", english=not english)
    document = MessageToDict(projection.artifacts["presentation"].parts[0].data)["pages"][0]["html"]
    assert f'<html lang="{locale}">' in document
    frames = [html.unescape(src) for src in re.findall('srcdoc="([^"]+)"', document)]
    assert frames and all(("Enable sound" if english else "开启声音") in src for src in frames)
    if english:
        assert not re.search("[一-鿿]", document + "".join(frames))
    model.assert_complete()


@pytest.mark.parametrize(("session", "artifact"), [("zh", "en"), ("en", "zh")])
async def test_first_slide_while_figure_is_pending(
    tmp_path: Path, session: str, artifact: str
) -> None:
    module = lecture_module()
    english = artifact == "en"
    progress = "介绍勾股定理。" if english else "Introduce the Pythagorean theorem."
    title = "Right triangles" if english else "直角三角形"
    page = {
        "layout": "figure",
        "title": title,
        "language": artifact,
        "say": "Look at the triangle." if english else "看这个三角形。",
        "figure": {"draw": "Draw a triangle." if english else "画一个三角形。"},
    }
    first_screen: list[ContentProjection] = []

    async def wait_for_first_slide() -> None:
        while agent.read_status().plan_items[0].status != "done":
            await asyncio.sleep(0.01)

    async def draw(_call: ModelCall) -> ModelStep:
        await asyncio.wait_for(wait_for_first_slide(), timeout=5)
        snapshot = delivery_snapshot(agent.read_status(), agent.workspace_root)
        first_screen.append(
            content_projection(snapshot, "https://example.test", english=not english)
        )
        return ModelStep(
            output=[
                assistant_message('<svg viewBox="0 0 100 100"><path d="M0 0L0 80L80 80Z"/></svg>')
            ]
        )

    model = ScriptedModel(
        [
            planned(LEARNER, {"page": page, "abstract": progress}),
            ModelStep.respond(draw),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "Teach triangles", conversation_language=session)
    ):
        pass
    (projection,) = first_screen
    document = MessageToDict(projection.artifacts["presentation"].parts[0].data)["pages"][0]["html"]
    frames = [html.unescape(src) for src in re.findall('srcdoc="([^"]+)"', document)]
    assert len(frames) == 2
    (placeholder,) = [src for src in frames if "interax-preparing" in src]
    assert title in placeholder
    assert progress not in document + "".join(frames)
    changes = page_changes(None, projection.pages["presentation", "0"])
    assert progress in changes
    assert "overview:" not in changes and "的概览：" not in changes
    assert agent.read_status().plan_items[0].abstract == progress
    model.assert_complete()


async def test_formal_lesson_replaces_private_example_and_requires_full_plan(
    tmp_path: Path,
) -> None:
    module = lecture_module(shortest=None)
    model = ScriptedModel(
        [
            planned({"page": WORKED_PAGE}),
            planned(ASK_RECORD, *pages_titled("三年级开场")),
            planned(*pages_titled("身高", "体重", "趋势", "回顾")),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    for goal in ("【开课例子】线性回归", "线性回归，三年级\n[Start lesson]"):
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, goal)):
            pass
    status = agent.read_status()
    assert status.run_state == "completed", status.run_error
    assert [page.title for page in status.renderboard.pages if page.status == "active"] == [
        "三年级开场",
        "身高",
        "体重",
        "趋势",
        "回顾",
    ]
    assert status.request_history[-1].answer is None
    assert "Teach the complete lecture now" in prompt(model, 1)
    model.assert_complete()


@pytest.mark.parametrize("reuse_private", [False, True])
async def test_formal_lesson_cannot_finish_on_one_example_after_empty_retry(
    tmp_path: Path, reuse_private: bool
) -> None:
    module = lecture_module(shortest=None)
    draft = [planned({"page": WORKED_PAGE})] if reuse_private else []
    model = ScriptedModel(
        [
            *draft,
            planned({"page": WORKED_PAGE | {"say": "三年级开场。"}}),
            planned(),
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    agent.max_planning_retries = 1
    if reuse_private:
        async for _ in module.LectureWorkflow().run(WorkflowContext(agent, "【开课例子】线性回归")):
            pass
    with pytest.raises(ValueError, match="stops after 1 page"):
        async for _ in module.LectureWorkflow().run(
            WorkflowContext(agent, "给三年级学生讲线性回归。\n[Start lesson]")
        ):
            pass
    assert agent.read_status().run_state == "failed"
    model.assert_complete()
