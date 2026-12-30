"""Real Chromium verification for canvas hit-testing, split figure timing, overflow, and CSP."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from interax_live_lecture import canvas_driver, canvas_guard, canvas_layout_gate, themes
from playwright.async_api import Browser, Error, async_playwright
from test_lecture import lecture_agent, lecture_module
from test_lecture_canvas import CANVAS_WITH_POINTS, DEFECTIVE_BLANK, DEFECTIVE_EXTERNAL_URL

from interax_work import WorkflowContext
from interax_work.components import component_document
from interax_work.testing import ScriptedModel, assistant_message

APP_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = APP_ROOT / "skills" / "live-lecture"
SLIDE_CSS_PATH = SKILL_DIR / "materials" / "slide.css"
SLIDE_JS_PATH = SKILL_DIR / "materials" / "slide.js"


@pytest.fixture
async def chromium_browser() -> AsyncIterator[Browser]:
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(args=["--disable-gpu"])
        except Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Install Playwright Chromium to run live-lecture browser checks")
            raise
        try:
            yield browser
        finally:
            await browser.close()


def _planned(*records: dict[str, Any]) -> list[Any]:
    lines: list[dict[str, Any]] = [{"supersede": []}, *records]
    return [assistant_message("\n".join(json.dumps(line, ensure_ascii=False) for line in lines))]


async def test_chromium_exhausted_canvas_fallback_allows_click_through_to_z0_slide(
    chromium_browser: Browser,
    tmp_path: Path,
) -> None:
    module = lecture_module()
    learner = {
        "learner": {"audience": "初中生", "known": "零基础", "style": "framework", "gaps": []}
    }
    cover = {
        "page": {
            "title": "命中测试封面",
            "layout": "title",
            "sub": "降级不拦鼠标",
            "say": "开始讲课。",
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
    async for _ in module.LectureWorkflow().run(
        WorkflowContext(agent, "我初二，直接讲光合作用\n【课程】【课程结束】")
    ):
        pass
    assert agent.read_status().run_state == "completed"

    page_html = (agent.workspace_root / "renderboard/pages/page-1.html").read_text(encoding="utf-8")
    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        await page.set_content(page_html, wait_until="load")
        await page.wait_for_timeout(320)
        hit = await page.evaluate(
            """() => {
              const el = document.elementFromPoint(640, 360);
              const canvas = document.querySelector('iframe[data-item-id="canvas"]');
              const slide = document.querySelector('iframe[data-item-id="slide"]');
              return {
                hitItemId: el?.getAttribute?.("data-item-id") ?? null,
                canvasDisplay: canvas ? getComputedStyle(canvas).display : null,
                slideDisplay: slide ? getComputedStyle(slide).display : null,
              };
            }"""
        )
        assert hit["canvasDisplay"] == "none"
        assert hit["slideDisplay"] == "block"
        assert hit["hitItemId"] == "slide"
    finally:
        await page.close()


async def test_chromium_split_figure_stays_hidden_until_its_narrated_step(
    chromium_browser: Browser,
    tmp_path: Path,
) -> None:
    module = lecture_module()
    records: list[dict[str, Any]] = [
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
                "title": "分栏配图浏览器测试",
                "layout": "title",
                "sub": "验证真实步进揭示",
                "say": "开始。",
            }
        },
        {
            "page": {
                "title": "右图第三步揭示",
                "layout": "split",
                "say": "先讲两条要点，最后再看图。",
                "split": {"side": "right", "heading": "右侧装置图", "say": "现在看右侧装置图。"},
                "figure": {"draw": "绘制实验装置示意图"},
                "points": [
                    {"text": "第一条要点", "say": "这是第一条要点。"},
                    {"text": "第二条要点", "say": "这是第二条要点。"},
                ],
            }
        },
        {
            "page": {
                "title": "左图第一步揭示",
                "layout": "split",
                "say": "先看左侧图，再讲要点。",
                "split": {"side": "left", "heading": "左侧结构图", "say": "先看左侧结构图。"},
                "figure": {"draw": "绘制完整结构示意图"},
                "points": [
                    {"text": "要点甲", "say": "这是要点甲。"},
                ],
            }
        },
    ]
    sample_svg = (
        '<svg id="fig-svg" viewBox="0 0 536 472" style="width:100%;height:100%;display:block">'
        '<rect width="536" height="472" fill="#efe9dd"/>'
        '<circle cx="268" cy="236" r="120" fill="#b03d25"/></svg>'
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
    assert agent.read_status().run_state == "completed"

    async def check_figure_visibility(
        page_file: Path, expected_by_step: list[tuple[int, bool]]
    ) -> None:
        inner_html = page_file.read_text(encoding="utf-8")
        # Host the renderboard page inside an outer iframe so parent.postMessage matches
        # component_runtime.js's `event.source === parent` check verbatim.
        host_html = (
            "<!doctype html><html><body style='margin:0'>"
            "<iframe id='board' style='width:1280px;height:720px;border:0'></iframe>"
            "</body></html>"
        )
        page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
        try:
            await page.set_content(host_html, wait_until="load")
            await page.evaluate(
                """(boardHtml) => {
                  const frame = document.getElementById('board');
                  frame.srcdoc = boardHtml;
                  window.sendCue = (step) => frame.contentWindow.postMessage(
                    {type:'interax-component-event',topic:'lecture:cue',payload:{mode:'step',step}},
                    '*'
                  );
                }""",
                inner_html,
            )
            # Wait deterministically for the nested figure srcdoc iframe to load.
            fig_frame = None
            for _ in range(40):
                for frame in page.frames:
                    try:
                        has_fig = await frame.evaluate(
                            "() => Boolean(document.getElementById('fig-svg'))"
                        )
                        if has_fig:
                            fig_frame = frame
                            break
                    except Error:
                        continue
                if fig_frame is not None:
                    break
                await page.wait_for_timeout(50)
            assert fig_frame is not None, "nested figure iframe did not load"
            for step, should_be_visible in expected_by_step:
                await page.evaluate("(s) => window.sendCue(s)", step)
                await page.wait_for_timeout(340)
                state = await fig_frame.evaluate(
                    """() => {
                      const cs = getComputedStyle(document.body);
                      return { visibility: cs.visibility, opacity: parseFloat(cs.opacity) };
                    }"""
                )
                if should_be_visible:
                    assert state["visibility"] == "visible", f"step {step} should show figure"
                    assert state["opacity"] > 0.9, f"step {step} opacity was {state['opacity']}"
                else:
                    assert state["visibility"] == "hidden", f"step {step} hid figure too late"
                    assert state["opacity"] == 0.0, f"step {step} opacity was {state['opacity']}"
        finally:
            await page.close()

    # Page 1: right-side figure with 2 points -> hidden at steps 0, 1, 2; visible at step 3.
    await check_figure_visibility(
        agent.workspace_root / "renderboard/pages/page-1.html",
        [(0, False), (1, False), (2, False), (3, True)],
    )
    # Page 2: left-side figure -> hidden at step 0; visible at step 1 and step 2.
    await check_figure_visibility(
        agent.workspace_root / "renderboard/pages/page-2.html",
        [(0, False), (1, True), (2, True)],
    )
    model.assert_complete()


@pytest.mark.parametrize("theme_name", themes.THEME_NAMES)
async def test_chromium_worst_case_chinese_timeline_and_callout_fit_within_720px(
    chromium_browser: Browser,
    theme_name: themes.ThemeName,
) -> None:
    module = lecture_module()
    css = SLIDE_CSS_PATH.read_text(encoding="utf-8")
    runtime = SLIDE_JS_PATH.read_text(encoding="utf-8")

    # Worst-case parser-accepted max-length Chinese 6-event timeline:
    # label=16 chars, title=28 chars, detail=72 chars, plus heading & subtitle.
    timeline_spec = module.parse_page(
        {
            "title": "现代计算架构从真空管到并行异构集群的完整演进脉络",
            "sub": "六个关键阶段完整展示硬件架构、编程模型与系统吞吐能力如何持续跃升",
            "layout": "timeline",
            "theme": theme_name,
            "say": "我们沿着六个历史阶段梳理计算架构演进。",
            "events": [
                {
                    "label": f"第零{idx}阶段里程碑时期年份",
                    "title": f"阶段{idx}计算体系结构核心范式转换与硬件组织方式的全面突破",
                    "detail": (
                        f"这是第{idx}阶段达到解析上限七十二字长度的中文详细说明内容，用于严格验证"
                        "在六节点纵向双列时间轴与五套主题样式下，最末行文字下边缘绝不会超出七百二十像素。"
                    )[:72],
                    "say": f"第{idx}阶段实现了关键突破。",
                }
                for idx in range(1, 7)
            ],
        }
    )

    # Worst-case parser-accepted max-length Chinese 3-point callout:
    # kicker=18 chars, headline=80 chars, detail=120 chars, 3x points=72 chars each.
    callout_spec = module.parse_page(
        {
            "title": "能量守恒定律与熵增原理在宏观热力学系统中的核心约束",
            "sub": "一条主宣言配三条达到长度上限的支撑结论，用于验证完整容纳不裁切",
            "layout": "callout",
            "theme": theme_name,
            "say": "核心结论由下方三条论据共同支撑。",
            "callout": {
                "kicker": "最核心的物理守恒与不可逆演进规律",
                "headline": (
                    "在任何孤立物理系统内部，能量总和在各种形态转化中严格保持恒定不变，"
                    "但宏观自发过程的演化方向永远指向可用能量品质下降与系统无序度单调增加的终态。"
                )[:80],
                "detail": (
                    "这条达到一百二十字符上限的补充说明用于验证居中大号核心宣言区与底部三列支撑卡片同时出现时，"
                    "即使在最紧凑的五套主题装饰边框和阴影配置下，所有文字行与容器底部依然能够完整落在视口之内不会溢出。"
                )[:120],
                "say": "能量守恒决定了总量不变，熵增决定了演化方向。",
            },
            "points": [
                {
                    "text": (
                        f"支撑论据{idx}达到七十二字长度上限，完整阐述实验观测、数学推导与工程边界条件"
                        "如何共同确保系统在各类热力学循环中严格遵守能量守恒与熵增原理。"
                    )[:72],
                    "say": f"第{idx}条支撑论据说明了边界条件。",
                }
                for idx in range(1, 4)
            ],
        }
    )

    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        for label, spec in (("timeline-6", timeline_spec), ("callout-3", callout_spec)):
            fragment = module.render_slide(spec, number=2, style=css, runtime=runtime)
            doc_html = (
                "<!doctype html><html><head><meta charset='utf-8'></head>"
                f"<body>{component_document(fragment)}</body></html>"
            )
            await page.set_content(doc_html, wait_until="load")
            await page.wait_for_timeout(320)
            metrics = await page.evaluate(
                """() => {
                  const lec = document.querySelector('.lec');
                  let maxTextBottom = 0;
                  const walker = document.createTreeWalker(lec, NodeFilter.SHOW_TEXT);
                  let node;
                  while ((node = walker.nextNode())) {
                    if (!node.nodeValue || !node.nodeValue.trim()) continue;
                    const range = document.createRange();
                    range.selectNodeContents(node);
                    const rect = range.getBoundingClientRect();
                    if (rect.height > 0 && rect.bottom > maxTextBottom) {
                      maxTextBottom = rect.bottom;
                    }
                  }
                  const cards = [...lec.querySelectorAll('.tl-card, .callout-hero, .callout-pt')];
                  const maxBoxBottom = cards.reduce(
                    (acc, el) => Math.max(acc, el.getBoundingClientRect().bottom),
                    0
                  );
                  return {
                    maxTextBottom: Math.ceil(maxTextBottom),
                    maxBoxBottom: Math.ceil(maxBoxBottom),
                    scrollHeight: lec.scrollHeight,
                  };
                }"""
            )
            assert metrics["maxTextBottom"] <= 720, (
                f"{theme_name} {label} text bottom {metrics['maxTextBottom']}px > 720px"
            )
            assert metrics["maxBoxBottom"] <= 720, (
                f"{theme_name} {label} box bottom {metrics['maxBoxBottom']}px > 720px"
            )
            assert metrics["scrollHeight"] <= 720, (
                f"{theme_name} {label} scrollHeight {metrics['scrollHeight']}px > 720px"
            )
    finally:
        await page.close()


async def test_chromium_wrap_canvas_csp_blocks_external_requests_and_fits_tall_content(
    chromium_browser: Browser,
) -> None:
    # 1. Even if an external URL bypassed static checks, wrap_canvas's CSP blocks it in Chromium,
    # while inline scripts and data: fetches continue working offline.
    hostile_fragment = (
        "<section style='padding:24px'>"
        "<h1>CSP 离线边界验证</h1>"
        "<img src='https://blocked-csp.test/pixel.png' alt='blocked'>"
        "<div id='offline-status'>pending</div>"
        "<script>"
        "fetch('https://blocked-csp.test/api').catch(() => {});"
        "const probe = new Image(); probe.src = 'https://blocked-csp.test/img2.png';"
        "fetch('data:text/plain,offline-ok').then(r => r.text()).then(t => {"
        "  document.getElementById('offline-status').textContent = t;"
        "});"
        "</script>"
        "</section>"
    )
    wrapped_csp = canvas_guard.wrap_canvas(
        hostile_fragment,
        theme_css=themes.theme_tokens_css("editorial"),
        step_count=1,
    )
    host_doc = (
        "<!doctype html><html><body style='margin:0'>"
        "<iframe id='canvas' sandbox='allow-scripts' "
        "style='width:1280px;height:720px;border:0'></iframe>"
        "</body></html>"
    )
    routed_external: list[str] = []
    csp_blocked: dict[str, str | None] = {}
    csp_console: list[str] = []
    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    await page.route(
        "https://blocked-csp.test/**",
        lambda route: (routed_external.append(route.request.url), route.abort())[1],
    )
    page.on(
        "requestfailed",
        lambda req: (
            csp_blocked.__setitem__(req.url, req.failure) if "blocked-csp.test" in req.url else None
        ),
    )
    page.on(
        "console",
        lambda msg: csp_console.append(msg.text) if "Content Security Policy" in msg.text else None,
    )
    try:
        await page.set_content(host_doc, wait_until="load")
        await page.evaluate(
            "(doc) => { document.getElementById('canvas').srcdoc = doc; }",
            component_document(wrapped_csp),
        )
        await page.wait_for_timeout(350)
        # Zero requests reach the network/route layer; Chromium blocks them via CSP.
        assert routed_external == [], f"CSP failed to block network requests: {routed_external}"
        assert csp_blocked.get("https://blocked-csp.test/pixel.png") == "csp"
        assert csp_blocked.get("https://blocked-csp.test/img2.png") == "csp"
        assert any("blocked-csp.test/api" in line for line in csp_console)
        canvas_frame = None
        for frame in page.frames:
            if await frame.evaluate("() => Boolean(document.getElementById('offline-status'))"):
                canvas_frame = frame
                break
        assert canvas_frame is not None
        status_text = await canvas_frame.evaluate(
            "() => document.getElementById('offline-status').textContent"
        )
        assert status_text == "offline-ok"

        # 2. A 2400px tall canvas scales down cleanly inside 1280x720 without clipping.
        tall_fragment = (
            "<div style='width:1280px;height:2400px;display:flex;flex-direction:column;"
            "justify-content:space-between;padding:24px'>"
            "<h1 data-step='0'>顶部标题</h1>"
            "<p id='tail' data-step='1' style='margin:0'>底部末行内容必须落在 720px 视口内</p>"
            "</div>"
        )
        wrapped_tall = canvas_guard.wrap_canvas(
            tall_fragment,
            theme_css=themes.theme_tokens_css("editorial"),
            step_count=2,
        )
        await page.evaluate(
            "(doc) => { document.getElementById('canvas').srcdoc = doc; }",
            component_document(wrapped_tall),
        )
        await page.wait_for_timeout(350)
        tall_frame = None
        for frame in page.frames:
            if await frame.evaluate("() => Boolean(document.getElementById('tail'))"):
                tall_frame = frame
                break
        assert tall_frame is not None
        tail_bottom = await tall_frame.evaluate(
            "() => document.getElementById('tail').getBoundingClientRect().bottom"
        )
        assert tail_bottom <= 720.5, f"2400px tall canvas overflowed 720px: bottom={tail_bottom}"
    finally:
        await page.close()


async def test_chromium_split_converted_to_points_keeps_figure_visible_at_steps_0_1_2(
    chromium_browser: Browser,
    tmp_path: Path,
) -> None:
    module = lecture_module()
    sample_svg = (
        '<svg id="conv-fig" viewBox="0 0 536 472" style="width:100%;height:100%;display:block">'
        '<rect width="536" height="472" fill="#efe9dd"/>'
        '<circle cx="268" cy="236" r="110" fill="#2563eb"/></svg>'
    )
    split_page = {
        "title": "分栏改要点配图",
        "layout": "split",
        "say": "先讲两条要点，最后看右图。",
        "split": {"side": "right", "heading": "右图", "say": "看右侧装置图。"},
        "figure": {"draw": "绘制实验装置示意图"},
        "points": [
            {"text": "第一条要点", "say": "第一条要点。"},
            {"text": "第二条要点", "say": "第二条要点。"},
        ],
    }
    points_page = {
        "title": "分栏改要点配图",
        "layout": "points",
        "say": "现在改为普通要点页。",
        "figure": {"draw": "绘制实验装置示意图"},
        "points": [
            {"text": "第一条要点", "say": "第一条要点。"},
            {"text": "第二条要点", "say": "第二条要点。"},
        ],
    }
    learner = {
        "learner": {
            "audience": "高中生",
            "known": "力学",
            "style": "framework",
            "theme": "editorial",
        }
    }
    cover = {"page": {"title": "封面", "layout": "title", "sub": "测试", "say": "开场。"}}
    model = ScriptedModel(
        [
            _planned(learner, cover, {"page": split_page}),
            [assistant_message(sample_svg)],
            _planned({"page": points_page}),
            [assistant_message('{"edits": []}')],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()
    async for _ in workflow.run(WorkflowContext(agent, "直接讲实验\n【课程】【课程结束】")):
        pass
    async for _ in workflow.run(
        WorkflowContext(agent, "把《分栏改要点配图》改成普通要点页保留原图")
    ):
        pass
    assert agent.read_status().run_state == "completed"

    inner_html = (agent.workspace_root / "renderboard/pages/page-1.html").read_text(
        encoding="utf-8"
    )
    host_html = (
        "<!doctype html><html><body style='margin:0'>"
        "<iframe id='board' style='width:1280px;height:720px;border:0'></iframe>"
        "</body></html>"
    )
    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        await page.set_content(host_html, wait_until="load")
        await page.evaluate(
            """(boardHtml) => {
              const frame = document.getElementById('board');
              frame.srcdoc = boardHtml;
              window.sendCue = (step) => frame.contentWindow.postMessage(
                {type:'interax-component-event',topic:'lecture:cue',payload:{mode:'step',step}},
                '*'
              );
            }""",
            inner_html,
        )
        fig_frame = None
        for _ in range(40):
            for frame in page.frames:
                try:
                    if await frame.evaluate("() => Boolean(document.getElementById('conv-fig'))"):
                        fig_frame = frame
                        break
                except Error:
                    continue
            if fig_frame is not None:
                break
            await page.wait_for_timeout(50)
        assert fig_frame is not None, "nested figure iframe did not load"
        for step in (0, 1, 2):
            await page.evaluate("(s) => window.sendCue(s)", step)
            await page.wait_for_timeout(120)
            state = await fig_frame.evaluate(
                """() => {
                  const cs = getComputedStyle(document.body);
                  return { visibility: cs.visibility, opacity: parseFloat(cs.opacity) };
                }"""
            )
            assert state["visibility"] == "visible", f"step {step} hid converted figure"
            assert state["opacity"] > 0.9, f"step {step} opacity was {state['opacity']}"
    finally:
        await page.close()
    model.assert_complete()


async def test_chromium_canvas_redraw_exposes_updated_z0_slide_while_worker_paused(
    chromium_browser: Browser,
    tmp_path: Path,
) -> None:
    import asyncio

    from test_lecture_canvas import VALID_CANVAS_FRAGMENT

    module = lecture_module()
    redraw_started = asyncio.Event()
    release_redraw = asyncio.Event()

    class PausingRedrawModel(ScriptedModel):
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            call_index = len(self.calls)
            base_stream = super().stream_response(*args, **kwargs)

            async def gated() -> Any:
                if call_index == 3:
                    redraw_started.set()
                    await release_redraw.wait()
                async for event in base_stream:
                    yield event

            return gated()

    learner = {
        "learner": {"audience": "高中生", "known": "有基础", "style": "framework", "gaps": []}
    }
    cover = {"page": {"title": "重绘命中测试", "layout": "title", "sub": "测试", "say": "开始。"}}
    updated_page = {**CANVAS_WITH_POINTS, "theme": "studio"}
    model = PausingRedrawModel(
        [
            _planned(learner, cover, {"page": CANVAS_WITH_POINTS}),
            [assistant_message(VALID_CANVAS_FRAGMENT)],
            _planned({"page": updated_page}),
            [assistant_message(VALID_CANVAS_FRAGMENT.replace("光合作用能量路径", "新版画板"))],
        ]
    )
    agent = lecture_agent(tmp_path, model=model)
    workflow = module.LectureWorkflow()
    async for _ in workflow.run(
        WorkflowContext(agent, "我高二，直接讲光合作用\n【课程】【课程结束】")
    ):
        pass

    async def run_redraw() -> None:
        async for _ in workflow.run(WorkflowContext(agent, "把《光合作用全景机制》换极客风重绘")):
            pass

    runner = asyncio.create_task(run_redraw())
    try:
        await asyncio.wait_for(redraw_started.wait(), timeout=10)
        mid_html = (agent.workspace_root / "renderboard/pages/page-1.html").read_text(
            encoding="utf-8"
        )
        page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
        try:
            await page.set_content(mid_html, wait_until="load")
            await page.wait_for_timeout(200)
            hit = await page.evaluate(
                """() => {
                  const el = document.elementFromPoint(640, 360);
                  const canvas = document.querySelector('iframe[data-item-id="canvas"]');
                  return {
                    hitItemId: el?.getAttribute?.("data-item-id") ?? null,
                    canvasDisplay: canvas ? getComputedStyle(canvas).display : null,
                  };
                }"""
            )
            assert hit["canvasDisplay"] == "none"
            assert hit["hitItemId"] == "slide"
        finally:
            await page.close()
    finally:
        release_redraw.set()
    await asyncio.wait_for(runner, timeout=15)
    assert agent.read_status().run_state == "completed"
    model.assert_complete()


async def test_chromium_parity_for_canvas_query_offscreen_div_and_svg_geometry(
    chromium_browser: Browser,
) -> None:
    # 1. querySelectorAll('canvas').forEach(...) draws 64/64 opaque pixels & passes dry-run.
    foreach_canvas = (
        '<canvas id="grid" width="8" height="8"></canvas>'
        "<script>"
        "document.querySelectorAll('canvas').forEach((el) => {"
        "  if (!(el instanceof HTMLCanvasElement)) throw new Error('expected canvas');"
        "  const ctx = el.getContext('2d');"
        "  ctx.fillStyle = '#2563eb';"
        "  ctx.fillRect(0, 0, 8, 8);"
        "});"
        "</script>"
    )
    assert await canvas_guard.checked_canvas(foreach_canvas) == foreach_canvas

    # 2. Offscreen-only canvas leaves page canvas 0/64 opaque in Chromium & is rejected by dry-run.
    offscreen_only = (
        '<canvas id="grid" width="8" height="8"></canvas>'
        "<script>"
        "const off = document.createElement('canvas');"
        "off.width = 8; off.height = 8;"
        "const ctx = off.getContext('2d');"
        "ctx.fillStyle = '#ef4444';"
        "ctx.fillRect(0, 0, 8, 8);"
        "</script>"
    )
    with pytest.raises(ValueError, match="mounted|blank|empty|drawn"):
        await canvas_guard.checked_canvas(offscreen_only)

    # 3. div is NOT HTMLCanvasElement and has no getContext in Chromium OR dry-run.
    div_bad = (
        '<div id="box">这是一段足够长用来通过静态可见字符门槛的说明容器内容，测试类型判定。'
        "确保普通容器不会被误判为画布元素，与真实浏览器保持一致。</div>"
        "<script>document.getElementById('box').getContext('2d');</script>"
    )
    with pytest.raises(ValueError, match="TypeError|getContext|not a function"):
        await canvas_guard.checked_canvas(div_bad)

    # 4. SVG2 rx-only ellipse and CSS-radius circle are 64x64 in Chromium & pass;
    #    move-only path is 0x0 in Chromium & fails.
    rx_ellipse = '<svg viewBox="0 0 100 100"><ellipse id="s" cx="50" cy="50" rx="32"/></svg>'
    css_circle = '<svg viewBox="0 0 100 100"><circle id="s" cx="50" cy="50" style="r: 32px"/></svg>'
    move_path = '<svg viewBox="0 0 100 100"><path id="s" d="M 10 10"/></svg>'
    assert canvas_guard.validate_canvas_fragment(rx_ellipse) == rx_ellipse
    assert canvas_guard.validate_canvas_fragment(css_circle) == css_circle
    with pytest.raises(ValueError, match="visible|empty|canvas"):
        canvas_guard.validate_canvas_fragment(move_path)

    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        # Check foreach_canvas opaque pixels == 64/64
        await page.set_content(f"<!doctype html><html><body>{foreach_canvas}</body></html>")
        opaque_foreach = await page.evaluate(
            """() => {
              const ctx = document.getElementById('grid').getContext('2d');
              const d = ctx.getImageData(0, 0, 8, 8).data;
              let n = 0;
              for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n += 1;
              return n;
            }"""
        )
        assert opaque_foreach == 64

        # Check offscreen_only opaque pixels == 0/64
        await page.set_content(f"<!doctype html><html><body>{offscreen_only}</body></html>")
        opaque_offscreen = await page.evaluate(
            """() => {
              const ctx = document.getElementById('grid').getContext('2d');
              const d = ctx.getImageData(0, 0, 8, 8).data;
              let n = 0;
              for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n += 1;
              return n;
            }"""
        )
        assert opaque_offscreen == 0

        # Check div instanceof HTMLCanvasElement is false and getContext throws TypeError
        await page.set_content("<!doctype html><html><body><div id='box'>hi</div></body></html>")
        div_check = await page.evaluate(
            """() => {
              const el = document.getElementById('box');
              let threwTypeError = false;
              try { el.getContext('2d'); } catch (e) { threwTypeError = e instanceof TypeError; }
              return { isCanvas: el instanceof HTMLCanvasElement, threwTypeError };
            }"""
        )
        assert div_check == {"isCanvas": False, "threwTypeError": True}

        # Check SVG bounding boxes match validator decisions
        for svg_html, expected in (
            (rx_ellipse, (64, 64)),
            (css_circle, (64, 64)),
            (move_path, (0, 0)),
        ):
            await page.set_content(f"<!doctype html><html><body>{svg_html}</body></html>")
            dims = await page.evaluate(
                "() => {"
                "  const b = document.getElementById('s').getBBox();"
                "  return [b.width, b.height];"
                "}"
            )
            assert tuple(dims) == expected
    finally:
        await page.close()


async def test_chromium_host_runtime_isolation_keeps_steps_visible_on_script_fault_and_browse_hook(
    chromium_browser: Browser,
) -> None:
    # 1. Even if a canvas fragment has a broken script (syntax error or startup throw),
    #    the pre-registered host runtime unlocks [data-step] visibility and sets data-canvas-error
    #    without suppressing pageerror.
    for label, broken_script in (
        ("syntax_error", "<script>function broken( {</script>"),
        ("runtime_throw", "<script>throw new Error('canvas boot boom');</script>"),
    ):
        fragment = (
            '<section class="board">'
            '<h1 data-step="0">主机隔离测试标题</h1>'
            '<p id="step1" data-step="1">即使画板脚本出错，这一步也绝不能被锁死在透明状态。</p>'
            "</section>"
            f"{broken_script}"
        )
        wrapped = canvas_guard.wrap_canvas(
            fragment, theme_css=":root { --bg: #faf6ef; --ink: #1f2937; }", step_count=2
        )
        page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
        page_errors: list[str] = []
        page.on("pageerror", lambda err, errors=page_errors: errors.append(str(err)))
        try:
            await page.set_content(f"<!doctype html><html><body>{wrapped}</body></html>")
            await page.wait_for_timeout(320)
            state = await page.evaluate(
                """() => {
                  const el = document.getElementById('step1');
                  return {
                    ready: document.documentElement.classList.contains('canvas-ready'),
                    canvasError: document.documentElement.getAttribute('data-canvas-error'),
                    opacity: parseFloat(getComputedStyle(el).opacity),
                  };
                }"""
            )
            assert state["ready"] is True, f"{label}: canvas-ready not set"
            assert state["opacity"] > 0.9, f"{label}: step1 locked at opacity {state['opacity']}"
            assert state["canvasError"], f"{label}: expected data-canvas-error signal"
            assert page_errors, f"{label}: expected observable pageerror (not swallowed)"
        finally:
            await page.close()

    # 2. Without lecture:cue, the 240ms browse fallback invokes custom __lectureCue(lastStep).
    hook_fragment = (
        '<section class="board">'
        '<h1 data-step="0">浏览模式兜底测试</h1>'
        '<p id="status" data-step="1">初始态</p>'
        "</section>"
        "<script>"
        "window.__calls = [];"
        "window.__lectureCue = (step, cue) => {"
        "  window.__calls.push({ step, mode: cue && cue.mode });"
        "  document.getElementById('status').textContent = 'step-' + step;"
        "};"
        "</script>"
    )
    wrapped_hook = canvas_guard.wrap_canvas(
        hook_fragment, theme_css=":root { --bg: #ffffff; --ink: #111827; }", step_count=4
    )
    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        await page.set_content(f"<!doctype html><html><body>{wrapped_hook}</body></html>")
        await page.wait_for_timeout(360)
        result = await page.evaluate(
            """() => ({
              calls: window.__calls,
              text: document.getElementById('status').textContent,
              ready: document.documentElement.classList.contains('canvas-ready'),
            })"""
        )
        assert result["ready"] is True
        assert result["calls"] == [{"step": 3, "mode": "all"}]
        assert result["text"] == "step-3"
    finally:
        await page.close()


async def test_chromium_canvas_sketch_first_frames_fit_1280x720_and_sync_steps(
    chromium_browser: Browser,
) -> None:
    module = lecture_module()
    css = SLIDE_CSS_PATH.read_text(encoding="utf-8")
    runtime = SLIDE_JS_PATH.read_text(encoding="utf-8")

    cases: list[tuple[str, dict[str, Any]]] = [
        (
            "bayes_regions_light_custom",
            {
                "title": "贝叶斯样本空间缩小：100 → 30 → 9",
                "sub": "得到新证据后，样本空间从全体人群收缩为阳性子集",
                "layout": "canvas",
                "say": "先看全体一百人，再看阳性三十人里的九位真阳性。",
                "art_direction": {
                    "name": "贝叶斯暖纸手账",
                    "mode": "light",
                    "bg": "#f7f3eb",
                    "accent": "#b03d25",
                    "palette": ["#1d5d7a", "#2f6f4e"],
                    "typography": "serif",
                    "motif": "温润宣纸与细坐标",
                    "mood": "清晰克制的数学手账",
                },
                "canvas": {
                    "brief": (
                        "整页可视化贝叶斯 100 人方阵收缩至 30 人阳性与 9 人真阳性的条件概率面积图"
                    ),
                    "interactive": False,
                    "sketch": {
                        "kind": "regions",
                        "items": [
                            {
                                "label": "全部样本空间",
                                "value": "100 人",
                                "sub": "检测前全体人群",
                                "step": 1,
                                "tone": "series-2",
                            },
                            {
                                "label": "检测阳性子集",
                                "value": "30 人",
                                "sub": "证据筛选后的新分母",
                                "step": 2,
                                "tone": "series-3",
                            },
                            {
                                "label": "真正患病命中",
                                "value": "9 人 (30%)",
                                "sub": "条件概率 P(病|阳) = 9/30",
                                "step": 3,
                                "tone": "accent",
                            },
                        ],
                        "caption": "新证据把关注范围从 100 人缩小到 30 人",
                    },
                },
                "points": [
                    {
                        "text": "初始面对 100 位受检者",
                        "say": "检测之前，每个人都在一百人总空间里。",
                    },
                    {
                        "text": "阳性结果把分母缩到 30 人",
                        "say": "得知阳性后，其余七十人被直接排除。",
                    },
                    {
                        "text": "30 人中 9 人真患病即 30%",
                        "say": "所以后验概率就是九除以三十等于百分之三十。",
                    },
                ],
            },
        ),
        (
            "ohm_nodes_dark_custom",
            {
                "title": "欧姆定律闭合回路与电流关系",
                "sub": "电压推动电荷沿闭合回路经过开关、电阻与电流表",
                "layout": "canvas",
                "say": "观察十二伏电源、开关、六欧电阻和两安电流表构成的闭合回路。",
                "art_direction": {
                    "name": "暗室电路示波器",
                    "mode": "dark",
                    "bg": "#0b1320",
                    "accent": "#38bdf8",
                    "palette": ["#f59e0b", "#34d399", "#a78bfa"],
                    "typography": "mono",
                    "motif": "精细坐标网格",
                    "mood": "深色精密实验示波器",
                },
                "canvas": {
                    "brief": "深色科技电路回路动态演示，展示电源电压、电阻与电流表读数的实时联动",
                    "interactive": True,
                    "sketch": {
                        "kind": "nodes",
                        "items": [
                            {
                                "label": "直流电源",
                                "value": "12 V",
                                "sub": "建立电势差",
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
                                "sub": "阻碍电荷流动",
                                "step": 2,
                                "tone": "series-3",
                            },
                            {
                                "label": "电流表读数",
                                "value": "2 A",
                                "sub": "I = U / R",
                                "step": 3,
                                "tone": "series-4",
                            },
                        ],
                        "links": [
                            {"from": 0, "to": 1, "label": "输出 12V"},
                            {"from": 1, "to": 2, "label": "驱动电流"},
                            {"from": 2, "to": 3, "label": "限流 6Ω"},
                            {"from": 3, "to": 0, "label": "回流负极"},
                        ],
                        "caption": "闭合回路满足 I = U / R = 12V / 6Ω = 2A",
                    },
                },
                "points": [
                    {
                        "text": "电源建立 12V 电势差",
                        "say": "开关闭合后，电源为整个回路提供十二伏电压。",
                    },
                    {"text": "6Ω 电阻决定回路阻碍", "say": "电阻越大，同等电压下通过的电流越小。"},
                    {"text": "电流表稳定读数为 2A", "say": "电压除以电阻得到两安培的稳定电流。"},
                ],
            },
        ),
        (
            "bars_5points_dense_light",
            {
                "title": "深海光线衰减与梯度步长对比标尺",
                "sub": "五组对照条配五条要点验证最密集场景 1280×720 零溢出",
                "layout": "canvas",
                "say": "我们逐项对比五个层级的量化指标。",
                "theme": "storybook",
                "canvas": {
                    "brief": "五层深海光线衰减比例标尺与生物分布对照图",
                    "interactive": False,
                    "sketch": {
                        "kind": "bars",
                        "items": [
                            {
                                "label": "表层阳光区",
                                "value": "100%",
                                "sub": "0-200m 光合充沛",
                                "step": 1,
                            },
                            {
                                "label": "上暮光带",
                                "value": "45%",
                                "sub": "200-500m 蓝光主导",
                                "step": 2,
                            },
                            {
                                "label": "深暮光带",
                                "value": "12%",
                                "sub": "500-1000m 微弱散射",
                                "step": 3,
                            },
                            {
                                "label": "午夜发光带",
                                "value": "2%",
                                "sub": "1000-4000m 生物荧光",
                                "step": 4,
                            },
                            {
                                "label": "深渊海沟带",
                                "value": "0.5%",
                                "sub": "4000m+ 高压黑暗",
                                "step": 5,
                            },
                        ],
                        "caption": "每下潜数百米可见光强呈指数级衰减",
                    },
                },
                "points": [
                    {"text": "表层两百米内阳光最充沛", "say": "第一步看表层阳光区。"},
                    {"text": "红光先被吸收只剩蓝绿光", "say": "第二步进入上暮光带。"},
                    {"text": "五百米以下视野迅速昏暗", "say": "第三步光线衰减到约一成。"},
                    {"text": "千米深海靠生物荧光交流", "say": "第四步进入午夜发光带。"},
                    {"text": "海沟深处几乎全黑且高压", "say": "第五步来到深渊海沟带。"},
                ],
            },
        ),
        (
            "bars_solo_no_points",
            {
                "title": "先验到后验的概率跃升",
                "sub": "单图首帧模式（无右侧要点列）",
                "layout": "canvas",
                "say": "高灵敏度检测把患病估计从百分之十拉升到百分之五十三。",
                "theme": "editorial",
                "canvas": {
                    "brief": "先验概率、检测灵敏度与后验概率三柱比例对照图",
                    "interactive": False,
                    "sketch": {
                        "kind": "bars",
                        "items": [
                            {
                                "label": "先验概率",
                                "value": "10%",
                                "sub": "检测前基准",
                                "tone": "series-2",
                            },
                            {
                                "label": "检测灵敏度",
                                "value": "90%",
                                "sub": "真阳性命中",
                                "tone": "series-3",
                            },
                            {
                                "label": "后验概率",
                                "value": "53%",
                                "sub": "更新后判断",
                                "tone": "accent",
                            },
                        ],
                        "caption": "贝叶斯更新把新证据权重直接反映在后验比例上",
                    },
                },
            },
        ),
    ]

    for case_name, raw_page in cases:
        spec = module.parse_page(raw_page)
        slide_html = module.render_slide(spec, number=2, style=css, runtime=runtime)
        doc = component_document(slide_html)
        page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
        try:
            await page.set_content(doc, wait_until="load")
            await page.wait_for_timeout(320)
            metrics = await page.evaluate(
                """() => {
                  const lec = document.querySelector('.lec');
                  const svg = document.querySelector('.canvas-sketch-svg');
                  const stage = document.querySelector('.canvas-sketch-stage');
                  const lecRect = lec.getBoundingClientRect();
                  const svgRect = svg.getBoundingClientRect();
                  const texts = [...svg.querySelectorAll('text')].map((el) => {
                    const r = el.getBoundingClientRect();
                    const ctm = el.getScreenCTM();
                    const attrSz = el.getAttribute('font-size');
                    const nominal = parseFloat(attrSz || getComputedStyle(el).fontSize);
                    const scale = ctm
                      ? Math.min(Math.hypot(ctm.a, ctm.b), Math.hypot(ctm.c, ctm.d))
                      : 1;
                    return {
                      text: el.textContent,
                      renderedPx: nominal * scale,
                      right: r.right,
                      bottom: r.bottom,
                      left: r.left,
                      top: r.top,
                      width: r.width,
                      height: r.height,
                    };
                  });
                  const pts = [
                    ...document.querySelectorAll('.canvas-first-frame .pt'),
                  ].map((el) => {
                    const r = el.getBoundingClientRect();
                    return { right: r.right, bottom: r.bottom, left: r.left, top: r.top };
                  });
                  const caption = document.querySelector('.canvas-sketch-caption');
                  const capRect = caption ? caption.getBoundingClientRect() : null;
                  return {
                    scrollW: document.documentElement.scrollWidth,
                    scrollH: document.documentElement.scrollHeight,
                    lecRight: lecRect.right,
                    lecBottom: lecRect.bottom,
                    stageRight: stage.getBoundingClientRect().right,
                    stageBottom: stage.getBoundingClientRect().bottom,
                    svgLeft: svgRect.left,
                    svgTop: svgRect.top,
                    svgRight: svgRect.right,
                    svgBottom: svgRect.bottom,
                    minTextPx: Math.min(...texts.map((t) => t.renderedPx)),
                    textCount: texts.length,
                    anyTextOverflow: texts.some(
                      (t) =>
                        t.width <= 0 ||
                        t.height <= 0 ||
                        t.left < svgRect.left - 2 ||
                        t.top < svgRect.top - 2 ||
                        t.right > svgRect.right + 2 ||
                        t.bottom > svgRect.bottom + 2
                    ),
                    maxPtBottom: pts.length ? Math.max(...pts.map((p) => p.bottom)) : 0,
                    maxPtRight: pts.length ? Math.max(...pts.map((p) => p.right)) : 0,
                    capBottom: capRect ? capRect.bottom : 0,
                  };
                }"""
            )
            assert metrics["scrollW"] <= 1280, f"{case_name}: scrollW={metrics['scrollW']}"
            assert metrics["scrollH"] <= 720, f"{case_name}: scrollH={metrics['scrollH']}"
            assert metrics["lecRight"] <= 1280.5, f"{case_name}: lecRight={metrics['lecRight']}"
            assert metrics["lecBottom"] <= 720.5, f"{case_name}: lecBottom={metrics['lecBottom']}"
            assert metrics["stageRight"] <= 1280.5, f"{case_name}: stage overflow right"
            assert metrics["stageBottom"] <= 720.5, f"{case_name}: stage overflow bottom"
            assert metrics["maxPtRight"] <= 1280.5, f"{case_name}: points overflow right"
            assert metrics["maxPtBottom"] <= 720.5, f"{case_name}: points overflow bottom"
            assert metrics["capBottom"] <= 720.5, f"{case_name}: caption overflow bottom"
            assert metrics["textCount"] >= 3, f"{case_name}: expected >= 3 SVG text labels"
            assert not metrics["anyTextOverflow"], f"{case_name}: SVG text clipped outside viewBox"
            assert metrics["minTextPx"] >= 14.0, (
                f"{case_name}: rendered SVG font too small ({metrics['minTextPx']:.1f}px)"
            )

            # Verify lecture:cue step synchronization on stepped cases (bayes & ohm).
            if case_name in {"bayes_regions_light_custom", "ohm_nodes_dark_custom"}:
                await page.evaluate(
                    """() => window.postMessage(
                      {type:'interax-component-event',topic:'lecture:cue',payload:{mode:'step',step:1}},
                      '*'
                    )"""
                )
                await page.wait_for_timeout(420)
                step1 = await page.evaluate(
                    """() => {
                      const s1 = document.querySelector('.canvas-sketch-svg [data-step="1"]');
                      const s2 = document.querySelector('.canvas-sketch-svg [data-step="2"]');
                      const p1 = document.querySelector('.canvas-sketch-points .pt[data-step="1"]');
                      const p2 = document.querySelector('.canvas-sketch-points .pt[data-step="2"]');
                      return {
                        s1Current: s1.classList.contains('is-current'),
                        s1Opacity: parseFloat(getComputedStyle(s1).opacity),
                        s2Hidden: s2.classList.contains('is-hidden'),
                        s2Opacity: parseFloat(getComputedStyle(s2).opacity),
                        p1Current: p1.classList.contains('is-current'),
                        p2Hidden: p2.classList.contains('is-hidden'),
                      };
                    }"""
                )
                assert step1["s1Current"] is True and step1["s1Opacity"] > 0.9
                assert step1["p1Current"] is True
                assert step1["s2Hidden"] is True and 0.15 < step1["s2Opacity"] < 0.5
                assert step1["p2Hidden"] is True

                await page.evaluate(
                    """() => window.postMessage(
                      {type:'interax-component-event',topic:'lecture:cue',payload:{mode:'step',step:2}},
                      '*'
                    )"""
                )
                await page.wait_for_timeout(420)
                step2 = await page.evaluate(
                    """() => {
                      const s1 = document.querySelector('.canvas-sketch-svg [data-step="1"]');
                      const s2 = document.querySelector('.canvas-sketch-svg [data-step="2"]');
                      const p2 = document.querySelector('.canvas-sketch-points .pt[data-step="2"]');
                      return {
                        s1Opacity: parseFloat(getComputedStyle(s1).opacity),
                        s2Current: s2.classList.contains('is-current'),
                        s2Opacity: parseFloat(getComputedStyle(s2).opacity),
                        p2Current: p2.classList.contains('is-current'),
                      };
                    }"""
                )
                assert step2["s1Opacity"] > 0.9
                assert step2["s2Current"] is True and step2["s2Opacity"] > 0.9
                assert step2["p2Current"] is True
        finally:
            await page.close()


async def test_chromium_canvas_layout_gate_catches_collisions_and_overflow() -> None:
    """Verify the persistent Chromium layout gate passes clean Grid+SVG and catches collisions."""
    theme_css = themes.theme_tokens_css("studio")
    try:
        clean_grid = (
            "<style>"
            ".wrap{display:grid;grid-template-rows:auto 1fr auto;gap:18px;"
            "width:1280px;height:720px;padding:32px 44px;}"
            ".hdr h1{margin:0;font-size:38px;}"
            ".main{display:grid;grid-template-columns:1.2fr 0.8fr;gap:24px;min-height:0;}"
            ".card{background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:20px;}"
            ".foot{display:flex;gap:12px;}"
            ".pill{padding:8px 14px;border:1px solid #cbd5e1;border-radius:999px;font-size:15px;}"
            "</style>"
            '<div class="wrap">'
            '<header class="hdr"><h1>条件概率与贝叶斯：干净栅格版面</h1></header>'
            '<main class="main">'
            '<div class="card">'
            '<svg viewBox="0 0 600 400" width="100%" height="100%">'
            '<rect x="30" y="40" width="240" height="120" rx="12" fill="#f8fafc" stroke="#1e293b"/>'
            '<text x="50" y="95" font-size="22" fill="#0f172a">先验概率 P(B)</text>'
            '<rect x="320" y="40" width="240" height="120" rx="12"'
            ' fill="#f8fafc" stroke="#b91c1c"/>'
            '<text x="340" y="95" font-size="22" fill="#991b1b">后验概率 P(B|A)</text>'
            "</svg>"
            "</div>"
            '<aside class="card" data-step="1">'
            "<h2>关键易错点</h2>"
            "<p>条件概率的分母是已知事件的概率，不会压住左侧图示。</p>"
            "</aside>"
            "</main>"
            '<footer class="foot">'
            '<span class="pill">步骤一：先划样本空间</span>'
            '<span class="pill">步骤二：再算条件分子</span>'
            "</footer>"
            "</div>"
        )
        wrapped_clean = canvas_guard.wrap_canvas(clean_grid, theme_css=theme_css, step_count=2)
        await canvas_layout_gate.check_canvas_layout(
            wrapped_clean, step_count=2, require_browser=True
        )

        # Nested SVG diagram container (sample space Ω enclosing sibling event A box) must pass.
        nested_svg_diagram = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 420" width="800" height="420">'
            "<g>"
            '<rect x="20" y="20" width="520" height="360" rx="14"'
            ' fill="#f8fafc" stroke="#1e293b"/>'
            '<text x="40" y="54" font-size="20" fill="#0f172a">样本空间 Ω</text>'
            "</g>"
            "<g>"
            '<rect x="50" y="90" width="200" height="240" rx="10"'
            ' fill="#fee2e2" stroke="#b91c1c"/>'
            '<text x="70" y="130" font-size="18" fill="#991b1b">A 发生的情形</text>'
            "</g>"
            "<g>"
            '<rect x="280" y="90" width="220" height="240" rx="10"'
            ' fill="#dbeafe" stroke="#1d4ed8"/>'
            '<text x="300" y="130" font-size="18" fill="#1e3a8a">A 补未发生的情形</text>'
            "</g>"
            "</svg>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(nested_svg_diagram, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        # 1. Fixed-height card vertical text spill.
        spilling_card = (
            "<style>"
            ".card{position:absolute;left:60px;top:120px;width:420px;height:68px;"
            "background:#fff;border:1px solid #94a3b8;padding:12px;font-size:20px;line-height:1.5;}"
            "</style>"
            '<div class="card" id="card1">'
            "<div>第一行加法公式说明文字非常长需要换行</div>"
            "<div>第二行继续溢出到卡片底边框外面撞到下张卡片</div>"
            "</div>"
        )
        with pytest.raises(ValueError, match="overflows container"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(spilling_card, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        # 2. Floating absolute sidebar overlapping SVG node card.
        overlapping_sidebar = (
            "<style>"
            ".side{position:absolute;right:40px;top:120px;width:260px;padding:16px;"
            "background:#fff;border:1px solid #94a3b8;z-index:4;}"
            "</style>"
            '<svg viewBox="0 0 1280 720" width="1280" height="720">'
            '<g transform="translate(860,150)">'
            '<rect x="0" y="0" width="240" height="110" rx="12" fill="#fcfaf7" stroke="#b23a1e"/>'
            '<text x="20" y="50" font-size="20" fill="#1c222d">期望与方差节点</text>'
            "</g>"
            "</svg>"
            '<aside class="side"><h2>易错点提示</h2><p>浮窗盖住了右侧节点卡片</p></aside>'
        )
        with pytest.raises(ValueError, match="overlaps"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(overlapping_sidebar, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        # 3. Invisible SVG text inheriting fill: none from parent <g>.
        invisible_svg_text = (
            "<style>.k{fill:none;stroke:rgba(178,58,30,.4);}.kb{fill:#b23a1e;}</style>"
            '<svg viewBox="0 0 1280 720" width="1280" height="720">'
            '<g class="k">'
            '<rect class="kb" x="100" y="100" width="260" height="40" rx="6"/>'
            '<text x="120" y="126" font-size="18">这段公式文字变透明了</text>'
            "</g>"
            "</svg>"
        )
        with pytest.raises(ValueError, match="invisible fill"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(invisible_svg_text, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        # 4. SVG text clipped past the left edge of its own <svg> viewBox.
        edge_clipped_svg = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="0" y="120" text-anchor="middle" font-size="24" fill="#1c222d">'
            "随机事件与概率性质被左边缘裁切"
            "</text>"
            "</svg>"
            "</div>"
        )
        with pytest.raises(ValueError, match="clipped at the edge"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(edge_clipped_svg, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        # 5. Infinite MutationObserver loop hanging Chromium fails closed instead of passing.
        hanging_observer = (
            '<div id="cv" data-step="0" style="width:1280px;height:720px;padding:40px">'
            "<h1>无限循环测试页面内容</h1>"
            "</div>"
            "<script>"
            "(function(){"
            "const cv=document.getElementById('cv');"
            "function apply(s){cv.setAttribute('data-step',String(s));}"
            "new MutationObserver(()=>apply(0)).observe(cv,{attributes:true});"
            "apply(0);"
            "})();"
            "</script>"
        )
        with pytest.raises(ValueError, match="hung real Chromium"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(hanging_observer, theme_css=theme_css, step_count=1),
                step_count=1,
                timeout_seconds=1.2,
                require_browser=True,
            )

        # 6. Inline SVG icon followed by normal prose must pass (no false svg_breakout).
        inline_icon_prose = (
            '<div style="width:1280px;height:720px;padding:40px;font-size:22px">'
            '<p><svg width="20" height="20" viewBox="0 0 20 20">'
            '<circle cx="10" cy="10" r="8" fill="#1d4ed8"/></svg>'
            " 这是一段紧跟在合法闭合行内图标后面的普通中文教学句子。</p>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(inline_icon_prose, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        # 7. fill-opacity="0" is caught, while <text fill="none"><tspan fill="#111"> passes.
        fill_opacity_zero = (
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="40" y="100" font-size="24" fill="#111827" fill-opacity="0">透明文字</text>'
            "</svg>"
        )
        with pytest.raises(ValueError, match="invisible fill"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(fill_opacity_zero, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        tspan_colored_ok = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="40" y="100" font-size="24" fill="none">'
            '<tspan fill="#111827">清晰的 tspan 标签文字</tspan>'
            "</text>"
            "</svg>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(tspan_colored_ok, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        # 8. Same-parent overlapping siblings, transparent horizontal clip, SVG rect occlusion, rAF.
        same_parent_overlap = (
            '<div style="position:relative;width:1280px;height:720px">'
            '<span style="position:absolute;left:80px;top:80px;font-size:24px">'
            "第一段重叠标签</span>"
            '<span style="position:absolute;left:90px;top:80px;font-size:24px">'
            "第二段重叠标签</span>"
            "</div>"
        )
        with pytest.raises(ValueError, match="overlaps"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(same_parent_overlap, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        transparent_x_clip = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<div id="narrow" style="width:120px;overflow:hidden;'
            'white-space:nowrap;font-size:22px">'
            "这段透明容器里的文字被横向无情截断了看不见后半句"
            "</div>"
            "</div>"
        )
        with pytest.raises(ValueError, match="clips text horizontally"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(transparent_x_clip, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        occluded_svg_label = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="80" y="120" font-size="24" fill="#111827">被遮住的外层标签文字</text>'
            '<rect x="60" y="90" width="280" height="50" fill="#ffffff" stroke="#111827"/>'
            "</svg>"
            "</div>"
        )
        with pytest.raises(ValueError, match="covered by an opaque"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(occluded_svg_label, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        raf_delayed_overlap = (
            '<div style="position:relative;width:1280px;height:720px">'
            '<div id="a" style="position:absolute;left:80px;top:80px;font-size:24px">'
            "动画基准文字</div>"
            '<div id="b" style="position:absolute;left:600px;top:80px;font-size:24px">'
            "延迟移动文字</div>"
            "</div>"
            "<script>"
            "window.__lectureCue = () => {"
            "  requestAnimationFrame(() => {"
            "    document.getElementById('b').style.left = '90px';"
            "  });"
            "};"
            "</script>"
        )
        with pytest.raises(ValueError, match="overlaps"):
            await canvas_layout_gate.check_canvas_layout(
                canvas_guard.wrap_canvas(raf_delayed_overlap, theme_css=theme_css, step_count=1),
                step_count=1,
                require_browser=True,
            )

        # 9. Concurrent sibling recycle must never turn a defective canvas into an empty pass [].
        wrapped_bad = canvas_guard.wrap_canvas(
            invisible_svg_text, theme_css=theme_css, step_count=1
        )
        wrapped_hang = canvas_guard.wrap_canvas(hanging_observer, theme_css=theme_css, step_count=1)
        res_hang, res_bad = await asyncio.gather(
            canvas_layout_gate.evaluate_canvas_layout(
                wrapped_hang, step_count=1, timeout_seconds=1.2, require_browser=False
            ),
            canvas_layout_gate.evaluate_canvas_layout(
                wrapped_bad, step_count=1, timeout_seconds=4.5, require_browser=False
            ),
        )
        assert res_hang.status == "failed" and res_hang.defects
        assert res_bad.status == "failed" and res_bad.defects

        # 10. Nested tspan fill, decorative overflow, and translucent ancestor rect must pass.
        nested_tspan_ok = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="40" y="100" font-size="24" fill="none">'
            '<tspan fill="none"><tspan fill="#111827">嵌套叶子可见文字</tspan></tspan>'
            "</text>"
            "</svg>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(nested_tspan_ok, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        decorative_overflow_ok = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<div style="position:relative;width:400px;height:140px;overflow:hidden;padding:16px">'
            "<p>卡片里的中文正文完全在可视框内不会被裁切</p>"
            '<div style="position:absolute;right:-70px;top:0;width:120px;height:120px;'
            'border-radius:50%;background:rgba(29,78,216,0.12)"></div>'
            "</div>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(decorative_overflow_ok, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        translucent_overlay_ok = (
            '<div style="width:1280px;height:720px;padding:40px">'
            '<svg viewBox="0 0 800 300" width="800" height="300">'
            '<text x="80" y="120" font-size="24" fill="#111827">清晰可读的底层文字</text>'
            '<g opacity="0.22">'
            '<rect x="60" y="90" width="280" height="50" fill="#1d4ed8"/>'
            "</g>"
            "</svg>"
            "</div>"
        )
        await canvas_layout_gate.check_canvas_layout(
            canvas_guard.wrap_canvas(translucent_overlay_ok, theme_css=theme_css, step_count=1),
            step_count=1,
            require_browser=True,
        )

        # 11. Queue wait exceeding budget must fail with budget_exhausted rather than pass.
        pool = canvas_layout_gate._get_pool()
        await pool._sem.acquire()
        await pool._sem.acquire()

        async def _release_later() -> None:
            await asyncio.sleep(0.55)
            pool._sem.release()
            pool._sem.release()

        releaser = asyncio.create_task(_release_later())
        try:
            queued_res = await canvas_layout_gate.evaluate_canvas_layout(
                wrapped_clean, step_count=1, timeout_seconds=0.45, require_browser=False
            )
            assert queued_res.status == "budget_exhausted"
        finally:
            await releaser

        # 12. Replacement browser launch failure after prior launch must fail closed (not pass).
        orig_ensure = pool._ensure_handle

        async def _fail_recovery() -> None:
            return None

        pool._ensure_handle = _fail_recovery  # type: ignore[method-assign]
        try:
            rec_res = await canvas_layout_gate.evaluate_canvas_layout(
                wrapped_bad, step_count=1, timeout_seconds=2.0, require_browser=False
            )
            assert rec_res.status == "failed" and rec_res.reason == "recovery_launch_failed"
            with pytest.raises(ValueError, match="replacement browser failed"):
                await canvas_layout_gate.check_canvas_layout(
                    wrapped_bad, step_count=1, timeout_seconds=2.0, require_browser=False
                )
        finally:
            pool._ensure_handle = orig_ensure  # type: ignore[method-assign]
    finally:
        await canvas_layout_gate.close_layout_gate()


@pytest.mark.parametrize(
    ("inner", "should_pass"),
    [
        (
            '<svg width="480" height="80">'
            '<text x="240" y="40" font-size="20">Clipped label</text></svg>',
            False,
        ),
        (
            '<p style="width:110px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">'
            "A long label with an intentional ellipsis</p>",
            True,
        ),
        (
            '<p style="width:105px;overflow:clip;white-space:nowrap;text-overflow:ellipsis;'
            'font:16px monospace"><span>1234567890</span>'
            "<span>1234567890123456789012345678</span></p>",
            True,
        ),
        (
            '<p style="width:110px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">'
            "<span>First words already fill the line</span>"
            "<span>then the rest of the line is truncated</span></p>",
            True,
        ),
        (
            '<p dir="rtl" style="width:110px;overflow:hidden;white-space:nowrap;'
            'text-overflow:ellipsis">'
            "هذا عنوان طويل جدًا ويجب أن ينتهي بعلامة الحذف</p>",
            True,
        ),
        (
            '<p style="width:110px;overflow:hidden;text-overflow:ellipsis">'
            "AnUnbreakableIdentifierThatExtendsPastTheWidthOfTheParagraph</p>",
            True,
        ),
        (
            '<p style="width:110px;overflow-x:auto;white-space:nowrap">'
            "A long label inside a horizontal scroller</p>",
            True,
        ),
        (
            '<p style="width:110px;overflow:hidden;line-height:20px;'
            'display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2">'
            "An overview that wraps onto several lines and is intentionally shortened.</p>",
            True,
        ),
        (
            "<style>.summary{display:-webkit-box;-webkit-box-orient:vertical;"
            "-webkit-line-clamp:2;overflow:hidden;line-height:24px}</style>"
            '<p class="summary">First<br><br><span>Hidden</span><br>Also hidden</p>',
            True,
        ),
        ('<p style="white-space:nowrap">A long directly clipped label</p>', False),
        (
            '<p style="width:110px;white-space:nowrap;text-overflow:ellipsis">'
            "A long label with no inner clipping</p>",
            False,
        ),
    ],
    ids=[
        "svg",
        "ellipsis",
        "ellipsis-between-spans",
        "ellipsis-spans",
        "ellipsis-rtl",
        "ellipsis-unbreakable",
        "scroll",
        "line-clamp",
        "line-clamp-inline",
        "direct",
        "visible-ellipsis",
    ],
)
async def test_chromium_canvas_layout_gate_respects_nested_clipping(
    inner: str, should_pass: bool
) -> None:
    wrapped = canvas_guard.wrap_canvas(
        '<div style="padding:40px">'
        '<div id="card" style="width:140px;overflow:hidden;background:#fff">'
        f"{inner}</div></div>",
        theme_css=themes.theme_tokens_css("studio"),
        step_count=1,
    )
    try:
        result = await canvas_layout_gate.evaluate_canvas_layout(
            wrapped, step_count=1, require_browser=True
        )
    finally:
        await canvas_layout_gate.close_layout_gate()
    if should_pass:
        assert result.status == "passed", result.defects
    else:
        assert result.status == "failed"
        assert any('Box "card" clips text horizontally' in defect for defect in result.defects)


@pytest.mark.parametrize(
    ("container", "style", "inner", "axis"),
    [
        (
            "figure",
            "",
            '<svg width="480" height="80">'
            '<text x="240" y="40" font-size="20">Clipped label</text></svg>',
            "horizontally",
        ),
        (
            "figure",
            "position:absolute;top:0;left:40px;height:700px",
            '<svg width="480" height="700">'
            '<text x="240" y="40" font-size="20">Clipped label</text></svg>',
            "horizontally",
        ),
        (
            "div",
            "position:absolute;top:40px;left:0;width:1250px",
            '<p style="margin:0;position:relative;top:100px">Clipped label</p>',
            "vertically",
        ),
        (
            "div",
            "text-overflow:ellipsis",
            '<p style="margin-left:180px;width:68px">Hidden label</p>',
            "horizontally",
        ),
        (
            "div",
            "text-overflow:ellipsis;white-space:nowrap",
            '<p style="margin-left:180px;width:68px">Hidden label</p>',
            "horizontally",
        ),
        (
            "div",
            "text-overflow:ellipsis;white-space:nowrap",
            'A<span style="position:relative;left:220px">Hidden</span>',
            "horizontally",
        ),
        (
            "div",
            "text-overflow:ellipsis;white-space:nowrap",
            'A<span style="position:relative;right:-220px"><span>Hidden</span></span>',
            "horizontally",
        ),
        (
            "div",
            "text-overflow:ellipsis;white-space:nowrap",
            'A<span style="margin-left:220px">Hidden</span>',
            "horizontally",
        ),
        (
            "div",
            "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2",
            '<p style="margin-left:180px;width:68px">Hidden label</p>',
            "horizontally",
        ),
        (
            "div",
            "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2",
            '<p style="position:relative;top:100px">Hidden label</p>',
            "vertically",
        ),
        (
            "div",
            "display:flow-root;-webkit-box-orient:vertical;-webkit-line-clamp:2",
            "A paragraph that extends below the container because the line clamp is inactive "
            "and the overflow is clipped before the end of the text.",
            "vertically",
        ),
        (
            "div",
            "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;line-height:25px",
            "First <small>detail</small><br>Second<br>Third<br>Fourth",
            "vertically",
        ),
        (
            "div",
            "display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;line-height:25px",
            'First<br>Next<span style="position:relative;top:95px">Lost</span><br>Third',
            "vertically",
        ),
    ],
)
async def test_chromium_canvas_layout_gate_reports_hidden_text(
    container: str,
    style: str,
    inner: str,
    axis: str,
) -> None:
    wrapped = canvas_guard.wrap_canvas(
        '<div style="padding:40px">'
        f'<{container} id="card" style="margin:0;width:140px;height:50px;overflow:hidden;{style}">'
        f"{inner}</{container}></div>",
        theme_css=themes.theme_tokens_css("studio"),
        step_count=1,
    )
    try:
        result = await canvas_layout_gate.evaluate_canvas_layout(
            wrapped, step_count=1, require_browser=True
        )
        assert result.status == "failed"
        assert any(f'Box "card" clips text {axis}' in defect for defect in result.defects)
    finally:
        await canvas_layout_gate.close_layout_gate()


async def test_chromium_idempotent_custom_cue_survives_repeated_step(
    chromium_browser: Browser,
) -> None:
    """Re-sending step 0 or browse timer showAll() must not wipe custom __lectureCue classes."""
    body = (
        '<section class="board" style="padding:40px">'
        '<h1 data-step="0">自定义步进幂等测试</h1>'
        '<div id="future" data-step="1">后续步骤内容说明</div>'
        "</section>"
        "<script>"
        "let last = -1;"
        "window.__lectureCue = (step, cue) => {"
        "  if (cue && cue.mode === 'all') {"
        "    document.getElementById('future').classList.add('is-hidden');"
        "    last = step;"
        "    return;"
        "  }"
        "  if (step === last) return;"
        "  last = step;"
        "  document.getElementById('future').classList.toggle('is-hidden', step < 1);"
        "};"
        "</script>"
    )
    wrapped = canvas_guard.wrap_canvas(
        body, theme_css=themes.theme_tokens_css("studio"), step_count=2
    )
    page = await chromium_browser.new_page(viewport={"width": 1280, "height": 720})
    try:
        # 1. Repeated step 0 must preserve custom is-hidden class.
        await page.set_content(f"<!doctype html><html><body>{wrapped}</body></html>")
        await page.evaluate(
            """() => {
              const msg = {
                type: 'interax-component-event',
                topic: 'lecture:cue',
                payload: { mode: 'step', step: 0 },
              };
              window.postMessage(msg, '*');
              window.postMessage(msg, '*');
            }"""
        )
        await page.wait_for_timeout(150)
        assert (
            await page.evaluate(
                "() => document.getElementById('future').classList.contains('is-hidden')"
            )
            is True
        )

        # 2. Browse 240ms showAll() must NOT wipe classes set by custom __lectureCue(lastStep).
        await page.set_content(f"<!doctype html><html><body>{wrapped}</body></html>")
        await page.wait_for_timeout(340)
        assert (
            await page.evaluate(
                "() => document.getElementById('future').classList.contains('is-hidden')"
            )
            is True
        )
    finally:
        await page.close()


def test_layout_gate_prefers_explicit_browser_path_then_user_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative = "chromium-123/chrome-linux/chrome"
    user_browser = tmp_path / "cache/ms-playwright" / relative
    explicit = tmp_path / "browsers" / relative
    for browser in (user_browser, explicit):
        browser.parent.mkdir(parents=True)
        browser.touch(mode=0o700)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "browsers"))
    assert canvas_layout_gate._resolve_chromium_executable() == explicit
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH")
    assert canvas_layout_gate._resolve_chromium_executable() == user_browser


async def test_layout_gate_refuses_bare_unsandboxed_linux_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When OS isolation wrapper cannot be created on Linux, never fall back to unsandboxed root."""
    launch_calls: list[dict[str, object]] = []

    class _FakeChromium:
        async def launch(self, **kwargs: object) -> object:
            launch_calls.append(kwargs)
            raise RuntimeError("native chromium sandbox disabled in container")

    class _FakePlaywright:
        chromium = _FakeChromium()

        async def stop(self) -> None:
            return None

    class _FakePlaywrightContext:
        async def start(self) -> _FakePlaywright:
            return _FakePlaywright()

        async def stop(self) -> None:
            pass

    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    monkeypatch.setattr(canvas_layout_gate, "_create_isolated_chrome_wrapper", lambda _exe: None)
    monkeypatch.setattr(
        "interax_live_lecture.canvas_driver.CanvasPlaywright",
        lambda: _FakePlaywrightContext(),
    )
    try:
        handle = await pool._ensure_handle()
        assert handle is None
        assert all(call.get("chromium_sandbox") is not False for call in launch_calls)
    finally:
        await pool.close()


async def test_pool_closes_a_stopped_driver_and_its_chromium_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = canvas_driver.CanvasPlaywright()
    monkeypatch.setattr(canvas_driver, "CanvasPlaywright", lambda: manager)
    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    closing = None
    driver_pid = None
    try:
        wrapped = canvas_guard.wrap_canvas(
            "<p>Audited Chromium page</p>",
            theme_css=themes.theme_tokens_css("studio"),
            step_count=1,
        )
        result = await pool.evaluate_html(wrapped, step_count=1, require_browser=True)
        assert result.status == "passed", (result.reason, result.defects)
        handle = pool._handle
        assert handle is not None and handle.browser is not None
        page = await handle.browser.new_page()
        await page.set_content("<p>Keep a renderer open during shutdown</p>")
        process = manager.pipe.process
        assert process is not None
        driver_pid = process.pid
        # Chromium and its zygotes can use process groups distinct from the driver.
        children: dict[int, list[int]] = {}
        snapshot = subprocess.check_output(("ps", "-A", "-o", "pid=,ppid="), text=True)
        for row in snapshot.splitlines():
            pid, parent = map(int, row.split())
            children.setdefault(parent, []).append(pid)
        descendants = list(children.get(driver_pid, []))
        for pid in descendants:
            descendants.extend(children.get(pid, []))
        assert descendants, "The driver must own a running Chromium process tree"

        os.kill(driver_pid, signal.SIGSTOP)
        closing = asyncio.create_task(pool.close())
        done, _ = await asyncio.wait({closing}, timeout=3)
        assert closing in done, "Closing the pool waited on the stopped driver"
        await closing
        for pid in [driver_pid, *descendants]:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if driver_pid is not None and (closing is None or not closing.done()):
            with suppress(ProcessLookupError):
                os.kill(driver_pid, signal.SIGCONT)
        if closing is not None:
            await closing
        await pool.close()


@pytest.mark.parametrize("handshake_stalls", [False, True])
async def test_cancelled_layout_start_reaps_real_playwright_driver(
    monkeypatch: pytest.MonkeyPatch, handshake_stalls: bool
) -> None:
    from playwright._impl._connection import RootChannelOwner

    initialize = RootChannelOwner.initialize
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_initialize(owner: RootChannelOwner) -> Any:
        started.set()
        await release.wait()
        return await initialize(owner)

    monkeypatch.setattr(RootChannelOwner, "initialize", slow_initialize)
    monkeypatch.setattr(canvas_layout_gate, "PLAYWRIGHT_START_TIMEOUT_SECONDS", 1.0)
    manager = canvas_driver.CanvasPlaywright()
    monkeypatch.setattr("interax_live_lecture.canvas_driver.CanvasPlaywright", lambda: manager)

    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    audit = asyncio.create_task(pool.evaluate_html(""))
    process = None
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        process = manager.pipe.process
        assert process is not None and process.returncode is None
        audit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await audit
        if not handshake_stalls:
            release.set()
        await asyncio.wait_for(pool.close(), timeout=3)
        assert process.returncode is not None
    finally:
        release.set()
        if not audit.done():
            audit.cancel()
            await asyncio.gather(audit, return_exceptions=True)
        if process is not None and process.returncode is None:
            await manager.stop()
        await pool.close()


async def test_cancelled_layout_launch_stops_driver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entered = asyncio.Event()
    stopped = asyncio.Event()

    class DelayedPlaywright:
        @property
        def chromium(self) -> DelayedPlaywright:
            return self

        async def start(self) -> DelayedPlaywright:
            return self

        async def launch(self, **kwargs: object) -> None:
            entered.set()
            await asyncio.Future()

        async def stop(self) -> None:
            stopped.set()

    monkeypatch.setattr(canvas_layout_gate, "_resolve_chromium_executable", lambda: tmp_path)
    monkeypatch.setattr(
        canvas_layout_gate,
        "_create_isolated_chrome_wrapper",
        lambda _exe: (tmp_path, tmp_path / "wrapper"),
    )
    monkeypatch.setattr("interax_live_lecture.canvas_driver.CanvasPlaywright", DelayedPlaywright)
    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    audit = asyncio.create_task(pool.evaluate_html(""))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        audit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await audit
    finally:
        if not audit.done():
            audit.cancel()
            await asyncio.gather(audit, return_exceptions=True)
        await pool.close()
    assert stopped.is_set()


async def test_layout_gate_startup_lock_respects_each_audit_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    starting = asyncio.Event()

    class SlowPlaywright:
        async def start(self) -> SlowPlaywright:
            starting.set()
            await asyncio.sleep(1.8)
            return self

        async def stop(self) -> None:
            pass

    monkeypatch.setattr(canvas_layout_gate, "_resolve_chromium_executable", lambda: tmp_path)
    monkeypatch.setattr(
        canvas_layout_gate,
        "_create_isolated_chrome_wrapper",
        lambda _exe: (tmp_path, tmp_path / "wrapper"),
    )
    monkeypatch.setattr("interax_live_lecture.canvas_driver.CanvasPlaywright", SlowPlaywright)
    loop = asyncio.get_running_loop()
    pool = canvas_layout_gate._LoopBrowserPool(loop)
    first = asyncio.create_task(pool.evaluate_html(""))
    try:
        await asyncio.wait_for(starting.wait(), timeout=2)
        started = loop.time()
        result = await pool.evaluate_html("", timeout_seconds=0.45)
        elapsed = loop.time() - started
        assert result.status == "budget_exhausted"
        assert elapsed < 1.0
        assert not first.done()
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await pool.close()


async def test_layout_pool_close_waits_for_idle_stop_and_rejects_queued_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stopping = asyncio.Event()
    allow_stop = asyncio.Event()
    stopped = asyncio.Event()
    starts = 0

    class IdlePlaywright:
        @property
        def chromium(self) -> IdlePlaywright:
            return self

        async def start(self) -> IdlePlaywright:
            nonlocal starts
            starts += 1
            return self

        async def launch(self, **kwargs: object) -> IdlePlaywright:
            return self

        def is_connected(self) -> bool:
            return True

        async def close(self) -> None:
            pass

        async def stop(self) -> None:
            stopping.set()
            await allow_stop.wait()
            stopped.set()

    monkeypatch.setattr(canvas_layout_gate, "_resolve_chromium_executable", lambda: tmp_path)
    monkeypatch.setattr(
        canvas_layout_gate,
        "_create_isolated_chrome_wrapper",
        lambda _exe: (tmp_path, tmp_path / "wrapper"),
    )
    monkeypatch.setattr(canvas_layout_gate, "LAYOUT_GATE_IDLE_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr("interax_live_lecture.canvas_driver.CanvasPlaywright", IdlePlaywright)
    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    closing = None
    queued = None
    try:
        assert await pool._ensure_handle() is not None
        pool._schedule_idle_close()
        await asyncio.wait_for(stopping.wait(), timeout=2)
        async with pool._lock:
            queued = asyncio.create_task(pool.evaluate_html(""))
            # Let evaluate_html schedule its startup waiter before the pool closes.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not queued.done()
            closing = asyncio.create_task(pool.close())
            await asyncio.sleep(0)
        result = await asyncio.wait_for(queued, timeout=2)
        assert (result.status, result.reason) == ("failed", "pool_closed")
        assert starts == 1
        assert not closing.done()
    finally:
        allow_stop.set()
        if closing is not None:
            await closing
        if queued is not None:
            await asyncio.gather(queued, return_exceptions=True)
        await pool.close()
    assert stopped.is_set()


@pytest.mark.parametrize("driver_stops", [False, True])
async def test_pool_reaps_driver_before_subprocess_handoff(
    monkeypatch: pytest.MonkeyPatch,
    driver_stops: bool,
) -> None:
    loop = asyncio.get_running_loop()
    launch_process = loop.subprocess_exec
    forked = asyncio.Event()
    release = asyncio.Event()
    processes: list[asyncio.SubprocessTransport] = []

    async def delay_driver_handoff(
        make_protocol: Any,
        program: str,
        *args: str,
        **kwargs: Any,
    ) -> tuple[asyncio.SubprocessTransport, asyncio.SubprocessProtocol]:
        transport, protocol = await launch_process(make_protocol, program, *args, **kwargs)
        if "run-driver" in args:
            processes.append(transport)
            if driver_stops:
                os.kill(transport.get_pid(), signal.SIGSTOP)
            forked.set()
            await release.wait()
        return transport, protocol

    monkeypatch.setattr(loop, "subprocess_exec", delay_driver_handoff)
    monkeypatch.setattr(canvas_layout_gate, "PLAYWRIGHT_START_TIMEOUT_SECONDS", 0.15)
    pool = canvas_layout_gate._LoopBrowserPool(loop)
    audit = asyncio.create_task(pool.evaluate_html(""))
    try:
        await asyncio.wait_for(forked.wait(), timeout=3)
        audit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await audit
        await asyncio.wait_for(pool.close(), timeout=3)
        [process] = processes
        assert process.get_returncode() is not None
        with pytest.raises(ProcessLookupError):
            os.kill(process.get_pid(), 0)
    finally:
        for process in processes:
            if process.get_returncode() is None:
                process.kill()
        release.set()
        if not audit.done():
            audit.cancel()
        await asyncio.gather(audit, return_exceptions=True)
        await pool.close()


async def test_layout_pool_idles_after_startup_exhausts_audit_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    closed = asyncio.Event()

    class SlowBrowser:
        @property
        def chromium(self) -> SlowBrowser:
            return self

        async def start(self) -> SlowBrowser:
            return self

        async def launch(self, **kwargs: object) -> SlowBrowser:
            await asyncio.sleep(0.24)
            return self

        def is_connected(self) -> bool:
            return not closed.is_set()

        async def close(self) -> None:
            closed.set()

        async def stop(self) -> None:
            pass

    monkeypatch.setattr(canvas_layout_gate, "_resolve_chromium_executable", lambda: tmp_path)
    monkeypatch.setattr(
        canvas_layout_gate,
        "_create_isolated_chrome_wrapper",
        lambda _: (tmp_path, tmp_path / "wrapper"),
    )
    monkeypatch.setattr(canvas_layout_gate, "LAYOUT_GATE_IDLE_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr("interax_live_lecture.canvas_driver.CanvasPlaywright", SlowBrowser)
    pool = canvas_layout_gate._LoopBrowserPool(asyncio.get_running_loop())
    try:
        result = await pool.evaluate_html("", timeout_seconds=0.5)
        assert result.status == "budget_exhausted"
        assert not closed.is_set()
        await asyncio.wait_for(closed.wait(), timeout=0.5)
    finally:
        await pool.close()
