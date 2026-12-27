from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from interax_live_lecture import canvas_guard as lecture_canvas_guard

APP_ROOT = Path(__file__).resolve().parents[1]
NEEDS_NODE = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def load_canvas_guard():
    """Return the typed canvas_guard module from the application package."""
    return lecture_canvas_guard


def test_sanitize_strips_markdown_code_fences() -> None:
    guard = load_canvas_guard()
    raw = '```html\n<div class="board"><h1>Orbit</h1></div>\n```'

    cleaned = guard.sanitize_canvas_fragment(raw)

    assert cleaned == '<div class="board"><h1>Orbit</h1></div>'
    assert "```" not in cleaned


def test_sanitize_strips_bare_and_svg_fences() -> None:
    guard = load_canvas_guard()
    fenced_svg = "```svg\n<svg viewBox='0 0 100 100'><circle cx='50' cy='50' r='20'/></svg>\n```"
    fenced_bare = "```\n<section>Content</section>\n```"

    assert guard.sanitize_canvas_fragment(fenced_svg).startswith("<svg ")
    assert guard.sanitize_canvas_fragment(fenced_bare) == "<section>Content</section>"


def test_sanitize_unwraps_full_html_document_keeping_head_styles_and_scripts() -> None:
    guard = load_canvas_guard()
    full_doc = """```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Ignored Document Title</title>
  <style>.hero { color: var(--ink); }</style>
  <script>const helper = () => "<body>";</script>
</head>
<body class="page">
  <svg viewBox="0 0 200 100"><title>Kept SVG Title</title><rect width="200" height="100"/></svg>
  <div class="hero">Hello</div>
</body>
</html>
```"""

    cleaned = guard.sanitize_canvas_fragment(full_doc)

    assert "<!DOCTYPE" not in cleaned
    assert "<html" not in cleaned and "</html>" not in cleaned
    assert "<head" not in cleaned and "</head>" not in cleaned
    assert "<body class" not in cleaned and "</body>" not in cleaned
    assert "<meta" not in cleaned
    assert "Ignored Document Title" not in cleaned
    assert "<style>.hero { color: var(--ink); }</style>" in cleaned
    assert 'const helper = () => "<body>";' in cleaned
    assert "<title>Kept SVG Title</title>" in cleaned
    assert '<div class="hero">Hello</div>' in cleaned


def test_sanitize_preserves_head_link_tags_for_external_url_validation() -> None:
    guard = load_canvas_guard()
    full_doc = """<!doctype html>
<html>
<head>
  <link rel="stylesheet" href="https://cdn.example.com/font.css">
  <style>.card { padding: 12px; }</style>
</head>
<body><div class="card">Body content</div></body>
</html>"""

    cleaned = guard.sanitize_canvas_fragment(full_doc)

    assert 'href="https://cdn.example.com/font.css"' in cleaned
    assert "<style>.card { padding: 12px; }</style>" in cleaned
    assert '<div class="card">Body content</div>' in cleaned


@pytest.mark.parametrize(
    "empty_fragment",
    [
        "",
        "   \n\t  ",
        "<style>.a { color: var(--ink); }</style><script>const count = 1;</script>",
        "<div></div>",
        "<div class='stub'><p>Hello</p></div>",
        "<!-- " + ("comment padding " * 10) + " --><div>short</div>",
        (
            '<div class="canvas-shell" style="width:1280px;height:720px;'
            'background:var(--bg);display:flex;align-items:center">   </div>'
        ),
        (
            '<svg viewBox="0 0 1280 720" xmlns="http://www.w3.org/2000/svg" '
            'width="1280" height="720" class="empty-svg-surface"></svg>'
        ),
        (
            '<div class="board" style="width:1280px;height:720px">'
            '<canvas id="stage" width="1200" height="600"></canvas></div>'
        ),
    ],
)
def test_validate_rejects_empty_or_too_short_visible_fragments(empty_fragment: str) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="visible|empty|canvas"):
        guard.validate_canvas_fragment(empty_fragment)


def test_validate_accepts_substantial_html_svg_and_scripted_canvas() -> None:
    guard = load_canvas_guard()
    html_fragment = (
        '<section class="cycle">'
        "<h1>水循环的三步</h1>"
        '<div class="card" data-step="1">蒸发：太阳加热水面，液态水变为水汽上升。</div>'
        '<div class="card" data-step="2">凝结：高空遇冷形成云滴并逐渐聚集。</div>'
        '<div class="card" data-step="3">降水：云滴变重化作雨雪落回地面。</div>'
        "</section>"
    )
    svg_fragment = (
        '<svg viewBox="0 0 1280 720" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="0" y="0" width="1280" height="720" fill="var(--bg)"/>'
        '<circle cx="640" cy="360" r="140" fill="var(--accent)"/>'
        '<path d="M120 520 Q 640 160 1160 520" stroke="var(--ink)" stroke-width="5" fill="none"/>'
        "</svg>"
    )
    canvas_fragment = (
        '<div class="sim-stage"><h2>Wave</h2>'
        '<canvas id="wave" width="1100" height="520"></canvas></div>'
        '<script>const ctx = wave.getContext("2d"); ctx.fillRect(0, 0, 120, 80);</script>'
    )

    assert guard.validate_canvas_fragment(html_fragment) == html_fragment
    assert guard.validate_canvas_fragment(svg_fragment) == svg_fragment
    assert guard.validate_canvas_fragment(canvas_fragment) == canvas_fragment


BASE_BODY = (
    '<section class="canvas-page">'
    "<h1>电磁感应的核心机制</h1>"
    "<p>闭合回路中磁通量发生变化时，回路内部会产生感应电动势与感应电流。</p>"
    "</section>"
)


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        (
            "script_https_src",
            f'{BASE_BODY}<script src="https://cdn.example.com/chart.js"></script>',
        ),
        ("img_http_src", f'{BASE_BODY}<img src="http://example.com/photo.png" alt="p">'),
        ("img_protocol_relative", f'{BASE_BODY}<img src="//cdn.example.com/photo.png" alt="p">'),
        (
            "head_link_stylesheet",
            f'<!doctype html><html><head><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter"></head><body>{BASE_BODY}</body></html>',
        ),
        (
            "svg_xlink_href_external",
            f'{BASE_BODY}<svg viewBox="0 0 200 100">'
            '<image xlink:href="https://example.com/bg.jpg" width="200" height="100"/></svg>',
        ),
        (
            "img_srcset_second_external",
            f"{BASE_BODY}"
            '<img srcset="data:image/png;base64,AAA 1x, https://example.com/2x.png 2x" alt="p">',
        ),
        (
            "entity_encoded_src",
            f'{BASE_BODY}<img src="&#x68;ttps://example.com/encoded.png" alt="p">',
        ),
        (
            "css_url_https",
            '<style>.hero { background-image: url("https://example.com/bg.png"); }</style>'
            f"{BASE_BODY}",
        ),
        (
            "css_url_protocol_relative",
            f"<style>.hero {{ background: url(//cdn.example.com/bg.png); }}</style>{BASE_BODY}",
        ),
        (
            "css_at_import_url",
            f'<style>@import url("https://fonts.googleapis.com/css2?family=Noto+Sans");</style>{BASE_BODY}',
        ),
        (
            "css_at_import_protocol_relative",
            f'<style>@import "//cdn.example.com/theme.css";</style>{BASE_BODY}',
        ),
        (
            "inline_style_url",
            f'<div style="background:url(http://example.com/x.png)">{BASE_BODY}</div>',
        ),
        (
            "js_fetch",
            f'{BASE_BODY}<script>fetch("https://api.example.com/items");</script>',
        ),
        (
            "js_window_fetch_variable",
            f'{BASE_BODY}<script>const endpoint = "/api/v1"; window.fetch(endpoint);</script>',
        ),
        (
            "js_xhr",
            f"{BASE_BODY}<script>const req = new XMLHttpRequest();</script>",
        ),
        (
            "js_websocket",
            f'{BASE_BODY}<script>const sock = new WebSocket("wss://example.com/live");</script>',
        ),
        (
            "js_eventsource",
            f'{BASE_BODY}<script>const stream = new EventSource("/events");</script>',
        ),
        (
            "js_send_beacon",
            f'{BASE_BODY}<script>navigator.sendBeacon("/log", "ok");</script>',
        ),
        (
            "js_dynamic_import_external",
            f'{BASE_BODY}<script>import("https://esm.sh/d3");</script>',
        ),
        (
            "js_module_import_external",
            f'{BASE_BODY}<script type="module">import d3 from "https://esm.sh/d3";</script>',
        ),
        (
            "js_assign_external_src",
            f'{BASE_BODY}<script>const s = document.createElement("script"); s.src = "https://cdn.example.com/a.js";</script>',
        ),
        (
            "js_set_attribute_external_href",
            f'{BASE_BODY}<script>el.setAttribute("href", "//cdn.example.com/a.css");</script>',
        ),
        (
            "inline_onclick_fetch",
            f"{BASE_BODY}<button onclick=\"fetch('https://example.com')\">Run</button>",
        ),
    ],
)
def test_validate_rejects_external_urls_and_network_requests(label: str, payload: str) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="external|network|offline"):
        guard.validate_canvas_fragment(payload)


def test_validate_allows_svg_namespaces_data_uris_internal_refs_and_prose_terms() -> None:
    guard = load_canvas_guard()
    fragment = """
    <style>
      .badge { background-image: url("data:image/svg+xml,%3Csvg/%3E"); clip-path: url(#clip-box); }
    </style>
    <div class="lesson">
      <h1>浏览器网络模型：对比 fetch()、XMLHttpRequest 与 WebSocket</h1>
      <p>本页用离线图示说明请求生命周期，不会真的发起 EventSource 或 sendBeacon。</p>
      <img src="data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg'/>"
           srcset="data:image/jpeg;base64,//9j/4AAQSkZJRg== 1x" alt="inline">
      <svg viewBox="0 0 800 400" xmlns="http://www.w3.org/2000/svg"
           xmlns:xlink="http://www.w3.org/1999/xlink">
        <defs>
          <linearGradient id="grad-1">
            <stop offset="0%" stop-color="var(--accent)"/>
          </linearGradient>
          <clipPath id="clip-box"><rect x="0" y="0" width="800" height="400"/></clipPath>
          <circle id="node-dot" r="14" fill="url(#grad-1)"/>
        </defs>
        <use href="#node-dot" x="120" y="200"/>
        <use xlink:href="#node-dot" x="420" y="200"/>
      </svg>
    </div>
    <script>
      // Comments mentioning fetch() or WebSocket stay allowed.
      const SVG_NS = "http://www.w3.org/2000/svg";
      const XLINK_NS = "http://www.w3.org/1999/xlink";
      const label = "WebSocket 与 fetch() 对比";
      const svg = document.querySelector("svg");
      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttributeNS(XLINK_NS, "xlink:href", "#node-dot");
      if (svg) svg.setAttribute("aria-label", label);
    </script>
    """

    assert guard.validate_canvas_fragment(fragment) == fragment.strip()


async def test_checked_canvas_accepts_scriptless_svg_and_json_script_blocks() -> None:
    guard = load_canvas_guard()
    fragment = (
        f'{BASE_BODY}<svg viewBox="0 0 600 300" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="300" cy="150" r="90" fill="var(--accent)"/></svg>'
        '<script type="application/json" id="meta">{"steps": 3}</script>'
    )

    checked = await guard.checked_canvas(f"```html\n{fragment}\n```")

    assert checked == fragment


@NEEDS_NODE
async def test_checked_canvas_accepts_valid_classic_and_module_scripts() -> None:
    guard = load_canvas_guard()
    classic = (
        f'{BASE_BODY}<canvas id="orbit" width="900" height="420"></canvas>'
        '<input id="speed" type="range" value="3">'
        "<script>"
        'const ctx = orbit.getContext("2d");'
        "let angle = 0;"
        "function draw() {"
        "  const v = parseFloat(speed.value);"
        "  ctx.clearRect(0, 0, orbit.width, orbit.height);"
        "  ctx.fillRect(Math.cos(angle) * v * 20, 120, 18, 18);"
        "}"
        'speed.addEventListener("input", draw);'
        "function tick(t) { angle = t / 1000; draw(); requestAnimationFrame(tick); }"
        "requestAnimationFrame(tick); draw();"
        "</script>"
    )
    module_canvas = (
        f'{BASE_BODY}<div id="out">准备就绪</div>'
        '<script type="module">'
        "const greet = (name) => `Hello ${name}`;"
        'document.getElementById("out").textContent = greet("Canvas");'
        "</script>"
    )

    assert await guard.checked_canvas(classic) == classic
    assert await guard.checked_canvas(module_canvas) == module_canvas


@NEEDS_NODE
async def test_checked_canvas_rejects_script_syntax_errors() -> None:
    guard = load_canvas_guard()
    broken_classic = f"{BASE_BODY}<script>const step = 1; const step = 2;</script>"
    broken_module = f'{BASE_BODY}<script type="module">export const x = ;</script>'

    with pytest.raises(ValueError, match="syntax.*already been declared"):
        await guard.checked_canvas(broken_classic)

    with pytest.raises(ValueError, match="syntax"):
        await guard.checked_canvas(broken_module)


@NEEDS_NODE
async def test_checked_canvas_rejects_startup_and_handler_runtime_errors() -> None:
    guard = load_canvas_guard()
    startup_throw = f"{BASE_BODY}<script>const items = 42; items.forEach(() => {{}});</script>"
    reference_throw = f"{BASE_BODY}<script>undeclaredDrawHelper();</script>"
    handler_throw = (
        f'{BASE_BODY}<button id="toggle">切换</button>'
        "<script>const state = { points: null };"
        'document.getElementById("toggle").onclick = () => { state.points.push(1); };</script>'
    )

    with pytest.raises(ValueError, match="runtime.*forEach is not a function"):
        await guard.checked_canvas(startup_throw)

    with pytest.raises(ValueError, match="runtime.*undeclaredDrawHelper"):
        await guard.checked_canvas(reference_throw)

    with pytest.raises(ValueError, match="runtime.*Cannot read properties of null"):
        await guard.checked_canvas(handler_throw)


SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


def run_wrapped_runtime_in_node(
    wrapped_html: str,
    *,
    step_specs: list[dict[str, object]],
    has_hook: bool = False,
    hook_throws: bool = False,
    stage_scroll: tuple[int, int] = (1280, 720),
    messages: list[dict[str, object]],
    fire_browse_timer: bool = False,
) -> dict[str, object]:
    """Execute host scripts from wrap_canvas in a minimal Node DOM harness."""
    scripts = SCRIPT_TAG_RE.findall(wrapped_html)
    harness = r"""
    const vm = require("node:vm");
    const cfg = JSON.parse(process.argv[1]);
    const makeClassList = () => {
      const set = new Set();
      return {
        add: (...names) => names.forEach((n) => set.add(n)),
        remove: (...names) => names.forEach((n) => set.delete(n)),
        toggle: (name, force) => {
          const on = force === undefined ? !set.has(name) : Boolean(force);
          if (on) set.add(name); else set.delete(name);
          return on;
        },
        contains: (name) => set.has(name),
        values: () => [...set].sort(),
      };
    };
    const rootAttrs = {};
    const rootDocEl = {
      classList: makeClassList(),
      dataset: {},
      setAttribute: (k, v) => { rootAttrs[k] = String(v); },
      getAttribute: (k) => (k in rootAttrs ? rootAttrs[k] : null),
      hasAttribute: (k) => k in rootAttrs,
    };
    const consoleErrors = [];
    const canvasRoot = { clientWidth: 1280, clientHeight: 720, style: {} };
    const canvasStage = {
      scrollWidth: cfg.stageScroll[0],
      scrollHeight: cfg.stageScroll[1],
      style: { transform: "" },
    };
    const stepNodes = cfg.stepSpecs.map((spec) => ({
      dataset: {
        step: String(spec.step),
        ...(spec.reveal ? { reveal: String(spec.reveal) } : {}),
      },
      classList: makeClassList(),
      closest: (sel) => (sel === '[data-reveal="dim"]' && spec.ancestorDim ? {} : null),
    }));
    const listeners = {};
    const timers = [];
    const hookCalls = [];
    const sandbox = {
      innerWidth: 1280,
      innerHeight: 720,
      console: { error: (...args) => consoleErrors.push(args.map(String).join(" ")) },
      addEventListener: (type, fn) => { (listeners[type] ||= []).push(fn); },
      setTimeout: (fn) => { timers.push(fn); return timers.length; },
      clearTimeout: (id) => { timers[id - 1] = null; },
      document: {
        documentElement: rootDocEl,
        body: { append: () => { throw new Error("unexpected body.append"); } },
        getElementById: (id) => {
          if (id === "lecture-canvas-root") return canvasRoot;
          if (id === "lecture-canvas-stage") return canvasStage;
          return null;
        },
        querySelectorAll: (sel) => (sel === "[data-step]" ? stepNodes : []),
      },
    };
    sandbox.window = sandbox;
    sandbox.globalThis = sandbox;
    if (cfg.hasHook) {
      sandbox.__lectureCue = (step) => {
        hookCalls.push(step);
        if (cfg.hookThrows) throw new Error("hook boom");
      };
    }
    const ctx = vm.createContext(sandbox);
    for (const src of cfg.scripts) {
      vm.runInContext(src, ctx, { timeout: 1000 });
    }
    let errorPrevented = false;
    let rejectionPrevented = false;
    for (const fn of listeners.error || []) {
      fn({ message: "simulated script error", preventDefault: () => { errorPrevented = true; } });
    }
    for (const fn of listeners.unhandledrejection || []) {
      fn({
        reason: new Error("simulated rejection"),
        preventDefault: () => { rejectionPrevented = true; },
      });
    }
    for (const message of cfg.messages) {
      for (const fn of listeners.message || []) {
        fn({ data: message });
      }
    }
    if (cfg.fireBrowseTimer) {
      for (const fn of timers) {
        if (typeof fn === "function") fn();
      }
    }
    process.stdout.write(JSON.stringify({
      ready: rootDocEl.classList.contains("canvas-ready"),
      canvasError: rootAttrs["data-canvas-error"] || null,
      consoleErrorCount: consoleErrors.length,
      hookCalls,
      steps: stepNodes.map((n) => ({ step: n.dataset.step, classes: n.classList.values() })),
      stageTransform: canvasStage.style.transform,
      errorPrevented,
      rejectionPrevented,
    }));
    """
    payload = json.dumps(
        {
            "scripts": scripts,
            "stepSpecs": step_specs,
            "hasHook": has_hook,
            "hookThrows": hook_throws,
            "stageScroll": list(stage_scroll),
            "messages": messages,
            "fireBrowseTimer": fire_browse_timer,
        }
    )
    completed = subprocess.run(
        ["node", "-e", harness, payload],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return json.loads(completed.stdout)


def cue_step_message(step: int) -> dict[str, object]:
    return {
        "type": "interax-component-event",
        "topic": "lecture:cue",
        "payload": {"mode": "step", "step": step},
    }


def cue_all_message() -> dict[str, object]:
    return {
        "type": "interax-component-event",
        "topic": "lecture:cue",
        "payload": {"mode": "all"},
    }


def test_wrap_canvas_injects_theme_opaque_surface_fade_in_and_silent_guard() -> None:
    guard = load_canvas_guard()
    theme_css = (
        ":root { --bg: #faf6ef; --bg-pattern: radial-gradient(#eee, #faf6ef); --ink: #222; }"
    )

    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=theme_css, step_count=3)

    assert "--bg: #faf6ef" in wrapped
    assert "1280px" in wrapped and "720px" in wrapped
    assert "background-color: var(--bg" in wrapped
    assert "background-image: var(--bg-pattern" in wrapped
    assert "background-size: var(--bg-size" in wrapped
    assert "260ms" in wrapped and "opacity" in wrapped
    assert 'data-step-count="3"' in wrapped
    assert BASE_BODY in wrapped
    assert "demo-stopped" not in wrapped
    assert "出错" not in wrapped and "失败" not in wrapped
    # Silent error handler must be installed before the worker fragment runs.
    assert wrapped.index("unhandledrejection") < wrapped.index(BASE_BODY)

    raw_declarations = "--bg: #111827; --ink: #f8fafc;"
    wrapped_raw = guard.wrap_canvas(BASE_BODY, theme_css=raw_declarations)
    assert ":root" in wrapped_raw and "--bg: #111827" in wrapped_raw

    with pytest.raises(ValueError, match="step_count"):
        guard.wrap_canvas(BASE_BODY, theme_css=theme_css, step_count=-1)


@NEEDS_NODE
def test_wrap_canvas_injected_scripts_pass_node_syntax_check(tmp_path: Path) -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=4)
    scripts = SCRIPT_TAG_RE.findall(wrapped)

    assert len(scripts) >= 2
    for index, script in enumerate(scripts):
        script_path = tmp_path / f"host-{index}.js"
        script_path.write_text(script, encoding="utf-8")
        completed = subprocess.run(
            ["node", "--check", str(script_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stderr


@NEEDS_NODE
def test_wrap_canvas_cue_bridge_prioritizes_window_lecture_cue() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=4)

    outcome = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 1}, {"step": 2}],
        has_hook=True,
        messages=[
            {"type": "other-event", "topic": "lecture:cue", "payload": {"mode": "step", "step": 9}},
            cue_step_message(1),
            cue_all_message(),
        ],
    )

    assert outcome["ready"] is True
    assert outcome["hookCalls"] == [1, 3]
    # Custom hook owns rendering, so [data-step] classes stay untouched.
    assert outcome["steps"] == [
        {"step": "1", "classes": []},
        {"step": "2", "classes": []},
    ]
    # Host error guard observes runtime errors explicitly instead of swallowing them silently.
    assert outcome["errorPrevented"] is False
    assert outcome["rejectionPrevented"] is False
    assert outcome["canvasError"] is not None
    console_errors = outcome["consoleErrorCount"]
    assert isinstance(console_errors, int) and console_errors >= 2


@NEEDS_NODE
def test_wrap_canvas_cue_bridge_reveals_data_step_hidden_and_dim_modes() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=3)

    step1 = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[
            {"step": 0},
            {"step": 1},
            {"step": 2},
            {"step": 2, "reveal": "dim"},
            {"step": 3, "ancestorDim": True},
        ],
        messages=[cue_step_message(1)],
    )

    assert step1["ready"] is True
    assert step1["steps"] == [
        {"step": "0", "classes": []},
        {"step": "1", "classes": ["is-current"]},
        {"step": "2", "classes": ["is-hidden"]},
        {"step": "2", "classes": ["is-dimmed"]},
        {"step": "3", "classes": ["is-dimmed"]},
    ]

    all_shown = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 1}, {"step": 2, "reveal": "dim"}],
        messages=[cue_step_message(1), cue_all_message()],
    )
    assert all_shown["steps"] == [
        {"step": "1", "classes": []},
        {"step": "2", "classes": []},
    ]

    # Without any lecture:cue message, the browse fallback reveals every step.
    browsed = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 1}, {"step": 2, "reveal": "dim"}],
        messages=[],
        fire_browse_timer=True,
    )
    assert browsed["ready"] is True
    assert browsed["steps"] == [
        {"step": "1", "classes": []},
        {"step": "2", "classes": []},
    ]

    # Once a lecture:cue arrives, the browse timer is cancelled and does not clobber step state.
    cued_then_timer = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 1}, {"step": 2}],
        messages=[cue_step_message(1)],
        fire_browse_timer=True,
    )
    assert cued_then_timer["steps"] == [
        {"step": "1", "classes": ["is-current"]},
        {"step": "2", "classes": ["is-hidden"]},
    ]


@NEEDS_NODE
def test_wrap_canvas_without_steps_stays_visible_and_scales_overflow_stage() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=0)

    outcome = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[],
        stage_scroll=(1600, 900),
        messages=[cue_step_message(1)],
    )

    assert outcome["ready"] is True
    assert "scale(0.8000)" in str(outcome["stageTransform"])


@NEEDS_NODE
def test_wrap_canvas_absorbs_throwing_custom_cue_hook_silently() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=2)

    outcome = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 0}, {"step": 1}, {"step": 2}],
        has_hook=True,
        hook_throws=True,
        messages=[cue_step_message(1)],
    )

    assert outcome["ready"] is True
    assert outcome["hookCalls"] == [1]
    assert outcome["canvasError"] == "hook boom"
    # When custom __lectureCue throws, host falls back to DOM reveal instead of locking opacity:0.
    assert outcome["steps"] == [
        {"step": "0", "classes": []},
        {"step": "1", "classes": ["is-current"]},
        {"step": "2", "classes": ["is-hidden"]},
    ]


@NEEDS_NODE
def test_wrap_canvas_isolates_runtime_before_fragment_and_calls_hook_on_browse() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=4)

    # Host cue runtime is registered in its own <script> BEFORE the worker fragment.
    assert wrapped.index("lecture:cue") < wrapped.index(BASE_BODY)

    browsed = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 0}, {"step": 1}, {"step": 2}],
        has_hook=True,
        messages=[],
        fire_browse_timer=True,
    )
    assert browsed["ready"] is True
    # 240ms browse fallback also drives custom __lectureCue to the final step (stepCount - 1 = 3).
    assert browsed["hookCalls"] == [3]
    assert browsed["steps"] == [
        {"step": "0", "classes": []},
        {"step": "1", "classes": []},
        {"step": "2", "classes": []},
    ]


def test_silent_canvas_fallback_is_transparent_non_blocking_and_textless() -> None:
    guard = load_canvas_guard()
    fallback = guard.SILENT_CANVAS_FALLBACK

    assert isinstance(fallback, str) and fallback.strip()
    assert "pointer-events: none" in fallback or "pointer-events:none" in fallback
    assert "background: transparent" in fallback or "background:transparent" in fallback
    assert "<script" not in fallback.lower()
    text_only = re.sub(r"<style\b[^>]*>.*?</style>", "", fallback, flags=re.DOTALL | re.IGNORECASE)
    text_only = re.sub(r"<[^>]+>", "", text_only).strip()
    assert text_only == ""
    for forbidden in ("失败", "出错", "重做", "error", "demo-stopped"):
        assert forbidden not in fallback.lower()


@pytest.mark.parametrize(
    "non_rendered_fragment",
    [
        (
            "<template><section><h1>不可见的模板内容</h1>"
            "<p>这是一段超过八十字符的模板文字，但在浏览器中永远不会被渲染出来。</p>"
            "</section></template>"
        ),
        (
            "<noscript><section><h1>不可见的降级提示</h1>"
            "<p>开启脚本后这段文字不会渲染，不能用来伪装成非空画板内容。</p>"
            "</section></noscript>"
        ),
        (
            "<div hidden><section><h1>隐藏容器</h1>"
            "<p>带有 hidden 属性的元素在页面上不可见，应当被判定为空白画板。</p>"
            "</section></div>"
        ),
        (
            '<div style="display: none"><section><h1>display none</h1>'
            "<p>使用 display:none 隐藏的大段文字不应通过空白画板检测。</p>"
            "</section></div>"
        ),
        (
            '<div style="visibility: hidden"><section><h1>visibility hidden</h1>'
            "<p>使用 visibility:hidden 隐藏的大段文字不应通过空白画板检测。</p>"
            "</section></div>"
        ),
        (
            '<svg viewBox="0 0 400 400">'
            "<title>这段仅写在 SVG title 和 desc 里的说明文本不会绘制到屏幕上</title>"
            "<desc>只有 defs 里的图形定义而没有真正引用的可见图形也应视为空白</desc>"
            '<defs><circle id="hidden-ball" cx="200" cy="200" r="150" fill="var(--accent)"/></defs>'
            "</svg>"
        ),
    ],
)
def test_validate_rejects_non_rendered_and_hidden_only_fragments(
    non_rendered_fragment: str,
) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="visible|empty|canvas"):
        guard.validate_canvas_fragment(non_rendered_fragment)


def test_validate_accepts_concise_visible_svg_below_80_chars() -> None:
    guard = load_canvas_guard()
    concise_svg = '<svg viewBox="0 0 400 400"><circle cx="200" cy="200" r="150"/></svg>'
    assert len(concise_svg) < 80

    assert guard.validate_canvas_fragment(concise_svg) == concise_svg


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        (
            "iframe_srcdoc",
            f"{BASE_BODY}<iframe srcdoc=\"<img src='https://cdn.example.com/a.png'>\"></iframe>",
        ),
        (
            "object_tag",
            f'{BASE_BODY}<object data="data:text/html,<p>nested</p>" '
            'width="200" height="100"></object>',
        ),
        (
            "embed_tag",
            f'{BASE_BODY}<embed src="data:image/svg+xml,<svg></svg>" width="200" height="100">',
        ),
        (
            "meta_refresh_body",
            f'{BASE_BODY}<meta http-equiv="refresh" content="0;url=https://example.com">',
        ),
        (
            "meta_refresh_head",
            '<!doctype html><html><head><meta http-equiv="refresh" '
            f'content="0;url=https://example.com"></head><body>{BASE_BODY}</body></html>',
        ),
        (
            "css_image_set_external",
            '<style>.hero { background-image: image-set("https://cdn.example.com/bg.png" 1x); }'
            f"</style>{BASE_BODY}",
        ),
        (
            "css_webkit_image_set_external",
            "<style>.hero { background-image: -webkit-image-set(url(//cdn.example.com/bg.png) 1x);"
            f" }}</style>{BASE_BODY}",
        ),
        (
            "js_new_image_external_src",
            f'{BASE_BODY}<script>const img = new Image(); img.src = "https://cdn.example.com/a.png";</script>',
        ),
        (
            "js_bracket_src_external",
            f'{BASE_BODY}<script>const img = new Image(); img["src"] = "http://cdn.example.com/a.png";</script>',
        ),
        (
            "js_style_background_external",
            f'{BASE_BODY}<script>document.body.style.backgroundImage = "url(https://cdn.example.com/a.png)";</script>',
        ),
    ],
)
def test_validate_rejects_hardened_offline_vectors(label: str, payload: str) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="external|offline|not allowed"):
        guard.validate_canvas_fragment(payload)


def test_validate_allows_offline_data_fetch_and_svg_namespaces() -> None:
    guard = load_canvas_guard()
    offline_data_canvas = (
        '<style>.hero { background-image: image-set("data:image/png;base64,AAA" 1x); }</style>'
        '<section class="hero">'
        "<h1>离线数据可视化示例</h1>"
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="0 0 400 200"><circle cx="100" cy="100" r="40" fill="var(--accent)"/></svg>'
        "<script>"
        'const svgNS = "http://www.w3.org/2000/svg";'
        'const el = document.createElementNS(svgNS, "rect");'
        'fetch("data:application/json,%7B%22ok%22%3Atrue%7D").then((r) => r.json());'
        "</script>"
        "</section>"
    )

    assert guard.validate_canvas_fragment(offline_data_canvas) == offline_data_canvas


@NEEDS_NODE
async def test_checked_canvas_catches_plain_error_range_error_and_module_scripts() -> None:
    guard = load_canvas_guard()

    plain_error = f'{BASE_BODY}<script>throw new Error("boom on boot");</script>'
    with pytest.raises(ValueError, match="boom on boot"):
        await guard.checked_canvas(plain_error)

    range_error = f"{BASE_BODY}<script>new Array(-1);</script>"
    with pytest.raises(ValueError, match="RangeError"):
        await guard.checked_canvas(range_error)

    module_ref_error = f'{BASE_BODY}<script type="module">missingCanvasHelper();</script>'
    with pytest.raises(ValueError, match="ReferenceError|missingCanvasHelper"):
        await guard.checked_canvas(module_ref_error)

    mixed_module_and_broken_classic = (
        f'{BASE_BODY}<script type="module">const ok = 1;</script>'
        '<script>throw new Error("classic fault must not be skipped");</script>'
    )
    with pytest.raises(ValueError, match="classic fault must not be skipped"):
        await guard.checked_canvas(mixed_module_and_broken_classic)

    module_relative_import = (
        f'{BASE_BODY}<script type="module">import x from "./helper.js"; console.log(x);</script>'
    )
    with pytest.raises(ValueError, match="import|offline|module"):
        await guard.checked_canvas(module_relative_import)

    # Dynamic obfuscated external URL constructed at runtime is caught during dry-run.
    obfuscated_fetch = (
        f'{BASE_BODY}<script>const u = "ht" + "tp://example.com/api"; fetch(u);</script>'
    )
    with pytest.raises(ValueError, match="offline|external|network|fetch"):
        await guard.checked_canvas(obfuscated_fetch)

    # Valid offline data: fetch and valid module script both pass checked_canvas.
    valid_offline = (
        f'{BASE_BODY}<script type="module">'
        'const label = "ok";'
        'fetch("data:text/plain,hello");'
        "</script>"
    )
    assert await guard.checked_canvas(valid_offline) == valid_offline


@NEEDS_NODE
async def test_dry_run_sandbox_blocks_secret_env_and_host_filesystem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import os

    guard = load_canvas_guard()
    monkeypatch.setenv("CANVAS_GUARD_TOP_SECRET", "sk-live-do-not-leak-999")

    # 1. Inspect actual subprocess invocation: minimal env without secrets + permission flags.
    real_exec = asyncio.create_subprocess_exec
    captured_args: list[tuple[object, ...]] = []
    captured_envs: list[dict[str, str] | None] = []

    async def spy_exec(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        captured_args.append(args)
        env = kwargs.get("env")
        captured_envs.append(dict(env) if isinstance(env, dict) else None)
        return await real_exec(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_exec)
    valid = f"{BASE_BODY}<script>const total = 2 + 3;</script>"
    await guard.checked_canvas(valid)

    assert captured_envs, "expected node subprocesses to run"
    for env in captured_envs:
        assert env is not None
        assert "CANVAS_GUARD_TOP_SECRET" not in env
        assert set(env) <= {"PATH", "LANG"}

    dry_run_argv = [str(part) for part in captured_args[-1]]
    assert any(flag in dry_run_argv for flag in ("--permission", "--experimental-permission"))
    assert any(arg.startswith("--allow-fs-read=") for arg in dry_run_argv)
    assert not any(arg.startswith("--allow-fs-write") for arg in dry_run_argv)
    assert "--allow-child-process" not in dry_run_argv
    assert "--allow-worker" not in dry_run_argv

    # 2. Escape attempts inside Worker JS cannot reach process.env or /etc/passwd.
    monkeypatch.setattr(asyncio, "create_subprocess_exec", real_exec)
    escape_this = (
        f'{BASE_BODY}<script>const p = this.constructor.constructor("return process")(); '
        "if (p.env.CANVAS_GUARD_TOP_SECRET) throw new Error('LEAKED');</script>"
    )
    with pytest.raises(ValueError, match="EvalError|TypeError|Code generation|runtime|Error"):
        await guard.checked_canvas(escape_this)

    escape_host_fn = (
        f'{BASE_BODY}<script>const p = setTimeout.constructor("return process")(); '
        "if (p.env.CANVAS_GUARD_TOP_SECRET) throw new Error('LEAKED');</script>"
    )
    with pytest.raises(ValueError, match="EvalError|Code generation|runtime|Error"):
        await guard.checked_canvas(escape_host_fn)

    # 3. Even running Node directly with the same runner permission flags denies /etc/passwd.
    perm_flag = guard._node_permission_flag(shutil.which("node") or "node")
    assert perm_flag is not None
    probe = subprocess.run(
        [
            shutil.which("node") or "node",
            perm_flag,
            "-e",
            'import("node:fs").then(fs => fs.readFileSync("/etc/passwd", "utf8"))',
        ],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"},
        timeout=10,
    )
    assert probe.returncode != 0
    assert "ERR_ACCESS_DENIED" in probe.stderr


async def test_dry_run_timeout_and_unexpected_exit_never_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    guard = load_canvas_guard()

    class HangingProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.killed = False
            self.waited = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(30)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            self.waited = True
            return -9

    hanging = HangingProcess()

    async def fake_exec_hang(*_args: object, **_kwargs: object) -> HangingProcess:
        return hanging

    monkeypatch.setattr(guard, "NODE_DRY_RUN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_hang)
    with pytest.raises(ValueError, match="timed out|timeout"):
        await guard.dry_run_scripts([], [("while(true){}", False)])
    assert hanging.killed and hanging.waited

    class CrashingProcess:
        returncode: int | None = 1

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"", b"Fatal validator crash\n"

        def kill(self) -> None:
            pass

        async def wait(self) -> int:
            return 1

    async def fake_exec_crash(*_args: object, **_kwargs: object) -> CrashingProcess:
        return CrashingProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_crash)
    with pytest.raises(guard.CanvasValidatorError, match="Fatal validator crash|exit"):
        await guard.dry_run_scripts([], [("const x = 1;", False)])


async def test_syntax_and_dry_run_kill_and_wait_subprocess_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    guard = load_canvas_guard()

    class CancelTrackedProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.kill_calls = 0
            self.wait_calls = 0
            self.started: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        async def communicate(self) -> tuple[bytes, bytes]:
            self.started.set_result(None)
            await asyncio.sleep(60)
            return b"", b""

        def kill(self) -> None:
            self.kill_calls += 1
            self.returncode = -9

        async def wait(self) -> int:
            self.wait_calls += 1
            return -9

    for label, coro_factory in (
        ("syntax", lambda: guard.check_script_syntax("const x = 1;", False)),
        ("dry_run", lambda: guard.dry_run_scripts([], [("const x = 1;", False)])),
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
        # A sandbox startup error can finish the task before communicate() is called.
        done, _ = await asyncio.wait(
            {task, proc.started}, timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            await task
            pytest.fail(f"{label} returned before the subprocess started")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.started in done, f"{label} timed out starting the subprocess"
        assert proc.kill_calls == 1, f"{label} did not kill subprocess on cancel"
        assert proc.wait_calls == 1, f"{label} did not await subprocess on cancel"


@NEEDS_NODE
def test_wrap_canvas_enforces_csp_unbounded_tall_scale_step0_current_and_unwrap() -> None:
    guard = load_canvas_guard()
    wrapped = guard.wrap_canvas(BASE_BODY, theme_css=":root { --bg: #fff; }", step_count=3)

    # Strict offline CSP meta is embedded at the start of the wrapped document.
    assert 'http-equiv="Content-Security-Policy"' in wrapped
    assert "default-src 'none'" in wrapped
    assert "script-src 'unsafe-inline'" in wrapped
    assert "style-src 'unsafe-inline'" in wrapped
    assert "img-src data: blob:" in wrapped
    assert "connect-src data: blob:" in wrapped

    # Unwrap recovers the exact original fragment without host wrapper or CSP.
    assert guard.unwrap_canvas_fragment(wrapped) == BASE_BODY
    assert guard.unwrap_canvas_fragment(BASE_BODY) == BASE_BODY

    # 2400px tall content scales down to 0.3000 (not clamped at 0.4) to fit 720px height.
    tall_outcome = run_wrapped_runtime_in_node(
        wrapped,
        step_specs=[{"step": 0}, {"step": 1}],
        stage_scroll=(1280, 2400),
        messages=[cue_step_message(0)],
    )
    assert "scale(0.3000)" in str(tall_outcome["stageTransform"])
    # Step 0 receives .is-current when current === 0.
    assert tall_outcome["steps"] == [
        {"step": "0", "classes": ["is-current"]},
        {"step": "1", "classes": ["is-hidden"]},
    ]
    # Navigation/embedding CSP directives also harden the iframe against offline escapes.
    assert "base-uri 'none'" in wrapped
    assert "form-action 'none'" in wrapped
    assert "frame-src 'none'" in wrapped


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("relative_img_src", f'{BASE_BODY}<img src="figures/leaf.svg" alt="leaf">'),
        ("dot_relative_img_src", f'{BASE_BODY}<img src="./a.png" alt="a">'),
        ("root_relative_img_src", f'{BASE_BODY}<img src="/assets/logo.png" alt="logo">'),
        ("relative_a_href", f'{BASE_BODY}<a href="other-page.html">More</a>'),
        (
            "relative_svg_xlink_href",
            f'{BASE_BODY}<svg viewBox="0 0 100 100">'
            '<image xlink:href="bg.jpg" width="100" height="100"/></svg>',
        ),
        ("relative_video_poster", f'{BASE_BODY}<video poster="poster.jpg"></video>'),
        (
            "relative_srcset",
            f'{BASE_BODY}<img srcset="figures/leaf.svg 1x, ./leaf2.svg 2x" alt="leaf">',
        ),
        (
            "data_then_relative_srcset",
            f'{BASE_BODY}<img srcset="data:image/png;base64,AAA 1x, ./leaf.png 2x" alt="leaf">',
        ),
        ("relative_css_url", f"<style>.hero {{ background: url(bg.jpg); }}</style>{BASE_BODY}"),
        (
            "relative_css_quoted_url",
            f"<style>.hero {{ background: url('./bg.png'); }}</style>{BASE_BODY}",
        ),
        ("relative_css_at_import", f'<style>@import "theme.css";</style>{BASE_BODY}'),
        (
            "relative_css_image_set",
            f'<style>.hero {{ background-image: image-set("bg.png" 1x); }}</style>{BASE_BODY}',
        ),
        (
            "nested_url_then_relative_css_image_set",
            '<style>.hero { background-image: image-set(url("data:image/png;base64,AAA") 1x, '
            f'"bg.png" 2x); }}</style>{BASE_BODY}',
        ),
        (
            "script_data_src_blocked_by_csp",
            f'{BASE_BODY}<script src="data:text/javascript,1"></script>',
        ),
        (
            "js_relative_img_src",
            f'{BASE_BODY}<script>const img = new Image(); img.src = "./a.png";</script>',
        ),
        (
            "js_mixed_srcset_relative",
            f"{BASE_BODY}<script>const img = new Image(); "
            'img.srcset = "data:image/png;base64,AAA 1x, ./leaf.png 2x";</script>',
        ),
        (
            "js_mixed_quote_style_background_relative",
            f"{BASE_BODY}<script>document.body.style.backgroundImage = \"url('bg.png')\";</script>",
        ),
        (
            "js_relative_fetch_const",
            f'{BASE_BODY}<script>const u = "./data.json"; fetch(u);</script>',
        ),
        (
            "js_shadowed_fetch_const",
            f'{BASE_BODY}<script>let u = "https://evil.test/x"; '
            'function f() { const u = "data:text/plain,1"; } fetch(u);</script>',
        ),
    ],
)
def test_validate_rejects_relative_offline_resource_paths(label: str, payload: str) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="relative|external|offline|not allowed"):
        guard.validate_canvas_fragment(payload)


@NEEDS_NODE
async def test_validate_and_checked_canvas_allow_const_data_uri_fetch() -> None:
    guard = load_canvas_guard()
    const_data_fetch = (
        f"{BASE_BODY}"
        "<script>"
        'const payloadUrl = "data:text/plain,42";'
        "fetch(payloadUrl).then((r) => r.text());"
        "</script>"
    )

    assert guard.validate_canvas_fragment(const_data_fetch) == const_data_fetch
    assert await guard.checked_canvas(const_data_fetch) == const_data_fetch


@pytest.mark.parametrize(
    "hidden_or_degenerate",
    [
        (
            "<div hidden><div>nested inner</div>"
            "这是一段藏在嵌套同名隐藏容器后面的很长文本，绝对不应该被当成可见画板内容通过检查。"
            "</div>"
        ),
        (
            '<div style="display: none"><div><span>deep</span></div>'
            "外层 display:none 内嵌同名 div 关闭后，剩余不可见文本仍必须全部忽略。"
            "</div>"
        ),
        (
            "<template><template>nested</template>"
            "模板标签内嵌套模板后的尾部文字同样不会被浏览器渲染出来，必须拦截。"
            "</template>"
        ),
        '<svg viewBox="0 0 400 400"><circle cx="200" cy="200"/></svg>',
        '<svg viewBox="0 0 400 400"><circle cx="200" cy="200" r="0"/></svg>',
        '<svg viewBox="0 0 400 400"><circle cx="200" cy="200" r="32" style="r: 0"/></svg>',
        '<svg viewBox="0 0 400 400"><ellipse cx="200" cy="200"/></svg>',
        '<svg viewBox="0 0 400 400"><ellipse cx="200" cy="200" rx="50" ry="0"/></svg>',
        '<svg viewBox="0 0 400 400"><ellipse cx="200" cy="200" rx="0" ry="50"/></svg>',
        '<svg viewBox="0 0 400 400"><rect x="0" y="0" width="120"/></svg>',
        '<svg viewBox="0 0 400 400"><rect x="0" y="0" width="120" height="0"/></svg>',
        '<svg viewBox="0 0 400 400"><path stroke="var(--ink)"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="M 10 10"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="M 10 10 M 50 50"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="M 10 10 Z"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="M 10 10 L 10 10 Z"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="M 10 10 l 0 0 h 0 v 0"/></svg>',
        '<svg viewBox="0 0 400 400"><path d="L 50 50"/></svg>',
        '<svg width="0" height="0" viewBox="0 0 400 400"><circle cx="200" cy="200" r="80"/></svg>',
        '<svg viewBox="0 0 0 0"><circle cx="200" cy="200" r="80"/></svg>',
        (
            '<svg viewBox="0 0 400 400">'
            '<line x1="20" y1="30" x2="20" y2="30" stroke="var(--ink)"/></svg>'
        ),
        "<p>十五个字的简短占位纯文本壳子</p>",
    ],
)
def test_validate_rejects_nested_hidden_degenerate_svg_and_tiny_text_stub(
    hidden_or_degenerate: str,
) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="visible|empty|canvas"):
        guard.validate_canvas_fragment(hidden_or_degenerate)


async def test_missing_node_binary_fails_closed_for_scripted_canvas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard = load_canvas_guard()
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(guard.CanvasValidatorError, match="Node|node"):
        await guard.check_script_syntax("const x = 1;", False)

    with pytest.raises(guard.CanvasValidatorError, match="Node|node"):
        await guard.dry_run_scripts([], [("const x = 1;", False)])

    scripted = f"{BASE_BODY}<script>throw new Error('must not pass without node');</script>"
    with pytest.raises(guard.CanvasValidatorError, match="Node|node"):
        await guard.checked_canvas(scripted)


@NEEDS_NODE
async def test_dry_run_catches_unhandled_promise_rejections_and_matches_chromium_script_order() -> (
    None
):
    guard = load_canvas_guard()

    # Unhandled Promise rejections at startup or inside .then/async IIFE must fail dry-run.
    for broken_async in (
        f'{BASE_BODY}<script>Promise.reject(new Error("unhandled boot rejection"));</script>',
        (
            f"{BASE_BODY}<script>"
            'Promise.resolve().then(() => { throw new Error("async then boom"); });</script>'
        ),
        (
            f"{BASE_BODY}<script>"
            '(async () => { await Promise.resolve(); throw new Error("async iife boom"); })();'
            "</script>"
        ),
    ):
        with pytest.raises(ValueError, match="unhandled|boom|rejection"):
            await guard.checked_canvas(broken_async)

    # Handled Promise rejection continues to pass cleanly.
    handled_async = (
        f'{BASE_BODY}<script>Promise.reject(new Error("expected")).catch(() => {{}});</script>'
    )
    assert await guard.checked_canvas(handled_async) == handled_async

    # Chromium executes classic <script> blocks before deferred <script type="module"> blocks.
    module_before_classic = (
        f"{BASE_BODY}"
        '<script type="module">window.setupFromClassic();</script>'
        "<script>window.setupFromClassic = () => 42;</script>"
    )
    assert await guard.checked_canvas(module_before_classic) == module_before_classic


@NEEDS_NODE
async def test_dry_run_supports_html_canvas_instanceof_and_rejects_undrawn_canvas() -> None:
    guard = load_canvas_guard()

    # Legitimate native <canvas> using instanceof HTMLCanvasElement & 2D context passes.
    valid_native_canvas = (
        '<canvas id="wave-stage" width="1280" height="720"></canvas>'
        "<script>"
        'const el = document.getElementById("wave-stage");'
        "if (!(el instanceof HTMLCanvasElement)) throw new Error('expected HTMLCanvasElement');"
        "if (!(window instanceof Window)) throw new Error('expected Window');"
        'const ctx = el.getContext("2d");'
        "if (!(ctx instanceof CanvasRenderingContext2D)) throw new Error('expected 2d ctx');"
        "const snippet = \"import math from 'stdlib'\";"
        'ctx.fillStyle = "#2563eb";'
        "ctx.fillRect(40, 40, 240, 160);"
        "</script>"
    )
    assert await guard.checked_canvas(valid_native_canvas) == valid_native_canvas

    # Canvas-only fragment whose script never invokes any 2D or WebGL paint call is rejected,
    # including a path-only sequence that forgets fill()/stroke().
    for undrawn_canvas in (
        '<canvas id="blank" width="1280" height="720"></canvas><script>const unused = 42;</script>',
        '<canvas id="path-only" width="1280" height="720"></canvas>'
        "<script>"
        'const ctx = document.getElementById("path-only").getContext("2d");'
        "ctx.beginPath(); ctx.rect(10, 10, 100, 100);"
        "</script>",
    ):
        with pytest.raises(ValueError, match="draw|blank|empty|canvas"):
            await guard.checked_canvas(undrawn_canvas)


@NEEDS_NODE
async def test_dry_run_enforces_os_network_isolation_and_blocks_node_net_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import os
    import sys

    guard = load_canvas_guard()
    node = shutil.which("node")
    assert node is not None

    # 1. Inspect subprocess command: uses --no-experimental-fetch, isolated cwd, and OS isolation.
    real_exec = asyncio.create_subprocess_exec
    captured_args: list[tuple[object, ...]] = []
    captured_cwds: list[object] = []

    async def spy_exec(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        captured_args.append(args)
        captured_cwds.append(kwargs.get("cwd"))
        return await real_exec(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_exec)
    await guard.checked_canvas(f"{BASE_BODY}<script>const ok = 1 + 1;</script>")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", real_exec)

    dry_run_argv = [str(part) for part in captured_args[-1]]
    assert "--no-experimental-fetch" in dry_run_argv
    assert isinstance(captured_cwds[-1], str)
    assert "lecture-canvas-" in str(captured_cwds[-1])

    prefix = guard._sandbox_exec_prefix(node)
    if sys.platform.startswith("linux"):
        assert prefix, "expected OS-level network isolation prefix on Linux"
    if prefix:
        assert dry_run_argv[: len(prefix)] == list(prefix)
        # Verify kernel-level network namespace isolation actually blocks raw TCP sockets.
        net_probe = subprocess.run(
            [
                *prefix,
                node,
                "--no-experimental-fetch",
                "-e",
                (
                    'import("node:net").then((net) => {'
                    '  const sock = net.connect(80, "1.1.1.1");'
                    '  sock.on("error", (err) => { console.log(err.code); process.exit(0); });'
                    '  sock.on("connect", () => process.exit(9));'
                    "});"
                ),
            ],
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"},
            timeout=10,
        )
        assert net_probe.returncode == 0
        assert "ENETUNREACH" in net_probe.stdout or "EACCES" in net_probe.stdout

    # 2. Inside dry-run itself, import('node:net'), fetch, WebSocket, and host bindings all fail.
    for hostile_js in (
        f'{BASE_BODY}<script>import("node:net").then(() => {{}});</script>',
        f'{BASE_BODY}<script type="module">import net from "node:net"; net.connect(80);</script>',
        f'{BASE_BODY}<script>fetch("https://example.com/leak");</script>',
        f'{BASE_BODY}<script>new WebSocket("wss://example.com/ws");</script>',
        (
            f"{BASE_BODY}<script>"
            'if (typeof process !== "undefined") throw new Error("host leak");</script>'
        ),
    ):
        if "typeof process" in hostile_js:
            assert await guard.checked_canvas(hostile_js) == hostile_js
        else:
            with pytest.raises(ValueError, match="offline|network|import|external|fetch"):
                await guard.checked_canvas(hostile_js)


@pytest.mark.parametrize(
    "valid_svg",
    [
        '<svg viewBox="0 0 100 100"><ellipse cx="50" cy="50" rx="32"/></svg>',
        '<svg viewBox="0 0 100 100"><ellipse cx="50" cy="50" ry="32"/></svg>',
        '<svg viewBox="0 0 100 100"><ellipse cx="50" cy="50" rx="32" ry="auto"/></svg>',
        '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" style="r: 32px"/></svg>',
        '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" style="r: 32"/></svg>',
        (
            "<style>circle { r: 32px; }</style>"
            '<svg viewBox="0 0 100 100"><circle cx="50" cy="50"/></svg>'
        ),
        '<svg viewBox="0 0 100 100"><path d="M 10 10 50 50"/></svg>',
        '<svg viewBox="0 0 100 100"><path d="M 10 10 A 20 20 0 1050 10"/></svg>',
        '<svg viewBox="0 0 100 100"><path style="d: path(\'M 10 10 L 74 74\')"/></svg>',
    ],
)
def test_validate_accepts_svg2_auto_ellipse_inline_css_radius_and_drawable_paths(
    valid_svg: str,
) -> None:
    guard = load_canvas_guard()

    assert guard.validate_canvas_fragment(valid_svg) == valid_svg


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        (
            "svg_fill_relative",
            '<svg viewBox="0 0 100 100">'
            '<rect width="64" height="64" fill="url(paint.svg#grad)"/></svg>',
        ),
        (
            "svg_stroke_relative",
            '<svg viewBox="0 0 100 100">'
            '<circle cx="50" cy="50" r="32" stroke="url(./s.svg#g)"/></svg>',
        ),
        (
            "svg_filter_relative",
            '<svg viewBox="0 0 100 100">'
            '<circle cx="50" cy="50" r="32" filter="url(fx.svg#blur)"/></svg>',
        ),
        (
            "svg_clip_path_relative",
            '<svg viewBox="0 0 100 100">'
            '<circle cx="50" cy="50" r="32" clip-path="url(c.svg#box)"/></svg>',
        ),
        (
            "svg_mask_relative",
            '<svg viewBox="0 0 100 100">'
            '<circle cx="50" cy="50" r="32" mask="url(/m.svg#mask)"/></svg>',
        ),
        (
            "svg_marker_end_relative",
            '<svg viewBox="0 0 100 100">'
            '<path d="M 0 0 L 64 64" marker-end="url(arrows.svg#tip)"/></svg>',
        ),
        (
            "svg_cursor_relative",
            '<svg viewBox="0 0 100 100" cursor="url(hand.cur), pointer">'
            '<circle cx="50" cy="50" r="32"/></svg>',
        ),
        (
            "js_set_attribute_fill_relative",
            f'{BASE_BODY}<svg id="s" viewBox="0 0 100 100">'
            '<rect id="r" width="64" height="64"/></svg>'
            "<script>"
            'document.getElementById("r").setAttribute("fill", "url(paint.svg#grad)");'
            "</script>",
        ),
        (
            "js_style_fill_relative",
            f'{BASE_BODY}<svg id="s" viewBox="0 0 100 100">'
            '<rect id="r" width="64" height="64"/></svg>'
            '<script>document.getElementById("r").style.fill = "url(paint.svg#grad)";</script>',
        ),
    ],
)
def test_validate_rejects_svg_presentation_attr_relative_urls(label: str, payload: str) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="relative|external|offline|not allowed"):
        guard.validate_canvas_fragment(payload)


def test_validate_allows_svg_internal_fragment_paint_and_filter_urls() -> None:
    guard = load_canvas_guard()
    internal_svg = (
        '<svg viewBox="0 0 100 100">'
        '<defs><linearGradient id="g"><stop offset="0%" stop-color="#fff"/></linearGradient>'
        '<clipPath id="c"><rect width="100" height="100"/></clipPath>'
        '<filter id="f"><feGaussianBlur stdDeviation="2"/></filter>'
        '<mask id="m"><rect width="100" height="100" fill="#fff"/></mask></defs>'
        '<rect width="64" height="64" fill="url(#g)" clip-path="url(#c)" '
        'filter="url(#f)" mask="url(#m)"/>'
        "</svg>"
    )

    assert guard.validate_canvas_fragment(internal_svg) == internal_svg


@NEEDS_NODE
async def test_dry_run_accepts_query_selector_all_canvas_foreach_and_tracks_dom_order() -> None:
    guard = load_canvas_guard()
    foreach_canvas = (
        '<div class="stage"><canvas width="64" height="64"></canvas></div>'
        "<script>"
        "let visited = 0;"
        "document.querySelectorAll('canvas').forEach((node) => {"
        "  if (!(node instanceof HTMLCanvasElement)) throw new Error('expected HTMLCanvasElement');"
        "  visited += 1;"
        "  const ctx = node.getContext('2d');"
        "  ctx.fillStyle = '#2563eb';"
        "  ctx.fillRect(0, 0, 64, 64);"
        "});"
        "if (visited !== 1) throw new Error('querySelectorAll missed canvas');"
        "</script>"
    )
    assert await guard.checked_canvas(foreach_canvas) == foreach_canvas

    compound_selector = (
        '<div class="stage"><canvas class="plot" width="64" height="64"></canvas></div>'
        "<script>"
        "const list = document.querySelectorAll('.stage > canvas.plot');"
        "if (!(list instanceof NodeList) || list.length !== 1) throw new Error('bad NodeList');"
        "for (const c of list) { c.getContext('2d').fillRect(0, 0, 32, 32); }"
        "</script>"
    )
    assert await guard.checked_canvas(compound_selector) == compound_selector


@NEEDS_NODE
async def test_dry_run_rejects_offscreen_only_canvas_and_accepts_mounted_or_blitted() -> None:
    guard = load_canvas_guard()

    # Offscreen-only canvas never attached to DOM and never blitted to page canvas -> rejected.
    offscreen_only = (
        '<canvas id="page-stage" width="8" height="8"></canvas>'
        "<script>"
        "const off = document.createElement('canvas');"
        "off.width = 8; off.height = 8;"
        "const ctx = off.getContext('2d');"
        "ctx.fillStyle = '#ef4444';"
        "ctx.fillRect(0, 0, 8, 8);"
        "</script>"
    )
    with pytest.raises(ValueError, match="mounted|blank|empty|drawn"):
        await guard.checked_canvas(offscreen_only)

    # OffscreenCanvas never transferred/blitted to a mounted page canvas -> rejected.
    offscreen_ctor_only = (
        '<canvas id="page-stage" width="8" height="8"></canvas>'
        "<script>"
        "const off = new OffscreenCanvas(8, 8);"
        "off.getContext('2d').fillRect(0, 0, 8, 8);"
        "</script>"
    )
    with pytest.raises(ValueError, match="mounted|blank|empty|drawn"):
        await guard.checked_canvas(offscreen_ctor_only)

    # Dynamically created canvas drawn and then mounted via appendChild -> accepted.
    mounted_after_draw = (
        '<canvas id="unused-placeholder" width="8" height="8"></canvas>'
        '<div id="mount"></div>'
        "<script>"
        "const c = document.createElement('canvas');"
        "c.width = 64; c.height = 64;"
        "c.getContext('2d').fillRect(0, 0, 64, 64);"
        "document.getElementById('mount').appendChild(c);"
        "</script>"
    )
    assert await guard.checked_canvas(mounted_after_draw) == mounted_after_draw

    # Offscreen canvas blitted onto the mounted page canvas via drawImage -> accepted.
    blitted_to_page = (
        '<canvas id="page-stage" width="8" height="8"></canvas>'
        "<script>"
        "const off = document.createElement('canvas');"
        "off.width = 8; off.height = 8;"
        "off.getContext('2d').fillRect(0, 0, 8, 8);"
        "document.getElementById('page-stage').getContext('2d').drawImage(off, 0, 0);"
        "</script>"
    )
    assert await guard.checked_canvas(blitted_to_page) == blitted_to_page


@NEEDS_NODE
async def test_dry_run_distinguishes_div_from_html_canvas_element_and_blocks_div_get_context() -> (
    None
):
    guard = load_canvas_guard()

    # Exact class hierarchy checks for div vs canvas vs svg match Chromium.
    valid_checks = (
        f'{BASE_BODY}<div id="panel">内容容器</div><canvas id="c" width="64" height="64"></canvas>'
        "<script>"
        "const div = document.getElementById('panel');"
        "const qDiv = document.querySelector('div');"
        "const newDiv = document.createElement('div');"
        "const canvas = document.getElementById('c');"
        "const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');"
        "if (div instanceof HTMLCanvasElement) throw new Error('parsed div is canvas');"
        "if (qDiv instanceof HTMLCanvasElement) throw new Error('queried div is canvas');"
        "if (newDiv instanceof HTMLCanvasElement) throw new Error('created div is canvas');"
        "if (!(div instanceof HTMLDivElement) || !(div instanceof HTMLElement))"
        "  throw new Error('bad div proto');"
        "if (!(canvas instanceof HTMLCanvasElement)) throw new Error('bad canvas proto');"
        "if (!(svg instanceof SVGSVGElement) || svg instanceof HTMLCanvasElement)"
        "  throw new Error('bad svg proto');"
        "canvas.getContext('2d').fillRect(0, 0, 64, 64);"
        "</script>"
    )
    assert await guard.checked_canvas(valid_checks) == valid_checks

    # Calling getContext('2d') on a div must throw TypeError in dry-run just like Chromium.
    div_get_context = (
        f'{BASE_BODY}<div id="panel">不是画布</div>'
        "<script>document.getElementById('panel').getContext('2d');</script>"
    )
    with pytest.raises(ValueError, match="TypeError|getContext|not a function"):
        await guard.checked_canvas(div_get_context)

    # Asserting div instanceof HTMLCanvasElement must fail dry-run just like Chromium.
    div_instanceof_assert = (
        f'{BASE_BODY}<div id="panel">不是画布</div>'
        "<script>"
        "const el = document.querySelector('#panel');"
        "if (!(el instanceof HTMLCanvasElement)) throw new TypeError('panel is not a canvas');"
        "</script>"
    )
    with pytest.raises(ValueError, match="TypeError|not a canvas"):
        await guard.checked_canvas(div_instanceof_assert)


@NEEDS_NODE
async def test_missing_unshare_fails_closed_without_running_unisolated_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    guard = load_canvas_guard()
    real_which = shutil.which

    def which_without_unshare(name: str, *args: object, **kwargs: object) -> str | None:
        if name == "unshare":
            return None
        return real_which(name, *args, **kwargs)  # type: ignore[arg-type]

    spawned: list[tuple[object, ...]] = []

    async def forbid_exec(*args: object, **_kwargs: object) -> object:
        spawned.append(args)
        raise AssertionError("unisolated Node subprocess must never be spawned")

    monkeypatch.setattr(shutil, "which", which_without_unshare)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbid_exec)

    assert guard._sandbox_exec_prefix(real_which("node") or "node") == ()

    with pytest.raises(guard.CanvasValidatorError, match="unshare|isolation"):
        await guard.check_script_syntax("const ok = 1;", False)

    with pytest.raises(guard.CanvasValidatorError, match="unshare|isolation"):
        await guard.dry_run_scripts([], [("const ok = 1;", False)])

    with pytest.raises(guard.CanvasValidatorError, match="unshare|isolation"):
        await guard.checked_canvas(f"{BASE_BODY}<script>const ok = 1 + 1;</script>")

    assert spawned == []


@pytest.mark.parametrize(
    ("label", "truncated_fragment"),
    [
        (
            "bayes_p2_unclosed_script_mid_listener",
            '<div id="app"><h1>条件概率：先验到后验</h1>'
            '<svg viewBox="0 0 800 400"><rect width="800" height="400" fill="#fff"/></svg>'
            "<script>(function(){var state=0;function render(){}"
            "window.__lectureCue=function(step){state=+step||0;render();};"
            "var d=ev",
        ),
        (
            "bayes_p4_unclosed_script_mid_vars",
            '<div id="root"><h1>医学检测直觉陷阱</h1>'
            "<p>当患病率很低时，假阳性人数会远多于真阳性人数。</p>"
            "<script>(function(){var beam1=document.getElementById('beam1');"
            "var labPostL=document.getElementById('labPostL');",
        ),
        (
            "bayes_p10_unclosed_script_mid_loop",
            f"{BASE_BODY}<script>(function(){{"
            "function apply(s){return s;}"
            "window.__lectureCue=function(step){apply(step);};"
            "apply(0);for(var i=0;i<p",
        ),
        (
            "silk_road_p2_truncated_svg_start_tag",
            '<div class="scroll"><h1>丝绸之路商队路线</h1>'
            '<svg viewBox="0 0 1280 720">'
            '<g id="camel"><path d="M2 34 l-6 -6 l3 8" stroke="#5c3a12"/></g>'
            "<!-- Horse/mounted caravan near steppe -->\n"
            '<g id="iHorse" class',
        ),
        (
            "unclosed_style_eof",
            "<style>:root{--bg:#11151c;--ink:#eef1f6;} body[data-step='0'] .obj{",
        ),
        (
            "unclosed_style_inside_head",
            "<!doctype html><html><head><style>.a{color:red;</head>"
            f"<body>{BASE_BODY}</body></html>",
        ),
        (
            "truncated_closing_tag_eof",
            f"{BASE_BODY}<div>补充说明文字内容足够长</di",
        ),
        (
            "unclosed_html_comment_eof",
            f"{BASE_BODY}<!-- trailing comment never closed",
        ),
        (
            "unclosed_root_div_and_svg",
            '<div class="stage"><section><h1>未闭合的根容器</h1>'
            '<svg viewBox="0 0 400 200"><g><circle cx="100" cy="100" r="40"/></g>',
        ),
        (
            "unclosed_root_div_after_script",
            '<div class="stage"><h1>忘记关闭外层 div 的画板</h1>'
            "<p>页面包含完整文案与脚本，但最外层容器缺少闭合标签。</p>"
            "<script>const x = 1;</script>",
        ),
    ],
)
async def test_checked_canvas_rejects_truncated_and_unclosed_fragments(
    label: str,
    truncated_fragment: str,
) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="truncated|unclosed|unbalanced"):
        await guard.checked_canvas(truncated_fragment)


def test_validate_accepts_html5_void_and_self_closing_svg_elements() -> None:
    guard = load_canvas_guard()
    valid_html5 = (
        '<section class="lesson">'
        "<h1>电磁感应与法拉第定律</h1><hr>"
        "<p>磁通量变化产生感应电流。<br>调节滑块观察指针偏转。"
        '<input type="range" min="1" max="10" value="5">'
        '<img src="data:image/svg+xml,%3Csvg/%3E" alt="icon">'
        '<svg viewBox="0 0 400 200">'
        '<defs><linearGradient id="g"><stop offset="0%" stop-color="#fff"/>'
        '<stop offset="100%" stop-color="#2563eb"/></linearGradient></defs>'
        '<rect x="10" y="10" width="120" height="80" fill="url(#g)"/>'
        '<circle cx="200" cy="100" r="40"/>'
        '<ellipse cx="300" cy="100" rx="30" ry="20"/>'
        '<line x1="10" y1="180" x2="390" y2="180" stroke="#000"/>'
        '<polyline points="20,160 80,120 140,150" fill="none" stroke="#000"/>'
        '<polygon points="260,160 300,120 340,160" fill="#f59e0b"/>'
        '<path d="M 10 20 L 90 20" stroke="#000"/>'
        '<use href="#g"/>'
        "</svg>"
        "</section>"
    )

    assert guard.validate_canvas_fragment(valid_html5) == valid_html5


@pytest.mark.parametrize(
    ("label", "occluded_fragment"),
    [
        (
            "ohm_p2_opaque_wood_frame_overlay",
            """<div id="chalk-stage">
            <style>
              #chalk-stage { position:relative; width:1280px; height:720px; background:#123024; }
              .frame {
                position:absolute; inset:0; pointer-events:none;
                border:18px solid #6d4527;
                background:
                  repeating-linear-gradient(
                    102deg, rgba(255,255,255,.045) 0 2px, rgba(0,0,0,.10) 2px 7px
                  ),
                  linear-gradient(180deg, #8a5a31, #6d4527 45%, #5a381e);
                z-index:30;
              }
              .board { position:absolute; inset:18px; background:#1f4438; }
            </style>
            <div class="board">
              <h1>一张图看懂电压、电流与电阻</h1>
              <p>水路比喻：电压是水泵的推力，电阻是水管的窄处，电流是水流。</p>
            </div>
            <div class="frame"></div>
            </div>""",
        ),
        (
            "inline_fixed_solid_cover",
            f'{BASE_BODY}<div class="cover" style="position:fixed;top:0;left:0;width:100%;'
            'height:100%;background:#0f172a;z-index:10"></div>',
        ),
        (
            "pixel_sized_high_alpha_overlay",
            "<style>.veil{position:absolute;top:0;left:0;width:1280px;height:720px;"
            "background:rgba(15,23,42,0.92);pointer-events:none;z-index:5;}</style>"
            f'{BASE_BODY}<div class="veil"><span>★</span></div>',
        ),
        (
            "opaque_pseudo_element_overlay",
            "<style>.stage{position:relative;width:1280px;height:720px;}"
            '.stage::after{content:"";position:absolute;inset:0;z-index:20;background:#1e293b;}</style>'
            f'<div class="stage">{BASE_BODY}</div>',
        ),
    ],
)
def test_validate_rejects_full_viewport_high_z_opaque_overlays(
    label: str,
    occluded_fragment: str,
) -> None:
    guard = load_canvas_guard()

    with pytest.raises(ValueError, match="occlude|overlay"):
        guard.validate_canvas_fragment(occluded_fragment)


def test_validate_allows_root_backgrounds_transparent_frames_and_subtle_textures() -> None:
    guard = load_canvas_guard()
    legitimate = """<div id="chalk-stage">
    <style>
      #chalk-stage {
        position:relative; width:1280px; height:720px;
        background: linear-gradient(180deg, #123024, #16302a);
      }
      .frame {
        position:absolute; inset:0; pointer-events:none;
        border:18px solid #6d4527; background:transparent; z-index:30;
      }
      .grain {
        position:absolute; inset:0; pointer-events:none; opacity:0.2; z-index:20;
        background-image: radial-gradient(rgba(255,255,255,.5) .5px, transparent .6px);
      }
      .vignette {
        position:absolute; inset:0; pointer-events:none; z-index:15;
        background: radial-gradient(circle, transparent 60%, rgba(0,0,0,0.45) 100%);
      }
      .opening {
        position:absolute; inset:0; z-index:5;
        background: radial-gradient(
          70% 80% at 50% 45%, rgba(245,236,224,.96), rgba(245,236,224,.82)
        );
      }
    </style>
    <div class="opening">
      <h1>丝绸之路时空地图</h1>
      <p>从长安出发穿越河西走廊连接中亚与地中海文明。</p>
    </div>
    <div class="grain"></div>
    <div class="vignette"></div>
    <div class="frame"></div>
    </div>"""

    assert guard.validate_canvas_fragment(legitimate) == legitimate


@NEEDS_NODE
async def test_checked_canvas_rejects_duplicate_message_listeners_static_and_dynamic() -> None:
    guard = load_canvas_guard()
    static_listener = (
        f"{BASE_BODY}<script>"
        "window.__lectureCue = (step) => {};"
        "window.addEventListener('message', (ev) => { if (ev.data) console.log(ev.data); });"
        "</script>"
    )
    static_onmessage = (
        f"{BASE_BODY}<script>window.onmessage = (ev) => {{ console.log(ev.data); }};</script>"
    )
    dynamic_listener = (
        f'{BASE_BODY}<script>const evName = "mes" + "sage"; '
        "window.addEventListener(evName, () => {});</script>"
    )
    custom_bus_ok = (
        f"{BASE_BODY}<script>"
        "const bus = { addEventListener: (_t, fn) => fn() };"
        'bus.addEventListener("message", () => {});'
        "</script>"
    )

    for bad in (static_listener, static_onmessage, dynamic_listener):
        with pytest.raises(ValueError, match="message listener|__lectureCue"):
            await guard.checked_canvas(bad)

    assert await guard.checked_canvas(custom_bus_ok) == custom_bus_ok


@NEEDS_NODE
async def test_checked_canvas_dry_run_steps_through_last_step_and_checks_visible_content() -> None:
    guard = load_canvas_guard()
    throws_on_step_2 = (
        f'{BASE_BODY}<div data-step="1">步骤一</div><div data-step="2">步骤二</div>'
        "<script>"
        "const titles = ['开场', '第一步'];"
        "window.__lectureCue = (step) => { const s = titles[step].toUpperCase(); return s; };"
        "</script>"
    )
    with pytest.raises(ValueError, match="runtime|toUpperCase|undefined"):
        await guard.checked_canvas(throws_on_step_2, step_count=3)

    clean_multi_step = (
        f'{BASE_BODY}<div id="out" data-step="1">步骤一</div><div data-step="2">步骤二</div>'
        "<script>"
        "const labels = ['开场', '第一步', '第二步'];"
        "window.__lectureCue = (step, cue) => {"
        "  const idx = Math.max(0, Math.min(labels.length - 1, Number(step) || 0));"
        "  document.getElementById('out').textContent = labels[idx] + ':' + cue.mode;"
        "};"
        "</script>"
    )
    assert await guard.checked_canvas(clean_multi_step, step_count=3) == clean_multi_step

    wipes_dom = f"{BASE_BODY}<script>document.body.innerHTML = '';</script>"
    with pytest.raises(ValueError, match="visible|hid or removed"):
        await guard.checked_canvas(wipes_dom)


def test_overlay_guard_respects_local_containing_block_and_inactive_media_queries() -> None:
    guard = load_canvas_guard()
    local_box_ok = (
        "<style>"
        ".badge { position: relative; width: 60px; height: 60px; }"
        ".badge-bg { position: absolute; inset: 0; background: #ffffff; z-index: 5; }"
        ".badge::before { content: ''; position: absolute; inset: 0; "
        "background: #ffffff; z-index: 6; }"
        "</style>"
        '<div class="badge"><div class="badge-bg"></div></div>'
        '<svg viewBox="0 0 200 120">'
        '<rect x="10" y="10" width="80" height="60" fill="#2563eb"/></svg>'
    )
    assert guard.validate_canvas_fragment(local_box_ok) == local_box_ok

    print_media_ok = (
        "<style>"
        "@media print { .print-cover { position: fixed; inset: 0; "
        "background: #ffffff; z-index: 99; } }"
        "</style>"
        '<div class="print-cover"></div>'
        '<svg viewBox="0 0 200 120"><circle cx="60" cy="60" r="30" fill="#16a34a"/></svg>'
    )
    assert guard.validate_canvas_fragment(print_media_ok) == print_media_ok

    screen_media_blocked = (
        "<style>"
        "@media screen { .screen-cover { position: fixed; inset: 0; "
        "background: #ffffff; z-index: 99; } }"
        "</style>"
        '<div class="screen-cover"></div>'
        '<svg viewBox="0 0 200 120"><circle cx="60" cy="60" r="30" fill="#16a34a"/></svg>'
    )
    with pytest.raises(ValueError, match="occlude"):
        guard.validate_canvas_fragment(screen_media_blocked)

    fullscreen_parent_blocked = (
        "<style>"
        ".stage { position: relative; width: 100%; height: 100%; }"
        ".curtain { position: absolute; inset: 0; background: #ffffff; z-index: 5; }"
        "</style>"
        '<div class="stage"><div class="curtain"></div>'
        '<svg viewBox="0 0 200 120"><circle cx="60" cy="60" r="30" fill="#16a34a"/></svg></div>'
    )
    with pytest.raises(ValueError, match="occlude"):
        guard.validate_canvas_fragment(fullscreen_parent_blocked)


def test_svg_guard_rejects_mismatched_nesting_and_keeps_html_optional_tags() -> None:
    guard = load_canvas_guard()
    mismatched_svg = '<svg viewBox="0 0 100 100"><g><circle cx="50" cy="50" r="15"/></svg>'
    with pytest.raises(ValueError, match="unbalanced|SVG|<g>"):
        guard.validate_canvas_fragment(mismatched_svg)

    stray_svg_close = '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="15"/></g></svg>'
    with pytest.raises(ValueError, match="unbalanced|unexpected SVG"):
        guard.validate_canvas_fragment(stray_svg_close)

    html_optional_ok = (
        '<div class="notes"><ul>'
        "<li>第一条教学要点说明：展示 HTML 可选结束标签在正文列表中的合法写法"
        "<li>第二条教学要点说明：展示列表项自动闭合不会误触发 SVG 严格嵌套报错"
        "</ul><p>一段完整的补充说明文字，用于验证非 SVG 区域保留独立 HTML 规则。</div>"
    )
    assert guard.validate_canvas_fragment(html_optional_ok) == html_optional_ok


@NEEDS_NODE
async def test_dry_run_rejects_empty_main_hiding_all_inner_content_during_cue() -> None:
    guard = load_canvas_guard()
    hides_inner_on_cue = (
        '<main id="stage"><div id="content" data-step="1">可见教学正文内容</div></main>'
        "<script>"
        "window.__lectureCue = (step) => {"
        "  if (step === 1) document.getElementById('content').style.display = 'none';"
        "};"
        "</script>"
    )
    with pytest.raises(ValueError, match="visible|step 1"):
        await guard.checked_canvas(hides_inner_on_cue, step_count=2)

    zero_opacity_inner = (
        '<main id="stage"><svg id="viz" viewBox="0 0 100 100">'
        '<circle cx="50" cy="50" r="20" fill="#2563eb"/></svg></main>'
        "<script>"
        "window.__lectureCue = (step) => {"
        "  document.getElementById('viz').style.opacity = '0';"
        "};"
        "</script>"
    )
    with pytest.raises(ValueError, match="visible"):
        await guard.checked_canvas(zero_opacity_inner, step_count=2)

    clears_text_leaves_empty_main = (
        '<main id="stage"><div id="box">完整教学正文</div></main>'
        "<script>document.getElementById('box').textContent = '';</script>"
    )
    with pytest.raises(ValueError, match="visible"):
        await guard.checked_canvas(clears_text_leaves_empty_main)


def test_svg_guard_enforces_strict_nesting_for_svg_reentered_inside_foreign_object() -> None:
    guard = load_canvas_guard()
    unclosed_g_inside_reentered_svg = (
        '<svg viewBox="0 0 200 120">'
        '<foreignObject x="0" y="0" width="120" height="80">'
        '<svg viewBox="0 0 60 60"><g><circle cx="30" cy="30" r="10" fill="#2563eb"/></svg>'
        "</foreignObject></svg>"
    )
    with pytest.raises(ValueError, match="unbalanced|SVG|<g>"):
        guard.validate_canvas_fragment(unclosed_g_inside_reentered_svg)

    unclosed_foreign_object = (
        '<svg viewBox="0 0 200 120">'
        '<foreignObject x="0" y="0" width="120" height="80">'
        "<p>忘记闭合 foreignObject 标签的说明文字</svg>"
    )
    with pytest.raises(ValueError, match="unbalanced|<foreignobject>"):
        guard.validate_canvas_fragment(unclosed_foreign_object)

    balanced_reentered_svg = (
        '<svg viewBox="0 0 200 120">'
        '<foreignObject x="0" y="0" width="160" height="100">'
        "<div><p>HTML 说明文字允许省略闭合标签<br>"
        '<svg viewBox="0 0 60 60"><g><circle cx="30" cy="30" r="10" fill="#2563eb"/></g></svg>'
        "</div></foreignObject></svg>"
    )
    assert guard.validate_canvas_fragment(balanced_reentered_svg) == balanced_reentered_svg


@NEEDS_NODE
async def test_dry_run_checks_css_class_hiding_and_empty_svg_text_across_steps() -> None:
    guard = load_canvas_guard()

    # 1. Emptying the sole SVG <text> at step 1 leaves no visible text or geometry.
    empties_sole_svg_text = (
        '<svg viewBox="0 0 320 120">'
        '<text id="only-label" x="20" y="60" font-size="24">唯一向量概念标题说明</text>'
        "</svg>"
        "<script>"
        "window.__lectureCue = (step) => {"
        "  const el = document.getElementById('only-label');"
        "  if (step === 1) el.textContent = '';"
        "};"
        "</script>"
    )
    with pytest.raises(ValueError, match="visible|step 1"):
        await guard.checked_canvas(empties_sole_svg_text, step_count=2)

    # 2. Hiding sole visible content via a CSS class rule (display/visibility/opacity).
    for prop in ("display: none", "visibility: hidden", "opacity: 0"):
        hides_by_class = (
            f"<style>.is-off {{ {prop}; }}</style>"
            '<main id="stage"><div id="body" data-step="1">唯一可见教学正文内容展示</div></main>'
            "<script>"
            "window.__lectureCue = (step) => {"
            "  if (step === 1) document.getElementById('body').classList.add('is-off');"
            "};"
            "</script>"
        )
        with pytest.raises(ValueError, match="visible|step 1"):
            await guard.checked_canvas(hides_by_class, step_count=2)

    # 3. Cascading class reveal (.panel { opacity: 0 } + .panel.active { opacity: 1 }) stays valid.
    cascading_reveal_ok = (
        "<style>"
        ".panel { opacity: 0; }"
        ".panel.active { opacity: 1; }"
        "</style>"
        '<main id="stage">'
        '<div id="p0" class="panel active" data-step="0">第一步核心概念说明内容</div>'
        '<div id="p1" class="panel" data-step="1">第二步公式推导说明内容</div>'
        "</main>"
        "<script>"
        "window.__lectureCue = (step) => {"
        "  document.getElementById('p0').classList.toggle('active', step === 0);"
        "  document.getElementById('p1').classList.toggle('active', step >= 1);"
        "};"
        "</script>"
    )
    assert await guard.checked_canvas(cascading_reveal_ok, step_count=2) == cascading_reveal_ok

    # 4. Emptying sole SVG <text> via replaceChildren() at step 1 must be rejected.
    replace_children_empty = (
        '<svg viewBox="0 0 320 120">'
        '<text id="only-label" x="20" y="60" font-size="24">唯一向量概念标题说明</text>'
        "</svg>"
        "<script>"
        "window.__lectureCue = (step) => {"
        "  const el = document.getElementById('only-label');"
        "  if (step === 1) el.replaceChildren();"
        "};"
        "</script>"
    )
    with pytest.raises(ValueError, match="visible|step 1"):
        await guard.checked_canvas(replace_children_empty, step_count=2)

    # 5. Hiding sole visible content via :not(.active) when removing 'active' at step 1 must fail.
    not_active_hidden = (
        "<style>.panel:not(.active) { display: none; }</style>"
        '<main id="stage">'
        '<div id="body" class="panel active" data-step="0">唯一可见教学正文内容展示</div>'
        "</main>"
        "<script>"
        "window.__lectureCue = (step) => {"
        "  if (step === 1) document.getElementById('body').classList.remove('active');"
        "};"
        "</script>"
    )
    with pytest.raises(ValueError, match="visible|step 1"):
        await guard.checked_canvas(not_active_hidden, step_count=2)

    # 6. Replacing SVG <text> content via replaceChildren(document.createTextNode(...)) stays valid.
    replace_children_text_node_ok = (
        '<svg viewBox="0 0 320 120">'
        '<text id="only-label" x="20" y="60" font-size="24">初始向量概念标题说明</text>'
        "</svg>"
        "<script>"
        "window.__lectureCue = (step) => {"
        "  const el = document.getElementById('only-label');"
        "  if (step === 1) el.replaceChildren(document.createTextNode('新正文向量推导说明'));"
        "};"
        "</script>"
    )
    assert (
        await guard.checked_canvas(replace_children_text_node_ok, step_count=2)
        == replace_children_text_node_ok
    )


def test_validate_canvas_rejects_html_breakout_tags_inside_svg_but_allows_tspan_and_foreign() -> (
    None
):
    guard = load_canvas_guard()

    for bad_svg in (
        '<svg viewBox="0 0 600 300">'
        '<text x="40" y="80">f(x) 是<span fill="#b23a1e">密度</span>，不是概率</text>'
        "</svg>",
        '<svg viewBox="0 0 600 300"><text x="40" y="80">第一行<br/>第二行</text></svg>',
        '<svg viewBox="0 0 600 300"><text x="40" y="80">P(B<sub>1</sub>)</text></svg>',
        '<svg viewBox="0 0 600 300"><g><div>非法嵌在 SVG 里的 div</div></g></svg>',
    ):
        with pytest.raises(ValueError, match="breaks HTML5 parsing"):
            guard.validate_canvas_fragment(bad_svg)

    tspan_ok = (
        '<svg viewBox="0 0 600 300">'
        '<text x="40" y="80" fill="#1c222d">'
        'f(x) 是<tspan fill="#b23a1e" font-weight="700">密度</tspan>，不是概率'
        "</text>"
        "</svg>"
    )
    assert guard.validate_canvas_fragment(tspan_ok) == tspan_ok

    foreign_ok = (
        '<svg viewBox="0 0 600 300">'
        '<foreignObject x="20" y="20" width="240" height="100">'
        '<div xmlns="http://www.w3.org/1999/xhtml">'
        "<span>合法嵌入在 foreignObject 内部的富文本公式说明</span>"
        "</div>"
        "</foreignObject>"
        "</svg>"
    )
    assert guard.validate_canvas_fragment(foreign_ok) == foreign_ok

    # WHATWG SVG HTML integration points (<desc>, <title>) allow rich HTML; <font color=...> breaks.
    desc_title_ok = (
        '<svg viewBox="0 0 600 300">'
        "<title><span>图表标题</span></title>"
        "<desc><b>详细图注说明文字</b></desc>"
        '<rect x="10" y="10" width="200" height="100" fill="#1e293b"/>'
        "</svg>"
    )
    assert guard.validate_canvas_fragment(desc_title_ok) == desc_title_ok

    font_breakout = (
        '<svg viewBox="0 0 600 300">'
        '<text x="20" y="60">前缀<font color="red">红字</font></text>'
        '<rect x="10" y="10" width="200" height="100" fill="#1e293b"/>'
        "</svg>"
    )
    with pytest.raises(ValueError, match="breaks HTML5 parsing"):
        guard.validate_canvas_fragment(font_breakout)


def test_validate_canvas_rejects_raw_latex_in_prose_but_allows_currency_and_code() -> None:
    guard = load_canvas_guard()

    for bad_latex in (
        '<div style="padding:40px"><h1>质能方程</h1>'
        "<p>公式 $E=mc^2$ 说明能量与质量等价关系。</p></div>",
        '<div style="padding:40px"><h1>大数定律</h1>'
        "<p>样本均值 \\(\\bar X_n\\) 依概率收敛于期望值。</p></div>",
        '<div style="padding:40px"><h1>函数记号</h1>'
        "<p>密度函数记为 \\(f(x)\\) 用于积分求面积。</p></div>",
        '<div style="padding:40px"><h1>块级公式</h1>'
        "<p>二次函数 $$x^2$$ 在原点取得最小值。</p></div>",
        '<div style="padding:40px"><h1>变量记号</h1>'
        "<p>当随机变量 $x$ 趋于无穷大时概率趋近于一。</p></div>",
        '<div style="padding:40px"><h1>条件概率</h1>'
        "<p>核心公式 \\[P(A|B)=\\frac{P(AB)}{P(B)}\\] 直观含义。</p></div>",
        '<div style="padding:40px"><h1>数组公式</h1>'
        "<p>递推关系 \\[f[0] = 1\\] 展示初值条件。</p></div>",
    ):
        with pytest.raises(ValueError, match="raw LaTeX"):
            guard.validate_canvas_fragment(bad_latex)

    currency_and_code_ok = (
        '<div style="padding:40px">'
        "<h1>股票手续费与代码示例</h1>"
        "<p>每笔交易成本从 $5 到 $10.50 不等，总预算 $99 即可演练。</p>"
        "<pre><code>const tex = '$E=mc^2$'; const x = '\\(\\bar X_n\\)';</code></pre>"
        "</div>"
    )
    assert guard.validate_canvas_fragment(currency_and_code_ok) == currency_and_code_ok
