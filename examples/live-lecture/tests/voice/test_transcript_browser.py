"""Exercise the lecture transcript with RTVI events in a CPU browser."""

import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from playwright.async_api import Error, Page, async_playwright, expect

from interax_work.components import component_document
from tests.voice.delivery_helpers import (
    check_board_recovery,
    check_submission_cards,
    check_unconfirmed_submission,
)

WEB = Path(__file__).resolve().parents[2] / "src/interax_live_lecture/web"


@pytest.fixture
async def fresh_lecture_page(tmp_path: Path) -> AsyncIterator[Page]:
    if not (WEB / "node_modules/esbuild").exists():
        pytest.skip("Install the lecture web workspace dependencies")
    bundle = tmp_path / "main.js"
    css = tmp_path / "style.css"
    player = tmp_path / "player-worklet.js"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            r"""
import { build } from 'esbuild';
await build({entryPoints: ['style.css'], bundle: true, outfile: process.argv[2]});
await build({
  entryPoints: ['../../../../../src/interax_voice/web/src/player-worklet.ts'],
  bundle: true, outfile: process.argv[3],
});
await build({
  entryPoints: ['src/main.ts'], bundle: true, format: 'esm', outfile: process.argv[1],
  plugins: [{ name: 'mock-rtvi', setup(build) {
    build.onResolve({filter: /^@pipecat-ai\//}, args => ({path: args.path, namespace: 'mock'}));
    build.onLoad({filter: /.*/, namespace: 'mock'}, () => ({contents: `
      window.clients = [];
      window.sent = [];
      window.connections = [];
      export class PipecatClient {
        state = 'disconnected';
        hasDevices = false;
        micChunks = 0;
        sentAudioFrames = 0;
        on() {}
        once(_event, resolve) { this.onDisconnect = resolve; }
        setState(state) {
          this.state = state;
          this.callbacks.onTransportStateChanged(state);
        }
        async initDevices() {
          this.setState('initializing');
          if (window.useRealMedia) await this.media.initialize();
          if (window.holdPermission) await new Promise(resolve => { window.grantMic = resolve; });
          this.hasDevices = true;
          this.setState('initialized');
        }
        async connect({wsUrl}) {
          window.connections.push(wsUrl);
          if (window.useRealMedia) await this.media.connect();
          this.setState('ready');
          return new Promise(resolve => { window.finishConnection = resolve; });
        }
        async disconnect() {
          this.setState('disconnecting');
          if (window.useRealMedia) await this.media.disconnect();
          this.setState('disconnected');
          this.hasDevices = false;
          this.callbacks.onDisconnected?.();
          this.onDisconnect?.();
          this.onDisconnect = undefined;
        }
        async cut() {
          this.callbacks.onError({data: {error: 'websocket connection closed', fatal: true}});
          await this.disconnect();
        }
        enableMic(enabled) { this.media.enableMic(enabled); }
        sendClientMessage(type, data) { window.sent.push({type, data}); }
        off() {}
        constructor(options) {
          this.callbacks = window.callbacks = options.callbacks;
          this.media = options.transport.mediaManager;
          this.media.setClientOptions({...options, callbacks: {
            ...options.callbacks,
            onLocalAudioLevel: level => {
              this.micChunks++;
              options.callbacks.onLocalAudioLevel?.(level);
            },
          }});
          this.media.setUserAudioCallback(() => this.sentAudioFrames++);
          window.client = this;
          window.clients.push(this);
        }
      }
      export class WebSocketTransport {
        constructor({mediaManager}) { this.mediaManager = mediaManager; }
      }
      export const RTVIEvent = {};
    `}));
  }}],
});
""",
            str(bundle),
            str(css),
            str(player),
        ],
        cwd=WEB,
        check=True,
    )

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(args=["--disable-gpu"])
        except Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Install Playwright Chromium to run the lecture regression")
            raise
        try:
            page = await browser.new_page()
            await page.route(
                "https://lecture.test/",
                lambda route: route.fulfill(content_type="text/html", path=WEB / "index.html"),
            )
            await page.route(
                "https://lecture.test/main.js",
                lambda route: route.fulfill(content_type="text/javascript", path=bundle),
            )
            await page.route(
                "https://lecture.test/style.css",
                lambda route: route.fulfill(content_type="text/css", path=css),
            )
            await page.route(
                "https://lecture.test/player-worklet.js",
                lambda route: route.fulfill(content_type="text/javascript", path=player),
            )
            await page.route(
                "https://lecture.test/turn-schemes",
                lambda route: route.fulfill(content_type="application/json", body="{}"),
            )
            await page.route(
                "https://lecture.test/lecture/courses?language={en,zh}",
                lambda route: route.fulfill(
                    json={
                        "courses": [
                            {
                                "id": "geometry",
                                "title": "Geometry"
                                if route.request.url.endswith("=en")
                                else "几何",
                                "clips": [
                                    {"id": "angle", "title": "角度", "steps": 2, "pictured": False},
                                    {
                                        "id": "triangle",
                                        "title": "三角形",
                                        "steps": 3,
                                        "pictured": False,
                                    },
                                ],
                            }
                        ]
                    }
                ),
            )
            await page.route(
                "https://lecture.test/lecture/clips/triangle?language={en,zh}",
                lambda route: route.fulfill(
                    content_type="text/html; charset=utf-8", body="<p>三角形动画</p>"
                ),
            )
            await page.route(
                "https://lecture.test/conversations",
                lambda route: route.fulfill(json={"id": "lesson", "conversations": []}),
            )
            await page.route(
                "https://lecture.test/lecture/material",
                lambda route: route.fulfill(
                    json={"enabled": True, "accept": ".txt,.md,.pdf", "maxBytes": 15_728_640}
                ),
            )
            await page.route(
                "https://lecture.test/lecture/material?name=*",
                lambda route: route.fulfill(
                    json={"name": "讲义.pdf", "text": "一张图", "pages": 2}
                ),
            )
            await page.goto("https://lecture.test/")
            await page.wait_for_function("window.callbacks !== undefined")
            yield page
        finally:
            await browser.close()


@pytest.fixture
async def lecture_page(fresh_lecture_page: Page) -> Page:
    await fresh_lecture_page.locator("#language-toggle").click()
    # Wait for the language change to finish before the mock transport becomes ready.
    await expect(fresh_lecture_page.locator(".course-load input")).to_have_attribute(
        "aria-label", "预加载 几何"
    )
    return fresh_lecture_page


@pytest.mark.parametrize("starts_new_turn", [False, True], ids=["backchannel", "new-turn"])
async def test_playback_updates_stay_in_the_original_bubble(
    lecture_page: Page, starts_new_turn: bool
):
    page = lecture_page
    await page.evaluate(
        """(startsNewTurn) => {
      callbacks.onBotLlmStarted();
      callbacks.onServerMessage({type: 'action_tag', tag: '<needs_clarification>'});
      callbacks.onBotOutput({
        text: '你大概上几年级？', segment_id: 7, spoken_status: 'new'
      });
      const input = startsNewTurn ? '现在是小学生。' : '嗯，对。';
      callbacks.onUserInput({text: input, final: false});
      if (startsNewTurn) callbacks.onUserStartedSpeaking();
      callbacks.onUserInput({text: input, final: true});
      if (startsNewTurn) {
        callbacks.onBotLlmStarted();
        callbacks.onBotOutput({text: '好，马上开讲。', segment_id: 8});
      }
      callbacks.onBotOutput({
        text: '你大概上几年级？（已播报）', segment_id: 7, spoken_status: 'completed'
      });
    }""",
        starts_new_turn,
    )
    lines = page.locator("#transcript li")
    expected = ["<needs_clarification>你大概上几年级？（已播报）"]
    expected += ["现在是小学生。", "好，马上开讲。"] if starts_new_turn else ["嗯，对。"]
    assert await lines.all_text_contents() == expected
    await expect(lines.first.locator("[data-bot-segment='0:7']")).to_have_text(
        "你大概上几年级？（已播报）"
    )

    # Narration has no LLM start event. A new page can contain the same words again.
    await page.evaluate("""() => {
      callbacks.onServerMessage({type: 'lecture_cue', pageId: '2', step: 0});
      callbacks.onBotOutput({text: '你大概上几年级？', segment_id: 9});
    }""")
    assert await lines.all_text_contents() == [*expected, "你大概上几年级？"]


async def test_material_uploaded_before_call_is_sent_once_when_bot_is_ready(
    lecture_page: Page,
) -> None:
    page = lecture_page
    stage = page.get_by_role("main", name="画板舞台")
    await expect(stage.get_by_role("heading", name="想学点什么？")).to_be_visible()
    await expect(
        stage.get_by_text("点下方麦克风直接开口，任何主题都能现场画图讲解")
    ).to_be_visible()
    for prompt in ["用生活例子讲讲线性回归", "画图解释梯度下降", "从零入门贝叶斯定理"]:
        await expect(stage.get_by_text(f"“{prompt}”", exact=True)).to_be_visible()
    await expect(stage.get_by_role("button", name="上传讲义")).to_have_count(0)
    toggle = page.get_by_role("button", name="课程与讲义", exact=True)
    await expect(toggle).to_have_text("课程与讲义")
    await toggle.click()
    drawer = page.get_by_role("complementary", name="课程与讲义")
    upload = drawer.get_by_role("button", name="上传讲义")
    await expect(upload).to_be_enabled()
    async with page.expect_file_chooser() as chooser:
        await upload.click(timeout=2_000)
    await (await chooser.value).set_files(
        {"name": "讲义.pdf", "mimeType": "application/pdf", "buffer": b"test"}
    )
    await expect(drawer.get_by_text("讲义.pdf · 2 页 · 3 字", exact=False)).to_be_visible()
    await expect(toggle.get_by_text("已选 1", exact=True)).to_be_visible()
    await page.keyboard.press("Escape")
    assert await page.evaluate("sent") == []
    await page.get_by_role("button", name="开始通话").click()
    await page.wait_for_function("window.finishConnection !== undefined")
    assert await page.evaluate("sent") == []
    await page.evaluate("finishConnection()")
    await page.wait_for_function("sent.some(({type}) => type === 'lecture-material')")
    await expect(toggle.get_by_text("已选 1", exact=True)).to_be_visible()
    assert await page.evaluate("sent.filter(({type}) => type === 'lecture-material')") == [
        {"type": "lecture-material", "data": {"name": "讲义.pdf", "text": "一张图"}}
    ]


async def test_course_drawer_updates_badge_and_previews_animations(lecture_page: Page) -> None:
    page = lecture_page
    stage = page.get_by_role("main", name="画板舞台")
    await expect(stage.get_by_role("checkbox")).to_have_count(0)
    toggle = page.get_by_role("button", name="课程与讲义", exact=True)
    await expect(toggle).to_have_text("课程与讲义")
    await toggle.click()
    drawer = page.get_by_role("complementary", name="课程与讲义")
    preload = drawer.get_by_role("checkbox", name="预加载 几何")
    await expect(drawer.locator(".course-load")).to_have_text("预加载")
    await preload.check()
    await expect(drawer.locator("[data-course-note]")).to_contain_text("已预加载 1 门")
    await expect(toggle.get_by_text("已选 1", exact=True)).to_be_visible()
    await preload.uncheck()
    await expect(toggle).to_have_text("课程与讲义")
    await drawer.get_by_role("button", name="几何", exact=True).click()
    await drawer.get_by_role("searchbox").fill("不存在的动画")
    await expect(drawer.get_by_text("没有匹配的动画")).to_be_visible()
    await drawer.get_by_role("searchbox").fill("三角")
    await expect(drawer.get_by_role("button", name="角度", exact=False)).to_have_count(0)
    await drawer.get_by_role("button", name="三角形", exact=False).click()
    preview = page.get_by_role("dialog", name="三角形")
    await expect(preview).to_be_visible()
    await expect(preview.frame_locator("iframe").locator("p")).to_have_text("三角形动画")
    await page.keyboard.press("Escape")
    await expect(preview).to_be_hidden()
    await expect(page.locator(".clip-preview iframe")).to_have_attribute("src", "about:blank")
    await expect(drawer).to_be_visible()
    await page.keyboard.press("Escape")
    await expect(drawer).to_be_hidden()


@pytest.mark.parametrize("function_name", ["send_message", "lecture_board"])
async def test_active_delegation_takes_priority_over_writing_and_preparation(
    lecture_page: Page, function_name: str
) -> None:
    page = lecture_page
    pill = page.locator("[data-pill-label]")
    await page.evaluate("""() => {
      callbacks.onServerMessage({
        type: 'voice_intent', preparation: {state: 'working'}, summary: '准备几何内容'
      });
    }""")
    await expect(pill).to_have_text("正在准备")
    await page.evaluate(
        """functionName => {
      callbacks.onServerMessage({type: 'lecture_writing', writing: true, pages: 2});
      callbacks.onLLMFunctionCallInProgress({
        function_name: functionName, tool_call_id: 'tool', arguments: {request: '补一道题'}
      });
      callbacks.onServerMessage({
        type: 'a2a_submission', toolCallId: 'tool',
        result: {status: 'accepted', agent: 'board', task_id: 'task', task_state: 'working'}
      });
    }""",
        function_name,
    )
    await expect(pill).to_contain_text("后台任务")
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'a2a_task', agent: 'board', task: {id: 'task', status: {state: 'completed'}}
    })""")
    await expect(pill).to_have_text("正在写下一页", timeout=1000)
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'lecture_writing', writing: false, pages: 3
    })""")
    await expect(pill).to_have_text("正在准备")


@pytest.mark.parametrize(
    ("state", "mode"),
    [
        ("paused", "held"),
        ("waiting", "held"),
        ("listening", "held"),
        ("answering", "held"),
        ("playing", "playing"),
    ],
)
async def test_rejoin_preserves_playback_mode_and_resends_course_and_view(
    lecture_page: Page,
    state: str,
    mode: str,
) -> None:
    page = lecture_page
    await page.get_by_role("button", name="课程与讲义", exact=True).click()
    drawer = page.get_by_role("complementary", name="课程与讲义")
    await drawer.get_by_role("checkbox", name="预加载 几何").check()
    await page.keyboard.press("Escape")
    await page.get_by_role("button", name="开始通话").click()
    await page.wait_for_function("window.finishConnection !== undefined")
    await page.evaluate("finishConnection()")
    await expect(page.get_by_role("button", name="静音")).to_be_visible()
    await page.evaluate(
        """state => {
      callbacks.onServerMessage({type: 'lecture_state', state});
      sent.length = 0;
      return client.cut();
    }""",
        state,
    )
    await expect(page.locator("#error")).to_have_attribute("data-tone", "info")
    await expect(page.locator("#error")).to_contain_text("第 1 / 4 次")
    await page.wait_for_function("connections.length === 2")
    assert await page.evaluate("new URL(connections[1]).searchParams.get('rejoin')") == mode
    assert await page.evaluate("sent") == []
    await page.evaluate("finishConnection()")
    await expect(page.locator("#error")).to_be_hidden()
    assert await page.evaluate("sent") == [
        {"type": "lecture-courses", "data": {"courses": ["geometry"]}},
        {"type": "lecture-view", "data": {"page": None}},
    ]


@pytest.mark.parametrize("action", ["结束通话", "新对话"])
async def test_leaving_the_call_cancels_an_inflight_rejoin(lecture_page: Page, action: str) -> None:
    page = lecture_page
    await page.get_by_role("button", name="开始通话").click()
    await page.wait_for_function("window.finishConnection !== undefined")
    await page.evaluate("finishConnection()")
    await expect(page.get_by_role("button", name="静音")).to_be_visible()
    await page.evaluate("client.cut()")
    await page.wait_for_function("connections.length === 2")
    if action == "新对话":
        await page.get_by_role("button", name="设置", exact=True).click()
    await page.get_by_role("button", name=action, exact=True).click()
    await expect(page.get_by_role("button", name="开始通话")).to_be_enabled()
    await expect(page.locator("#error")).to_be_hidden()
    await page.evaluate("finishConnection()")
    assert await page.evaluate("connections.length") == 2
    assert await page.evaluate("client.state") == "disconnected"


@pytest.mark.parametrize("english", [True, False])
async def test_exhausted_rejoin_offers_a_new_call(fresh_lecture_page: Page, english: bool) -> None:
    page = fresh_lecture_page
    if not english:
        await page.locator("#language-toggle").click()
    await page.clock.install()
    start = page.get_by_role("button", name="Start call" if english else "开始通话")
    await start.click()
    await page.wait_for_function("window.finishConnection !== undefined")
    await page.evaluate("finishConnection()")
    await expect(page.get_by_role("button", name="Mute" if english else "静音")).to_be_visible()
    await page.evaluate("client.cut()")
    for index, delay in enumerate([500, 2_000, 5_000, 10_000], start=2):
        attempt = f"attempt {index - 1} of 4" if english else f"第 {index - 1} / 4 次"
        await expect(page.locator("#error")).to_contain_text(attempt)
        await page.clock.run_for(delay)
        assert await page.evaluate("connections.length") == index
        await page.evaluate("client.cut()")

    toast = page.locator("#error")
    await expect(toast).to_have_attribute("data-tone", "error")
    await expect(toast).to_contain_text(
        "Reconnection failed after 4 attempts" if english else "自动重连 4 次均未成功"
    )
    await expect(start).to_be_enabled()
    await expect(
        page.get_by_role("button", name="Dismiss notification" if english else "关闭提示")
    ).to_be_visible()


async def test_page_arrows_browse_without_steering_narration(lecture_page: Page):
    page = lecture_page
    await page.evaluate("""() => {
      window.client.state = 'ready';
      const cue = {type: 'lecture_cue', agent: 'interax', htmlId: 'deck', pageId: '1', step: 0};
      callbacks.onServerMessage({
        type: 'renderable_html', agent: 'interax', taskId: 'task', artifactId: 'slides',
        data: {
          htmlId: 'deck', htmlVersion: 1,
          pages: ['1', '2', '3'].map(id => ({id, title: '第' + id + '页', html: '<p>课件</p>'}))
        }
      });
      callbacks.onServerMessage({type: 'lecture_state', state: 'playing'});
      callbacks.onServerMessage(cue);
      window.sent.length = 0;
    }""")
    await page.locator("#html-board [data-next]").click()
    await expect(page.locator("#html-board [data-position]")).to_have_text("2 / 3")
    await page.locator("[data-position]").click()
    await expect(page.locator("[data-pages] [data-key='1']")).to_contain_text("（正在讲）")
    await page.keyboard.press("Escape")
    await expect(page.locator("[data-lecture-return]")).to_be_visible()
    assert await page.evaluate("window.sent") == [
        {"type": "lecture-view", "data": {"page": "第2页", "htmlId": "deck", "pageId": "2"}}
    ]

    await page.locator("#html-board [data-previous]").click()
    await expect(page.locator("#html-board [data-position]")).to_have_text("1 / 3")
    assert await page.evaluate("window.sent.at(-1)") == {
        "type": "lecture-view",
        "data": {"page": None},
    }

    await page.locator("#html-board [data-next]").click()
    await page.locator("[data-lecture-return]").click()
    await expect(page.locator("#html-board [data-position]")).to_have_text("1 / 3")
    assert await page.evaluate("window.sent.every(({type}) => type === 'lecture-view')")

    await page.locator("#html-board [data-next]").click()
    await page.locator("[data-lecture-repeat]").click()
    assert await page.evaluate("window.sent.at(-1)") == {
        "type": "lecture-control",
        "data": {"action": "goto", "htmlId": "deck", "pageId": "2"},
    }


async def test_a_deletion_update_removes_the_tab_and_renumbers_remaining_pages(
    lecture_page: Page,
) -> None:
    await lecture_page.evaluate("""() => {
      window.client.state = 'ready';
      window.publishSlides = (version, ids) => callbacks.onServerMessage({
        type: 'renderable_html', agent: 'interax', taskId: 'task' + version, artifactId: 'slides',
        data: {
          htmlId: 'deck', htmlVersion: version,
          pages: ids.map(id => ({id, title: '原第' + id + '页', html: '<p>课件</p>'}))
        }
      });
      window.publishSlides(1, ['1', '2', '3', '4']);
      callbacks.onServerMessage({type: 'lecture_state', state: 'paused'});
      callbacks.onServerMessage({
        type: 'lecture_cue', agent: 'interax', htmlId: 'deck', pageId: '1', step: 0
      });
    }""")
    assert (await lecture_page.evaluate("window.sent[0].data"))["pageId"] == "1"
    await lecture_page.locator("[data-position]").click()
    await lecture_page.locator("[data-pages] [data-key='3']").click()
    await lecture_page.evaluate("window.publishSlides(2, ['1', '3', '4'])")
    await lecture_page.locator("[data-position]").click()
    await expect(lecture_page.locator("[data-pages] [data-key='2']")).to_have_count(0)
    await expect(lecture_page.locator("[data-position]")).to_have_text("2 / 3")
    await expect(lecture_page.locator("[data-canvas] iframe")).to_have_attribute("title", "原第3页")
    await expect(lecture_page.locator("[data-lecture-toggle]")).to_have_text("继续")
    assert await lecture_page.evaluate("window.sent.every(({type}) => type === 'lecture-view')")


async def test_hangup_releases_pending_microphone_permission(lecture_page: Page) -> None:
    page = lecture_page
    await page.evaluate("window.holdPermission = true")
    start = page.get_by_role("button", name="开始通话")
    await start.click()
    await page.wait_for_function("typeof window.grantMic === 'function'")
    await page.get_by_role("button", name="结束通话").click()
    await expect(start).to_be_enabled(timeout=1000)

    await page.evaluate("window.holdPermission = false")
    await start.click()
    await page.wait_for_function("typeof window.finishConnection === 'function'")
    await page.evaluate("finishConnection()")
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    await page.evaluate("grantMic()")
    await page.wait_for_function("clients[0].state === 'disconnected'")
    assert await page.evaluate("clients.map(client => client.hasDevices)") == [False, True]
    assert await page.evaluate("connections.length") == 1
    await expect(mute).to_be_enabled()


async def test_muted_redial_sends_no_audio_after_cancelling_permission(lecture_page: Page) -> None:
    page = lecture_page
    await page.evaluate("""() => {
      window.useRealMedia = true;
      const context = new AudioContext({sampleRate: 16000});
      const tone = context.createOscillator();
      tone.start();
      // Worklet module requests bypass Playwright's page routes.
      const worklet = Object.getPrototypeOf(context.audioWorklet);
      const addModule = worklet.addModule;
      worklet.addModule = async function (url) {
        if (!url.endsWith('/player-worklet.js')) return addModule.call(this, url);
        const script = await (await fetch(url)).blob();
        const blobUrl = URL.createObjectURL(script);
        try { await addModule.call(this, blobUrl); }
        finally { URL.revokeObjectURL(blobUrl); }
      };
      navigator.mediaDevices.getUserMedia = async () => {
        const held = window.holdMic;
        if (held) await new Promise(resolve => { window.grantMic = resolve; });
        await context.resume();
        const destination = context.createMediaStreamDestination();
        tone.connect(destination);
        if (held) window.cancelledTrack = destination.stream.getAudioTracks()[0];
        return destination.stream;
      };
    }""")
    start = page.get_by_role("button", name="开始通话")
    hangup = page.get_by_role("button", name="结束通话")
    mute = page.get_by_role("button", name="静音")
    await start.click()
    await page.wait_for_function("typeof window.finishConnection === 'function'")
    await page.evaluate("finishConnection(); window.finishConnection = undefined")
    await expect(mute).to_be_enabled()
    await page.wait_for_function("client.sentAudioFrames > 0")
    await mute.click()
    await expect(mute).to_have_attribute("aria-pressed", "true")
    await hangup.click()

    await page.evaluate("window.holdMic = true")
    await start.click()
    await page.wait_for_function("typeof window.grantMic === 'function'")
    await hangup.click()
    await expect(start).to_be_enabled()
    await page.evaluate("window.holdMic = false")
    await start.click()
    await page.wait_for_function("typeof window.finishConnection === 'function'")
    await page.wait_for_function("client.micChunks >= 3")
    await page.evaluate("finishConnection()")
    await expect(mute).to_have_attribute("aria-pressed", "true")
    await page.evaluate("grantMic()")
    await page.wait_for_function("window.cancelledTrack?.readyState === 'ended'")
    assert await page.evaluate(
        "[client.media.tracks().local.audio.enabled, client.sentAudioFrames]"
    ) == [False, 0]

    await mute.click()
    await expect(mute).to_have_attribute("aria-pressed", "false")
    assert await page.evaluate("client.media.tracks().local.audio.enabled") is True
    await page.wait_for_function("client.sentAudioFrames > 0")


async def test_assistant_subtitle_survives_late_user_final(lecture_page: Page) -> None:
    page = lecture_page
    await page.get_by_role("button", name="开始通话").click()
    await page.wait_for_function("typeof window.finishConnection === 'function'")
    await page.evaluate("finishConnection()")
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    await page.get_by_role("button", name="对话记录", exact=True).click()
    await page.evaluate("""() => {
      callbacks.onBotStartedSpeaking();
      callbacks.onBotOutput({text: '助手正在解释', segment_id: 0});
      callbacks.onUserInput({text: '迟到的转写', final: true});
    }""")
    await expect(page.locator("#transcript .user")).to_have_text("迟到的转写")
    user_track = page.locator('[data-track="user"]')
    assistant_track = page.locator('[data-track="assistant"]')
    await expect(user_track.locator("[data-subtitle]")).to_have_text("迟到的转写")
    await expect(user_track).to_be_visible()
    await expect(assistant_track).to_have_attribute("data-active", "true")
    await page.evaluate("callbacks.onBotOutput({text: '助手正在解释这个概念。', segment_id: 0})")
    await expect(assistant_track.locator("[data-subtitle]")).to_have_text("助手正在解释这个概念。")

    await page.set_viewport_size({"width": 390, "height": 844})
    await expect(user_track).to_be_hidden()
    await expect(assistant_track).to_be_visible()
    assistant_bounds = await assistant_track.bounding_box()
    dock_bounds = await page.locator("#voice-status").bounding_box()
    assert assistant_bounds is not None and dock_bounds is not None
    assert assistant_bounds["y"] + assistant_bounds["height"] <= dock_bounds["y"]
    await page.evaluate("callbacks.onUserStartedSpeaking()")
    await expect(assistant_track).to_be_visible()
    await page.evaluate("callbacks.onUserInput({text: '请先等一下', final: true})")
    await expect(user_track).to_be_visible()
    await expect(user_track.locator("[data-subtitle]")).to_have_text("请先等一下")
    await expect(assistant_track).to_be_hidden()


async def test_long_collection_title_keeps_topbar_controls_clickable(lecture_page: Page) -> None:
    page = lecture_page
    await page.set_viewport_size({"width": 390, "height": 844})
    title = "基础代数：变量、表达式和一元一次方程的综合练习与课后复习"
    await page.evaluate(
        """title => callbacks.onServerMessage({
      type: 'renderable_html', agent: 'board', taskId: 'task', artifactId: 'slides',
      data: {htmlId: 'deck', title, htmlVersion: 1,
             pages: [{id: 'p1', title, html: '<p>第一页</p>'}]},
    })""",
        title,
    )
    title_text = page.locator("[data-title]")
    await expect(title_text).to_have_text(title)
    await expect(page.locator("#language-toggle")).to_be_disabled()
    assert await title_text.evaluate("el => el.clientWidth > 0 && el.scrollWidth > el.clientWidth")
    for name in ["对话记录", "课程与讲义", "设置"]:
        button = page.get_by_role("button", name=name, exact=True)
        await button.click(timeout=1000)
        await expect(button).to_have_attribute("aria-expanded", "true")
        await page.keyboard.press("Escape")


async def test_new_conversation_unlocks_language_without_redial(fresh_lecture_page: Page):
    page = fresh_lecture_page
    toggle = page.locator("#language-toggle")
    await expect(toggle).to_be_enabled()
    await page.locator("#connect").click()
    await page.wait_for_function("window.finishConnection !== undefined")
    await expect(toggle).to_be_disabled()
    await page.evaluate("finishConnection()")
    assert await page.evaluate("new URL(connections[0]).searchParams.getAll('language')") == ["en"]
    hint = "Start a new conversation to switch language"
    await expect(toggle).to_have_attribute("title", hint)
    await expect(toggle).to_have_attribute("aria-label", hint)
    await page.evaluate("document.dispatchEvent(new CustomEvent('interax-language-change'))")
    assert not await page.evaluate("sent.some(message => message.type === 'conversation-language')")
    await page.locator("[data-settings-toggle]").click()
    await page.locator("#new-conversation").click()
    await expect(toggle).to_be_enabled()
    assert await page.evaluate("connections.length") == 1
    await toggle.click()
    await expect(page.locator("html")).to_have_attribute("lang", "zh-CN")
    await expect(page.locator("#connect")).to_have_attribute("aria-label", "开始通话")


async def test_english_board_controls_progress_and_preview(fresh_lecture_page: Page) -> None:
    page = fresh_lecture_page
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'turn-schemes',
      eot: {scheme: 'model', requested: 'model', fallback: false},
      barge_in: {scheme: 'lexicon', requested: 'lexicon', fallback: false}
    })""")
    await expect(page.locator("#turn-schemes")).to_contain_text(
        "End of turn Realtime model · Interruption Lexicon"
    )
    await page.locator(".lecture-courses-toggle").click()
    await expect(page.locator(".course-hint")).to_contain_text("Select courses")
    await page.get_by_role("checkbox", name="Preload Geometry").check()
    await expect(page.locator(".lecture-courses-toggle")).to_contain_text("1 selected")
    await page.locator("[data-resources-close]").click()
    await page.evaluate("""() => {
      window.client.state = 'ready';
      callbacks.onServerMessage({type:'renderable_html',agent:'interax',taskId:'t',artifactId:'slides',
        data:{htmlId:'deck',htmlVersion:1,pages:[
          {id:'1',title:'暂停',html:'<p>继续</p>'},{id:'2',title:'Two',html:'<p>Page two</p>'}
        ]}});
      callbacks.onServerMessage({type:'lecture_state',state:'playing'});
      callbacks.onServerMessage({type:'lecture_cue',agent:'interax',htmlId:'deck',pageId:'1',step:0});
      callbacks.onServerMessage({type:'lecture_writing',writing:true,pages:2});
    }""")
    await expect(page.locator(".shell-stage")).to_have_accessible_name("Content stage")
    await expect(page.locator("#html-board")).to_have_accessible_name("Content display")
    await expect(page.locator("[data-lecture-toggle]")).to_have_accessible_name("Pause")
    await expect(page.locator("[data-lecture-repeat]")).to_have_accessible_name("Repeat page")
    await expect(page.locator("[data-next]")).to_have_accessible_name("Next page")
    await expect(page.locator("[data-position]")).to_have_accessible_name(
        "Page 1 of 2, open page list"
    )
    await page.locator("[data-position]").click()
    await expect(page.locator("[data-pages] .html-nav-label").first).to_have_text("暂停")
    await expect(page.locator("[data-canvas] iframe")).to_have_attribute("title", "暂停")
    await page.locator("[data-position]").click()
    await expect(page.locator("[data-pill-label]")).to_have_text("Writing the next page")
    await page.locator(".shell-status-pill").click()
    await expect(page.locator("[data-pill-detail]")).to_have_text(
        "2 pages ready. More are being prepared"
    )
    await page.evaluate("""() => {
      callbacks.onServerMessage({type:'lecture_state',state:'paused'});
      callbacks.onServerMessage({type:'lecture_writing',writing:false,pages:2});
      callbacks.onServerMessage({type:'voice_intent',preparation:{state:'completed'},
        summary:'Task completed for the solar system'});
    }""")
    await expect(page.locator("[data-lecture-toggle]")).to_have_accessible_name("Resume")
    await expect(page.locator("[data-pill-label]")).to_have_text("Materials ready")
    await page.locator(".shell-status-pill").click()
    await expect(page.locator("[data-pill-detail]")).to_have_text(
        "Task completed for the solar system"
    )
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'voice_intent', preparation: {state: 'completed'}, summary: '继续'
    })""")
    await expect(page.locator("[data-pill-detail]")).to_have_text("继续")


@pytest.mark.parametrize(("language", "label"), [("en", "Enable sound"), ("zh", "开启声音")])
async def test_muted_video_fallback_uses_artifact_language(
    fresh_lecture_page: Page, language: str, label: str
) -> None:
    page = fresh_lecture_page
    source = component_document(f'<div lang="{language}"><video></video></div>')
    await page.set_content(
        """<script>
      HTMLMediaElement.prototype.play = function() {
        return this.muted ? Promise.resolve() : Promise.reject(new Error("Autoplay blocked"));
      };
    </script>"""
        + source
    )
    await page.locator("video").dispatch_event("loadeddata")
    await expect(page.get_by_role("button", name=label)).to_be_visible()


async def test_board_recovers_after_cache_eviction_and_missing_html(lecture_page: Page) -> None:
    await check_board_recovery(lecture_page)


async def test_submission_cards_reconcile_late_receipts(lecture_page: Page) -> None:
    await check_submission_cards(lecture_page, "lecture_board")


@pytest.mark.parametrize("fault", ["disconnected", "storage"])
async def test_unconfirmed_submission_from_a2a(
    lecture_page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    await check_unconfirmed_submission(lecture_page, tmp_path, monkeypatch, fault, "lecture_board")
