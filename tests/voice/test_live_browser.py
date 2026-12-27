"""Exercise the real demo callbacks with a mocked RTVI client and a CPU browser."""

import re
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from playwright.async_api import Error, Page, async_playwright, expect

from tests.voice.delivery_helpers import (
    check_board_recovery,
    check_submission_cards,
    check_unconfirmed_submission,
)

WEB = Path(__file__).resolve().parents[2] / "src/interax_voice/web"


@pytest.fixture
async def voice_page(tmp_path: Path) -> AsyncIterator[Page]:
    if not (WEB / "node_modules/esbuild").exists():
        pytest.skip("Install the voice web workspace dependencies")
    bundle = tmp_path / "main.js"
    player = tmp_path / "player-worklet.js"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            r"""
import { build } from 'esbuild';
await build({entryPoints: ['src/player-worklet.ts'], bundle: true, outfile: process.argv[2]});
await build({
  entryPoints: ['src/main.ts'], bundle: true, format: 'esm', outfile: process.argv[1],
  plugins: [{ name: 'mock-rtvi', setup(build) {
    build.onResolve({filter: /^@pipecat-ai\//}, args => ({path: args.path, namespace: 'mock'}));
    build.onLoad({filter: /.*/, namespace: 'mock'}, () => ({contents: `
      window.clients = [];
      window.urls = [];
      export class PipecatClient {
        state = 'disconnected';
        listeners = new Map();
        sendLog = [];
        urls = window.urls;
        hasDevices = false;
        micChunks = 0;
        sentAudioFrames = 0;
        constructor(options) {
          this.callbacks = window.callbacks = options.callbacks;
          this.media = options.transport.mediaManager;
          this.micEnabled = options.enableMic ?? true;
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
        on(event, listener) {
          const listeners = this.listeners.get(event) ?? [];
          listeners.push(listener);
          this.listeners.set(event, listeners);
        }
        setState(state) {
          this.state = state;
          this.callbacks.onTransportStateChanged(state);
          for (const listener of this.listeners.get('transport') ?? []) listener(state);
        }
        async initDevices() {
          this.setState('initializing');
          if (window.useRealMedia) await this.media.initialize();
          if (window.holdPermission) await new Promise(resolve => { window.grantMic = resolve; });
          this.hasDevices = true;
          this.setState('initialized');
        }
        async connect({wsUrl}) {
          this.urls.push(wsUrl);
          if (window.useRealMedia) await this.media.connect();
          if (window.holdReady) await new Promise(resolve => { window.finishReady = resolve; });
          this.setState('ready');
        }
        async disconnect() {
          this.setState('disconnecting');
          if (window.useRealMedia) await this.media.disconnect();
          this.setState('disconnected');
          this.hasDevices = false;
          this.callbacks.onDisconnected?.();
        }
        enableMic(enabled) {
          this.micEnabled = enabled;
          this.media.enableMic(enabled);
        }
        sendClientMessage(type, data) { this.sendLog.push([type, data]); }
        fail() {
          this.callbacks.onError({data: {error: 'websocket connection closed', fatal: true}});
          void this.disconnect();
        }
      }
      export class WebSocketTransport {
        constructor({mediaManager}) { this.mediaManager = mediaManager; }
      }
      export const RTVIEvent = {
        TransportStateChanged: 'transport', ServerMessage: 'server', UserStartedSpeaking: 'speech',
      };
    `}));
  }}],
});
""",
            str(bundle),
            str(player),
        ],
        cwd=WEB,
        check=True,
        capture_output=True,
        text=True,
    )
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(args=["--disable-gpu"])
        except Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Install Playwright Chromium to run the demo regression")
            raise
        try:
            page = await browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.route(
                "https://demo.test/?*",
                lambda route: route.fulfill(
                    content_type="text/html", body=(WEB / "index.html").read_text()
                ),
            )
            await page.route(
                "https://demo.test/main.js",
                lambda route: route.fulfill(
                    content_type="text/javascript", body=bundle.read_text()
                ),
            )
            await page.route(
                "https://demo.test/style.css",
                lambda route: route.fulfill(
                    content_type="text/css", body=(WEB / "style.css").read_text()
                ),
            )
            await page.route(
                "https://demo.test/player-worklet.js",
                lambda route: route.fulfill(content_type="text/javascript", path=player),
            )
            await page.route(
                "https://demo.test/conversations/saved",
                lambda route: route.fulfill(
                    json={"id": "saved", "turns": [{"role": "user", "text": "保存的消息"}]}
                ),
            )
            await page.route(
                "https://demo.test/conversations*",
                lambda route: route.fulfill(
                    json={"id": "current"}
                    if route.request.method == "POST"
                    else {
                        "conversations": [
                            {
                                "id": "saved",
                                "title": "保存的对话",
                                "updated_at": "2020-12-14T00:00:00Z",
                            }
                        ]
                    }
                ),
            )
            await page.route(
                "https://demo.test/turn-schemes",
                lambda route: route.fulfill(json={"record": "on", "memory_audio": "off"}),
            )
            await page.route(
                "https://demo.test/memory", lambda route: route.fulfill(json={"status": "disabled"})
            )
            yield page
            assert errors == []
        finally:
            await browser.close()


async def open_voice(page: Page, query: str = "", *, fresh: bool = False) -> None:
    if not fresh:
        await page.add_init_script(
            "if (window === top) localStorage.setItem('interax-ui-language-v2', 'zh')"
        )
    await page.goto(f"https://demo.test/?{query}")
    await page.wait_for_function("window.callbacks !== undefined")


async def test_url_overrides_reach_the_connection(voice_page: Page) -> None:
    page = voice_page
    await open_voice(
        page,
        "debug=latency&vad_stop_secs=0.15&memory_audio=both"
        "&record=off&eot=invalid&barge_in=voxturn&vad_start_secs=invalid",
    )
    await expect(page.get_by_role("region", name="会话时间轴和单轮详情")).to_be_visible()
    await page.get_by_role("button", name="判停与打断").click()
    stop_time = page.get_by_role("spinbutton", name="VAD 静音时长 (s)")
    await expect(stop_time).to_have_value("0.15")
    await expect(stop_time).to_be_disabled()
    await page.get_by_role("button", name="恢复默认").click()
    await expect(stop_time).to_have_value("0.15")
    await expect(page.get_by_role("combobox", name="语音记忆")).to_have_value("both")
    await expect(page.get_by_role("combobox", name="语音记忆")).to_be_disabled()
    await expect(page.get_by_role("checkbox", name="录制")).not_to_be_checked()

    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    sent_url = await page.evaluate("client.urls[0]")
    assert "vad_stop_secs=0.15" in sent_url
    assert "memory_audio=both" in sent_url
    assert "record=off" in sent_url
    assert "barge_in=voxturn" in sent_url
    assert "eot=" not in sent_url
    assert "vad_start_secs=" not in sent_url


async def test_trace_subscription_follows_debug_visibility(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page, "debug=latency")
    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    assert await page.evaluate("client.sendLog") == [["trace", {"on": True}]]
    await page.get_by_role("button", name="关闭设置").click()
    assert await page.evaluate("client.sendLog.at(-1)") == ["trace", {"on": False}]


@pytest.mark.parametrize("voice_only", [True, False], ids=["voice-only", "canvas"])
async def test_drawer_and_board_modes(voice_page: Page, voice_only: bool) -> None:
    page = voice_page
    await open_voice(page, "board=off" if voice_only else "")
    drawer = page.get_by_role("region", name="对话记录")
    if not voice_only:
        await expect(drawer).to_be_hidden()
        await page.get_by_role("button", name="对话记录", exact=True).click()
        pin = page.get_by_role("button", name="固定对话记录")
        await pin.click()
        await expect(page.get_by_role("button", name="取消固定")).to_be_visible()
        await page.get_by_role("button", name="取消固定").click()
    await expect(drawer).to_be_visible()
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'renderable_html', agent: 'helper', taskId: 'task', artifactId: 'diagram',
      data: {
        htmlId: 'diagram', htmlVersion: 1,
        pages: [{id: 'one', title: '示意图', html: '<p>示例</p>'}],
      },
    })""")
    board = page.get_by_role("region", name="页面展示区")
    if voice_only:
        await expect(board).to_be_hidden()
    else:
        await page.get_by_role("button", name="关闭对话记录").click()
        await expect(board.locator("iframe")).to_have_count(1)


async def test_board_fragment_links_stay_in_the_rendered_document(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.route("https://files.test/**", lambda route: route.fulfill(status=404))
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'renderable_html', agent: 'helper', taskId: 'task', artifactId: 'website',
      data: {
        htmlId: 'website', htmlVersion: 1,
        pages: [{id: 'one', title: 'Menu', baseUri: 'https://files.test/site/index.html',
          html: `<a id="top" href="#details">Details</a>
                 <img alt="Map" width="100" height="40" usemap="#menu"
                      src="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>">
                 <map name="menu"><area shape="default" href="#details" alt="Details"></map>
                 <div style="height:200vh"></div>
                 <a id="details" href="#top">Back to top</a>
                 <a href="guide.html">Guide</a>`}],
      },
    })""")
    frame = page.frame_locator("#html-board iframe")
    top = frame.locator("#top")
    details = frame.locator("#details")
    await expect(details).not_to_be_in_viewport()
    await top.click()
    await expect(details).to_be_in_viewport()
    await details.click()
    await expect(top).to_be_in_viewport()
    await frame.get_by_role("img", name="Map").click()
    await expect(details).to_be_in_viewport()
    assert await frame.get_by_text("Guide").evaluate("a => a.href") == (
        "https://files.test/site/guide.html"
    )


async def test_mute_toggles_microphone(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.get_by_role("button", name="开始通话").click()
    mute = page.get_by_role("button", name="静音")
    await mute.click()
    await expect(mute).to_have_attribute("aria-pressed", "true")
    assert await page.evaluate("client.micEnabled") is False
    await mute.click()
    assert await page.evaluate("client.micEnabled") is True


@pytest.mark.parametrize("is_live", [True, False], ids=["gpt-live", "deepseek"])
async def test_model_text_display_respects_provider_and_survives_late_asr(
    voice_page: Page, is_live: bool
) -> None:
    page = voice_page
    await open_voice(page, "board=off")
    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    if is_live:
        await page.evaluate("callbacks.onServerMessage({type: 'live_output_stream'})")
    await page.evaluate("""() => {
      callbacks.onBotLlmStarted();
      callbacks.onBotLlmText({text: '我来制作'});
    }""")
    assert await page.locator("#transcript .bot").all_text_contents() == (
        ["我来制作"] if is_live else []
    )
    await page.evaluate("""() => {
      callbacks.onUserInput({text: '请画一张示意图', final: true});
      callbacks.onBotLlmText({text: '一张示意图。'});
      callbacks.onBotOutput({text: '我来制作一张示意图。', segment_id: 0});
    }""")
    assert await page.locator("#transcript .bot").all_text_contents() == ["我来制作一张示意图。"]
    assert await page.locator("#transcript .user").all_text_contents() == ["请画一张示意图"]
    await expect(page.get_by_text("助手：", exact=True)).to_be_visible()
    assistant_caption = page.locator('[data-track="assistant"] [data-subtitle]')
    await expect(assistant_caption).to_have_text("我来制作一张示意图。")
    await page.evaluate("callbacks.onUserStartedSpeaking()")
    await expect(page.locator('[data-track="user"]')).to_have_attribute("data-active", "true")
    await page.evaluate(
        "callbacks.onBotOutput({text: '我来制作一张示意图并加上标注。', segment_id: 0})"
    )
    await expect(page.locator('[data-track="user"]')).to_have_attribute("data-active", "true")
    await expect(page.locator("#transcript .bot").first).to_have_text(
        "我来制作一张示意图并加上标注。"
    )
    if is_live:
        await page.evaluate("""() => {
          callbacks.onBotLlmText({text: '请问你需要几页？'});
          callbacks.onUserInput({text: '一张，给我作参考', final: true});
        }""")
        assert await page.locator("#transcript .bot").all_text_contents() == [
            "我来制作一张示意图并加上标注。",
            "请问你需要几页？",
        ]
        assert (await page.locator("#transcript li").all_text_contents())[-2:] == [
            "一张，给我作参考",
            "请问你需要几页？",
        ]


async def test_active_delegation_takes_priority_over_intent(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("""() => {
      callbacks.onServerMessage({type: 'voice_intent', summary: '准备示意图'});
      callbacks.onLLMFunctionCallInProgress({
        function_name: 'send_message', tool_call_id: '1', arguments: {message: '收集资料'}
      });
    }""")
    await expect(page.get_by_role("button", name="后台任务 · 已提交")).to_be_visible()
    await page.evaluate("""() => {
      callbacks.onServerMessage({type: 'a2a_submission', toolCallId: '1', result: {
        status: 'accepted', agent: 'helper', task_id: 'task', task_state: 'working'
      }});
      callbacks.onServerMessage({
        type: 'a2a_task', agent: 'helper', task: {
          id: 'task', status: {state: 'TASK_STATE_COMPLETED'}
        }
      });
    }""")
    await expect(page.get_by_role("button", name="整理意图")).to_be_visible()


async def test_switching_history_keeps_the_call_connected(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.get_by_role("button", name="开始通话").click()
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    await page.evaluate("""() => {
      callbacks.onUserInput({text: '旧字幕', final: true});
      callbacks.onBotOutput({text: '旧回复', segment_id: 0});
      callbacks.onServerMessage({
        type: 'renderable_html', agent: 'helper', taskId: 'task', artifactId: 'diagram',
        data: {
          htmlId: 'diagram', htmlVersion: 1,
          pages: [{id: 'one', title: '示意图', html: '<p>示例</p>'}],
        },
      });
    }""")
    await expect(page.locator("#html-board iframe")).to_be_visible()
    await page.get_by_role("button", name="对话记录", exact=True).click()
    await expect(page.get_by_text("旧字幕", exact=True).first).to_be_visible()
    await expect(page.locator('[data-track="assistant"] [data-subtitle]')).to_have_text("旧回复")
    await page.get_by_role("button", name="历史对话").click()
    await page.get_by_role("button", name=re.compile("^保存的对话")).click()
    await expect(page.get_by_text("保存的消息", exact=True)).to_be_visible()
    await expect(page.locator("#voice-status").get_by_text("旧字幕", exact=True)).to_have_count(0)
    await expect(page.locator("#voice-status").get_by_text("旧回复", exact=True)).to_have_count(0)
    await expect(page.locator("#html-board")).to_be_hidden()
    await expect(mute).to_be_enabled()


async def test_rejoin_preserves_the_conversation_and_limits_retries(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page, "board=off")
    await page.get_by_role("button", name="历史对话").click()
    await page.get_by_role("button", name=re.compile("^保存的对话")).click()
    await expect(page.get_by_text("保存的消息", exact=True)).to_be_visible()
    await page.get_by_role("button", name="开始通话").click()
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    await page.evaluate("client.fail()")
    await expect(mute).to_be_enabled()
    assert "conversation=saved" in await page.evaluate("client.urls.at(-1)")
    await page.evaluate("client.fail()")
    await expect(page.get_by_role("button", name="开始通话")).to_be_enabled()
    await expect(page.get_by_text("错误：websocket connection closed")).to_be_visible()
    assert await page.evaluate("client.urls.length") == 2


async def test_hangup_releases_pending_microphone_permission(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("window.holdPermission = true")
    start = page.get_by_role("button", name="开始通话")
    await start.click()
    await page.wait_for_function("typeof window.grantMic === 'function'")
    await page.get_by_role("button", name="结束通话").click()
    await expect(start).to_be_enabled(timeout=1000)

    await page.evaluate("window.holdPermission = false")
    await start.click()
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    await page.evaluate("grantMic()")
    await page.wait_for_function("clients[0].state === 'disconnected'", timeout=1000)
    assert await page.evaluate("clients.map(client => client.hasDevices)") == [False, True]
    assert await page.evaluate("urls.length") == 1
    await expect(mute).to_be_enabled()


async def test_muted_redial_sends_no_audio_after_cancelling_permission(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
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
    await page.evaluate("window.holdMic = false; window.holdReady = true")
    await start.click()
    await page.wait_for_function("typeof window.finishReady === 'function'")
    await page.wait_for_function("client.micChunks >= 3")
    await page.evaluate("finishReady()")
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


async def test_hangup_ignores_late_connection_ready(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("window.holdReady = true")
    start = page.get_by_role("button", name="开始通话")
    await start.click()
    await page.wait_for_function("typeof window.finishReady === 'function'")
    await page.get_by_role("button", name="结束通话").click()
    await expect(start).to_be_enabled()
    await page.evaluate("window.holdReady = false")
    await start.click()
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    await page.evaluate("finishReady()")
    await page.wait_for_function("clients[0].state === 'disconnected'", timeout=1000)
    assert await page.evaluate("clients.map(client => client.hasDevices)") == [False, True]
    await expect(mute).to_be_enabled()


async def test_assistant_subtitle_survives_late_user_final(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page, "board=off")
    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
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
    await expect(assistant_track.locator("[data-subtitle]")).to_have_text("助手正在解释")
    await expect(assistant_track).to_have_attribute("data-active", "true")
    await page.evaluate("callbacks.onBotOutput({text: '助手正在解释这个概念。', segment_id: 0})")
    await expect(page.locator("#transcript .bot")).to_have_text("助手正在解释这个概念。")
    await expect(assistant_track.locator("[data-subtitle]")).to_have_text("助手正在解释这个概念。")
    await page.evaluate("""() => {
      callbacks.onUserStartedSpeaking();
      callbacks.onUserInput({text: '请先等一下', final: true});
    }""")
    await expect(user_track.locator("[data-subtitle]")).to_have_text("请先等一下")
    await expect(user_track).to_have_attribute("data-active", "true")
    await expect(assistant_track.locator("[data-subtitle]")).to_have_text("助手正在解释这个概念。")


async def test_long_subtitles_stay_single_line_and_scroll_horizontally_to_tail(
    voice_page: Page,
) -> None:
    page = voice_page
    await page.emulate_media(reduced_motion="reduce")
    await open_voice(page)
    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    text = "这是一段需要平滑单行横向滚动的语音字幕。" * 12
    await page.evaluate("text => callbacks.onUserInput({text, final: true})", text)
    caption = page.locator('[data-track="user"] [data-subtitle]')
    await expect(caption).to_have_text(text)
    await expect(caption).to_have_attribute("data-overflow", "true")
    await expect(caption).to_have_attribute("data-scrolled", "true")
    for width in [1280, 390]:
        await page.set_viewport_size({"width": width, "height": 844})
        await page.wait_for_function("""() => {
          const el = document.querySelector('[data-track="user"] [data-subtitle]');
          return el.scrollWidth > el.clientWidth
            && Math.abs(el.scrollWidth - el.clientWidth - el.scrollLeft) < 2;
        }""")
        assert await caption.evaluate("""el => {
          const style = getComputedStyle(el);
          const parentStyle = getComputedStyle(el.parentElement);
          return style.whiteSpace === "nowrap" && parentStyle.alignItems === "center";
        }""")
    await page.set_viewport_size({"width": 1280, "height": 844})
    await page.evaluate("""() => {
      callbacks.onBotStartedSpeaking();
      callbacks.onBotOutput({text: '助手正在流式播报这一段完整回复。', segment_id: 0});
    }""")
    await expect(page.locator("#state")).to_be_visible()
    await expect(page.locator("#state")).to_have_text("说话中")
    await expect(page.locator('[data-track="assistant"] [data-subtitle]')).to_have_text(
        "助手正在流式播报这一段完整回复。"
    )


async def test_intent_without_summary_opens_conversation(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'voice_intent', preparation: {state: 'working'}
    })""")
    await page.get_by_role("button", name="正在准备").click(timeout=1000)
    await expect(page.get_by_role("region", name="对话记录")).to_be_visible()


async def test_restoring_saved_delegation_cards_batches_status_refresh(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page, "board=off")
    await page.route(
        "https://demo.test/conversations/saved",
        lambda route: route.fulfill(
            json={
                "id": "saved",
                "turns": [{"role": "delegation", "text": f"委托 {index}"} for index in range(100)],
            }
        ),
    )
    await page.evaluate("""() => {
      const reverse = Array.prototype.reverse;
      window.reversedItems = 0;
      Array.prototype.reverse = function () {
        window.reversedItems += this.length;
        return reverse.call(this);
      };
    }""")
    await page.get_by_role("button", name="历史对话").click()
    await page.get_by_role("button", name=re.compile("^保存的对话")).click()
    await expect(page.locator("#transcript .delegation-card")).to_have_count(100)
    await expect(page.get_by_role("button", name=re.compile("^后台任务 ·"))).to_be_hidden()
    assert await page.evaluate("window.reversedItems") <= 100


async def test_preview_keeps_pinned_drawer_when_settings_close(
    voice_page: Page, tmp_path: Path
) -> None:
    page = voice_page
    bundle = tmp_path / "preview.js"
    subprocess.run(
        [WEB / "node_modules/.bin/esbuild", "src/preview.ts", "--bundle", f"--outfile={bundle}"],
        cwd=WEB,
        check=True,
        capture_output=True,
    )
    await page.route(
        "https://demo.test/dist/preview.js",
        lambda route: route.fulfill(content_type="text/javascript", path=bundle),
    )
    await page.route(
        "https://demo.test/preview.html?state=pinned",
        lambda route: route.fulfill(content_type="text/html", path=WEB / "preview.html"),
    )
    await page.goto("https://demo.test/preview.html?state=pinned")
    drawer = page.get_by_role("region", name="对话记录")
    await expect(drawer).to_be_visible()
    await page.get_by_role("button", name="设置", exact=True).click()
    await expect(page.get_by_role("button", name="关闭设置")).to_be_visible()
    await page.keyboard.press("Escape")
    await expect(page.get_by_role("button", name="关闭设置")).to_be_hidden()
    await expect(drawer).to_be_visible(timeout=1000)
    await expect(page.get_by_role("button", name="取消固定")).to_be_visible()


async def test_microphone_track_is_stopped_when_permission_arrives_after_hangup(
    voice_page: Page,
) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("""() => {
      window.useRealMedia = true;
      window.trackStopped = false;
      navigator.mediaDevices.getUserMedia = () => new Promise(resolve => {
        window.grantMic = () => resolve({
          getTracks: () => [{stop: () => { window.trackStopped = true; }}],
        });
      });
    }""")
    start = page.get_by_role("button", name="开始通话")
    await start.click()
    await page.wait_for_function("typeof window.grantMic === 'function'")
    await page.get_by_role("button", name="结束通话").click()
    await expect(start).to_be_enabled(timeout=1000)

    await page.evaluate("grantMic()")
    await page.wait_for_function("window.trackStopped", timeout=1000)
    assert await page.evaluate("urls.length") == 0


async def test_language_locks_during_connection_and_until_new_conversation(voice_page: Page):
    page = voice_page
    await open_voice(page, fresh=True)
    toggle = page.locator("#language-toggle")
    await expect(toggle).to_be_enabled()
    await expect(page.locator("html")).to_have_attribute("lang", "en")
    await toggle.click()
    assert await page.evaluate("localStorage.getItem('interax-ui-language-v2')") == "zh"
    await page.reload()
    await expect(page.locator("html")).to_have_attribute("lang", "zh-CN")
    await page.evaluate("window.holdPermission = true")
    await page.locator("#connect").click()
    await page.wait_for_function("window.grantMic !== undefined")
    await expect(toggle).to_be_disabled()
    await expect(toggle).to_have_attribute("title", "开启新对话可切换语言")
    await page.evaluate("grantMic()")
    await page.wait_for_function("client.state === 'ready'")
    assert await page.evaluate("new URL(urls[0]).searchParams.getAll('language')") == ["zh"]
    await page.evaluate("""() => {
        document.dispatchEvent(new CustomEvent('interax-language-change'));
        callbacks.onUserInput({text: 'Hello', final: true});
    }""")
    assert not await page.evaluate(
        "client.sendLog.some(([type]) => type === 'conversation-language')"
    )
    await page.locator("#hangup").click()
    await page.wait_for_function("client.state === 'disconnected'")
    await expect(toggle).to_be_disabled()
    await page.locator("[data-settings-toggle]").click()
    await page.locator("#new-conversation").click()
    await expect(toggle).to_be_enabled()
    await toggle.click()
    await expect(page.locator("html")).to_have_attribute("lang", "en")
    await page.locator("[data-drawer-toggle]").click()
    await page.locator("#history-toggle").click()
    await page.get_by_text("保存的对话").click()
    await expect(toggle).to_be_disabled()
    await expect(toggle).to_have_attribute(
        "aria-label", "Start a new conversation to switch language"
    )


async def test_board_recovers_after_cache_eviction_and_missing_html(voice_page: Page) -> None:
    await open_voice(voice_page)
    await check_board_recovery(voice_page)


async def test_submission_cards_reconcile_late_receipts(voice_page: Page) -> None:
    await open_voice(voice_page)
    await check_submission_cards(voice_page, "send_message")


@pytest.mark.parametrize("fault", ["disconnected", "storage"])
async def test_unconfirmed_submission_from_a2a(
    voice_page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    await open_voice(voice_page)
    await check_unconfirmed_submission(voice_page, tmp_path, monkeypatch, fault, "send_message")


async def test_fragment_links_stay_in_rendered_page(voice_page: Page) -> None:
    page = voice_page
    await open_voice(page)
    await page.evaluate("""() => callbacks.onServerMessage({
      type: 'renderable_html', agent: 'helper', taskId: 'task', artifactId: 'site',
      data: {
        htmlId: 'site', htmlVersion: 1,
        pages: [{
          id: 'one', title: 'Site', baseUri: 'https://assets.example.test/sites/demo/',
          html: '<a href="#bottom">Back to bottom</a><div style="height:1800px"></div>' +
            '<h2 id="bottom">Bottom of the page</h2>',
        }],
      },
    })""")

    board = page.get_by_role("region", name="页面展示区")
    await expect(board.locator("iframe")).to_have_count(1)
    rendered_page = page.frames[-1]
    await expect(rendered_page.get_by_role("heading", name="Bottom of the page")).to_be_visible()
    link = rendered_page.get_by_role("link", name="Back to bottom")
    assert await link.evaluate("element => element.href") == (
        "https://assets.example.test/sites/demo/#bottom"
    )
    before_url = rendered_page.url
    before_scroll = await rendered_page.evaluate("window.scrollY")
    await link.click()
    await expect(rendered_page.get_by_role("heading", name="Bottom of the page")).to_be_visible()
    assert rendered_page.url == before_url
    assert await rendered_page.evaluate("window.scrollY") > before_scroll
    assert await rendered_page.locator("body").inner_text() == "Back to bottom\nBottom of the page"


async def test_voice_only_hides_drawer_toggles_and_mute_updates_user_hint(
    voice_page: Page,
) -> None:
    page = voice_page
    await open_voice(page, "board=off")
    await expect(page.locator("[data-drawer-toggle]")).to_be_hidden()
    await expect(page.locator("[data-dock-drawer]")).to_be_hidden()

    await page.get_by_role("button", name="开始通话").click()
    mute = page.get_by_role("button", name="静音")
    await expect(mute).to_be_enabled()
    hint = page.locator(".shell-subtitle-hint")
    await expect(hint).to_have_text("直接开口说话…")
    await mute.click()
    await expect(hint).to_have_text("麦克风已静音")
    await mute.click()
    await expect(hint).to_have_text("直接开口说话…")


async def test_closed_history_drawer_does_not_refresh_on_transport_changes(
    voice_page: Page,
) -> None:
    page = voice_page
    history_gets = 0

    def track_history(route):
        nonlocal history_gets
        if route.request.method == "GET":
            history_gets += 1
        return route.fallback()

    await page.route("https://demo.test/conversations", track_history)
    await open_voice(page)
    await page.get_by_role("button", name="对话记录", exact=True).click()
    await page.get_by_role("button", name="历史对话").click()
    await expect(page.locator("#history-list > li")).to_have_count(1)
    assert history_gets == 1

    await page.get_by_role("button", name="关闭对话记录").click()
    await page.get_by_role("button", name="开始通话").click()
    await expect(page.get_by_role("button", name="静音")).to_be_enabled()
    await page.get_by_role("button", name="结束通话").click()
    await expect(page.get_by_role("button", name="开始通话")).to_be_enabled()
    assert history_gets == 1


async def test_mobile_topbar_centers_title_and_hides_drawer_label(
    voice_page: Page,
) -> None:
    page = voice_page
    await page.set_viewport_size({"width": 390, "height": 844})
    await open_voice(page)
    metrics = await page.evaluate("""() => {
        const title = document.querySelector('[data-app-title]').getBoundingClientRect();
        const label = document.querySelector('[data-drawer-toggle] span');
        return {
            titleCenter: title.left + title.width / 2,
            labelDisplay: getComputedStyle(label).display,
        };
    }""")
    assert metrics["labelDisplay"] == "none"
    assert abs(metrics["titleCenter"] - 195) <= 2
