"""Browser regression for lecture controls. Requires npm dependencies and Playwright."""

import subprocess
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

web = Path(__file__).resolve().parents[1]
bundle = subprocess.run(
    [str(web / "node_modules/.bin/esbuild"), "--bundle", "--format=iife", "--loader=ts"],
    cwd=web,
    input="""
import { mountVoiceShell } from '../../../../../src/interax_voice/web/src/shell/shell-view.ts';
import { mountLectureBoard } from './src/lecture-board.ts';
import { mountLanguage } from '../../../../../src/interax_voice/web/src/language.ts';
import { lectureLanguage } from './src/language.ts';
const shell = mountVoiceShell(document.querySelector('#app'));
window.controls = [];
window.board = mountLectureBoard(shell, {
  onControl: (action, page) => window.controls.push({ action, page }),
});
const selected = document.createElement('button');
selected.id = 'selected-materials';
selected.textContent = '已选 1';
selected.setAttribute('aria-description', '已选 1');
document.querySelector('.shell-topbar').append(selected);
mountLanguage(() => false, lectureLanguage);
window.board.receive({
  agent: 'slides', taskId: 'task', artifactId: 'presentation',
  data: { htmlId: 'deck', htmlVersion: 1, pages: [
    { id: 'one', title: '中文课程标题', html: '<h1>中文课程内容</h1>' },
    { id: 'two', title: '第二页', html: '<h1>第二页内容</h1>' },
  ] },
});
window.board.cue({ agent: 'slides', htmlId: 'deck', pageId: 'one', step: 0 });
window.board.lecture('playing');
""",
    text=True,
    capture_output=True,
    check=True,
).stdout

styles = subprocess.run(
    [str(web / "node_modules/.bin/esbuild"), "style.css", "--bundle"],
    cwd=web,
    text=True,
    capture_output=True,
    check=True,
).stdout

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
    for initial in ("en", "zh"):
        context = browser.new_context()
        context.add_init_script(
            "if (window === window.top) "
            f"localStorage.setItem('interax-ui-language-v2', '{initial}')"
        )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
        page.route(
            "http://lecture.test/**",
            lambda route: route.fulfill(
                content_type="text/css" if route.request.url.endswith("style.css") else "text/html",
                body=styles
                if route.request.url.endswith("style.css")
                else '<link rel="stylesheet" href="/style.css"><div id="app"></div>',
            ),
        )
        page.goto("http://lecture.test/livelecture/", wait_until="networkidle")
        page.add_script_tag(content=bundle)
        toggle = page.locator("[data-lecture-toggle]")
        repeat = page.locator("[data-lecture-repeat]")
        back = page.locator("[data-lecture-return]")
        for language in (initial, "zh" if initial == "en" else "en", initial):
            english = language == "en"
            expect(toggle).to_have_text("Pause" if english else "暂停")
            expect(repeat).to_have_text("Repeat page" if english else "重讲这页")
            expect(repeat).to_have_attribute(
                "title", "Explain this page again" if english else "这一页再讲一遍"
            )
            expect(page.locator("[data-lecture-controls]")).to_have_attribute(
                "aria-label", "Lecture controls" if english else "讲课控制"
            )
            expect(page.locator("[data-lecture-state]")).to_have_text(
                "Narrating" if english else "讲解中"
            )
            selected = page.locator("#selected-materials")
            expect(selected).to_have_text("1 selected" if english else "已选 1")
            expect(selected).to_have_attribute(
                "aria-description", "1 selected" if english else "已选 1"
            )
            page.evaluate("""() => {
                const selected = document.querySelector('#selected-materials');
                selected.textContent = '已选 3';
                selected.setAttribute('aria-description', '已选 3');
            }""")
            expect(selected).to_have_text("3 selected" if english else "已选 3")
            expect(selected).to_have_attribute(
                "aria-description", "3 selected" if english else "已选 3"
            )
            page.evaluate("""() => {
                const selected = document.querySelector('#selected-materials');
                selected.textContent = '已选 1';
                selected.setAttribute('aria-description', '已选 1');
            }""")
            toggle.click()
            assert page.evaluate("window.controls.at(-1).action") == "pause"
            page.evaluate("window.board.lecture('paused')")
            expect(toggle).to_have_text("Resume" if english else "继续")
            expect(page.locator("[data-lecture-state]")).to_have_text(
                "Paused" if english else "已暂停"
            )
            toggle.click()
            assert page.evaluate("window.controls.at(-1).action") == "resume"
            page.evaluate("window.board.lecture('playing')")
            page.locator("[data-next]").click()
            expect(repeat).to_have_text("Explain page" if english else "讲这页")
            expect(repeat).to_have_attribute(
                "title", "Start from this page" if english else "从这一页开始讲"
            )
            expect(back).to_be_visible()
            expect(back).to_have_text("Return to lecture" if english else "回到讲课")
            repeat.click()
            assert page.evaluate("window.controls.at(-1)") == {
                "action": "goto",
                "page": {"htmlId": "deck", "pageId": "two"},
            }
            back.click()
            expect(back).to_be_hidden()
            expect(repeat).to_have_text("Repeat page" if english else "重讲这页")
            repeat.click()
            assert page.evaluate("window.controls.at(-1)") == {
                "action": "repeat",
                "page": {"htmlId": "deck", "pageId": "one"},
            }
            expect(page.locator("[data-title]")).to_have_text("中文课程标题")
            page.locator("#language-toggle").click()
        assert not errors, errors
        context.close()
        print(f"PASS lecture controls with initial language {initial}")
    browser.close()
