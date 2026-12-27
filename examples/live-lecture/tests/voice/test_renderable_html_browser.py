"""Test the lecture panel in Chromium with a scripted narration transport."""

import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from playwright.async_api import Error, Page, async_playwright, expect

WEB = Path(__file__).resolve().parents[2] / "src/interax_live_lecture/web"


@pytest.fixture
async def lecture_board(tmp_path: Path) -> AsyncIterator[Page]:
    esbuild = WEB / "node_modules/.bin/esbuild"
    if not esbuild.exists():
        pytest.skip("Install the lecture web workspace dependencies")
    css = tmp_path / "style.css"
    subprocess.run([esbuild, "style.css", "--bundle", f"--outfile={css}"], cwd=WEB, check=True)
    bundle = subprocess.run(
        [esbuild, "--bundle", "--loader=ts", "--global-name=lectureBoard"],
        cwd=WEB,
        check=True,
        capture_output=True,
        text=True,
        input=(
            'export { mountLectureBoard } from "./src/lecture-board.ts";\n'
            "export { mountVoiceShell } from "
            '"../../../../../src/interax_voice/web/src/shell/shell-view.ts";\n'
        ),
    ).stdout
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(args=["--disable-gpu"])
        except Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Install Playwright Chromium to run the lecture panel tests")
            raise
        try:
            page = await browser.new_page()
            await page.route("https://lecture.test/*", lambda route: route.abort())
            await page.route(
                "https://lecture.test/",
                lambda route: route.fulfill(content_type="text/html", path=WEB / "index.html"),
            )
            await page.route(
                "https://lecture.test/style.css",
                lambda route: route.fulfill(content_type="text/css", path=css),
            )
            await page.goto("https://lecture.test/")
            await page.add_script_tag(content=bundle)
            await page.evaluate("""() => {
              window.controls = [];
              window.views = [];
              const shell = lectureBoard.mountVoiceShell(document.querySelector('#app'));
              const { board } = shell.elements;
              const stage = board.parentElement;
              board.remove();
              window.board = lectureBoard.mountLectureBoard(shell, {
                onControl: (action, page) => controls.push({action, page: page ?? null}),
                onView: (page) => views.push(page),
              });
              stage.append(board);
              window.slides = (count, version = 1) => window.board.receive({
                type: 'renderable_html', agent: 'lecture', taskId: 'task', artifactId: 'slides',
                data: {
                  htmlId: 'deck', htmlVersion: version,
                  pages: Array.from({length: count}, (_, index) => ({
                    id: String(index + 1), title: '练习', html: '<p>课件</p>',
                  })),
                }
              });
              window.narrate = (id, requested = false) => window.board.cue({
                agent: 'lecture', htmlId: 'deck', pageId: String(id), step: 0, asked: requested,
              });
              slides(8);
              window.board.lecture('playing');
              narrate(5);
            }""")
            yield page
        finally:
            await browser.close()


async def test_arrows_and_tabs_browse_without_steering_the_lecture(lecture_board: Page):
    page = lecture_board
    position = page.locator("[data-position]")
    repeat = page.locator("[data-lecture-repeat]")
    back = page.locator("[data-lecture-return]")
    await expect(position).to_have_text("5 / 8")
    await expect(repeat).to_have_text("重讲这页")
    initial_views = [{"htmlId": "deck", "pageId": "1", "title": "练习"}, None]
    assert await page.evaluate("views") == initial_views

    await page.locator("[data-next]").click()
    await expect(position).to_have_text("6 / 8")
    await expect(repeat).to_have_text("讲这页")
    viewed = {"htmlId": "deck", "pageId": "6", "title": "练习"}
    assert await page.evaluate("views") == [*initial_views, viewed]
    await page.locator("[data-previous]").click()
    await expect(position).to_have_text("5 / 8")
    await expect(back).to_be_hidden()
    assert await page.evaluate("views") == [*initial_views, viewed, None]

    await position.click()
    await page.locator("[data-pages] [data-key='6']").click()
    await page.evaluate("() => { narrate(6); narrate(7); }")
    await expect(position).to_have_text("6 / 8")
    await position.click()
    await expect(page.locator("[data-pages] [data-key='7']")).to_contain_text("（正在讲）")
    await page.keyboard.press("Escape")
    await expect(back).to_be_visible()
    assert await page.evaluate("views.at(-1)") == viewed
    await back.click()
    await expect(position).to_have_text("7 / 8")
    assert await page.evaluate("views.at(-1)") is None
    await page.evaluate("narrate(8)")
    await expect(position).to_have_text("8 / 8")
    assert await page.evaluate("controls") == []


async def test_playback_and_return_keep_their_own_state(lecture_board: Page):
    page = lecture_board
    position = page.locator("[data-position]")
    toggle = page.locator("[data-lecture-toggle]")
    await page.locator("[data-next]").click()
    await toggle.click()
    await page.evaluate("board.lecture('paused')")
    await expect(toggle).to_have_text("继续")
    await expect(position).to_have_text("6 / 8")
    await toggle.click()
    await page.evaluate("() => { board.lecture('playing'); narrate(5); }")
    await expect(position).to_have_text("6 / 8")

    await page.evaluate("board.lecture('paused')")
    await page.locator("[data-lecture-return]").click()
    await expect(position).to_have_text("5 / 8")
    await expect(toggle).to_have_text("继续")
    assert await page.evaluate("controls") == [
        {"action": "pause", "page": None},
        {"action": "resume", "page": None},
    ]


async def test_starting_from_the_visible_page_uses_its_ids_and_restores_following(
    lecture_board: Page,
):
    page = lecture_board
    position = page.locator("[data-position]")
    repeat = page.locator("[data-lecture-repeat]")
    await page.locator("[data-next]").click()
    await repeat.click()
    assert await page.evaluate("controls") == [
        {"action": "goto", "page": {"htmlId": "deck", "pageId": "6"}}
    ]
    await expect(position).to_have_text("6 / 8")
    await page.evaluate("narrate(6, true)")
    await expect(repeat).to_have_text("重讲这页")
    await repeat.click()
    assert await page.evaluate("controls.at(-1)") == {
        "action": "repeat",
        "page": {"htmlId": "deck", "pageId": "6"},
    }
    await page.evaluate("narrate(7)")
    await expect(position).to_have_text("7 / 8")


async def test_return_to_an_unloaded_page_waits_for_it_and_offline_arrows_browse(
    lecture_board: Page,
):
    page = lecture_board
    position = page.locator("[data-position]")
    await page.locator("[data-next]").click()
    await page.evaluate("narrate(9)")
    await page.locator("[data-lecture-return]").click()
    await expect(position).to_have_text("6 / 8")
    await page.evaluate("slides(9, 2)")
    await expect(position).to_have_text("9 / 9")
    await page.evaluate("board.lecture('')")
    await expect(page.locator("[data-lecture-controls]")).to_be_hidden()
    await page.locator("[data-previous]").click()
    await expect(position).to_have_text("8 / 9")
    assert await page.evaluate("controls") == []


async def test_pages_remain_in_context_after_the_lecture_ends(lecture_board: Page):
    page = lecture_board
    await page.locator("[data-next]").click()
    await page.evaluate("""() => {
      board.controlUnavailable('deck', '6');
      narrate(8);
      board.lecture('ended');
    }""")
    await expect(page.locator("[data-notice]")).to_contain_text("这页暂时无法开讲")
    await expect(page.locator("[data-position]")).to_have_text("6 / 8")
    assert await page.evaluate("views.at(-1).pageId") == "6"
    await page.locator("[data-previous]").click()
    assert await page.evaluate("views.at(-1).pageId") == "5"
    await expect(page.locator("[data-notice]")).to_be_hidden()


async def test_anim_stepper_rescues_collapsed_absolute_svg() -> None:
    materials = Path(__file__).resolve().parents[2] / "skills/live-lecture/materials/anim"
    anim_css = (materials / "anim.css").read_text(encoding="utf-8")
    anim_js = (
        (materials / "anim.js").read_text(encoding="utf-8").replace("</script>", "<\\/script>")
    )
    html = (
        f"<!doctype html><html><head><style>{anim_css}\n"
        ".anim-card .scene{position:relative;width:100%;height:100%;overflow:hidden;}\n"
        ".anim-card #pano{position:absolute;inset:0;width:100%;height:100%;display:block;}\n"
        "</style></head><body>"
        '<main class="anim-card"><div class="stage" id="stage">'
        '<svg class="links" viewBox="0 0 1088 440"></svg>'
        '<div class="scene"><svg id="pano" viewBox="0 0 1088 440">'
        '<rect width="1088" height="440" fill="#234"/></svg></div>'
        "</div></main>"
        f"<script>{anim_js}</script>"
        "<script>CS.mount({stage:'#stage',steps:[{caption:'step 1',apply(){}}]});</script>"
        "</body></html>"
    )
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(args=["--disable-gpu"])
        except Error as error:
            if "Executable doesn't exist" in str(error):
                pytest.skip("Install Playwright Chromium to run animation SVG tests")
            raise
        try:
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            await page.set_content(html, wait_until="load")
            await page.wait_for_timeout(100)
            rect = await page.evaluate(
                "() => { const r = document.getElementById('pano').getBoundingClientRect();"
                " return {w: Math.round(r.width), h: Math.round(r.height)}; }"
            )
            assert rect["w"] > 500
            assert rect["h"] >= 280
        finally:
            await browser.close()
