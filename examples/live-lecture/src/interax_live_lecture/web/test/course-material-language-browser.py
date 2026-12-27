"""Browser regression for bilingual course browsing and every English animation step."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

web = Path(__file__).resolve().parents[1]
clips = web.parents[2] / "skills/live-lecture/clips"
bundle = subprocess.run(
    [str(web / "node_modules/.bin/esbuild"), "--bundle", "--format=iife", "--loader=ts"],
    cwd=web,
    input="""
import { mountCoursePicker } from './src/courses.ts';
import { mountLanguage } from '../../../../../src/interax_voice/web/src/language.ts';
import { lectureLanguage } from './src/language.ts';
window.selections = 0;
window.picker = mountCoursePicker(document.querySelector('.lecture-resources'), () => {}, () => {
  window.selections++;
});
mountLanguage(() => false, lectureLanguage);
""",
    text=True,
    capture_output=True,
    check=True,
).stdout
catalogues = {
    language: json.loads(
        (clips / ("en/index.json" if language == "en" else "index.json")).read_text()
    )
    for language in ("en", "zh")
}

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))

    def route_request(route):
        url = urlsplit(route.request.url)
        language = parse_qs(url.query).get("language", ["en"])[0]
        if url.path.endswith("/lecture/courses"):
            route.fulfill(
                json={
                    "courses": [
                        {
                            "id": "cs1501",
                            "title": "C++ Programming" if language == "en" else "C++ 程序设计",
                            "clips": [
                                {
                                    "id": c["id"],
                                    "title": c["title"],
                                    "steps": len(c["steps"]),
                                    "pictured": False,
                                }
                                for c in catalogues[language]
                            ],
                        }
                    ]
                }
            )
        elif "/lecture/clips/" in url.path:
            folder = clips / "en" if language == "en" else clips
            route.fulfill(
                content_type="text/html",
                body=(folder / (url.path.rsplit("/", 1)[1] + ".html")).read_text(),
            )
        else:
            route.fulfill(
                content_type="text/html",
                body=(
                    '<button id="language-toggle"></button><div class="lecture-resources"></div>'
                ),
            )

    page.route("http://materials.test/**", route_request)
    page.goto("http://materials.test/livelecture/")
    page.add_script_tag(content=bundle)
    expect(page.locator(".course-card")).to_have_text("C++ Programming")
    expect(page.locator("[data-course-shelf] h3")).to_have_text("Course previews")
    page.locator("input[type=checkbox]").check()
    page.locator(".course-card").click()
    page.locator(".clip-card").first.click()
    expect(page.frame_locator(".clip-preview iframe").locator("html")).to_have_attribute(
        "lang", "en"
    )
    page.evaluate(
        "document.documentElement.lang = 'zh-CN'; "
        "document.dispatchEvent(new CustomEvent('interax-language-change'))"
    )
    expect(page.locator("#lecture-clip-title")).to_have_text(catalogues["zh"][0]["title"])
    expect(page.frame_locator(".clip-preview iframe").locator("html")).to_have_attribute(
        "lang", "zh-CN"
    )
    page.evaluate(
        "document.documentElement.lang = 'en'; "
        "document.dispatchEvent(new CustomEvent('interax-language-change'))"
    )
    expect(page.locator("#lecture-clip-title")).to_have_text(catalogues["en"][0]["title"])
    page.locator(".clip-preview header button").click()
    page.locator("[data-course-back]").click()
    expect(page.locator("input[type=checkbox]")).to_be_checked()
    assert page.evaluate("window.picker.selected()") == ["cs1501"]
    assert not errors, errors
    print("PASS course language switching, preview refresh and selection preservation")

    page.close()
    checked_steps = 0
    for width in (1280, 390):
        for clip in catalogues["en"]:
            page = context.new_page()
            page.set_viewport_size({"width": width, "height": 900})
            errors = []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            page.set_content((clips / "en" / f"{clip['id']}.html").read_text(), wait_until="load")
            expect(page.locator(".anim-controls")).to_be_visible()
            for index in range(len(clip["steps"])):
                if index:
                    page.locator('[data-act="next"]').click()
                visible = page.locator("body").inner_text()
                assert not re.search(r"[\u3400-\u9fff]", visible), (clip["id"], index, visible)
                assert page.locator("#stage").bounding_box()["height"] > 0, clip["id"]
                checked_steps += 1
            assert not errors, (clip["id"], errors)
            page.close()
        print(f"PASS all 63 English animations at {width}px")
    print(f"PASS {checked_steps} animation step renders")
    browser.close()
