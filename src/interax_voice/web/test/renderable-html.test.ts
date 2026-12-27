import assert from "node:assert/strict";
import { test } from "node:test";
import {
  HtmlDisplays, displayKey, pageRenderKey, resourceBase, type HtmlUpdate,
} from "../src/renderable-html.ts";

function update(version = 1, ids = ["one", "two"]): HtmlUpdate {
  return {
    agent: "slides", taskId: "task-1", artifactId: "presentation",
    data: { htmlId: "deck", htmlVersion: version, pages: ids.map((id) => ({id, title: id, html: `<h1>${id}</h1>`})) },
  };
}

test("higher versions merge across Tasks while lower versions and repeats cannot reload pages", () => {
  const state = new HtmlDisplays();
  assert.equal(state.update(update(2)), true);
  state.selectPage("two");
  assert.equal(state.update({ ...update(1), taskId: "old" }), false);
  assert.equal(state.update({ ...update(2), taskId: "other" }), false);
  state.update({ ...update(3, ["two", "three", "one"]), taskId: "new" });
  assert.equal(state.current?.selected, "two");
  assert.equal(state.current?.taskId, "new");
  assert.deepEqual(state.current?.data.pages.map((p) => p.id), ["two", "three", "one"]);
});

test("same-version conflicts include all data fields and leave the last valid display intact", () => {
  const state = new HtmlDisplays();
  state.update(update());
  const changed = update();
  changed.data.pages[0].html = "changed";
  assert.throws(() => state.update(changed), /Conflicting/);
  assert.equal(state.current?.data.pages[0].html, "<h1>one</h1>");
  const reordered = update();
  reordered.data.pages[0] = {html: "<h1>one</h1>", title: "one", id: "one"};
  assert.equal(state.update(reordered), false);
});

test("empty pages retain a version tombstone; removed selected pages fall back to the first", () => {
  const state = new HtmlDisplays();
  state.update(update());
  state.selectPage("two");
  state.update(update(2, ["three"]));
  assert.equal(state.current?.selected, "three");
  state.update(update(3, []));
  assert.equal(state.current?.selected, null);
  assert.equal(state.update(update(2)), false);
  assert.deepEqual(state.current?.data.pages, []);
  state.update(update(4));
  assert.equal(state.current?.selected, "one");
});

test("agent scopes and collection selection are independent; snapshot objects are owned", () => {
  const state = new HtmlDisplays();
  const original = update();
  state.update(original);
  original.data.pages.length = 0;
  state.selectPage("two");
  state.update({...update(), agent: "another"});
  assert.equal(state.entries.size, 2);
  assert.equal(state.current?.agent, "slides");
  assert.equal(state.current?.selected, "two");
  state.active = displayKey("another", "deck");
  assert.equal(state.current?.selected, "one");
  state.clear();
  assert.equal(state.entries.size, 0);
  assert.equal(state.current, undefined);
});

test("authored bases take priority and relative bases resolve against baseUri", () => {
  assert.equal(resourceBase("https://cdn.example/x/", "https://other.example/y/"), "https://cdn.example/x/");
  assert.equal(resourceBase("./assets/", "https://cdn.example/slides/one.html"), "https://cdn.example/slides/assets/");
  assert.equal(resourceBase(null, "https://cdn.example/slides/one.html"), "https://cdn.example/slides/one.html");
  assert.equal(resourceBase(null), "about:blank");
  assert.equal(resourceBase("javascript:alert(1)"), "about:blank");
});

test("unsafe resource bases fall back to a safe artifact URL or about:blank", () => {
  for (const unsafe of ["javascript:alert(1)", "data:text/html,x", "file:///tmp/x", "//example.test/"]) {
    assert.equal(resourceBase(null, unsafe), "about:blank");
    assert.equal(resourceBase("./assets/", unsafe), "about:blank");
  }
  assert.equal(resourceBase("file:///tmp/x", "https://safe.example/"), "https://safe.example/");
  assert.equal(resourceBase("https://cdn.example/", "javascript:alert(1)"), "https://cdn.example/");
});

test("selecting collections preserves insertion order and each selected page", () => {
  const state = new HtmlDisplays();
  state.update(update());
  state.selectPage("two");
  state.update({ ...update(), agent: "other" });
  assert.equal(state.selectCollection("other", "deck"), true);
  assert.equal(state.currentPage()?.pageId, "one");
  state.update(update(2, ["three", "two", "one"]));
  assert.equal(state.currentPage()?.agent, "other");
  assert.deepEqual(state.collections.map((entry) => entry.agent), ["slides", "other"]);
  assert.equal(state.selectCollection("slides", "deck"), true);
  assert.equal(state.currentPage()?.pageId, "two");
  assert.equal(state.selectCollection("missing", "deck"), false);
  assert.equal(state.currentPage()?.agent, "slides");
});

test("tombstones keep versions while the active display falls back to available pages", () => {
  const state = new HtmlDisplays();
  state.update(update(1, []));
  assert.equal(state.hasPages, false);
  assert.equal(state.currentPage(), null);
  state.update({ ...update(), agent: "other" });
  state.update(update(2));
  assert.deepEqual(state.collections.map((entry) => entry.agent), ["slides", "other"]);
  state.update({ ...update(2, []), agent: "other" });
  assert.equal(state.currentPage()?.agent, "slides");
  assert.deepEqual(state.collections.map((entry) => entry.agent), ["slides"]);
  assert.equal(state.selectCollection("other", "deck"), false);
  assert.equal(state.update({ ...update(), agent: "other" }), false);
  state.update(update(3, []));
  assert.equal(state.hasPages, false);
  assert.equal(state.currentPage(), null);
  state.clear();
  assert.deepEqual(state.collections, []);
});

test("page lookup and selection use the collection's agent and saved page identity", () => {
  const state = new HtmlDisplays();
  state.update(update(1, ["one"]));
  state.update({ ...update(), agent: "other" });
  assert.deepEqual(state.findPage("other", "deck", "two"), {
    agent: "other", htmlId: "deck", pageId: "two", title: "two",
  });
  assert.equal(state.currentPage()?.agent, "slides");
  assert.equal(state.selectPage("two"), false);
  assert.equal(state.findPage("slides", "deck", "two"), null);
  assert.equal(state.follow("other", "deck", "two"), true);
  assert.deepEqual(state.currentPage(), state.findPage("other", "deck", "two"));
  assert.equal(state.selectPage("one"), true);
  assert.equal(state.currentPage()?.pageId, "one");
});

test("unchanged page instances survive title or collection version updates", () => {
  const page = update().data.pages[0];
  const key = pageRenderKey("slides", "deck", page);
  assert.equal(pageRenderKey("slides", "deck", {...page, title: "new title"}), key);
  assert.notEqual(pageRenderKey("slides", "deck", {...page, html: "new content"}), key);
  assert.notEqual(pageRenderKey("other", "deck", page), key);
});

test("follow selects a page once it has arrived", () => {
  const state = new HtmlDisplays();
  state.update(update(1, ["one"]));
  state.update({ ...update(1, ["a"]), agent: "other", data: { htmlId: "notes", htmlVersion: 1, pages: [{ id: "a", title: "a", html: "<p>a</p>" }] } });
  assert.equal(state.follow("slides", "deck", "two"), false);
  assert.equal(state.current?.selected, "one");
  state.update(update(2, ["one", "two"]));
  state.active = displayKey("other", "notes");
  assert.equal(state.follow("slides", "deck", "two"), true);
  assert.equal(state.active, displayKey("slides", "deck"));
  assert.equal(state.current?.selected, "two");
  assert.equal(state.follow("slides", "missing", "two"), false);
});

test("page HTML sent once is found again by its key, across cleared displays", async () => {
  const { PageCache } = await import("../src/renderable-html.ts");
  const cache = new PageCache(2);
  const sent = (pages: Record<string, unknown>[]) => ({
    agent: "slides", taskId: "t", artifactId: "presentation",
    data: { htmlId: "deck", htmlVersion: 1, pages },
  }) as unknown as HtmlUpdate;
  const first = cache.restore(sent([{ id: "one", title: "one", html: "<h1>one</h1>", htmlKey: "k1" }]));
  assert.equal(first.data.pages[0].html, "<h1>one</h1>");
  const later = cache.restore(sent([
    { id: "one", title: "one", htmlKey: "k1" },
    { id: "two", title: "two", html: "<h1>two</h1>", htmlKey: "k2" },
  ]));
  assert.deepEqual(later.data.pages.map((p) => [p.id, p.html]), [["one", "<h1>one</h1>"], ["two", "<h1>two</h1>"]]);
  // The cache is bounded: the least recently sent HTML goes first.
  cache.restore(sent([{ id: "three", title: "three", html: "<h1>three</h1>", htmlKey: "k3" }]));
  assert.throws(() => cache.restore(sent([{ id: "one", title: "one", htmlKey: "k1" }])), /Missing HTML/);
  // A page without a key still renders, as before.
  assert.equal(cache.restore(sent([{ id: "plain", title: "p", html: "<p>x</p>" }])).data.pages.length, 1);
});

test("pages without a declared viewport keep the standard canvas available for scaling", async () => {
  const { fitViewport } = await import("../src/renderable-html.ts");
  assert.deepEqual(fitViewport(undefined, 800, 500), { width: 1280, height: 720 });
  assert.deepEqual(fitViewport(undefined, 1600, 900), { width: 1600, height: 900 });
  assert.deepEqual(fitViewport({ width: 960, height: 540 }, 800, 500), {
    width: 960,
    height: 540,
  });
});

test("a missing reference preserves the complete display and permits a same-version repair", async () => {
  const { PageCache } = await import("../src/renderable-html.ts");
  const cache = new PageCache();
  const state = new HtmlDisplays();
  state.update(cache.restore(update(1)));
  state.selectPage("two");
  const partial = update(2, ["new", "lost"]);
  Reflect.deleteProperty(partial.data.pages[1], "html");
  partial.data.pages[1].htmlKey = "never-sent";
  assert.throws(() => state.update(cache.restore(partial)), /Missing HTML/);
  assert.equal(state.currentPage()?.pageId, "two");
  assert.equal(state.update(cache.restore(update(2, ["new", "lost"]))), true);
  assert.equal(state.currentPage()?.pageId, "new");
  assert.equal(state.update(cache.restore(update(3, []))), true);
  assert.equal(state.currentPage(), null);
});
