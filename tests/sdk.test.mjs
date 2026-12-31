import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { test } from "node:test";
import {
  InteraxClient, PageRenderer, StatusFormatError, parsePageHtml, parseStatus,
  preparePageUpdate, revisionPreview,
} from "../src/interax_sdk/interax.js";

const pageDocument = (items = [], canvas = { width: 800, height: 600 }) => `<!doctype html>
<html><head><style>body{margin:0}</style></head><body><main id="renderboard-page"></main>
<script type="application/json" id="interax-page-items">${JSON.stringify({ page_id: 2, canvas, items })}</script>
</body></html>`;

test("fetch executes with the browser's unbound function receiver", async () => {
  const client = new InteraxClient({ fetch: async function () {
    assert.equal(this, undefined);
    return Response.json({ sessionId: "receiver-check" });
  } });
  assert.equal((await client.createSession({ skill: "live-slides" })).sessionId, "receiver-check");
});

test("SDK commands leave STATUS reads and Page selection to the host", async () => {
  const calls = [];
  const client = new InteraxClient({ baseUrl: "http://host/interax", fetch: async (url, options) => {
    calls.push({ url, options });
    if (url.endsWith("/v1/sessions")) return Response.json({ sessionId: "session-1" });
    if (url.endsWith("/restore")) return Response.json({ activeRevision: 3 });
    return Response.json({ delegationId: "request-1" });
  } });
  const session = await client.createSession({ skill: "live-slides" });
  assert.equal(session.statusUrl, "http://host/interax/v1/sessions/session-1/STATUS.md");
  assert.equal(session.fileUrl("renderboard/pages/page-0.html"), "http://host/interax/v1/sessions/session-1/files/renderboard/pages/page-0.html");
  assert.deepEqual(await session.delegate("Draw a chart"), { delegationId: "request-1" });
  assert.deepEqual(await session.renderboard.rollbackItem(0, "chart", 1), { activeRevision: 3 });
  assert.deepEqual(JSON.parse(calls[2].options.body), { pageId: 0, itemId: "chart", revision: 1 });
  assert.equal(calls.length, 3);
  assert.throws(() => session.fileUrl("../STATUS.md"));
  assert.throws(() => client.session("../other"));
});

test("quickSession delivers UTF-8 increments across arbitrary network chunks", async () => {
  const bytes = new TextEncoder().encode('{"type":"text_delta","data":{"text":"你好"}}\n{"type":"completed","output":"你好"}\n');
  const client = new InteraxClient({ fetch: async () => new Response(new ReadableStream({
    start(controller) {
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
      controller.close();
    },
  })) });
  const events = [];
  assert.equal(await client.quickSession("Hello", { onEvent: (event) => events.push(event) }), "你好");
  assert.equal(events[0].data.text, "你好");
  assert.equal(events.length, 2);
});

test("createSession forwards root class selection and supports text sessions", async () => {
  const bodies = [];
  const client = new InteraxClient({ fetch: async (url, options) => {
    bodies.push(JSON.parse(options.body));
    return Response.json({ sessionId: "text" });
  } });
  await client.createSession({ agentType: "coding" });
  await client.createSession();
  assert.deepEqual(bodies, [{ agentType: "coding" }, {}]);
});

test("quickSession reports truncated streams and HTTP failure", async () => {
  const truncated = new InteraxClient({ fetch: async () => new Response('{"type":"text_delta","data":{}}\n') });
  await assert.rejects(truncated.quickSession("test"), /before completion/);
  const failed = new InteraxClient({ fetch: async () => new Response("", { status: 401 }) });
  await assert.rejects(failed.createSession({ skill: "live-slides" }), /401/);
});

test("quickSession forwards an application composition", async () => {
  let body;
  const client = new InteraxClient({ fetch: async (url, options) => {
    body = JSON.parse(options.body);
    return new Response('{"type":"completed","output":"ok"}\n');
  } });
  assert.equal(await client.quickSession("Time", { application: "clock-app" }), "ok");
  assert.deepEqual(body, { goal: "Time", application: "clock-app" });
});

test("session history discovery and opening retain proxy paths and raw STATUS reads", async () => {
  const calls = [];
  const descriptor = { sessionId: "saved-session", skill: "live-slides", agentType: "streaming" };
  const client = new InteraxClient({ baseUrl: "http://host/vscode_proxy/8080/interax", fetch: async (url, options) => {
    calls.push({ url, options });
    return Response.json(options.method === "GET" ? { sessions: [descriptor] } : descriptor);
  } });
  assert.deepEqual(await client.listSessions(), [{ ...descriptor,
    statusUrl: "http://host/vscode_proxy/8080/interax/v1/sessions/saved-session/STATUS.md",
    filesUrl: "http://host/vscode_proxy/8080/interax/v1/sessions/saved-session/files/",
  }]);
  const restored = await client.openSession("saved-session");
  assert.equal(restored.sessionId, "saved-session");
  assert.equal(restored.statusUrl, "http://host/vscode_proxy/8080/interax/v1/sessions/saved-session/STATUS.md");
  assert.equal(calls[0].options.method, "GET");
  assert.equal(calls[1].options.method, "POST");
  assert.ok(calls[1].url.endsWith("/saved-session/open"));
  assert.equal(calls.length, 2);
  assert.throws(() => client.session("../../other"));
});

test("applications and application-bound session creation use public commands", async () => {
  const calls = [];
  const client = new InteraxClient({ fetch: async (url, options) => {
    calls.push({ url, body: options.body ? JSON.parse(options.body) : undefined, method: options.method });
    if (url.endsWith("/v1/applications")) return Response.json({ applications: [{ name: "clock" }] });
    return Response.json({ sessionId: "clock-session" });
  } });
  assert.deepEqual(await client.applications(), [{ name: "clock" }]);
  const session = await client.createSession({ application: "clock", agentType: "coding" });
  assert.equal(session.sessionId, "clock-session");
  assert.deepEqual(calls[1].body, { agentType: "coding", application: "clock" });
});

test("generic Item restore omits pageId and preserves Item-local revision", async () => {
  let body;
  const client = new InteraxClient({ fetch: async (url, options) => {
    body = JSON.parse(options.body);
    return Response.json({ activeRevision: 4 });
  } });
  assert.deepEqual(await client.session("s1").restoreItem("file:answer.md", 2), { activeRevision: 4 });
  assert.deepEqual(body, { itemId: "file:answer.md", revision: 2 });
});

test("STATUS parser accepts seven blocks and rejects incomplete or duplicate data", () => {
  const values = {
    session: { schema_version: 3, session_id: "s1", status_seq: 7 },
    requests: [{ request_id: "r1" }], planItem: [{ id: "p1" }], configuration: [{ id: "agent" }],
    items: [{ id: "file:a.md" }], actions: [{ seq: 1 }],
    renderboard: {
      enabled: true, mode: "multi", current_pageid: 1,
      pages: [{ pageid: 1, item_ids: ["renderboard:1:scene"] }],
      item_ids: ["renderboard:1:scene"],
    },
  };
  const text = Object.entries(values).map(([name, value]) =>
    `<!-- interax:${name}:begin -->\n## ${name}\n\`\`\`json\n${JSON.stringify(value)}\n\`\`\`\n<!-- interax:${name}:end -->\n`).join("\n");
  const parsed = parseStatus(text);
  assert.equal(parsed.status_seq, 7);
  assert.equal(parsed.plan_items[0].id, "p1");
  assert.deepEqual(parsed.renderboard.pages[0].item_ids, ["renderboard:1:scene"]);
  assert.throws(() => parseStatus(text.replace("<!-- interax:actions:begin -->", "<!-- interax:missing:begin -->")), StatusFormatError);
  assert.throws(() => parseStatus(`${text}\n<!-- interax:session:begin -->\n## session\n\`\`\`json\n{}\n\`\`\`\n<!-- interax:session:end -->\n`), /Duplicate/);
});

test("STATUS parser preserves the framework's complete plan contract", () => {
  const values = {
    session: { schema_version: 3, session_id: "s1", status_seq: 8 },
    requests: [], planItem: [{
      id: "answer", item_ids: [], depends_on: [], files: [], resources: [],
      worker_tools: [], acceptance: [],
    }], configuration: [], items: [], actions: [],
    renderboard: { enabled: false, mode: "single", pages: [], item_ids: [] },
  };
  const text = Object.entries(values).map(([name, value]) =>
    `<!-- interax:${name}:begin -->\n## ${name}\n\`\`\`json\n${JSON.stringify(value)}\n\`\`\`\n<!-- interax:${name}:end -->\n`).join("\n");
  const plan = parseStatus(text).plan_items[0];
  assert.deepEqual(plan.item_ids, []);
  assert.deepEqual(plan.depends_on, []);
  assert.deepEqual(plan.worker_tools, []);
});

test("STATUS parser exposes the completed request answer as one stable field", () => {
  const values = {
    session: { schema_version: 3, session_id: "s1", status_seq: 9 },
    requests: [{
      request_id: "r1", input: "Read the source", state: "completed",
      abstract: "The counter starts at zero", answer: "The counter starts at zero",
    }],
    planItem: [], configuration: [], items: [], actions: [],
    renderboard: { enabled: false, mode: "single", pages: [], item_ids: [] },
  };
  const text = Object.entries(values).map(([name, value]) =>
    `<!-- interax:${name}:begin -->\n## ${name}\n\`\`\`json\n${JSON.stringify(value)}\n\`\`\`\n<!-- interax:${name}:end -->\n`).join("\n");
  assert.equal(parseStatus(text).requests[0].answer, "The counter starts at zero");
});

test("revision preview selects the explicit Item identity without merging metadata", () => {
  const item = {
    id: "renderboard:0:counter", title: "Counter", hidden: false, deleted: false,
    revisions: [
      { item_id: "counter", pageid: 0, revision: 1, abstract: "First counter", content: "<p>1</p>" },
      { item_id: "counter", pageid: 0, revision: 2, abstract: "Reset added", content: "<p>2</p>" },
    ],
  };
  assert.deepEqual(revisionPreview(item, 1), {
    id: "renderboard:0:counter", item_id: "counter", pageid: 0, revision: 1,
    title: "Counter", abstract: "First counter",
    content: "<p>1</p>", hidden: false, deleted: false,
    bounds: null, z_index: 0, auto_focus: false,
  });
  assert.throws(() => revisionPreview(item, 9), RangeError);
  assert.throws(() => revisionPreview({ ...item, revisions: [{ revision: 1 }] }, 1), StatusFormatError);
});

test("Page metadata parsing preserves complete component render state", () => {
  const page = parsePageHtml(pageDocument([{
    item_id: "counter", title: "Counter", revision: 3,
    bounds: { x: 12, y: 24, width: 300, height: 200 }, hidden: true, z_index: 4,
    auto_focus: true, html: "<button>Add</button>",
  }]));
  assert.equal(page.page_id, 2);
  assert.deepEqual(page.canvas, { width: 800, height: 600 });
  assert.equal(page.items[0].auto_focus, true);
  assert.equal(page.items[0].hidden, true);
  assert.match(page.signature, /body\{margin:0\}/);
  assert.throws(() => parsePageHtml("<html><body>no metadata</body></html>"), /interax-page-items/);
  assert.throws(() => parsePageHtml(pageDocument([{ item_id: "broken" }])), /requires title/);
  const badJson = pageDocument().replace('id="interax-page-items">', 'id="interax-page-items">not-json');
  assert.throws(() => parsePageHtml(badJson), /Invalid Page metadata/);
});

test("Page preview replaces only its Item and preserves sibling visibility", () => {
  const html = pageDocument([
    { item_id: "first", title: "First", revision: 1, bounds: null, hidden: true,
      z_index: 0, auto_focus: false, html: "<p>old</p>" },
    { item_id: "second", title: "Second", revision: 1, bounds: null, hidden: false,
      z_index: 1, auto_focus: false, html: "<p>visible</p>" },
  ]);
  const preview = {
    id: "renderboard:2:first", item_id: "first", pageid: 2, revision: 4,
    title: "First", abstract: "Historical first", content: "<p>history</p>",
    hidden: true, deleted: false,
  };
  const page = preparePageUpdate(html, preview);
  assert.equal(page.items[0].html, "<p>history</p>");
  assert.equal(page.items[0].revision, "preview:4");
  assert.equal(page.items[0].hidden, false);
  assert.equal(page.items[1].html, "<p>visible</p>");
  assert.equal(page.items[1].hidden, false);
  assert.match(html, /<p>old<\/p>/);
  assert.throws(() => preparePageUpdate(html, { ...preview, content: null }), /requires content/);
  const missing = preparePageUpdate(html, { ...preview, item_id: "removed", content: "<p>x</p>" });
  assert.deepEqual(missing.items.at(-1), {
    item_id: "removed", title: "First", revision: "preview:4", bounds: null,
    hidden: false, z_index: 0, auto_focus: false, html: "<p>x</p>",
  });
});

test("PageRenderer rejects non-iframe elements and supports an iframe receiver", () => {
  const previousWindow = globalThis.window;
  globalThis.window = { addEventListener() {}, removeEventListener() {} };
  assert.throws(() => new PageRenderer(null), TypeError);
  assert.throws(() => new PageRenderer({ contentWindow: {} }), TypeError);
  const frame = { contentWindow: { postMessage() {} }, onload: null, onerror: null,
    removeAttribute() {} };
  try {
    const renderer = new PageRenderer(frame);
    renderer.clear();
    assert.equal(frame.contentWindow.postMessage instanceof Function, true);
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  }
});

function controlledRenderer(t, timeoutMs = 500) {
  const previousWindow = globalThis.window;
  globalThis.window = new EventTarget();
  const updates = [];
  const frame = {
    loads: 0,
    contentWindow: { postMessage: (update) => updates.push(update) },
    set srcdoc(html) { this.source = html; this.loads += 1; },
    removeAttribute() {},
  };
  const renderer = new PageRenderer(frame, { timeoutMs });
  t.after(() => {
    renderer.clear();
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  });
  const confirm = ({ token }) => window.dispatchEvent(Object.assign(new Event("message"), {
    source: frame.contentWindow, data: { type: "interax-page-updated", token },
  }));
  const render = (identity) => renderer.render({
    identity, html: pageDocument(), assetBase: "https://host/files/",
  });
  return { renderer, frame, updates, confirm, render };
}

test("PageRenderer settles replaced and cleared frame loads", async (t) => {
  const { renderer, frame, updates, render } = controlledRenderer(t);
  const first = render("first");
  const next = render("next");
  await first;
  renderer.clear();
  await next;
  assert.equal(renderer.assetBase, null);
  assert.equal(frame.onload, null);
  assert.equal(frame.onerror, null);
  assert.deepEqual(updates, []);
});

test("PageRenderer shares a pending document and only waits for the latest token", async (t) => {
  const { frame, updates, confirm, render } = controlledRenderer(t);
  const first = render("same");
  const second = render("same");
  assert.equal(frame.loads, 1);
  frame.onload();
  await first;
  assert.equal(updates.length, 1);
  let done = false;
  const third = render("same").then(() => { done = true; });
  await second;
  assert.equal(updates.length, 2);
  confirm(updates[0]);
  await new Promise(setImmediate);
  assert.equal(done, false);
  confirm(updates[1]);
  await third;
  assert.equal(frame.loads, 1);
});

test("PageRenderer releases a pending acknowledgement and download listener on clear", async (t) => {
  const { renderer, frame, updates, render } = controlledRenderer(t);
  const pending = render("page");
  frame.onload();
  await new Promise(setImmediate);
  assert.equal(updates.length, 1);
  renderer.clear();
  await pending;
  assert.equal(getEventListeners(window, "message").length, 0);
});

test("PageRenderer retries a failed load and still rejects an active update timeout", async (t) => {
  const { frame, render } = controlledRenderer(t, 10);
  const failed = render("same");
  frame.onerror();
  await assert.rejects(failed, /failed to load/);
  const retry = render("same");
  assert.equal(frame.loads, 2);
  frame.onload();
  await assert.rejects(retry, /update timed out/);
});

test("PageRenderer keeps the current page when a replacement is invalid", async (t) => {
  const { renderer, frame, updates, confirm, render } = controlledRenderer(t);
  const pending = render("current");
  await assert.rejects(renderer.render({ identity: "bad", html: "" }), StatusFormatError);
  frame.onload();
  await new Promise(setImmediate);
  assert.equal(renderer.assetBase, "https://host/files/");
  assert.equal(updates.length, 1);
  confirm(updates[0]);
  await pending;
});

test("PageRenderer forwards the asset base to nested Item frames", async () => {
  let posted;
  const previousWindow = globalThis.window;
  const listeners = new Map();
  globalThis.window = {
    addEventListener(type, listener) { listeners.set(type, listener); },
    removeEventListener(type) { listeners.delete(type); },
  };
  const frame = {
    contentWindow: { postMessage(value) {
      posted = value;
      queueMicrotask(() => listeners.get("message")?.({
        source: frame.contentWindow,
        data: { type: "interax-page-updated", token: value.token },
      }));
    } },
    onload: null, onerror: null, removeAttribute() {},
    set srcdoc(value) { this.source = value; queueMicrotask(() => this.onload?.()); },
  };
  try {
    const renderer = new PageRenderer(frame, { timeoutMs: 500 });
    await renderer.render({
      identity: "page", html: pageDocument(), assetBase: "https://host/files",
    });
    assert.match(frame.source, /<head><base href="https:\/\/host\/files\/">/);
    assert.equal(posted.assetBase, "https://host/files/");
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  }
});

test("PageRenderer downloads only files inside the Session asset base", () => {
  const previousWindow = globalThis.window;
  const previousDocument = globalThis.document;
  globalThis.window = { addEventListener() {}, removeEventListener() {} };
  const anchor = {
    href: "", download: "", rel: "", hidden: false, clicks: 0, removed: false,
    click() { this.clicks += 1; }, remove() { this.removed = true; },
  };
  globalThis.document = {
    createElement(tag) { assert.equal(tag, "a"); return anchor; },
    body: { append(node) { assert.equal(node, anchor); } },
  };
  const frame = { contentWindow: { postMessage() {} } };
  try {
    const renderer = new PageRenderer(frame);
    renderer.assetBase = "https://host/files/";
    renderer.download({
      source: frame.contentWindow,
      data: {
        type: "interax-download-request",
        url: "https://host/files/renderboard/assets/promo/final.mp4",
      },
    });
    assert.equal(anchor.href, "https://host/files/renderboard/assets/promo/final.mp4");
    assert.equal(anchor.download, "final.mp4");
    assert.equal(anchor.clicks, 1);
    assert.equal(anchor.removed, true);
    renderer.download({
      source: frame.contentWindow,
      data: { type: "interax-download-request", url: "https://elsewhere.invalid/secret.mp4" },
    });
    assert.equal(anchor.clicks, 1);
    renderer.download({
      source: frame.contentWindow,
      data: {
        type: "interax-download-request",
        url: "https://host/files-other/renderboard/assets/promo/final.mp4",
      },
    });
    assert.equal(anchor.clicks, 1);
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  }
});
