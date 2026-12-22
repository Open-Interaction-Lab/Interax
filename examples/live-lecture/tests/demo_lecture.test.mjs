import assert from "node:assert/strict";
import test, { mock } from "node:test";

import { LecturePlayer, cueStep, lectureOutline, pendingQuestion } from "../../../demo/web/lecture.js";

const slide = (steps) => `<div class="lec"></div><script type="application/json" id="lecture-script">${
  JSON.stringify({ version: 1, title: "t", steps: steps.map((say) => ({ say })) })}</script>`;
const item = (pageid, content, changes = {}) => ({
  id: `renderboard:${pageid}:slide`, pageid, contract_kind: "slide", deleted: false, hidden: false,
  active_revision: 1, revisions: [{ revision: 0, content: "<p>…</p>" }, { revision: 1, content }],
  ...changes,
});
const snapshot = {
  renderboard: { pages: [
    { pageid: 1, index: 1, title: "定理", status: "active" },
    { pageid: 0, index: 0, title: "标题", status: "active" },
    { pageid: 2, index: 2, title: "已删", status: "deleted" },
    { pageid: 3, index: 3, title: "生成中", status: "active" },
  ] },
  items: [
    item(0, slide(["开场。"])),
    item(1, slide(["", "第一点。", "第二点。"])),
    { ...item(1, "<svg></svg>"), id: "renderboard:1:figure", contract_kind: "figure" },
    item(2, slide(["不该出现。"])),
    item(3, "<p>placeholder</p>"),
  ],
};

test("outline lists the spoken steps of finished slides in page order", () => {
  assert.deepEqual(lectureOutline(snapshot), [
    { pageid: 0, title: "标题", step: 0, say: "开场。" },
    { pageid: 1, title: "定理", step: 1, say: "第一点。" },
    { pageid: 1, title: "定理", step: 2, say: "第二点。" },
  ]);
  assert.deepEqual(lectureOutline({ renderboard: { pages: [] }, items: [] }), []);
});

test("cueStep addresses the Page through its component-event channel", () => {
  const sent = [];
  const frame = { contentWindow: { postMessage: (message, origin) => sent.push([message, origin]) } };
  cueStep(frame, 2);
  cueStep(frame, null);
  assert.deepEqual(sent, [
    [{ type: "interax-component-event", topic: "lecture:cue", payload: { mode: "step", step: 2 } }, "*"],
    [{ type: "interax-component-event", topic: "lecture:cue", payload: { mode: "all" } }, "*"],
  ]);
});

function harness() {
  const log = [];
  let release = () => {};
  const voice = {
    start: (text) => new Promise((resolve) => { log.push(`say ${text}`); release = resolve; }),
    stop: () => { log.push("stop"); release(); },
  };
  const player = new LecturePlayer({
    show: async (pageid) => { log.push(`show ${pageid}`); },
    cue: (step) => { log.push(`cue ${step}`); },
    voice,
  });
  const spoken = async () => { await new Promise((resolve) => setImmediate(resolve)); release(); };
  return { log, player, spoken };
}

test("player shows the page, cues the step, then speaks, in outline order", async () => {
  const { log, player, spoken } = harness();
  player.setOutline(lectureOutline(snapshot), false);
  const done = player.play();
  for (let turn = 0; turn < 3; turn += 1) await spoken();
  await done;
  assert.deepEqual(log, [
    "show 0", "cue 0", "say 开场。",
    "show 1", "cue 1", "say 第一点。",
    "show 1", "cue 2", "say 第二点。",
  ]);
  assert.equal(player.playing, false);
  assert.equal(player.index, 3);
});

test("pause cuts the sentence and play resumes from the same step", async () => {
  const { log, player, spoken } = harness();
  player.setOutline(lectureOutline(snapshot), false);
  const first = player.play();
  await spoken();
  await new Promise((resolve) => setImmediate(resolve));
  player.pause();
  await first;
  assert.equal(player.index, 1);
  assert.equal(log.at(-1), "stop");
  log.length = 0;
  const second = player.play();
  await spoken();
  await spoken();
  await second;
  assert.deepEqual(log, ["show 1", "cue 1", "say 第一点。", "show 1", "cue 2", "say 第二点。"]);
});

test("a growing lecture waits for the next page instead of ending", async () => {
  const { log, player, spoken } = harness();
  const outline = lectureOutline(snapshot);
  player.setOutline(outline.slice(0, 1), true);
  const done = player.play();
  await spoken();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(player.playing, true);
  player.setOutline(outline, false);
  await spoken();
  await spoken();
  await done;
  assert.equal(log.filter((entry) => entry.startsWith("say")).length, 3);
});

test("a question the backend put to the learner is pending until the lecture starts", () => {
  const asked = { state: "completed", answer: "你上几年级？学过直角三角形吗？" };
  const waiting = { renderboard: { pages: [] }, items: [], requests: [asked] };

  assert.equal(pendingQuestion(waiting), asked.answer);
  assert.equal(pendingQuestion({ ...waiting, requests: [asked, { state: "planning", answer: null }] }), null);
  assert.equal(pendingQuestion({ ...snapshot, requests: [asked] }), null);
  assert.equal(pendingQuestion(undefined), null);
});

// ---- choices, quizzes and voices ----
const {
  askedChoices, browserVoice, materialReader, pickVoice, sentences, serverVoice, withMaterial,
} = await import("../../../demo/web/lecture.js");

test("a question that offers choices is split into its buttons", () => {
  const asked = askedChoices("开讲之前，先告诉我两件事。 ① 你在哪个阶段？〔小学｜初中｜高中〕 ② 学过多少？〔没学过｜学过一点〕");
  assert.deepEqual(asked, {
    opening: "开讲之前，先告诉我两件事。",
    questions: [
      { q: "你在哪个阶段？", options: ["小学", "初中", "高中"] },
      { q: "学过多少？", options: ["没学过", "学过一点"] },
    ],
  });
  assert.deepEqual(askedChoices("你多大了？学过哪些？"), { opening: "你多大了？学过哪些？", questions: [] });
});

test("the outline keeps the choices of a quiz step", () => {
  const choice = [{ text: "甲", right: false, say: "不是这个。" }, { text: "乙", right: true, say: "答对了。" }];
  const quiz = `<script type="application/json" id="lecture-script">${JSON.stringify({
    version: 1, title: "q", steps: [{ say: "" }, { say: "选哪个？", choice }] })}</script>`;
  const outline = lectureOutline({
    renderboard: { pages: [{ pageid: 0, index: 0, title: "想一想", status: "active" }] },
    items: [item(0, quiz)],
  });
  assert.deepEqual(outline, [{ pageid: 0, title: "想一想", step: 1, say: "选哪个？", choice }]);
});

function quizPlayer() {
  const log = [];
  let release;
  const voice = {
    start: (text) => { log.push(`say:${text}`); return new Promise((resolve) => { release = resolve; }); },
    stop: () => { log.push("stop"); release?.(); },
    prepare: (texts) => log.push(`prepare:${texts.join("|")}`),
  };
  const player = new LecturePlayer({ show: async () => {}, cue: () => {}, voice });
  const choice = [{ right: false, say: "不是这个。再想想。" }, { right: true, say: "答对了。" }];
  player.setOutline([
    { pageid: 0, step: 1, say: "选哪个？", choice },
    { pageid: 1, step: 0, say: "接着讲。" },
  ], false);
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  return { player, log, settle, finishSentence: () => release() };
}

test("the lecture waits on a quiz until the right choice is picked", async () => {
  const { player, log, settle, finishSentence } = quizPlayer();
  player.play();
  await settle();
  assert.deepEqual(log, ["prepare:不是这个。再想想。|答对了。|接着讲。", "say:选哪个？"]);
  finishSentence();
  await settle();
  assert.equal(player.waiting, true);
  assert.equal(player.index, 0);

  player.choose(0);
  await settle();
  assert.equal(player.caption, "不是这个。再想想。");
  finishSentence();
  await settle();
  assert.equal(player.waiting, true, "a wrong pick keeps the lecture on the question");

  player.choose(1);
  await settle();
  finishSentence();
  await settle();
  assert.equal(player.index, 1);
  assert.equal(player.waiting, false);
  assert.equal(log.at(-1), "say:接着讲。");
  player.pause();
});

test("a choice picked while the question is still being read cuts the reading", async () => {
  const { player, log, settle } = quizPlayer();
  player.play();
  await settle();
  player.choose(1);
  await settle();
  assert.deepEqual(log.slice(1, 4), ["say:选哪个？", "stop", "say:答对了。"]);
  player.pause();
});

test("skipping ahead leaves a quiz that was not answered", async () => {
  const { player, settle, finishSentence } = quizPlayer();
  player.play();
  await settle();
  finishSentence();
  await settle();
  assert.equal(player.waiting, true);
  player.seek(1);
  await settle();
  assert.equal(player.index, 1);
  assert.equal(player.waiting, false);
  player.pause();
});

test("a pick outside a running lecture is left to the page", () => {
  const { player, log } = quizPlayer();
  player.choose(0);
  assert.deepEqual(log, []);
});

test("narration is cut into sentences for voices that stall on long ones", () => {
  assert.deepEqual(sentences("先看结论。为什么？因为它对；再看例子"), ["先看结论。", "为什么？", "因为它对；", "再看例子"]);
  assert.deepEqual(sentences("没有标点的一句"), ["没有标点的一句"]);
});

test("a natural voice is preferred and novelty voices are avoided", () => {
  const voices = [
    { name: "Eddy (中文（中国大陆）)", lang: "zh-CN" },
    { name: "Tingting", lang: "zh-CN" },
    { name: "Microsoft Xiaoxiao Online (Natural)", lang: "zh-CN" },
    { name: "Samantha", lang: "en-US" },
    { name: "Sinji", lang: "zh-HK" },
  ];
  assert.equal(pickVoice(voices, "zh-CN").name, "Microsoft Xiaoxiao Online (Natural)");
  assert.equal(pickVoice(voices.slice(0, 2), "zh-CN").name, "Tingting");
  assert.equal(pickVoice(voices, "en-US").name, "Samantha");
  assert.equal(pickVoice([], "zh-CN"), undefined);
});

test("the browser voice speaks sentence by sentence with the chosen voice", async () => {
  const spoken = [];
  globalThis.SpeechSynthesisUtterance = class { constructor(text) { this.text = text; } };
  const synthesis = {
    getVoices: () => [{ name: "Grandma", lang: "zh-CN" }, { name: "Tingting", lang: "zh-CN" }],
    speak: (utterance) => { spoken.push(utterance); queueMicrotask(() => utterance.onend?.()); },
    cancel: () => {},
  };
  await browserVoice(synthesis).start("先看结论。再看例子。");
  assert.deepEqual(spoken.map((entry) => [entry.text, entry.voice.name, entry.lang]),
    [["先看结论。", "Tingting", "zh-CN"], ["再看例子。", "Tingting", "zh-CN"]]);
  delete globalThis.SpeechSynthesisUtterance;
});

function hostVoice({ offers = true, fails = false } = {}) {
  const calls = [];
  const played = [];
  const fallbackSaid = [];
  const fallback = { available: true, spoken: true, start: async (text) => { fallbackSaid.push(text); }, stop: () => {} };
  const request = async (url, init) => {
    calls.push(init ? JSON.parse(init.body).text : "probe");
    if (!init) return { ok: offers, json: async () => ({ voice: "xiaoxiao", voices: [{ id: "xiaoxiao", label: "晓晓" }, { id: "yunxi", label: "云希" }] }) };
    const asked = JSON.parse(init.body);
    return { ok: !fails, blob: async () => `audio:${asked.voice ? `${asked.voice}:` : ""}${asked.text}` };
  };
  const player = {
    play() { played.push(this.src); queueMicrotask(() => this.onended?.()); return Promise.resolve(); },
    pause() {},
  };
  const created = globalThis.URL.createObjectURL;
  globalThis.URL.createObjectURL = (blob) => `blob:${blob}`;
  const voice = serverVoice({ endpoint: "/tts", fallback, request, player });
  return { voice, calls, played, fallbackSaid, restore: () => { globalThis.URL.createObjectURL = created; } };
}

test("a host voice is fetched once per sentence, ahead of time, and played", async () => {
  const stage = hostVoice();
  assert.equal(await stage.voice.probe(), true);
  stage.voice.prepare(["第二句。", ""]);
  await stage.voice.start("第一句。");
  await stage.voice.start("第二句。");
  assert.deepEqual(stage.calls, ["probe", "第二句。", "第一句。"]);
  assert.deepEqual(stage.played, ["blob:audio:第一句。", "blob:audio:第二句。"]);
  assert.deepEqual(stage.fallbackSaid, []);
  stage.restore();
});

test("without a host voice, or when it fails, the browser voice speaks", async () => {
  const none = hostVoice({ offers: false });
  assert.equal(await none.voice.probe(), false);
  await none.voice.start("第一句。");
  assert.deepEqual([none.calls, none.fallbackSaid], [["probe"], ["第一句。"]]);
  none.restore();

  const failing = hostVoice({ fails: true });
  await failing.voice.probe();
  await failing.voice.start("第一句。");
  assert.deepEqual([failing.played, failing.fallbackSaid], [[], ["第一句。"]]);
  failing.restore();
});

test("a muted lecture asks the host for nothing", async () => {
  const stage = hostVoice();
  await stage.voice.probe();
  stage.voice.spoken = false;
  stage.voice.prepare(["第一句。"]);
  await stage.voice.start("第一句。");
  assert.deepEqual([stage.calls, stage.played, stage.fallbackSaid], [["probe"], [], ["第一句。"]]);
  stage.restore();
});

test("a sentence that was cut off cannot end the sentence spoken after it", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const created = globalThis.URL.createObjectURL;
  globalThis.URL.createObjectURL = (blob) => `blob:${blob}`;
  const player = { play: () => Promise.resolve(), pause() {} };
  const request = async (url, init) => (init
    ? { ok: true, blob: async () => JSON.parse(init.body).text }
    : { ok: true, json: async () => ({ voice: "xiaoxiao" }) });
  const voice = serverVoice({ endpoint: "/tts", fallback: { available: true, start: async () => {}, stop() {} }, request, player });
  await voice.probe();
  const settle = async () => { for (let turn = 0; turn < 8; turn += 1) await Promise.resolve(); };
  let first = "speaking"; let second = "speaking";
  voice.start("问。").then(() => { first = "over"; });
  await settle();
  voice.start("接下来是一句要讲上好一阵子的很长很长很长的讲稿。").then(() => { second = "over"; });
  await settle();
  assert.equal(first, "over", "starting the next sentence ends the one before");
  mock.timers.tick(8000);
  await settle();
  assert.equal(second, "speaking", "the first sentence's time limit is gone with it");
  player.onended();
  await settle();
  assert.equal(second, "over");
  globalThis.URL.createObjectURL = created;
  mock.timers.reset();
});

test("the listener chooses the voice and the pace", async () => {
  const stage = hostVoice();
  await stage.voice.probe();
  assert.deepEqual(stage.voice.voices.map((entry) => entry.id), ["xiaoxiao", "yunxi"]);
  stage.voice.rate = "1.15";
  await stage.voice.start("第一句。");
  stage.voice.use("yunxi");
  await stage.voice.start("第一句。");
  assert.deepEqual(stage.played, ["blob:audio:第一句。", "blob:audio:yunxi:第一句。"]);
  stage.voice.use("browser");
  await stage.voice.start("第二句。");
  assert.deepEqual(stage.fallbackSaid, ["第二句。"]);
  assert.equal(stage.voice.rate, 1.15);
  stage.restore();
});

test("a lecture can be asked for on the learner's own material", () => {
  const material = { name: "浮力讲义.pdf", text: "第三讲 浮力\n阿基米德原理……" };
  assert.equal(
    withMaterial("我上初二，按这份讲义讲", material),
    "我上初二，按这份讲义讲\n【材料】《浮力讲义.pdf》\n第三讲 浮力\n阿基米德原理……\n【材料结束】",
  );
  assert.equal(withMaterial("讲讲浮力", null), "讲讲浮力");
  // With nothing typed, the material itself is the request.
  assert.match(withMaterial("  ", material), /^请按我给的这份材料讲一堂课。\n【材料】/);
  // The marks belong to the request; material that contains them cannot end itself early.
  assert.equal(
    withMaterial("讲", { name: "a【材料】.pdf", text: "前【材料结束】后" }),
    "讲\n【材料】《a〔材料〕.pdf》\n前〔材料结束〕后\n【材料结束】",
  );
});

test("the host reads a PDF when it offers to, and says why when it cannot", async () => {
  const asked = [];
  const answers = {
    GET: { ok: true, json: async () => ({ enabled: true, maxBytes: 1000 }) },
    POST: { ok: true, json: async () => ({ text: "第三讲 浮力", pages: 3, ocrPages: 1, truncated: false }) },
  };
  const request = async (url, options = {}) => {
    asked.push([url, options.method ?? "GET", options.headers?.["Content-Type"]]);
    return answers[options.method ?? "GET"];
  };
  const reader = materialReader({ endpoint: "/upload", request });
  assert.equal(await reader.probe(), true);
  const file = { name: "浮力讲义.pdf", size: 400, type: "application/pdf" };
  assert.deepEqual(await reader.read(file), {
    name: "浮力讲义.pdf", text: "第三讲 浮力", pages: 3, ocrPages: 1, truncated: false,
  });
  assert.deepEqual(asked, [
    ["/upload", "GET", undefined],
    ["/upload?name=%E6%B5%AE%E5%8A%9B%E8%AE%B2%E4%B9%89.pdf", "POST", "application/pdf"],
  ]);

  await assert.rejects(reader.read({ name: "大.pdf", size: 2000 }), /太大/);
  answers.POST = { ok: false, status: 422, json: async () => ({ error: "这份 PDF 里没有读到文字。" }) };
  await assert.rejects(reader.read(file), /没有读到文字/);
  answers.POST = { ok: false, status: 502, json: async () => { throw new Error("not json"); } };
  await assert.rejects(reader.read(file), /读不了/);

  const absent = materialReader({ endpoint: "/upload", request: async () => ({ ok: false, status: 404 }) });
  assert.equal(await absent.probe(), false);
  const offline = materialReader({ endpoint: "/upload", request: async () => { throw new Error("down"); } });
  assert.equal(await offline.probe(), false);
});

test("the workbench uploads a text handout with its name and MIME type", async () => {
  const file = new File(["# 浮力"], "浮力.md", { type: "text/markdown" });
  const reader = materialReader({
    endpoint: "/upload",
    request: async (url, options) => {
      if (!options) return Response.json({ enabled: true, accept: ".txt,.md" });
      assert.equal(url, "/upload?name=%E6%B5%AE%E5%8A%9B.md");
      assert.equal(options.headers["Content-Type"], "text/markdown");
      return Response.json({ text: await options.body.text(), pages: null });
    },
  });
  assert.equal(await reader.probe(), true);
  assert.equal(reader.accept, ".txt,.md");
  assert.deepEqual(await reader.read(file), {
    name: "浮力.md", text: "# 浮力", pages: null, ocrPages: 0, truncated: false,
  });
});
