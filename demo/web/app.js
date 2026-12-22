import {
  InteraxClient, PageRenderer, parseStatus, revisionPreview, scaleCanvas,
} from "./interax/sdk/interax.js";
import {
  CHOICE_TOPIC, LecturePlayer, askedChoices, browserVoice, cueStep, lectureOutline, materialReader,
  pendingQuestion, serverVoice, withMaterial,
} from "./lecture.js";

const element = (name) => document.getElementById(name);
const client = new InteraxClient({ baseUrl: new URL("./interax", import.meta.url).href });
const storageKey = `interax.session:${client.baseUrl}`;
let session;
let snapshot;
let selectedPage = 0;
let preview;
let renderKey = "";
let rendered = Promise.resolve();
let observedRevision = -1;
let generation = 0;
let started = 0;
let firstProgress;
let firstVisual;
let firstAnswer;
let measuredRequest;
let baselineItems = new Map();
const notice = (message) => { element("notice").textContent = message; };
const pageRenderer = new PageRenderer(element("canvas"));
let canvasSpec;
new ResizeObserver(() => scaleCanvas(element("canvas"), canvasSpec)).observe(element("canvas").parentElement);
// A host may offer its own voice next to this page; without one the browser's voice speaks.
const voice = serverVoice({ endpoint: new URL("./tts", import.meta.url).href, fallback: browserVoice() });
const remembered = (name) => { try { return localStorage.getItem(`interax.lecture.${name}`); } catch { return null; } };
const remember = (name, value) => { try { localStorage.setItem(`interax.lecture.${name}`, value); } catch {} };
voice.probe().then((offered) => {
  // The listener picks the voice and the pace; both are remembered on this device.
  const names = element("lecture-voice-name");
  const pace = element("lecture-rate");
  names.replaceChildren(...(offered ? voice.voices.map((entry) => new Option(entry.label, entry.id)) : []),
    new Option("浏览器自带的声音", "browser"));
  names.hidden = !offered;
  pace.hidden = !offered;
  if ([...names.options].some((option) => option.value === remembered("voice"))) names.value = remembered("voice");
  if ([...pace.options].some((option) => option.value === remembered("rate"))) pace.value = remembered("rate");
  const apply = () => { voice.use(names.value); voice.rate = pace.value; };
  names.onchange = () => { remember("voice", names.value); apply(); if (lecture.playing) { lecture.pause(); lecture.play(); } };
  pace.onchange = () => { remember("rate", pace.value); voice.rate = pace.value; };
  if (offered) apply();
});
let goalPlaceholder;
let startWhenReady = false;
const lecture = new LecturePlayer({
  show: async (pageid) => { selectedPage = pageid; preview = undefined; await renderBoard(); },
  cue: (step) => cueStep(element("canvas"), step),
  voice,
  onChange: renderLecture,
});

function renderLecture() {
  const total = lecture.outline.length;
  element("lecture").hidden = total === 0;
  element("lecture-play").textContent = lecture.playing ? "⏸ 暂停" : "▶ 讲课";
  element("lecture-caption").textContent = lecture.waiting
    ? "在页面上点一个选项，答对了接着往下讲。"
    : lecture.playing || lecture.index
      ? lecture.caption ?? (lecture.more ? "下一页正在准备…" : "讲完了。")
      : "按讲稿逐步讲解，讲到哪一步，页面显示到哪一步。";
  element("lecture").classList.toggle("waiting", lecture.waiting);
  element("lecture-progress").textContent = `${Math.min(lecture.index + 1, total)} / ${total}`;
}

// Browsing by hand leaves the lecture: stop speaking and show the whole page.
function browse() {
  if (lecture.playing) lecture.pause();
  Promise.resolve(renderBoard()).then(() => cueStep(element("canvas"), null));
}

// Before teaching, the backend may ask who the learner is. Show the questions where the page
// will be, say them once, and let the learner answer with a tap on each or in the request box.
let shownQuestion;
const picked = new Map();
function renderQuestion() {
  const question = pendingQuestion(snapshot);
  goalPlaceholder ??= element("goal").placeholder;
  element("goal").placeholder = question ? "也可以在这里用自己的话回答…" : goalPlaceholder;
  if (question === shownQuestion) return;
  shownQuestion = question;
  picked.clear();
  const asked = question ? askedChoices(question) : null;
  element("empty").classList.toggle("asked", Boolean(asked));
  element("empty").querySelector("strong").textContent = asked?.opening || (asked ? "开讲之前，先告诉我：" : "画板已就绪");
  element("empty").querySelector("small").textContent = !asked ? "提交目标，看到每一步变成结果。"
    : asked.questions.length ? "每题点一个，然后开始讲课。" : "在左边的输入框里回答，讲课随后开始。";
  const start = document.createElement("button");
  start.type = "button"; start.className = "ask-start"; start.textContent = "开始讲课"; start.disabled = true;
  const groups = (asked?.questions ?? []).map((entry, index) => {
    const group = document.createElement("div"); group.className = "ask-group";
    const label = document.createElement("p"); label.textContent = entry.q;
    const row = document.createElement("div"); row.className = "ask-options";
    row.replaceChildren(...entry.options.map((option) => {
      const chip = document.createElement("button");
      chip.type = "button"; chip.textContent = option; chip.setAttribute("aria-pressed", "false");
      chip.onclick = () => {
        voice.unlock();
        picked.set(index, option);
        for (const other of row.children) other.setAttribute("aria-pressed", String(other === chip));
        start.disabled = picked.size < asked.questions.length;
      };
      return chip;
    }));
    group.append(label, row);
    return group;
  });
  start.onclick = async () => {
    start.disabled = true;
    startWhenReady = true;
    voice.stop();
    const reply = asked.questions.map((entry, index) => `${entry.q}${picked.get(index)}`).join("；");
    if (!await delegate(reply)) { startWhenReady = false; start.disabled = false; }
  };
  element("ask").replaceChildren(...groups, ...(groups.length ? [start] : []));
  if (asked && element("lecture-voice").checked) {
    voice.start([asked.opening, ...asked.questions.map((entry) => entry.q)].filter(Boolean).join(" "));
  }
}

function activePages() {
  return (snapshot?.renderboard.pages ?? []).filter((page) => page.status === "active")
    .sort((first, second) => first.index - second.index || first.pageid - second.pageid);
}

function renderBoard() {
  const pages = activePages();
  let page = pages.find((entry) => entry.pageid === selectedPage) ?? pages[0];
  if (!page) {
    element("page-title").textContent = "文本与文件工作区";
    element("page-abstract").textContent = "在执行计划中阅读 Agent 的回答与交付摘要。";
    element("empty").hidden = false;
    pageRenderer.clear();
    rendered = Promise.resolve();
    renderKey = "";
    element("items").replaceChildren();
    delete element("items").dataset.key;
    element("pages").replaceChildren();
    delete element("pages").dataset.key;
    for (const name of ["previous", "next", "latest"]) element(name).disabled = true;
    return;
  }
  element("latest").disabled = false;
  selectedPage = page.pageid;
  const optionsKey = JSON.stringify(pages.map((entry) => [entry.pageid, entry.title]));
  if (element("pages").dataset.key !== optionsKey) {
    element("pages").replaceChildren(...pages.map((entry) => new Option(`${entry.index + 1}. ${entry.title || "Page"}`, entry.pageid)));
    element("pages").dataset.key = optionsKey;
  }
  element("pages").value = selectedPage;
  const index = pages.indexOf(page);
  element("previous").disabled = index <= 0;
  element("next").disabled = index >= pages.length - 1;
  element("page-title").textContent = page.title || `Page ${page.pageid}`;
  element("page-abstract").textContent = page.abstract;
  const items = snapshot.items.filter((item) => item.pageid === selectedPage);
  if (preview && !items.some((item) => item.id === preview.id
      && item.revisions.some((revision) => revision.revision === preview.revision))) preview = undefined;
  const key = `${session.sessionId}:${page.pageid}:${page.state_version}:${JSON.stringify(page.selected_items)}:${preview?.id ?? "latest"}:${preview?.revision ?? ""}`;
  if (key !== renderKey) {
    canvasSpec = page.canvas;
    scaleCanvas(element("canvas"), canvasSpec);
    if (!page.html) throw new Error(`STATUS 缺少页面内容: ${page.html_path}`);
    rendered = pageRenderer.render({ identity: `${session.sessionId}:${page.pageid}`,
      html: page.html, preview: preview?.content ? preview : undefined,
      assetBase: session.filesUrl,
    }).catch((error) => { if (renderKey === key) { renderKey = ""; notice(error.message); } });
    renderKey = key;
  }
  element("empty").hidden = Boolean(preview) || items.some((item) => !item.deleted && !item.hidden);
  element("revision").textContent = preview ? `预览 rev ${preview.revision}` : `page v${page.state_version}`;
  const itemKey = JSON.stringify(items);
  if (element("items").dataset.key !== itemKey) {
    element("items").replaceChildren(...items.map((item) => {
      const row = document.createElement("div"); row.className = "item";
      const description = document.createElement("div"); description.className = "description";
      description.textContent = `${item.title || item.id} · ${item.deleted ? "Agent 已删除 · " : item.hidden ? "Agent 已隐藏 · " : ""}${item.kind} · 活动 rev ${item.active_revision}`;
      const abstract = document.createElement("small"); abstract.textContent = item.abstract;
      description.append(abstract);
      const revisions = document.createElement("select"); revisions.setAttribute("aria-label", `${item.id} 版本`);
      revisions.replaceChildren(...item.revisions.filter((revision) => !revision.deleted).map((revision) => new Option(`rev ${revision.revision}`, revision.revision)));
      revisions.value = item.deleted ? item.revisions.filter((revision) => !revision.deleted).at(-1)?.revision : item.active_revision;
      const view = document.createElement("button"); view.textContent = "预览";
      view.onclick = () => {
        preview = revisionPreview(item, Number(revisions.value));
        renderBoard();
      };
      const restore = document.createElement("button"); restore.textContent = "恢复版本";
      restore.onclick = async () => {
        restore.disabled = true;
        try {
          const result = item.pageid === null
            ? await session.restoreItem(item.id, Number(revisions.value))
            : await session.renderboard.rollbackItem(item.pageid, item.metadata.item_id, Number(revisions.value));
          preview = undefined;
          await refresh(generation);
          const restored = snapshot.items.find((entry) => entry.id === item.id);
          notice(`Agent 已恢复内容，活动版本为 ${result.activeRevision}${restored?.hidden ? "；Item 保持隐藏，后续显示由 Agent 规划。" : ""}`);
        } catch (error) { notice(error.message); } finally { restore.disabled = false; }
      };
      row.append(description, revisions, view, restore);
      return row;
    }));
    element("items").dataset.key = itemKey;
  }
  return rendered;
}

async function renderStatus() {
  const state = `${snapshot.session.process_state} / ${snapshot.session.run_state}`;
  const requestAnswers = new Map(snapshot.requests
    .filter((request) => request.answer)
    .map((request) => [request.request_id, request.answer]));
  element("plans").replaceChildren(...snapshot.plan_items.map((plan) => {
    const entry = document.createElement("li");
    const states = { pending: "待执行", processing: "执行中", done: "已完成", superseded: "已调整" };
    entry.textContent = plan.title || plan.abstract;
    const answerText = requestAnswers.get(plan.request_id);
    if (answerText && plan.status === "done") {
      const answer = document.createElement("p");
      answer.className = "plan-answer";
      answer.textContent = answerText;
      entry.append(answer);
    }
    const detail = document.createElement("small");
    const dependencies = plan.depends_on;
    detail.textContent = [states[plan.status] ?? plan.status,
      plan.item_ids.length ? `Item ${plan.item_ids.join(", ")}` : "",
      dependencies.length ? `依赖 ${dependencies.join(", ")}` : ""].filter(Boolean).join(" · ");
    entry.append(detail);
    entry.title = plan.abstract;
    entry.dataset.state = plan.status;
    return entry;
  }));
  const active = snapshot.plan_items.filter((plan) => plan.status === "processing");
  const done = snapshot.plan_items.filter((plan) => plan.status === "done").length;
  element("plan-count").textContent = `${done}/${snapshot.plan_items.length}`;
  element("item-count").textContent = snapshot.items.filter((item) => !item.deleted).length;
  const attention = snapshot.plan_items.filter((plan) => plan.error || plan.requires_retry);
  element("progress").textContent = attention.length
    ? `${attention.length} 项需要 Agent 处理`
    : active.length ? active.map((plan) => plan.title).join(" · ")
    : snapshot.session.process_state === "planning" ? "Agent 正在更新计划"
    : `已完成 ${done} 项`;
  if (started && snapshot.session.active_request_id === measuredRequest) {
    if (!firstProgress && ["planning", "processing"].includes(snapshot.session.process_state)) firstProgress = performance.now() - started;
  }
  if (started && !firstVisual && snapshot.plan_items.some((plan) => plan.request_id === measuredRequest && plan.status === "done") && snapshot.items.some((item) => !item.deleted && item.pageid !== null &&
    baselineItems.get(item.id) !== item.active_revision)) firstVisual = performance.now() - started;
  if (started && !firstAnswer && snapshot.requests.some((request) => request.request_id === measuredRequest && request.answer)) firstAnswer = performance.now() - started;
  if (started) element("metrics").textContent = `首状态 ${firstProgress ? `${Math.round(firstProgress)}ms` : "等待中"} · 首画面 ${firstVisual ? `${Math.round(firstVisual)}ms` : "等待中"}${firstAnswer ? ` · 首回答 ${Math.round(firstAnswer)}ms` : ""}`;
  await renderBoard();
  renderQuestion();
  lecture.setOutline(lectureOutline(snapshot), ["planning", "processing"].includes(snapshot.session.process_state));
  // The learner asked for the lecture with a tap, so it starts by itself once a page is ready.
  if (startWhenReady && lecture.outline.length) { startWhenReady = false; lecture.play(); }
  element("state").textContent = state;
}

async function refresh(expected) {
  const current = session;
  if (!current) return;
  const response = await fetch(current.statusUrl, { cache: "no-store" });
  if (expected !== generation) return;
  if (!response.ok) throw new Error(`读取 STATUS 失败 (${response.status})`);
  const text = await response.text();
  if (expected !== generation) return;
  const next = parseStatus(text);
  if (next.status_seq <= observedRevision) { if (!renderKey) renderBoard(); await rendered; return; }
  observedRevision = next.status_seq;
  snapshot = next;
  element("raw-status").textContent = text;
  await renderStatus();
}

async function watch(expected) {
  if (expected !== generation) return;
  try { await refresh(expected); } catch (error) { notice(error.message); }
  if (expected === generation) setTimeout(() => watch(expected), ["planning", "processing"].includes(snapshot?.session.process_state) ? 150 : 750);
}

async function loadHistory() {
  const entries = await client.listSessions();
  const selected = session?.sessionId ?? element("session-history").value;
  element("session-history").replaceChildren(...entries.map((entry) => new Option(
    `${entry.skill ?? entry.title} · ${new Date(entry.createdAt).toLocaleString()} · ${entry.sessionId.slice(0, 8)}`,
    entry.sessionId,
  )));
  if (entries.some((entry) => entry.sessionId === selected)) element("session-history").value = selected;
  element("open-history").disabled = entries.length === 0;
  return entries;
}

async function switchSession(open, message) {
  element("create").disabled = true;
  element("open-history").disabled = true;
  element("send").disabled = true;
  generation += 1;
  element("state").textContent = "initializing";
  try {
    session = await open();
    snapshot = undefined; preview = undefined; observedRevision = -1; renderKey = "";
    selectedPage = 0;
    lecture.pause(); lecture.index = 0; lecture.setOutline([], false);
    startWhenReady = false; shownQuestion = undefined;
    delete element("items").dataset.key;
    delete element("pages").dataset.key;
    started = 0; firstProgress = undefined; firstVisual = undefined; firstAnswer = undefined; measuredRequest = undefined;
    element("metrics").textContent = "等待下一条委托";
    element("identity").textContent = session.sessionId;
    const location = new URL(window.location.href);
    location.searchParams.set("session", session.sessionId);
    history.replaceState(null, "", location);
    try { localStorage.setItem(storageKey, session.sessionId); } catch {}
    await refresh(generation);
    await loadHistory();
    notice(message);
  } catch (error) { notice(error.message); } finally {
    element("create").disabled = false;
    element("open-history").disabled = !element("session-history").options.length;
    element("send").disabled = !session;
    watch(generation);
  }
}

element("create").onclick = () => switchSession(() => client.createSession({
  skill: element("skill").value || undefined, agentType: element("agent-type").value,
}), "Session 已创建；画板由 Agent 初始化。");
element("open-history").onclick = () => switchSession(
  () => client.openSession(element("session-history").value), "历史 Session 已打开，可继续委托。",
);
element("refresh-history").onclick = async () => {
  try { await loadHistory(); } catch (error) { notice(error.message); }
};

async function delegate(goal) {
  if (!session || !goal || element("send").disabled) return false;
  const submittedAt = performance.now();
  const baseline = new Map((snapshot?.items ?? []).map((item) => [item.id, item.active_revision]));
  try {
    const result = await session.delegate(goal);
    started = submittedAt; firstProgress = undefined; firstVisual = undefined; firstAnswer = undefined;
    measuredRequest = result.delegationId; baselineItems = baseline;
    notice(`委托已接收 ${result.delegationId} · ${Math.round(performance.now() - submittedAt)}ms`);
    await refresh(generation);
    return true;
  } catch (error) { notice(error.message); return false; }
}

// The next lecture request includes the text of the learner's handout.
const reader = materialReader({ endpoint: new URL("./upload", import.meta.url).href });
let material = null;
function showMaterial(note) {
  element("material-pick").hidden = Boolean(material);
  element("material-drop").hidden = !material;
  element("goal").required = !material;
  element("material-note").textContent = note ?? (!material ? "" : [
    material.name, material.pages === null ? "" : `${material.pages} 页`,
    `${material.text.length} 字`,
    material.ocrPages ? `其中 ${material.ocrPages} 页是识别出来的，可能有错字` : "",
    material.truncated ? "太长，只读了前面一部分" : "",
  ].filter(Boolean).join(" · "));
}
reader.probe().then((offered) => {
  element("material-file").accept = reader.accept;
  element("material-pick").title = `支持 ${reader.accept.split(",").join("、")} 讲义`;
  element("material").hidden = !offered;
});
element("material-pick").onclick = () => element("material-file").click();
element("material-file").onchange = async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  element("material-pick").disabled = true;
  const scan = /\.pdf$/i.test(file.name) ? "，扫描件要多等一会儿" : "";
  showMaterial(`正在读《${file.name}》${scan}…`);
  try { material = await reader.read(file); showMaterial(); }
  catch (error) { material = null; showMaterial(error.message); }
  finally { element("material-pick").disabled = false; }
};
element("material-drop").onclick = () => { material = null; showMaterial(); };

element("delegation").onsubmit = async (event) => {
  event.preventDefault();
  voice.unlock();
  const sent = material;
  if (!await delegate(withMaterial(element("goal").value.trim(), sent)) || !sent) return;
  // The material went with this request; later requests in the session build on it.
  if (material === sent) material = null;
  showMaterial(`《${sent.name}》已交给这堂课。`);
};

element("quick").onsubmit = async (event) => {
  event.preventDefault(); element("quick-send").disabled = true; element("quick-output").textContent = "";
  const begin = performance.now(); let first;
  try {
    await client.quickSession(element("quick-goal").value, { onEvent: (message) => {
      if (message.type === "text_delta") {
        first ??= performance.now() - begin;
        element("quick-output").textContent += message.data?.text ?? "";
      }
      if (message.type === "completed") element("quick-output").textContent = message.output;
    } });
    notice(`即时请求首增量 ${Math.round(first ?? performance.now() - begin)}ms`);
  } catch (error) { notice(error.message); } finally { element("quick-send").disabled = false; }
};

element("pages").onchange = () => { selectedPage = Number(element("pages").value); preview = undefined; browse(); };
for (const [name, delta] of [["previous", -1], ["next", 1]]) element(name).onclick = () => {
  const pages = activePages(); const index = pages.findIndex((page) => page.pageid === selectedPage);
  selectedPage = pages[index + delta]?.pageid ?? selectedPage; preview = undefined; browse();
};
element("latest").onclick = () => { preview = undefined; browse(); };
element("lecture-play").onclick = () => {
  voice.unlock();
  if (lecture.playing) lecture.pause(); else lecture.play();
};
// A quiz page reports the choice the learner picked; the lecture is waiting for it.
addEventListener("message", (event) => {
  const message = event.data;
  if (event.source === element("canvas").contentWindow && message?.type === "interax-component-event"
      && message.topic === CHOICE_TOPIC) lecture.choose(message.payload?.option);
});
element("lecture-back").onclick = () => lecture.seek(-1);
element("lecture-forward").onclick = () => lecture.seek(1);
element("lecture-voice").onchange = () => {
  voice.spoken = element("lecture-voice").checked;
  if (!voice.spoken) voice.stop();
};
for (const tab of document.querySelectorAll(".panel-tabs button")) tab.onclick = () => {
  document.querySelector("main").dataset.panel = tab.dataset.panel;
  for (const other of document.querySelectorAll(".panel-tabs button")) {
    other.setAttribute("aria-pressed", String(other === tab));
  }
};

try {
  const response = await fetch(`${client.baseUrl}/v1/skills`);
  if (!response.ok) throw new Error(`连接后端失败 (${response.status})`);
  const catalog = await response.json();
  element("skill").replaceChildren(...catalog.skills.map((skill) => new Option(skill.name, skill.name)), new Option("通用 Agent", ""));
  element("connection").textContent = "后端在线 · STATUS 只读观察";
  const entries = await loadHistory();
  let remembered = new URL(window.location.href).searchParams.get("session");
  if (!remembered) {
    try { remembered = localStorage.getItem(storageKey); } catch {}
  }
  if (remembered && entries.some((entry) => entry.sessionId === remembered)) {
    await switchSession(() => client.openSession(remembered), "历史 Session 已恢复，可继续委托。");
  }
} catch (error) { element("connection").textContent = error.message; element("create").disabled = true; }
