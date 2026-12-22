import { mountHtmlDisplay } from "./renderable-html-view";
import { mountSettingsPanel } from "./settings-panel";
import { mountVoiceShell } from "./shell/shell-view";
import { element } from "./ui";
import type { VoicePhase } from "./voice-state";

const presets = element<HTMLSelectElement>("preview-state");
const frame = element("preview-frame");
const initial = new URLSearchParams(location.search).get("state");
if (initial && [...presets.options].some(({ value }) => value === initial)) presets.value = initial;

let phase: VoicePhase = "offline";
const shell = mountVoiceShell(element("preview-shell"), {
  onConnect: () => setVoice("listening"),
  onMute: (muted) => shell.setVoice(phase, muted),
  onHangUp: () => setVoice("offline"),
});
const display = mountHtmlDisplay(shell);
mountSettingsPanel().showDefaults({ vad_stop_secs: 0.25 });

const art = element<HTMLTemplateElement>("board-art");
const pages = [
  ["种植概览", "城市里的\n微型森林", "在一块社区空地上，种出乔木、亚乔木和灌木组成的三层树冠。"],
  ["分层选种", "从树冠\n到地被", "按光照和长成后的高度选种，给下层植物留出空间。"],
  ["种植与养护", "种下之后\n的三年", "春秋补植，夏季浇水，定期检查新苗成活情况。"],
].map(([title, heading, description], index) => {
  const copy = art.content.cloneNode(true) as DocumentFragment;
  const headingElement = copy.querySelector("h1")!;
  headingElement.replaceChildren(...heading.split("\n").flatMap((line, at) =>
    at ? [document.createElement("br"), line] : [line]));
  copy.querySelector("p")!.textContent = description;
  const page = document.createElement("template");
  page.content.append(copy);
  return { id: String(index), title, html: page.innerHTML };
});
const snapshots = {
  type: "renderable_html",
  agent: "preview",
  taskId: "sample",
  artifactId: "forest",
  data: { htmlId: "forest", htmlVersion: 1, pages },
};

const { transcript, historyList, newConversation } = shell.elements;
shell.updateTranscript(() => {
  transcript.append(element<HTMLTemplateElement>("sample-transcript").content.cloneNode(true));
});
historyList.append(element<HTMLTemplateElement>("sample-history").content.cloneNode(true));
historyList.addEventListener("click", () => shell.dispatch({ type: "drawerTab", tab: "current" }));
const taskDetail = transcript.querySelector<HTMLButtonElement>("[data-task-detail]")!;
const taskMessage = transcript.querySelector<HTMLElement>("[data-task-message]")!;
taskDetail.onclick = () => {
  taskMessage.hidden = !taskMessage.hidden;
  taskDetail.setAttribute("aria-expanded", String(!taskMessage.hidden));
};
const latency = element("latency-panel");
latency.replaceChildren(element<HTMLTemplateElement>("sample-latency").content.cloneNode(true));
const latencyToggle = element<HTMLButtonElement>("latency-toggle");
latencyToggle.onclick = () => {
  latency.hidden = !latency.hidden;
  latencyToggle.setAttribute("aria-expanded", String(!latency.hidden));
};

function setVoice(next: VoicePhase): void {
  phase = next;
  shell.setVoice(next);
  shell.setAudioLevel(next === "listening" ? 0.45 : 0);
  if (next !== "offline") {
    shell.dispatch({
      type: "subtitle",
      subtitle: { speaker: "user", text: "我们能在社区里种一片小森林吗？", final: true },
    });
    shell.dispatch({
      type: "subtitle",
      subtitle: {
        speaker: "assistant",
        text: "先从本地树种开始，再给不同高度的树留出空间。等乔木长起来，我们就可以在林缘补种耐阴的灌木和地被。",
        final: next !== "speaking",
      },
      activate: next === "speaking",
    });
  }
  shell.dispatch({
    type: "pill", id: "sample", item: next === "offline" ? null : {
      id: "sample", priority: 30, tone: "active", label: "后台正在整理本地树种",
      detail: "整理适合社区绿地的本地树种与光照需求。", targetDrawer: true,
    },
  });
}

function applyPreset(): void {
  const value = presets.value;
  const empty = value === "empty";
  const settings = value === "settings";
  frame.dataset.narrow = String(value === "narrow");
  shell.dispatch({ type: "viewport", width: frame.clientWidth });
  shell.dispatch({ type: "drawer", mode: "closed" });
  shell.dispatch({ type: "drawerTab", tab: "current" });
  shell.dispatch({ type: "panel", panel: "pagePicker", open: false });
  shell.dispatch({ type: "panel", panel: "settings", open: settings });
  shell.dispatch({ type: "debug", open: settings });
  if (settings) {
    if (latency.hidden) latencyToggle.click();
    if (element("turn-settings").hidden) element("settings-toggle").click();
  }
  shell.dispatch({ type: "toast", toast: settings
    ? { id: "sample", tone: "info", text: "连接中断，正在重试（1 / 3）", dismissible: true }
    : null });
  display.clear();
  if (!empty) display.receive(snapshots);
  if (value === "pinned" || value === "overlay") shell.dispatch({ type: "drawer", mode: value });
  setVoice(empty ? "offline" : value === "speaking" ? "speaking" : "listening");
}

newConversation.onclick = () => {
  presets.value = "empty";
  applyPreset();
};
presets.addEventListener("change", applyPreset);
applyPreset();
