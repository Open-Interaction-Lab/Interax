/**
 * The latency panel's view model: the session trace grouped into turns, laid out as a
 * timeline, and one turn's critical path, calls and decisions.
 */

export type Attr = number | string | boolean | null;

/** One trace event as the server sends it; times are server Unix seconds. */
export interface TraceEvent {
  id: number;
  turn: number | null;
  track: string;
  kind: string;
  start: number;
  end: number | null;
  attrs: Record<string, Attr>;
}

export interface TraceMessage {
  type: "turn-debug";
  kind: "trace";
  events: TraceEvent[];
}

export interface TurnBlock {
  turn: number;
  kind: "user" | "announcement";
  start: number;
  end: number;
}

export interface TimelineItem {
  id: number;
  turn: number | null;
  /** Pixels from the timeline's origin. */
  left: number;
  /** Null for an instant, drawn as a mark. */
  width: number | null;
  color: string;
  title: string;
}

export interface Timeline {
  origin: number;
  width: number;
  blocks: { turn: number; kind: TurnBlock["kind"]; left: number; width: number; label: string }[];
  rows: { name: string; items: TimelineItem[] }[];
}

export interface PathSegment {
  name: string;
  ms: number;
  color: string;
  /** What the segment measures, shown on hover. */
  help: string;
  /** Shown after the duration, e.g. the LLM's actual first-token time. */
  note?: string;
}

export interface CriticalPath {
  segments: PathSegment[];
  /**
   * User stop (or the announcement's request) to the answer's first audio leaving the server;
   * on a turn that called a tool, the answer is what the bot said after it.
   */
  totalMs: number | null;
  /** The same to the bot's first audio, a tool turn's filler. */
  firstSoundMs: number | null;
  /** Whether the reply called a tool, and whether a barge-in cancelled that call. */
  toolCall: boolean;
  toolCancelled: boolean;
  /** The browser's wait for its jitter buffer; the network before it is not measured. */
  browserMs: number | null;
  /** How a speculative reply went, e.g. "投机提前 1.2 s，已沿用". */
  speculation: string | null;
  /** The memory recall drawn as a segment, if any. */
  recallId: number | null;
}

/** One stage of the detail's bar; `left` and `width` are percent of the bar. */
export interface StageBar {
  label: string;
  help: string;
  ms: number;
  color: string;
  left: number;
  width: number;
}

export interface CallRow {
  id: number;
  component: string;
  name: string;
  /** From the turn's start. */
  offsetMs: number;
  ms: number | null;
  detail: string;
}

// Older turns and events are dropped beyond these, as on the server.
export const MAX_TURNS = 20;
export const MAX_EVENTS = 5000;
const OTHER_COLOR = "#8a8984";
const BROWSER_COLOR = "#5b6b7a";

export const TRACKS: { track: string; name: string; color: string }[] = [
  { track: "turn", name: "轮次", color: "#2a78d6" },
  { track: "asr", name: "ASR", color: "#1baf7a" },
  { track: "voxturn", name: "VoxTurn", color: "#eb6834" },
  { track: "memory", name: "记忆", color: "#0f9bb3" },
  { track: "llm", name: "LLM", color: "#6250d6" },
  { track: "tts", name: "TTS", color: "#e87ba4" },
  { track: "output", name: "播放", color: "#c2410c" },
  { track: "search", name: "搜索", color: "#3f8f3a" },
  { track: "intent", name: "意图准备", color: "#329b78" },
  { track: "delegation", name: "委托", color: "#eda100" },
  { track: "browser", name: "浏览器", color: BROWSER_COLOR },
];
const TRACK_NAMES = new Map(TRACKS.map((t) => [t.track, t.name]));
const TRACK_COLORS = new Map(TRACKS.map((t) => [t.track, t.color]));

// Fixed per segment, so a segment keeps its color from turn to turn.
const SEGMENT_COLORS: Record<string, string> = {
  "VAD 等静音": "#2a78d6",
  "ASR 定稿": "#1baf7a",
  判停等待: "#eb6834",
  记忆召回: "#0f9bb3",
  决定调用工具: "#8f6fd8",
  搜索: "#3f8f3a",
  后台消息: "#eda100",
  工具执行: "#a8a29e",
  等填充句播完: "#d6a3bd",
  "LLM 首字": "#6250d6",
  凑第一句: "#b08900",
  "TTS 首包": "#e87ba4",
  发送: "#c2410c",
};

// The tool call's segment on the critical path, by the traced function name.
const TOOL_SEGMENTS: Record<string, string> = { web_search: "搜索", send_message: "后台消息", get_task: "查询任务", cancel_task: "取消任务", create_job: "创建备忘录", update_job: "更新备忘录", get_job: "读取备忘录" };

const SEGMENT_HELP: Record<string, string> = {
  "VAD 等静音": "说完最后一个字后，VAD 要连续静音这么久（vad_stop_secs）才认定停了",
  "ASR 定稿": "VAD 停下到 ASR 给出这句话的最终文字",
  判停等待:
    "ASR 定稿到判定这一轮说完。判停模型判没说完时会先等：VoxTurn 按重判间隔再问，一直不过阈值就等到上限；SmartTurn 按词法规则保持或等到上限。括号里是这段时间问 VoxTurn 的次数",
  记忆召回: "判定说完时还没做完的记忆召回，只算判停之后剩下的部分；更早做完的见下方记忆一行",
  决定调用工具:
    "上一段结束到 LLM 给出完整的工具调用：首字加上写出工具参数（搜索词、委托目标）的时间。填充句随即开始合成",
  搜索: "调用 DeepSeek Search API 到拿到结果，和填充句同时进行",
  后台消息: "向 A2A Agent 发送消息，返回 Task 或直接回复；工具执行可能与语音重叠",
  工具执行: "工具从开始到返回结果，和填充句同时进行",
  等填充句播完:
    "工具结果送回后，等填充句播完才发出第二次 LLM 请求（Pipecat 在机器人说话时推迟这次请求）",
  "LLM 首字":
    "上一段结束后还要等多久出第一个 token。和这次请求实际的首字耗时不同时（投机请求提前发出，或请求晚于上一段才发出），括号里是实际值",
  凑第一句: "第一个 token 到第一整句交给 TTS：TTS 按句合成，要等 LLM 写到句末标点",
  "TTS 首包": "第一句交给 TTS 到收到第一包音频",
  发送: "第一包音频到开始发往浏览器",
  其余: "没归到以上各段的时间",
  浏览器起播: "浏览器收到音频后攒够缓冲才开始播放；之前的网络传输时间没有测",
};

const KIND_NAMES: Record<string, string> = {
  "turn.user_started": "用户开口",
  "turn.user_stopped": "判停结束",
  "turn.announcement": "播报轮",
  "turn.eot": "判停决定",
  "turn.barge_in": "打断门决定",
  "asr.open": "开段",
  "asr.interim": "中间结果",
  "asr.commit": "提交",
  "asr.final": "定稿",
  "voxturn.eot": "判停",
  "voxturn.recheck": "重问",
  "voxturn.barge": "打断门",
  "memory.recall": "召回",
  "memory.write_queue": "写入排队",
  "memory.write": "写入",
  "llm.request": "请求",
  "llm.function_call": "函数调用",
  "search.query": "搜索",
  "tts.sentence": "一句",
  "output.bot_started": "开始说话",
  "output.bot_stopped": "停止说话",
  "intent.request": "意图模型请求",
  "intent.compact": "压缩历史",
  "intent.report": "汇报准备成果",
  "intent.archive": "归档准备任务",
  "intent.decision": "意图判断",
  "intent.submit": "提交准备",
  "intent.deferred": "等待主模型工具完成",
  "intent.failed": "准备失败",
  "delegation.submit": "提交委托",
  "delegation.status": "状态变化",
  "delegation.progress": "写入进度",
  "delegation.announce": "里程碑播报",
  "browser.playback_started": "起播",
  "browser.underrun": "欠载",
};

const ATTR_NAMES: Record<string, string> = {
  num_chars: "字数",
  vad_stop_secs: "VAD 静音 s",
  p_eot: "P(说完)",
  p_interrupt: "P(打断)",
  state4: "状态",
  invalid: "P(非语音)",
  interrupts: "判为打断",
  ok: "成功",
  route: "分流",
  outcome: "结局",
  num_facts: "事实",
  num_notes: "条数",
  num_stored: "存入",
  purpose: "用途",
  first_token_ms: "首字 ms",
  prompt_tokens: "输入",
  cached_tokens: "缓存命中",
  completion_tokens: "输出",
  function: "函数",
  cancelled: "取消",
  first_audio_ms: "首包 ms",
  audio_s: "音频 s",
  num_done_items: "新完成",
  finished: "有委托结束",
  num_polls: "轮询次数",
  fetch_ms: "平均拉取 ms",
  num_bytes: "文档字节",
  num_results: "结果条数",
  milestone: "里程碑",
  num_milestones: "里程碑数",
  wait_ms: "等待 ms",
  count: "次数",
  gap_ms: "断流 ms",
  lead_ms: "缓冲 ms",
};
// Shown even when the service did not return them, as 未返回 rather than 0.
const ALWAYS_SHOWN = new Set([
  "first_token_ms",
  "prompt_tokens",
  "cached_tokens",
  "completion_tokens",
]);

const DECISIONS: Record<string, string> = {
  end: "结束",
  wait_cap: "等静音上限",
  question_end: "问句结束",
};
const BARGE_RULES: Record<string, string> = {
  backchannel: "附和词",
  backchannel_prefix: "附和词开头",
  stop_word: "停止词",
  chars: "字数",
};

export function isTraceMessage(message: unknown): message is TraceMessage {
  const data = message as Record<string, unknown> | null;
  return data?.type === "turn-debug" && data.kind === "trace" && Array.isArray(data.events);
}

/**
 * `events` with `incoming` merged in by id, in time order, keeping the last MAX_EVENTS
 * events and of those the last MAX_TURNS turns.
 */
export function mergeEvents(events: TraceEvent[], incoming: TraceEvent[]): TraceEvent[] {
  const byId = new Map(events.map((e) => [e.id, e]));
  for (const event of incoming) byId.set(event.id, event);
  const ids = [...byId.keys()].sort((a, b) => b - a);
  const firstKept = ids[MAX_EVENTS - 1] ?? Number.NEGATIVE_INFINITY;
  const merged = [...byId.values()]
    .filter((e) => e.id >= firstKept)
    .sort((a, b) => a.start - b.start || a.id - b.id);
  const turns = [...new Set(merged.flatMap((e) => (e.turn === null ? [] : [e.turn])))].sort(
    (a, b) => a - b,
  );
  if (turns.length <= MAX_TURNS) return merged;
  const oldest = turns[turns.length - MAX_TURNS];
  const since = Math.min(...merged.filter((e) => e.turn === oldest).map((e) => e.start));
  return merged.filter((e) => (e.turn === null ? e.start >= since : e.turn >= oldest));
}

/** Each turn's span: from its opening event until the bot stopped, or the next turn began. */
export function turnBlocks(events: TraceEvent[]): TurnBlock[] {
  const opens = events.filter(
    (e) =>
      e.track === "turn" &&
      e.turn !== null &&
      (e.kind === "user_started" || e.kind === "announcement"),
  );
  return opens.map((open, i) => {
    const next = opens[i + 1]?.start ?? Number.POSITIVE_INFINITY;
    const own = events.filter((e) => e.turn === open.turn && e.start < next);
    const stopped = own.filter((e) => e.kind === "bot_stopped").at(-1)?.start;
    const last = Math.max(...own.map((e) => Math.min(e.end ?? e.start, next)));
    return {
      turn: open.turn as number,
      kind: open.kind === "announcement" ? "announcement" : "user",
      start: open.start,
      end: Math.max(open.start, stopped ?? last),
    };
  });
}

/** The session timeline at `pxPerSecond`: turn blocks behind one row of events per track. */
export function timeline(events: TraceEvent[], pxPerSecond: number): Timeline {
  const origin = events.length ? Math.min(...events.map((e) => e.start)) : 0;
  const x = (t: number) => (t - origin) * pxPerSecond;
  const rows = TRACKS.map(({ name }) => ({ name, items: [] as TimelineItem[] }));
  const rowOf = new Map(TRACKS.map((t, i) => [t.track, rows[i].items]));
  // Paired instants drawn as one bar: user speaking, bot speaking.
  const opened = new Map<string, TraceEvent>();
  const botStarted = new Map<number | null, TraceEvent>();
  for (const event of events) {
    const items = rowOf.get(event.track);
    if (!items) continue;
    const color = TRACK_COLORS.get(event.track) ?? OTHER_COLOR;
    let start = event.start;
    let end = event.end;
    if (event.kind === "user_started" || event.kind === "bot_started") {
      opened.set(event.track, event);
      if (event.kind === "bot_started") botStarted.set(event.turn, event);
      continue;
    }
    if (event.kind === "user_stopped" || event.kind === "bot_stopped") {
      const open = opened.get(event.track);
      opened.delete(event.track);
      if (open) start = open.start;
      end = event.start;
    }
    if (event.kind === "playback_started") {
      // The browser reports a duration only; it is drawn from the bot's first audio.
      const sent = botStarted.get(event.turn);
      start = sent?.start ?? event.start;
      end = start + Number(event.attrs.wait_ms ?? 0) / 1000;
    }
    items.push({
      id: event.id,
      turn: event.turn,
      left: x(start),
      width: end === null ? null : Math.max(2, x(end) - x(start)),
      color,
      title: describe(event),
    });
  }
  const blocks = turnBlocks(events).map((block) => {
    const total = criticalPath(events, block.turn).totalMs;
    const name =
      block.kind === "announcement" ? `第 ${block.turn} 轮 · 播报` : `第 ${block.turn} 轮`;
    return {
      turn: block.turn,
      kind: block.kind,
      left: x(block.start),
      width: Math.max(4, x(block.end) - x(block.start)),
      label: total === null ? name : `${name} · ${formatMs(total)}`,
    };
  });
  const lastEnd = Math.max(origin, ...events.map((e) => e.end ?? e.start));
  return { origin, width: x(lastEnd) + 40, blocks, rows };
}

/** One line naming an event, its duration and its attributes. */
export function describe(event: TraceEvent): string {
  const name = KIND_NAMES[`${event.track}.${event.kind}`] ?? `${event.track}.${event.kind}`;
  const parts = [`${TRACK_NAMES.get(event.track) ?? event.track} ${name}`];
  if (event.end !== null) parts.push(formatMs((event.end - event.start) * 1000));
  for (const [key, value] of Object.entries(event.attrs)) {
    if (value === null && !ALWAYS_SHOWN.has(key)) continue;
    parts.push(`${ATTR_NAMES[key] ?? key} ${formatAttr(value)}`);
  }
  return parts.join(" · ");
}

/**
 * The turn's critical path. A user turn runs from the user's last word: VAD silence, ASR
 * final, end-of-turn wait, memory recall, LLM first token, first sentence, TTS first audio and
 * sending; an announcement turn starts at its LLM request. A reply that called a tool goes
 * instead through the call (deciding on it, then the search or submission, while the filler is
 * spoken), the wait for the filler to end, and the rerun's first token, first sentence, first
 * audio and sending; without a rerun the filler is the answer. What is left of the total is
 * "其余".
 */
export function criticalPath(events: TraceEvent[], turn: number): CriticalPath {
  const own = events.filter((e) => e.turn === turn);
  const find = (track: string, kind: string, after = Number.NEGATIVE_INFINITY) =>
    own.find((e) => e.track === track && e.kind === kind && e.start >= after);
  const requests = own.filter((e) => e.track === "llm" && e.kind === "request");
  const segments: PathSegment[] = [];
  const add = (name: string, seconds: number, colorOf = name, note?: string) =>
    segments.push({
      name,
      ms: Math.max(0, seconds * 1000),
      color: SEGMENT_COLORS[colorOf] ?? OTHER_COLOR,
      help: SEGMENT_HELP[colorOf] ?? "",
      note,
    });
  let speculation: string | null = null;
  let recallId: number | null = null;
  const empty = (toolCall = false): CriticalPath => ({
    segments,
    totalMs: null,
    firstSoundMs: null,
    toolCall,
    toolCancelled: false,
    browserMs: null,
    speculation,
    recallId,
  });
  let from: number;
  let cursor: number;

  const started = find("turn", "user_started");
  const stopped = find("turn", "user_stopped");
  if (started && stopped) {
    // ASR and VoxTurn events of an utterance begun while the bot spoke carry the earlier turn.
    const before = (track: string, kind: string) =>
      events.filter(
        (e) =>
          e.track === track &&
          e.kind === kind &&
          e.start <= stopped.start &&
          e.start >= started.start - 10,
      );
    const commit = before("asr", "commit").at(-1);
    const commitAt = commit?.start ?? stopped.start;
    const final = before("asr", "final")
      .filter((e) => e.start >= commitAt - 0.05)
      .at(-1);
    const finalAt = Math.max(final?.start ?? commitAt, commitAt);
    from = commitAt - Number(commit?.attrs.vad_stop_secs ?? 0);
    add("VAD 等静音", commitAt - from);
    add("ASR 定稿", finalAt - commitAt);
    const calls = events.filter(
      (e) =>
        e.track === "voxturn" &&
        (e.kind === "eot" || e.kind === "recheck") &&
        e.start >= from &&
        e.start <= stopped.start,
    ).length;
    add(
      calls ? `判停等待（VoxTurn ${calls} 次）` : "判停等待",
      stopped.start - finalAt,
      "判停等待",
    );
    cursor = stopped.start;
  } else {
    const request = requests[0];
    if (!request) return empty();
    from = cursor = request.start;
  }

  let sentence = find("tts", "sentence", cursor - 0.05);
  const call = own.find(
    (e) => e.track === "llm" && e.kind === "function_call" && e.end !== null && e.start >= from,
  );
  const answered = requests.filter(
    (e) =>
      e.attrs.outcome !== "withdrawn" &&
      (call ? e.start <= call.start : !sentence || e.start <= sentence.start),
  );
  let request = answered.at(-1);
  const withdrawn = requests.find(
    (e) => e.attrs.purpose === "speculative" && e.attrs.outcome === "withdrawn",
  );
  if (request?.attrs.purpose === "speculative" && stopped) {
    speculation = `${speculationLead(stopped.start - request.start)}，已沿用`;
  } else if (withdrawn && stopped) {
    speculation = `${speculationLead(stopped.start - withdrawn.start)}，已撤掉`;
  }
  if (stopped) {
    // The recall still running when the turn ended; one that started earlier counts its tail.
    const recall = own
      .filter(
        (e) =>
          e.kind === "recall" &&
          e.end !== null &&
          e.end > cursor &&
          (!request || e.end <= request.start + 0.01),
      )
      .at(-1);
    if (recall?.end) {
      add("记忆召回", recall.end - cursor);
      cursor = recall.end;
      recallId = recall.id;
    }
  }
  const firstSound = find("output", "bot_started", from);
  if (call?.end) {
    add("决定调用工具", call.start - cursor);
    cursor = Math.max(cursor, call.start);
    // Without a rerun (an accepted delegation, a cancelled call) the filler is the whole reply,
    // so a tool still running when it started speaking counts only up to then.
    request = requests.find((e) => e.attrs.purpose === "tool_rerun" && e.start >= call.start);
    const toolEnd = request || !firstSound ? call.end : Math.min(call.end, firstSound.start);
    const toolMs = (call.end - call.start) * 1000;
    const note = toolEnd < call.end ? `实际 ${formatMs(toolMs)}` : undefined;
    const tool = TOOL_SEGMENTS[String(call.attrs.function)] ?? "工具执行";
    add(tool, toolEnd - cursor, tool, note);
    cursor = Math.max(cursor, toolEnd);
    sentence = request ? find("tts", "sentence", request.start) : undefined;
    if (request && request.start - cursor >= 0.001) add("等填充句播完", request.start - cursor);
    if (request) cursor = Math.max(cursor, request.start);
  }
  const firstTokenMs = request?.attrs.first_token_ms;
  if (request && typeof firstTokenMs === "number") {
    const firstToken = request.start + firstTokenMs / 1000;
    const shownMs = (firstToken - cursor) * 1000;
    const note =
      Math.abs(shownMs - firstTokenMs) >= 10 ? `实际 ${formatMs(firstTokenMs)}` : undefined;
    add("LLM 首字", firstToken - cursor, "LLM 首字", note);
    cursor = Math.max(cursor, firstToken);
  }
  if (sentence) {
    add("凑第一句", sentence.start - cursor);
    const firstAudioMs = sentence.attrs.first_audio_ms;
    if (typeof firstAudioMs === "number") {
      cursor = Math.max(cursor, sentence.start);
      add("TTS 首包", firstAudioMs / 1000);
      cursor += firstAudioMs / 1000;
    }
  }
  // A search always gets a rerun unless cancelled; an accepted delegation never does.
  const rerunPending =
    call && !request && call.attrs.function !== "send_message" && !call.attrs.cancelled;
  const botStarted =
    call && sentence
      ? find("output", "bot_started", sentence.start)
      : rerunPending
        ? undefined
        : firstSound;
  const firstSoundMs = firstSound ? (firstSound.start - from) * 1000 : null;
  if (!botStarted) {
    return { ...empty(Boolean(call)), firstSoundMs, toolCancelled: call?.attrs.cancelled === true };
  }
  if (sentence && typeof sentence.attrs.first_audio_ms === "number")
    add("发送", botStarted.start - cursor);
  const totalMs = (botStarted.start - from) * 1000;
  const restMs = totalMs - segments.reduce((sum, s) => sum + s.ms, 0);
  if (restMs >= 1)
    segments.push({ name: "其余", ms: restMs, color: OTHER_COLOR, help: SEGMENT_HELP.其余 });
  const playback = find("browser", "playback_started", botStarted.start);
  const waitMs = playback?.attrs.wait_ms;
  return {
    segments,
    totalMs,
    firstSoundMs,
    toolCall: Boolean(call),
    toolCancelled: call?.attrs.cancelled === true,
    browserMs: typeof waitMs === "number" ? waitMs : null,
    speculation,
    recallId,
  };
}

/**
 * The detail's total: user stop (or the announcement's request) to the first audio; a turn
 * that called a tool shows it to the filler and to the answer.
 */
export function totalLabel(path: CriticalPath, announcement: boolean): string {
  const lead = announcement ? "开始生成" : "说完";
  if (!path.toolCall) {
    return path.totalMs === null ? "还没出声" : `${lead}到发出首包 ${formatMs(path.totalMs)}`;
  }
  const first =
    path.firstSoundMs === null ? "还没出声" : `${lead}到首次出声 ${formatMs(path.firstSoundMs)}`;
  if (path.toolCancelled) return `${first}（工具调用被打断，没有答案）`;
  const answer = path.totalMs === null ? "答案还没出声" : `到答案出声 ${formatMs(path.totalMs)}`;
  return `${first} · ${answer}（填充句和工具执行同时进行）`;
}

function speculationLead(leadSeconds: number): string {
  if (leadSeconds >= 0.05) return `投机提前 ${leadSeconds.toFixed(1)} s`;
  if (leadSeconds > -0.05) return "投机请求和判停几乎同时发出";
  return `投机请求在判停后 ${formatMs(-leadSeconds * 1000)} 才发出`;
}

/** The turn the detail shows: the pinned one while it is still kept, otherwise the latest. */
export function shownTurn(blocks: TurnBlock[], pinned: number | null): number | null {
  if (pinned !== null && blocks.some((block) => block.turn === pinned)) return pinned;
  return blocks.at(-1)?.turn ?? null;
}

/**
 * The detail's bar: the path's segments, then the browser's wait, labelled as coming after
 * the network time that is not measured.
 */
export function stageBars(path: CriticalPath): StageBar[] {
  const stages = path.segments.map((s) => ({
    ...s,
    label: `${s.name} ${formatMs(s.ms)}${s.note ? `（${s.note}）` : ""}`,
  }));
  if (path.browserMs !== null) {
    const label = `网络（未测） → 浏览器起播 ${formatMs(path.browserMs)}`;
    const help = SEGMENT_HELP.浏览器起播;
    stages.push({ name: "浏览器起播", ms: path.browserMs, color: BROWSER_COLOR, help, label });
  }
  const sum = Math.max(
    stages.reduce((total, stage) => total + stage.ms, 0),
    1,
  );
  let offset = 0;
  return stages.map(({ label, help, ms, color }) => {
    const bar = { label, help, ms, color, left: (offset / sum) * 100, width: (ms / sum) * 100 };
    offset += ms;
    return bar;
  });
}

/** The turn's VoxTurn, memory, LLM, search and TTS calls, in order, timed from the turn's start. */
export function turnCalls(events: TraceEvent[], block: TurnBlock): CallRow[] {
  return events
    .filter(
      (e) =>
        e.turn === block.turn &&
        e.end !== null &&
        ["voxturn", "memory", "llm", "search", "tts"].includes(e.track),
    )
    .map((e) => ({
      id: e.id,
      component: TRACK_NAMES.get(e.track) ?? e.track,
      name: KIND_NAMES[`${e.track}.${e.kind}`] ?? e.kind,
      offsetMs: (e.start - block.start) * 1000,
      ms: e.end === null ? null : (e.end - e.start) * 1000,
      detail: Object.entries(e.attrs)
        .filter(([key, value]) => value !== null || ALWAYS_SHOWN.has(key))
        .map(([key, value]) => `${ATTR_NAMES[key] ?? key} ${formatAttr(value)}`)
        .join(" · "),
    }));
}

/**
 * The turn's memory work. Each recall is paired with the LLM request it fed (the one starting
 * as it ends) to tell whether the reply used it and how much it delayed the reply; the
 * background write of the turn's text follows.
 */
export function turnMemory(events: TraceEvent[], turn: number, path: CriticalPath): string[] {
  const own = events.filter((e) => e.turn === turn);
  const memory = own.filter((e) => e.track === "memory");
  const requests = own.filter((e) => e.track === "llm" && e.kind === "request");
  const stopped = own.find((e) => e.kind === "user_stopped");
  const lines: string[] = [];
  for (const e of memory) {
    if (e.kind !== "recall" || e.end === null) continue;
    const end = e.end;
    const fed = requests.find((r) => r.start >= end - 0.01 && r.start - end < 0.05);
    const used = fed?.attrs.outcome !== "withdrawn";
    const recallMs = (end - e.start) * 1000;
    const parts = [`记忆召回 ${formatMs(recallMs)}`];
    const a = e.attrs;
    if (a.outcome === "ok")
      parts.push(`分流 ${a.route}`, `事实 ${a.num_facts} 条`, `画像 ${a.num_notes} 条`);
    else parts.push(`${a.outcome === "timeout" ? "超时" : "失败"}${used ? "，回复没带记忆" : ""}`);
    const firstTokenMs = fed?.attrs.first_token_ms;
    if (!used) parts.push("所属投机已撤掉，结果未用");
    else if (e.id === path.recallId) parts.push("在关键路径上");
    else if (stopped && end <= stopped.start && fed && typeof firstTokenMs === "number") {
      // The request waited for the recall, so the reply came this much later.
      const lateMs = (fed.start + firstTokenMs / 1000 - stopped.start) * 1000;
      const delayMs = Math.min(recallMs, Math.max(0, lateMs));
      parts.push(
        delayMs >= 1
          ? `和判停同时进行，请求等它做完才发出，回复因此晚 ${formatMs(delayMs)}`
          : "和判停同时进行，没有拖慢回复",
      );
    } else parts.push("不在关键路径上");
    lines.push(parts.join(" · "));
  }
  const queued = memory.find((e) => e.kind === "write_queue" && e.end !== null);
  const wait = queued?.end ? `（之前排队 ${formatMs((queued.end - queued.start) * 1000)}）` : "";
  const write = memory.find((e) => e.kind === "write" && e.end !== null);
  if (write?.end) {
    const result = write.attrs.outcome === "stored" ? `存入 ${write.attrs.num_stored} 条` : "写入失败";
    lines.push(`记忆写入 ${formatMs((write.end - write.start) * 1000)}${wait} · ${result} · 后台进行`);
  } else if (queued) lines.push(`记忆写入进行中${wait} · 后台进行`);
  return lines;
}

/** One line per end-of-turn and barge-in decision of the turn. */
export function turnDecisions(events: TraceEvent[], turn: number): string[] {
  return events
    .filter(
      (e) => e.turn === turn && e.track === "turn" && (e.kind === "eot" || e.kind === "barge_in"),
    )
    .map(decisionLine);
}

export function decisionLine(event: TraceEvent): string {
  const a = event.attrs;
  const fallbackTo = event.kind === "eot" ? "smartturn" : "lexicon";
  const scheme = a.fallback ? `${a.scheme}，回退到 ${fallbackTo}` : a.scheme;
  if (event.kind === "eot") {
    const verdict = a.verdict === "complete" ? "说完了" : "没说完";
    const p = typeof a.probability === "number" ? ` p=${a.probability.toFixed(2)}` : "";
    return `判停（${scheme}）：${verdict}${p} → ${decisionName(a)}`;
  }
  const parts = [a.decision === "interrupt" ? "打断" : "附和"];
  if (a.rule !== "voxturn" && typeof a.rule === "string") parts.push(BARGE_RULES[a.rule] ?? a.rule);
  if (typeof a.p_interrupt === "number") parts.push(`p=${a.p_interrupt.toFixed(2)}`);
  if (typeof a.state === "string") parts.push(`状态 ${a.state}`);
  if (typeof a.num_calls === "number") parts.push(`${a.num_calls} 次调用`);
  if (typeof a.after_ms === "number") parts.push(`开口后 ${Math.round(a.after_ms)} ms`);
  return `打断门（${scheme}）：${parts.join(" · ")}`;
}

function decisionName(a: Record<string, Attr>): string {
  if (a.decision === "end_on_recheck")
    return `重判后结束（判定后 ${Math.round(Number(a.recheck_ms))} ms）`;
  if (a.decision === "hold") return `保持 ${a.hold_s} s`;
  return DECISIONS[String(a.decision)] ?? String(a.decision);
}

export function formatMs(ms: number): string {
  return ms >= 10000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

function formatAttr(value: Attr): string {
  if (value === null) return "未返回";
  if (typeof value === "boolean") return value ? "是" : "否";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2);
  return value;
}
