/** UI-only localization. User dialogue and generated pages stay unchanged. */
import { englishSchemeNames } from "./turn-schemes.ts";

const COPY: Record<string, string> = {
  "任务完成": "Task completed",
  "开发者调试": "Developer tools",
  "判停与打断": "Turn detection and interruption",
  "延迟时间轴": "Latency timeline",
  "下次连接时生效。留空使用服务端默认值，地址里的同名参数优先。": "Applies on the next connection. Leave blank for server defaults. Matching URL parameters take precedence.",
  "关闭当前浮层": "Close overlay",
  "会话时间轴和单轮详情": "Session timeline and turn details",
  "工作": "Work", "财务": "Finance", "人际": "Relationships", "健康": "Health",
  "目标": "Goals", "日常": "Daily life", "知识": "Knowledge",
  "应对方式": "Coping style", "表达风格": "Communication style",
  "思维模式": "Thinking style", "喜好与厌恶": "Likes and dislikes",
  "读取对话失败": "Could not load conversation", "读取历史失败": "Could not load history",
  "删除对话失败": "Could not delete conversation", "挂断失败": "Could not end call",
  "新建对话失败": "Could not create conversation", "连接失败": "Connection failed",
  "请求失败": "Request failed", "错误": "Error", "（无标题）": "(Untitled)",
  "对话记录": "Conversation history",
  "设置": "Settings",
  "关闭设置": "Close settings",
  "开始通话": "Start call",
  "结束通话": "End call",
  "用声音开启对话": "Start a conversation with your voice",
  "点下方的麦克风开始。你可以直接提问，也可以请助手把想法画出来。": "Tap the microphone below. Ask a question or have the assistant visualize your ideas.",
  "“帮我把这个想法画成一张图”": "“Turn this idea into a diagram”",
  "“用一张图比较这两个方案”": "“Compare these two options visually”",
  "固定对话记录": "Pin conversation history",
  "取消固定对话记录": "Unpin conversation history",
  "关闭对话记录": "Close conversation history",
  "展开对话记录": "Open conversation history",
  "打开对话记录": "Open conversation history",
  "通话内容会显示在这里。": "Your conversation will appear here.",
  "画板舞台": "Content stage",
  "页面目录": "Page list",
  "直接开口说话…": "Speak whenever you are ready…",
  "你：": "You ",
  "助手：": "Assistant ",
  "关闭提示": "Dismiss notification",
  "后台任务 · 已提交": "Background task · Submitted",
  "提交结果待确认": "Submission unconfirmed",
  "会话诊断记录超过邮件提交上限，反馈内容已保留。": "Session diagnostics exceed the submission limit. Your feedback has been kept.",
  "当前会话记录暂不可用，反馈内容已保留，请稍后重试。": "The current session record is unavailable. Your feedback has been kept. Please try again later.",
  "问题反馈": "Feedback",
  "反馈使用问题": "Report a problem",
  "请描述发生的问题和预期结果。邮件会附上你的账号邮箱，方便我们回复。有当前会话时自动附带会话记录；没有会话也能提交反馈。可用的错误记录会一并附上，不包含录音。": "Describe what happened and what you expected. Your account email is included so we can reply. When a conversation is available, its records are attached automatically. You can also send feedback without a conversation. Available error records are included. Audio is excluded.",
  "遇到了什么问题？可以提供复现步骤。": "What happened? Which steps led to the problem?",
  "发送反馈": "Send feedback",
  "正在发送…": "Sending…",
  "关闭": "Close",
  "反馈已发送，感谢你帮助改进 Interax。": "Feedback sent. Thank you for helping improve Interax.",
  "邮件反馈暂未开放，请稍后再试。": "Email feedback is currently unavailable. Please try again later.",
  "反馈发送失败，填写的内容已保留，请稍后重试。": "Could not send feedback. Your text is preserved. Please try again later.",
  "尝试次数较多，请五分钟后再试。": "Too many attempts. Please wait five minutes before trying again.",
  "问题描述": "Problem description",
  "请勿填写密码、API 密钥或其他敏感信息。": "Please leave out passwords, API keys and other sensitive information.",
  "Interax 语音助手": "Interax Voice Assistant",
  "Interax 基础工作台": "Interax Core Workspace",
  "Interax · 基础工作台": "Interax · Core Workspace",
  "返回工作台": "Back to workspaces",
  "当前对话": "Conversation",
  "对话记录视图": "Conversation views",
  "对话面板": "Conversation panel",
  "对话": "Conversation",
  "收起": "Collapse",
  "收起对话": "Collapse conversation",
  "有新消息": "New messages",
  "未连接": "Offline",
  "连接中": "Connecting",
  "在听": "Listening",
  "聆听中": "Listening",
  "思考中": "Thinking",
  "说话中": "Speaking",
  "在想": "Thinking",
  "在说": "Speaking",
  "已静音": "Muted",
  "历史": "History",
  "历史对话": "Conversation history",
  "关闭历史": "Close history",
  "新对话": "New conversation",
  "静音": "Mute",
  "取消静音": "Unmute",
  "连接": "Connect",
  "继续对话": "Continue conversation",
  "结束": "End",
  "关": "Off",
  "情绪": "Emotion",
  "声纹": "Voiceprint",
  "都开": "Both",
  "录制": "Record",
  "语音记忆": "Voice memory",
  "会话设置": "Session settings",
  "意图推断": "Intent inference",
  "连接前选择，仅对本次连接生效；默认开启": "Choose before connecting. Applies to this connection only. On by default.",
  "参数": "Settings",
  "延迟": "Latency",
  "判停与打断参数": "Turn and interruption settings",
  "还原为默认值": "Reset to defaults",
  "恢复默认": "Reset defaults",
  "恢复默认值": "Reset defaults",
  "还原默认": "Reset defaults",
  "默认值": "Defaults",
  "延迟分析": "Latency analysis",
  "本轮延迟": "Turn latency",
  "关闭延迟面板": "Close latency panel",
  "关闭参数面板": "Close settings panel",
  "跟随最新": "Follow latest",
  "缩小时间轴": "Zoom out",
  "放大时间轴": "Zoom in",
  "还没有轮次": "No turns yet",
  "组件": "Component",
  "调用": "Call",
  "开始": "Start",
  "耗时": "Duration",
  "明细": "Details",
  "关闭错误提示": "Dismiss error",
  "还没有保存的对话": "No saved conversations yet",
  "页面展示区": "Content display",
  "页面预览": "Page preview",
  "切换内容": "Switch content",
  "切换页面": "Switch page",
  "暂停": "Pause",
  "继续": "Resume",
  "翻页": "Pagination",
  "上一页": "Previous page",
  "下一页": "Next page",
  "当前页码": "Page number",
  "这份内容暂时没有页面。": "There are no pages in this content yet.",
  "点\"连接\"，然后直接开口说话": "Select “Connect”, then start speaking",
  "可以随便聊天，也可以请我在右边的白板上做东西，例如：": "Chat freely or ask me to create something on the board, for example,",
  "\"帮我做两页介绍太阳系的幻灯片\"": "“Create two slides introducing the solar system.”",
  "\"把第二页的标题改得更醒目一些\"": "“Make the title on the second page more prominent.”",
  "机器人说话时可以随时打断；不想被听到时点\"静音\"。点\"结束\"后对话会保存， 可以从\"历史\"里接着聊。": "You can interrupt at any time. Select “Mute” to stop microphone input. Select “End” to save the conversation, then continue later from “History”.",
  "提前准备": "Prepare ahead",
  "正在准备": "Preparing",
  "资料已备好": "Materials ready",
  "主对话已接手": "Handed to conversation",
  "准备已停止": "Preparation stopped",
  "准备未完成": "Preparation incomplete",
  "准备未被接收": "Preparation rejected",
  "等待补充信息": "Waiting for input",
  "等待授权": "Waiting for authorization",
  "委托尚未确认": "Delegation unconfirmed",
  "停止尚未确认": "Stop unconfirmed",
  "整理意图": "Assessing intent",
  "先结束或切换对话再删除": "End or switch conversations before deleting",
  "删除": "Delete",
  "事实": "Facts",
  "画像": "Profile",
  "清空全部记忆": "Clear all memories",
  "工作备忘录": "Work memo",
  "交给后台的任务": "Delegated task",
  "执行中": "Working",
  "运行中": "Running",
  "已完成": "Completed",
  "完成": "Completed",
  "搜索中": "Searching",
  "没找到": "No results",
  "失败": "Failed",
  "需要重试": "Retry needed",
  "已取消": "Canceled",
  "已拒绝": "Rejected",
  "未确认": "Unconfirmed",
  "历史记录": "Historical",
  "已提交": "Submitted",
  "已接收": "Received",
  "待执行": "Pending",
  "规划中": "Planning",
  "已调整": "Updated",
  "地址里的 memory_audio 参数优先": "The memory_audio URL parameter takes precedence",
  "地址里的 record 参数优先": "The record URL parameter takes precedence",
  "已标记卡顿": "Audio glitch marked",
  "下次连接时生效；空着的项用服务端配置（灰色提示是默认值）。地址里的同名参数（如": "Applies on the next connection. Empty fields use server defaults shown as placeholders. Matching URL parameters such as",
  "）优先。": ") take precedence.",
  "工作区": "Workspace",
  "从一次对话开始": "Start with a conversation",
  "点击上方“连接”开始语音交互。生成的页面会显示在这里，当前对话可从左侧展开。": "Select “Connect” above to start speaking. Generated pages appear here. Open the conversation from the left rail.",
  "会话时间轴：每行一个组件，色块是轮次，点一轮看详情；鼠标停在详情的色块或图例上看每段的含义。服务端时间；事件不含对话原文。": "Session timeline. Each row is a component. Select a turn to inspect its timing, and hover over segments for details. Times are from the server. Events contain no dialogue text.",
  "录制中": "Recording",
  "未录制": "Not recording",
  "录制失败，未录制": "Recording failed",
  "打断询问间隔 (s)": "Interruption check interval (s)",
  "打断连续次数": "Consecutive interruption checks",
  "本轮用到的记忆": "Memories used this turn",
  "记忆未启用": "Memory disabled",
  "记忆正在加载": "Loading memory",
  "正在清空记忆": "Clearing memory",
  "记忆不可用": "Memory unavailable",
  "还没有记忆": "No memories yet",
  "清空全部记忆？原来的数据会移到服务器的回收区。": "Clear all memories? Existing data will be moved to the server’s recovery area.",
  "清空": "Clear",
  "VAD 开口时长 (s)": "VAD speech start (s)",
  "VAD 静音时长 (s)": "VAD silence (s)",
  "判停阈值": "End-of-turn threshold",
  "静音重判间隔 (s)": "Silence recheck interval (s)",
  "没说完最多等 (s)": "Incomplete turn timeout (s)",
  "打断阈值": "Interruption threshold"
};

interface LanguageOptions {
  title: string;
  roots: string;
  translate: (text: string) => string;
}

export function translateUi(source: string, language: string, translate?: LanguageOptions["translate"]): string {
  if (language !== "en") return source;
  const normalized = source.trim().replace(/\s+/g, " ");
  let translated = COPY[normalized];
  if (!translated) {
    translated = (translate?.(normalized) ?? normalized)
      .replace(/^删除对话"(.*)"(？)?$/, (_, title: string, question: string) => `Delete conversation "${title === "（无标题）" ? "(Untitled)" : title}"${question ? "?" : ""}`)
      .replace(/^今天 (.+)$/, "Today $1")
      .replace(/^(读取对话失败|读取历史失败|删除对话失败|挂断失败|新建对话失败|连接失败|请求失败|错误)：(.*)$/s, (_, prefix: string, detail: string) => `${COPY[prefix]} — ${detail}`)
      .replace(/^完成 ([\d.]+) s$/, "Completed $1 s")
      .replace(/^后台任务 · (.+)$/, (_, state: string) => `Background task · ${COPY[state] || state}`)
      .replace(/^后台预备 · (.+)$/, (_, state: string) => `Background preparation · ${COPY[state] || state}`)
      .replace(/^(未连接|连接中|在听|在想|在说) · 已静音$/, (_, state: string) => `${COPY[state]} · Muted`)
      .replace(/^记忆 · 记忆未启用$/, "Memory · Disabled")
      .replace(/^记忆 · (\d+) 条事实 · (\d+) 条画像(.*)$/, (_, facts: string, notes: string, rest: string) => `Memory · ${facts} facts · ${notes} profile notes${rest.replace(/，本轮用到 (\d+) 条/, ", $1 used this turn").replace(/未认出说话人/g, "Unknown speaker").replace(/说话人 /g, "Speaker ")}`)
      .replace(/^第 (\d+) 轮 · 播报$/, "Turn $1 · Announcement")
      .replace(/^第 (\d+) 轮$/, "Turn $1")
      .replace(/^第 (\d+) 页，共 (\d+) 页，打开页面目录$/, "Page $1 of $2, open page list")
      .replace(/^第 (\d+) 页，共 (\d+) 页$/, "Page $1 of $2");
    if (/^(判停 |语音记忆 |本次会话：)/.test(translated)) {
      translated = englishSchemeNames(translated).replace(/判停 /g, "End of turn ").replace(/打断 /g, "Interruption ").replace(/语音记忆 /g, "Voice memory ").replace(/本次会话：/g, "This session · ").replace(/不可用，已用/g, "unavailable, using").replace(/（加载中，暂用纯文字）/g, " (loading, text only)").replace(/纯文字/g, "text only").replace(/都开/g, "Both").replace(/声纹/g, "Voiceprint").replace(/情绪/g, "Emotion").replace(/关/g, "Off").replace(/静音窗/g, "Silence window").replace(/词典/g, "Lexicon").replace(/录制失败，未录制/g, "Recording failed").replace(/未录制/g, "Not recording").replace(/录制中/g, "Recording");
    }
  }
  translated = translated.split(" · ").map(part => COPY[part] || part
    .replace(/^相关度 ([\d.]+)$/, "Relevance $1")
    .replace(/^说话人 (\d+)$/, "Speaker $1")).join(" · ");
  return source.replace(source.trim(), translated);
}

export function mountLanguage(hasContent: () => boolean, options?: LanguageOptions): (busy: boolean) => void {
  const button = document.querySelector<HTMLButtonElement>("#language-toggle")!;
  let language = localStorage.getItem("interax-ui-language-v2") === "zh" ? "zh" : "en";
  let busy = false;
  const isLocked = () => busy || hasContent();

  function renderButton(): void {
    button.disabled = isLocked();
    const hint = language === "en" ? "Start a new conversation to switch language" : "开启新对话可切换语言";
    const action = language === "en" ? "切换到中文" : "Switch to English";
    button.textContent = language === "en" ? "中文" : "EN";
    button.title = button.disabled ? hint : action;
    button.setAttribute("aria-label", button.title);
  }

  const sources = new WeakMap<Node, { source: string; rendered: string }>();
  const attributes = new WeakMap<Element, Map<string, { source: string; rendered: string }>>();
  const roots = ".history-entry time, .history-delete, .memory-detail, .memory-error, .shell-topbar, .shell-settings, .shell-panel-heading, .shell-drawer-tabs, .shell-drawer-actions, .shell-drawer-title, .shell-scrim, .shell-stage, .shell-dock, .shell-voice, .shell-toast, .shell-status-pill, #shell-pill-detail, .workspace-empty, .workspace-toolbar, .scheme-bar, #turn-settings, #latency-panel, .conversation-panel-heading, .conversation-rail, #conversation-empty, .conversation-empty, .history-header, #history-empty, .html-header, [data-empty], [data-notice], .support-dialog, .memory-toggle, .memory-notice, .memory-heading, .memory-clear, .memory-delete, .state, .card-kicker" + (options ? ", " + options.roots : "");
  const excluded = "script, style, [data-title], [translate=no], .html-nav-label, [data-canvas] iframe, [data-subtitle], #intent-status > div";
  const observer = new MutationObserver((records) => {
    if (button.disabled !== isLocked() || records.some(record => {
      const element = record.target instanceof Element ? record.target : record.target.parentElement;
      return element?.closest(roots) || [...record.addedNodes].some(node => node instanceof Element && (node.matches(roots) || node.querySelector(roots)));
    })) apply();
  });
  const apply = (): void => {
    observer.disconnect();
    const locale = language === "en" ? "en" : "zh-CN";
    if (document.documentElement.lang !== locale) document.documentElement.lang = locale;
    document.title = translateUi(options?.title ?? "Interax · 基础工作台", language, options?.translate);
    renderButton();
    for (const root of document.querySelectorAll(roots)) {
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.parentElement?.closest(excluded) || node.parentElement?.closest("#language-toggle")) continue;
        const current = node.textContent || "";
        const saved = sources.get(node);
        const source = saved?.rendered === current ? saved.source : current;
        const rendered = translateUi(source, language, options?.translate);
        if (rendered !== current) node.textContent = rendered;
        sources.set(node, { source, rendered });
      }
      for (const element of [root, ...root.querySelectorAll("[aria-label], [aria-description], [title], [placeholder]")]) {
        if (element.closest(excluded) || element.id === "language-toggle") continue;
        let saved = attributes.get(element);
        if (!saved) { saved = new Map(); attributes.set(element, saved); }
        for (const name of ["aria-label", "aria-description", "title", "placeholder"]) {
          const current = element.getAttribute(name);
          if (!current) continue;
          const prior = saved.get(name);
          const source = prior?.rendered === current ? prior.source : current;
          const rendered = translateUi(source, language, options?.translate);
          if (rendered !== current) element.setAttribute(name, rendered);
          saved.set(name, { source, rendered });
        }
      }
    }
    observer.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["aria-label", "aria-description", "title", "placeholder"] });
  };
  button.addEventListener("click", () => {
    language = language === "en" ? "zh" : "en";
    localStorage.setItem("interax-ui-language-v2", language);
    apply();
    document.dispatchEvent(new CustomEvent("interax-language-change", { detail: language }));
  });
  apply();
  return (nextBusy) => {
    busy = nextBusy;
    if (button.disabled !== isLocked()) renderButton();
  };
}
