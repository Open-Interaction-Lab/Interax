# Interax Work 浏览器 SDK

[English](README.md) | 中文

Interax Work 原生 HTTP API 的浏览器客户端，适用于独立使用 Interax Work 的 UI 与系统。在 Interax 内，前台通过 [A2A Adapter](../a2a_adapters/README.zh-CN.md) 接入 Interax Work。

HTTP 接口与事件流程见[运行数据流](../../docs/data-flow.zh-CN.md)；本文说明 SDK 的封装方式。

- `interax.js`：ES module，提供 `InteraxClient`、`SessionControl`、`parseStatus`、Page 渲染工具、Item revision 预览与 Quick 增量回调。
- `interax.d.ts`：对应的 TypeScript 类型声明。

客户端只通过 SDK 命令控制 Session，并只读取 `STATUS.md`（`statusUrl` / `status.markdown`）获得 Interax Work 状态。Session 工作区源码、`.interax/state.json` 和 Renderboard 文件属于 Interax Work 私有数据。

## 会话

分别在两个终端运行 `./scripts/start-work.sh` 和 `./scripts/start-demo.sh`。Demo 将 `/interax/` 下的请求转发给 8765 端口的 Work 服务。在采用相同代理的页面中运行以下模块，先在有明确尺寸的容器中放入 `<iframe id="canvas"></iframe>`。

```js
import { InteraxClient, PageRenderer, parseStatus, scaleCanvas } from "/interax/sdk/interax.js";

const client = new InteraxClient({ baseUrl: "/interax" });
const session = await client.createSession({ application: "live-slides" });
await session.delegate("做两页介绍太阳系的幻灯片。");

const frame = document.getElementById("canvas");
const renderer = new PageRenderer(frame);
for (let attempt = 0; attempt < 120; attempt++) {
  const response = await fetch(session.statusUrl, { cache: "no-store" });
  if (!response.ok) throw new Error("STATUS: " + response.status);
  const status = parseStatus(await response.text());
  const page = status.renderboard.pages.find((entry) => entry.status === "active" && entry.html);
  if (page) {
    scaleCanvas(frame, page.canvas);
    await renderer.render({
      identity: `${session.sessionId}:${page.pageid}`,
      html: page.html,
      assetBase: session.filesUrl,
    });
    break;
  }
  await new Promise((resolve) => setTimeout(resolve, 500));
}
```

`delegate()` 在服务端接纳委托后返回。示例轮询 STATUS，等待首页出现，最多尝试约一分钟。持续更新时按 `status.status_seq` 去重并复用同一个渲染器。

若独立开发服务器位于 `http://127.0.0.1:5173`，改用以下命令启动 Work，将前端的实际来源传给 `--origin`。从 `http://127.0.0.1:8765/sdk/interax.js` 导入 SDK，并将 `baseUrl` 设为 `http://127.0.0.1:8765`。启用鉴权时请走代理，令牌留在服务端。

```bash
.venv/bin/python -m interax_work.harness --origin http://127.0.0.1:5173
```

- `createSession({ skill?, application?, agentType? })` 选择持久根类与领域组合。默认 `streaming`；省略选择使用 `default` Application。
- `applications()` 返回部署的 Application 目录。
- `listSessions()` 获取持久历史目录；`openSession(id)` 重新加载原 Agent 与工作区。
- `session(id)` 构造已有 Session 的控制句柄。
- `delegate(goal)` 返回 `{ delegationId }`，对应 STATUS 的 `requests` 条目。
- `restoreItem(itemId, revision)` 恢复任意 Item 的局部 revision。
- `renderboard.rollbackItem(pageId, itemId, revision)` 保留给显式指定 Page 的旧调用。
- `fileUrl(path)` 生成已登记文件的只读诊断地址。
- `close()` 释放运行资源，保留工作区与历史。
- `quickSession(goal, { application?, onEvent?, signal? })` 执行无持久上下文的单次流式请求，返回最终文本。

## STATUS

`parseStatus(text)` 校验七区块、重复区块与 `schema_version=3`。客户端从 `session.statusUrl` 获取 Markdown，解析后的 `status` 包含：

- `status.status_seq` 用于轮询去重。
- `status.requests[]` 提供完整委托历史与 `answer`。
- `status.plan_items[]` 提供计划、依赖与执行状态。
- `status.configuration[]` 提供可读配置。
- `status.items[]` 提供所有内容 Item 及全部局部 revision。
- `status.actions[]` 提供按序操作记录。
- `status.renderboard.pages[]` 提供完整页面 HTML、画布与 Page 状态。

`revisionPreview(item, revision)` 返回一个 Item 的历史预览。它校验 revision 身份，不修改 Interax Work 状态。用户确认后调用 `restoreItem()`，Interax Work 追加新 revision。

返回字段固定为 `id`、`item_id`、`pageid`、`revision`、`title`、`abstract`、`content`、`hidden`、`deleted`、`bounds`、`z_index`、`auto_focus`。`revision` 是所选 Item 的局部版本号，不是 Session 状态序号。

## Page 渲染

Page HTML 自带 `interax-page-items` 元数据。SDK 负责解析、局部预览和安全换帧，客户端不需要自己解析 HTML。

```js
import { PageRenderer, parsePageHtml, preparePageUpdate, revisionPreview, scaleCanvas } from "./interax.js";

const page = status.renderboard.pages.find((entry) => entry.pageid === selectedPage);
const state = parsePageHtml(page.html);
scaleCanvas(frame, state.canvas);

const renderer = new PageRenderer(frame);
await renderer.render({
  identity: page.pageid,
  html: page.html,
  assetBase: session.filesUrl,
});

const preview = revisionPreview(item, previousRevision);
await renderer.render({
  identity: `${page.pageid}:preview:${item.id}`,
  html: page.html,
  preview,
  assetBase: session.filesUrl,
});
```

- `parsePageHtml(html)` 返回 `{ page_id, canvas, items, signature }`，并校验 Item 身份、revision、显隐、层级与可选的 bounds。
- `preparePageUpdate(html, preview?)` 返回应用预览后的 Page 状态。预览只替换目标 Item，并保留其他 Item 的显隐、层级与交互状态。
- `PageRenderer(frame, { timeoutMs? })` 校验真实 `HTMLIFrameElement`。`render({ identity, html, preview?, assetBase? })` 在 Page identity 或页面壳签名变化时切换 `srcdoc`，随后发送 `interax-page-update` 并等待带本次 token 的 `interax-page-updated`。默认超时 `5000 ms`。未变化组件保留 iframe 和内部交互状态。
- `assetBase` 是 Page 中相对资源地址的解析基准，通常传 `session.filesUrl`。SDK 向 Page 与嵌套 Item iframe 注入 `<base href>`，所以视频 Item 可以引用 `renderboard/assets/...`，不需要在组件里拼接宿主地址。
- 带 `download` 的 Item 链接通过 Page 与 SDK 转交宿主下载；SDK 只接受当前 `assetBase` 下的同源文件，隔离 iframe 不直接触发跨源下载。
- 等待最近一次 `render()` 完成后再显示终态。同一个 Page 壳的多次更新共享正在进行的加载，只有最新的更新等待对应 token 的确认。切换文档或调用 `clear()` 后，已被取代的调用正常结束。当前加载失败或更新超时时，Promise 会被拒绝，可以重试。
- `clear()` 释放文档、资源基址和待处理的事件监听器。
- `scaleCanvas(frame, canvas)` 根据父容器计算整体等比缩放。`canvas=null` 时清除固定尺寸。

Page 的 `pageid` 是数字，Item 身份是 `renderboard:<pageid>:<item_id>`。恢复接口只接收 Item 身份与本 Item 的局部 revision；Page 不提供独立 revision 恢复。

## Quick 流

`createSession` 等命令接收 `{ signal }`。SDK 对 Quick 使用流式 UTF-8 解码，支持任意网络分块与最后一行无换行。`onEvent` 收到：

```json
{"type":"text_delta","data":{"text":"太阳系"}}
{"type":"tool_called","data":{"item_type":"tool_call_item","tool_name":"read_file"}}
{"type":"completed","output":"最终回答"}
{"type":"error","message":"Quick request failed"}
```

流在 `completed` 前结束会抛 `InteraxError("Quick stream ended before completion", 502)`。HTTP 失败保留状态码；流中的 `error` 事件同样映射为 `502`。

Interax Work 通过 `/sdk/interax.js` 分发模块。API 凭据保留在部署端 `interax.toml`；访问令牌由宿主代理保存。
