# Interax Work A2A Adapter

[English](README.md) | 中文

把 Interax Work 包装成标准的 [A2A 1.0](https://a2a-protocol.org/v1.0.0/specification/) Agent 服务。任何 A2A 客户端（官方 SDK、A2A Inspector、其他 Agent）都可以通过标准的 Message、Task、Artifact 和 SSE 让 Interax Work 根据当前应用的能力生成课件、网页或文件，在执行途中追加要求，或者取消任务。

```mermaid
flowchart LR
    Client["A2A 客户端"] -- "JSON-RPC / SSE" --> Adapter["A2A Adapter"]
    Adapter -- "提交委托" --> Service["SessionService"]
    Service --> Agent["Agent 规划与执行"]
    Agent -- "持久化运行状态" --> Service
    Service -. "读取结构化状态" .-> Adapter
    Adapter <--> DB[("SQLite<br/>Task 快照 / Artifact / ID 映射 / 消息去重")]
```

**在系统中的位置**：Interax Work 由两部分组成。`src/interax_work/` 专注于**能力**，负责规划、执行工具、生成内容和维护 Session；`src/a2a_adapters/` 专注于**适配与接入**，把这些能力以标准 A2A 协议提供给前台和其他 Agent。前台与后台之间的任务提交、进度、产物和通知都经由这一层；它与 `SessionService` 运行在同一个进程中。Adapter 读取结构化运行状态和登记的页面文件，按明确的交付策略投影产物。

## 快速开始

首次安装时，在仓库根目录运行 `./scripts/install.sh --profile backend`。脚本创建 `.venv`，并在缺少 `interax.toml` 时复制[后端预设](../../config/presets/backend-a2a.toml)。设置环境变量 `DEEPSEEK_API_KEY`，再运行 `.venv/bin/python -m a2a_adapters --config interax.toml`。此模式无需 Node.js 或 GPU。

### 前置条件

- 已按[根 README](../../README.zh-CN.md) 创建 `.venv` 并配置好 `interax.toml`（模型 API 等）。
- Python 依赖使用 `a2a-sdk==1.3.0`，通过 `a2a` extra 安装。

### 安装与启动

在仓库根目录执行：

```bash
uv pip install --python .venv/bin/python -e '.[a2a]'
.venv/bin/python -m a2a_adapters --config interax.toml
```

运行 `.venv/bin/python -m a2a_adapters --help` 查看监听地址、工作区、Skills 和应用等选项。CLI 仅从环境变量 `INTERAX_TOKEN` 读取 Bearer 令牌。监听非回环地址时，必须同时设置 `INTERAX_TOKEN` 和 `--public-url`。

服务默认监听 `http://127.0.0.1:8766`：

| 路径 | 作用 |
| --- | --- |
| `/.well-known/agent-card.json` | Agent Card，声明能力、接口地址与扩展 |
| `/a2a` | A2A JSON-RPC 入口（含 SSE 流式接口） |
| `/health` | 存活检查，不调用模型 |
| `/files/{context_id}/{path}` | 读取 Interax Work 已登记、允许对外提供的文件，HTML 产物的相对资源从这里加载 |

### 验证

在另一个终端运行以下示例。第一条命令流式接收任务结果，并在同一上下文中追问。第二条命令让兼容 OpenAI 接口的模型调用适配器。

```bash
.venv/bin/python demo/a2a_client.py --skill live-slides --query "制作两页重力课件" --followup "加一个数值例子"
.venv/bin/python demo/llm_a2a_bridge.py --prompt "用两页课件解释贝叶斯定理"
```

查看 Agent Card：

```bash
curl -s http://127.0.0.1:8766/.well-known/agent-card.json | python -m json.tool
```

发送一条消息，立即返回 Task 快照，后台继续执行：

```bash
curl -s http://127.0.0.1:8766/a2a \
  -H 'Content-Type: application/json' \
  -H 'A2A-Version: 1.0' \
  -d '{
    "jsonrpc": "2.0", "id": 1, "method": "SendMessage",
    "params": {
      "message": {
        "messageId": "msg-001",
        "role": "ROLE_USER",
        "parts": [{"data": {"query": "制作两页太阳系课件", "skill_hint": "live-slides"},
                   "mediaType": "application/json"}]
      },
      "configuration": {"returnImmediately": true}
    }
  }'
```

`A2A-Version: 1.0` 请求头不能省略，缺少时服务按 0.3 版本处理并返回 `VERSION_NOT_SUPPORTED`。

示例中的 `messageId: "msg-001"` 用于标识这条消息。发送新请求时应使用新的 `messageId`；重试同一请求时保留原 ID 和内容。相同 ID 与内容会返回已有 Task，相同 ID 携带不同内容会报错。

返回结果中的 `result.task.id` 是 Task ID，`result.task.contextId` 是 Context ID；最外层的 `id` 是 JSON-RPC 请求 ID。用 `GetTask` 查询进度：

```bash
curl -s http://127.0.0.1:8766/a2a \
  -H 'Content-Type: application/json' -H 'A2A-Version: 1.0' \
  -d '{"jsonrpc": "2.0", "id": 2, "method": "GetTask", "params": {"id": "<Task ID>"}}'
```

也可以用下面的 [A2A Inspector](#用-a2a-inspector-调试) 在浏览器里观察整个过程。

Context、Task 与 Interax Work 对象的映射见[框架架构](../../docs/architecture.zh-CN.md)。

## 调用指南

### 消息路由

**每个 Context 最多只有一个活跃 Task。** 这是本服务在 A2A 之上加的约定。需要并行做多件事时，建多个 Context。

| 消息携带 | 行为 |
| --- | --- |
| 都不带 | 新建 Context、Session 和 Task |
| 只带 `contextId` | 有活跃 Task 时作为 steering 提交给它，否则新建 Task |
| 带 `taskId` | 提交给该活跃 Task；同时带 `contextId` 时两者必须匹配 |
| 未知的 `contextId`，或已结束的 `taskId` | 返回错误。已结束的 Task 不会重新打开，继续工作时只带 `contextId` |

Task 以**最新一次委托**判断是否完成：旧委托被替代时 Task 继续运行，最新委托完成时 Task 才结束。

### 输入格式

支持两种输入：

- **纯文本**：一个或多个 `text/plain` Part，内容拼接后作为需求。
- **JSON**：恰好一个 `application/json` Data Part，字段如下，出现其他字段会被拒绝。

两种输入都可以在 Message 的 `metadata.skill` 中携带 Agent Card skill id；效果与 `skill_hint` 相同，两者同时出现且不一致时返回错误。可选的 `metadata.conversation_language` 接受合法的 BCP 47 语言标签（如 `en`、`zh`），用于将任务状态、通知、缺省完成答复及 Interax Work 规划默认语种对齐到调用方锁定的会话语言；省略时回退按请求文本判断，格式非法会被拒绝。协议处理流程见[运行数据流](../../docs/data-flow.zh-CN.md)。

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `query` | 是 | 需求文本，1–20000 字符 |
| `skill_hint` | 否 | 选择 Agent Card 公布的 skill ID；持久应用来自服务的 Application 注册表，`quick-answer` 用于单次问答 |

**应用如何确定**：新 Context 优先使用启动参数 `--application`，其次是 `skill_hint` 或 `metadata.skill`，都没有时用 `default`。不设置 `--application` 时，Interax Voice 的对话模型可以为每个新 Context 选择 skill。两者冲突或应用名未知会返回错误。应用选定后随 Context 保存，后续消息可以省略 `skill_hint`，传入不同的应用会被拒绝。

**能力如何公布**：Agent Card 在服务创建时从 Application 注册表生成持久应用的 skills，保留应用名称和描述，并补充持久任务的调用和交付方式，包含自定义应用。`capabilities.py` 为内置 Skill 提供用途、产物与调用示例。设置 `--application` 时仅公布该持久应用；应用未注册时服务创建失败。`quick-answer` 是否公布取决于部署的 `allow_quick_answer` 设置。通用 Adapter 默认启用，Live Lecture 显式关闭。启用时，它支持纯文本配合 `metadata.skill` 或 JSON 配合 `skill_hint`。

**幂等**：每条消息需要有唯一的 `messageId`。网络重试时保持内容和 ID 不变，服务会返回原来的 Task，不会重复提交委托。同一 ID 携带不同内容会返回错误。

### 调用方式

| 方法 | 行为 |
| --- | --- |
| `SendMessage` + `returnImmediately: true` | 接纳消息并提交委托后立即返回 Task 快照，后台继续执行 |
| `SendMessage`（默认） | 阻塞到 Task 结束后返回 |
| `SendStreamingMessage` | 先返回 Task 快照，再通过 SSE 持续推送状态和产物更新 |
| `SubscribeToTask` | 订阅一个尚未结束的 Task：先推送当前完整快照，再推送增量，Task 结束后关闭 |
| `GetTask` / `ListTasks` | 查询单个 Task 快照（含已结束的）/ 列举 Task |
| `CancelTask` | 停止执行并清空待执行的委托，保留工作空间和已有产物 |

`ListTasks` 的 `pageSize` 取值为 1 到 100，默认值为 50。需要同时获取产物时，将 `includeArtifacts` 设为 `true`。`ListTasks` 和 `GetTask` 都支持通过 `historyLength` 限定每个 Task 返回最近多少条消息。设为 `0` 时不返回历史消息，省略时返回完整历史。

**执行和连接互不影响**：断开 SSE 只是结束订阅，后台照常执行，只有 `CancelTask` 会停止工作。断线期间的中间事件不会逐条重放，重新 `GetTask` 或订阅就能拿到当前完整快照。消费过慢的订阅会被服务端关闭。

### 一次性问答：`quick-answer`

`skill_hint: "quick-answer"` 走另一条路径：由 QuickAgent 处理单次请求（可以使用工具和 MCP），完成后**直接返回一条文本 Message**，不创建 Session 和 Task。

- 请求不能带 `contextId`、`taskId` 或 `referenceTaskIds`。
- 总是等到结果出来才返回，`returnImmediately` 不起作用；流式调用只推送一次最终 Message，不转发模型的中间增量。
- 使用临时工作区，没有会话记忆，生成的文件不对外发布。
- 同一 `messageId` 的并发请求共用一次执行，完成后（包括服务重启后）重试返回同一个回复；执行失败或中断的请求重试时直接返回错误，不会再次执行工具。
- 已接纳的请求不会因客户端断开而取消。

需要持续修改成果时，使用持久任务。

## 产物

| Artifact ID | 内容 | 格式 |
| --- | --- | --- |
| `presentation` | Session 画板上的全部页面，按页序组成一个页面集合；页面有可见内容且文档可读取后才加入 | `renderable_html` 扩展，`application/json` |
| `content:<itemId>` | 独立 HTML 文件（单页集合） | `renderable_html` 扩展，`application/json` |
| `answer` | 最新委托的明确文字答案，或依据页面交付情况生成的简短完成说明 | 文本 Part |
| `notifications` | 通知时间线：接纳、补充要求、计划变化、页面就绪与变化说明 | 通知时间线扩展，`application/x-ndjson` |
| `narration` | 页面自带的讲稿，按页序排成讲解步；只在创建 Task 的请求启用了讲述扩展、且页面带讲稿时发布 | 讲述扩展，`application/json` |

产物版本、页面就绪和通知发布顺序见[运行数据流](../../docs/data-flow.zh-CN.md)，Artifact 扩展方式见[二次开发指南](../../docs/extensions.zh-CN.md)。

### 扩展协商

Agent Card 声明了四个可选扩展，客户端通过 `A2A-Extensions` 请求头按需启用：

| URI | 作用 | 启用时客户端需接受 |
| --- | --- | --- |
| `urn:interax:a2a:interaction-profile:v1` | 产物与 Task 状态的分流语义 | — |
| `urn:interax:a2a:notification-timeline:v1` | 通知时间线 | `application/x-ndjson` |
| `urn:interax:a2a:renderable-html:v1` | 可自动渲染的 HTML 页面集合（当前不声明页面 actions） | `application/json` |
| `urn:interax:a2a:narration:v1` | 讲述：后台写好的讲稿，由客户端按步朗读并同步翻页 | `application/json` |

扩展字段与消费规则见[二次开发指南](../../docs/extensions.zh-CN.md)。普通工作区文件正文和 Worker 中间报告不会自动发布。Task 与 Artifact 的运行策略见[运行数据流](../../docs/data-flow.zh-CN.md)。

## 配置与部署

```text
python -m a2a_adapters [选项]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--config` | `interax.toml` | 共用配置文件。启动时会剔除 `[a2a_frontend]` 区块，再按 Interax Work 配置校验 |
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8766` | 监听端口 |
| `--public-url` | `http://{host}:{port}` | 客户端可访问的服务根 URL，用于 Agent Card 和文件地址 |
| `--application` | 无 | 固定所有新 Context 的应用；不设置时由 `skill_hint` 或 `metadata.skill` 选择 |
| `--workspaces` | `workspaces` | Session 工作空间父目录 |
| `--database` | `{workspaces}/.a2a/state.sqlite3` | Adapter 的 SQLite 数据库 |
| `--skills` | `skills` | Skill 目录；不存在时使用包内的 `interax_work/skills_builtin` |

| 环境变量 | 说明 |
| --- | --- |
| `INTERAX_TOKEN` | 设置后启用 Bearer 认证，Agent Card 会声明对应的安全方案 |

部署注意：

- **对外监听**：`--host` 不是本机回环地址时，必须同时设置 `INTERAX_TOKEN` 和 `--public-url`，否则拒绝启动。生产环境请放在 HTTPS 反向代理之后。
- **单一凭据**：所有持有令牌的调用方共享全部 Context，只适合部署在可信的接入层后面。
- **进程独占**：一个工作空间目录和数据库只能由一个服务进程使用。开发时用独立的 `--workspaces`，避免影响已在运行的实例。

## 代码结构

请求时序、持久化、重启恢复和 Task 状态映射见[运行数据流](../../docs/data-flow.zh-CN.md)。

| 文件 | 职责 |
| --- | --- |
| `__main__.py` | 命令行入口，加载配置并创建 `SessionService` |
| `server.py` | Agent Card、Bearer 认证、路由装配、登记文件读取 |
| `handler.py` | 实现 SDK `RequestHandler` 的标准操作 |
| `runtime.py` | 消息路由、steering、取消、结构化状态观察与订阅生命周期 |
| `inputs.py` | 校验纯文本与 JSON 输入（`query`、`skill_hint`） |
| `store.py` | SQLite TaskStore、ID 映射、消息去重、跨 Task 的 HTML 版本 |
| `source.py` | 读取结构化 Session 状态，识别生成中的版本和明确文字答案 |
| `artifacts.py` | 状态 → 页面集合、就绪判定、页面与计划投影、自然语言增量 |
| `notifications.py` | 通知序号、JSONL 编码与完整快照构造 |

讲述产物由 Live Lecture 应用层的 `examples/live-lecture/src/interax_live_lecture/publisher.py` 和同目录下的 `artifacts.py` 生成。

应用代码可以显式发布额外的通知，引用必须指向本 Task 已保存的产物，已结束的 Task 不能再追加：

```python
await runtime.publish_notification(task_id, "respond", "阶段成果需要关注。", (artifact_id,))
```

## 开发与测试

```bash
uv pip install --python .venv/bin/python -e '.[dev,a2a]'
.venv/bin/python -m pytest -q tests/test_a2a_adapter.py tests/test_a2a_source.py
```

测试在真实 TCP 上用官方客户端做互操作，Interax Work 执行由受控模型驱动，SQLite 和工作空间都是临时的。覆盖范围包括消息路由、steering、幂等、取消、通知序号与增量、页面集合更新与删除、跨 Task 版本、重启恢复，以及产物先于通知、通知先于终态的顺序。

## 用 A2A Inspector 调试

[A2A Inspector](https://github.com/a2aproject/a2a-inspector) 可以在浏览器里查看 Agent Card、发送消息、订阅事件、读取 Task 和 Artifact。需要 Go 1.26+。

终端 1，在仓库根目录启动服务。`--application live-slides` 让纯文本消息直接进入课件应用：

```bash
.venv/bin/python -m a2a_adapters --application live-slides
```

终端 2，安装并启动 Inspector，启用全部三个扩展：

```bash
go install github.com/a2aproject/a2a-inspector@latest
export PATH="$(go env GOPATH)/bin:$PATH"

a2a-inspector --port 8084 \
  -a http://127.0.0.1:8766 \
  --svc-param 'A2A-Extensions=urn:interax:a2a:interaction-profile:v1,urn:interax:a2a:notification-timeline:v1,urn:interax:a2a:renderable-html:v1'
```

服务设置了 `INTERAX_TOKEN` 时，追加 `--auth "Bearer $INTERAX_TOKEN"`。

打开 Inspector 输出的地址（形如 `http://127.0.0.1:8084/?token=...`），开启流式模式，发送"制作两页介绍太阳系的课件"，就能看到 Task 状态、`notifications` 时间线和 `presentation` 页面集合的变化。Inspector 只展示协议数据，不会渲染 `renderable-html` 页面。

## 当前限制

- 未实现 `INPUT_REQUIRED`、`AUTH_REQUIRED` 等中断状态，需要底层提供对应流程后再接入。
- 未实现 Webhook 推送通知、认证后的扩展 Agent Card，只提供 JSON-RPC 绑定。
- 单一服务凭据，没有按调用方隔离 Context。
- HTML 页面集合暂不声明页面 actions。
- 前台的展示、播报和模型调度策略由接入方实现，本模块只负责发布。

## 参考

- [运行数据流](../../docs/data-flow.zh-CN.md)：Task、状态、Artifact 和事件流程
- [二次开发指南](../../docs/extensions.zh-CN.md)：应用 Artifact 发布器的实现方式
- [A2A 1.0 规范](https://a2a-protocol.org/v1.0.0/specification/) · [A2A Python SDK](https://github.com/a2aproject/a2a-python) · [官方示例](https://github.com/a2aproject/a2a-samples)
