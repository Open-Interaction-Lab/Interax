# 后端客户端与消费者

[English](README.md) | 中文

本模块将语音会话连接到 A2A Agent。`BackendInterface` 负责发现、操作、任务快照和事件订阅。`NotificationTimeline` 校验并保存通知记录。`RenderableHtml` 投影 HTML 页面集合。`BackendTaskProcessor` 将这些消费者接入 Pipecat 模型工具。`RtviBackendBridge` 将任务、连接与 HTML 更新发送到浏览器。

## 配置

安装 `voice` 和 `a2a` 扩展后启动适配器。

```bash
python -m a2a_adapters --port 8766
```

```toml
[a2a.agents.interax]
url = "http://127.0.0.1:8766"
```

`BackendInterface.send_message` 接受文本或标准 A2A Message 字典，可保留不同类型的内容和元数据。消息内的 Context、Task ID 须与单独传入的参数一致。

模型工具包括 `send_message`、`get_task` 与 `cancel_task`。可选 `skill` 参数写入 `Message.metadata.skill`。

## 恢复迟到的委派回执

`send_message` 使用稳定的 A2A `messageId`，新建 Context 时也适用。文本调用可传
`message_id`，标准 Message 可填写 `messageId`。该标识关联网络请求，`operation_id`
关联本地事件和应用的工具回调。

发送超时后，若 Agent Card 声明 `urn:interax:a2a:message-idempotency:v1`，客户端用原
Message 和原 ID 发起一次恢复请求，限时三秒。找回的 Task 按常规路径跟进，触发
`OperationResolved` 和 `on_a2a_message`，并返回带 Task、Context ID 的 `accepted` 工具结果。
主模型发起的委派还会触发 `on_task_result`。设置 `application_origin=True` 的委派通过工具的
结果回调交付，跳过 `on_task_call` 和 `on_task_result`。

接纳结果仍未知时（例如恢复请求收到服务端内部错误），调用方可从
`SendMessageTimeoutError.message_id` 取得原标识，模型工具
的错误结果也以 `request_id` 提供它。未声明幂等能力的 Agent 只收到一次发送。调用方之后如
需重试，应确认幂等能力，并沿用原 Message、ID 和元数据。

## Context 跟进范围

`BackendInterface(contexts=None)` 跟进所有返回的任务；传入空列表时，最初不跟进任何 Context。通过该实例新建工作时，返回的 Context 自动加入范围。显式携带 Context 或 Task 的发送、查询、取消不会扩大范围；调用 `track_context(agent, context_id)` 可明确加入，随后查询加载任务。范围控制本地缓存、订阅和消费，不是后台授权机制。

`BackendTaskProcessor` 可以在共享 BackendInterface 之上维护自己的 Context 范围。不同消费者独立接入，加入已有 Context 时可回放已保留的任务与通知。Task 以 Agent 和 Task ID 定位；可选的 `context_id` 用于核对归属，返回身份不一致时报错。

## 生命周期与事件

将 `BackendInterface` 用作异步上下文管理器，或显式关闭。读取消费者状态前先启动消费者，关闭时先释放订阅与消费者，再关闭底层后端。订阅提供 `flush()` 和 `close()`。

事件包括 `TaskUpdated`、`ArtifactUpdated`、`AgentsUpdated`、`ConnectionUpdated` 与 `OperationResolved`。每个订阅有独立交付队列，回调失败后间隔 0.25 秒重试。

`BackendTaskProcessor` 接收后端、时间线、HTML 消费者、工作与模型通知回调。提示词在 `harness/prompt/backend.py` 装配。

## 浏览器交付

`RtviBackendBridge` 发布 `a2a_agents`、`a2a_task`、`a2a_submission`、`a2a_connection`、`renderable_html` 与 `renderable_html_error`。`toolCallId` 携带操作 ID。每条连接只发送一次 HTML 正文，后续消息通过 `htmlKey` 引用。

应用可通过 `BackendInterface` 订阅自己的产物。

流水线装配见[语音前端](../README.zh-CN.md)。
