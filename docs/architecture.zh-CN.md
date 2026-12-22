# 框架架构

[English](architecture.md) | 中文

本文说明框架组件、职责边界及应用扩展方式，面向需要修改运行行为的开发者。运行事件顺序见[数据流说明](data-flow.zh-CN.md)。

## 系统分层

Interax 由三个协作层组成。UI 负责呈现与交互。前端负责用户会话、输入输出设备、模型调度和后台连接。后台负责规划、工具执行、工作状态持久化和 Artifact 发布。各层通过明确的 HTTP、WebSocket 与 A2A 契约通信。

```text
UI / 浏览器
    │ WebSocket、HTTP、浏览器 SDK
    ▼
前端应用
    │ BackendInterface
    ├── A2A Agent
    └── 本地 ASR / TTS / 判停服务
             ▲
             │ A2A Task、事件、Artifact
             ▼
后台运行时
    ├── Agent / 模型供应方
    ├── Skill 与工具
    ├── 工作区与 STATUS 状态
    └── Artifact 发布器
```

图中表示职责边界，不限定部署拓扑。多个组件可以共用进程，模型服务也可以部署在其他机器。网络地址和凭据应保存在 `interax.toml` 或部署环境变量中，不应写入应用源码。

## 框架组件

### Agent 运行时

`src/interax_work/` 实现模型调用、Agent 轮次、工具派发、交接、流式响应、工作区管理和持久化。`interax_work.harness` 组装 `SessionService` 并提供原生 HTTP API。服务通过 `interax_work.config.InteraxConfig` 读取配置，并在启动时接收 Skill 根目录。

Skill 提供领域指令和资源文件。Python 工具提供可执行能力。运行时从指定 Skill 目录加载 Skill。应用可以传入独立目录，而不修改框架目录。工具注册和权限检查仍由运行时负责。

### A2A 适配器

`src/a2a_adapters/` 将后台会话接入 A2A 服务。`AdapterRuntime` 跟踪 Task、Session、状态、事件订阅和持久化元数据。`a2a_adapters.server` 提供 HTTP 路由。应用可通过 `ArtifactPublisher` 添加领域 Artifact。

适配器不是第二套 Agent 运行时。它委托 `SessionService` 执行任务，观察结构化状态和工作区变化，再映射为 A2A Task、更新事件、通知和 Artifact。Agent Card 只公布启用的操作和应用扩展。

### 语音前端

`src/interax_voice/` 为每个浏览器连接创建独立语音会话。`VoiceConfig` 组合 ASR、TTS、LLM、轮次判定、录制、记忆和后台 Agent 配置。`services.py` 中的类型化配置模型负责供应方选择。`BackendInterface` 向独立会话消费者提供 A2A Task、Artifact、操作和连接事件。

`VoiceApplication` 与 `SessionExtension` 允许应用增加提示词、函数工具、Frame Processor、Task 投影、路由、生命周期钩子和会话恢复逻辑。框架代码不导入 Live Lecture 模块。应用工厂在服务边界完成组装。

### 浏览器 SDK 与客户端

`src/interax_sdk/` 包含 Work 浏览器 SDK。`src/interax_voice/web/` 是参考语音客户端，负责消费后台事件。这些客户端是协议使用方，不拥有后台状态。新 UI 可以直接使用公开的 HTTP 与事件协议，不需要导入 Python 代码。

### 模型服务与记忆

`src/omni_serving/` 包含可选的本地 GPU ASR、TTS 和 VoxTurn 服务。这些服务使用独立环境管理依赖和模型权重，与框架 CPU 运行环境分离。`src/voice_mem/` 提供长期记忆集成及部分 VoiceMem vendored 代码。通用 Work 应用不依赖这些可选功能。

## 扩展职责

| 关注点 | 框架契约 | 应用职责 |
|---|---|---|
| ASR、TTS、LLM | 类型化供应方接口、生命周期和音频帧 | 契约不足时增加供应方适配器和配置 |
| A2A 访问 | `BackendInterface`、操作、快照和事件 | 组合会话消费者并实现领域语义 |
| A2A 输出 | Task 和标准 Artifact | 用 `ArtifactPublisher` 实现应用专属 Artifact |
| Agent 行为 | Agent 运行时、工具 API、Skill 加载 | 在对应目录或应用包中添加 Skill 和工具 |
| 语音会话 | `VoiceApplication`、`VoiceSession`、`SessionExtension` | 提供提示词、工具、处理器、路由和生命周期钩子 |
| 浏览器 UI | HTTP/WebSocket 契约和参考客户端 | 实现展示及断线恢复 |
| 示例应用 | 可复用扩展接口 | 管理依赖、浏览器、Skill、配置和启动脚本 |

只有跨应用通用的行为才应进入框架。应用策略和领域数据格式应放在 `examples/<name>/`。

## 配置边界

`interax.example.toml` 是唯一模板，包含 Work 供应方、Agent、Voice 供应方、前端设置和模型服务端点。每个运行时只解析自身所属的顶层区块，并严格校验区块内字段。这样多个进程可以共用配置文件，同时避免把无关区块当成运行参数。区块归属和启动命令见[运行配置](runtime.zh-CN.md)。

## 可靠性与安全边界

前端拥有浏览器连接，不应向浏览器暴露供应方凭据。后台访问令牌由前端服务提供。后台 Agent 拥有工作区文件和结构化 Task 状态。适配器持久化 A2A 标识符和通知状态。GPU 模型服务应限制在可信网络内，除非部署层另外提供认证和 TLS。

应用扩展回调在所属进程中执行。回调应控制运行时间，涉及 I/O 时使用异步接口，并明确清理行为。除非应用明确需要持久化，会话状态应限制在单个连接中。

Work 通过 `SessionService.delivery_snapshot` 构建交付快照并读取已登记的工作区内容。A2A 适配器将公开快照映射为任务、事件和产物。
