# Agent 运行时与 Harness 源码

[English](README.md) | 中文

此包整合迁移的 OpenAI Agents SDK 与 Interax Work 的持久 Agent、STATUS、Renderboard、能力装配和配置系统。

对象模型、Application 与 Skill 装配及扩展方式见[二次开发指南](../../docs/extensions.zh-CN.md)。服务事件和状态同步见[运行数据流](../../docs/data-flow.zh-CN.md)。

## 文件

- `agent.py`、`run.py`、`models/`：Agent 执行、模型协议与 Chat Completions / Responses 适配。
- `streaming.py`、`workspace.py`、`plans.py`、`renderboard.py`、`session.py`：规划、准入、依赖调度、工作区、Renderboard 与持久状态。
- `task_agents.py`：CodingAgent 与 QuickAgent；`delegation.py`：嵌套 CodingAgent、声明文件交接、只读子观察与取消传播。
- `status.py`、`status_view.py`：私有状态持久化、七区块 STATUS 投影、原子写入与只读解析。
- `skills.py`、`skill_runtime.py`、`config.py`：Skill 契约、SkillExample 生命周期与 Provider/Agent 配置。
- `applications.py`、`capabilities.py`、`browser_computer.py`：Application 组合、MCP/Shell/Browser Computer Use 装配与来源受限 Playwright。Chat Completions 下浏览器能力提供九个 `browser_*` 函数工具；Responses 使用宿主 `ComputerTool`。
- `interactions.py`、`workflows.py`：单次/结构化/分类调用与可信 Python 工作流；Workflow 可用 `record_normalizer` 与 `record_schema` 定义自己的规划记录格式；不读写项目文件的 Skill 用 `request_names_files=False` 关掉从请求文字推断文件要求；规划流结束后执行 `final_plan_validator`，Workflow 退出时恢复 Agent 原策略。
- `edits.py`：精确文本补丁，复用于文件工具和 Item 内容提交。
- `components.py`、`component_runtime.js`：固定画布、隔离组件 iframe、增量渲染、焦点与组件事件转发。宿主发来的 `interax-component-event` 会转给页面内全部组件，并在组件重新加载时重放最新值；组件发出的事件除了转给其他组件，也带上 `pageId` 转给宿主。
- `harness/`：Session 队列、持久历史、HTTP、quick 请求与目录发现。
- `mcp/`、`memory/`、`sandbox/`、`tracing/`、`util/`、`run_internal/`：迁移运行时与工具支持模块。
- `tools_extra.py`：通用外部工具适配，提供天气查询、研究工具、动画 Remotion 渲染，以及 `web_search` / `web_fetch` 适配。
- `web_tools.py`：DeepSeek 官方 Search / Fetch 客户端与 `web_search`、`web_fetch` 函数工具。
- `__init__.py`：公开 API 汇总。
