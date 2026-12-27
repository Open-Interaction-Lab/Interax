# Interax 测试

[English](README.md) | 中文

测试覆盖框架协议、持久化、HTTP API、浏览器 SDK 和 Live Lecture 应用。真实验收读取根 `interax.toml`，使用临时工作区，不改动部署方已有 Session。

## 执行

运行浏览器测试前，在仓库根目录安装 Chromium 和两个前端的依赖。Linux 主机缺少系统库时，可将安装参数改为 `install --with-deps chromium`。语音端到端测试还需要可选的 Voice 依赖。

```bash
.venv/bin/python -m playwright install chromium
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci)
(cd src/interax_voice/web && npm ci)
```

完整安装后，在仓库根目录运行以下 CPU 检查。新环境请先按[锁定版本安装步骤](../README.zh-CN.md#可复现安装与包导入)同步全部依赖。仅在独立的最小开发环境中使用 `uv sync --locked --extra dev`，否则可能移除可选依赖和已安装的示例包，导致部分测试跳过。

```bash
.venv/bin/python -m pytest -m 'not integration and not voice_live'
node --test tests/sdk.test.mjs examples/live-lecture/tests/demo_lecture.test.mjs
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
bash tests/scripts/test-start-interax.sh
bash tests/scripts/test-live-lecture-start.sh
```

pytest 命令会排除标记为 `integration` 和 `voice_live` 的测试。Node 测试与 Shell 检查不需要模型凭据、运行中的服务或 GPU。两个启动器合约测试使用 mock 和临时文件。

标记为 `integration` 的测试需要 Provider 凭据和对应模型服务。标记为 `voice_live` 的测试需要运行中的 Voice 前端及已配置的端点。GPU 模型服务启动验收需要兼容的 GPU 主机；CPU 主机上的模型服务测试只检查命令构造和 Python 语法。

## 真实行为验收

| 文件 | 验收内容 |
| --- | --- |
| `test_harness_live.py` | `live-slides` 的 HTTP 和 Chromium 交付、多主题分页及规划期间启动执行 |
| `test_adaptive_live.py` | 通用 Streaming/Coding 写文件→渲染→问答，原始委托、既有文件呈现、连续编辑与混合目标 |
| `test_demo_live.py` | 通用工作台静态路由与应用资源隔离 |
| `test_quick_live.py` | 真实工具写读、逐行 NDJSON、首文本与增量间隔、最终答案和临时工作区清理 |
| `test_session_agents_live.py` | 两类根 Agent、独立 STATUS、嵌套 CodingAgent 文件交付、场景替换和隐藏内容恢复 |
| `test_capabilities_live.py` | 真实 stdio MCP 工具发现/调用、Browser Computer Use 导航/输入/截图/来源限制，以及真实模型选择 MCP 与浏览器工具 |
| `test_web_research_live.py` | 官方 Search/Fetch 直连、Streaming Skill 研究交付、CodingAgent 与自适应 Quick 的搜索抓取回答，以及首计划/首可见时序 |
| `test_lecture_live.py` | 讲课：首条讲稿 5 秒内就绪且早于委托结束；按正常语速回放时每一页都提前就绪；工作台里要点逐步出现、页面跟随讲稿、手动翻页后显示整页 |
| `live_support.py` | 临时 HTTP 服务、前缀代理、Chromium 路径与缩放 iframe 的真实鼠标操作辅助 |
| `voice/test_live_e2e.py` | 浏览器端到端语音交互，覆盖多轮对话、抢话、委托进度和恢复。需要 Voice 前端和 Qwen3-TTS CustomVoice 的内置音色 `Vivian`。用 `./scripts/start-tts.sh <gpu>` 启动 TTS。通过 `INTERAX_VOICE_E2E_URL`、`INTERAX_VOICE_E2E_TTS_URL` 配置端点；失败场景还需设置 `INTERAX_VOICE_E2E_FAILING_URL`。设置 `INTERAX_VOICE_E2E_RECORD_DIR` 后会保存会话事件。标记为 `voice_live`，不随 `-m integration` 运行 |

真实测试分别检查首次出现可读内容和最终交付完整组件的时机。浏览器检查使用真实输入和生成内容。

## 协议回归

`test_a2a_source.py` 覆盖结构化运行状态的交付筛选：生成占位版本、直接内容、更新中的旧成果、内部研究文件与明确文字答案。

`test_a2a_adapter.py` 覆盖 A2A Task、产物和通知语义，并验证 Agent Card 与部署能力一致：固定应用、开放应用选择、自定义应用发现，以及公布的 skill ID 能通过 `metadata.skill` 路由到对应应用。`voice/test_interaction.py` 还验证内置 Skill 别名、自定义描述、示例和输入输出类型经过真实 Card HTTP 接口后完整进入前台能力列表。

| 文件或文件组 | 主要范围 |
| --- | --- |
| `test_adaptive_answers.py`、`test_provider_thinking.py` | 按需画板、源文件权限、原始委托、工具范围、直接回答，以及 DeepSeek/Qwen/OpenAI/未知网关的思考字段映射 |
| `test_session_agents.py` | 同级类策略、克隆、子空间所有权、输入输出交接、取消、只读子观察与正则 STATUS |
| `test_session_history.py` | 历史发现、静态读取、原身份恢复、页面/版本、并发打开和损坏记录 |
| `test_harness_service.py`、`test_harness_http.py` | 生命周期、队列、执行中委托、工具/MCP、鉴权、只读资源与路径边界 |
| `test_planning_stream.py` | 任意 token 分块、逐项准入、依赖顺序、同 Item revision 串行、无交付物拒绝、分页路由、替代等待项、规划纠正与已准入工作保留 |
| `test_generated_content.py` | 早期组件、精确补丁、空补丁、有界纠正、源版本冲突、工具结果与真实失败来源 |
| `test_components.py`、`test_renderboard.py` | 画布、容量、隔离组件、模板、版本、显隐、场景替换、焦点与恢复冲突 |
| `test_agent_workspaces.py`、`test_workspace.py`、`test_scheduler.py` | 文件声明、并发/资源锁、真实 diff、取消/重试、请求依赖与索引 |
| `test_plans_status.py` | 状态 schema、只读投影、组件白名单、公开/私有持久化边界 |
| `test_skill_runtime.py`、`test_skills.py` | Skill 加载、生命周期、材料、源码约束与能力声明 |
| `test_config_examples.py`、`test_config_runtime.py` | 公开配置模板、Provider、Agent 参数、工厂和推理默认值 |
| `test_interactions.py`、`test_workflows.py` | 单次/结构化/分类交互、代码路由和临时策略恢复 |
| `test_tools_extra.py`、`test_web_tools.py` | 通用外部工具、DeepSeek 官方 Search/Fetch 端点、鉴权、字段截断、5xx 重试、模型可见错误、来源研究、Search/Fetch 并发与 Coding/Quick Agent 注入 |
| `test_agent_runtime_integration.py` | Agent / Runner 流式执行、工具、guardrail、取消与计划校验 |
| `test_status_contracts.py` | 七区块完整性、全部 abstract、Item 局部 revision、配置恢复与引用值上下文边界 |
| `test_slide_plan_policy.py` | 多页幻灯片的 Page 归属与标题变更约束 |
| `test_lecture.py` | 讲课 Skill 的契约、页面记录展开为 slide 与 figure、已有标题变修改、不合规记录的报错、各版式的步骤标记与内嵌讲稿、受控模型下的整堂课顺序 |
| `demo_lecture.test.mjs` | 工作台讲课预览：讲稿提取、步骤提示、播放顺序、暂停续讲与边生成边讲 |
| `sdk.test.mjs` | 浏览器命令 API、fetch 绑定、UTF-8 分块、STATUS 解析、预览与错误 |

`helpers.py` 提供受控协议夹具；`__init__.py` 支持测试包相对导入。新增协议行为时在相邻模块增加离线回归；领域行为变化补充真实 API 与浏览器场景。

## 可选视频能力


## 语音委托与澄清

| 测试 | 离线覆盖范围 |
| --- | --- |
| `voice/test_extension_examples.py` | 执行中英文扩展指南中的发布器与会话工厂示例 |
| `voice/test_backend_interface.py`、`voice/test_interaction.py` | 后端订阅、可选扩展、A2A 快照、通知、调度和打断 |
| `voice/test_pipeline.py` | 受控 A2A 后端的音频与工具调用、工具参数生成前的语音、纯委托与混合工具、开关搜索时的提示词顺序、工作卡片和重连后的一次性提醒 |
| `voice/test_jobs.py` | 工作记录校验、提醒标识、持久化和恢复 |
| `voice/test_action_tags.py`、`voice/test_tts.py` | 分片动作标签、多项工作启动、过滤工具与 DSML 标记、后续回复、流式 PCM 和换行时送出末句 |
| `voice/test_renderable_html.py`、`voice/test_server.py` | HTML 校验、模型引用、说话期间的页面推送、HTTP 路由及原生代理移除检查 |
| `voice/test_clarification_eval.py` | [评测工具](../src/interax_voice/eval/README.zh-CN.md)的测试数据和评分 |
| `voice/test_live_a2a.py` | 真实验收辅助模块 `voice/live_a2a.py` 中的 Agent 与任务隔离、终态判断和页面匹配 |
| `../src/interax_voice/web/test/` | 跨任务版本、空集合删除标记、页面选择和资源地址解析 |

`voice/test_live_browser.py` 用模拟的 RTVI 客户端验证浏览器回调。真实语音验收使用 `voice/test_live_e2e.py`。
