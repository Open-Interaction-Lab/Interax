# 实时讲课（Live Lecture）

[English](README.md) | 中文

实时讲课是基于 Interax 框架构建的独立语音讲课应用。应用 Skill、语音前端、浏览器 Demo 接线与后台准备指南均位于本目录；后端仅加载 `live-lecture` 这一项应用 Skill。

## 架构与端口

`examples/live-lecture/scripts/start.sh` 基于仓库根目录的 `interax.toml` 协同启动四个进程：

| 服务 | 启动入口 | 默认地址 | 就绪检查 |
|---|---|---|---|
| Work 后台 | `python -m interax_work.harness` | `http://127.0.0.1:8765` | `GET /health` |
| A2A 应用后台 | `python -m interax_live_lecture.backend` | `http://127.0.0.1:8766` | `GET /.well-known/agent-card.json` |
| Voice 语音服务与界面 | `python -m interax_live_lecture` | `http://127.0.0.1:8081` | `GET /` |
| 浏览器 Demo 工作台 | `scripts/framework/start-demo.sh` | `http://127.0.0.1:8080` | `GET /` |

如果使用本地 GPU 语音模型而非云端语音接口，请在启动实时讲课前单独启动 ASR（`8000`）、TTS（`8006`）与 VoxTurn（`8007`）。

## 环境要求

- Linux x86_64、Python 3.12、uv 0.11.7～0.14.x、Node.js 22.18+（含 npm）、`curl`、`ffmpeg`、`ldconfig` 和 `libsndfile`。
- 在仓库根目录 `interax.toml` 中配置好对话与规划大模型（例如 DeepSeek 或 OpenAI 兼容接口），并通过环境变量注入对应密钥。
- 安装脚本检测到 `nvidia-smi` 时会自动准备本地 GPU 模型，需安装 580 或更高版本的 NVIDIA 驱动、`sox` 和 `g++`。参见[系统依赖安装示例](../../docs/runtime.zh-CN.md#安装框架)。

## 第一步：安装

克隆仓库后，在仓库根目录执行应用安装脚本：

```bash
./examples/live-lecture/scripts/install.sh
```

脚本会依次完成三件事：

1. 调用 `scripts/install.sh` 创建 `.venv`、安装框架依赖，并在 `interax.toml` 不存在时从 [interax.example.toml](../../interax.example.toml) 初始化（不覆盖已有配置）。
2. 将 `examples/live-lecture` 以可编辑方式安装进共用的 `.venv`。
3. 在 `examples/live-lecture/src/interax_live_lecture/web/` 运行 `npm ci && npm run build`，构建 Voice 服务提供的网页前端资源。

复用已有模型服务时，也可在仓库根目录按 CI 锁文件手动安装。以下命令会保留已有配置。

```bash
python -m pip install uv==0.11.7
uv sync --locked --python 3.12 --extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio
uv lock --check
[ -e interax.toml ] || cp interax.example.toml interax.toml
uv pip install --python .venv/bin/python --no-deps -e examples/live-lecture
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run build)
```

## 第二步：配置 `interax.toml`

所有运行配置统一放在被 Git 忽略的根目录 `interax.toml`（模板见 [interax.example.toml](../../interax.example.toml)）。密钥请通过环境变量（如 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`INTERAX_TOKEN`）或本地忽略文件提供，切勿提交到仓库。

实时讲课需要重点检查以下四块配置：

1. **大模型与语音服务（`[providers.*]`、`[llm]`、`[asr]`、`[tts]`、`[turn]`）**：
   - 在 `[providers.deepseek]` 与 `[llm]` 中配置模型地址、模型名及密钥环境变量。
   - 按部署机器选择本地 GPU 服务（`qwen_realtime` ASR + `qwen3_tts` TTS + `voxturn`）或云端语音接口（阿里云百炼或 OpenAI 兼容接口），详细配置见[语音模型指南](../../docs/voice-models.zh-CN.md)。
   - 使用外部 ASR 时，启动前运行以下自检。使用 OpenAI Live 且设置 `use_external_asr = false` 时跳过。

     ```bash
     .venv/bin/python -m interax_voice --config interax.toml --check-asr
     ```

2. **服务端口与 A2A 地址（`[server]`、`[a2a.agents.interax]`）**：

   ```toml
   [server]
   host = "0.0.0.0"
   port = 8081

   [a2a.agents.interax]
   url = "http://127.0.0.1:8766"
   # token_env = "INTERAX_TOKEN"
   ```

   启用后端鉴权时，请为 A2A 和 Voice 导出同一个 `INTERAX_TOKEN`，并取消上面 `token_env` 一行的注释。Agent Card 允许匿名访问，因此即使就绪检查通过，缺少令牌的委托仍会返回 HTTP 401。

3. **讲课参数（`[lecture]`）**：

   ```toml
   [lecture]
   narration = true
   duck = true
   rejoin = "held"
   reader = ""
   material_chars = 12000
   clips = "examples/live-lecture/skills/live-lecture/clips"
   # 仓库只内置 cs1501 的片段。discrete-math 是自定义课程示例，需自行提供片段。
   courses = [
     { id = "cs1501", title = "C++ 程序设计" },
     { id = "discrete-math", title = "离散数学" },
   ]
   ```

   - `narration`：开启同步分步讲课及讲课工具（`lecture_control`、`lecture_answer`、`lecture_board`、`lecture_delete_pages`）。
   - `duck`：检测到学习者开口时先平滑压低播报音量，待判停/打断结果确定后再恢复或打断。
   - 设置 `rejoin = "held"` 时，重连后要等学习者要求继续。设置 `rejoin = "playing"` 时，重连后会自动续播原本正在讲的课。两种设置都会保留明确暂停、等待答题和等待同意续讲的状态。
   - `reader`：可选的 PDF 文本提取 Unix Socket 地址（UTF-8 `.txt` 与 `.md` 讲义上限 15 MB，无需配置此项）。
   - `courses` / `clips`：可选的现成课程分步动画目录（见[课程素材](#课程素材)）。

4. **后台主动准备（`[intent]`）**：

   Voice Intent 默认 `enabled = false`。开启后即可加载本目录内置的[准备指南](guidance/lecture-preparation.md)与[接手指南](guidance/lecture-handoff.md)，在对话过程中提前准备后续课程或短板书补充：

   ```toml
   [intent]
   enabled = true

   [intent.agent_guidance.interax]
   preparation = ["examples/live-lecture/guidance/lecture-preparation.md"]
   handoff = ["examples/live-lecture/guidance/lecture-handoff.md"]
   ```

   学习者要求现在开课时，前台只合问一次缺少的年龄、年级或基础。等待回答期间，Intent 可私下准备一页通用例子。学习者只答一项即可开始整课，关闭 Intent 也能开课。

   正式课的首页和对应讲稿就绪后，系统立即开讲，后台可以继续生成后续页面。无法确认是否受理时，系统会告知学习者，避免重复提交。私下准备的例子不能单独播放。

   意图模型默认读取 `DEEPSEEK_API_KEY`，可在 `[intent]` 下覆盖 `api_key_env`、`base_url` 与 `model`。

## 第三步：部署与启动

1. 若使用本地 GPU 语音模型服务，先在独立终端或 `tmux` 窗口启动：

   ```bash
   ./scripts/start-asr.sh 0
   ./scripts/start-tts.sh 1
   ./scripts/start-voxturn.sh 2
   ```

2. 启动实时讲课完整应用：

   ```bash
   ./examples/live-lecture/scripts/start.sh
   ```

   启动脚本会先检查四个端口是否被占用，依次拉起服务并轮询就绪接口，全部就绪后打印访问地址。按 `Ctrl-C` 可一次性关闭全部四个进程。

### 部署环境变量覆盖

无需修改 `start.sh`，可直接通过环境变量覆盖监听地址、端口或配置路径：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `INTERAX_CONFIG` | `<仓库根目录>/interax.toml` | 后端 TOML 配置文件路径 |
| `INTERAX_VOICE_CONFIG` | `$INTERAX_CONFIG` | 可选的独立 Voice 配置文件路径 |
| `INTERAX_HOST` | `127.0.0.1` | Work 与 A2A 后端监听地址 |
| `INTERAX_PORT` | `8765` | Work 后端端口 |
| `INTERAX_A2A_PUBLIC_URL` | *（按配置推导）* | 写入 Agent Card 的对外 A2A 地址 |
| `INTERAX_VOICE_HOST` | *（取 `[server].host`）* | Voice 服务监听地址 |
| `INTERAX_VOICE_PORT` | *（取 `[server].port`，默认 `8081`）* | Voice 服务与网页端口 |
| `INTERAX_DEMO_HOST` | `127.0.0.1` | 浏览器 Demo 监听地址 |
| `INTERAX_DEMO_PORT` | `8080` | 浏览器 Demo 端口 |
| `INTERAX_WORKSPACES` | `examples/live-lecture/workspaces` | 后台任务工作区目录 |
| `INTERAX_TOKEN` | *（未设置）* | 可选的后端鉴权令牌。启用时须同时设置 Voice 的 `[a2a.agents.interax].token_env`。 |
| `INTERAX_PYTHON` | `.venv/bin/python` | 启动器使用的 Python 解释器 |

启动脚本仅支持将 `INTERAX_VOICE_HOST`（或 `[server].host`）和 `INTERAX_DEMO_HOST` 设为 `127.0.0.1` 或 `0.0.0.0`。就绪检查和 Demo 上传代理都使用 `127.0.0.1`。

如需更改 A2A 后台端口，请在 `interax.toml` 中修改 `[a2a.agents.interax].url`（例如 `http://127.0.0.1:28766`），`start.sh` 会自动解析该端口。若通过非本机地址访问网页麦克风，请通过 HTTPS 反向代理或浏览器信任的源暴露 Voice 服务。

## 课堂交互功能

课程支持五套主题，也可以自定义配色和字体。可以试着说“用深色科技风讲线性回归，用时间轴展示主要步骤”。同一堂课可以组合宿主直接渲染的版式和交互画板。详见[课程主题和版式](skills/live-lecture/README.zh-CN.md#页面种类)。

- **同步黑板与分步讲授**：课件页面、数学公式与宿主直画图示（`plot`、`flow`、`forces`、`circuit`、`lens`、`light`、`code`、`scene`、`quiz`）与语音讲稿按步同步呈现。详见 [Live Lecture Skill 说明](skills/live-lecture/README.zh-CN.md) 与 [Voice 网页端说明](src/interax_live_lecture/web/README.zh-CN.md)。
- **随时打断与翻页删页**：讲课中随时插话提问，系统自动暂停并在回答后询问是否续讲；支持语音暂停、继续、重讲、按页码或标题词跳页，以及删页（“删掉第 3、5 页”或“删掉这页”，至少保留一页）。
- **多课件切换**：黑板上存在多份课件或插播补充时，可用语音（如“回到原来的课”“切到第二个课件”）或点击顶部标签与“讲这页”在课件间自由切换。
- **后台预备与暂停提议**：开启 `[intent].enabled = true` 后，后台可边聊边预备新课或短板书补充；匹配时通过 `get_task` 快速接手，并在课程暂停静默时温和提议是否放到黑板上讲。右上角“后台预备”状态条默认折叠，展开显示简洁的准备进度。
- **讲义上传**：支持在语音界面或 Demo 工作台上传最多 15 MB 的 UTF-8 `.txt`、`.md` 文件，配置 `[lecture].reader` 后也支持 PDF。

## 课程素材

讲课可以使用存放在 `skills/live-lecture/clips/` 下的现成分步动画。每个动画包含一个 HTML 文件，在 `index.json` 中登记编号、所属 `course`、标题、说明、别名以及每步字幕与讲稿，并可附带同名 `.jpg` 缩略图。仓库内置 63 个中英文 C++ 动画，其他课程动画作为生成产物保存在部署机器上。

- 在 `interax.toml` 的 `[lecture]` 中配置 `clips` 和 `courses` 后，页面左边缘会显示“课程素材”栏，可按课程浏览、按标题搜索并在弹窗中试播。
- 中文会话中，规划模型可复用已勾选课程里的匹配动画，每节课最多改编两页。英文动画可供浏览和试播，英文授课页面由规划模型现场生成。

## 验证

按[浏览器测试环境说明](../../tests/README.zh-CN.md#执行)准备 Chromium，启用画板布局检查和浏览器测试。没有可用的隔离浏览器时，系统仍执行静态校验，但无法检查实际渲染后的布局。

在仓库根目录运行 CPU 安全的完整校验：

```bash
.venv/bin/python -m pytest examples/live-lecture/tests -m 'not integration and not voice_live'
node --test examples/live-lecture/tests/demo_lecture.test.mjs
(cd examples/live-lecture/src/interax_live_lecture/web && npm run typecheck && npm test && npm run build)
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
.venv/bin/python -m ruff check examples/live-lecture/
.venv/bin/python -m pyright --project config/pyright-voice.json --pythonpath .venv/bin/python
```

## 相关文档

- [Live Lecture Skill 说明](skills/live-lecture/README.zh-CN.md)：版式定义、公式渲染、规划记录与演示空跑检查。
- [Voice 网页端说明](src/interax_live_lecture/web/README.zh-CN.md)：网页控件、RTVI 事件与讲义上传格式。
- [Live Lecture Demo 说明](demo/README.zh-CN.md)：共享工作台接入方式。
- [语音模型指南](../../docs/voice-models.zh-CN.md) 与 [运行时说明](../../docs/runtime.zh-CN.md)：语音模型接入及框架运维细节。

包导入说明：`interax-openai` 发行包提供 `interax_work` 命名空间（例如 `from interax_work import Agent`、`python -m interax_work.harness`），上游 `openai-agents` 保持 `agents` 命名空间。实时讲课以完整仓库源码示例交付，复用根目录配置与环境。

讲课助手、播报指令和 Voice Intent 都使用选定的会话语言。使用上面的内置路径时，英文会话自动加载[英文准备指南](guidance/lecture-preparation.en.md)和[英文接手指南](guidance/lecture-handoff.en.md)。上传材料和页面源码保留原文。
