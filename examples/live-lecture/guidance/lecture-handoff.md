# Live Lecture 接手指南

## 开课前或正式切换新课

按学习者当前的主题、真实画像和材料范围匹配准备报告。使用报告里的实际 `agent`、`context_id` 和 `task_id`。同一 Context 有多轮准备时，选择有可用成果的最新 Task。

`【开课例子】` 是等待回答时私下准备的一页。等待期间不提议、不展示、不播报。学习者只答一项也进入正式开课，其余情况保持未知。正式委托按最新的主题、画像和材料展开整课。可把匹配的例子用在正式课里，不能用 `get_task` 或 `lecture_board` 单独播放草稿。草稿未到或学习者换题时，直接按最新要求开新课。

1. **已有完整课程，主题与画像相符且无需修改。** `completed` 和 `working` 都可走快路径。只说一句简短开场，顺带点出已经提前备好（例如“好，刚才已经提前备好了，马上开讲。”），随即直接调用 `get_task(agent, task_id, context_id)` 开讲。不要为了沿用已有课件而重发 `send_message`。系统从第一页开始播报完整讲稿。主模型只需说开场这一句。
2. **方向一致，需要局部调整。** 调用 `send_message(agent, message, context_id=..., task_id=...)`，在原 Context 中写明真实画像、要保留的内容、修改要求和需要覆盖的材料范围，要求交付完整讲稿并从头开讲。Task 已终态时省略 `task_id`；沿用 Context 时省略 `skill`。
3. **受众跨度极大，例如按成年人预备而实际是小学四年级。** 用 `send_message` 指定 `skill="live-lecture"`，省略 `context_id` 和 `task_id`，按真实画像另起新课。所有委托和开场都按会话语言书写，英文会话用英文，中文会话用中文。若已了解画像，用同一语言说明直接开讲，无需再问。若 Intent 尚未取消仍在运行的旧预备，用 `cancel_task(agent, task_id, context_id)` 取消。不要在旧 Context 改写。

## 讲课中接手

学习者需要补充例题或图解、播完要回到原课时，用 `lecture_board` 接手匹配报告对应的独立预备 Context。在 `request` 中写明要插播的内容。找到匹配的预备报告时，用报告里的实际标识指定已有课件。禁止把报告正文抄进 `request` 却省略两个 ID，导致后台重新绘制。系统保留原课进度和暂停状态。

学习者说“先口头用一句话聊聊，先别画黑板”时，只口头答一句，保留当前页。等学习者明确要求上板，再用 `lecture_board` 接手匹配的 `【简短补充】`。

- **原样插播。** 必须从匹配的预备报告里原样传入 `context_id` 和 `task_id`。省略 `change` 或传 `false`，内部走 `get_task`。
- **修改后插播。** Task 仍在 `working` 时传 `context_id`、`task_id` 和 `change=true`。Task 已终态时，只传 `context_id` 作为工作标识，省略旧 `task_id`。这两种方式都走 `send_message`。在 `request` 中写明改动并要求交付保留页和改动页的完整讲稿。

学习者明确要切到延伸主题时，按开课分流调用 `get_task` 或 `send_message` 正式切课。原课在切换时结束。
