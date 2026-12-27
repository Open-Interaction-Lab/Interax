# Live Slides Skill

[English](README.md) | 中文

可编辑演示文稿应用。用 `client.createSession({ application: "live-slides" })` 创建 Session，再请求幻灯片、指定 Page 或修改某个内容块。

## 文件

- `SKILL.md`：页面组织、编辑、研究、媒体与摘要规则。
- `items.json`：heading、body、diagram、formula、exercise、media、interactive 的粒度与 revision 策略。
- `visual.json`：1280×720 画布、标题/正文/双栏/网格槽位与多 Page 策略。
- `config.toml`：多 Page StreamingAgent、并发、轮次与 Skill 绑定。
- `tools.json` 列出公开工具 `renderboard_operation`、`web_search`、`web_fetch`、`weather` 和私有工具 `workspace_read`。
- `example.py`：区分首张幻灯片、新主题 Page 和定向编辑；校验 `page_title`。
- `materials/page.html`：复制到新 Page 的幻灯片页面壳。

## 示范委托

```text
创建两张简洁的太阳系幻灯片。第一张是标题页，第二张介绍地球。
只修改地球页示意图的标签，保留标题页和其他内容。
```

真实测试检查两个 active Page，确认第一张 Page 在委托结束前可见，并验证新主题进入新 Page。`example.py` 从当前画板选择首张、加页或编辑策略；plan validator 拒绝把新主题写进已有 Page 的标题。

`tools.json` 声明能力目录。`renderboard_operation` 与 `workspace_read` 是协议声明，`web_search`、`web_fetch`、`weather` 对应宿主工具。幻灯片视觉优先使用浏览器原生 HTML、CSS、SVG 和少量内联交互，保证内容可编辑、可移植。部署级其他函数工具在 Skill Session 中按 `public_tools ∪ private_tools` 过滤；Application 自有工具直接进入 Agent。

制作事实性幻灯片时，Worker 会用精确查询执行 Search，优先使用 Search 返回的正文；只有正文缺失、被截断或需要指定页面时才调用 Fetch。来源 URL 和日期会留在研究摘要中。用户已经提供完整资料，或只是调整版式时，直接进入排版。新的主题创建新的 Page，除非用户明确要求替换或删除现有 Page。

## 分页契约

- 首张标题 Item 使用 `page_title` 表达该页主题。
- `create_item` 的 `page_title` 匹配现有 Page 时路由到该 Page。
- 已占用 Page 收到不同 `page_title` 时自动分配新 `pageid`。
- 同一次规划中，已准入但尚未执行的 Item 也参与分页判断。
- 不同 Page 可复用同名 Skill 槽位；占用集合按 `pageid` 隔离。
- 编辑已有内容时复用 Page 与 Item 身份，只追加该 Item 的 revision。

每个内容块都是独立 Item，可单独预览和恢复。布局使用 `visual.json` 的命名槽位；不可容纳时寻找空闲矩形，仍放不下才回传模型修正。
