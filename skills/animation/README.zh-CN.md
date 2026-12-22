# Animation Skill

[English](README.md) | 中文

动画与教学场景应用。用 `client.createSession({ application: "animation" })` 创建 Session，再请求 CSS/SVG 动画、概念演示或渲染视频。

## 文件

- `SKILL.md`：浏览器优先动画、阶段组织与可选视频规则。
- `items.json`：heading、stage、scene、caption、video 的粒度与 revision 策略。
- `visual.json`：全画布、大舞台与说明槽位，以及场景切换指导。
- `config.toml`：根 Agent 上限与动画 Skill 绑定。
- `tools.json`：Renderboard、原生 Web Search/Fetch、可选 `remotion_render` 与私有工作区读取的 allowlist 声明。
- `example.py`：按请求选择浏览器动画或视频，并支持显式格式分类。
- `materials/page.html`：带图形与视频默认样式的场景页面壳。
- `remotion/`：可选视频项目、场景模板与渲染设置。

## 示范委托

```text
做一个受重力影响、持续弹跳的小球动画，并显示说明文字。
讲两个教学主题，每个主题包含图示、公式和简短说明。
把这段教学渲染成 MP4。
```

浏览器验收检查动画实际运行；视频渲染是独立可选能力，与浏览器动画分别记录结果。

`tools.json` 只声明能力名称和可见性，不创建函数。`renderboard_operation` 与 `workspace_read` 是协议声明；`remotion_render` 对应框架内置工具，`web_search` 与 `web_fetch` 用于网页查证。

教学主题涉及当前事实、人物、公式、单位、日期或引语时，Worker 会先搜索并优先使用返回正文；只有正文缺失、被截断或需要指定来源时才抓取页面。材料已经齐全的纯概念动画直接绘制，保持原有响应速度。

## 交付策略

浏览器动画是默认路径。一个动画请求创建一个自包含 stage Item，页面加载后立即运动，控制不依赖外部库。多概念教学为每个概念创建 Page 与稳定 stage 身份；同一概念的后续阶段复用该 Item，形成依次提交的 revision 链，并把有用历史保留为隐藏 Item。

明确要求 MP4 或视频时，`example.py` 选择视频路径，先交付可见 storyboard，再调用 `remotion_render`，把真实输出的 `asset_url` 放入 `video` Item。revision abstract 说明实际播放、运动或渲染结果。
