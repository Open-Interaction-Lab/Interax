# Mini Game Skill

[English](README.md) | 中文

可玩游戏参考应用。用 `client.createSession({ application: "mini-game" })` 创建 Session，再请求点击游戏、跳跳乐或对现有游戏的定向调整。

## 文件

- `SKILL.md`：可玩优先行为、初始状态与固定跨组件事件协议。
- `items.json`：heading、arena、controls、HUD、rules 的粒度、稳定身份与 revision 策略。
- `visual.json`：单件全画布槽位与含 arena、controls、rules 的丰富游戏布局。
- `config.toml`：根 Agent 上限与游戏绑定。
- `tools.json`：Renderboard、原生 Web Search/Fetch 与私有工作区读取声明。
- `example.py`：区分首次可玩构建与后续定向调优。
- `materials/page.html`：游戏页面壳，包含键盘焦点与触控按钮基础样式。

## 示范委托

```text
做一个小型点击游戏：Star 按钮让可见分数从 0 增加。
做一个跳跃跑酷游戏，支持方向键和屏幕按钮，显示分数并允许重开。
把跳跃高度调低，让第二个平台仍可到达。
```

真实验收打开生成游戏、进入初始场景、验证移动或计分并检查重开。一个模糊请求默认创建一个自包含 arena Item；只有用户明确要求独立表面或后续需要定向修改时，才拆出 controls、HUD、rules。

## Web 查证

游戏依赖当前规则、纪录、人物、赛事、API 或版本时，Worker 先用精确查询搜索，并优先使用 Search 返回的正文；正文缺失或被截断时再抓取关键页面。纯机制实现和用户已给全部素材的任务直接构建。

## 事件协议

组件只使用以下信封：

```js
parent.postMessage({ type: "interax-component-event", topic, payload }, "*");
```

| topic | payload |
| --- | --- |
| `score:update` | `{score, best, height}` |
| `game:control` | `{direction: "left" \| "right" \| "stop"}` |
| `game:command` | `{command: "restart"}` |

arena 启动时发布 `score:update`，分值保持为对象字段。接收方从 `event.data.payload` 读取命令。页面壳只广播给其他组件，不回送源 iframe，并在新组件加载后重放最新 topic。

## 可玩契约

- 每次 arena revision 都是完整可运行场景。
- 初始画面立即可交互：点击游戏显示分数 0；平台游戏有玩家和可到达地面。
- 启动与每次重开都发布一次完整的 `score:update` 初始快照，即使数值与上一事件相同。
- 键盘和指针都能操作。
- 指针控件带稳定行为标记：

```html
<button data-control="left">←</button>
<button data-control="right">→</button>
<button data-control="jump">Jump</button>
<button data-control="restart">Restart</button>
```

可见标签使用用户语言；`data-control` 是测试与宿主验收的稳定契约。

按钮与指针目标在静止状态保持固定位置。动画用于计分、粒子、背景或按下时的短暂反馈；持续浮动的按钮会移动真实命中区，触屏和自动化输入都难以稳定触发。

`items.json` 为 arena 设置 20,000 字符生成上限，controls 使用 9,000 字符上限。`auto_focus=true` 让 arena 在渲染后获得键盘焦点。事件信封、topic 与 payload 由领域协议约束；平台游戏使用稳定的 `data-control="left/right/jump/restart"`，点击游戏直接暴露请求的点击目标，并在可重开时提供 `data-control="restart"`。这些约定由 `SKILL.md` 指导，真实浏览器验收检查行为。
