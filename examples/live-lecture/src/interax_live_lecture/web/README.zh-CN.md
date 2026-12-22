# Live Lecture 语音前端

[English](README.md) | 中文

Live Lecture 通过五个插槽扩展 [Interax Voice 共享外壳](../../../../../src/interax_voice/web/README.zh-CN.md)，复用对话抽屉、设置和 `?board=off`。

## 开始讲课

空画板显示三条例句。点麦克风说出主题即可开讲。宽屏双轨字幕各显示两行，窄屏跟随当前说话方。

左上角“课程与讲义”可预加载课程、搜索和预览动画、上传讲义。按钮旁显示已选数量。

讲义限 15 MB，支持 UTF-8 `.txt`、`.md` 和配置 `[lecture].reader` 后的 PDF。未通话时也可通过 HTTP 上传，查看文件名、字数和 PDF 页数（如有）。浏览器保留提取的文本，接通后通过 `lecture-material` 发送一次。

## 跟随讲课

顶栏切换集合，标题旁的徽点显示讲课状态。画板下沿可以翻页，点击页码打开目录，查看正在讲授的页。

下沿左侧的“暂停”和“继续”保留浏览页。“重讲这页”和“讲这页”分别通过 `lecture-control` 发送 `repeat` 和 `goto`，用 `htmlId`、`pageId` 指定开讲页，开讲后恢复跟随。浏览别页时，点击“回到讲课”或选回讲授页也会恢复跟随，保留播放状态。可开口要求讲上一页或下一页。

跟随时，`lecture_cue` 选页并通过 `lecture:cue` 向 iframe 同步步序，重载后重发。`asked: true` 恢复跟随，`step: null` 展示整页。`lecture-view` 上报浏览页，`lecture-choice` 转发 `lecture:choice` 答题事件。打断时，`lecture_duck` 压低播放音量。

通话条上方的状态微胶囊只显示优先级最高的一项，依次为进行中的 A2A 委托（30）、写下一页（20）、意图准备（10）。顶部 Toast 提示重连进度，成功后消失，失败时提示重新通话。

## 模块与构建

| 模块 | 职责 |
| --- | --- |
| [`main.ts`](src/main.ts) | 装配共享外壳与语音传输，挂载 `topLeft`、`stageEmpty`、`overlays` |
| [`lecture-board.ts`](src/lecture-board.ts) | 适配共享画板，挂载 `headerBadge` 和 `boardControls` |
| [`lecture-intent.ts`](src/lecture-intent.ts) | 整理给学习者看的准备摘要 |
| [`courses.ts`](src/courses.ts) | 选择课程、搜索和预览动画 |
| [`material.ts`](src/material.ts) | 上传讲义，保留待交付的文本 |
| [`rejoin.ts`](src/rejoin.ts) | 断线重连 |

在本目录运行，需 Node.js 22.18 或更新版本。

```bash
npm ci
npm run typecheck
npm test
npm run build
```

构建打包共享 TypeScript、AudioWorklet、CSS 和应用资源。语音服务提供 `dist/`，其中 `index.html` 引用带内容哈希的资源。[应用部署说明](../../../README.zh-CN.md)

## 界面语言

首次访问默认显示英文。连接前可在顶栏选择中文或英文。同一浏览器下，两个同源客户端共用本地保存的语言偏好。连接中、通话中或已有消息或页面时，语言按钮会锁定。选择“设置 → 新对话”可结束通话并解锁按钮。已有内容保留原来的语言。
