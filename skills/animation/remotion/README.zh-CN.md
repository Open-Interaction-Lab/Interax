# Remotion 运行时资源

[English](README.md) | 中文

Animation Skill 的视频模板与渲染配置，随 Skill 一起发布。

- `package.json`、`package-lock.json`：Node 依赖及锁文件。
- `src/`：composition 和场景组件。
- `render.json`：视频宽高、帧率、默认时长和最大时长；二次开发在此调整。

## 安装与使用

视频导出使用 Node.js、npm 与 Chromium。在仓库根目录执行：

```bash
cd skills/animation/remotion
npm ci
npx remotion browser ensure
```

Interax Work 的 Remotion 工具读取本目录模板、依赖与 `render.json`，在任务声明的输出位置生成视频。
修改分辨率、帧率和时长时同步检查 composition 的参数；更改 Node 依赖后更新锁文件。
HTML / CSS 动画通过浏览器直接运行，视频导出作为单独能力验收。
