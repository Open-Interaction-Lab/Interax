# 框架 Skills

[English](README.md) | 中文

本目录只存放随 Interax 发布的可复用 Skill。应用专属 Skill 应放在 `examples/<application>/skills/`，框架默认后端不会加载这些 Skill。

| Skill | 用途 |
| --- | --- |
| [`live-slides`](live-slides/README.zh-CN.md) | 创建和修改幻灯片及展示页面。 |
| [`animation`](animation/README.zh-CN.md) | 制作浏览器动画讲解。 |
| [`mini-game`](mini-game/README.zh-CN.md) | 开发轻量的交互式浏览器游戏。 |

实时讲课是独立应用，位于 [`examples/live-lecture/`](../examples/live-lecture/README.zh-CN.md)。它的后端只加载应用自己的 Skill。

## Skill 结构

每个框架 Skill 都提供 `SKILL.md`、机器可读契约、视觉模板和运行所需材料。新建或修改 Skill 前，请先阅读[二次开发指南](../docs/extensions.zh-CN.md)。
