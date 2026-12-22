# 实时讲课工作台前端

[English](README.md) | 中文

前端源码位于根目录 [`demo/web/`](../../../../demo/web/)，框架和 Live Lecture 部署共用这套页面。页面读取 STATUS、呈现讲稿页面，并保留学习者选项与讲课控件。

Live Lecture 启动器把工作台 `/upload` 接到 Voice 服务 `/lecture/material`。材料读取器提取讲义，讲课应用会把文本附加到学习者下一条请求。`interax/` 同源前缀负责把 SDK 请求转发到 Work。

详见[共享工作台指南](../../../../demo/web/README.zh-CN.md)和[应用指南](../../README.zh-CN.md)。
