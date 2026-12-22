# 共用工作台前端

[English](README.md) | 中文

框架和应用部署共用此页面。页面读取 STATUS、呈现计划、画板、Item 版本和回答。选中的 Skill 返回讲稿步骤时，页面会启用讲课控件。

浏览器通过同源 `interax/` 路由访问 Work SDK。根目录部署开放基础 Skills。Live Lecture 部署使用应用后端与 `live-lecture` Skill。

Live Lecture 启动器将 `/upload` 转发至 Voice 服务的 `/lecture/material`，用于[上传讲义](../../examples/live-lecture/src/interax_live_lecture/web/README.zh-CN.md)。通用 Demo 未配置 Voice 服务时隐藏上传控件。

运行方式见 [工作台说明](../README.zh-CN.md)。
