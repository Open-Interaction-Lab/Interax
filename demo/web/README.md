# Shared Workbench browser

English | [中文](README.zh-CN.md)

This browser is shared by framework and application deployments. It polls STATUS and renders pages through the Interax SDK. Incremental page updates preserve unchanged iframe state. Item revision previews remain local until `restoreItem()` is confirmed. Lecture controls activate when the selected Skill provides a narration script.

The same-origin `interax/` prefix carries SDK requests to Work. The generic deployment exposes framework Skills. Live Lecture uses this browser with its application backend and `live-lecture` Skill. Its launcher connects `/upload` to the Voice service's `/lecture/material` route for [handout upload](../../examples/live-lecture/src/interax_live_lecture/web/README.md).
