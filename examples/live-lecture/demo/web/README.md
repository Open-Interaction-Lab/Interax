# Live Lecture workbench browser

English | [中文](README.zh-CN.md)

The browser source lives in the root [`demo/web/`](../../../../demo/web/) directory and is shared by the framework and Live Lecture deployments. It polls STATUS, renders pages through the Interax SDK, and includes the learner-choice and lecture presentation behavior.

The Live Lecture launcher connects the shared `/upload` endpoint to the Voice service's `/lecture/material` route. The existing material reader extracts the handout and the lecture application includes it with the learner's next request. The same-origin `interax/` prefix carries SDK requests to Work.

See the [shared workbench guide](../../../../demo/web/README.md) and [application guide](../../README.md).
