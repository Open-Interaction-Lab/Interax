# 澄清决策评测

[English](README.md) | 中文

独立评测语音流水线所用的开场与多轮确认提示词。评测不启动麦克风、Pipecat 流水线或后台任务。

- `cases.json`：19 个有序对话用例，覆盖 ASR 错误、否定、故意错字、大任务、部分确认、显式更正、渠道冲突、附件说明、回滚歧义、延后意图，以及在已交付的幻灯片上追加十页北京介绍。
- `__main__.py`：用例校验、调用真实配置模型执行，以及对已保存预测打分。
- `__init__.py`：包入口。

用例 ID、渠道、期望标签、代码和文档使用英文标识，中文只出现在对话提示内容中。期望标签不会进入模型输入。理解阶段与执行阶段的追加确认共用同一套策略提示词。

## 命令

在仓库根目录、使用已安装的项目环境运行：

```bash
.venv/bin/python -m interax_voice.eval validate
.venv/bin/python -m interax_voice.eval run --config interax.toml --output /tmp/clarification-results.json
.venv/bin/python -m interax_voice.eval run --case asr_unknown_brand --config interax.toml
.venv/bin/python -m interax_voice.eval score --predictions /tmp/predictions.json --output /tmp/scores.json
```

未以 editable 方式安装时，加上 `PYTHONPATH=src`。离线校验与打分只需要 Pydantic 和源码包；真实执行还会使用根配置中的 Provider、凭据和迁移的 Agent / Runner，代码中不硬编码其他 Provider 或密钥。每个用例使用独立的模型历史、不带工具、只跑一轮，超时由 `--timeout` 设置（默认 60 秒）。

预测文件是以用例 ID 为键的对象：

```json
{
  "asr_unknown_brand": {
    "decision": "ask",
    "focus": "entity",
    "question": "Which coffee brand do you mean?",
    "goal": ""
  }
}
```

缺少预测的用例判为失败。报告记录期望与实际决策、是否通过以及真实延迟；有用例失败时退出码非零。模型输出必须是合法 JSON，格式错误、超时和模型错误都判为失败，不做静默修复。

## 打分范围

确定性打分检查：路由决策（`ask/defer/proceed/answer`）完全一致、澄清焦点正确、ask 时有非空且简短的问题、defer / proceed / answer 时不提问、proceed 前有非空目标。它不评判生成问题或目标的全部语义细节，这部分需要查看报告中的实际输出。`validate` 只检查用例文件，不能当作模型准确率汇报。

评测只输出 JSON。源策略中的动作标签声明适用于语音回复，评测会显式屏蔽这些展示标签。
