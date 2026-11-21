# 鲁棒调用解码

> **2026-11-01 接入当前入口：** `PaperRun` 的模型替换协议已支持本文模块，`configs/local.json` 使用 `flexible` 与 1 次纠错；提取/过滤另有结构验证和失败隔离，见 [当前容错流水线](RESILIENT_PIPELINE.md)。下文历史小样本配置示例只描述旧入口。

> 2026-11-01：`deepseek_flexible` / `featherless_flexible` 同名 JSON/YAML 已改为论文协议的模型替代配置，使用官方解码；不能再用这些文件开展本文的鲁棒解析实验。配置命名保留历史名称，当前用途见 [MODEL_SUBSTITUTION.md](MODEL_SUBSTITUTION.md)。

`gtta/decoding` 是不访问模型或环境的解析模块。`agent.py` 负责有限格式纠错与执行；默认 `official` 保留原有解码、停止判断和轮次结束语义。现有官方实现仍在 `upstream.py`，由 `decoding/official.py` 引用，避免复制后漂移。

## 配置与运行

如需单独研究鲁棒解码，复制 `configs/deepseek_smoke.json` 为 `configs/robust_experiment.json`，在副本中添加以下配置，不额外增加纠错请求：

```json
{
  "decoding": {
    "mode": "flexible",
    "extract_unique_call_block": true,
    "accept_json_calls": true,
    "normalize_bare_json_constants": true,
    "repair_attempts": 0
  }
}
```

`repair_attempts` 可设置为 1 或 2；作用于每个动作步骤，额外请求受客户端全局请求预算限制，计入正常 ledger。格式纠错不消耗环境动作步，但会增加模型成本。空回复和自然语言结束不触发纠错。

使用支持 Python 3.10+ 的环境，例如本机 `/opt/miniconda3/bin/python3`：

```bash
/opt/miniconda3/bin/python3 -m gtta prepare --config configs/robust_experiment.json --split-file data/splits/robust_experiment.json
/opt/miniconda3/bin/python3 -m gtta explore --config configs/robust_experiment.json --split-file data/splits/robust_experiment.json --run-dir outputs/robust_experiment
```

第二条命令会调用模型。实现验证阶段没有运行它。使用新输出目录；源代码或配置变化都会拒绝复用旧运行身份。新增子模块也纳入源文件指纹和代码快照。

## 支持与边界

- 完整 Python 风格调用、单一完整调用块周围的说明文字、完整 Markdown 围栏。
- JSON 数组或单对象，字段为 `name` 和 `arguments`，也支持 `parameters` 别名；两个参数字段不能同时出现，不接受其他字段或重复 JSON 字段。
- 裸 `true/false/null` 转为布尔值或 None；引号内的文本不转换。所有调用随后按工具文档检查函数、必需参数、未知参数、基础类型、数组元素和显式 enum。
- 参数仅接受字面量；不求值算术或属性表达式，不猜测文件名引号，不补缺失参数，不把位置参数映射成命名参数。
- 独立的多个调用列表会拒绝，不自动拼接或选第一个。单一列表中的多个调用可以批量执行；不增加“只允许一个调用”的额外限制。
- 完整解析优先。显式结构化输出损坏时，不从内部数组挽救片段。围栏外的单个调用块通过识别字符串、转义和括号层级扫描提取。
- 只有 `###STOP` 独立回复或空调用列表才标记 explicit_stop；包含调用参数的 STOP 不触发停止。自然语言包括附带停止说明归为 text_only_end。任何终止状态都不代表任务成功。

当前验证器实现 BFCL 两域所需的常用 schema 子集，不是完整 JSON Schema 引擎。文档只在自然语言 description 中列出的枚举、范围和跨参数约束没有被猜测为强制 schema；仍由环境反馈和评分判断。目标生成、提取、过滤所用 json_array 不在这次调用解码变更范围内。

## 记录与实验

每个灵活模式步骤保存 `decode_attempts`（原回复、解析状态、规范化调用及转换记录），以及最终 `decode_status`；成功时保存 `executed_assistant`、`decode_transformations` 和实际执行的 `calls`。原始 `assistant` 保留最初回复。提取阶段使用实际被执行回复，避免把失败的初始回复作为交互证据。

`decode_errors` 在灵活模式中只计纠错耗尽后的 format_error / invalid_arguments。empty_response、text_only_end、explicit_stop 分别记录为停止原因，不混入该计数。历史官方模式计数口径不变，两者的 decode_errors 数量不能直接比较。

课程 BFCL base 和留出评测对策略生成和格式纠错使用同一 token 上限。服务报告 `length` 时，轨迹以 `generation_limit` 结束该题，评分为 `pipeline:generation_limit`。部分响应只保存在请求账本中，既不送入解码器，也不进入后续上下文。服务报告 `abort` 时按模型请求故障处理，部分响应同样只保存在请求账本中。

格式纠错前没有候选动作被执行；纠错消息只包含解析错误和格式要求，不包含隐藏环境状态或参考答案。

建议分别比较官方模式、本地灵活模式、灵活模式加纠错；报告官方评分、零交互轮次、恢复类别、请求数、token 和延迟。解析恢复率不能替代任务成功率。

## 离线验证

```bash
PYTHONDONTWRITEBYTECODE=1 /opt/miniconda3/bin/python3 -m unittest discover -s tests -v
/opt/miniconda3/bin/python3 scripts/replay_decoding.py --output outputs/decoding_validation_20261028/replay.json
```

离线回放只解析当前保存的错误步骤，不执行环境，不调用模型；恢复目录包含重复历史，样本数不代表独立实验数。完整结果见回放 JSON，目录仍变化时重新运行可能得到不同样本数。
