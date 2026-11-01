# GTTA 模型输出异常处理审计与优化方向

审计日期：2026-11-01。范围为本地固定版本 GTTA 的 **BFCLv3 DG** 实现，不外推到其他 benchmark 或后续版本。上游 commit：`24ba3040d3131ca49367ec12898e2150eb31aa5d`。

## 结论与归因修正

不能把本地此次中断直接归因为“GTTA 原项目完全没有模型输出异常处理”。原项目有部分容错，但不同阶段的处理不一致。

**本次提取 JSON 错误在上游 notebook 中会被捕获；本地 CLI 未保留该捕获，因此错误向外传播并终止整条 `run`。** 这是本地重写相对于上游的容错差异。上游仍存在日志格式限制、解析脆弱、失败状态不明确和部分异常边界缺失等可优化问题。

原项目使用多个 notebook 单元格和推理脚本，没有与本地 `gtta run` 完全等价的统一进程。因此，原项目的未捕获异常应描述为“终止当前单元格/调用，后续流程需要人工处理”，不能未经验证就描述为“整个 GTTA 项目进程退出”。

## 各阶段的实际处理

| 阶段 | 上游行为 | 局限及中断边界 |
|---|---|---|
| 探索调用解码 | `BaseHandler.inference_multi_turn_prompting_exploration` 捕获解码异常，记录 handler log，并 `break` 退出当前探索循环 | 不会仅因这次解码失败直接抛到外层；没有在此处进行格式纠错重试，该任务可能没有有效工具交互 |
| 交互日志格式化 | 2 项日志被当作错误步骤跳过；3 项日志正常格式化；其他非空长度抛 `ValueError` | 先添加 Step 标题再跳过错误内容，全失败轨迹可能只剩标题。未知日志长度的异常发生在提取解析 `try` 外，可终止当前单元格 |
| 规则提取 JSON | 贪婪正则 `r"\[.*\]"` 抽取内容，再调用 `json.loads`；裸 `except` 打印错误后继续 append | 本次错误不会在这里终止单元格。失败结果可能作为字符串进入中间数据，后续清理仅保留字典，可能静默丢失该轨迹的规则；若错误对象被解析为字典，又可能被当作规则保留，因为未验证规则字段 |
| 提取模型请求 | `get_llm_message(prompt)` 位于上述解析 `try` 外 | SDK 重试耗尽后仍抛出的请求异常不由该循环捕获，可终止当前单元格；仅依据源码边界判断，本次未进行服务失败注入 |
| 规则过滤 | `json.loads` 有裸 `except`，打印后继续保存变量 | 解析错误本身不在此处中断，但可能把字符串保存在期望为规则数组的位置；模型请求同样位于解析 `try` 外，没有统一的逐域失败状态 |
| 目标合成 | `json.loads` 失败时打印错误，保留原始字符串后继续 | 没有确保输出是目标列表；后续代码直接遍历 `goals`，若是字符串会按字符遍历，存在错误数据继续传播的风险 |

上表中的裸 `except` 不等于完善的恢复机制：它既没有明确区分有效空结果和失败，也不保证后续数据类型正确。

## 本地实例与离线验证

运行目录：`outputs/local_qwen_reproduction`。日志记录 2026-11-01 16:02:14 提取任务 `extract/multi_turn_gorilla_file_system_0` 失败。

1. 探索模型返回 `[pwd]`，官方解码失败，没有对应工具执行结果。
2. 格式器输出仅有环境、目标、`Interaction Log:` 和 `Step 1:`，没有该步骤的 action/environment 内容。
3. 提取模型正常结束（`finish_reason=stop`），返回 fenced JSON 错误对象，含 `error: "Incomplete Interaction Log"`，并非规则数组。这次不是输出截断或网络错误。
4. 贪婪正则匹配到了错误说明字符串中的 `[ls()]`、`[touch()]` 等示例，`json.loads` 报 `Expecting value: line 1 column 2 (char 1)`。
5. 本地 `extraction_array()` 无异常捕获，该错误传播至 extract、filter、freeze、run，进程退出。

**验证方法：** 读取此次 `requests.jsonl` 中保存的原始响应，替换上游 notebook 的模型调用函数；按顺序执行 `extract_dynamics.ipynb` 的单元格索引 2、4、5（索引从 0 开始），不发起网络请求。结果为：

```text
Error parsing dynamics for environment gorilla_file_system and task 0
GorillaFileSystem: 0
intermediate result type: str
final cleaned rules: []
```

该离线重放证明的是：**同一响应在上游提取/清理路径不抛出异常，并最终丢弃这条失败结果。** 不证明上游对所有模型异常都能恢复，也不是模型能力或完整任务成功率评测。

## 审计时记录的优化方向

以下是本次审计最初提出的方向。随后已按用户授权实现鲁棒调用解码接入、结构验证、无证据处理和逐任务隔离，具体行为及未涵盖边界以 [容错流水线差异记录](RESILIENT_PIPELINE.md) 为准；不据此改写上述上游审计结论。

1. **先识别有效交互。** 对没有成功执行工具的轨迹标记 `no_evidence`，避免把只剩标题的日志交给提取模型；保留原始失败步骤用于审计，不补造规则。
2. **用 JSON 解码边界代替贪婪正则。** 识别顶层对象/数组及代码围栏；错误对象应报告为提取失败，而非继续扫描其中的字符串、拼接括号或伪造空数组。
3. **显式验证规则结构。** 提取/过滤均要求规则数组和必要字段；不能仅凭 `isinstance(dynamic, dict)` 把错误对象当作有效规则。
4. **按任务/领域隔离失败。** 对格式化、请求、解析分别记录 `format_error`、`request_error`、`parse_error`；继续处理独立任务并汇总失败清单。允许仅重试失败项，并保留原响应与重试来源。
5. **区分失败与有效空结果。** `no_evidence`、解析失败和合法 `[]` 不得统一计为成功。报告有效探索/提取覆盖率、丢弃数、重试数及额外请求成本，避免“流程完成”掩盖规则缺失。
6. **明确冻结策略。** 调试运行可容许部分失败继续；正式实验需定义失败门槛或显式允许不完整结果，避免静默冻结不完整规则并称为严格复现。
7. **按需启用格式纠错。** 解码修复或重试是额外算法/预算因素，应单独开关并进行对照；不能仅凭流程通过就声称任务成功率提高。

## 源码与现场依据

- [上游探索循环](../third_party/GTTA/BFCLv3/berkeley-function-call-leaderboard/bfcl/model_handler/base_handler.py)：`inference_multi_turn_prompting_exploration`，解码 `try/except` 及循环退出。
- [上游提取/过滤 notebook](../third_party/GTTA/BFCLv3/berkeley-function-call-leaderboard/notebooks/extract_dynamics.ipynb)：单元格索引 1（格式化）、2（提取）、4/5（展平/清理）、7/8（过滤）。
- [上游目标合成 notebook](../third_party/GTTA/BFCLv3/berkeley-function-call-leaderboard/notebooks/synthesize_exploration.ipynb)：单元格索引 2（生成及解析）、7（目标遍历）。
- [本地提取实现](../gtta/paper.py)：`format_interaction`、`extraction_array`、`PaperRun.extract`。
- [现场运行日志](../outputs/local_qwen_reproduction/run.log)、[请求与原始响应](../outputs/local_qwen_reproduction/requests.jsonl)、[对应探索缓存](../outputs/local_qwen_reproduction/exploration/multi_turn_gorilla_file_system_0.json)。
