# GTTA baseline：实现映射与复现边界

> **2026-11-01 当前流水线更新：** 鲁棒调用解码已接入 `PaperRun` 的模型替换协议；同时增加规则结构验证、无证据处理和任务级失败隔离。启用方式、与官方循环/评分路径的差异、缓存和失败统计见 [容错流水线差异记录](RESILIENT_PIPELINE.md)。以下历史协议说明不能替代该记录。

> **2026-10-30 范围说明：本文记录历史小样本 CLI。** 完整 BFCLv3 DG 的独立入口为 `python -m gtta.paper`，配置 `configs/bfcl_paper_dg.json`；以 [BFCL_PAPER_DG.md](BFCL_PAPER_DG.md) 为准。历史官方模型配置只对齐了部分模型/解码设置，不能据此声称论文协议已经完整复现。

> 2026-10-24 更新：固定 10 题测试现已全部完成，三组分别为 6/10、5/10、5/10。下文“未执行最终测试”等表述记录的是 2026-10-19 的历史状态；当前结论以 [10 题测试报告](TEST_RESULTS.md) 为准。

本次范围是 Project 9 Part 1：非参数环境 grounding 的可运行复现。实现按官方 GTTA 的 BFCLv3 工作流展开；没有将新记忆机制冒充 baseline。

## 官方代码对应关系

上游固定到 `r2llab/GTTA@24ba3040d3131ca49367ec12898e2150eb31aa5d`。下表上游路径均相对于 `third_party/GTTA/BFCLv3/berkeley-function-call-leaderboard/`。

| 环节 | 上游依据 | 本项目入口 |
|---|---|---|
| 探索目标生成 | `notebooks/synthesize_exploration.ipynb`、`prompts/goal_synthesis.txt` | `gtta/pipeline.py::Pipeline.synthesize` |
| 探索策略 | `bfcl/constants/exploration_prompts.py::EXPLORATION_SYSTEM_PROMPT` | `gtta/agent.py::run_episode(exploration=True)` |
| 模拟工具执行 | `bfcl/eval_checker/multi_turn_eval/multi_turn_utils.py::execute_multi_turn_func_call` | `gtta/upstream.py::Environment.execute` |
| 日志转规则 | `notebooks/extract_dynamics.ipynb`、`prompts/env_dynamics.txt` | `gtta/agent.py::interaction_text`、`Pipeline.extract` |
| 规则过滤 | `prompts/filter_env_dynamics.txt` | `Pipeline.filter` |
| 无适应／DG 提示词 | `bfcl/constants/default_prompts.py`、`bfcl/constants/env_dynamics_prompt.py` | `gtta/upstream.py::system_prompt` |
| 工具响应回传格式 | `bfcl/model_handler/utils.py::format_execution_results_prompting` | `run_episode` 中的 `repr([{role, name, content}])` 用户消息 |
| 多轮状态与响应评估 | `bfcl/eval_checker/multi_turn_eval/multi_turn_checker.py::multi_turn_checker` | `gtta/upstream.py::grade` |

没有使用替代的玩具 API 产生 baseline 分数。两域实际操作来自上游 `gorilla_file_system.py` 和 `vehicle_control.py`；检查器也直接导入，不修改上游文件。

## 固定协议

开发子集共 4 题，依次为 `multi_turn_base_12`、`37`、`64`、`66`（实际 ID 均带 `multi_turn_base_` 前缀）。上游开发／测试划分互不重叠，随后按域分层，以 `SHA256([seed, id])` 排序选取前 N 题，种子为 42。清单与原文件哈希写入 split 文件。

文件系统探索初态取上游开发任务 `multi_turn_base_3`；车辆探索初态取 `multi_turn_base_66`。只取 `initial_config`，不使用这些任务的问题或答案生成探索目标。每个探索 episode 从同一个域的初态重置。车辆任务 66 同时属于开发评测，因此它的环境实例已在探索期间出现；这是开发数据上的环境适应，不是独立测试泛化结果。原始规则组可能复用实例值，其影响正是过滤消融需要观察的内容。

最终 10 题预先固定；没有运行其策略推理、规则提取或评分。最终评估只有在开发评估完成且显式执行 `freeze` 后才允许开始。锁固定运行身份、规则、证据与测试 ID。已经完成的 episode 结果只读复用；更改代码或配置需要新运行目录。

每个评测任务重置环境和会话，三个条件使用相同模型、温度、任务顺序和步骤预算。规则在评测期间保持不变；没有利用后续任务或标准答案更新规则。

## 相对论文／官方工作流的调整

1. **模型与规模不同。** 默认是用户选择的 DeepSeek 后端，四角色同模型；smoke 每域 2 次探索、最多 12 步。论文的多模型、全域配置没有完整复跑。另提供每域 10 次探索的本地服务配置。
2. **新 CLI，复用环境与评分器。** 没有依赖官方模型注册表和庞大的全部厂商 SDK，也不通过 `bfcl generate` 启动；其 API 接口封装改为 Python 标准库 HTTP。使用官方 prompting 格式，未使用 native function-calling transport。不能声称运行了未经修改的官方 inference runner。
3. **规范化并校验配置。** 官方 notebook 构造探索数据时的 `initial_config` 包装存在不一致；本实现按执行器契约明确使用 `{class_name: scenario}`，只支持已经核查的两个域。
4. **调用解码兼容。** 只接受列表中的公开文档函数与字面量参数，允许一个列表包含多个调用；探索时强制单次调用。为适配 DeepSeek，允许唯一有效调用列表前后带说明文字；出现多个独立调用列表则拒绝猜测执行顺序。拒绝属性访问、嵌套 Python 调用和参数解包，然后才交给上游执行器。比官方宽松 AST 解码器覆盖范围小，不用于宣称完全一致的模型解析准确率。错误解码结束当前轮次，保留日志。
5. **步骤预算。** 按配置精确限制每轮模型查询次数；达到上限终止整个 episode 并记为任务失败。官方代码在 `step_counter > MAXIMUM_STEP_LIMIT` 时退出，存在一轮边界差异。此处预算更明确，已在所有对照中统一。
6. **证据元数据。** 原始提取仍使用官方三字段 prompt；提取后依据精确调用匹配关联步骤，匹配失败的规则保留并标记 `action_observed=false`，不静默删除。过滤 prompt 只追加 `source_rule_ids` 元数据要求；三字段 baseline 文件不含元数据，仍可供官方 `ENV_DYNAMICS_PATH` 使用。
7. **规则来源不等于真实性。** 源调用出现过，不代表 LLM 归纳正确；过滤器引用原始 ID，也不代表泛化一定受支持。需要后续人工分析提取错误和迁移错误，当前代码不会伪造“已验证”语义标签。
8. **观察边界。** 策略只接收函数文档、当前／过去用户消息、工具反馈与指定规则；提取器只接收探索目标及可观察调用反馈。调用前后真实模拟状态单独保存为诊断信息，不输入模型。标准答案仅由评估阶段读取。
9. **实例隔离。** 上游执行器通过模块全局变量保存实例；本实现为每个 episode 和每次评分创建唯一命名空间，结束时清理，避免运行多组对照时混入旧状态。

> **2026-10-25 更新：第 1、3 条所述偏离已改为官方严格实现。** 解码器重写为官方 `default_decode_execute_prompting` + `ast_parse` 语义：bracket 补全与 `strip("[]'")`、属性链函数名、算术 BinOp 参数求值、位置参数丢弃、无函数白名单——未文档函数照常解码、由官方执行器返回错误；`###STOP` 从第二步起按子串在解码前判定；探索不再强制单调用。已与固定上游实现做 22 例差分对比，解码输出与错误判定全部一致。`gtta/client.py` 支持逐角色 `sampling`（`temperature`/`top_p`，`null` 表示从请求中省略）与 `max_tokens: null`。新增 `configs/gpt_official.json` 复刻官方模型阵容与采样：目标生成 gpt-4o（temperature 1.0、top_p 0.95）、policy gpt-4.1-2025-04-14（temperature 0.001，对应 `bfcl generate` 默认值）、提取 gpt-4o、过滤 o3（两者按官方 notebook 不传温度），每域 10 个探索目标、步上限 20、不设 max_tokens。上文第 1、3 条仅描述 2026-10-25 之前的行为；`outputs/deepseek_smoke_v2` 等既有结果基于旧解码器生成，其 `report` 命令仍可读取，但续跑会因源码哈希变化被运行身份检查拒绝，后续实验必须使用新的输出目录。

## 指标解释

- `task_success_rate`：上游 `multi_turn_checker` 的状态与响应检查都通过，且未超出步骤上限。
- `cumulative_turn_accuracy`：每个对话前缀通过上游检查器的比例。较早错误会影响后续前缀；不是独立轮次准确率。
- `tool_execution_success_rate`：执行返回没有显式错误的调用比例。调用成功但目标错误仍可能导致任务失败，因此不能代替语义准确率。
- `transfer_delta`：同任务、同模型、同预算下，规则组与无规则组的成功率之差；对应固定环境规则的迁移。尚不研究任务间在线记忆更新。
- 成本：逐角色／逐条件请求数、token 和延迟；实际接口未返回的值保留 `null`，不把未知值填成零。费用、服务端 GPU 时间不推断。

单次小样本运行只证明工作流可用；若获得真实结果，仍须扩大样本、重复运行并分析失败。报告的首次调用差异是行为关联证据，不构成单条规则的因果归因。

## 后续课程部分

本实现为 Part 2 提供规则、来源步骤、反馈和三组交互，便于人工标注环境级／任务级／混合知识。Part 3 的作用范围机制、在线迁移、环境版本变更及 Part 4 的最终研究报告仍是后续研究任务，不在 baseline 验收中提前声称完成。

## 已完成的真实运行

`outputs/deepseek_smoke_v2` 保存了 deepseek-flash 的完整开发实验，4 个开发任务的三组对照均完成。详见 [结果与失败分析](BASELINE_RESULTS.md)。早期严格解码器运行被保留在 `outputs/deepseek_strict_decoder_diagnostic`，明确排除出有效 DG 结果。最终任务仍未执行，也未生成最终测试锁。
