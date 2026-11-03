# GTTA DG：实现映射、复现协议与结果边界

更新日期：2026-11-03。本文依据当前 `gtta/` 实现及 `outputs/vllm_qwen35_9b_reproduction_1102` 的配置、规则、逐题评分、轨迹缓存和摘要核查。当前主流程是完整 BFCLv3 `multi_turn_base` 的模型替换 DG；历史两域小样本实验单独说明。

本项目实现 Project 9 Part 1 的非参数 Dynamics Grounding：探索 → 规则提取 → 规则过滤 → 冻结 → 上下文增强评测。没有更新模型权重，也未把新记忆机制作为 baseline。最新运行使用替代模型和 flexible 解码，不能称为未经修改的官方 runner 或论文原模型分数复现。

## 当前协议与入口

| 项目 | 当前完整类别流程 |
|---|---|
| 主入口 | `python -m gtta.paper`；`python -m gtta` 根据配置 `protocol` 转发到该入口 |
| 模型替换协议 | `bfcl_paper_dg_model_substitution_v1`；本地模板为 `configs/local.json` |
| 原模型协议模板 | `configs/bfcl_paper_dg.json`，要求原模型与服务配置；不能用最新替代模型结果代表该协议 |
| 评测数据 | 官方完整 `multi_turn_base`，原顺序 200 题：65 题纯域、135 题多域，覆盖 8 域 |
| 探索输入 | `exploration_source=upstream_artifact`，重放官方分发的 80 条任务，每域 10 条；不重新请求目标生成 |
| 主对照 | `no_adaptation`、`gtta_filtered`，一个评测模型共 400 个 episode；不含 `gtta_raw` 消融 |
| 冻结 | 先生成 `evaluation.freeze.json`，再评测；不要求先跑历史 4 题开发集 |
| 迁移方式 | 评测使用冻结规则，每个任务重置模拟环境和会话；评测期间不更新规则 |

八域为 GorillaFileSystem、MathAPI、MessageAPI、TwitterAPI、TicketAPI、TradingBot、TravelAPI、VehicleControlAPI。完整类别流程不使用历史 4/10 题留出协议，不能将其 200 题结果描述为新的独立测试集泛化结果。

## 官方代码对应关系

上游固定为 `r2llab/GTTA@24ba3040d3131ca49367ec12898e2150eb31aa5d`。下表上游路径相对于 `third_party/GTTA/BFCLv3/berkeley-function-call-leaderboard/`；固定提交不等于已恢复作者产生论文表格时的全部运行环境。

| 环节 | 上游依据 | 当前本项目实现 |
|---|---|---|
| 探索任务／可选目标生成 | `data/multi_turn_exploration.json`、`notebooks/synthesize_exploration.ipynb`、`prompts/goal_synthesis.txt` | `paper.exploration_entries`、`PaperRun.synthesize/explore` |
| 策略推理 | `bfcl/model_handler/base_handler.py`、探索及默认提示词 | official 后端调用原 handler；flexible 后端调用 `agent.run_episode` |
| 模拟工具执行 | `multi_turn_utils.py::execute_multi_turn_func_call` | flexible 经 `upstream.Environment.execute`；official 经原 handler；均使用真实上游模拟 API |
| 日志转规则 | `notebooks/extract_dynamics.ipynb`、`prompts/env_dynamics.txt` | `resilience.observed_interaction`、`PaperRun.extract` |
| 规则过滤 | `prompts/filter_env_dynamics.txt` | `PaperRun.filter`，不追加历史 CLI 的来源 ID 要求 |
| DG 规则注入 | `base_handler.py` 按初态键选规则；`env_dynamics_prompt.py` | flexible 经 `upstream.task_dynamics/system_prompt`，版本 `task_dynamics_v2` |
| 工具反馈 | `format_execution_results_prompting` | flexible 将 `repr([{role, name, content}])` 作为用户消息；official 使用对应 handler 格式 |
| 多轮状态与响应评估 | `multi_turn_checker.py::multi_turn_checker` | `paper.score`；flexible 使用实际执行的调用，不再重新解释原始输出 |

## 最新运行：Qwen3.5-9B，1102

证据目录：`outputs/vllm_qwen35_9b_reproduction_1102`。以下成绩从 `scores/model/*.json` 重新计数，两组任务 ID 和顺序均与官方完整 200 题一致，并与 `summary.json` 一致。

| 条件 | 任务数 | 通过数 | 任务成功率 |
|---|---:|---:|---:|
| `no_adaptation` | 200 | 88 | 44.0% |
| `gtta_filtered` | 200 | 95 | 47.5% |

过滤 DG 净增加 7 题，即 **+3.5 个百分点**。配对统计为新增通过 18 题、退步 11 题、两组均通过 77 题、两组均失败 94 题。这是一次固定任务运行的观测差异，没有重复运行或单条规则消融，不能据此宣称统计显著、普遍泛化或已确认某条规则的因果作用。

### 实际运行配置

以该目录的 `config.snapshot.json` 为准：

- policy、goals、extract、filter 四个配置角色均为 `qwen3.5-9b`；本次使用分发探索任务，goals 角色配置不表示实际调用过目标生成。
- OpenAI 兼容 Chat Completions 地址为 `http://127.0.0.1:8001/v1`，无 API key 要求；这与当前 `configs/local.json` 模板中的 `http://127.0.0.1:1234/v1` 不同，不能直接把模板当成本次配置。
- `policy_temperature=0`；extract/filter 的 temperature 为 `null`，表示请求中省略该参数，不表示服务端必然使用温度 0。`max_tokens=null` 也只是客户端不设输出上限，服务端仍可能有限制。
- `decoding.mode=flexible`，`repair_attempts=1`。每轮最多 21 个动作生成步骤；格式纠错可额外请求模型，不占动作步数，但计入请求预算。
- 客户端 timeout 为 180 秒、retries 为 2、max_requests 为 100000；请求保护上限不等于实际请求数或金额预算。

目录名含 `vllm` 不足以证明服务端版本、权重 revision、精度或硬件；这些信息不能由客户端模型 ID 和配置补推。

### 规则与降级情况

| 域 | 原始规则 | 过滤后规则 |
|---|---:|---:|
| GorillaFileSystem | 11 | 0 |
| MathAPI | 15 | 3 |
| MessageAPI | 17 | 13 |
| TwitterAPI | 2 | 0 |
| TicketAPI | 6 | 3 |
| TradingBot | 34 | 26 |
| TravelAPI | 1 | 0 |
| VehicleControlAPI | 3 | 0 |
| 合计 | 89 | 45 |

`pipeline_status.json` 与摘要记录：80 条探索均完成；提取阶段 21 条成功、47 条无工具反馈而跳过、10 条解析失败、2 条结构失败；8 域过滤中 4 域成功、4 域解析失败。过滤失败域以空规则继续，不能把这些空规则解释为过滤器确认“没有可泛化知识”。

400 个评测 episode 中 396 个正常产出轨迹缓存，4 个请求失败，均在过滤组（任务 30、68、70、149，完整 ID 带 `multi_turn_base_` 前缀），保留在分母内并记失败。另有基线 3 题、过滤组 2 题因步骤上限记失败；这些属于已产出轨迹的 episode，不能与请求失败重复计数。审计状态 `success` 表示 episode 计算完成，不表示任务答对。

因此本次 `evaluation_coverage_complete=true`，但 `pipeline_degraded=true`、`empirical_complete=false`。这是完整覆盖的降级运行，不是无异常的全流程复现；两组运行失败不对称也可能影响净差异。论文 GPT-4.1/Qwen2.5-14B 参考值仅为参考，不是本次模型测量值。

## 当前实现的差异与观察边界

1. **探索初态保留官方分发格式。** `PaperRun` 不再使用历史两域 CLI 的 `{class_name: scenario}` 规范化；分发数据的包装不一致及 MessageAPI 场景 quirks 被保留。执行器按类名取初态，缺失时回退默认值，不能宣称所有分发场景均按预期加载。
2. **两种解码后端。** official 后端调用原 handler 的探索／评测方法；flexible 后端支持唯一调用块、部分 JSON 形式及公开函数参数校验，可在格式错误时请求纠错。候选通过解析和校验前不执行。其停止行为、纠错及执行循环与原 handler 有差异，不能概括为“严格官方解码”。
3. **规则提取和失败隔离。** 当前提取只输入探索目标、实际动作及工具反馈，可处理单步多工具响应；无反馈则跳过。规则必须是数组且包含非空字符串字段 `initial_state`、`action_taken`、`environmental_dynamics`。结构合法不等于规则语义真实。请求、解析及结构失败按任务隔离，存储／依赖故障和中断仍向外报告。
4. **策略可见信息。** 模型只见函数文档、当前／历史消息、工具反馈及任务规则；未来轮次在前一轮结束后才加入。隐藏模拟状态单独记为诊断，不进入策略或提取输入。标准答案仅供评分使用。
5. **实例隔离。** 每个 episode 和评分重放使用独立命名空间并清理，避免上游模块全局实例污染；车辆模拟器的随机状态按 episode 隔离。这不等于远端模型生成完全确定。

### 规则注入修复

当前 flexible 后端按 **`initial_config.keys()`** 的顺序选取规则，不能用 `involved_classes` 代替。非空规则按固定上游逐域扁平 JSON 序列化：域内换行，域间直接拼接。零有效规则采用与基线相同的 system prompt，避免空规则说明本身构成干扰；这是针对上游空字符串占位符异常的明确本地修复。

本次 396 份成功 episode 缓存均记录 `dynamics_prompt_version=task_dynamics_v2`。轨迹 `rules` / `rules_sha256` 表示该任务选中的规则，`source_rules_sha256` 表示输入规则集。旧 `outputs/vllm_qwen35_9b_reproduction` 曾注入全部八域规则，其分组和成本解释见 [规则注入修复审计](DYNAMICS_PROMPT_FIX.md)。新旧两轮的规则集和生成轨迹也不同，不能将成绩差异单独归因于注入修复。

## 运行、冻结与缓存

先执行 `python3 scripts/bootstrap.py` 获取固定上游，客户端依赖见 `requirements-paper.lock.txt`。本项目不负责启动模型服务器。复跑本次设置应从运行快照另存配置，并按实际服务修改地址；修改后属于新的运行配置。下面示例复制快照，但使用新输出目录，避免覆盖本次证据：

```bash
cp outputs/vllm_qwen35_9b_reproduction_1102/config.snapshot.json configs/local_1102_replay.json

.venv-paper/bin/python -m gtta.paper check \
  --config configs/local_1102_replay.json --run-dir outputs/local_1102_replay

.venv-paper/bin/python -m gtta.paper run --verify-fingerprints \
  --config configs/local_1102_replay.json --run-dir outputs/local_1102_replay
```

`check` 仅检查依赖、配置和覆盖范围，不验证真实服务可用性。`run` 会重新执行探索至评测并产生模型请求；相同配置也不保证重新生成相同规则或成绩。可分阶段执行 `explore` → `extract` → `filter` → `freeze` → `evaluate`，`evaluate` 要求冻结文件存在；`run` 内部执行冻结。完整类别入口不接受历史 `--split dev/test` 协议。

指纹验证**默认关闭**。只有传入 `--verify-fingerprints`，才检查运行身份、缓存输入／内容哈希与冻结输入是否一致；不能再声称源码一变就自动拒绝续跑。正式比较应使用新目录并启用检查。默认调试模式可能复用旧缓存，根目录历史 manifest 也不会自动改写成当前身份；当前执行源码快照另存于 `runtime_metadata/<identity>/`。

flexible 新评测缓存为 `resilient_v1/flexible/evaluation/task_dynamics_v2/`，避免读取注入修复前的 episode；探索、提取和过滤仍使用 `resilient_v1/flexible/` 下各阶段目录。失败不写成功缓存，下次运行会重试；`no_evidence` 来源是已完成探索，没有证据时反复提取不会自动产生新知识。续跑或 `report` 会写出结果文件，历史证据审阅应直接读取现有 JSON，而非对归档目录运行写入命令。

## 产物与指标

| 文件／目录 | 用途 |
|---|---|
| `manifest.json`、`config.snapshot.json`、`source_snapshot/`、`requirements.freeze.txt` | 创建运行时的身份、配置、源码与客户端依赖 |
| `runtime_metadata/<identity>/` | 当前执行身份及源码快照 |
| `requests.jsonl` | 原始请求消息、响应、模型名、usage、延迟和错误；纠错请求也在其中 |
| `environment_dynamics.raw.json`、`environment_dynamics.filtered.json` | 原始／过滤规则；不是语义真实性认证 |
| `resilient_v1/<backend>/` | 各阶段成功缓存；flexible 轨迹含解码、纠错、实际执行调用与诊断状态 |
| `evaluation.freeze.json` | 规则文件摘要、评测 ID 和流水线元数据；严格比对需启用指纹检查 |
| `official_results/model/<condition>/BFCL_v3_multi_turn_base_result.json` | 模型替换协议的逐题 JSONL 导出，失败 episode 也保留 |
| `scores/model/<condition>.json` | 逐题官方评分或明确的流水线／步骤上限失败 |
| `pipeline_status.json`、`pipeline_status/`、`failures.jsonl` | 当前阶段状态、按后端状态及累计失败历史 |
| `summary.json` | 覆盖范围、成功率、降级状态与明确分开的论文参考值 |

主指标 `task_success_rate` 来自官方状态与响应检查；flexible 路径还将步骤耗尽标记为失败，运行失败不从分母移除。工具返回没有显式错误，仅是操作诊断，不能代替任务语义正确性。旧 CLI 的 `cumulative_turn_accuracy`、`transfer_delta`、`rules.*.evidence.json` 和 `summary.dev/test.json` 不是当前 `PaperRun` 自动产出的同名指标或产物。

成本按 ledger 中实际可得的请求、token 和延迟统计；未知值不填零，不根据本地服务或模型 ID 推断美元费用、GPU 时间。提示词长度、请求次数、纠错、失败重试和轨迹变化共同影响成本，不能把两组 token 总量差额全部视为规则文本开销。

## 历史两域小样本协议

历史 `Pipeline` 仍保留独立 dev/test 流程，例如 `configs/gpt_official.json`：文件系统与车辆两个纯域，4 题开发、10 题测试，三组为 `no_adaptation`、`gtta_raw`、`gtta_filtered`。它按 SHA256 和种子 42 选择固定任务，探索初态按类名包装，并在过滤时追加 `source_rule_ids` 证据元数据要求。这些行为不能套用到当前完整类别运行。

`outputs/deepseek_smoke_v2` 的开发与固定 10 题测试均已完成，测试成绩为 6/10、5/10、5/10；不再是“尚未运行的留出集”。详见 [历史开发结果](BASELINE_RESULTS.md)、[10 题测试](TEST_RESULTS.md) 和 [Featherless 历史运行](FEATHERLESS_RUN.md)。`configs/deepseek_smoke.json`、`configs/local_qwen.json` 等历史文件名目前不存在，不应继续当作可直接执行的配置示例。

`configs/gpt_official.json` 虽使用原模型家族，仍是历史小样本配置，其 policy 温度为 0.001；完整论文范围模板采用温度 0。两者均不能仅凭模型名声称已经复现论文数字。历史解码与后续 official/flexible 模式的变迁，应以对应运行的源码快照为准。

进一步的容错差异见 [RESILIENT_PIPELINE.md](RESILIENT_PIPELINE.md)，原模型协议的范围与上游 quirks 见 [BFCL_PAPER_DG.md](BFCL_PAPER_DG.md)。这些文档的日期说明属于历史记录，当前实测状态以本文所列运行证据为准。SAGM、参数适应、跨环境版本变化和在线记忆更新不在本次 DG 结果的验证范围内。
