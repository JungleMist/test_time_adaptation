# Project 9：GTTA 非参数 baseline 复现

## Qwen3.5-9B 课程实验

在 GPU 服务器配置好模型服务后运行以下命令。中断后用同一条命令续跑。

```bash
bash scripts/run_qwen35_9b_course.sh run --run-dir outputs/course_qwen35_9b_v1
```

流程覆盖正式 DG 复跑、规则分类、自建同域留出集和连续任务流。服务配置、冒烟测试、预算和报告导出见 [服务器运行说明](docs/COURSE_RUN.md)。已有实验轨迹见 [离线演示](docs/COURSE_DEMO.md)。

## 历史复现记录

> **2026-11-01：无 OpenAI API 的模型替代配置。** [featherless_flexible.yaml](configs/featherless_flexible.yaml) 与 [deepseek_flexible.yaml](configs/deepseek_flexible.yaml) 已对齐论文 DG 的完整范围和官方 GPT prompting 协议；同名 JSON 内容一致。保留原模型选择，API 地址留空。历史文件名保留 `flexible`，实际已关闭灵活解码，使用 `official`。两者均由 `python -m gtta.paper` 执行，旧 `python -m gtta` 命令也会按协议字段转入新入口。见 [模型替代配置说明](docs/MODEL_SUBSTITUTION.md)。这不是论文原模型成绩复现，尚未运行真实模型。

> **2026-10-30：新增论文 BFCLv3 DG 协议入口。** 使用 `python -m gtta.paper` 和 [configs/bfcl_paper_dg.json](configs/bfcl_paper_dg.json)：全部 8 域、完整 200 题 `multi_turn_base`（65 题纯域、135 题多域）、官方 80 条探索任务、GPT-4.1 与 Qwen2.5-14B-Instruct 两个评测模型、温度 0、无适应/过滤 DG 对照，直接调用固定上游推理循环及评分器。**目前只完成代码和离线验证，尚未产生该协议的模型成绩。** 运行条件、论文/代码差异和不可恢复信息见 [论文协议对齐说明](docs/BFCL_PAPER_DG.md)。下方既有结果及 `python -m gtta` 命令属于历史小样本协议。

```bash
.venv-paper/bin/python -m gtta.paper prepare
# 配好 OPENAI_API_KEY 后执行 GPT-4.1 探索、提取、过滤及完整 200 题的两组评测。
.venv-paper/bin/python -m gtta.paper run --policy gpt41
# 原始 Qwen 模型/tokenizer 目录和未修改的 vLLM 0.7.3 completions 服务就绪后：
.venv-paper/bin/python -m gtta.paper evaluate --policy qwen25_14b
```

> 2026-10-25 Featherless 更新：已恢复并完成完整管线（12 个开发、30 个测试 episode）。固定 10 题上，无适应 2/10、原始规则 2/10、过滤规则 5/10；复用 116 次历史请求，本次新增 392 次。[结果与恢复审计](docs/FEATHERLESS_RUN.md) · [结果包](results/featherless_api_recovered/summary.test.json)。这是同一已观察子集上的配置比较，不能直接归因于 API 提供商。

本目录实现课程 Project 9 的 **Part 1：Dynamics Grounding（DG）**。复用官方 GTTA/BFCLv3 的模拟 API、提示词和评分器，将原有 notebook 工作流整理成可断点续跑的命令行实验。

**当前状态：已完成 `deepseek-flash` 的开发集与固定 10 题测试。** 2026-10-24 的测试结果为：无适应 6/10、原始规则 5/10、过滤规则 5/10，三组共 30 个 episode 全部完成，本轮没有观察到整体提升。详见 [10 题测试结果与失败分析](docs/TEST_RESULTS.md)。此前 4 题开发结果和 18 项工程测试见 [开发集结果](docs/BASELINE_RESULTS.md) 与 [验证记录](docs/VALIDATION.md)。

## 复现范围

| 项目 | 设置 |
|---|---|
| 官方源码 | [r2llab/GTTA](https://github.com/r2llab/GTTA)，提交 `24ba3040d3131ca49367ec12898e2150eb31aa5d` |
| 方法 | 非参数 DG：目标生成 → 探索 → 规则提取 → 规则过滤 → 上下文增强 |
| Benchmark | 官方 BFCLv3 `multi_turn_base`，两个纯域：文件系统、车辆控制 |
| 开发任务 | 固定 4 个，来自上游 `multi_turn_base_val` |
| 最终测试 | 固定 10 个，来自上游 `multi_turn_base_test`；需显式冻结后才能运行 |
| 对照组 | `no_adaptation`、`gtta_raw`、`gtta_filtered` |
| 探索预算 | smoke：每域 2 个目标、每目标最多 12 步 |
| 默认后端 | DeepSeek 官方 Chat Completions；全部阶段同一模型、温度 0 |
| 运行依赖 | Python ≥3.10、Git；选定两域仅依赖 Python 标准库 |

这是缩小规模的、使用替代模型的 DG 复现，不是论文全模型／全域分数复现。Syntactic Alignment、SAGM 和跨环境变更研究不属于本次 baseline；没有修改 vLLM，也没有更新模型权重。[实现对应关系与差异](docs/REPRODUCTION.md) 列出了所有重要调整。

数据划分的使用方式也与官方工作流不同。上游虽随仓库分发 `multi_turn_base_val`（40 题）与 `multi_turn_base_test`（160 题）两个互斥文件（并集恰为全量 200 题的 `multi_turn_base`），但在固定的官方提交 `24ba3040` 中二者未注册为可运行类别——`category_mapping.py` 中相关条目被注释，评分端同样不区分。官方示例脚本 `run_bfcl_api.sh` 以 `--test-category multi_turn` 运行包含全部 200 题 base 任务的合集，探索初态也从全量任务池抽取，因此论文数字是全量结果，不存在 val/test 留出隔离。本项目按文件名义使用这两个划分：val 仅用于开发与提示词选择，test 仅在显式冻结后运行一次，探索 bootstrap 初态也只取自 val；该隔离协议比官方更严格，本项目结果同样不与论文全量分数直接可比。

## 快速开始

所有命令均须显式传入 `--config`，没有默认配置。省略 `--run-dir` 时，输出目录为项目根目录下的 `outputs/<配置文件名（去掉扩展名）>`；例如 `--config configs/local_qwen.json` 对应 `outputs/local_qwen`。显式传入 `--run-dir` 可覆盖此路径。

```bash
cd /Users/jsu/test_time_adaptation

# 下载指定版本官方源码；已有对应 checkout 时不会重新下载。
python3 scripts/bootstrap.py
# 若系统配置了不可用代理，可明确绕过代理：
# python3 scripts/bootstrap.py --ignore-proxy

# 不需要安装依赖或激活 GPU。
python3 -m unittest discover -s tests -v
python3 -m gtta offline-check --config configs/deepseek_smoke.json --run-dir outputs/offline_check

# 生成并核验固定任务清单；相同内容可重复执行，不覆盖不同划分。
python3 -m gtta prepare --config configs/deepseek_smoke.json
```

`offline-check` 使用预设调用与人工示例规则验证真实 BFCL 模拟环境；它不调用 LLM，也不输出模型 baseline 成绩。可阅读已经生成的 [示例轨迹](examples/offline/trajectory.fixture.json) 和 [示例规则及证据](examples/offline/rules.fixture.json)。

## 真实 DeepSeek 实验

在本地 shell 配置有效的 `DEEPSEEK_API_KEY`，不要将密钥写进配置、输出或 Git，也不要在聊天中发送。示例配置位于 [configs/deepseek_smoke.json](configs/deepseek_smoke.json)。模型名称采用当前官方文档列出的 `deepseek-flash`，显式关闭 thinking；已通过真实调用核实接口返回的模型名也是 `deepseek-flash`。若修改 `~/.zshrc` 中的凭证，应在运行命令的 shell 中重新加载变量；旧进程可能仍继承旧值。

```bash
# 一次很小的连通性请求；记录实际返回的模型名、usage 或 HTTP 状态。
python3 -m gtta doctor --config configs/deepseek_smoke.json --run-dir outputs/deepseek_smoke_v2

# 完整开发流程：生成目标、探索、提取、过滤、三组配对评估与报告。
python3 -m gtta run --config configs/deepseek_smoke.json --run-dir outputs/deepseek_smoke_v2
```

同一配置与源码下，重复 `run` 会复用已经完成的目标、探索 episode、规则及任务结果。失败的 episode 会从头重试，已发请求仍保留在 ledger 中并计入预算；不存在逐 token 续传。认证错误不会重试，不会被记作 0% 任务成功率。

已完成的实测结果位于 `outputs/deepseek_smoke_v2`；`report` 命令仍可读取该目录重算官方评分。该轮结果基于 2026-10-25 之前的白名单解码器生成；解码器改为官方语义后源码哈希已变，添加 `--verify-fingerprints` 时，`run`／`evaluate` 会按运行身份检查拒绝在该目录续跑；默认调试模式允许复用缓存。正式实验应使用新的输出目录。

**正式实验修改模型、提示词、代码、数据或预算后应使用新的输出目录，并开启 `--verify-fingerprints`。** 调试模式默认允许在原目录续跑。 每次运行的 `manifest.json` 固定配置、任务顺序、源码哈希、上游版本和 Python 版本，避免混合不同实验。

也可以分阶段执行，便于检查探索轨迹及规则：

```bash
python3 -m gtta synthesize --config configs/deepseek_smoke.json --run-dir outputs/deepseek_smoke_v2
python3 -m gtta explore --config configs/deepseek_smoke.json    --run-dir outputs/deepseek_smoke_v2
python3 -m gtta extract --config configs/deepseek_smoke.json    --run-dir outputs/deepseek_smoke_v2
python3 -m gtta filter --config configs/deepseek_smoke.json     --run-dir outputs/deepseek_smoke_v2
python3 -m gtta evaluate --config configs/deepseek_smoke.json  --run-dir outputs/deepseek_smoke_v2 --split dev
python3 -m gtta report --config configs/deepseek_smoke.json    --run-dir outputs/deepseek_smoke_v2 --split dev
```

## 冻结后运行最终测试

这 10 题现已按下述流程完成一次评估。相同命令读取已有缓存；测试结果不可再作为未使用的独立留出集。

先用开发数据完成方法和提示词选择。最终测试任务 ID 在模型运行前已保存在 [data/splits/smoke.json](data/splits/smoke.json)；开发运行不会执行它们，也不会用其标准答案提取规则。

```bash
# 需要完整的开发对照结果；冻结当前配置、代码、规则及最终任务清单。
python3 -m gtta freeze --config configs/deepseek_smoke.json --run-dir outputs/deepseek_smoke_v2

# 沿用已经冻结的规则；不从测试任务或标准答案更新记忆。
python3 -m gtta evaluate --config configs/deepseek_smoke.json --run-dir outputs/deepseek_smoke_v2 --split test
```

每个任务重置环境和对话；跨任务保留的是部署前探索获得的固定环境规则。每个新用户轮次只在前一轮次结束后加入模型上下文。达到步骤上限会终止整个 episode，后续问题不再发送给模型。最终测试仍要求先执行 freeze；开启 `--verify-fingerprints` 后会额外校验冻结文件与规则哈希，并拒绝配置或代码变化。

## 输出与指标

已导出可随项目保存的 [实测结果包](results/deepseek_flash_dev/summary.dev.json)，包含配置与代码快照、指标、规则及来源、代表性轨迹和请求成本元数据；完整 prompt 与逐请求响应保留在 `outputs/deepseek_smoke_v2`。可用 `python3 scripts/export_results.py` 重新导出开发包。另有 [10 题测试结果包](results/deepseek_flash_test/summary.test.json)，含全部 30 个官方评分、配对轨迹、冻结文件及测试阶段独立成本。


真实运行成功后，在对应输出目录中查看：

| 文件／目录 | 内容 |
|---|---|
| `manifest.json`、`source_snapshot/` | 完整配置、任务清单、上游版本、源码与数据哈希及本地代码快照 |
| `requests.jsonl` | 逐次请求消息、阶段、模型响应、实际模型名、usage、耗时和错误；不保存认证 header |
| `goals/` | 仅从 API 文档生成的探索目标 |
| `exploration/` | 探索调用、反馈和单独存储的诊断状态 |
| `environment_dynamics.raw.json` | 提取的三字段原始规则，兼容官方 `ENV_DYNAMICS_PATH` 格式 |
| `environment_dynamics.filtered.json` | 过滤后的三字段规则，兼容官方格式 |
| `rules.*.evidence.json` | 规则 ID、轨迹步骤、工具反馈及过滤来源 |
| `evaluation/dev/`、`evaluation/test/` | 三组完整交互、解码调用和官方评分详情 |
| `summary.dev.json`、`metrics.dev.csv`、`report.dev.md` | 配对指标、规则数量、成本及代表性决策差异；测试集同理 |
| `test.freeze.json` | 最终评测锁 |
| `last_error.json` | 最近失败原因，保留 `empirical_baseline_complete=false` |

主指标是官方 **状态 + 响应检查**决定的任务成功率；报告还给出累计轮次正确率、原始／过滤规则相对无适应的成功率差值，以及逐任务正负迁移列表。

工具错误率来自可观察错误返回，属于操作层诊断，**不等于语义上的工具调用正确率**；语义任务正确性以官方检查为准。请求 token 不可得时保留 `null`；不凭空估算 API 费用或服务端 GPU 时间。4 个开发样本只用于流程验收，不能支持统计显著性结论。当前实测中的原始规则组任务 37 失败来自多段调用列表的格式解析；不能据此认定是任务记忆污染。

## 历史两域官方模型配置（非论文严格复现）

自 2026-10-25 起，历史 runner 的调用解码器按官方 prompting 语义实现，并与固定上游做过 22 例差分对比。它仍存在任务范围、系统提示序列化、过滤提示扩展、步数边界和评测停止标记等协议差异，不能等同于论文严格复现。新 `gtta.paper` 入口直接调用官方 handler 的原始方法，分别保留探索和评测循环的行为。

[configs/gpt_official.json](configs/gpt_official.json) 是历史两域配置：目标生成 gpt-4o（temperature 1.0、top_p 0.95）、探索与评测 policy gpt-4.1-2025-04-14（temperature 0.001，来自 CLI 默认值；论文附录要求 0）、提取 gpt-4o、过滤 o3，每域 10 个探索目标。以下命令仅用于重放该历史设置；新论文协议请使用文首入口。

```bash
python3 -m gtta prepare --config configs/gpt_official.json --split-file data/splits/gpt_official.json
python3 -m gtta doctor --config configs/gpt_official.json \
  --split-file data/splits/gpt_official.json --run-dir outputs/gpt_official
python3 -m gtta run --config configs/gpt_official.json \
  --split-file data/splits/gpt_official.json --run-dir outputs/gpt_official
```

## 更大预算或本地模型

[configs/local_qwen.json](configs/local_qwen.json) 指向已有的 OpenAI 兼容服务 `http://127.0.0.1:8000/v1`，每域采用 10 个探索目标和 20 步预算。将模型名改成服务实际注册的 ID；本项目不负责启动模型服务器。

```bash
python3 -m gtta prepare --config configs/local_qwen.json --split-file data/splits/local_qwen.json
python3 -m gtta run --config configs/local_qwen.json \
  --split-file data/splits/local_qwen.json --run-dir outputs/local_qwen
```

历史 CLI 可调整目标数、域内任务数及模型，但仍只选择纯域任务：文件系统开发任务最多 3 个、车辆最多 2 个；交易和旅行也有纯域任务，其余环境不能通过此选择器覆盖。新增论文入口直接使用完整任务池，不经过纯域抽样。

## 运行日志

当前完整 DG 入口还支持鲁棒调用解码、规则结构验证、无证据处理及逐任务失败隔离。`local.json` 已启用灵活解码与一次格式纠错；复现差异、缓存路径及失败指标见 [容错流水线说明](docs/RESILIENT_PIPELINE.md)。流程完成不等于所有任务成功或完整复现论文。

`python -m gtta run --config ... --run-dir ...` 会在终端实时显示简要进度，并同步追加到运行目录的 `run.log`，无需手动使用 `tee`。论文入口 `python -m gtta.paper` 同样支持。

日志包含阶段开始/完成/失败、任务编号与进度、缓存命中/保存、模型请求与重试、请求耗时及可用的 token 数和结束原因。原有上游 Step 输出、最终输出和运行异常也会保存；`requests.jsonl` 继续记录完整请求明细。重复执行追加日志，不清空已有记录。

调试阶段默认关闭运行指纹校验，现有目录可直接续跑。显式添加 `--verify-fingerprints` 后，运行身份校验通过才会开启日志；身份不匹配时只向终端报错，不改写原运行目录。

## 来源

- [GTTA 异常处理审计与优化方向](docs/GTTA_ERROR_HANDLING_AUDIT.md)：区分上游的局部容错、本地 CLI 的中断行为和未捕获异常边界，包含真实响应的离线重放证据。

- 课程要求：[AIAA-4051-Project-9.pdf](docs/AIAA-4051-Project-9.pdf)。该 PDF 同时包含相邻项目，执行范围仅取 Project 9。
- 项目解读：[Project 9 深度解读](docs/Project%209%20深度解读：LLM%20Agent%20的测试时适应与知识迁移.md)。
- 原论文：[Grounded Test-Time Adaptation for LLM Agents](https://arxiv.org/abs/2511.04847)。
- 官方实现：[GTTA/BFCLv3](https://github.com/r2llab/GTTA/tree/24ba3040d3131ca49367ec12898e2150eb31aa5d/BFCLv3)。第三方许可随下载源码保留；新增代码不改变上游许可证。
- DeepSeek 接口：[Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)。

## 可选鲁棒解码

`gtta/decoding` 仍支持单独研究鲁棒解析与格式纠错，但当前两份 `*_flexible` 配置已为论文协议对齐而改用官方解码。需要鲁棒解码实验时另建历史 CLI 配置及输出目录，参见 [鲁棒解码说明](docs/ROBUST_DECODING.md)。解析恢复数量不代表任务成功率提升。

## 调试模式与指纹校验

默认不校验运行身份（源码、配置、Python/依赖、上游版本及工作区状态）、split 来源、缓存输入/内容哈希和冻结文件的一致性；直接复用同路径缓存。`gtta` 和 `gtta.paper` 的所有运行命令都可显式开启原有校验：

```bash
python -m gtta run --config configs/featherless.json --run-dir outputs/featherless_reproduction --verify-fingerprints
```

Python 接口 `Pipeline(...)`、`PaperRun(...)`、`cache(...)` 和 `prepare(...)` 对应参数为 `verify_fingerprints=True`，默认 `False`。配置格式、JSON 可读性、任务覆盖和 freeze 阶段前置条件仍会检查。指纹仍写入新生成的记录，旧 manifest 不会自动更新；`run.log` 会记录本次是否启用校验。

默认模式不会因源码或配置变化而重新计算已有缓存，因此同目录可能混合不同版本/模型的调试产物，不能据此声称严格复现。需要重算某一步时清除对应缓存或另建目录；正式实验从开始到结束均使用 `--verify-fingerprints`。

## 本地模型与服务差异

`configs/local.json` 使用 `http://127.0.0.1:1234/v1`，模型 ID 应与服务 `/v1/models` 返回的 ID 一致；`base_url` 不包含 `/models` 或 `/chat/completions`。本地服务无 TLS 时使用 `http`。

模型替换协议允许 `require_api_key: false`、`api_key_env: null`，以及替代模型的温度、输出上限、阶段采样和 `extra_body` 参数。探索/评测的温度使用 `policy_temperature`，可由 `llm.sampling.policy` 覆盖；`max_tokens` 和 `extra_body` 同样应用到 policy 请求。原模型论文协议仍保持原有采样和认证约束。模型替换实验不能标为论文原模型结果。
