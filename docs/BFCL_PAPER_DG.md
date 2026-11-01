# BFCLv3 Dynamics Grounding：论文协议对齐

> **2026-11-01 容错更新：** 当前入口新增了规则结构验证、无证据处理及逐任务失败隔离；模型替换配置还可接入现有鲁棒解码执行器。启用灵活模式时不再直接使用原 handler 循环，详见 [容错流水线差异记录](RESILIENT_PIPELINE.md)，不能将下文历史“严格对齐”描述用于概括该模式。

> 2026-11-01：新增不要求 OpenAI 凭证的 [模型替代协议](MODEL_SUBSTITUTION.md)，共用本文的任务、原始 handler 方法、提示及评分。原厂严格配置仍保留原模型/服务限制；替代配置使用明确不同的协议标识，不冒充论文原模型结果。

2026-10-30。范围是论文 BFCLv3 的非参数 DG（NPA），不包含 WebArena、Tau-bench、参数适应或 hybrid。当前完成的是可运行入口及离线协议核验，**没有新模型成绩**。按用户要求，新增配置的模型 API 地址留空，不存放凭证，也不启动真实调用。

## 论文依据与范围

依据 [论文 v1 §4.1、表 2、附录 A.1](https://arxiv.org/html/2511.04847v1)，以及 [固定官方代码](https://github.com/r2llab/GTTA/tree/24ba3040d3131ca49367ec12898e2150eb31aa5d/BFCLv3)。版本选择固定为本项目已下载的 `24ba3040d3131ca49367ec12898e2150eb31aa5d`，并不声称该提交就是作者产生表 2 时使用的精确工作树；论文未提供可验证的该项对应关系。

| 项目 | 对齐方式 |
|---|---|
| 评测类别 | 完整 `multi_turn_base`，200 题，按原文件顺序；不再从 val/test 抽样 |
| 任务构成 | 65 题纯域、135 题涉及多个域；全部保留 |
| 环境覆盖 | GorillaFileSystem、MathAPI、MessageAPI、TwitterAPI、TicketAPI、TradingBot、TravelAPI、VehicleControlAPI |
| 目标生成 | GPT-4o，读函数文档，每域 10 个目标；官方 notebook 为 temperature=1、top_p=0.95 |
| 默认探索目标 | 重放上游 `data/multi_turn_exploration.json` 的全部 80 条任务 |
| 探索策略 | 官方 GPT-4.1 prompting handler，模型 ID `gpt-4.1-2025-04-14` |
| 规则提取 | GPT-4o，官方提取提示、日志格式及 JSON 清理流程；不传 temperature |
| 规则过滤 | o3，官方过滤提示原文；不追加来源 ID 或额外筛选指令，不传 temperature |
| 评测策略 | GPT-4.1、Qwen/Qwen2.5-14B-Instruct，两个模型共用探索产生的规则 |
| 评测温度 | 0，按论文附录；不沿用 CLI 默认的 0.001 |
| 主对照 | 无适应、过滤后的 DG；200 题 × 2 条件 × 2 模型 = 800 个评测 episode |
| 成功率 | 官方状态与响应检查器；封装与官方 `multi_turn_runner` 做逐题差分验证 |

论文表 2 的 BFCL 参考数值为 GPT-4.1：55.5% → 64.0%；Qwen2.5-14B：18.5% → 22.0%。这些是**论文值**，不是本项目新运行的测量值。

官方 API 示例脚本用 `multi_turn` 合集，但论文 §4.1 明确选择 `multi_turn_base`；本入口按论文选择。`multi_turn_miss_func`、`multi_turn_miss_param`、`multi_turn_long_context` 不混入该主结果。运行这些类别属于额外实验，不能将其平均数与论文该列对比。

## 与历史小样本入口的区别

`python -m gtta.paper` 是独立入口，使用 `configs/bfcl_paper_dg.json`；历史 `python -m gtta` 仍保留。`configs/gpt_official.json` 虽使用原论文中的模型家族，实际仍是两域、4 题开发/10 题测试的旧协议，已明确标注。

新入口直接导入固定上游的 `OpenAIHandler`、`QwenHandler`，调用其原始 `inference_multi_turn_prompting` / `inference_multi_turn_prompting_exploration` 方法。函数文档按 `involved_classes` 顺序加载，由官方预处理加 Python 语法提示。系统提示格式、工具反馈角色、规则序列化都由相应官方 handler 负责，避免将 Qwen 的工具消息改成 GPT 的反馈格式。

保留官方 `count > 20` 的步数边界，故某轮最多可实际执行 21 步。仅探索循环把第二步及以后的 `###STOP` 当特殊停止标记；评测循环不加该规则。评分时不额外附加“只要触及步骤上限便失败”的条件；按官方评测流程检查返回轮数、解码调用、再运行 checker。

DG 是一次性探索后冻结规则。开始评测前写 `evaluation.freeze.json`；不要求先在人为划分的 4 题开发集上调参。全部任务及规则固定后，不在评测中更新规则。`gtta_raw` 是旧项目的附加消融，不是本入口主结果中第三个条件。

## 上游 quirks 与不能恢复的信息

模型输出异常的逐阶段处理、上游与本地容错差异，以及后续优化方向，见 [GTTA 异常处理审计](GTTA_ERROR_HANDLING_AUDIT.md)。此次本地提取 JSON 错误会终止 `gtta run`，但同一响应在上游 notebook 会被捕获并在清理阶段丢弃，不能将二者等同。

严格对齐不代表可以保证逐数字重现论文。以下情况被明确保留或披露：

1. **官方探索任务的初态未按环境类名包装。** 上游 notebook 和已分发的 80 条任务都保留这一格式；执行器使用 `initial_config.get(class_name, {})`，因此大部分场景回退到 API 默认值。MessageAPI 的 notebook 还复制了文件系统场景。本入口直接重放分发数据，不修复包装，不替换 MessageAPI 场景。80 条任务均已在无模型调用的离线检查中成功初始化。
2. **提取 notebook 对日志结构有限制。** 原函数只处理单步 2/3 条日志项，多工具响应或包含强制退出记录的步骤可能令它抛错。此入口保留该行为并给出明确错误，不跳过这种轨迹、不自动合并工具响应。若真实探索触发此问题，须将兼容修复作为另一个协议记录，不能静默更改本次冻结输入。
3. **解码器会丢弃位置参数。** 参考答案中有位置参数，不能把参考答案包装成“模型文本”再期待全部通过。离线核验分别验证了原始参考调用直接执行，以及模型文本评分与上游 runner 的逐题一致性；这两项不等于模型准确率。
4. **模型与服务的历史状态不完整。** 论文未给出 GPT-4o/o3 的精确日期快照，也未给出可核验的 Qwen 权重 revision、完整依赖锁、原运行种子和每次服务响应。本入口保留官方别名、记录实际响应中的模型名、来源哈希、完整本地依赖版本及 Qwen 本地文件哈希；不能据此补造作者的历史元数据。
5. **Qwen 保留官方协议。** 使用原始 QwenHandler 的 ChatML 字符串、Completions API、tokenizer 和输出预算（最多 4096 或剩余上下文减 2）。需要匹配原模型的 GPU 服务；不能用 Featherless 或其他模型替换后仍称为原配置。DG-only 不安装修改后的 `model_runner.py`，不启用参数适应。
6. **调度和审计不同。** 新入口顺序运行并为每个 episode 隔离执行器实例，添加缓存与请求日志；未复刻示例脚本的 10 线程调度。实例隔离防止重跑污染，不改变模拟 API 的实现。SDK 内部重试次数未逐次计入策略查询日志；日志中的策略计数是逻辑查询数，不是完整 HTTP 尝试数。
7. **未独立验证 GPU 端。** 本次没有下载 Qwen 权重、加载真实 tokenizer 或启动 vLLM。已对 QwenHandler 的真实格式化/循环/Completions 请求路径做预设响应测试；服务端权重、精度、版本和硬件仍需在真实运行前记录核实。

因此这里交付的是“论文范围与已公布代码协议对齐的重放入口”，并不声称已经完整复现论文数值，或恢复了作者所有未公布的运行条件。

## 配置与运行

API 配置按要求留空：

```json
{
  "llm": {"base_url": "", "api_key_env": "OPENAI_API_KEY"},
  "qwen": {"base_url": "", "model_path_env": "GTTA_QWEN_MODEL_PATH"}
}
```

这段仅展示字段位置，不是完整运行配置。完整配置中论文指定的模型 ID、温度和覆盖范围已填好。`api_key_env` / `model_path_env` 是环境变量名，不是凭证或路径值。程序不会将空地址自动替换为 SDK 默认地址；`prepare` 可以离线生成清单，真实阶段会在空地址处停止。

安装与核验：

```bash
cd /Users/jsu/test_time_adaptation
UV_CACHE_DIR=/private/tmp/gtta-uv-cache uv venv .venv-paper --python python3
UV_CACHE_DIR=/private/tmp/gtta-uv-cache uv pip install \
  --python .venv-paper/bin/python -r requirements-paper.lock.txt
.venv-paper/bin/python -m unittest discover -s tests -v
.venv-paper/bin/python -m gtta.paper prepare \
  --run-dir outputs/bfcl_paper_dg_preflight_20261030
```

`requirements-paper.txt` 标明直接依赖来源；`requirements-paper.lock.txt` 固定本次本地验证环境。该锁是本项目的客户端环境，不是作者提供的锁；GPU 服务器使用独立、兼容 vLLM 0.7.3 的 Linux/Python/CUDA 环境，不能把本机 Python 3.13 的客户端锁当成 GPU 服务环境。

之后需要运行时，复制完整 JSON 到新配置文件，填写 API 地址和运行环境变量。GPT 阶段要求原厂地址 `https://api.openai.com/v1`；Qwen 地址指向原模型的 `/v1` completions 服务。配置、源文件或依赖变更后使用新输出目录；不要在模板预检目录上覆盖运行身份。

```bash
# 下列配置文件需要先从模板复制并完成 API 设置；本次没有创建含真实地址/凭证的配置。
.venv-paper/bin/python -m gtta.paper run \
  --config configs/bfcl_paper_dg.runtime.json \
  --run-dir outputs/bfcl_paper_dg_runtime --policy gpt41

# 同一台运行客户端中提供原始 Qwen tokenizer/config 目录，远端服务加载匹配权重。
.venv-paper/bin/python -m gtta.paper evaluate \
  --config configs/bfcl_paper_dg.runtime.json \
  --run-dir outputs/bfcl_paper_dg_runtime --policy qwen25_14b

.venv-paper/bin/python -m gtta.paper report \
  --config configs/bfcl_paper_dg.runtime.json \
  --run-dir outputs/bfcl_paper_dg_runtime
```

也可使用 `explore` → `extract` → `filter` → `freeze` → `evaluate` 分阶段运行。默认使用上游目标，不发送新的目标生成请求；如需独立重做目标生成，将新配置中的 `exploration_source` 改为 `resynthesized` 并使用新运行目录。此时 GPT-4o 重新生成目标，但继续固定上游分发任务中的初态；这与重放分发目标是两项不同实验。

运行规模为 80 个探索 episode、800 个评测 episode、80 个规则提取请求和 8 个过滤请求；可选重新生成目标增加 8 个请求。单个 episode 包含多轮、多步，不能将 episode 数量当成 API 请求数。模板的 `max_requests=100000` 是逻辑请求保护上限，不是金额上限，也不表示会发送该数量；空 API 模板不会触发调用。

## 结果与验证

每次运行写入 `manifest.json`（配置、全部 200 个任务 ID、80 个探索 ID、源码/数据哈希、上游提交、Python 和依赖版本）、`source_snapshot/`、`config.snapshot.json`、`requirements.freeze.txt`。阶段文件包含输入与内容哈希，修改缓存会被拒绝。

原始模型请求及响应在 `requests.jsonl`；规则在 `environment_dynamics.raw.json` / `environment_dynamics.filtered.json`。完整评测输出另导出到 `official_results/<policy>/<condition>/BFCL_v3_multi_turn_base_result.json`，采用官方 JSONL 结构；评分详情在 `scores/`。`summary.json` 只有两模型、两条件均覆盖全部 200 题时才标记 `empirical_complete=true`，论文参考数值单独标为 `paper_reference_only`。

2026-10-30 离线验证：46 项测试通过，包括 80 条分发探索任务的实际环境初始化、200 题原始参考调用通过官方 checker、200 题模型文本评分与原始 `multi_turn_runner` 的逐题差分、真实 GPT/Qwen handler 的停止行为/步数边界/反馈格式、原始过滤提示和空 API 阻断。所有模型响应均为测试预设值，不属于研究结果。当前未进行真实模型可用性核验或付费调用。
