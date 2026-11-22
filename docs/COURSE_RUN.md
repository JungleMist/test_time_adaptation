# Project 9 全流程服务器运行

这个入口在同一个 Qwen3.5-9B 服务上完成正式 DG 复跑、规则分类与留出评测、连续任务流。代码包附有旧实验的小型证据包和固定依赖。正式运行从新的探索开始。

## 安装和预检

在有本地 NVIDIA GPU 推理服务的 Linux 主机解压代码包或同步仓库。客户端与模型服务各用自己的环境。客户端需要 Python 3.13、Git 和锁定依赖。

```bash
python3.13 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r requirements-paper.lock.txt
.venv-paper/bin/python scripts/bootstrap.py
bash scripts/run_qwen35_9b_course.sh check --offline --run-dir outputs/course_qwen35_9b_v3
```

默认访问 `http://127.0.0.1:8001/v1` 的 `qwen3.5-9b`。若服务地址、模型别名或客户端解释器不同，可设置 `GTTA_COURSE_BASE_URL`、`GTTA_COURSE_MODEL`、`GTTA_PYTHON`。推理服务须支持 Chat Completions、`/v1/models` 和关闭 Qwen thinking 的模板参数。API 若需认证，设置环境变量 `GTTA_COURSE_API_KEY`。服务元数据中只填运行参数。

模型服务可访问后，先运行一个独立的冒烟用例，再启动正式实验。

```bash
bash scripts/run_qwen35_9b_course.sh check --smoke --run-dir outputs/course_smoke
bash scripts/run_qwen35_9b_course.sh run --run-dir outputs/course_qwen35_9b_v3
```

正式运行开始前，脚本校验上游固定版本、依赖、数据、48 条参考轨迹和服务别名。`--smoke` 单独运行一道合成任务并保存请求日志。请求和服务返回的 token 继续计入汇总。

如需记录模型服务版本，可以通过 `--service-metadata /path/to/service.json` 或 `GTTA_COURSE_SERVICE_METADATA` 提供以下可选元数据。请替换示例值，保持续跑时的设置一致。脚本通过 `/v1/models` 校验模型别名，实际权重和参数由操作者核对。

```json
{
  "engine": "vllm",
  "engine_version": "<实际版本>",
  "checkpoint": "<实际模型仓库或本地权重标识>",
  "revision": "<实际权重 revision 或校验和>",
  "precision": "<实际 dtype>",
  "quantization": "none",
  "serving": {
    "max_model_len": 32768,
    "max_num_seqs": 1,
    "enable_thinking": false
  }
}
```

## 中断后继续

继续执行相同的 `run` 命令，保留同一个输出目录和实验设置。完成的回合由输入和内容指纹校验。中断中的回合会重跑，已发送请求仍计入成本。模型解码错误、状态失配和步数耗尽作为评测失败。探索、提取及过滤阶段若发生请求故障或修复后仍不合规范，运行停在该阶段；重试仍有问题时可查看 `run.log`、`abc/failures.jsonl` 和 `abc/requests.jsonl`。调整运行设置后从新目录启动。

默认单次请求的超时阈值为 180 秒。请求超时后等待 20 秒再试，最多重试 3 次。

课程配置中的 `policy_max_tokens` 默认为 512，统一用于 BFCL base 和留出集所有策略臂的单步生成和格式纠错。服务返回 `finish_reason=length` 时，该题以 `pipeline:generation_limit` 计为失败并保留在分母中，评测继续运行后续题目。请求账本保留截断响应、结束原因和服务返回的 token 用量。探索、规则提取、规则过滤和规则分类使用其各自的生成设置。连续任务流继续使用 384 token 上限。

本变更写入实验指纹。旧版 v1、v2 的缓存仅供审计，使用新目录开始正式运行。课程入口自动启用指纹校验。比较结果时应注明生成上限，因为合法但较长的调用也可能触顶。

```bash
bash scripts/run_qwen35_9b_course.sh status --run-dir outputs/course_qwen35_9b_v3
bash scripts/run_qwen35_9b_course.sh export --run-dir outputs/course_qwen35_9b_v3
```

## 实验口径和产物

| 阶段 | 设计与产物 |
| --- | --- |
| 探索至冻结 | 80 个发布探索目标，留存调用、观察、候选和过滤决策；记录无反馈及空规则域 |
| BFCL 正式复跑 | 200 题 × 3 臂，保留逐题 BFCL 评分及工具调用 |
| 规则分类 | 为历史 224 个候选和 93 条保留规则以及本次规则逐条打标签；`annotations/*.json` 包含规则、引用、临近观察、筛选决定、类型和证据支持度 |
| 新增留出集 | 文件系统、车辆控制各 24 题；六臂顺序轮换，`frozen/` 保存问题、参考评分和规则池的独立文件 |
| 连续任务流 | 3 条 × 30 题 × 4 臂，分别报告切换前 12 题、切换后首段 6 题与后续段 12 题 |

留出集是项目自建的同域题，覆盖六种多轮模板。离线预检检查与旧题的题面、初始状态及参考调用结构重叠，开发调试使用旧题和独立冒烟夹具。每种类型的注入臂使用相应原始规则，格式不合规而未决的标注也归入混合类型，计数单列。分类由模型执行，使用固定规范和验证过的引用，可在人工作业中按 ID 复核。不同规则池的规模和输入 token 会影响组间差异。

`summary.json` 有配对增益、负迁移、调用错误、调用匹配、规则暴露和请求成本。匹配在同一轮比较调用名及参数，合法等价路径可能得分较低。`holdout_review.json` 给出回归个案的实际动作和可追查的候选规则 ID。抽取错误和不恰当迁移的候选标志来自标注与动作对齐，因果归因需要核对证据。历史环境切换的结论及短轨迹见 [离线演示](COURSE_DEMO.md)。

### 从汇总指标追到单题

以留出集的负迁移为例，可以沿同一个运行目录核对计算过程。

1. 在 `manifest.json` 核对实际配置，在 `frozen/holdout_rules.json` 核对每个实验臂的规则和注入顺序。[协议配置](../gtta/paper_config.py) 定义 A/B/C 的条件，[课程编排](../gtta/course.py) 将新规则的分类结果接入六臂留出评测。
2. 从 `summary.json` 的 `sections.bfcl_holdout.conditions.<实验臂>.overall.negative_transfer` 找到计数和分母。对同一题 ID，打开 `holdout_episodes/no_adaptation/<题目ID>.json` 和目标实验臂下的对应文件，比较两份记录的 `value.score.valid`。基线通过且目标臂失败计一次负迁移，分母为该组全部题目。分域汇总采用该域全部题目作分母。
3. 在同一文件的 `value.record.trajectory` 查看工具调用与停止原因，用 `value.injected_rule_ids` 对照 `annotations/fresh.json`。逐题评测、配对汇总和回归标记均在 [课程 BFCL 模块](../gtta/course_bfcl.py) 中，`holdout_review.json` 保留对应个案供复核。

报告的投稿源为 `docs/AIAA-4051-Project-9-Report.tex`。正式运行结束后，把同目录导出的 `course_results.tex` 加入 TeX 搜索路径重新编译，即可纳入服务器结果。

```bash
TEXINPUTS="$PWD/outputs/course_qwen35_9b_v3:" \
  latexmk -pdf -outdir=tmp/pdfs/course docs/AIAA-4051-Project-9-Report.tex
```
