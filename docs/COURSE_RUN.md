# Project 9 全流程服务器运行

这个入口在同一个 Qwen3.5-9B 服务上完成正式 DG 复跑、规则分类与留出评测、连续任务流。代码包附有旧实验的小型证据包和固定依赖。正式运行从新的探索开始。

## 安装和预检

在有本地 NVIDIA GPU 推理服务的 Linux 主机解压代码包或同步仓库。客户端与模型服务各用自己的环境。客户端需要 Python 3.13、Git 和锁定依赖。

```bash
python3.13 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r requirements-paper.lock.txt
.venv-paper/bin/python scripts/bootstrap.py
bash scripts/run_qwen35_9b_course.sh check --offline --run-dir outputs/course_qwen35_9b_v1
```

默认访问 `http://127.0.0.1:8001/v1` 的 `qwen3.5-9b`。若服务地址、模型别名或客户端解释器不同，可设置 `GTTA_COURSE_BASE_URL`、`GTTA_COURSE_MODEL`、`GTTA_PYTHON`。推理服务须支持 Chat Completions、`/v1/models` 和关闭 Qwen thinking 的模板参数。API 若需认证，设置环境变量 `GTTA_COURSE_API_KEY`。服务元数据中只填运行参数。

运行 `nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits` 查出模型 worker PID 和 GPU UUID。使用专用 GPU，所有该服务的 GPU 计算进程都应列在 `GTTA_COURSE_WORKER_PIDS`。服务重启后更新 PID。模型权重、服务参数或 GPU UUID 变化时须使用新运行目录。配置中的模型参数由操作者填写并核对，预检可以验证 API 上的别名和 GPU 上的进程归属。

将以下示例存为服务器本地的 `service.json`，把示例字段替换成真实值。

```json
{
  "engine": "vllm",
  "engine_version": "<实际版本>",
  "checkpoint": "<实际模型仓库或本地权重标识>",
  "revision": "<实际权重 revision 或校验和>",
  "precision": "<实际 dtype>",
  "quantization": "none",
  "gpu_uuids": ["GPU-<nvidia-smi 返回的 UUID>"],
  "serving": {
    "tensor_parallel_size": 1,
    "max_model_len": 32768,
    "max_num_seqs": 1,
    "enable_thinking": false
  }
}
```

```bash
export GTTA_COURSE_SERVICE_METADATA="$PWD/service.json"
export GTTA_COURSE_WORKER_PIDS="1234"
bash scripts/run_qwen35_9b_course.sh check --smoke --run-dir outputs/course_smoke
bash scripts/run_qwen35_9b_course.sh run --run-dir outputs/course_qwen35_9b_v1
```

`--smoke` 单独跑一道合成任务，记录一个推理请求及成本。正式运行开始前会校验上游固定版本、依赖、数据、48 条参考轨迹、服务别名和 GPU 分配。

## 中断后继续

继续执行相同的 `run` 命令，保留同一个输出目录和实验设置。完成的回合由输入和内容指纹校验。中断中的回合会重跑，已发送请求仍计入成本。模型解码错误、状态失配和步数耗尽作为评测失败。探索、提取及过滤阶段若发生请求故障或修复后仍不合规范，运行停在该阶段；重试仍有问题时可查看 `run.log`、`abc/failures.jsonl` 和 `abc/requests.jsonl`。调整运行设置后从新目录启动。

```bash
bash scripts/run_qwen35_9b_course.sh status --run-dir outputs/course_qwen35_9b_v1
bash scripts/run_qwen35_9b_course.sh export --run-dir outputs/course_qwen35_9b_v1
```

正式 GPU 费用口径为运行所占用的墙钟时长乘以经进程查询核实的 GPU 数，包含重试和阶段间处理。脚本在每次派发前检查 49 GPU-hours 上限，为一个在途请求保留 5 分钟，达到停止线时仍写出部分汇总并退出 75。正常停止区间之间的时间不计入。若进程被强行杀死，续跑时将尚未关闭的占用区间保守计至重新启动；因此 GPU 用量可能偏高。此口径不含服务启动前、冒烟目录、历史运行和脚本退出后服务继续空闲的时长。正式汇总和冒烟账本可分别核查。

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

报告的投稿源为 `docs/AIAA-4051-Project-9-Report.tex`。正式运行结束后，把同目录导出的 `course_results.tex` 加入 TeX 搜索路径重新编译，即可纳入服务器结果。

```bash
TEXINPUTS="$PWD/outputs/course_qwen35_9b_v1:" \
  latexmk -pdf -outdir=tmp/pdfs/course docs/AIAA-4051-Project-9-Report.tex
```
