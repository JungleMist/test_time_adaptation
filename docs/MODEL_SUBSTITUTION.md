# 无 OpenAI API 的论文协议模型替代实验

> 2026-11-01：模型替换协议现已允许 `decoding.mode: flexible`；`configs/local.json` 启用一次格式纠错。当前入口同时增加规则结构验证、无证据处理和逐任务失败隔离，详见 [容错流水线差异记录](RESILIENT_PIPELINE.md)。下文保留的原始设置说明不代表这些容错措施与官方执行过程完全一致。

2026-11-01。两份 YAML 及同名 JSON 现在对齐 `bfcl_paper_dg.json` 的 **GPT prompting 分支**，区别只保留模型选择和必需的 API 连接信息，以及“模型替代”的协议标识。不会把托管 Qwen 模型强行接到论文中本地 Qwen 的 tokenizer/Completions 分支，因为它需要原始权重、tokenizer 与 GPU 服务，不能视为任意 Chat Completions 服务。

## 统一设置

| 项目 | 两份替代配置的共同设置 |
|---|---|
| 任务 | 完整 `multi_turn_base` 200 题，含多域任务；不再取 4/10 题子集 |
| 探索 | 官方分发的相同 80 个目标/初态，每域 10 个；保留上游初态 quirks |
| 提示与推理 | 原始 OpenAIHandler 的 prompting 方法、工具反馈、停止行为及步数边界 |
| 规则提取与过滤 | 原始 notebook 格式和提示，不添加来源 ID 指令 |
| 解码 | 官方解码；关闭调用块恢复、JSON 调用转换、参数规范化和格式纠错 |
| 策略温度 | 0 |
| 阶段采样 | goals 温度 1、top_p 0.95；extract/filter 省略温度，与原模板一致 |
| 输出 token 上限 | `null`，不发送人为输出上限 |
| 对照 | 无适应、过滤 DG，每个配置 200 × 2 = 400 个评测 episode |
| 评分 | 原始 BFCL 状态与响应检查，不额外增加失败条件 |
| 传输设置 | 相同阶段传输配置 timeout=180、retries=2、请求保护上限 100000、代理设置；策略继续使用原 handler 的 SDK 超时/重试行为；无专有 extra_body |
| API 地址 | 均留空，不回退到 SDK 默认地址；无明文密钥 |

历史文件名 `flexible` 保留以便查找，实际已切换为 `decoding.mode: official`。DeepSeek 的专有 `thinking: disabled` 和不同步数/token 预算已移除。

## 保留的模型差异

沿用修改前配置中的模型 ID，不在此次改动中另选模型，也未在线确认其可用性：

| 阶段 | Featherless | DeepSeek |
|---|---|---|
| 探索及评测 policy | `Qwen/Qwen3.8-27B` | `deepseek-flash` |
| goals（默认不重新生成） | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `deepseek-flash` |
| extract | `zai-org/GLM-5.3` | `deepseek-flash` |
| filter | `moonshotai/Kimi-K3` | `deepseek-flash` |
| 凭证环境变量名 | `FEATHERLESS_API_KEY` | `DEEPSEEK_API_KEY` |

目标默认重放官方分发文件，因此 goals 模型不会被调用。两个实验会分别探索、提取和过滤，所得规则可随模型变化；这比较的是整套模型配置，不能将最终差异单独归因于 policy 模型。若要单独比较 policy，需要进一步固定同一份探索轨迹和规则。

客户端可以保证发送相同的可控实验参数，但无法保证不同服务的默认推理模式、未传温度时的默认值、上下文/输出限制和模型版本相同；`max_tokens: null` 也不表示服务没有输出限制。这些应作为服务/模型差异披露，不能声称只存在权重层面的差别。

## 使用

```bash
cd /Users/jsu/test_time_adaptation
# 离线预检，不发送模型请求；API 留空会列入未配置项。
.venv-paper/bin/python -m gtta.paper prepare --config configs/featherless_flexible.yaml --run-dir outputs/featherless_paper_preflight_20261101
.venv-paper/bin/python -m gtta.paper prepare --config configs/deepseek_flexible.yaml --run-dir outputs/deepseek_paper_preflight_20261101
```

安装依赖见 `requirements-paper.txt` / `requirements-paper.lock.txt`，YAML 需要 PyYAML。将来运行时，先复制配置填写对应服务地址，在运行环境设置相应凭证，再使用新的输出目录：

```bash
.venv-paper/bin/python -m gtta.paper run --config configs/featherless_flexible.runtime.yaml --run-dir outputs/featherless_paper_runtime
.venv-paper/bin/python -m gtta.paper run --config configs/deepseek_flexible.runtime.yaml --run-dir outputs/deepseek_paper_runtime
```

这两个 `.runtime.yaml` 文件需自行从模板复制；本次没有创建包含真实连接信息的配置。支持 `explore` → `extract` → `filter` → `freeze` → `evaluate` 分阶段运行。旧 `python -m gtta ... --config <这两份配置>` 也会转入论文入口，不应再使用 `--split-file` 或测试子集参数。

每次运行只评测该配置的一个 policy 模型；共用相同 200 个任务 ID、两组对照。汇总记录 `paper_original_models: false` 和替代模型映射，完成全部 400 个评测 episode 才报告完成。历史缓存不覆盖；任何模型、协议、源码或配置修改都必须使用新输出目录。

本次仅完成配置与代码离线验证，不调用付费服务，不产生新的模型成绩。测试会比较两份替代配置与严格模板的共同实验字段，并使用预设 SDK 响应检验完整 80 次探索、提取、过滤、冻结和官方推理路径，无需 OpenAI 凭证。

验证命令：`.venv-paper/bin/python -m unittest discover -s tests -v`。本次合计 50 项测试通过。
