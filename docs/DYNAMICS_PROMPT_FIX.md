# 按任务注入环境规则的修复与历史结果限制

核查日期：2026-11-02。修复标识：`task_dynamics_v2`。本次核查只读取历史产物并使用离线测试，没有重新请求真实模型。

## 根因与行为

固定上游 `24ba3040d3131ca49367ec12898e2150eb31aa5d` 的 `bfcl/model_handler/base_handler.py:650–656` 按 `initial_config.keys()` 顺序选取环境规则，每域内用 `"\n".join(json.dumps(item) ...)` 序列化，然后直接拼接各域字符串。跨域之间没有额外换行；这也是本地修复所保留的上游细节。

旧 `agent.run_episode → upstream.system_prompt` 把传入的整个规则字典序列化，`PaperRun.evaluate` 又传入全部八域的字典，因此所有任务都会看到全部规则。`involved_classes` 与 `initial_config` 可能不同，例如无状态 API 不一定出现在初态中；不能简单按函数文档所属类过滤。

修复后的 episode 依据 `initial_config` 选取规则，使用上述扁平 JSON 序列化。轨迹 `rules` / `rules_sha256` 表示选中的任务规则，`source_rules_sha256` 表示调用者提供的完整规则集；`dynamics_prompt_version` 记录注入版本。探索阶段不注入规则。

有效规则为空时，本地使用与 `no_adaptation` **完全相同**的 system prompt。此处有意修复上游的空规则边界：`model_handler/utils.py:330–334` 在环境规则模板已启用但字符串为空时没有填写 `{environmental_dynamics}`，会触发 `KeyError`。本地不复现该异常，也不保留空的规则说明段落作为潜在干扰。因此非空规则的选择与序列化对齐官方，空规则采用明确的本地策略。

## 对历史运行的核查

来源：`outputs/vllm_qwen35_9b_reproduction/environment_dynamics.filtered.json`、`requests.jsonl`、`scores/model/{no_adaptation,gtta_filtered}.json` 与固定 BFCL 主任务数据。

- 八域共 46 条过滤规则：GorillaFileSystem 11、MessageAPI 17、TwitterAPI 3、TradingBot 15；其余四域为 0。
- 单域车辆任务 `multi_turn_base_50` 的首个 system prompt：基线 18,613 字节，旧过滤组 31,589 字节；旧过滤组确实包含完整八域字典。它包含的不只是无关规则正文，还有序列化包装及规则模板说明。
- 评测 ledger 中有 prompt-token 用量的请求记录：基线 2,170 条，过滤组 2,320 条；prompt tokens 中位数分别为 6,035 与 8,787，总量分别为 12,972,128 与 20,257,614，相差 7,285,486。**这个差额不是已证实的 bug 可节省 tokens**：它同时包含请求次数、轨迹长度、工具反馈、重试与规则文本等因素。严格成本归因需要固定请求轨迹的反事实 token 统计或修复后重跑。

“无规则组”的口径也会改变统计：

| 分组口径 | 任务数 | 基线通过数 | 旧过滤组通过数 | 净变化 |
|---|---:|---:|---:|---:|
| `involved_classes` 的规则均为空 | 57 | 26 | 25 | −1 |
| 官方注入依据 `initial_config` 的规则均为空 | 66 | 28 | 28 | 0 |

两种口径中的旧过滤组均实际收到了完整 46 条规则，不能视为干净的零规则对照。−1 是第一种分组下的观测差异，不能单独归因为无关规则干扰；噪声与干扰可能存在，但真实规则效应偏高或偏低均无法从这轮结果确定。第二种分组净变化为 0 也不意味着没有个体任务变化或没有干扰。

## 缓存与复测

指纹验证默认关闭，仅改变源码或缓存输入摘要不足以阻止旧结果被读入。新的 flexible 评测使用 `resilient_v1/flexible/evaluation/task_dynamics_v2/`；旧 dev/test 入口使用 `evaluation/task_dynamics_v2/`。探索、提取、过滤缓存不因本次评测提示修复而迁移。官方 handler 后端保持原缓存路径及行为。

历史运行的请求、快照、分数和摘要未改写。要取得修复后的可比结果，应保留固定规则集与配置，在新运行目录重新冻结并评测；不能把旧分数改名为修复后的结果。若在同一目录续跑，评测会产生新的模型请求，旧分数文件及汇总会由新评测覆盖；隔离缓存不等于保留所有导出文件。启用 `--verify-fingerprints` 时，历史运行身份会因源码变更而拒绝续跑，应使用新目录。

## 验证

`tests/test_dynamics_prompt.py` 覆盖初态键过滤及顺序、多域序列化、零有效规则与基线一致、探索不注入规则、两种解码模式的实际 episode 消息及日志，以及两个评测入口在关闭指纹检查时绕开旧缓存。`tests/test_paper.py` 将非空多域规则段与真实固定上游 handler 的离线请求逐字比较，包括 Unicode 转义和跨域拼接。这些测试验证实现行为，不是修复后的模型效果或成本实验。

本次相关测试集共 48 项通过。全套发现运行另有 22 处错误，均为旧测试引用工作区及当前 HEAD 都不存在的 `deepseek_smoke.json`、`deepseek_flexible.json`、`featherless_flexible.json`；本修复没有恢复或替换这些历史配置。
