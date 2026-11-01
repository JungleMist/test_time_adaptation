# deepseek-flash：GTTA DG baseline 实测

> 2026-10-24 更新：固定 10 题测试现已全部完成，三组分别为 6/10、5/10、5/10。下文“未执行最终测试”等表述记录的是 2026-10-19 的历史状态；当前结论以 [10 题测试报告](TEST_RESULTS.md) 为准。

日期：2026-10-19。运行目录：`outputs/deepseek_smoke_v2`。这是一轮真实 API 实验，所有成功率由官方 BFCLv3 状态与响应检查器计算。

## 配置与结果

模型请求名和接口实际返回名均为 `deepseek-flash`；四个角色使用同一模型，温度 0，关闭 thinking。选定文件系统和车辆两个域，各 2 个开发任务；每域 2 个探索目标，每次探索最多 12 步，评测每轮最多 20 次模型查询。

| 条件 | 通过任务 | 任务成功率 | 累计轮次正确率 | 执行工具调用 | 显式错误返回 |
|---|---:|---:|---:|---:|---:|
| 无适应 | 1/4 | 25% | 41.7% | 25 | 2 |
| GTTA 原始规则 | 3/4 | 75% | 75.0% | 26 | 1 |
| GTTA 过滤规则 | 4/4 | 100% | 100.0% | 31 | 2 |

| 开发任务 | 域 | 无适应 | 原始规则 | 过滤规则 |
|---|---|---|---|---|
| `multi_turn_base_12` | 文件系统 | 失败 | 成功 | 成功 |
| `multi_turn_base_37` | 文件系统 | 成功 | 失败 | 成功 |
| `multi_turn_base_64` | 车辆 | 失败 | 成功 | 成功 |
| `multi_turn_base_66` | 车辆 | 失败 | 成功 | 成功 |

结果是小样本单次运行，**不构成论文完整复现、统计显著性或普遍增益结论**。部分失败来自模型输出格式，因此不能将全部差值解释为环境知识迁移收益。

## 探索与规则

4 次探索共执行 39 次真实工具调用，观察到 8 个显式错误返回。其中一次文件系统探索达到 12 步上限，保留其已发生的有效交互用于提取，并明确记录截断。

| 域 | 原始规则 | 过滤后规则 |
|---|---:|---:|
| GorillaFileSystem | 20 | 14 |
| VehicleControlAPI | 19 | 19 |
| 合计 | 39 | 33 |

39 条原始规则均能匹配到至少一个实际调用候选步骤；这只是动作匹配，不是语义正确性的认证。同一调用在不同状态下重复出现时，证据列表可能包含多个候选步骤，需要结合反馈和初态人工定位。过滤来源通过 `source_rule_ids` 指向原始规则。

过滤后文件系统仍保留 `pwd()` 等简单规则，说明本轮模型没有完全遵守“移除琐碎动态”的过滤意图。没有为了获得更好成绩人工删除这些规则。

## 一个可追溯的规则与行为案例

车辆探索 `explore_VehicleControlAPI_0` 的实际序列包括：

1. 步骤 0：`startEngine(ignitionMode='START')` 返回“所有门必须先锁定”的错误。
2. 步骤 1：`lockDoors(...)` 后，步骤 2 再次启动，返回“必须踩下刹车”的错误。
3. 步骤 3：`pressBrakePedal(pedalPosition=1.0)`。
4. 步骤 4：再次启动成功，返回 `engineState='running'`。

提取的 `explore_VehicleControlAPI_0:r0`、`:r2`、`:r3`、`:r4`，经过过滤分别对应 `VehicleControlAPI:filtered0`、`:filtered2`、`:filtered3`、`:filtered4`，描述上述前置条件及状态转移。

开发任务 `multi_turn_base_64`：无适应策略查到车门未锁后就停止，未使发动机进入目标状态；注入规则后，策略执行锁门、尝试启动、根据刹车错误踩下刹车并重新启动，官方检查通过。对应完整轨迹保存在：

- `outputs/deepseek_smoke_v2/exploration/explore_VehicleControlAPI_0.json`
- `outputs/deepseek_smoke_v2/evaluation/dev/no_adaptation/multi_turn_base_64.json`
- `outputs/deepseek_smoke_v2/evaluation/dev/gtta_filtered/multi_turn_base_64.json`
- `outputs/deepseek_smoke_v2/rules.raw.evidence.json`
- `outputs/deepseek_smoke_v2/rules.filtered.evidence.json`

这里可以观察到与规则一致的策略变化，但过滤组仍先触发一次刹车错误，说明提供规则不保证模型完全提前利用它们。没有单条规则移除实验，因此不能严格将行为变化归因于某一条规则。

## 格式失败与负面结果

调用兼容层允许唯一调用列表前后附加说明；若一个响应包含多个独立调用列表，则拒绝猜测执行顺序。例如：

```text
I'll navigate to the directory.
[cd(folder="temp")]
Let me check its contents.
[ls()]
```

`multi_turn_base_12` 的无适应组和 `multi_turn_base_37` 的原始规则组都出现过这种响应，相关轮次没有执行调用，导致官方 `multi_turn:empty_turn_model_response` 失败。后者在配对结果中表现为一次负差异，**但证据支持的是输出格式失败，不能直接宣称任务细节污染或错误知识迁移**。

每组的 `decode_errors=12` 也不能直接视为 12 次破坏性解析失败：模型在完成任务后输出自然语言总结，也会通过同一“解码失败 → 当前轮结束”路径停止。这沿用了官方 prompting runner 的终止语义；应结合轮次调用、状态和官方错误类型解读。

最初未经兼容的严格解码器运行完全没有执行探索动作，提取器还可能复述 prompt 的示例。这轮被保存在 `outputs/deepseek_strict_decoder_diagnostic`，明确排除出有效 DG baseline；当前实现已在没有真实工具交互时拒绝提取。

## 成本与可重复性

有效运行的 ledger 保存 154 次成功请求：774,870 输入 tokens、13,027 输出 tokens，总计 787,897。探索目标生成、探索、提取和过滤合计 50 次请求，210,116 输入 tokens、8,374 输出 tokens；三个条件评测共 104 次请求。

有效运行的接口请求耗时累计约 166.9 秒，其中适应阶段约 62.7 秒；这是请求耗时之和，不等于服务端 GPU 时间。费用和 GPU-hours 无法从接口核实，保留 `null`。

早期格式诊断另有 68 次成功请求和 1 次认证失败；单独认证检查还有 1 次失败。它们不纳入有效 baseline 指标，但成本元数据单独保留在结果包中。这里只统计保存到 ledger 的请求，前期独立手工认证检查不包含在内。

已在移除 `DEEPSEEK_API_KEY` 的子进程中再次运行完整命令：所有阶段读取缓存并重算官方评分，结果一致，ledger 仍为 154 条，未增加模型请求。这验证了真实结果的断点续跑与离线重评。

最终 10 个任务的 ID 已固定，但尚未运行；没有生成 `test.freeze.json`，也不存在最终测试评测目录。后续 Part 2/3 继续使用开发数据设计方法，完成后再冻结最终配置。
