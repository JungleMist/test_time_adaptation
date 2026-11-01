# 现有 outputs 解码问题审计

读取时间：2026-10-28T08:31:48.648933+00:00。只读分析，没有调用模型或修改解码器。outputs/test 正在变化，此报告以审计 JSON 中保存的读取快照为准。

## 统计口径

逐个读取已保存的轨迹文件，按 steps 中的 decode_error 计数；不重复扫描 results.json 中的汇总。原始 JSON/JSONL 文件均可读取。自然语言结束或拒绝是基于文本形态的分类，不等同于已经完成目标。没有日志的中断步骤无法加入轨迹计数。offline_check 为离线验证，不是模型实测。

目录之间不独立：featherless_api_recovered 复用了 aborted_fenced_filter 的 20 条探索和 116 条请求前缀。共发现 20 组内容完全相同的轨迹。因此下表和分类合计是保存记录数，不是独立样本数；不得用累计总数计算跨模型失败率。

## 各运行保存的 decode_error

| 目录 | 探索 episode / 错误 | 开发 episode / 错误 | 测试 episode / 错误 |
|---|---:|---:|---:|
| deepseek_auth_check | 0 / 0 | 0 / 0 | 0 / 0 |
| deepseek_smoke_v2 | 4 / 3 | 12 / 36 | 30 / 96 |
| deepseek_strict_decoder_diagnostic | 4 / 4 | 12 / 36 | 0 / 0 |
| featherless_api | 20 / 8 | 12 / 36 | 0 / 0 |
| featherless_api_aborted_empty_exploration | 20 / 6 | 0 / 0 | 0 / 0 |
| featherless_api_aborted_empty_response | 17 / 7 | 0 / 0 | 0 / 0 |
| featherless_api_aborted_fenced_filter | 20 / 5 | 0 / 0 | 0 / 0 |
| featherless_api_aborted_servercap4096 | 0 / 0 | 0 / 0 | 0 / 0 |
| featherless_api_recovered | 20 / 5 | 12 / 36 | 30 / 96 |
| offline_check | 1 / 0 | 0 / 0 | 0 / 0 |
| test | 9 / 5 | 0 / 0 | 0 / 0 |

共 379 条保存的解码错误，308 条之前在同一轮有过工具交互，71 条同轮尚无工具交互；两者都不能直接推导任务成功与否。

## 错误类别

| 文本形态 | 保存记录数 | 原因与影响 |
|---|---:|---|
| 自然语言结束或拒绝 | 286 | 纯总结、回答或拒绝无法作为函数表达式解析；可能已完成动作，也可能提前放弃，需要评分确认 |
| 说明文字混合调用 | 39 | 严格 AST 解析整段文字，合法调用也没有执行 |
| 调用表达式或参数语法错误 | 15 | 路径或文件名没有引号、函数没有括号等 |
| 照抄提示词占位模板 | 13 | func_name1(...params_value2...) 是格式示例，无法作为实际调用执行 |
| 多个独立调用列表 | 12 | 连续输出多个 [call()]，不构成一个表达式；旧宽容版拒绝多个候选 |
| JSON 对象或字符串数组冒充调用 | 9 | [{"name":...}]、[{"pwd":{}}]、["pwd()"] 均不符合 [pwd()] 协议 |
| JSON 小写常量 | 4 | 旧 literal_eval 拒绝 true/false；当前版本却可能把它们变成字符串 |
| 空响应 | 1 | 保存轨迹中为空的 policy 回复；另有旧客户端中断请求未形成轨迹 |

分类按互斥规则自动归类，以原始响应复核为准。全量原文、文件、轮次、步骤与同轮交互数均见 outputs/decoding_audit_20261028.json。

## 解码器版本及实际差异

1. deepseek_strict_decoder_diagnostic：初始严格版，要求整段为调用列表，只允许文档函数及字面量参数。探索 4/4 在首步失败，工具调用为零。
2. deepseek_smoke_v2：从说明文字中寻找唯一合法调用列表。单个列表可恢复；多个独立列表拒绝。literal_eval 仍拒绝 true/false。该版本没有在解析前识别带总结文字的 ###STOP，因此 3 次探索末尾的总结加 STOP 仍被计为错误。
3. Featherless 系列及当前 test：对齐固定上游 prompting 解析语义，去除边缘反引号、补括号，再用 AST 解析。不能提取正文中的调用；第二步起含 ###STOP 即结束，首步带 STOP 仍进入解析。异常统一包装后留下 SyntaxError / ValueError / AttributeError / NameError / IndentationError。它们反映失败路径，不是独立根因。

## 代表性证据

- `outputs/test/exploration/explore_GorillaFileSystem_5.json`，turn=0，step=6：调用表达式或参数语法错误。

```text
[cp(source=test_document.txt, destination=new_folder)]
```

- `outputs/test/exploration/explore_GorillaFileSystem_0.json`，turn=0，step=0：JSON对象或字符串数组冒充调用。

```text
["pwd()"]
```

- `outputs/featherless_api_aborted_empty_exploration/exploration/explore_GorillaFileSystem_3.json`，turn=0，step=6：调用表达式或参数语法错误。

```text


[cd(folder=photography/subfolder)]
```

- `outputs/featherless_api_recovered/evaluation/test/gtta_raw/multi_turn_base_6.json`，turn=0，step=0：JSON对象或字符串数组冒充调用。

```text
[
  {"name": "pwd", "parameters": {}},
  {"name": "ls", "parameters": {}},
  {"name": "find", "parameters": {"name": "communal"}}
]
```

- `outputs/deepseek_smoke_v2/evaluation/test/gtta_raw/multi_turn_base_29.json`，turn=0，step=0：JSON小写常量。

```text
[cd(folder="VisionX"), du(human_readable=true)]
```

## JSON 数组解码与响应异常

对全部已保存 goals/extract/filter 响应，分别使用各运行代码快照中的 json_array 和当前 json_array 离线复现：

- aborted_fenced_filter 的 requests.jsonl 第 116 行：过滤结果为 fenced JSON 后附说明；旧版 JSONDecodeError，当前版成功恢复 17 条规则。recovered 中复制的这条响应当前也通过，不能当成两次独立故障。
- aborted_servercap4096 的 requests.jsonl 第 3 行：VehicleControlAPI 目标生成 finish_reason=length，响应数组被截断；旧版和当前版均无法解析。该目录共两条 length 回复，包含 doctor 的空回复，不能全归因于目标 JSON。实际客户端在 JSON 数组解析前已拦截截断。
- aborted_empty_response：policy 空 content 使旧客户端中断；恢复版允许空 policy 回复进入轮次终止语义。空响应不能推断是网络故障、推理内容丢失或模型拒绝，因为 ledger 未保存完整原始 message。
- HTTP 401、URLError、缺少 API key 属于认证、传输或配置问题，不是函数/JSON 解码问题。历史 last_error 可能早于已完成的状态，需结合当前 status 和结果文件。
- 未发现其他已保存 goals/extract/filter 响应的数组解析失败。数组解析通过不等于规则结构、来源或语义正确；后续字段校验是另一层。远端完整 HTTP 响应未全部保存，无法追溯所有传输层 JSON 解码细节。

## 影响判断

- deepseek_smoke_v2：开发 36、测试 96 条解码错误；其开发 8 个成功 episode、测试 16 个成功 episode 全都带有解码错误。
- featherless_api_recovered：开发 36、测试 96 条解码错误；其开发 3 个成功 episode、测试 9 个成功 episode 全都带有解码错误。
- 恢复版测试 96 条错误中，80 条为自然语言结束或拒绝，10 条说明加调用，5 条 JSON 对象数组，1 条空响应。五条 JSON 对象数组全部集中在 gtta_raw/multi_turn_base_6 的不同用户轮次。
- 恢复版探索 20 次中有 5 次零调用，对规则覆盖有直接影响；测试成功率变化仍同时受到动作选择、规则内容和环境状态影响，不能全部归因于解码器。

## 当前仍存在的隐蔽问题与处理建议

当前离线复现 decode_calls("[du(human_readable=true)]") 返回 du(human_readable='true')：小写布尔词转成字符串。未加引号的 test_file.txt 是 Attribute 节点，产生 ValueError；photography/subfolder 是除法表达式，进入 BinOp 求值后产生 NameError。异常类名本身无法定位这些模型格式问题。

优先改进诊断：保留异常链、解析阶段、格式分类、同轮此前调用数，以及官方评分；将轮次结束与阻断动作分开统计。用官方评分确认影响，不以文本中的 Done 或总结判断完成。

若保留官方复现实验协议，保持原解码语义并加强提示词实例，明确字符串引号、Python 布尔值与只输出一个调用列表。若增加抽取、格式重试、JSON 调用转换或类型规范化，应在新的运行目录作为独立协议比较，保存原始响应与转换记录；不得覆盖原缓存或把修复后的结果当成原实验。不要用简单正则拼接多个动作列表，因模型尚未看到前一步反馈。

当前 JSON 扫描器接受第一个可解析数组，可能在损坏主数组中选中内部数组；现有目标数量与规则字段校验提供部分保护，但这不是严格结构化输出保证。此处是代码推断的风险，未在现有日志中确认造成错误结果。

本次只新增审计文档和审计数据，不修改历史输出、评分、配置和解码实现。
