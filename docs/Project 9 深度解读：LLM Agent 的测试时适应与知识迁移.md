# Project 9 深度解读：LLM Agent 的测试时适应与知识迁移



已核对项目原文

研究型项目

GPU 预算：低于 50 小时



## 一、项目定位与核心研究问题

## Test-Time Adaptation for LLM Agents

面向大语言模型智能体的测试时适应

项目负责人：Linxiao Cao

这份 Project 9 的核心问题是：

LLM Agent 在执行任务过程中获得的哪些经验值得保留？哪些知识能够迁移到后续任务？哪些经验一旦被错误复用，反而会降低 Agent 的表现？

项目并不要求重新训练一个大语言模型，而是研究 Agent 如何在推理和工具交互过程中积累、筛选、组织并复用经验。

我认为这是 13 个选题中与你当前 FYP 研究方向契合度很高的一个，因为它同时涉及：

- Agent 交互轨迹分析
- Test-Time Learning / Adaptation
- 小模型 Agent 的能力增强
- 经验筛选与知识迁移
- Benchmark 和受控实验设计

但需要明确：Project 9 的研究对象是测试时知识及其迁移机制，并不是 On-Policy Distillation。 两者可以共享部分基础设施，但不应混为一谈。

### 1.1 课程正式要求

根据上传的 Project 9 说明，其四个部分如下。

| 部分   | 权重 | 核心任务                         | 必须交付的结果                    |
| ------ | ---- | -------------------------------- | --------------------------------- |
| Part 1 | 30%  | 复现原有测试时适应方法           | 可运行代码、基线结果、交互轨迹    |
| Part 2 | 25%  | 分析积累的经验及其可迁移性       | 知识分类体系、正负迁移案例        |
| Part 3 | 35%  | 设计按知识作用范围进行迁移的机制 | 新方法、跨任务和跨环境对比实验    |
| Part 4 | 10%  | 报告与演示                       | 约 6 页研究报告、代码、代表性轨迹 |

原文指定：

- 主要复现方法：Grounded Test-Time Adaptation（GTTA）的非参数环境建模部分。
- 主要 Benchmark：Berkeley Function Calling Leaderboard（BFCL）。
- 可选 Benchmark：Evo-Memory。
- 采用固定顺序的任务流，并预先定义环境变化。
- 测试期间只能使用此前及当前交互中可获得的信息。
- 最终测试集必须在方法设计结束后保持冻结。
- GPU 总预算低于 50 GPU-hours。

项目允许负面结果，只要实验控制严谨、原因分析充分。

## 二、理解这个项目最重要的三个概念

### 2.1 Test-Time Adaptation 是什么？

通常，LLM Agent 运行时模型权重保持固定：

\[ a_t \sim \pi_\theta(a\mid h_t) \]

其中：

- \(\theta\)：模型参数
- \(h_t\)：当前任务的交互历史
- \(a_t\)：Agent 选择的动作

Test-Time Adaptation（TTA）允许 Agent 利用部署后的交互信息改变后续决策。

一种非参数实现是：

\[ a_t \sim \pi_\theta(a\mid h_t,\mathcal M_t) \]

这里 \(\mathcal M_t\) 是 Agent 已经积累的知识或记忆。

模型参数 \(\theta\) 不变，但作为输入的记忆会不断更新。

这与 Fine-Tuning 的区别是：

| 维度         | Fine-Tuning          | 非参数 Test-Time Adaptation  |
| ------------ | -------------------- | ---------------------------- |
| 模型权重     | 更新                 | 保持固定                     |
| 经验存储     | 模型参数             | 外部记忆、规则、上下文       |
| 适应时机     | 通常为训练阶段       | 部署或任务执行阶段           |
| GPU 开销     | 需要反向传播         | 主要是推理                   |
| 知识遗忘方式 | 参数干扰或灾难性遗忘 | 过期记忆、错误检索、知识污染 |

需要注意，TTA 是更广义的概念，也可以包含参数更新。这里只讨论课程明确要求的非参数部分。

### 2.2 Environment-Level Knowledge 与 Task-Specific Knowledge

假设 Agent 可以操作一个模拟文件系统。

用户的第一个任务是：

> 在 `reports` 目录中创建一个文件，然后读取文件内容。

Agent 通过交互发现以下经验。

经验 A

环境级知识

`read_file()` 需要文件已经存在，否则会返回文件不存在错误。

描述 API 的一般行为，可能在同一个环境中的多个任务之间复用。

经验 B

任务级知识

当前任务的目标文件是 `reports/sales_2026.csv`。

描述当前任务实例，不应被当成后续无关任务的目标。

经验 C

可能过期的知识

在当前环境版本中，`delete_file()` 不允许删除非空目录。

可能是一条正确的环境规则，但如果 API 实现或权限发生变化，就需要重新验证。

问题在于：传统的 Agent Memory 机制经常把这些经验作为普通文本保存，再通过语义相似度统一检索。

结果可能是：

- 环境规则得不到充分利用。
- 任务细节被错误迁移。
- 过期经验继续影响决策。
- 错误推断因为反复出现而被强化。

Project 9 要研究的正是这些问题。

### 2.3 Positive Transfer 与 Negative Transfer

假设 Agent 已完成任务 \(T_1\)，并保留了经验 \(M_1\)。

执行后续任务 \(T_2\) 时，比较：

\[ P(\text{Success}(T_2)\mid M_1) \]

与

\[ P(\text{Success}(T_2)\mid \varnothing) \]

如果保留经验提高了成功概率，就表现为正迁移；如果降低了成功概率，则表现为负迁移。

实际实验中可定义：

\[ \Delta_{\text{transfer}} = SR_{\text{memory}}-SR_{\text{reset}} \]

其中 \(SR\) 是任务成功率。

- \(\Delta_{\text{transfer}}>0\)：观察到正迁移。
- \(\Delta_{\text{transfer}}<0\)：观察到负迁移。
- \(\Delta_{\text{transfer}}\approx0\)：没有观察到明显收益。

这是实验对照得到的效果差异，不代表单次运行能够估计真正的成功概率。需要在相同任务、相同模型和受控随机性下进行配对比较。

## 三、Part 1：复现 GTTA 测试时适应方法（30%）

### 3.1 原始论文研究了什么？

核心论文是 Grounded Test-Time Adaptation for LLM Agents。

- [论文全文](https://arxiv.org/abs/2511.04847?utm_source=chatgpt.com)
- [官方 GitHub](https://github.com/r2llab/GTTA?utm_source=chatgpt.com)
- [BFCLv3 复现代码](https://github.com/r2llab/GTTA/tree/main/BFCLv3?utm_source=chatgpt.com)

GTTA 将 Agent 不适应新环境的问题分成两种：

| 问题                         | 原因                             | 论文方法                  |
| ---------------------------- | -------------------------------- | ------------------------- |
| Syntactic Mismatch           | 模型不熟悉环境特有的格式或语法   | Syntactic Alignment（SA） |
| Semantic / Dynamics Mismatch | 模型不了解执行动作后环境如何变化 | Dynamics Grounding（DG）  |

论文采用参数化方法处理 SA，采用非参数方法处理 DG。

Project 9 只要求复现非参数的 Dynamics Grounding 部分。

论文中，GTTA 使用环境探索构建语言形式的世界模型，再将发现的规则添加到 Agent 上下文中。

![img](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arxiv.org

+1



### 3.2 Dynamics Grounding 的完整流程

GTTA 非参数环境适应流程的简化示意

具体包括：

1. 从 API 文档构造探索目标，例如测试参数错误、前置条件或特殊返回值。
2. Agent 执行探索目标，收集调用前状态、动作和调用后状态。
3. LLM 从轨迹中提取具有因果意义的行为规则。
4. 过滤重复、琐碎和过度依赖具体实例的规则。
5. 将保留的环境规则放入后续任务的 Prompt，使 Agent 能利用这些知识。

数学上可表示为：

\[ E=\operatorname{Extract}(\{\tau_i\}_{i=1}^{N}) \]

\[ E_{\text{clean}}=\operatorname{Filter}(E) \]

\[ a_t\sim\pi_\theta(a\mid h_t,E_{\text{clean}}) \]

其中 \(\tau_i\) 是探索轨迹，\(E_{\text{clean}}\) 是筛选后的环境规则。

原论文在 BFCLv3 上报告了以下结果：

| 模型                 | 无适应 | 非参数适应 | 绝对提升      |
| -------------------- | ------ | ---------- | ------------- |
| GPT-4.1              | 55.5%  | 64.0%      | +8.5 个百分点 |
| Qwen2.5-14B-Instruct | 18.5%  | 22.0%      | +3.5 个百分点 |

这是论文在其指定 BFCLv3 设置下的结果，并非你的项目实测结果，也不能直接外推到 4B 模型。

![img](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arxiv.org



### 3.3 具体应该复现哪些内容？

官方 BFCLv3 代码已经提供了以下入口：

| 功能         | 官方实现                                 |
| ------------ | ---------------------------------------- |
| 探索目标生成 | `notebooks/synthesize_exploration.ipynb` |
| 探索执行     | `USE_EXPLORATION_PROMPT`                 |
| 动态规则提取 | `notebooks/extract_dynamics.ipynb`       |
| 增强 Agent   | `USE_ENV_DYNAMICS_PROMPT`                |
| 规则文件路径 | `ENV_DYNAMICS_PATH`                      |
| 结果评估     | `bfcl evaluate`                          |

官方文档确认了这套执行流程。

![img](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)

GitHub



建议先完成三个最小实验：

- A：不使用环境规则的原始 Agent。
- B：使用 GTTA 提取的原始环境规则。
- C：使用 GTTA 过滤后的环境规则。

第三组是我建议加入的分析性消融，用于判断过滤本身是否有效。

需要注意两点：

第一，论文使用过 GPT-4.1、GPT-4o 和 o3 等模型承担探索或规则处理工作。你如果改为全部使用本地小模型，就属于缩小规模的复现，而不是对论文原配置的完全重复。

第二，GTTA 官方代码的 SA 分支需要修改 vLLM 内部代码；但 Project 9 的基础要求是非参数 DG。不要一开始就在现有 vLLM 环境中替换 `model_runner.py`。 这既不是完成主要任务所必需的，也可能带来版本兼容问题。

### 3.4 Part 1 的验收标准

建议至少拿到以下五项成果：

- 一个模型在固定 BFCL 子集上的完整运行结果。
- 开启和关闭 DG 的对比。
- 至少一份完整探索轨迹。
- 一组从轨迹中提取的规则及其原始证据。
- 规则导致 Agent 改变决策的实际案例。

最后一点十分重要：成功率变化可以证明方法相关，但若要说明规则如何发挥作用，需要进一步给出轨迹证据。

## 四、Part 2：分析测试时知识的结构（25%）

这一部分是 Project 9 的研究分析基础。

我建议将知识分类问题表述为：

给定一条从交互轨迹提取的经验 \(m_i\)，预测它的适用范围：

\[ s_i=f(m_i,\tau_i,e_i) \]

其中：

- \(m_i\)：提取出的知识。
- \(\tau_i\)：提供证据的轨迹。
- \(e_i\)：当前环境信息。
- \(s_i\)：知识的作用范围。

### 4.1 构建知识分类体系

课程要求至少区分环境级、任务级、混合或模糊知识。你可以进一步细化：

| 类型         | 示例                               | 是否应跨任务复用            |
| ------------ | ---------------------------------- | --------------------------- |
| API 语法约束 | 某函数的参数必须是整数             | 通常可以，但需检查 API 版本 |
| 环境动态规则 | 删除非空目录需要特定前置操作       | 同环境同版本下可以          |
| 任务目标信息 | 当前用户需要删除某个文件           | 不可以                      |
| 临时状态     | 某次操作已经创建了临时文件         | 通常不能直接迁移            |
| 混合知识     | 当前 API 对特定路径返回权限错误    | 取决于原因和适用范围        |
| 错误知识     | 一次偶然失败被总结成所有调用都失败 | 应删除或重新验证            |

建议再加入两个属性：

1. Knowledge Validity：这条经验是否有可靠交互证据支持？
2. Knowledge Scope：即使经验正确，它适用于哪些环境和任务？

这是两个独立维度。

一条正确的知识，在错误环境中使用，同样可能造成负迁移。

### 4.2 具体分析方法

建议从开发数据中抽取约 100 条规则作为初始标注集（这个数量是我的工程建议，并非课程硬性要求）。

每条规则记录：

- 来源任务和交互步骤
- 原始动作及环境反馈
- 提取出的规则
- 人工标注的知识类型
- 是否存在错误归纳
- 是否在其他任务上被检索
- 被检索后是否改变 Agent 行为
- 是否有明确的正迁移或负迁移证据

人工标注时最好由两名组员独立标注部分样本，讨论分歧，避免一个人对知识范围的判断成为未经检验的真值。

最终你应该回答三个问题：

1. GTTA 提取的规则中，有多少是真正能够复用的？
2. 哪些类型的知识最容易被过度泛化？
3. 负迁移究竟来自错误提取、错误分类，还是错误使用？

## 五、Part 3：建议实施的研究创新（35%）

我最推荐的方向是：

推荐方案

## Scope-Aware Grounded Memory（SAGM）

基于知识作用范围的环境记忆管理机制

核心思想：每条经验不仅保存知识内容，还保存其适用范围、来源证据和环境版本；Agent 在迁移知识时先判断适用性，再执行检索。

这是针对 Project 9 的建议性新方法名称，并非现有论文方法。

### 5.1 系统架构

\#chatgpt-mermaid-_r_1jg_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_1jg_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_1jg_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_1jg_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_1jg_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_1jg_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_1jg_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_1jg_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_1jg_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_1jg_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1jg_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1jg_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_1jg_ p{margin:0;}#chatgpt-mermaid-_r_1jg_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_1jg_ .label text,#chatgpt-mermaid-_r_1jg_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .node rect,#chatgpt-mermaid-_r_1jg_ .node circle,#chatgpt-mermaid-_r_1jg_ .node ellipse,#chatgpt-mermaid-_r_1jg_ .node polygon,#chatgpt-mermaid-_r_1jg_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .rough-node .label text,#chatgpt-mermaid-_r_1jg_ .node .label text,#chatgpt-mermaid-_r_1jg_ .image-shape .label,#chatgpt-mermaid-_r_1jg_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_1jg_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .rough-node .label,#chatgpt-mermaid-_r_1jg_ .node .label,#chatgpt-mermaid-_r_1jg_ .image-shape .label,#chatgpt-mermaid-_r_1jg_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_1jg_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_1jg_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1jg_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1jg_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-_r_1jg_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_1jg_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1jg_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1jg_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-_r_1jg_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_1jg_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_1jg_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_1jg_ .icon-shape,#chatgpt-mermaid-_r_1jg_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_1jg_ .icon-shape p,#chatgpt-mermaid-_r_1jg_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-_r_1jg_ .icon-shape .label rect,#chatgpt-mermaid-_r_1jg_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_1jg_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_1jg_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_1jg_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_1jg_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_1jg_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_1jg_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_1jg_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_1jg_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1jg_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_1jg_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_1jg_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_1jg_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_1jg_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_1jg_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_1jg_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .node rect,#chatgpt-mermaid-_r_1jg_ .node circle,#chatgpt-mermaid-_r_1jg_ .node ellipse,#chatgpt-mermaid-_r_1jg_ .node polygon,#chatgpt-mermaid-_r_1jg_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_1jg_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_1jg_ .node.mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_1jg_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_1jg_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_1jg_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}交互轨迹与环境反馈GTTA 规则提取知识分类与证据记录结构化 Memory Store作用范围与版本检查相关知识检索Agent 工具调用结果与矛盾证据更新

这里保留 GTTA 已经具备的规则提取能力，新增的工程模块只有三个：

- 结构化知识存储
- 作用范围检查
- 知识失效与更新机制

这样可以将技术贡献控制在课程项目可完成的范围内。

### 5.2 设计 Memory Schema

一条结构化环境知识可以定义为：

\[ m_i=(c_i,s_i,e_i,v_i,p_i,q_i,z_i) \]

| 字段    | 含义                       |
| ------- | -------------------------- |
| \(c_i\) | 知识内容                   |
| \(s_i\) | Knowledge Scope            |
| \(e_i\) | 环境标识                   |
| \(v_i\) | 已验证的环境版本           |
| \(p_i\) | 证据来源                   |
| \(q_i\) | 可信度或证据支持程度       |
| \(z_i\) | 有效、待验证、已失效等状态 |

例如：

```
{
  "memory_id": "rule_017",
  "content": "Deleting a non-empty directory requires a preceding cleanup step.",
  "scope": "environment",
  "environment_id": "filesystem",
  "verified_version": "v1",
  "source": {
    "task_id": "dev_021",
    "step_id": 4
  },
  "support_count": 2,
  "contradiction_count": 0,
  "status": "active"
}
```

以上为示意数据，不代表 BFCL 原始 API 的真实规则。

不建议直接让 LLM 生成一个介于 0 和 1 之间的分数，就将其解释为校准后的正确概率。

课程阶段完全可以采用更简单的策略：保留证据数量、矛盾证据数量和人工可检查的来源记录。

### 5.3 核心机制一：Knowledge Scope Classification

先设计一套确定性规则作为最简单的实现：

- 提及当前用户、临时文件名、任务目标或中间结果的知识，倾向于任务级。
- 描述 API 参数约束、错误条件或一般状态转移的知识，倾向于环境级。
- 同时含有一般规则和实例细节的知识，先标为 Mixed。
- 缺乏直接证据或互相矛盾的知识，标为 Uncertain。

然后可以增加 LLM 分类器作为消融对照。

这比直接用一个复杂的 Memory Agent 更容易解释，也方便研究究竟哪个环节带来了收益。

### 5.4 核心机制二：Scope-Gated Retrieval

普通记忆系统可能只基于语义相关性评分：

\[ R(q,m)=\operatorname{sim}(q,m) \]

SAGM 则增加适用范围检查：

\[ R'(q,m)=R(q,m)\cdot g(m,e_t,v_t,T_t) \]

其中：

\[ g(m,e_t,v_t,T_t)\in\{0,1\} \]

在最简单的实现中：

- 环境级规则：仅在匹配的环境及已验证版本中跨任务使用。
- 任务级规则：仅在来源任务内部复用。
- Mixed 规则：默认不跨任务迁移，除非能够拆分出独立且有证据的环境规则。
- 已失效规则：不参与检索。

最后按 \(R'\) 选取 Top-K 条记忆，并限制总 Token 数量。

这是一种先判断适用范围、再检索相关内容的设计。

### 5.5 核心机制三：Environment Change Detection

假设 Agent 在环境 \(e^{(1)}\) 中学会：

> 执行操作 A 后会触发状态 B。

后来环境更新为 \(e^{(2)}\)，状态转移变为：

\[ P_{e^{(1)}}(s'\mid s,a)\ne P_{e^{(2)}}(s'\mid s,a) \]

旧规则虽然曾经正确，但现在可能失效。

建议设计两种机制。

方案 A：显式版本检查（基础版）

比较当前工具定义、环境标识和配置版本。如果发生变化，将相关规则设为待验证状态。

方案 B：交互证据更新（可选增强）

如果新交互结果与已有知识矛盾：

1. 记录矛盾证据。
2. 将旧规则暂时停用。
3. 重新探索或验证。
4. 更新规则适用范围。

需要特别注意：API 的签名不变，并不意味着内部行为没有改变。因此，仅比较工具 Schema 无法检测全部环境变化。

### 5.6 最小可行算法

```
def run_task(agent, task, environment, memory_store):    """    Execute one task with scope-aware memory.    Key invariants:    1. Only previously available experience is reusable.    2. Task-specific knowledge never leaks into unrelated tasks.    3. Environment knowledge is checked against its validity scope.    4. The task result is evaluated before newly generated memories       become available to later tasks.    """    # Retrieve relevant knowledge from permitted scopes.    memories = memory_store.retrieve(        query=task.instruction,        environment_id=environment.id,        environment_version=environment.version,        task_id=task.id,        max_memories=5,    )    # Run the frozen LLM agent using the retrieved knowledge.    result = agent.execute(        task=task,        environment=environment,        memory=memories,    )    # Extract new knowledge only from observable interactions.    # Evaluation labels and future-task information are excluded.    candidates = extract_rules(result.trajectory)    # Estimate scope, attach evidence, and check contradictions.    records = classify_and_validate(        candidates,
```

这里 `retrieve`、`extract_rules` 和 `classify_and_validate` 是需要实现的接口，并非 GTTA 仓库中现成可直接调用的函数。

为了让方法具有明确的研究价值，我建议再增加两个消融：

- 移除 Scope Gate，观察是否出现更多负迁移。
- 移除环境版本检查，观察环境变化后错误记忆是否持续影响任务。

这会比同时增加多种复杂记忆模块更有说服力。

## 六、实验设计：如何验证知识迁移机制？

这一部分决定项目的研究质量。

我的建议是：不要只比较使用 Memory 前后的成功率，而要把知识的来源、作用范围、迁移方向和环境变化全部纳入实验。

### 6.1 四组核心 Baseline

| 条件 | 方法                | 跨任务知识复用                       | 目的         |
| ---- | ------------------- | ------------------------------------ | ------------ |
| B0   | No Memory / Reset   | 不复用                               | 测量原始能力 |
| B1   | Original GTTA       | 复用筛选后的环境规则                 | 验证现有方法 |
| B2   | Unrestricted Memory | 累积并检索历史经验，不区分作用范围   | 测量知识污染 |
| B3   | SAGM（你的方法）    | 依据知识范围、版本和证据决定是否复用 | 验证改进机制 |

其中 B2 非常关键。

假设结果为：

\[ SR(B_0)<SR(B_2)<SR(B_3) \]

可以初步说明保留经验有帮助，而且有选择的知识迁移可能优于无差别迁移。

但是另一种情况同样有价值：

\[ SR(B_2)<SR(B_0) \]

这意味着积累历史经验反而损害了 Agent 的表现。

如果 B3 能够恢复性能，即使没有超过 B0，也证明 Scope-Aware Memory 在降低负迁移方面具有潜在价值。

这些表达都是待验证假设，不是预期实验结果。

### 6.2 三类任务流

建议以 BFCLv3 的 `multi_turn` 设置为基础。BFCL 包含状态相关、多步工具调用评价，适合分析 Agent 在交互过程中对环境动态的理解。

![img](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)

proceedings.mlr.press

+1



S1：同一环境内的连续任务

使用相同 API、相同环境版本，但不断更换用户任务。研究环境规则是否产生正迁移。

S2：环境版本变化

前半段使用环境 v1，后半段切换到 v2，并改变一项明确的 API 行为。研究旧知识失效后的负迁移和恢复。

S3：跨环境迁移

从一个 API Domain 切换到另一 Domain，研究是否发生不恰当的跨领域知识复用。

S2 的设计需要谨慎：如果 BFCL 原始环境没有提供可控版本切换，应在独立的环境副本或测试模拟器中实现变化，并明确将其标记为自定义分布偏移实验。不能直接把修改过环境的数据声称为官方 BFCL 成绩。

### 6.3 推荐数据规模

在低于 50 GPU-hours 的约束下，初期可以采用以下规划：

| 用途         | 建议规模                  |
| ------------ | ------------------------- |
| API Domain   | 2 个                      |
| 开发集       | 每个 Domain 约 20 个任务  |
| 保留测试集   | 每个 Domain 约 40 个任务  |
| 核心实验条件 | B0–B3，共 4 组            |
| 环境切换实验 | 一个预定义的 v1 → v2 切换 |
| 额外消融     | 选择 1–2 组               |

这些是实验规模的起点，不是课程规定的数量。实际应先运行小规模 Pilot 测速，并确认可用任务数量及环境兼容性。

还应采用两阶段比较：

1. 固定轨迹实验：各方法使用相同的预先收集的探索轨迹，只改变知识选择机制，以隔离 Memory 设计的影响。
2. 真实在线任务流实验：每种方法运行自己的 Agent 轨迹，独立更新记忆，以检验端到端效果。

第一种实验控制更严格；第二种更接近实际部署。两者的结论不能直接等同。

### 6.4 评价指标

### 核心指标

任务成功率

## Success Rate

\(SR=\frac{\sum_i y_i}{N}\)

迁移增益

## Transfer Gain

\(\Delta SR=SR_m-SR_0\)

负迁移率

## NTR

\(\frac{\sum_i \mathbf{1}[y_i^0=1,y_i^m=0]}{N}\)

正迁移率

## PTR

\(\frac{\sum_i \mathbf{1}[y_i^0=0,y_i^m=1]}{N}\)

其中 \(y_i^0\) 为 Reset Baseline 的任务结果，\(y_i^m\) 为记忆方法的任务结果，均取 0 或 1。

此外还应报告：

- Tool-call Correctness：正确选择函数、参数和动作序列的比例。
- Memory Retrieval Precision：实际检索出的知识是否适用于当前任务。
- Stale Memory Reuse Rate：过期知识被再次采用的频率。
- Adaptation Cost：探索、提取、分类、检索额外消耗的 Token、推理时间和 GPU-hours。
- Memory Size：规则数量以及上下文 Token 开销。

评价时需要区分“检索了错误记忆”与“模型检索了正确记忆但没有正确执行”。

统计分析方面，可以使用任务级配对比较及 Bootstrap 置信区间。对于连续任务流，要注意同一流内任务并非独立样本；有条件时应使用多个预先固定的任务顺序，或按任务流分组进行稳健性分析。

### 6.5 两个必须避免的实验陷阱

测试数据泄漏

不允许将未来测试任务、标准答案、官方评分或测试集错误分析结果提前写入 Memory。最终测试集只能用于最终评价，不能反复用来改 Prompt。

实验条件不公平

四组应尽量保持相同模型、任务顺序、推理参数、探索预算和记忆上下文预算。否则，性能差异可能来自额外推理资源，而不是知识迁移机制。

另外，BFCL 官方文档说明，某些整体汇总指标可能将未评价的类别计为零。因此，只测选定子集时，应以对应类别的实际成绩为准，而不是直接报告默认的全 Benchmark Overall Accuracy。

![img](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)

GitHub



## 七、工程落地建议

### 7.1 推荐技术栈

结合你目前的环境，我建议：

| 组件         | 建议                                 | 原因                       |
| ------------ | ------------------------------------ | -------------------------- |
| LLM          | 已部署的 4B 模型或一个稳定的 7B 模型 | 便于控制推理成本           |
| 推理服务     | vLLM                                 | 已经具备部署经验           |
| Benchmark    | GTTA 的 BFCLv3 代码                  | 与论文复现直接对应         |
| Memory Store | JSONL / SQLite                       | 便于审计和实验重放         |
| 语义检索     | BM25 或轻量 Embedding                | 初期不需要复杂向量数据库   |
| 实验记录     | JSONL + pandas                       | 保存完整任务流和指标       |
| 统计分析     | SciPy / Bootstrap                    | 支持配对实验与不确定性分析 |

硬件方面，你现有的 RTX 3090 24 GB 可以作为小模型 Pilot 的候选设备，A800 可以留给大规模评估。是否能够在规定 GPU-hours 内完成，必须根据实际任务长度和吞吐测量。

我建议优先选择一个工具调用已经验证可用的模型。若你的 Qwen3.5-4B 已经能稳定完成 BFCL 的函数调用，它与 FYP 更容易共享成果；否则可以先用 GTTA 原始实验中所采用模型家族的较小版本完成复现，再讨论模型替换。

### 7.2 代码目录设计

```
project9/
├── baseline/
│   └── gtta/                # GTTA 复现与适配
├── memory/
│   ├── extractor.py         # 经验提取
│   ├── classifier.py        # 知识作用范围分类
│   ├── store.py             # 结构化记忆存储
│   ├── retriever.py         # 检索与 Scope Gate
│   └── validator.py         # 版本检查与证据更新
├── experiments/
│   ├── streams/             # 固定任务顺序及环境切换
│   ├── run_baselines.py     # B0/B1/B2/B3
│   └── ablation.py          # 消融实验
├── evaluation/
│   ├── metrics.py
│   ├── transfer_analysis.py
│   └── plot_results.py
├── configs/
├── trajectories/
└── reports/
```

这是一份建议的项目架构，不代表官方仓库现有目录。

实际操作时，优先 Fork GTTA 的 BFCLv3 实现，并将自己的 Memory 模块作为独立扩展接入。这样能减少不必要的 Benchmark 重构。

官方代码中，Dynamics Grounding 的运行流程已经明确列出探索、提取、加载环境规则和评价等步骤。

![img](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)

GitHub



### 7.3 计算预算分配

以下数字是建议预留额度，而不是预测运行时长。

## 48 GPU-hours

低于 50 小时上限

基线复现与环境调试

8 h

知识提取与分类

7 h

主要迁移实验

18 h

环境变化与消融

9 h

复核与预留

6 h

在真正开始主要实验前，先以 5–10 个任务开展 Pilot，测量每个条件的推理时间、Token 数量和峰值显存占用，再重新分配预算。

GPU-hours 与自然时间不同。例如，4 张 GPU 同时工作 2 小时，通常应计为 8 GPU-hours。

## 八、项目时间安排与团队分工

课程大纲列出的关键日期为：10 月 15 日 Proposal 和组队注册、11 月 5 日 Milestone、12 月 3 日 Poster、12 月 14 日最终代码与报告。10 月 15 日节点已过，如尚未提交，应尽快向课程团队核实补交安排。

### 8.1 推荐时间表

10/18–10/25

当前

复现阶段

搭建 GTTA/BFCLv3；验证模型与工具调用；获得 No Memory 和 GTTA 基线

10/26–11/05

知识分析与 Milestone

完成轨迹抽取、知识分类、错误案例分析，提交 Milestone

11/06–11/16

实现 SAGM

完成结构化记忆、作用范围检查、版本失效机制

11/17–11/26

主实验与消融

固定任务流，运行四组对照，研究负迁移和环境变化

11/27–12/03

Poster 阶段

整理主要结论、迁移图表和失败案例，进行展示

12/04–12/14

最终交付

复核实验、清理代码、撰写约 6 页报告并准备代码面试

### 8.2 三人团队分工

| 成员                          | 主要职责                                      | 对应贡献            |
| ----------------------------- | --------------------------------------------- | ------------------- |
| A：Benchmark / Infrastructure | GTTA 复现、BFCLv3、vLLM、日志记录、任务流执行 | Part 1，部分 Part 3 |
| B：Memory / Method            | 知识分类、结构化 Memory、Scope Gate、失效检测 | Part 2、Part 3      |
| C：Evaluation / Analysis      | 对照实验、指标、迁移分析、可视化、报告整合    | Part 2–4            |

但不能让三个人完全独立开展工作。

最重要的协作接口是统一的 Trajectory Schema。第一周就要约定：

- Task ID 和 Environment ID
- 环境版本
- 工具调用和返回值
- 时间顺序
- 完整上下文
- 使用的 Memory IDs
- Token 与推理成本
- 最终评价结果

这样 Part 2 和 Part 3 才能直接复用 Part 1 生成的轨迹。

## 九、研究价值及与你的 FYP 的关系

Project 9 和你的 FYP 存在一个有意思的共同点：两者都涉及从 Agent 交互轨迹中选择有价值的信息。

但它们使用信息的方式不同。

| 维度         | Project 9                        | 你的 FYP                    |
| ------------ | -------------------------------- | --------------------------- |
| 主要研究对象 | 测试时积累的知识                 | 多 Agent 交互轨迹           |
| 核心操作     | 知识提取、筛选、迁移             | 轨迹选择与蒸馏              |
| 学习信号     | 环境交互证据                     | 不同 Agent 的运行结果和轨迹 |
| 模型参数更新 | 核心方案不需要                   | OPD 需要                    |
| 优化目标     | 后续任务成功率、负迁移、适应成本 | 小模型 Agent 能力           |
| 主要风险     | 记忆污染、错误迁移               | 低质量轨迹监督、知识冲突    |

潜在的研究延伸是：

如果能够识别哪些经验具有跨任务迁移价值，是否也能优先选择含有这类经验的轨迹用于蒸馏？

这可以形成一个从 Memory Selection 到 Trajectory Selection 的研究思路。

不过我建议把它留作后续扩展，不要加入 Project 9 的初始必做范围。

### 与相关工作的差异

- GTTA：研究 Agent 如何获取环境动态，并将其用于当前环境的决策增强。

  ![img](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

  arxiv.org

  

- Evo-Memory：提供持续任务流和自演化记忆框架，强调搜索、整合与更新记忆；它适合作为可选对照与设计参考。

  ![img](https://www.google.com/s2/favicons?domain=https://github.com&sz=32)

  zhaosnw/evo_mem · GitHub

  

- MemoPilot：通过强化学习训练 Memory 更新过程，而 Project 9 可以先保持模型冻结、使用轻量规则完成实验。

  ![img](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32)

  proceedings.mlr.press

  

## 十、我的综合判断

### Project 9 可行性评估

与个人研究方向契合度

5/5

复用现有基础设施的程度

4/5

实验可解释性

5/5

课程时间内落地可行性

4/5

潜在研究创新空间

4/5

基于你的研究背景与现有设备作出的主观判断，并非课程官方评分。

我认为这个项目值得优先考虑。但真正的技术难点不在于使用 JSON 或向量数据库保存记忆，而在于建立以下因果链：

\[ \text{交互证据} \rightarrow \text{知识提取} \rightarrow \text{作用范围} \rightarrow \text{迁移决策} \rightarrow \text{Agent 表现} \]

最终要回答三个可检验的研究问题：

1. 环境级知识是否比任务级经验表现出更高的跨任务迁移收益？
2. 显式的知识范围筛选能否减少负迁移，而不显著牺牲正迁移收益？
3. 环境发生变化时，规则失效和重新验证是否比持续复用旧知识更可靠？

我最推荐的最小研究贡献是：GTTA + Scope-Aware Memory + Environment Change Evaluation。

它能够在不引入模型训练或大型新框架的前提下，完整覆盖 Project 9 的复现、知识分析、方法设计和跨任务迁移实验要求。

研究报告可以直接采用这个标题：

When Should LLM Agents Reuse Experience? Scope-Aware Memory for Test-Time Adaptation

这个题目把项目的真正贡献放在“何时迁移、何时停止迁移”上，比简单提出另一个长期记忆系统更加聚焦。