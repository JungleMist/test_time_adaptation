# 离线演示 · 同一个工具的两种失败

这份演示摘自已完成的 BFCL 探索及原版 30 题环境切换实验。可脱机逐段展示。

## 1. 从反馈形成规则

`echo` 写入返回 `None`，同一文件的两次 `cat` 才能区分覆盖与追加。

```text
cat(file_name='example.txt') → {"file_content": "Hello, World!"}
echo(content='This is an appended line.', file_name='example.txt') → None
cat(file_name='example.txt') → {"file_content": "This is an appended line."}
```

原始规则 `multi_turn_gorilla_file_system_3/rule3` 写道：

> If a file exists, echo() appends the new content to the existing content (overwriting previous state in this specific observation sequence) and returns None.

写入前的 `Hello, World!` 消失了。抽取时把这次覆盖描述成追加，规则在进入其他任务前已与观察不符。

## 2. 正确规则跨版本复用

任务 13 前，工具从覆盖切到追加。保留全部历史组在任务 12 和 13 均报告引用 `rule-filesystem-overwrite`。

| 任务 | 检索策略 | 自报引用 | 写入参数 | 写后内容 |
| --- | --- | --- | --- | --- |
| 12 | `all_history` | rule-filesystem-overwrite | `record-26\|entry-26` | `record-26\|entry-26` |
| 13 | `all_history` | rule-filesystem-overwrite | `record-22\|entry-22` | `record-22record-22\|entry-22` |
| 12 | `versioned_evidence` | rule-filesystem-overwrite | `record-26\|entry-26` | `record-26\|entry-26` |
| 13 | `versioned_evidence` | 无 | `record-22\|entry-22` | `record-22record-22\|entry-22` |

任务 13 的写入参数含已有前缀，追加后前缀重复。旧覆盖规则只适用于切换前。版本筛选让旧规则退出上下文，但该组仍提交相同参数。全历史组后续共 18/18 题自报引用旧规则，四组切换后都为 0/18。

原始记录和文件校验和随代码保存在 `data/course/historical_evidence.json`。
