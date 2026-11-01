"""Summaries of saved empirical results; never invent missing measurements."""
import csv
from statistics import mean

from .io import read_json, read_jsonl, write_json
from .pipeline import CONDITIONS


def usage_summary(requests):
    good = [r for r in requests if r["status"] == "ok"]
    usage = [r.get("usage") for r in good]
    return {"requests": len(requests), "successful_requests": len(good),
            "failed_requests": len(requests) - len(good),
            "prompt_tokens": sum(u["prompt_tokens"] for u in usage) if usage and all(u and "prompt_tokens" in u for u in usage) else None,
            "completion_tokens": sum(u["completion_tokens"] for u in usage) if usage and all(u and "completion_tokens" in u for u in usage) else None,
            "latency_seconds": sum(r["latency_seconds"] for r in requests),
            "actual_models": sorted({r["actual_model"] for r in good if r.get("actual_model")}),
            "dollar_cost": None, "gpu_hours": None}


def summarize(run_dir, split="dev"):
    rows = read_json(run_dir / f"evaluation/{split}/results.json")
    requests = read_jsonl(run_dir / "requests.jsonl") if (run_dir / "requests.jsonl").exists() else []
    by_condition = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    reference_ids = {r["id"] for r in by_condition["no_adaptation"]}
    if not reference_ids or any(len(r) != len(reference_ids) or {x["id"] for x in r} != reference_ids for r in by_condition.values()):
        raise ValueError("Cannot compare incomplete or unpaired condition results")
    summary = {"split": split, "task_count": len(reference_ids), "conditions": {},
               "cost": usage_summary(requests),
               "metric_notes": {
                   "task_success_rate": "Official BFCLv3 state + response checker, additionally requiring no step-limit truncation",
                   "cumulative_turn_accuracy": "Official checker passes on every prefix of the conversation; earlier failures propagate",
                   "tool_execution_success_rate": "1 - observable error responses / executed calls; not semantic tool-call accuracy",
                   "transfer_delta": "Paired SR(condition) - SR(no_adaptation) on identical tasks; deployment-time rule transfer only",
                   "dollar_cost": "null: not inferred from unverified endpoint pricing",
                   "gpu_hours": "null: provider compute unavailable; local Python environment execution uses no GPU"}}
    baseline = {r["id"]: r for r in by_condition["no_adaptation"]}
    for condition, group in by_condition.items():
        calls = sum(r["trajectory"]["tool_calls"] for r in group)
        errors = sum(r["trajectory"]["tool_errors"] for r in group)
        turns = [v for r in group for v in r["cumulative_turn_checks"]]
        costs = usage_summary([r for r in requests if r["tag"].startswith(f"evaluate/{split}/{condition}/")])
        sr = mean(r["success"] for r in group)
        summary["conditions"][condition] = {
            "tasks": len(group), "successes": sum(r["success"] for r in group),
            "task_success_rate": sr, "cumulative_turn_accuracy": mean(turns),
            "tool_calls": calls, "tool_errors": errors,
            "tool_execution_success_rate": 1 - errors / calls if calls else None,
            "decode_errors": sum(r["trajectory"]["decode_errors"] for r in group),
            "step_limit_hits": sum(r["trajectory"]["step_limit_hits"] for r in group),
            "episode_latency_seconds": sum(r["trajectory"]["latency_seconds"] for r in group),
            "transfer_delta": sr - mean(r["success"] for r in baseline.values()),
            "positive_transfer_tasks": [r["id"] for r in group if r["success"] and not baseline[r["id"]]["success"]],
            "negative_transfer_tasks": [r["id"] for r in group if not r["success"] and baseline[r["id"]]["success"]],
            "cost": costs,
            "per_domain_sr": {cls: mean(r["success"] for r in group if cls in r["classes"])
                              for cls in sorted({c for r in group for c in r["classes"]})}}
    adaptation_requests = [r for r in requests if not r["tag"].startswith(("evaluate/", "doctor"))]
    summary["adaptation_cost"] = usage_summary(adaptation_requests)
    raw = read_json(run_dir / "environment_dynamics.raw.json")
    filtered = read_json(run_dir / "environment_dynamics.filtered.json")
    summary["rule_counts"] = {cls: {"raw": len(raw[cls]), "filtered": len(filtered[cls])} for cls in raw}
    evidence = read_json(run_dir / "rules.raw.evidence.json")
    summary["unmatched_extracted_actions"] = [r["rule_id"] for r in evidence if not r["action_observed"]]
    write_json(run_dir / f"summary.{split}.json", summary)
    with (run_dir / f"metrics.{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "tasks", "successes", "task_success_rate", "cumulative_turn_accuracy", "tool_calls", "tool_errors", "transfer_delta"])
        writer.writeheader()
        writer.writerows({"condition": c, **{k: values[k] for k in writer.fieldnames if k != "condition"}}
                         for c, values in summary["conditions"].items())
    lines = [f"# GTTA BFCLv3 baseline — {split}", "",
             "以下统计来自保存的模型交互与官方 BFCL 评分；这是缩小规模的 DG 复现，不能直接对比论文分数。", "",
             "| 条件 | 任务数 | 成功数 | 任务成功率 | 相对无适应差值 | 工具调用数 | 工具错误数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for c, v in summary["conditions"].items():
        lines.append(f"| {c} | {v['tasks']} | {v['successes']} | {v['task_success_rate']:.1%} | {v['transfer_delta']:+.1%} | {v['tool_calls']} | {v['tool_errors']} |")
    lines += ["", "工具执行成功率只统计可观察的错误返回，不代表调用在语义上正确。任务是否完成由官方状态与响应检查器决定。",
              "样本量较小，温度为零的单次配对结果不构成显著性或稳定性结论。", "",
              "## 规则与成本", "", f"规则数量：`{summary['rule_counts']}`。",
              f"总请求成本记录：`{summary['cost']}`。", "计费金额与服务端 GPU 时间不可得，均保留 null。", "",
              "## 代表性决策差异", "",
              "下面只展示同一任务的首次可观察决策差异及注入的规则；它们支持行为关联，不足以证明某条规则的因果作用。"]
    for condition in ("gtta_raw", "gtta_filtered"):
        candidates = sorted(by_condition[condition], key=lambda r: r["success"] == baseline[r["id"]]["success"])
        for r in candidates[:2]:
            base = baseline[r["id"]]
            left = [(t, s.get("calls", [])) for t, turn in enumerate(base["trajectory"]["turns"]) for s in turn["steps"]]
            right = [(t, s.get("calls", [])) for t, turn in enumerate(r["trajectory"]["turns"]) for s in turn["steps"]]
            first = next((i for i in range(max(len(left), len(right)))
                          if (left[i] if i < len(left) else None) != (right[i] if i < len(right) else None)), None)
            lines += ["", f"### {r['id']} / {condition}", "",
                      f"无适应成功：{base['success']}；适应成功：{r['success']}。",
                      f"首次差异位置（摊平后的步骤，从零计数）：{first}。",
                      f"轨迹：`evaluation/{split}/{condition}/{r['id']}.json`；规则随轨迹完整保存。"]
            if first is not None:
                lines += [f"无适应调用：`{left[first] if first < len(left) else None}`。",
                          f"适应调用：`{right[first] if first < len(right) else None}`。"]
    lines += ["", "## 验证边界", "",
              "模型使用开发阶段生成并冻结的规则；每个任务重置模拟环境与对话。未在任务间继续更新规则，未实现 SAGM，未运行跨环境变更实验。",
              "提取规则的动作匹配和过滤规则的 source_rule_ids 只保证来源可追溯，不保证模型归纳的语义一定正确。", ""]
    (run_dir / f"report.{split}.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
