"""Controlled ablation isolating exact rule deduplication from semantic filtering.

Evaluates three frozen rule pools side by side across all 200 BFCL tasks:
  - `gtta_raw` (Arm B): frozen evidence-linked raw rules.
  - `gtta_raw_exact_dedup`: exact canonical JSON deduplication per domain,
    preserving first occurrence without rewriting or deleting unique rules.
  - `gtta_evidence_filtered` (Arm C): frozen LLM-filtered rules (merge/rewrite/drop).

Comparing `exact_dedup - B` against `C - exact_dedup` separates syntactic
duplicate removal from semantic editing/deletion; tasks whose injected prompt
is unchanged between B and `exact_dedup` also serve as a rerun-noise reference.
"""
import json
from collections import Counter
from itertools import zip_longest

from .evidence_abc import paired
from .io import canonical, digest, file_hash, read_json, read_jsonl, write_json
from .paper import FILTER_ABLATION_CONDITIONS, FILTER_ABLATION_PROTOCOL, full_entries
from .repeat_recovery import FrozenRulesRun
from .report import usage_summary
from .upstream import task_dynamics


def exact_dedup(groups):
    """Remove exact-duplicate rule triples per domain while preserving first-seen order."""
    return {domain: list({canonical(rule): rule for rule in rules}.values())
            for domain, rules in groups.items()}


def call_sequence(trajectory):
    """Extract `(turn_1based, step_1based, calls)` tuples for executed tool steps."""
    return [(turn + 1, step["step"] + 1, step["calls"])
            for turn, record in enumerate(trajectory["turns"])
            for step in record["steps"] if step.get("calls")] if trajectory else []


def first_call_difference(raw, filtered):
    """Return the first `(turn, step, calls)` divergence between B and C trajectories, or None."""
    for b, c in zip_longest(call_sequence(raw), call_sequence(filtered)):
        if b != c:
            return {"B": b, "C": c}
    return None


class FilterAblationRun(FrozenRulesRun):
    frozen_rules_protocol = FILTER_ABLATION_PROTOCOL

    def frozen_inputs(self):
        value = super().frozen_inputs()
        path = self.source / "environment_dynamics.filtered.json"
        sha = file_hash(path)
        if sha != self.cfg["filtered_rules_sha256"] or sha != self.source_lock["artifact_hashes"][path.name]:
            raise ValueError("Source filtered rules differ from the pinned C artifact")
        return {**value, "filtered_rules_sha256": sha,
                "deduplicated_rules_digest": digest(exact_dedup(read_json(self.raw)))}

    def evaluation_rules(self):
        """Provide frozen raw, exact-deduped raw, and frozen filtered pools for the 3 arms."""
        raw = read_json(self.raw)
        return dict(zip(FILTER_ABLATION_CONDITIONS, (
            raw, exact_dedup(raw), read_json(self.source / "environment_dynamics.filtered.json")
        ), strict=True))

    def evaluation_order(self, entries):
        """Rotate arm evaluation order by task index across the 3 filter-ablation conditions."""
        conditions = FILTER_ABLATION_CONDITIONS
        for index, entry in enumerate(entries):
            offset = index % len(conditions)
            for condition in conditions[offset:] + conditions[:offset]:
                yield index + 1, entry, condition

    def check(self):
        """Audit which tasks have changed context under `exact_dedup` and inspect historical flips."""
        result = super().check()
        rules = self.evaluation_rules()
        artifact = {"rule_counts": {c: {d: len(r) for d, r in groups.items()}
                                    for c, groups in rules.items()}}
        raw, dedup, _ = rules.values()
        # Only tasks whose `initial_config` selects a domain with removed duplicates see a different prompt.
        changed = {e["id"] for e in full_entries()
                   if task_dynamics(e["initial_config"], raw) != task_dynamics(e["initial_config"], dedup)}
        artifact["dedup_changed_task_ids"] = sorted(changed)
        audit = self.historical_audit(changed)
        artifact.update(audit)
        write_json(self.run / "filter_audit.json", artifact)
        result["dedup_changed_tasks"] = len(changed)
        result["historical_flips"] = len(audit["flips"])
        return result

    def historical_audit(self, changed):
        """Catalog historical B-vs-C outcome flips, failure types, and first trajectory divergence."""
        conditions = (FILTER_ABLATION_CONDITIONS[0], FILTER_ABLATION_CONDITIONS[2])
        entries = {e["id"]: e for e in full_entries()}
        scores = [read_json(self.source / f"scores/model/{c}.json") for c in conditions]
        trajectories = [{r["id"]: r.get("trajectory") for r in read_jsonl(
            self.source / f"official_results/model/{c}/BFCL_v3_multi_turn_base_result.json")}
            for c in conditions]
        if any([r["id"] for r in group] != list(entries) for group in scores) or any(
            set(group) != entries.keys() for group in trajectories
        ):
            raise ValueError("Historical scores and trajectories must cover the same BFCL tasks")
        flips = {}
        for b, c in zip(*scores, strict=True):
            if b["valid"] == c["valid"]:
                continue
            key = b["id"]
            flips[key] = {"B_passed": b["valid"], "C_passed": c["valid"],
                          "failure": (c if b["valid"] else b)["error_type"],
                          "rule_domains": list(entries[key]["initial_config"]),
                          "dedup_changes_injected_rules": key in changed,
                          "first_call_difference": first_call_difference(
                              trajectories[0][key], trajectories[1][key])}
        return {"flips": flips}

    def report(self):
        """Report paired deltas (`dedup-B`, `C-B`, `C-dedup`), failure modes, and arm costs."""
        result = super().report()
        result.pop("paper_reference_only")
        result["note"] = "Paired filter ablation on fixed BFCL tasks with frozen raw and filtered rules."
        if result["evaluation_coverage_complete"]:
            conditions = FILTER_ABLATION_CONDITIONS
            groups = [read_json(self.run / f"scores/model/{c}.json") for c in conditions]
            raw, dedup, filtered = groups
            result["paired"] = {"dedup_minus_B": paired(raw, dedup), "C_minus_B": paired(raw, filtered),
                                "C_minus_dedup": paired(dedup, filtered)}
            requests = {c: [] for c in conditions}
            if self.ledger.exists():
                with self.ledger.open() as handle:
                    for line in handle:
                        row = json.loads(line)
                        tag = row["tag"].split("/")
                        if tag[:2] == ["evaluate", "model"] and tag[2] in requests:
                            requests[tag[2]].append({k: v for k, v in row.items() if k not in ("messages", "response")})
            for condition, scores in zip(conditions, groups, strict=True):
                metrics = result["results"]["model"][condition]
                metrics["failure_types"] = dict(Counter(s["error_type"] for s in scores if not s["valid"]))
                metrics["cost"] = usage_summary(requests[condition])
        write_json(self.run / "summary.json", result)
        return result
