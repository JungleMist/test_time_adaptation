"""Paired ablation of an in-turn loop-recovery hint using frozen Pool B rules.

Compares `gtta_raw` (control) against `gtta_raw_recovery`, which appends
`RECOVERY_HINT` once per turn whenever `repeated_step` detects three
consecutive steps with identical calls and identical responses. Both arms share
identical frozen rules, policy settings, and decoding so any accuracy/token
difference isolates the in-turn loop-breaking control.
"""
import json
from collections import Counter

from .agent import RECOVERY_HINT, repeated_step
from .evidence_abc import paired
from .io import ROOT, digest, file_hash, read_json, read_jsonl, write_json
from .paper import ABC_PROTOCOL, RECOVERY_CONDITIONS, RECOVERY_PROTOCOL, PaperRun
from .report import usage_summary


class FrozenRulesRun(PaperRun):

    def __init__(self, config_path, run_dir, verify_fingerprints=True):
        super().__init__(config_path, run_dir, verify_fingerprints=True)
        self.source = ROOT / self.cfg["source_run"]
        self.raw = self.source / "environment_dynamics.raw.json"
        self.source_lock = read_json(self.source / "evaluation.freeze.json")
        identity = read_json(self.source / "manifest.json")["identity"]
        cfg = identity["config"]
        if (digest(identity) != self.source_lock["identity"] or cfg["protocol"] != ABC_PROTOCOL
                or self.coverage["evaluation_ids"] != self.source_lock["evaluation_ids"]
                or any(cfg[key] != self.cfg[key] for key in ("policies", "policy_temperature", "llm", "decoding"))):
            raise ValueError("Source run must match the frozen ABC policy, decoding and tasks")
        self.frozen_inputs()

    def frozen_inputs(self):
        sha = file_hash(self.raw)
        if sha != self.cfg["raw_rules_sha256"] or sha != self.source_lock["artifact_hashes"][self.raw.name]:
            raise ValueError("Source raw rules differ from the pinned B artifact")
        return {"identity": self.identity, "source_identity": self.source_lock["identity"],
                "raw_rules_sha256": sha, "evaluation_ids": self.coverage["evaluation_ids"]}

    def freeze(self):
        lock = self.frozen_inputs()
        path = self.run / "evaluation.freeze.json"
        if path.exists() and read_json(path) != lock:
            raise ValueError("Frozen rule inputs changed")
        write_json(path, lock)
        return lock

class RecoveryRun(FrozenRulesRun):
    """Evaluate `gtta_raw` vs `gtta_raw_recovery` in alternating per-task order."""
    frozen_rules_protocol = RECOVERY_PROTOCOL

    def frozen_inputs(self):
        return {**super().frozen_inputs(), "recovery_hint": RECOVERY_HINT}

    def evaluation_rules(self):
        """Inject the exact same frozen Pool B rules into both paired arms."""
        return dict.fromkeys(RECOVERY_CONDITIONS, read_json(self.raw))

    def evaluation_order(self, entries):
        """Alternate arm order (`AB` / `BA`) across tasks to balance order effects."""
        for index, entry in enumerate(entries):
            order = RECOVERY_CONDITIONS if index % 2 == 0 else reversed(RECOVERY_CONDITIONS)
            for condition in order:
                yield index + 1, entry, condition

    def check(self):
        """Scan historical Pool B trajectories offline to catalog 3-step loop triggers."""
        result = super().check()
        trajectory_file = "BFCL_v3_multi_turn_base_result.json"
        rows = read_jsonl(self.source / "official_results/model/gtta_raw" / trajectory_file)
        scores = read_json(self.source / "scores/model/gtta_raw.json")
        for data in (rows, scores):
            if [row["id"] for row in data] != self.coverage["evaluation_ids"]:
                raise ValueError("Historical B IDs do not match the evaluation set")
        matches = {}
        for row, score in zip(rows, scores, strict=True):
            hits = []
            for turn_index, turn in enumerate(row["trajectory"]["turns"]):
                steps = turn["steps"]
                # Mirror live trigger eligibility: requires 3 steps and >=1 step left (`min(20, ...)`).
                for i in range(2, min(20, len(steps))):
                    if repeated_step(steps[i-2:i+1]):
                        hits.append({"turn": turn_index, "after_step": i+1})
                        break
            if hits:
                matches[row["id"]] = {"outcome": score.get("error_type") or "passed", "hits": hits}
        write_json(self.run / "historical_triggers.json", matches)
        result["historical_trigger_outcomes"] = dict(Counter(v["outcome"] for v in matches.values()))
        write_json(self.run / "preflight.json", result)
        return result

    def report(self):
        """Report paired accuracy delta, `step_limit` shifts, arm costs, and live hint triggers."""
        result = super().report()
        result.pop("paper_reference_only")
        result["note"] = "Paired repeat-recovery experiment on fixed BFCL tasks using frozen raw rules."
        if result["evaluation_coverage_complete"]:
            groups = [read_json(self.run / f"scores/model/{c}.json") for c in RECOVERY_CONDITIONS]
            result["paired"] = paired(*groups)
            requests = {c: [] for c in RECOVERY_CONDITIONS}
            if self.ledger.exists():
                with self.ledger.open() as f:
                    for line in f:
                        r = json.loads(line)
                        tag = r["tag"].split("/")
                        if tag[:2] == ["evaluate", "model"] and tag[2] in requests:
                            requests[tag[2]].append({k: v for k, v in r.items() if k not in ("messages", "response")})
            for condition, scores in zip(RECOVERY_CONDITIONS, groups, strict=True):
                metrics = result["results"]["model"][condition]
                metrics["failure_types"] = dict(Counter(s["error_type"] for s in scores if not s["valid"]))
                metrics["cost"] = usage_summary(requests[condition])
                path = self.run / f"official_results/model/{condition}/BFCL_v3_multi_turn_base_result.json"
                triggered = {}
                for row in read_jsonl(path):
                    n = sum(bool(s.get("repeat_recovery_hint")) for t in row.get("trajectory", {}).get("turns", [])
                            for s in t["steps"])
                    if n:
                        triggered[row["id"]] = n
                metrics["triggered_tasks"] = triggered
        write_json(self.run / "summary.json", result)
        return result
