"""Paired rotating-arm BFCL evaluation, 6-arm scope transfer, and regression triage."""

from collections import Counter

from . import course_holdout, course_rules
from .decoding.official import decode_calls
from .environment_switch import rate
from .paper import score
from .pipeline import cache
from .progress import event


def run_bfcl(runner, entries, labels, conditions, folder, identity, tag, rule_ids=None):
    """Evaluate all conditions in rotating per-task order, hiding `path` reference metadata.

    Projects each entry down to `(id, question, initial_config, involved_classes)`
    so reference tool lists (`entry["path"]`) are never passed onward, and records
    both official BFCL `grade` and reference-call diagnostics (`calls`).
    """
    results = {condition: [] for condition in conditions}
    label_map = {row["id"]: row["ground_truth"] for row in labels}
    order = list(conditions)
    for index, entry in enumerate(entries):
        offset = index % len(conditions)
        for condition in order[offset:] + order[:offset]:
            dynamics = conditions[condition]
            task_id = entry["id"]
            runner.current_tag = f"{tag}/{condition}/{task_id}"
            event("progress", f"{runner.current_tag} {index + 1}/{len(entries)}")
            # The upstream path field can describe the tools used in the reference.
            visible = {key: entry[key] for key in ("id", "question", "initial_config", "involved_classes")}
            reference = label_map[task_id]
            selected_annotations = [row for domain in visible["initial_config"]
                            for row in (rule_ids or {}).get(condition, {}).get(domain, [])]

            def play():
                record = runner.episode(visible, runner.cfg["policies"][0], dynamics=dynamics)
                trajectory = record["trajectory"]
                grade = score(record, visible, reference, decode_calls)
                return {"id": task_id, "domain": "+".join(visible["involved_classes"]),
                        "score": grade, "calls": course_holdout.reference_counts(trajectory, reference),
                        "injected_rules": sum(map(len, (trajectory["rules"] or {}).values())),
                        "injected_rule_ids": [row["id"] for row in selected_annotations],
                        "record": record}

            row = cache(folder / condition / f"{task_id}.json",
                        [identity, condition, visible, dynamics, selected_annotations, reference],
                        play, verify_fingerprints=True)
            results[condition].append(row)
    return results


def _paired_metrics(rows, baseline):
    """Compute success, positive/negative transfer vs `no_adaptation`, exposure, and call rates."""
    # Use all tasks in this group as the denominator for both transfer rates.
    task_count = len(rows)
    positive_transfer = negative_transfer = 0
    failures = Counter()
    for row in rows:
        passed = row["score"]["valid"]
        baseline_passed = baseline[row["id"]]
        positive_transfer += int(passed and not baseline_passed)
        negative_transfer += int(baseline_passed and not passed)
        if not passed:
            failures[row["score"].get("error_type", "unknown")] += 1

    return {
        "success": rate(sum(row["score"]["valid"] for row in rows), task_count),
        "positive_transfer": rate(positive_transfer, task_count),
        "negative_transfer": rate(negative_transfer, task_count),
        "rule_exposure": rate(sum(row["injected_rules"] > 0 for row in rows), task_count),
        "injected_rule_count": sum(row["injected_rules"] for row in rows),
        "failures": dict(failures),
        "calls": course_holdout.call_rates(rows),
    }


def summarize_bfcl(results):
    """Summarize overall and per-domain paired metrics relative to `no_adaptation`."""
    baseline = {row["id"]: row["score"]["valid"] for row in results["no_adaptation"]}
    summary = {}
    for condition, rows in results.items():
        by_domain = {}
        for row in rows:
            by_domain.setdefault(row["domain"], []).append(row)
        summary[condition] = {
            "overall": _paired_metrics(rows, baseline),
            "domains": {domain: _paired_metrics(by_domain[domain], baseline) for domain in sorted(by_domain)},
        }
    return summary


def _actions(row):
    """Collect normalized executed actions across all turns of a trajectory."""
    turns = row["record"]["trajectory"]["decoded"]
    return {course_holdout.normalize(call) for turn in turns for step in turn for call in step}


def review_regressions(results, annotations):
    """Flag baseline-pass -> adapted-fail regressions for manual evidence triage.

    Matches newly introduced actions against injected rule `action_taken` calls
    to surface candidate extraction errors (`contradicted`), candidate scope
    mismatch (`task` + `supported`), or execution failures. Marks
    `attribution="insufficient"` because co-occurrence does not prove cause.
    """
    labels = {row["id"]: row for row in annotations}
    base = {row["id"]: row for row in results["no_adaptation"]}
    cases = []
    for condition, rows in results.items():
        if condition == "no_adaptation":
            continue
        for row in rows:
            original = base[row["id"]]
            if not original["score"]["valid"] or row["score"]["valid"]:
                continue
            outcome = row["record"]["trajectory"]
            new_actions = _actions(row) - _actions(original)
            candidates = [labels[key] for key in row["injected_rule_ids"]]
            matches = []
            for candidate in candidates:
                try:
                    action = course_holdout.normalize(candidate["rule"]["action_taken"])
                except (SyntaxError, AttributeError):
                    continue
                if action in new_actions:
                    matches.append(candidate)
            extraction = [x["id"] for x in matches if x["support"] == "contradicted"]
            transfer = [x["id"] for x in matches if x["type"] == "task" and x["support"] == "supported"]
            execution = bool(outcome["tool_errors"] or outcome["decode_errors"] or outcome["step_limit_hits"]
                             or row["score"].get("error_type") == "pipeline:generation_limit")
            reasons = []
            if extraction:
                reasons.append("candidate_incorrect_extraction")
            if transfer:
                reasons.append("candidate_inappropriate_transfer")
            if execution:
                reasons.append("observable_execution_failure")
            cases.append({
                "id": row["id"], "domain": row["domain"], "condition": condition, "score": row["score"],
                "review_flags": reasons or ["insufficient_evidence"],
                "potential_extraction_error_ids": extraction,
                "potential_out_of_scope_ids": transfer,
                "attribution": "insufficient",
                "baseline_actions": original["record"]["trajectory"]["decoded"],
                "adapted_actions": outcome["decoded"],
            })
    return cases


def condition_rules(annotations, adaptations):
    """Build the 6 holdout rule pools (`no_adaptation`, `gtta_raw`, `gtta_evidence_filtered`,
    plus raw subsets split by taxonomy scope: `environment`, `task`, `mixed_or_unclear`),
    verifying exact rule-order alignment with frozen ABC injections.
    """
    holdout = {"no_adaptation": None, **adaptations}
    ids = {}
    for condition, pool in (("gtta_raw", "raw"), ("gtta_evidence_filtered", "filtered"),
                            *((kind, "raw") for kind in course_rules.KINDS)):
        grouped = {}
        for row in annotations:
            if row["pool"] == pool and (condition not in course_rules.KINDS or row["type"] == condition):
                grouped.setdefault(row["domain"], []).append(row)
        ids[condition] = grouped
        if condition in course_rules.KINDS:
            holdout[condition] = {domain: [row["rule"] for row in rows] for domain, rows in grouped.items()}
    for condition, rules in adaptations.items():
        for domain, values in rules.items():
            if values != [row["rule"] for row in ids[condition].get(domain, [])]:
                raise ValueError(f"Rule IDs do not match the frozen injection order for {condition}/{domain}")
    return holdout, ids
