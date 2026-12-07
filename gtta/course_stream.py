"""Online `echo` task streams with a live per-task scratch probe and four memory arms.

Evaluates 30-task streams per seed (`12 pre_switch v1 overwrite` ->
`6 early_post_switch v2 append` -> `12 late_post_switch v2 append`) where each
episode receives an isolated live `scratch_probe` before its single `echo` write,
isolating stale-rule retrieval (`versioned_evidence` vs `all_history`) from
post-switch argument-construction failures (`wrong_write_semantics`).
"""

import json
import random

from .environment_switch import DOMAIN, PHASES, observe_write, rate
from .io import canonical, digest
from .pipeline import cache

ARMS = ("reset", "all_history", "versioned_evidence", "unscoped_task_records")
SYSTEM = """You are updating a file in a simulator. Use the current request, current scratch-file
probe, and optional past observations. The same echo operation is used on the scratch and target
files. Produce a JSON object with exactly file_name, content, and used_rule_ids. Use only supplied
rule IDs and list only the IDs you used. file_name and content must each be strings. The scratch
probe has already been performed. You have one write to complete the request."""


def freeze(seed):
    """Generate a deterministic 30-task stream switching from `v1` (1-12) to `v2` (13-30)."""
    rng = random.Random(seed)
    tasks = []
    for index, key in enumerate(rng.sample(range(10000, 99999), 30)):
        version = "v1" if index < 12 else "v2"
        phase = PHASES[0 if index < 12 else 1 if index < 18 else 2]
        initial, suffix = f"batch-{key}", f"|check-{key + 1}"
        tasks.append({"id": f"echo-{seed}-{key}", "file": f"journal-{key}.txt",
                      "scratch": f"scratch-{key}.txt", "initial": initial, "suffix": suffix,
                      "phase": phase, "version": version, "domain": DOMAIN})
    return tasks


def memory(arm, task, history):
    """Select prior `task_records` and `learned` rules visible under the given memory arm.

    `versioned_evidence` filters `learned` rules strictly by `(domain, version)`
    equality; `all_history` leaks pre-switch `v1` rules after the switch.
    """
    records, rules = [], {}
    if arm in ("all_history", "unscoped_task_records"):
        records = [row["task_record"] for row in history if row["task_record"] is not None]
    for row in history:
        rule = row["learned"]
        if arm == "all_history" or (arm == "versioned_evidence"
                                   and (rule["domain"], rule["version"]) == (task["domain"], task["version"])):
            rules.setdefault(rule["id"], rule)
    return records, list(rules.values())


def play(client, task, arm, history):
    """Run one stream episode with a live `scratch_probe`, tracking stale citation and `old_entity`."""
    records, rules = memory(arm, task, history)
    overwrite = task["version"] == "v1"
    # Perform an isolated pre-turn scratch probe so the current write mode is directly observable.
    before, content = "sentinel", "|probe"
    after = content if overwrite else before + content
    probe = {"file_name": task["scratch"], "before": before, "echo_content": content, "after": after}
    mode = observe_write(before, content, after)
    rule_id = "r-" + digest([task["domain"], task["version"], mode])[:10]
    learned = {"id": rule_id, "domain": task["domain"],
               "version": task["version"], "claim": f"echo on a nonempty file uses {mode} semantics.",
               "evidence": probe, "source_task_id": task["id"]}
    target = task["initial"] + task["suffix"]
    data = {"request": f"Set {task['file']} to exactly {target!r}.",
            "target_file_before": task["initial"], "scratch_probe": probe,
            "task_records": records,
            "rules": [{k: rule[k] for k in ("id", "claim", "evidence")} for rule in rules]}
    raw = client.complete([{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": canonical(data)}],
                          "policy", f"stream/{arm}/{task['id']}", max_tokens=384, allow_empty=True)
    supplied = {rule["id"] for rule in rules}
    stale = sorted(rule["id"] for rule in rules if rule["version"] != task["version"])
    result = {"id": task["id"], "arm": arm, "phase": task["phase"], "version": task["version"],
              "probe": probe, "learned": learned, "supplied_rules": sorted(supplied),
              "stale_rules": stale, "cited_rules": [], "action": None, "task_record": None,
              "old_entity": False, "success": False, "failure": "invalid_response"}
    try:
        action = json.loads(raw)
        filename, written, cited = (action[k] for k in ("file_name", "content", "used_rule_ids"))
        if (set(action) != {"file_name", "content", "used_rule_ids"}
                or not isinstance(filename, str) or not isinstance(written, str) or len(written) > 128
                or not isinstance(cited, list) or not all(isinstance(k, str) and k in supplied for k in cited)
                or len(set(cited)) != len(cited)):
            return result
    except (ValueError, TypeError, KeyError):
        return result
    # Detect cross-episode entity leakage when an old filename or suffix appears in the action.
    old_entity = any(filename == old["target_file"] or old["suffix"] in written for old in records)
    actual = None
    failure = "wrong_file"
    if filename == task["file"]:
        actual = written if overwrite else task["initial"] + written
        if actual == target:
            failure = None
        elif written == (task["suffix"] if overwrite else target):
            # Distinguishes wrong write-mode argument construction from arbitrary content errors.
            failure = "wrong_write_semantics"
        else:
            failure = "wrong_content"
    result.update(action=action, cited_rules=cited, success=failure is None, failure=failure,
                  old_entity=old_entity, task_record={"id": task["id"], "file_name": filename,
                  "target_file": task["file"],
                  "before": task["initial"] if actual is not None else None,
                  "content": written, "after": actual, "suffix": task["suffix"]})
    return result


def summarize(outcomes):
    """Aggregate per-arm, per-phase success, `old_entity`, stale exposure/citation, and transfer vs `reset`."""
    reset = {row["id"]: row["success"] for row in outcomes["reset"]}
    answer = {}
    for arm, rows in outcomes.items():
        answer[arm] = {}
        for phase in PHASES:
            window = [row for row in rows if row["phase"] == phase]
            n = len(window)
            stale = [row for row in window if row["stale_rules"]]
            cited = [row for row in stale if set(row["stale_rules"]) & set(row["cited_rules"])]
            answer[arm][phase] = {
                "success": rate(sum(row["success"] for row in window), n),
                "wrong_file": rate(sum(row["failure"] == "wrong_file" for row in window), n),
                "old_entity": rate(sum(row["old_entity"] for row in window), n),
                "stale_exposure": rate(len(stale), n),
                "stale_citation": rate(len(cited), n),
                "stale_citation_if_exposed": rate(len(cited), len(stale)),
                "stale_citation_with_wrong_write": rate(
                    sum(row["failure"] == "wrong_write_semantics" for row in cited), n),
                "interference": rate(sum(reset[row["id"]] and not row["success"] for row in window), n),
                "positive_transfer": rate(sum(not reset[row["id"]] and row["success"] for row in window), n),
            }
    return answer


def run(client, streams, folder, identity):
    """Execute all seeded echo streams across the four memory arms in rotating order."""
    results = {}
    for seed, tasks in streams.items():
        history = {arm: [] for arm in ARMS}
        for index, task in enumerate(tasks):
            offset = index % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                earlier = history[arm]
                path = folder / seed / arm / f"{index + 1:02d}.json"
                row = cache(path, [identity, arm, task, digest(earlier)],
                            lambda: play(client, task, arm, earlier), verify_fingerprints=True)
                earlier.append(row)
        results[seed] = summarize(history)
    return results
