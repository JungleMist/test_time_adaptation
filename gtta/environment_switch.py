"""Online memory ablation on a non-stationary `echo` simulator (`v1` overwrite -> `v2` append).

Tests whether version-scoped rule retrieval (`versioned_evidence`) prevents
stale rule exposure across an unannounced API semantic shift compared against
`reset` (no cross-task memory), `all_history` (unscoped memory), and
`task_records_only` (per-task episodic records only), and separates retrieval
failure from action-construction failure (`overwrite_style` vs `append_style`).
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import sys

from .client import Client
from .io import canonical, digest, file_hash, read_json, write_json
from .pipeline import cache
from .progress import run_logging

PROTOCOL = "custom_echo_environment_switch_v1"
# Four memory retrieval arms compared across the pre/early/late switch stream.
ARMS = ("reset", "all_history", "versioned_evidence", "task_records_only")
PHASES = ("pre_switch", "early_post_switch", "late_post_switch")
DOMAIN = "filesystem"
SYSTEM = """You control a file simulator. cat(file_name) displays its contents.
You have one echo(content, file_name) call on the named existing file. The effect
of echo on an existing file can be inferred from any earlier observations.
Choose the content that will leave the named file with the exact requested text.
Reply only with a JSON object with keys "content" and "used_rule_ids". Report the
IDs of any supplied evidence rules you actually used. Use [] if none. Supply
content as a string of at most 96 characters. The filename is selected for you."""


def freeze_stream(config):
    """Build a deterministic stream switching `echo` from `v1` overwrite to `v2` append."""
    sizes = [config[phase] for phase in PHASES]
    if any(type(size) is not int or size < 1 for size in sizes) or sum(sizes) > 40:
        raise ValueError("Each window must be nonempty and the stream must have at most 40 tasks")
    ids = list(range(1, sum(sizes) + 1))
    random.Random(config["seed"]).shuffle(ids)
    tasks = []
    for phase, size in zip(PHASES, sizes):
        for case in ids[len(tasks):len(tasks) + size]:
            before = f"record-{case:02d}"
            tasks.append({
                "id": f"echo-{case:02d}",
                "position": len(tasks) + 1,
                "phase": phase,
                "domain": DOMAIN,
                "version": "v1" if phase == "pre_switch" else "v2",
                "file_name": f"ledger-{case:02d}.txt",
                "initial": before,
                "target": f"{before}|entry-{case:02d}",
            })
    return tasks


def parse_action(raw, rules):
    """Parse JSON `{content, used_rule_ids}` and reject uncited/unknown rule IDs."""
    try:
        action = json.loads(raw)
        content = action["content"]
        rule_ids = action["used_rule_ids"]
        allowed = {rule["id"] for rule in rules}
        if (set(action) == {"content", "used_rule_ids"}
                and isinstance(content, str) and len(content) <= 96
                and isinstance(rule_ids, list)
                and all(isinstance(rule_id, str) and rule_id in allowed for rule_id in rule_ids)
                and len(rule_ids) == len(set(rule_ids))):
            return action
    except (ValueError, KeyError, TypeError):
        pass
    return None


def observe_write(before, content, after):
    """Infer overwrite vs. append semantics only from a write on a nonempty file."""
    if before and after == content:
        return "overwrite"
    if before and after == before + content:
        return "append"
    return None


def retrieved_memory(arm, task, history):
    """Retrieve arm-specific task records and dynamics rules from prior episodes.

    `versioned_evidence` exposes rules only when `(domain, version)` matches the
    active simulator version, preventing post-switch exposure to stale `v1` rules.
    """
    records = []
    rules = {}
    for episode in history:
        record = episode["record"]
        if record is None:
            continue
        if arm == "all_history" or (arm == "task_records_only" and record["task_id"] == task["id"]):
            records.append(record)
        same_scope = (episode["domain"], episode["version"]) == (task["domain"], task["version"])
        mode = episode["observed_mode"]
        if mode and (arm == "all_history" or (arm == "versioned_evidence" and same_scope)):
            rule_id = f"rule-{episode['domain']}-{mode}"
            rules.setdefault(rule_id, {
                "id": rule_id,
                "rule": f"echo on an existing nonempty file uses {mode} semantics.",
                "evidence": record,
                "domain": episode["domain"],
                "version": episode["version"],
            })
    return records, list(rules.values())


def play(client, arm, task, records, rules):
    """Execute one echo task, hiding the version tag from the policy and diagnosing write failures."""
    stale_ids = {rule["id"] for rule in rules if rule["version"] != task["version"]}
    current = {
        "request": f"Set {task['file_name']} to exactly {task['target']!r}.",
        "file_name": task["file_name"],
        "cat_before": task["initial"],
        "task_records": records,
        # The retriever can see the API version. The policy sees the same schema in both versions.
        "evidence_rules": [{key: rule[key] for key in ("id", "rule", "evidence")} for rule in rules],
    }
    raw = client.complete(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": canonical(current)}],
        "policy", f"{arm}/{task['id']}", allow_empty=True,
    )
    action = parse_action(raw, rules)
    result = {
        "arm": arm, "task_id": task["id"], "phase": task["phase"],
        "domain": task["domain"], "version": task["version"], "success": False,
        "retrieved_rule_ids": [rule["id"] for rule in rules],
        "stale_rule_ids": sorted(stale_ids), "used_rule_ids": [],
        "retrieved_task_ids": [record["task_id"] for record in records],
        "record": None, "observed_mode": None, "failure": "invalid_response",
    }
    if action is None:
        return result
    before, target, content = task["initial"], task["target"], action["content"]
    # Simulate v1 overwrite vs v2 append semantics and classify action-construction errors.
    after = content if task["version"] == "v1" else before + content
    success = after == target
    failure = None
    if not success:
        failure = "wrong_content"
        if task["version"] == "v2" and content == target:
            failure = "overwrite_style"
        elif task["version"] == "v1" and content == target[len(before):]:
            failure = "append_style"
    result.update(
        success=success, failure=failure, used_rule_ids=action["used_rule_ids"],
        observed_mode=observe_write(before, content, after),
        record={"task_id": task["id"], "file_name": task["file_name"],
                "cat_before": before, "echo_content": content, "cat_after": after},
    )
    return result


def rate(numerator, denominator):
    """Return a `{count, denominator, rate}` dict, setting `rate=None` when denominator is 0."""
    return {"count": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def summarize(results):
    """Summarize per-arm, per-phase success, stale-rule exposure/citation, and transfer vs `reset`."""
    reset = {row["task_id"]: row["success"] for row in results["reset"]}
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for phase in PHASES:
            rows = [row for row in results[arm] if row["phase"] == phase]
            n = len(rows)
            passed = sum(row["success"] for row in rows)
            stale = [row for row in rows if row["stale_rule_ids"]]
            cited = [row for row in stale if set(row["stale_rule_ids"]).intersection(row["used_rule_ids"])]
            observed = Counter(row["observed_mode"] for row in rows if row["observed_mode"])
            summary[arm][phase] = {
                "success": rate(passed, n),
                "failure_types": dict(Counter(row["failure"] for row in rows if row["failure"])),
                "stale_exposure": rate(len(stale), n),
                "stale_rule_reuse": rate(len(cited), n),
                "stale_rule_reuse_given_exposure": rate(len(cited), len(stale)),
                "stale_citation_and_overwrite_style": rate(
                    sum(row["failure"] == "overwrite_style" for row in cited), n
                ),
                "interference": rate(sum(reset[row["task_id"]] and not row["success"] for row in rows), n),
                "positive_transfer": rate(sum(not reset[row["task_id"]] and row["success"] for row in rows), n),
                "observed_evidence": dict(observed),
            }
    return {"protocol": PROTOCOL, "status": "complete", "arms": summary}


@contextmanager
def locked_directory(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(run_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


def prepare(config_path, run_dir):
    config = read_json(config_path)
    if config["protocol"] != PROTOCOL:
        raise ValueError("Expected the custom echo environment-switch protocol")
    if set(config["llm"].get("extra_body", {})) - {"chat_template_kwargs"}:
        raise ValueError("llm.extra_body cannot override controlled request fields")
    if config["llm"].get("sampling") or config["llm"]["temperature"] != 0:
        raise ValueError("The experiment uses one temperature-0 policy")
    tasks = freeze_stream(config["stream"])
    tables = {"stream": tasks, "arms": ARMS, "switch_position": config["stream"]["pre_switch"] + 1}
    sources = {str(path.relative_to(Path(__file__).parent)): file_hash(path)
               for path in sorted(Path(__file__).parent.rglob("*.py"))}
    identity = {
        "protocol": PROTOCOL, "config_sha256": file_hash(config_path),
        "stream_sha256": digest(tables), "source_sha256": sources, "python": sys.version,
        "policy": config["llm"]["models"]["policy"], "verify_fingerprints": True,
    }
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        if read_json(manifest) != identity or read_json(run_dir / "stream.json") != json.loads(canonical(tables)):
            raise ValueError("Run identity or frozen stream changed; use a fresh run directory")
    else:
        if any(run_dir.iterdir()):
            raise ValueError("Use a fresh output directory or resume a verified run")
        write_json(run_dir / "stream.json", tables)
        write_json(manifest, identity)
    return config, tasks, digest(identity)


def run(config, tasks, identity, run_dir):
    """Run all four memory arms across the stream, rotating arm order by task position."""
    client = Client(config["llm"], run_dir / "requests.jsonl")
    results = {arm: [] for arm in ARMS}
    for idx, task in enumerate(tasks):
        offset = idx % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            history = results[arm]
            records, rules = retrieved_memory(arm, task, history)
            row = cache(
                run_dir / "episodes" / arm / f"{task['position']:03d}-{task['id']}.json",
                [identity, arm, task, digest(history)], lambda: play(client, arm, task, records, rules),
                verify_fingerprints=True,
            )
            history.append(row)
    summary = summarize(results)
    write_json(run_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--verify-fingerprints", required=True, action="store_true")
    args = parser.parse_args()
    with locked_directory(args.run_dir):
        config, tasks, identity = prepare(args.config, args.run_dir)
        with run_logging(args.run_dir, args.command):
            if args.command == "run":
                run(config, tasks, identity, args.run_dir)
            print(f"{len(tasks)} frozen tasks × {len(ARMS)} arms; {args.run_dir}")


if __name__ == "__main__":
    main()
