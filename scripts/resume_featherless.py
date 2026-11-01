"""Recover audited adaptation caches, then run Featherless dev + frozen test.

The parent failed only while parsing a completed fenced filter response. No
model outputs are invented or combined with another goal-generation run.
"""
import argparse
import ast
import copy
import fcntl
import json
import os
import shlex
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtta.client import Client, ModelError
from gtta.io import ROOT, digest, file_hash, json_array, read_json, read_jsonl, write_json
from gtta.pipeline import Pipeline, validate_rule
from gtta.report import summarize
from gtta.upstream import BFCL, prompt


def parser_only_change(old_path, new_path):
    def rest(path):
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if not isinstance(n, ast.FunctionDef) or n.name != "json_array"]
        return ast.dump(tree, include_attributes=False)
    return rest(old_path) == rest(new_path)


def recover(pipeline, parent):
    old_manifest = read_json(parent / "manifest.json")
    old = old_manifest["identity"]
    new = read_json(pipeline.run / "manifest.json")["identity"]
    for field in ("config", "split", "python", "upstream_commit"):
        if old[field] != new[field]:
            raise ValueError(f"Recovery refused: parent {field} differs")
    changed = sorted(k for k in old["sources"] if old["sources"][k] != new["sources"].get(k))
    if set(old["sources"]) != set(new["sources"]) or changed != ["gtta/io.py"]:
        raise ValueError("Recovery permits only the audited json_array parser change")
    old_io = parent / "source_snapshot/gtta/io.py"
    if file_hash(old_io) != old["sources"]["gtta/io.py"] or not parser_only_change(old_io, ROOT / "gtta/io.py"):
        raise ValueError("Changes extend beyond json_array; cannot safely reuse caches")
    old_identity = digest(old)
    imported = []

    def transfer(name, inputs):
        source = parent / (name + ".json")
        item = read_json(source)
        if item["input_sha256"] != digest([old_identity, inputs]) or item["value_sha256"] != digest(item["value"]):
            raise ValueError(f"Parent cache does not match expected inputs: {name}")
        value = pipeline.stage_cache(name, inputs, lambda: item["value"])
        imported.append({"artifact": name, "parent_sha256": file_hash(source), "value_sha256": item["value_sha256"]})
        return value

    dev = {r["id"]: r for r in read_jsonl(BFCL / "data/BFCL_v3_multi_turn_base_val.json")}
    evidence = []
    for cls in pipeline.cfg["benchmark"]["domains"]:
        goals = transfer(f"goals/{cls}", pipeline.cfg["adaptation"]["goals_per_domain"])
        initial = {cls: copy.deepcopy(dev[pipeline.split["bootstrap_dev_ids"][cls]]["initial_config"][cls])}
        for idx, goal in enumerate(goals):
            name = f"explore_{cls}_{idx}"
            entry = {"id": name, "involved_classes": [cls], "initial_config": initial,
                     "question": [[{"role": "user", "content": "Goal: " + goal}]]}
            trajectory = transfer(f"exploration/{name}", entry)
            evidence.extend(transfer(f"extraction/{name}", trajectory))

    original_requests = read_jsonl(parent / "requests.jsonl")
    target_ledger = pipeline.run / "requests.jsonl"
    if target_ledger.exists():
        if read_jsonl(target_ledger)[:len(original_requests)] != original_requests:
            raise ValueError("Target ledger does not preserve the parent request prefix")
    else:
        shutil.copyfile(parent / "requests.jsonl", target_ledger)
    pipeline.client = Client(pipeline.cfg["llm"], target_ledger)

    cls = "GorillaFileSystem"
    source = [r for r in evidence if r["class"] == cls]
    instruction = prompt("filter_env_dynamics.txt") + (
        "\nProvenance metadata: each input has a rule_id. Add source_rule_ids (a nonempty list "
        "of input rule_ids) to each output item. These IDs identify evidence, not filtering criteria. "
        "Do not invent IDs. Keep initial_state, action_taken, environmental_dynamics as strings.")
    from gtta.pipeline import RULE_FIELDS
    data = [{"rule_id": r["rule_id"], **r["rule"]} for r in source]
    messages = [{"role": "system", "content": instruction},
                {"role": "user", "content": f"Environment: {cls}\nDynamics: {json.dumps(data)}"}]
    cfg = pipeline.cfg["llm"]
    payload = {"model": cfg["models"]["filter"], "messages": messages, "stream": False,
               **pipeline.client._sampling("filter")}
    if cfg.get("max_tokens") is not None:
        payload["max_tokens"] = cfg["max_tokens"]
    payload.update(cfg.get("extra_body", {}))
    matches = [r for r in original_requests if r["tag"] == f"filter/{cls}" and r["status"] == "ok"
               and r["request_sha256"] == digest(payload) and r.get("finish_reason") != "length"]
    if not matches:
        raise ValueError("No exact matching completed filter request to recover")
    response = matches[-1]
    rules = json_array(response["response"])
    ids = {r["rule_id"] for r in source}
    for rule in rules:
        validate_rule(rule)
        refs = rule.get("source_rule_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(i, str) or i not in ids for i in refs):
            raise ValueError("Recovered filter references invalid rule IDs")
    pipeline.stage_cache(f"filtering/{cls}", source, lambda: rules)
    recovery = {"parent_run": str(parent.resolve()), "parent_manifest_sha256": file_hash(parent / "manifest.json"),
                "parent_identity": old_identity, "target_identity": pipeline.identity,
                "permitted_source_change": changed, "cached_artifacts": imported,
                "reused_request_count": len(original_requests), "recovered_filter_rules": len(rules),
                "recovered_filter_response_id": response.get("response_id"),
                "recovered_filter_request_sha256": response["request_sha256"],
                "recovery_script_sha256": file_hash(Path(__file__)),
                "note": "All 20 exploration episodes are retained, including zero-call failures. Empty episodes contribute no rules. Parent ledger preserved verbatim; no replayed request is billed or logged twice."}
    recovery_file = pipeline.run / "recovery.json"
    if recovery_file.exists() and read_json(recovery_file) != recovery:
        raise ValueError("Existing recovery provenance differs")
    write_json(recovery_file, recovery)
    return recovery


def load_key(variable):
    if os.environ.get(variable):
        return
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            for token in shlex.split(line, comments=True):
                if token.startswith(variable + "="):
                    value = token.split("=", 1)[1]
                    if "$" in value or "`" in value:
                        raise ValueError("API key assignment must be literal")
                    os.environ[variable] = value
    if not os.environ.get(variable):
        raise ModelError(f"Missing environment variable {variable}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, default=ROOT / "outputs/featherless_api_aborted_fenced_filter")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/featherless_api_recovered")
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()
    p = Pipeline(ROOT / "configs/featherless_api.json", ROOT / "data/splits/featherless_api.json", args.run_dir)
    with (p.run / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recovery = recover(p, args.parent_run)
        print(f"Recovered {len(recovery['cached_artifacts'])} caches and one completed filter response; retained {recovery['reused_request_count']} original requests.", flush=True)
        if args.offline_only:
            return
        load_key(p.cfg["llm"]["api_key_env"])
        stage = "dev"
        try:
            p.evaluate("dev")
            summarize(p.run, "dev")
            stage = "freeze"
            p.freeze()
            stage = "test"
            p.evaluate("test")
            summarize(p.run, "test")
            write_json(p.run / "status.json", {"status": "stage_completed", "stage": "full_pipeline", "split": "test",
                       "completed_at": datetime.now(timezone.utc).isoformat(), "dev_episodes": 12, "test_episodes": 30})
            print(f"Full pipeline completed: {p.run}", flush=True)
        except (ModelError, ValueError, RuntimeError) as e:
            write_json(p.run / "last_error.json", {"status": "blocked" if isinstance(e, ModelError) else "failed",
                       "stage": stage, "error": str(e), "empirical_baseline_complete": False})
            raise


if __name__ == "__main__":
    main()
