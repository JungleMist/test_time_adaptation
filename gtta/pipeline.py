"""Notebook-to-CLI DG pipeline with immutable inputs and resumable stage files."""
import copy
import json
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .agent import interaction_text, run_episode
from .client import Client
from .decoding import settings as decoding_settings
from .io import ROOT, digest, file_hash, json_array, read_json, read_jsonl, write_json
from .progress import artifact_name, event, stage
from .upstream import (BFCL, COMMIT, DOMAINS, DYNAMICS_PROMPT_VERSION, VENDOR,
                       decode_calls, docs_for, ensure_upstream, grade, prompt)

CONDITIONS = ("no_adaptation", "gtta_raw", "gtta_filtered")
RULE_FIELDS = ("initial_state", "action_taken", "environmental_dynamics")


class RunIdentityError(ValueError):
    """Current inputs/code differ from what a run directory was created with."""


def validate_config(cfg):
    decoding_settings(cfg.get("decoding"))
    b = cfg["benchmark"]
    if not b["domains"] or len(set(b["domains"])) != len(b["domains"]) or set(b["domains"]) - DOMAINS.keys():
        raise ValueError(f"Supported domains: {list(DOMAINS)}")
    for n in (b["dev_per_domain"], b["test_per_domain"], cfg["adaptation"]["goals_per_domain"],
              cfg["adaptation"]["max_steps"], cfg["evaluation"]["max_steps"], cfg["llm"]["max_requests"]):
        if type(n) is not int or n <= 0:
            raise ValueError("Counts/budgets must be positive integers")
    conditions = cfg["evaluation"]["conditions"]
    if set(conditions) != set(CONDITIONS) or len(conditions) != len(CONDITIONS):
        raise ValueError(f"Paired baseline requires exactly {CONDITIONS}")
    if cfg["llm"].get("extra_body", {}).keys() & {"messages", "model", "temperature", "top_p", "stream", "max_tokens"}:
        raise ValueError("extra_body must not override controlled generation settings")
    sampling = cfg["llm"].get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - set(cfg["llm"]["models"]):
        raise ValueError("sampling keys must be known model roles")
    for role, params in sampling.items():
        if not isinstance(params, dict) or set(params) - {"temperature", "top_p"}:
            raise ValueError(f"sampling.{role} supports only temperature/top_p")
        for name, value in params.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"sampling.{role}.{name} must be a number or null")


def source_files():
    paths = list((ROOT / "gtta").rglob("*.py"))
    for pattern in ("bfcl/constants/*prompts.py", "bfcl/constants/*prompt.py",
                    "bfcl/eval_checker/multi_turn_eval/*.py",
                    "bfcl/eval_checker/multi_turn_eval/func_source_code/*.py", "prompts/*.txt",
                    "data/multi_turn_func_doc/*.json", "data/*multi_turn_base*.json",
                    "data/possible_answer/*multi_turn_base*.json"):
        paths.extend(BFCL.glob(pattern))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(set(paths))}


def ordered_subset(rows, cls, count, seed):
    """Select `count` pure-domain tasks deterministically using `SHA256([seed, task_id])`."""
    # Pure-domain episodes give an interpretable minimum experiment.
    candidates = [r for r in rows if r["involved_classes"] == [cls]]
    candidates.sort(key=lambda r: digest([seed, r["id"]]))
    if len(candidates) < count:
        raise ValueError(f"{cls}: requested {count}, available {len(candidates)} pure-domain tasks")
    return [r["id"] for r in candidates[:count]]


def make_split(cfg):
    """Build deterministic, disjoint dev/test pure-domain task splits and bootstrap IDs."""
    validate_config(cfg)
    ensure_upstream()
    data = BFCL / "data"
    dev = read_jsonl(data / "BFCL_v3_multi_turn_base_val.json")
    test = read_jsonl(data / "BFCL_v3_multi_turn_base_test.json")
    b = cfg["benchmark"]
    dev_ids = [i for cls in b["domains"] for i in ordered_subset(dev, cls, b["dev_per_domain"], b["seed"])]
    test_ids = [i for cls in b["domains"] for i in ordered_subset(test, cls, b["test_per_domain"], b["seed"])]
    if set(dev_ids) & set(test_ids):
        raise ValueError("Development/test overlap")
    # Bootstrapping reads only a development scenario, never reference actions.
    bootstrap = {cls: next(r["id"] for r in dev if r["involved_classes"] == [cls]) for cls in b["domains"]}
    files = [data / f"BFCL_v3_multi_turn_base_{s}.json" for s in ("val", "test")]
    return {"schema_version": 1, "upstream_commit": COMMIT, "selection": b,
            "dev_ids": dev_ids, "test_ids": test_ids, "bootstrap_dev_ids": bootstrap,
            "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in files},
            "task_order": "domain order, then SHA256([seed, task_id]) ascending; fixed before inference",
            "environment_changes": [], "protocol": "Independent task resets, frozen offline deployment-time DG"}


def prepare(config_path, split_path, verify_fingerprints=False):
    cfg = read_json(config_path)
    split = make_split(cfg)
    if verify_fingerprints and split_path.exists() and read_json(split_path) != split:
        raise ValueError("Split file already exists with different selection; use a new path")
    write_json(split_path, split)
    return split


def cache(path, inputs, compute, verify_fingerprints=False):
    name = artifact_name(path)
    key = digest(inputs)
    if path.exists():
        item = read_json(path)
        if verify_fingerprints and (item["input_sha256"] != key or item["value_sha256"] != digest(item["value"])):
            event("cache", f"REJECTED {name}")
            raise ValueError(f"Stale/modified stage artifact: {path}; use a new run directory")
        event("cache", f"HIT {name}")
        return item["value"]
    event("cache", f"START {name}")
    try:
        value = compute()
        write_json(path, {"input_sha256": key, "value_sha256": digest(value), "value": value})
    except BaseException as exc:
        event("cache", f"FAILED {name}: {type(exc).__name__}: {exc}")
        raise
    event("cache", f"SAVED {name}")
    return value


class Pipeline:
    def __init__(self, config_path, split_path, run_dir, client=None, verify_fingerprints=False):
        self.verify_fingerprints = verify_fingerprints
        ensure_upstream()
        self.cfg = read_json(config_path)
        validate_config(self.cfg)
        self.split = read_json(split_path)
        if self.verify_fingerprints and self.split != make_split(self.cfg):
            raise RunIdentityError("Split/config/source mismatch; prepare and freeze a new split")
        actual = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
        if self.verify_fingerprints and actual != COMMIT:
            raise RunIdentityError("Upstream revision mismatch; run bootstrap.py")
        if self.verify_fingerprints and subprocess.run(["git", "-C", str(VENDOR), "diff", "--quiet", "HEAD", "--", "BFCLv3"]).returncode:
            raise RunIdentityError("Official BFCL tracked files have been edited; restore a clean upstream checkout")
        self.run = run_dir
        self.run.mkdir(parents=True, exist_ok=True)
        identity = {"config": self.cfg, "split": self.split, "sources": source_files(),
                    "upstream_commit": actual, "python": platform.python_version()}
        manifest_path = self.run / "manifest.json"
        if manifest_path.exists():
            old = read_json(manifest_path)
            if self.verify_fingerprints and old["identity"] != identity:
                raise RunIdentityError("Run inputs/code have changed; use a new run directory")
        else:
            if any(self.run.iterdir()):
                raise ValueError("Nonempty output directory without a manifest")
            write_json(manifest_path, {"identity": identity,
                                      "created_at": datetime.now(timezone.utc).isoformat(),
                                      "protocol": "Two-domain BFCLv3 DG reproduction, modified CLI transport; not paper scores"})
            for source in (ROOT / "gtta").rglob("*.py"):
                target = self.run / "source_snapshot" / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        self.identity = digest(identity)
        self.client = client or Client(self.cfg["llm"], self.run / "requests.jsonl")

    def stage_cache(self, name, inputs, compute):
        return cache(self.run / (name + ".json"), [self.identity, inputs], compute,
                     verify_fingerprints=self.verify_fingerprints)

    def entries(self, split):
        """Return ordered deep copies of the frozen `dev` or `test` split entries."""
        source = "val" if split == "dev" else "test"
        rows = {r["id"]: r for r in read_jsonl(BFCL / f"data/BFCL_v3_multi_turn_base_{source}.json")}
        return [copy.deepcopy(rows[i]) for i in self.split[f"{split}_ids"]]

    @stage
    def synthesize(self):
        """Generate `goals_per_domain` exploration goals per domain from tool schemas."""
        goals = {}
        count = self.cfg["adaptation"]["goals_per_domain"]
        domains = self.cfg["benchmark"]["domains"]
        for index, cls in enumerate(domains, 1):
            event("progress", f"synthesize {index}/{len(domains)} {cls}")
            def generate(cls=cls):
                messages = [{"role": "system", "content": prompt("goal_synthesis.txt").replace("${N}", str(count))},
                            {"role": "user", "content": f"Environment: {DOMAINS[cls]}\nFunctions: {json.dumps(docs_for([cls]))}"}]
                value = json_array(self.client.complete(messages, "goals", f"synthesize/{cls}"))
                if len(value) != count or any(not isinstance(g, str) or not g.strip() for g in value):
                    raise ValueError(f"Expected {count} nonempty exploration goals for {cls}")
                return value
            goals[cls] = self.stage_cache(f"goals/{cls}", count, generate)
        return goals

    @stage
    def explore(self):
        """Run exploration episodes in isolated simulator environments seeded from dev scenarios."""
        goals = self.synthesize()
        dev = {r["id"]: r for r in read_jsonl(BFCL / "data/BFCL_v3_multi_turn_base_val.json")}
        trajectories = []
        for cls, descriptions in goals.items():
            # Correct official notebook's unwrapped initial_config without its MessageAPI workaround.
            seed_entry = dev[self.split["bootstrap_dev_ids"][cls]]
            config = {cls: copy.deepcopy(seed_entry["initial_config"][cls])}
            for idx, description in enumerate(descriptions):
                entry = {"id": f"explore_{cls}_{idx}", "involved_classes": [cls], "initial_config": config,
                         "question": [[{"role": "user", "content": "Goal: " + description}]]}
                event("progress", f"explore {cls} {idx + 1}/{len(descriptions)} {entry['id']}")
                trajectories.append(self.stage_cache(f"exploration/{entry['id']}", entry,
                    lambda entry=entry: run_episode(entry, self.client, self.cfg["adaptation"]["max_steps"], exploration=True,
                        decoding=self.cfg.get("decoding"))))
        return trajectories

    @stage
    def extract(self):
        """Extract raw DG triples and match each `action_taken` against observed trajectory steps.

        Tracks `action_observed` in `rules.raw.evidence.json` for provenance
        auditing without silently discarding extractions whose action string did
        not match an executed call.
        """
        trajectories = self.explore()
        raw = {cls: [] for cls in self.cfg["benchmark"]["domains"]}
        evidence = []
        for index, trajectory in enumerate(trajectories, 1):
            event("progress", f"extract {index}/{len(trajectories)} {trajectory['id']}")
            cls = trajectory["classes"][0]
            def extract_one(trajectory=trajectory, cls=cls):
                if trajectory["tool_calls"] == 0:
                    # Ungrounded log: extract no rules from it, but keep the run alive.
                    return []
                text = self.client.complete([
                    {"role": "system", "content": prompt("env_dynamics.txt")},
                    {"role": "user", "content": interaction_text(trajectory)}], "extract", f"extract/{trajectory['id']}")
                values = json_array(text)
                output = []
                for idx, rule in enumerate(values):
                    validate_rule(rule)
                    action = rule["action_taken"].strip()
                    if not action.startswith("["):
                        action = "[" + action + "]"
                    try:
                        normalized = decode_calls(action)
                    except ValueError:
                        normalized = []
                    support = []
                    for turn_idx, turn in enumerate(trajectory["turns"]):
                        for step in turn["steps"]:
                            if normalized and normalized == step.get("calls"):
                                support.append({"trajectory_id": trajectory["id"], "turn": turn_idx,
                                                "step": step["step"], "responses": step["responses"]})
                    # Never silently discard questionable baseline extractions. Flag them for audit.
                    output.append({"rule_id": f"{trajectory['id']}:r{idx}", "class": cls,
                                   "rule": {k: rule[k] for k in RULE_FIELDS}, "evidence": support,
                                   "action_observed": bool(support),
                                   "semantic_validity": "unverified_model_extraction"})
                return output
            items = self.stage_cache(f"extraction/{trajectory['id']}", trajectory, extract_one)
            raw[cls].extend(item["rule"] for item in items)
            evidence.extend(items)
        if not any(trajectory["tool_calls"] for trajectory in trajectories):
            raise ValueError("No observed tool interaction in any exploration trajectory; refusing ungrounded extraction")
        write_json(self.run / "environment_dynamics.raw.json", raw)
        write_json(self.run / "rules.raw.evidence.json", evidence)
        return raw, evidence

    @stage
    def filter(self):
        """Filter raw rules per domain while requiring traceable `source_rule_ids`."""
        raw, evidence = self.extract()
        filtered = {}
        provenance = []
        for index, (cls, dynamics) in enumerate(raw.items(), 1):
            event("progress", f"filter {index}/{len(raw)} {cls}; input_rules={len(dynamics)}")
            source = [r for r in evidence if r["class"] == cls]
            def filter_one(cls=cls, source=source):
                # Metadata extension only; official filtering criteria remain unchanged.
                instruction = prompt("filter_env_dynamics.txt") + (
                    "\nProvenance metadata: each input has a rule_id. Add source_rule_ids (a nonempty list "
                    "of input rule_ids) to each output item. These IDs identify evidence, not filtering criteria. "
                    "Do not invent IDs. Keep initial_state, action_taken, environmental_dynamics as strings.")
                payload = [{"rule_id": r["rule_id"], **r["rule"]} for r in source]
                value = json_array(self.client.complete([
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": f"Environment: {cls}\nDynamics: {json.dumps(payload)}"}], "filter", f"filter/{cls}"))
                ids = {r["rule_id"] for r in source}
                for rule in value:
                    validate_rule(rule)
                    refs = rule.get("source_rule_ids")
                    if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r not in ids for r in refs):
                        raise ValueError("Filter must reference existing source_rule_ids")
                return value
            values = self.stage_cache(f"filtering/{cls}", source, filter_one) if source else []
            filtered[cls] = [{k: r[k] for k in RULE_FIELDS} for r in values]
            for idx, rule in enumerate(values):
                provenance.append({"rule_id": f"{cls}:filtered{idx}", "class": cls,
                                   "rule": {k: rule[k] for k in RULE_FIELDS},
                                   "source_rule_ids": rule["source_rule_ids"],
                                   "semantic_validity": "unverified_model_generalization"})
        write_json(self.run / "environment_dynamics.filtered.json", filtered)
        write_json(self.run / "rules.filtered.evidence.json", provenance)
        return raw, filtered

    @stage
    def freeze(self):
        if not (self.run / "evaluation/dev/results.json").exists():
            raise ValueError("Run paired development evaluation before freezing final evaluation")
        self.filter()
        value = {"run_identity": self.identity,
                 "artifacts": {name: file_hash(self.run / name) for name in
                               ("environment_dynamics.raw.json", "environment_dynamics.filtered.json",
                                "rules.raw.evidence.json", "rules.filtered.evidence.json")},
                 "test_ids": self.split["test_ids"]}
        path = self.run / "test.freeze.json"
        if self.verify_fingerprints and path.exists() and read_json(path) != value:
            raise ValueError("Final-evaluation lock has changed")
        write_json(path, value)
        return value

    @stage
    def evaluate(self, split="dev"):
        """Evaluate `no_adaptation`, `gtta_raw`, and `gtta_filtered` on `dev` or frozen `test`."""
        if split not in ("dev", "test"):
            raise ValueError("Unknown evaluation split")
        raw, filtered = self.filter()
        if split == "test":
            lock_path = self.run / "test.freeze.json"
            if not lock_path.exists():
                raise ValueError("Final evaluation requires `freeze` after development")
            lock = read_json(lock_path)
            if self.verify_fingerprints:
                if lock["run_identity"] != self.identity or lock["test_ids"] != self.split["test_ids"]:
                    raise ValueError("Final lock identity mismatch")
                for name, expected in lock["artifacts"].items():
                    if file_hash(self.run / name) != expected:
                        raise ValueError(f"Frozen artifact changed: {name}")
        # References are loaded only inside evaluation, after rules have been built.
        source = "val" if split == "dev" else "test"
        labels = {r["id"]: r["ground_truth"] for r in read_jsonl(BFCL / f"data/possible_answer/BFCL_v3_multi_turn_base_{source}.json")}
        rows = []
        for condition in self.cfg["evaluation"]["conditions"]:
            entries = self.entries(split)
            for index, entry in enumerate(entries, 1):
                rules = None if condition == "no_adaptation" else {
                    cls: (raw if condition == "gtta_raw" else filtered)[cls] for cls in entry["involved_classes"]}
                event("progress", f"evaluate {split}/{condition} {index}/{len(entries)} {entry['id']}")
                trajectory = self.stage_cache(f"evaluation/{DYNAMICS_PROMPT_VERSION}/{split}/{condition}/{entry['id']}", [entry, rules],
                    lambda entry=entry, rules=rules: run_episode(entry, self.client, self.cfg["evaluation"]["max_steps"], dynamics=rules, decoding=self.cfg.get("decoding"),
                                                               tag_prefix=f"evaluate/{split}/{condition}/"))
                result = grade(entry, trajectory["decoded"], labels[entry["id"]])
                # Also grade every conversation prefix `[1..n]` to measure cumulative turn propagation.
                prefix_checks = [grade(entry, trajectory["decoded"][:n], labels[entry["id"]][:n])["valid"]
                                 for n in range(1, len(labels[entry["id"]]) + 1)]
                row = {"id": entry["id"], "condition": condition, "classes": entry["involved_classes"],
                       "success": bool(result["valid"]) and trajectory["step_limit_hits"] == 0,
                       "official_checker": result, "cumulative_turn_checks": prefix_checks,
                       "trajectory": trajectory}
                rows.append(row)
                event("score", f"{split}/{condition}/{entry['id']}; success={row['success']}")
        write_json(self.run / f"evaluation/{split}/results.json", rows)
        return rows


def validate_rule(rule):
    """Ensure a rule dict provides non-empty strings for all three DG fields."""
    if not isinstance(rule, dict) or any(not isinstance(rule.get(k), str) or not rule[k].strip() for k in RULE_FIELDS):
        raise ValueError(f"Dynamics must contain nonempty string fields {RULE_FIELDS}")
