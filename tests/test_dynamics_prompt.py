"""Task-local rule injection and cache migration; no live model requests."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gtta.agent import run_episode
from gtta.client import Client
from gtta.io import ROOT, digest, read_json, write_json
from gtta.paper import PaperRun, full_entries
from gtta.pipeline import Pipeline, cache, prepare
from gtta.upstream import (DOMAINS, DYNAMICS_PROMPT_VERSION, dynamics_text,
                           system_prompt, task_dynamics)


def rule(label):
    return {"initial_state": "状态", "action_taken": "probe()",
            "environmental_dynamics": label}


class DynamicsPromptTests(unittest.TestCase):
    def test_initial_config_keys_control_scope_and_order(self):
        rules = {"MathAPI": [rule("stateless")],
                 "GorillaFileSystem": [rule("file1"), rule("file2")],
                 "VehicleControlAPI": [rule("vehicle")]}
        selected = task_dynamics({"VehicleControlAPI": {}, "GorillaFileSystem": {}}, rules)
        self.assertEqual(list(selected), ["VehicleControlAPI", "GorillaFileSystem"])
        expected = (json.dumps(rule("vehicle")) + json.dumps(rule("file1"))
                    + "\n" + json.dumps(rule("file2")))
        self.assertEqual(dynamics_text(selected), expected)
        rendered = system_prompt(["MathAPI", "GorillaFileSystem"], rules,
                                 environments={"GorillaFileSystem": {}})
        self.assertTrue(rendered.endswith(dynamics_text({"GorillaFileSystem": rules["GorillaFileSystem"]}) + "\n"))
        self.assertNotIn("stateless", rendered)
        self.assertNotIn('"vehicle"', rendered)

    def test_zero_applicable_rules_exactly_match_baseline(self):
        classes = ["VehicleControlAPI"]
        baseline = system_prompt(classes)
        for rules in (None, {}, {"VehicleControlAPI": []},
                      {"GorillaFileSystem": [rule("unrelated")]},
                      {"VehicleControlAPI": [], "GorillaFileSystem": [rule("unrelated")]}):
            with self.subTest(rules=rules):
                self.assertEqual(system_prompt(classes, rules, environments={"VehicleControlAPI": {}}), baseline)
        # An explicitly empty initial_config must not fall back to involved_classes.
        self.assertEqual(system_prompt(classes, {"VehicleControlAPI": [rule("excluded")]},
                                       environments={}), baseline)

    def test_exploration_ignores_dynamics(self):
        classes = ["GorillaFileSystem"]
        self.assertEqual(system_prompt(classes, {classes[0]: [rule("unused")]}, exploration=True),
                         system_prompt(classes, exploration=True))

    def test_episode_sends_and_logs_only_applicable_rules_in_both_decoders(self):
        entries = full_entries()
        vehicle = next(r for r in entries if r["involved_classes"] == ["VehicleControlAPI"])
        mixed = next(r for r in entries if set(r["involved_classes"]) != set(r["initial_config"]))
        rules = {c: [rule("probe_" + c)] for c in DOMAINS}
        rules["VehicleControlAPI"] = []
        original = copy.deepcopy(rules)
        for mode in ("official", "flexible"):
            for entry in (vehicle, mixed):
                with self.subTest(mode=mode, task=entry["id"]):
                    requests = []
                    def complete(client, messages, role, tag, **kwargs):
                        requests.append(copy.deepcopy(messages))
                        return "[]"
                    cfg = read_json(ROOT / "configs/local.json")["llm"]
                    with tempfile.TemporaryDirectory() as directory, patch.object(Client, "complete", complete):
                        trajectory = run_episode(entry, Client(cfg, Path(directory) / "requests.jsonl"),
                                                 1, dynamics=rules, decoding={"mode": mode})
                    selected = task_dynamics(entry["initial_config"], rules)
                    self.assertEqual(trajectory["rules"], selected)
                    self.assertEqual(trajectory["rules_sha256"], digest(selected))
                    self.assertEqual(trajectory["source_rules_sha256"], digest(rules))
                    self.assertEqual(trajectory["dynamics_prompt_version"], DYNAMICS_PROMPT_VERSION)
                    for request in requests:
                        self.assertEqual(request[0]["content"], system_prompt(
                            entry["involved_classes"], rules, environments=entry["initial_config"]))
                        for cls in set(DOMAINS) - set(entry["initial_config"]):
                            self.assertNotIn("probe_" + cls, request[0]["content"])
        self.assertEqual(rules, original)

    def test_paper_evaluation_bypasses_legacy_cache_without_fingerprint_checks(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            write_json(root / "config.json", read_json(ROOT / "configs/local.json"))
            run = PaperRun(root / "config.json", root / "run")
            self.assertFalse(run.verify_fingerprints)
            task_id = "model/gtta_filtered/multi_turn_base_50"
            legacy = run.run / f"resilient_v1/flexible/evaluation/{task_id}.json"
            cache(legacy, {}, lambda: {"legacy_global_rules": True})
            fresh = {"task_local_rules": True}
            with patch.object(run, "cached", wraps=run.cached) as cached:
                self.assertEqual(run.task("evaluation", task_id, {}, lambda: fresh), fresh)
            self.assertIn(f"evaluation/{DYNAMICS_PROMPT_VERSION}/", cached.call_args.args[0])
            self.assertEqual(read_json(legacy)["value"], {"legacy_global_rules": True})
            def unexpected_compute():
                self.fail("New evaluation cache should be reusable")
            self.assertEqual(run.task("evaluation", task_id, {}, unexpected_compute), fresh)
            self.assertEqual(run.pipeline_metadata()["dynamics_prompt_version"], DYNAMICS_PROMPT_VERSION)

    def test_dev_test_pipeline_also_bypasses_legacy_evaluation_cache(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            cfg = read_json(ROOT / "configs/gpt_official.json")
            cfg["benchmark"].update(domains=["GorillaFileSystem"], dev_per_domain=1, test_per_domain=1)
            write_json(root / "config.json", cfg)
            prepare(root / "config.json", root / "split.json")
            run = Pipeline(root / "config.json", root / "split.json", root / "run")
            entry = run.entries("dev")[0]
            legacy = run.run / f"evaluation/dev/gtta_filtered/{entry['id']}.json"
            cache(legacy, {}, lambda: {"legacy_global_rules": True})
            trajectory = {"decoded": [[] for _ in entry["question"]], "step_limit_hits": 0}
            rules = {"GorillaFileSystem": []}
            with patch.object(run, "filter", return_value=(rules, rules)), patch(
                    "gtta.pipeline.run_episode", return_value=trajectory) as episode, patch(
                    "gtta.pipeline.grade", return_value={"valid": True}):
                rows = run.evaluate()
            self.assertEqual(episode.call_count, 3)
            self.assertEqual(rows[2]["trajectory"], trajectory)
            self.assertTrue((run.run / f"evaluation/{DYNAMICS_PROMPT_VERSION}/dev/gtta_filtered/{entry['id']}.json").exists())
            self.assertEqual(read_json(legacy)["value"], {"legacy_global_rules": True})


if __name__ == "__main__":
    unittest.main()
