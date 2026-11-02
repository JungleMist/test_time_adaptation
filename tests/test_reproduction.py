import copy
import io
import json
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gtta import cli

from gtta.agent import interaction_text, run_episode
from gtta.client import Client, ModelError
from gtta.io import ROOT, digest, json_array, read_json, read_jsonl, write_json
from gtta.offline import FixtureClient, offline_check
from gtta.pipeline import Pipeline, RunIdentityError, cache, make_split, prepare
from gtta.report import summarize
from gtta.upstream import BFCL, Environment, decode_calls, docs_for, grade, system_prompt, utils


class PipelineFixtureClient:
    """Scripted model for integration tests; output must never be a research result."""
    def __init__(self, empty_rules=False):
        self.calls = []
        self.empty_rules = empty_rules

    def complete(self, messages, role, tag, max_tokens=None, allow_empty=False):
        self.calls.append((role, tag, copy.deepcopy(messages)))
        if role == "goals":
            return json.dumps(["Probe current-directory reporting and touch path handling."])
        if role == "policy":
            if tag.startswith("evaluate/"):
                return "[]"
            return ["[pwd()]", "[touch(file_name='nested/probe.txt')]", "###STOP"][int(tag.rsplit("step", 1)[1])]
        if role == "extract":
            return json.dumps([{"initial_state": "A directory is active.",
                                "action_taken": "touch(file_name='nested/probe.txt')",
                                "environmental_dynamics": "Path separators are rejected in file names."}])
        if role == "filter":
            if self.empty_rules:
                return "[]"
            payload = json.loads(messages[1]["content"].split("Dynamics: ", 1)[1])
            return json.dumps([{**{k: v for k, v in payload[0].items() if k != "rule_id"},
                                "source_rule_ids": [payload[0]["rule_id"]]}])
        raise AssertionError(role)


class OfficialAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_json(ROOT / "configs/deepseek_smoke.json")
        cls.split = make_split(cls.config)
        cls.dev = {r["id"]: r for r in read_jsonl(BFCL / "data/BFCL_v3_multi_turn_base_val.json")}
        cls.references = {r["id"]: r["ground_truth"] for r in read_jsonl(BFCL / "data/possible_answer/BFCL_v3_multi_turn_base_val.json")}

    def test_official_ground_truth_round_trip_all_selected_dev(self):
        for task_id in self.split["dev_ids"]:
            with self.subTest(task_id=task_id):
                reference = self.references[task_id]
                self.assertTrue(grade(self.dev[task_id], [[turn] for turn in reference], reference)["valid"])
                self.assertTrue(grade(self.dev[task_id], [[turn] for turn in reference], reference)["valid"])
        self.assertFalse(any(k.startswith("grade_") for k in vars(utils())))

    def test_empty_policy_fails_official_checker(self):
        task_id = self.split["dev_ids"][0]
        reference = self.references[task_id]
        self.assertFalse(grade(self.dev[task_id], [[] for _ in reference], reference)["valid"])

    def test_empty_content_policy_returns_and_other_roles_retry(self):
        cfg = read_json(ROOT / "configs/deepseek_smoke.json")["llm"]
        empty = json.dumps({"model": "x", "id": "r", "choices": [
            {"message": {"content": ""}, "finish_reason": "stop"}], "usage": {}}).encode()
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-secret"}):
            ledger = Path(directory) / "requests.jsonl"
            with patch("urllib.request.OpenerDirector.open", side_effect=lambda *a, **k: io.BytesIO(empty)):
                client = Client(cfg, ledger)
                # Policy receives "" and lets the official decode failure end the turn.
                self.assertEqual(client.complete([{"role": "user", "content": "OK"}], "policy", "t", allow_empty=True), "")
                self.assertEqual(len(read_jsonl(ledger)), 1)
                # Other roles retry empty responses, then fail without fabrication.
                with patch("time.sleep"), self.assertRaisesRegex(ModelError, "Empty model response"):
                    client.complete([{"role": "user", "content": "OK"}], "extract", "t2")
                self.assertEqual(len(read_jsonl(ledger)), 4)
                for record in read_jsonl(ledger):
                    self.assertEqual(record["status"], "ok")

    def test_task_environment_isolation(self):
        entry = self.dev[self.split["bootstrap_dev_ids"]["GorillaFileSystem"]]
        original = copy.deepcopy(entry)
        with Environment(entry) as first:
            initial = first.state()
            first.execute(["touch(file_name='gtta_isolation_probe.txt')"])
            with Environment(entry) as second:
                self.assertEqual(second.state(), initial)
                self.assertNotEqual(first.state(), initial)
        self.assertEqual(entry, original)
        self.assertFalse(any(k.startswith("gtta_") and k.endswith("_instance") for k in vars(utils())))

    def test_split_is_deterministic_disjoint_and_domain_stratified(self):
        self.assertEqual(self.split, make_split(self.config))
        self.assertFalse(set(self.split["dev_ids"]) & set(self.split["test_ids"]))
        self.assertEqual(len(self.split["dev_ids"]), 4)
        self.assertEqual(len(self.split["test_ids"]), 10)

    def test_decoder_matches_official_prompting_semantics(self):
        # Bracket completion, backtick stripping and keyword rendering follow the
        # official default_decode_execute_prompting exactly.
        self.assertEqual(decode_calls("[pwd()]"), ["pwd()"])
        self.assertEqual(decode_calls("[touch(file_name='hello.txt'), pwd()]"),
                         ["touch(file_name='hello.txt')", "pwd()"])
        self.assertEqual(decode_calls("touch(file_name='a.txt')"), ["touch(file_name='a.txt')"])
        self.assertEqual(decode_calls("`[pwd()]`"), ["pwd()"])
        # Dotted names, arithmetic arguments and undocumented calls decode
        # successfully and are left to the official executor, as upstream.
        self.assertEqual(decode_calls("[instance.method(count=1+2)]"), ["instance.method(count=3)"])
        self.assertEqual(decode_calls("[undocumented(x='v')]"), ["undocumented(x='v')"])
        self.assertEqual(decode_calls("[touch(file_name=str(1))]"), ["touch(file_name='str(1)')"])
        for text in ["[]", "[1, 2]", "[x for x in []]", "[pwd", "Prose before [pwd()]"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                decode_calls(text)

    def test_official_prompt_and_empty_dynamics_are_renderable(self):
        self.assertEqual(system_prompt(["GorillaFileSystem"], {"GorillaFileSystem": []}),
                         system_prompt(["GorillaFileSystem"]))
        self.assertNotIn("environmental dynamics", system_prompt(["GorillaFileSystem"]))

    def test_json_array_tolerates_fences_and_trailing_commentary(self):
        self.assertEqual(json_array('["a", "b"]'), ["a", "b"])
        self.assertEqual(json_array('```json\n["a"]\n```'), ["a"])
        self.assertEqual(json_array('```json\n["a"]\n```\nHere is what I kept and why.'), ["a"])
        self.assertEqual(json_array('Sure!\n[1, 2]\nLet me know.'), [1, 2])
        # Single-line fences, with or without a language tag, previously raised IndexError.
        self.assertEqual(json_array('```["a"]```'), ["a"])
        self.assertEqual(json_array('```json [{"k": 1}] ```'), [{"k": 1}])
        for text in ["```", "``````", "```json```"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                json_array(text)
        with self.assertRaises(ValueError):
            json_array("No array here at all.")
        with self.assertRaises(ValueError):
            json_array('{"object": true}')

    def test_real_environment_fixture_and_no_privileged_state_in_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            result = offline_check(folder)
            trajectory = read_json(folder / "trajectory.fixture.json")
            self.assertFalse(result["empirical_baseline_complete"])
            self.assertNotIn("diagnostic", interaction_text(trajectory))
            self.assertFalse(any("state_before_diagnostic" in m["content"] for m in trajectory["messages"]))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = read_json(ROOT / "configs/deepseek_smoke.json")
        self.config["benchmark"].update(domains=["GorillaFileSystem"], dev_per_domain=1, test_per_domain=1)
        self.config["adaptation"].update(goals_per_domain=1, max_steps=4)
        self.config_path = self.folder / "config.json"
        self.split_path = self.folder / "split.json"
        write_json(self.config_path, self.config)
        prepare(self.config_path, self.split_path)
        self.client = PipelineFixtureClient()
        self.pipeline = Pipeline(self.config_path, self.split_path, self.folder / "run", self.client, verify_fingerprints=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_fixture_pipeline_provenance_resume_and_paired_scoring(self):
        with redirect_stdout(io.StringIO()):
            raw, filtered = self.pipeline.filter()
            calls = len(self.client.calls)
            self.assertEqual((raw, filtered), self.pipeline.filter())
            self.assertEqual(calls, len(self.client.calls))
            rows = self.pipeline.evaluate()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not r["success"] for r in rows))
        evidence = read_json(self.pipeline.run / "rules.raw.evidence.json")
        self.assertTrue(evidence[0]["action_observed"])
        self.assertEqual(evidence[0]["evidence"][0]["step"], 1)
        filtered_evidence = read_json(self.pipeline.run / "rules.filtered.evidence.json")
        self.assertEqual(filtered_evidence[0]["source_rule_ids"], [evidence[0]["rule_id"]])
        for role, _, messages in self.client.calls:
            self.assertNotIn("ground_truth", json.dumps(messages))
            self.assertNotIn("state_before_diagnostic", json.dumps(messages))
        summary = summarize(self.pipeline.run)
        self.assertEqual(summary["conditions"]["gtta_filtered"]["task_success_rate"], 0)
        self.assertIsNone(summary["cost"]["prompt_tokens"])
        self.assertTrue((self.pipeline.run / "report.dev.md").exists())

    def test_test_inference_is_blocked_before_freeze(self):
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "requires `freeze`"):
            self.pipeline.evaluate("test")
        self.assertFalse(any(tag.startswith("evaluate/test") for _, tag, _ in self.client.calls))

    def test_frozen_test_evaluation_and_tampered_lock(self):
        with redirect_stdout(io.StringIO()):
            self.pipeline.evaluate("dev")
            self.pipeline.freeze()
            self.assertEqual(len(self.pipeline.evaluate("test")), 3)
        lock_path = self.pipeline.run / "test.freeze.json"
        lock = read_json(lock_path)
        lock["artifacts"]["environment_dynamics.raw.json"] = "tampered"
        write_json(lock_path, lock)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
            self.pipeline.evaluate("test")

    def test_empty_filter_is_valid_ablation(self):
        self.pipeline.client = PipelineFixtureClient(empty_rules=True)
        with redirect_stdout(io.StringIO()):
            _, filtered = self.pipeline.filter()
            rows = self.pipeline.evaluate()
        self.assertEqual(filtered, {"GorillaFileSystem": []})
        self.assertEqual(rows[2]["trajectory"]["rules"], filtered)

    def test_no_interaction_cannot_produce_extracted_knowledge(self):
        base = self.client.complete
        def stop_without_action(messages, role, tag, max_tokens=None, allow_empty=False):
            if role == "policy":
                return "[]"
            return base(messages, role, tag, max_tokens)
        self.client.complete = stop_without_action
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "No observed tool interaction"):
            self.pipeline.extract()
        self.assertFalse(any(role == "extract" for role, _, _ in self.client.calls))

    def test_cache_rejects_modified_value_and_inputs(self):
        path = self.folder / "cache.json"
        cache(path, 1, lambda: ["original"])
        with self.assertRaisesRegex(ValueError, "Stale/modified"):
            cache(path, 2, lambda: ["new"], verify_fingerprints=True)
        value = read_json(path)
        value["value"] = ["tampered"]
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, "Stale/modified"):
            cache(path, 1, lambda: ["new"], verify_fingerprints=True)

    def test_run_identity_rejects_model_change(self):
        self.config["llm"]["models"]["policy"] = "different"
        write_json(self.config_path, self.config)
        with self.assertRaisesRegex(RunIdentityError, "inputs/code have changed"):
            Pipeline(self.config_path, self.split_path, self.pipeline.run, self.client, verify_fingerprints=True)

    def run_cli(self, *argv):
        args = ["gtta", *argv, "--verify-fingerprints", "--config", str(self.config_path), "--split-file", str(self.split_path),
                "--run-dir", str(self.pipeline.run)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            cli.main()

    def test_cli_does_not_write_last_error_into_run_with_different_identity(self):
        self.config["llm"]["models"]["policy"] = "different"
        write_json(self.config_path, self.config)
        with self.assertRaises(SystemExit):
            self.run_cli("filter")
        self.assertFalse((self.pipeline.run / "last_error.json").exists())

    def test_cli_records_frozen_artifact_failure_in_same_run(self):
        # Formerly skipped because the message contains "changed".
        with redirect_stdout(io.StringIO()):
            self.pipeline.evaluate("dev")
            self.pipeline.freeze()
        lock_path = self.pipeline.run / "test.freeze.json"
        lock = read_json(lock_path)
        lock["artifacts"]["environment_dynamics.raw.json"] = "tampered"
        write_json(lock_path, lock)
        with self.assertRaises(SystemExit):
            self.run_cli("evaluate", "--split", "test")
        status = read_json(self.pipeline.run / "last_error.json")
        self.assertEqual((status["status"], status["error_type"]), ("failed", "ValueError"))
        self.assertIn("Frozen artifact changed", status["error"])

    def test_cli_records_unexpected_failure_and_keeps_traceback(self):
        with patch("gtta.cli.Pipeline", side_effect=KeyError("missing")), self.assertRaises(KeyError):
            self.run_cli("filter")
        status = read_json(self.pipeline.run / "last_error.json")
        self.assertEqual((status["status"], status["error_type"]), ("crashed", "KeyError"))

    def test_stop_and_step_budget_are_explicit(self):
        entry = self.pipeline.entries("dev")[0]
        class Endless:
            def complete(self, *args, **kwargs):
                return "[pwd()]"
        log = run_episode(entry, Endless(), 2)
        self.assertEqual(log["step_limit_hits"], 1)
        self.assertEqual(log["tool_calls"], 2)

    def test_stop_marker_follows_official_loop_semantics(self):
        # Official loop: "###STOP" as a substring, checked only from the second
        # step on and before decoding; at step 0 it is simply undecodable.
        entry = self.pipeline.entries("dev")[0]
        class Scripted:
            def __init__(self, replies):
                self.replies = list(replies)
            def complete(self, *args, **kwargs):
                return self.replies.pop(0) if self.replies else "[pwd()]"
        first_step = run_episode(entry, Scripted(["###STOP"]), 4)
        self.assertEqual(first_step["turns"][0]["stop_reason"], "decode_error")
        later_step = run_episode(entry, Scripted(["[pwd()]", "done exploring ###STOP"]), 4)
        self.assertEqual(later_step["turns"][0]["stop_reason"], "model_stop")
        self.assertEqual(len(later_step["decoded"][0]), 1)
        self.assertNotIn("calls", later_step["turns"][0]["steps"][1])


class ClientTests(unittest.TestCase):
    def test_http401_is_recorded_once_without_secret_or_fabricated_usage(self):
        cfg = read_json(ROOT / "configs/deepseek_smoke.json")["llm"]
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"DEEPSEEK_API_KEY": "private-test-secret"}):
            ledger = Path(directory) / "requests.jsonl"
            client = Client(cfg, ledger)
            with patch("urllib.request.OpenerDirector.open", side_effect=urllib.error.HTTPError(cfg["base_url"], 401, "Unauthorized", {}, None)), self.assertRaisesRegex(ModelError, "HTTP 401"):
                client.complete([{"role": "user", "content": "OK"}], "policy", "doctor")
            records = read_jsonl(ledger)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["http_status"], 401)
            self.assertNotIn("private-test-secret", ledger.read_text())
            self.assertNotIn("usage", records[0])

    def test_failed_requests_count_towards_budget(self):
        cfg = read_json(ROOT / "configs/deepseek_smoke.json")["llm"]
        cfg["max_requests"] = 1
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-secret"}):
            client = Client(cfg, Path(directory) / "requests.jsonl")
            with patch("urllib.request.OpenerDirector.open", side_effect=urllib.error.HTTPError(cfg["base_url"], 503, "Unavailable", {}, None)):
                with patch("time.sleep"), self.assertRaisesRegex(ModelError, "budget"):
                    client.complete([{"role": "user", "content": "OK"}], "policy", "doctor")
            self.assertEqual(client.total_requests, 1)

    def test_role_sampling_overrides_and_omissions(self):
        cfg = read_json(ROOT / "configs/gpt_official.json")["llm"]
        payloads = []
        def fake_open(req, timeout=None):
            payloads.append(json.loads(req.data))
            return io.BytesIO(json.dumps({"model": "x", "id": "r", "choices": [
                {"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}).encode())
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret"}):
            ledger = Path(directory) / "requests.jsonl"
            client = Client(cfg, ledger)
            with patch("urllib.request.OpenerDirector.open", side_effect=fake_open):
                for role in ("goals", "policy", "filter"):
                    client.complete([{"role": "user", "content": "OK"}], role, "doctor")
            records = read_jsonl(ledger)
        self.assertEqual(payloads[0]["temperature"], 1.0)
        self.assertEqual(payloads[0]["top_p"], 0.95)
        self.assertNotIn("max_tokens", payloads[0])
        self.assertEqual(payloads[1]["temperature"], 0.001)
        self.assertNotIn("top_p", payloads[1])
        self.assertNotIn("temperature", payloads[2])
        self.assertEqual(records[0]["sampling"], {"temperature": 1.0, "top_p": 0.95})
        self.assertIsNone(records[0]["max_tokens"])


if __name__ == "__main__":
    unittest.main()
