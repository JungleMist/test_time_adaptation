"""Offline checks against actual pinned upstream code; no paid model calls."""
import ast
import copy
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gtta.io import ROOT, digest, read_json, read_jsonl
from gtta.paper import (GPT, PaperRun, coverage, exploration_entries, flags,
                        format_interaction, full_entries, jsonable, official_episode, score)
from gtta.pipeline import cache
from gtta.client import ModelError
from gtta.upstream import BFCL, DOMAINS, ensure_upstream, isolated_grading, system_prompt, utils

HAS_HANDLER_DEPS = all(importlib.util.find_spec(p) for p in ("openai", "overrides", "tree_sitter", "tenacity", "mpmath"))


class PaperCoverageTests(unittest.TestCase):
    def test_mixed_state_keys_survive_cache_round_trip(self):
        raw = {"inference_log": [({"orders": {12345: {"quantity": 1},
                                               "new_order": {"quantity": 2}}},)]}
        record = jsonable(raw)
        self.assertIn(12345, raw["inference_log"][0][0]["orders"])
        self.assertEqual(record["inference_log"][0][0]["orders"]["12345"], {"quantity": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            self.assertEqual(cache(path, "inputs", lambda: record), record)
            persisted = read_json(path)
            self.assertEqual(persisted["value_sha256"], digest(persisted["value"]))
            def unexpected_compute():
                self.fail("Cache hit must not repeat inference")
            self.assertEqual(cache(path, "inputs", unexpected_compute), record)

    def test_normalized_key_collision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON object key"):
            jsonable({"orders": {1: "first", "1": "second"}})

    def test_complete_main_category_and_published_goals(self):
        cov = coverage()
        self.assertEqual(cov["tasks_per_condition"], 200)
        self.assertEqual(cov["mixed_domain_tasks"], 135)
        self.assertEqual(cov["pure_domain_tasks"], 65)
        self.assertEqual(cov["evaluation_episodes"], 800)
        self.assertEqual(cov["exploration_per_domain"], {c: 10 for c in DOMAINS})
        self.assertEqual(len(DOMAINS), 8)
        # Replay the checked-in inputs, including their unwrapped notebook scenarios.
        travel = next(r for r in exploration_entries() if r["involved_classes"] == ["TravelAPI"])
        self.assertNotIn("TravelAPI", travel["initial_config"])

    def test_flags_are_restored(self):
        with patch.dict(os.environ, {"USE_EXPLORATION_PROMPT": "old", "PA_STEPS": "5"}):
            with flags(exploration=True):
                self.assertEqual(os.environ["USE_EXPLORATION_PROMPT"], "True")
                self.assertEqual(os.environ["PA_STEPS"], "0")
            self.assertEqual(os.environ["USE_EXPLORATION_PROMPT"], "old")
            self.assertEqual(os.environ["PA_STEPS"], "5")

    def test_extraction_formatter_matches_notebook_function(self):
        notebook = read_json(BFCL / "notebooks/extract_dynamics.ipynb")
        source = "".join(notebook["cells"][1]["source"])
        tree = ast.parse(source)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "format_interaction_log")
        namespace = {"re": re}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_notebook", "exec"), namespace)
        record = {"id": "multi_turn_math_api_0", "inference_log": [[], {
            "begin_of_turn_query": [{"role": "system", "content": "docs"}, {"role": "user", "content": "Goal: probe"}],
            "step_0": [{"content": "[add(a=1,b=2)]"}, {"content": "decoded"}, {"content": "3"}],
            "step_1": [{"content": "bad"}, {"content": "error"}], "step_2": []}]}
        expected = namespace["format_interaction_log"]({"math_api": [record]}, "math_api", 0)
        self.assertEqual(format_interaction(record, "math_api"), expected)


@unittest.skipUnless(HAS_HANDLER_DEPS, "Run with .venv-paper/bin/python for pinned handler imports")
class OfficialPaperLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_upstream()
        from bfcl.model_handler.api_inference.openai import OpenAIHandler
        cls.handler_class = OpenAIHandler

    def handler(self, outputs):
        from openai.types.chat import ChatCompletion
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-fixture-not-a-real-key"}, clear=True), flags():
            handler = self.handler_class(GPT, temperature=0)
        outputs = iter(outputs)
        self.requests = []

        def create(**kwargs):
            self.requests.append(copy.deepcopy(kwargs))
            return ChatCompletion.model_validate({"id": "offline", "created": 0, "model": GPT,
                "object": "chat.completion", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": next(outputs)}}]})
        handler.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return handler

    def entry(self):
        return copy.deepcopy(next(r for r in exploration_entries() if r["involved_classes"] == ["GorillaFileSystem"]))

    def test_original_loop_executes_21_steps_and_uses_official_scoring(self):
        handler = self.handler(["[pwd()]"] * 21)
        entry = self.entry()
        with redirect_stdout(io.StringIO()):
            record = official_episode(entry, handler)
        self.assertEqual(len(self.requests), 21)
        self.assertEqual(len(record["result"][0]), 21)
        self.assertTrue(score(record, entry, [["pwd()"]], handler.decode_execute)["valid"])
        self.assertIn("Python 3 syntax", self.requests[0]["messages"][0]["content"])
        self.assertTrue(all(r["temperature"] == 0 for r in self.requests))
        self.assertFalse(any(k.startswith("paper_") for k in vars(utils())))

    def test_stop_marker_only_special_in_exploration(self):
        handler = self.handler(["[pwd()]", "[touch(file_name='###STOP')]", "[]"])
        with redirect_stdout(io.StringIO()):
            record = official_episode(self.entry(), handler, exploration=False)
        self.assertEqual(len(self.requests), 3)
        self.assertIn("###STOP", record["result"][0][1])
        handler = self.handler(["[pwd()]", "[touch(file_name='###STOP')]"])
        with redirect_stdout(io.StringIO()):
            record = official_episode(self.entry(), handler, exploration=True)
        self.assertEqual(len(record["result"][0]), 1)

    def test_multidomain_dynamics_use_official_serialization(self):
        entry = next(r for r in full_entries() if len(r["initial_config"]) > 1)
        dynamics = {c: [{"initial_state": "状态", "action_taken": "a", "environmental_dynamics": f"probe_{c}_{i}"}
                        for i in range(2)] for c in DOMAINS}
        handler = self.handler(["[]"] * len(entry["question"]))
        with redirect_stdout(io.StringIO()):
            official_episode(entry, handler, dynamics=dynamics)
        system = self.requests[0]["messages"][0]["content"]
        for c in entry["initial_config"]:
            self.assertIn("probe_" + c, system)
        for c in set(DOMAINS) - set(entry["initial_config"]):
            self.assertNotIn("probe_" + c, system)
        # Compare against a request produced by the actual pinned handler,
        # including its missing newline between domains and ASCII escaping.
        local = system_prompt(entry["involved_classes"], dynamics, environments=entry["initial_config"])
        marker = "Here is a list of environmental dynamics"
        self.assertEqual(local.split(marker, 1)[1], system.split(marker, 1)[1])

    def test_all_200_reference_trajectories_pass_official_checker(self):
        from bfcl.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
        labels = {r["id"]: r["ground_truth"] for r in read_jsonl(BFCL / "data/possible_answer/BFCL_v3_multi_turn_base.json")}
        for entry in full_entries():
            reference = labels[entry["id"]]
            with self.subTest(task=entry["id"]):
                # Ground truth is already executable, not a policy response. Passing it
                # through the policy decoder would drop its positional arguments.
                with isolated_grading() as namespace:
                    result = multi_turn_checker([[turn] if turn else [] for turn in reference], reference,
                                                copy.deepcopy(entry), "multi_turn_base", namespace)
                self.assertTrue(result["valid"])

    def test_scoring_matches_original_eval_runner_on_all_200_encoded_references(self):
        from bfcl.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
        from bfcl.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response
        labels = read_jsonl(BFCL / "data/possible_answer/BFCL_v3_multi_turn_base.json")
        entries = full_entries()
        handler = self.handler([])
        records = [{"id": entry["id"], "result": [["[" + ", ".join(turn) + "]"] for turn in label["ground_truth"]]}
                   for entry, label in zip(entries, labels)]
        expected = [score(record, entry, label["ground_truth"], handler.decode_execute)["valid"]
                    for record, entry, label in zip(records, entries, labels)]
        source = (BFCL / "bfcl/eval_checker/eval_runner.py").read_text()
        fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "multi_turn_runner")
        saved = []
        namespace = {"multi_turn_checker": multi_turn_checker, "VERSION_PREFIX": "BFCL_v3",
                     "is_empty_execute_response": is_empty_execute_response,
                     "write_list_of_dicts_to_file": lambda name, rows, directory: saved.extend(rows)}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_eval_runner", "exec"), namespace)
        with isolated_grading() as model_namespace:
            accuracy, count = namespace["multi_turn_runner"](handler, records, copy.deepcopy(entries), labels,
                                                              model_namespace, "multi_turn_base", Path("/unused"))
        failed = {row["id"] for row in saved[1:]}
        self.assertEqual(expected, [r["id"] not in failed for r in records])
        self.assertEqual(count, 200)
        self.assertEqual(accuracy, sum(expected) / 200)

    def test_all_80_published_exploration_initial_states_execute(self):
        for entry in exploration_entries():
            handler = self.handler(["[]"])
            with self.subTest(task=entry["id"]), redirect_stdout(io.StringIO()):
                record = official_episode(entry, handler, exploration=True)
                self.assertEqual(record["id"], entry["id"])
                format_interaction(record, DOMAINS[entry["involved_classes"][0]])

    def test_preflight_and_empty_report_do_not_call_models(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {}, clear=True):
                run = PaperRun(ROOT / "configs/bfcl_paper_dg.json", Path(directory) / "run")
                self.assertIn("OPENAI_API_KEY is not configured in this process", run.check()["blockers"])
                self.assertFalse(run.report()["empirical_complete"])
                self.assertFalse(run.ledger.exists())

    def test_blank_api_templates_cannot_fall_back_to_live_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            run = PaperRun(ROOT / "configs/bfcl_paper_dg.json", Path(directory) / "run")
            with self.assertRaisesRegex(ModelError, "llm.base_url is blank"):
                run.handler(GPT)
            with self.assertRaisesRegex(ModelError, "qwen.base_url is blank"):
                run.handler("Qwen/Qwen2.5-14B-Instruct")
            self.assertFalse(run.ledger.exists())

    def test_filter_uses_unmodified_notebook_prompt_without_provenance_extension(self):
        from gtta.upstream import prompt
        with tempfile.TemporaryDirectory() as directory:
            run = PaperRun(ROOT / "configs/bfcl_paper_dg.json", Path(directory) / "run")
            raw = {c: [{"initial_state": "s", "action_taken": "a", "environmental_dynamics": "d"}] for c in DOMAINS}
            calls = []
            def complete(messages, role, tag):
                calls.append(messages)
                return json.dumps(raw[tag.split("/")[1]])
            with patch.object(run, "extract", return_value=raw), patch.object(run.client, "complete", side_effect=complete):
                self.assertEqual(run.filter(), raw)
            self.assertEqual(len(calls), 8)
            for messages in calls:
                self.assertEqual(messages[0]["content"], prompt("filter_env_dynamics.txt"))
                self.assertNotIn("source_rule_ids", messages[1]["content"])

    @unittest.skipUnless(importlib.util.find_spec("requests"), "Official QwenHandler requires requests")
    def test_qwen_uses_original_completions_prompt_and_token_budget(self):
        from openai.types import Completion
        from bfcl.model_handler.local_inference.qwen import QwenHandler
        with patch.dict(os.environ, {}, clear=True), flags():
            handler = QwenHandler("Qwen/Qwen2.5-14B-Instruct", temperature=0)
        outputs = iter(["[pwd()]", "[]"])
        requests = []
        def create(**kwargs):
            requests.append(kwargs)
            return Completion.model_validate({"id": "offline", "created": 0, "model": handler.model_path_or_id,
                "object": "text_completion", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "choices": [{"index": 0, "finish_reason": "stop", "text": next(outputs), "logprobs": None}]})
        handler.model_path_or_id = "Qwen/Qwen2.5-14B-Instruct"
        handler.tokenizer = SimpleNamespace(tokenize=lambda text: text.split())
        handler.max_context_length = 32768
        handler.client = SimpleNamespace(completions=SimpleNamespace(create=create))
        with redirect_stdout(io.StringIO()):
            official_episode(self.entry(), handler)
        self.assertEqual(len(requests), 2)
        self.assertIn("<|im_start|>tool\n", requests[1]["prompt"])
        self.assertTrue(all(r["max_tokens"] == 4096 and r["temperature"] == 0 for r in requests))


if __name__ == "__main__":
    unittest.main()
