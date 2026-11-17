import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gtta.agent import run_episode
from gtta.client import Client
from gtta.evidence_abc import EvidenceRun, rule_answer, validate_evidence
from gtta.io import ROOT, read_json, write_json
from gtta.paper import ABC_CONDITIONS, exploration_entries
from gtta.resilience import StageError, parse_rule_array

RULE = {"initial_state": "s", "action_taken": "pwd()", "environmental_dynamics": "d"}


class EvidenceExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(redirect_stdout(io.StringIO()))
        self.run = EvidenceRun(ROOT / "configs/qwen35_9b_dg_abc.json", Path(tmp) / "run")
        self.entry = next(item for item in exploration_entries()
                          if item["involved_classes"] == ["GorillaFileSystem"])
        self.domain = self.entry["involved_classes"][0]
        self.enterContext(patch("gtta.paper.exploration_entries", return_value=[self.entry]))
        self.enterContext(patch("gtta.evidence_abc.exploration_entries", return_value=[self.entry]))
        self.enterContext(patch("gtta.paper.coverage", return_value=self.run.coverage))
        self.complete = self.enterContext(patch.object(Client, "complete"))
        self.assertEqual(self.run.coverage["evaluation_episodes"], 600)

    def fixture_model(self, messages, role, tag, **kwargs):
        if role == "policy":
            outputs = {"step0": "A test parameter is missing.", "step1": "[pwd()]", "step2": "###STOP"}
            return outputs[tag.rsplit("/", 1)[-1]]
        data = json.loads(messages[1]["content"])
        if role == "extract":
            source, observation = next(iter(data["observations"].items()))
            if not tag.endswith("/repair"):
                source = "invented"
            return json.dumps([{**RULE, "evidence": [{"source_id": source, "quote": observation["feedback"]}]}])
        raw_id = next(iter(data["candidate_rules"]))
        return json.dumps([{"decision": "keep", "reason": "fixture", "source_rule_ids": [raw_id],
                            "rule": {**RULE, "environmental_dynamics": "shorter"}}])

    def test_freeze_and_full_three_way_evaluation(self):
        self.complete.side_effect = self.fixture_model
        self.run.freeze()
        calls = [call.args[2] for call in self.complete.call_args_list]
        self.assertEqual(sum(tag.endswith("/repair") for tag in calls), 1)
        self.assertTrue(any(tag.endswith("/step1") for tag in calls))
        a, b, c = ABC_CONDITIONS
        order = []

        def episode(entry, policy, *, dynamics):
            condition = self.run.current_tag.split("/")[2]
            order.append(condition)
            seen = {a: None, b: "d", c: "shorter"}[condition]
            self.assertEqual(dynamics[self.domain][0]["environmental_dynamics"] if dynamics else None, seen)
            return {"id": entry["id"], "result": []}

        self.complete.reset_mock()
        with patch.object(self.run, "episode", side_effect=episode), patch(
            "gtta.paper.score", side_effect=lambda *_: (
                {"valid": True} if order[-1] == c else {"valid": False, "error_type": "fixture"}
            )
        ):
            report = self.run.evaluate(self.run.cfg["policies"])
        self.complete.assert_not_called()
        self.assertTrue(report["empirical_complete"])
        self.assertEqual(order[:9], [a, b, c, b, c, a, c, a, b])
        self.assertEqual(report["paired"]["C-B"]["improved"], 200)
        self.assertEqual(len(order), 600)

        path = self.run.run / "environment_dynamics.raw.json"
        write_json(path, {})
        with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
            self.run.evaluate(self.run.cfg["policies"])

    def test_no_feedback_reminder_is_bounded_and_cannot_create_rules(self):
        self.complete.return_value = "No parameter was supplied."
        trajectory = run_episode(self.entry, self.run.client, 1, exploration=True,
                                 decoding=self.run.decoding, improve_exploration=True)
        self.assertEqual(self.complete.call_count, 1)
        self.assertNotIn("exploration_reminder", trajectory["turns"][0]["steps"][0])
        self.complete.reset_mock()
        self.assertEqual(self.run.extract()[self.domain], [])
        self.assertEqual([call.args[1] for call in self.complete.call_args_list], ["policy", "policy"])
        status = self.run.audit.data["stages"]["extraction"][self.entry["id"]]
        self.assertEqual(status["status"], "no_evidence")

    def test_invalid_filter_never_freezes(self):
        def response(messages, role, tag, **kwargs):
            if role == "filter":
                return "[]"
            return self.fixture_model(messages, role, tag, **kwargs)
        self.complete.side_effect = response
        with self.assertRaisesRegex(ValueError, "Technical failures"):
            self.run.freeze()
        self.assertFalse((self.run.run / "evaluation.freeze.json").exists())
        decisions = read_json(self.run.run / "rules.filtered.evidence.json")
        self.assertIsNone(decisions[self.domain])
        filter_calls = [call.args[2] for call in self.complete.call_args_list if call.args[1] == "filter"]
        self.assertEqual(filter_calls, [f"filter/{self.domain}/batch1", f"filter/{self.domain}/batch1/repair"])

    def test_thinking_prefix_and_feedback_alias(self):
        raw = 'Thinking Process:\n```json\n[]\n```\n</think>\n[{"text":"</think>"}]'
        answer = rule_answer(raw)
        self.assertEqual(parse_rule_array(answer), [{"text": "</think>"}])
        self.assertEqual(rule_answer(answer), answer)
        observed = {"obs": {"feedback": "Observed feedback"}}
        rule = {**RULE, "evidence": [{"source_id": "obs", "feedback": "Observed"}]}
        self.assertEqual(validate_evidence([rule], observed)[0]["evidence"][0]["quote"], "Observed")
        with self.assertRaises(StageError):
            validate_evidence([{**rule, "evidence": [{"source_id": "obs", "feedback": "Invented"}]}],
                              observed)

    def test_filter_splits_incomplete_batch_and_maps_back_original_ids(self):
        evidence = [{"source_id": "obs", "quote": "observed"}]
        candidates = {f"episode/rule{i}": {**RULE, "evidence": evidence} for i in range(8)}
        inputs = {"candidates": candidates, "tools": [],
                  "cited_observations": {"obs": {"call": "pwd()", "feedback": "observed"}}}

        def response(messages, role, tag, **kwargs):
            ids = list(json.loads(messages[1]["content"])["candidate_rules"])
            self.assertLessEqual(len(ids), 6)
            if len(ids) == 6:
                ids.pop()
            return json.dumps([{"decision": "drop", "source_rule_ids": ids, "reason": "Fixture"}])

        self.complete.side_effect = response
        result = self.run.filter_domain(self.domain, inputs)
        self.assertEqual([key for row in result for key in row["source_rule_ids"]], list(candidates))
        tags = [call.args[2].split("/")[-1] for call in self.complete.call_args_list]
        self.assertEqual(tags, ["batch1", "repair", "batch1-a", "batch1-b", "batch2"])
