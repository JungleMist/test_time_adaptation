"""Failure injection for the full DG entrypoint; all model calls are fixtures."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gtta.client import Client, ModelError
from gtta.io import ROOT, read_json, write_json
from gtta.paper import PaperRun, exploration_entries, full_entries, score
from gtta.resilience import StageError, observed_interaction, parse_rules
from gtta.upstream import DOMAINS

RULE = {"initial_state": "s", "action_taken": "a", "environmental_dynamics": "d"}


def observed(entry, evidence=True):
    step = [{"role": "assistant", "content": "[pwd()]" if evidence else "[pwd]"},
            {"role": "handler_log", "content": "decoded"}]
    if evidence:
        step += [{"role": "tool", "content": "/"}, {"role": "tool", "content": "second response"}]
    return {"id": entry["id"], "result": [["[pwd()]"]], "inference_log": [
        [{"role": "state_info", "content": "PRIVILEGED_STATE"}],
        {"begin_of_turn_query": entry["question"][0], "step_0": step}]}


class PaperResilienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        cfg = copy.deepcopy(read_json(ROOT / "configs/local.json"))
        cfg["llm"]["base_url"] = "http://offline.invalid/v1"
        write_json(self.root / "config.json", cfg)
        self.run = PaperRun(self.root / "config.json", self.root / "run")
        self.entries = [r for r in exploration_entries() if r["involved_classes"] == ["GorillaFileSystem"]]

    def tearDown(self):
        self.temp.cleanup()

    def test_rules_parse_wrappers_and_reject_errors_without_inner_array_salvage(self):
        encoded = json.dumps([RULE])
        self.assertEqual(parse_rules('```json\n' + encoded + '\n```\nNotes: []'), [RULE])
        self.assertEqual(parse_rules('Rules:\n' + encoded + '\nNotes contain [] examples.'), [RULE])
        self.assertEqual(parse_rules('[]'), [])
        for text in ('{"error":"Incomplete log; examples [ls()] and []"}',
                     '[{"initial_state": "x", "nested": []}',
                     '[{"initial_state": "x"}]', '["not a rule"]',
                     encoded + '\n[]', '```json\n[]\n```\n```json\n[]\n```',
                     '[{"initial_state":"s","initial_state":"other","action_taken":"a","environmental_dynamics":"d"}]'):
            with self.subTest(text=text), self.assertRaises(StageError):
                parse_rules(text)
        with_fence = {**RULE, "environmental_dynamics": "The literal ``` is returned."}
        self.assertEqual(parse_rules(json.dumps([with_fence])), [with_fence])

    def test_provider_sdk_errors_are_isolated_but_storage_and_interrupts_propagate(self):
        from openai import APIConnectionError
        from httpx import Request
        def provider_failure():
            raise APIConnectionError(request=Request("POST", "http://offline.invalid/v1/chat/completions"))
        self.assertIsNone(self.run.task("exploration", "provider-error", {}, provider_failure))
        self.assertEqual(self.run.audit.data["stages"]["exploration"]["provider-error"]["status"], "request_error")
        for error in (OSError("fixture disk failure"), KeyboardInterrupt()):
            def fail(error=error):
                raise error
            with self.assertRaises(type(error)):
                self.run.task("exploration", "fatal-error", {}, fail)

    def test_observation_uses_all_tool_feedback_without_privileged_state(self):
        text, count = observed_interaction(observed(self.entries[0]), "gorilla_file_system")
        self.assertEqual(count, 2)
        self.assertIn("second response", text)
        self.assertNotIn("PRIVILEGED_STATE", text)
        self.assertEqual(observed_interaction(observed(self.entries[0], False), "gorilla_file_system")[1], 0)

    def test_current_explore_path_repairs_then_executes_and_scores_exact_calls(self):
        outputs = iter(["[pwd]", "```python\n[pwd()]\n```", "###STOP"])
        requests = []
        def complete(client, messages, role, tag, **kwargs):
            requests.append((copy.deepcopy(messages), tag))
            return next(outputs)
        with patch("gtta.paper.exploration_entries", return_value=self.entries[:1]), patch.object(
                Client, "complete", complete), redirect_stdout(io.StringIO()):
            record = self.run.explore()[0]
        trajectory = record["trajectory"]
        self.assertEqual(trajectory["repair_requests"], 1)
        self.assertEqual(trajectory["tool_calls"], 1)
        step = trajectory["turns"][0]["steps"][0]
        self.assertEqual(step["assistant"], "[pwd]")
        self.assertEqual(len(step["decode_attempts"]), 2)
        self.assertIn("Format correction", requests[1][0][-1]["content"])
        self.assertTrue(score(record, self.entries[0], [["pwd()"]], None)["valid"])

    def test_extraction_isolation_no_evidence_and_retry_only_failed_item(self):
        records = [observed(e, i != 0) for i, e in enumerate(self.entries[:3])]
        def response(messages, role, tag):
            return '{"error":"Incomplete log [ls()]"}' if tag.endswith(self.entries[1]["id"]) else json.dumps([RULE])
        with patch.object(self.run, "explore", return_value=records), patch.object(self.run.client, "complete", side_effect=response) as complete:
            grouped = self.run.extract()
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(grouped["GorillaFileSystem"], [RULE])
        statuses = self.run.audit.data["stages"]["extraction"]
        self.assertEqual([statuses[e["id"]]["status"] for e in self.entries[:3]], ["no_evidence", "parse_error", "success"])
        failed_path = self.run.run / "resilient_v1/flexible/extraction" / (self.entries[1]["id"] + ".json")
        self.assertFalse(failed_path.exists())
        with patch.object(self.run, "explore", return_value=records), patch.object(self.run.client, "complete", return_value=json.dumps([RULE])) as complete:
            grouped = self.run.extract()
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(grouped["GorillaFileSystem"], [RULE, RULE])

    def test_invalid_rules_are_not_cached_as_success(self):
        self.assertIsNone(self.run.task("extraction", "fixture", {}, lambda: [{"error": "bad"}],
                                      validator=lambda value: parse_rules(json.dumps(value))))
        self.assertFalse((self.run.run / "resilient_v1/flexible/extraction/fixture.json").exists())
        self.assertEqual(self.run.audit.data["stages"]["extraction"]["fixture"]["status"], "schema_error")

    def test_full_pipeline_completes_with_failures_explicit_and_all_evaluation_ids(self):
        goals = exploration_entries()
        failed_explore = goals[0]["id"]
        no_evidence = goals[1]["id"]
        failed_evaluation = full_entries()[0]["id"]
        def episode(entry, policy, **kwargs):
            if kwargs.get("exploration"):
                if entry["id"] == failed_explore:
                    raise ModelError("fixture provider failure")
                return observed(entry, entry["id"] != no_evidence)
            if entry["id"] == failed_evaluation:
                raise ModelError("fixture evaluation failure")
            return {"id": entry["id"], "result": [[] for _ in entry["question"]]}
        def complete(messages, role, tag):
            if role == "filter" and tag.endswith("TravelAPI"):
                return '{"error":"fixture filter error"}'
            return json.dumps([RULE])
        with patch.object(self.run, "episode", side_effect=episode), patch.object(
                self.run.client, "complete", side_effect=complete), patch("gtta.paper.score", return_value={"valid": True}):
            self.run.freeze()
            summary = self.run.evaluate(self.run.cfg["policies"])
        self.assertTrue(summary["evaluation_coverage_complete"])
        self.assertFalse(summary["empirical_complete"])
        self.assertTrue(summary["pipeline_degraded"])
        self.assertEqual(summary["pipeline_counts"]["evaluation"]["request_error"], 2)
        self.assertEqual(summary["pipeline_counts"]["extraction"]["no_evidence"], 1)
        self.assertEqual(summary["pipeline_counts"]["filtering"]["parse_error"], 1)
        rows = read_json(self.run.run / "scores/model/no_adaptation.json")
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in full_entries()])
        self.assertFalse(rows[0]["valid"])
        self.assertEqual(len(list((self.run.run / "resilient_v1/flexible/evaluation").rglob("*.json"))), 398)


if __name__ == "__main__":
    unittest.main()
