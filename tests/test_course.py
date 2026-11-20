import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from gtta import course, course_rules, course_stream
from gtta.io import ROOT, read_json, write_json
from gtta.paper import coverage, exploration_entries
from gtta.client import Client, ModelError


class FakeEndpoint:
    def __init__(self):
        self.posts = []
        self.block_tag = False
        self.stream_count = 0
        self.interrupt_stream_at = None

    def open(self, request, timeout):
        if request.full_url.endswith("/models"):
            return io.StringIO('{"data":[{"id":"qwen3.5-9b"}]}')
        payload = json.loads(request.data)
        self.posts.append(payload)
        system = payload["messages"][0]["content"]
        if self.block_tag and system == course_rules.RUBRIC:
            raise urllib.error.HTTPError(request.full_url, 400, "Fixture transport fault", {}, None)
        content = "Done."
        if system == course_rules.RUBRIC:
            given = json.loads(payload["messages"][-1]["content"])
            content = json.dumps([{"id": row["id"], "type": "environment", "support": "insufficient",
                                   "reason": "Fixture annotation."} for row in given])
        elif system == course_stream.SYSTEM:
            self.stream_count += 1
            if self.stream_count == self.interrupt_stream_at:
                raise KeyboardInterrupt
            given = json.loads(payload["messages"][-1]["content"])
            filename, goal = re.fullmatch(r"Set (\S+) to exactly '(.*)'\.", given["request"]).groups()
            probe = given["scratch_probe"]
            answer = goal.removeprefix(given["target_file_before"]) if probe["after"].startswith(probe["before"]) else goal
            content = json.dumps({"file_name": filename, "content": answer, "used_rule_ids": []})
        return io.StringIO(json.dumps({"model": "qwen3.5-9b", "usage": {"prompt_tokens": 17,
                            "completion_tokens": 3}, "choices": [
                                {"message": {"content": content}, "finish_reason": "stop"}]}))


class CourseTests(unittest.TestCase):
    def test_run_resume_no_requests_then_reject_changed_cache(self):
        fake = FakeEndpoint()
        prepare = course.prepare_inputs
        explorations = exploration_entries()[:1]
        expected_coverage = coverage()
        legacy = True

        def tiny_inputs(*args):
            identity, dev, bank, streams, history, annotation, audit = prepare(*args)
            # Independent reduction of the fixture workload; real input validation ran above.
            identity["test_fixture"] = True
            if legacy:
                for name, pair in read_json(course.RETRY_COMPAT).items():
                    identity["source"][name] = pair["legacy"]
            indices = [next(i for i, entry in enumerate(bank["entries"]) if entry["involved_classes"] == [domain])
                       for domain in (course.course_holdout.FILES, course.course_holdout.VEHICLE)]
            bank = {**bank, "entries": [bank["entries"][i] for i in indices],
                    "labels": [bank["labels"][i] for i in indices]}
            tasks = next(iter(streams.values()))
            streams = {"fixture": [tasks[0], tasks[12], tasks[13], tasks[18]]}
            return identity, (dev[0][:1], dev[1][:1]), bank, streams, history, annotation[:1], audit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "run"
            argv = ["run", "--run-dir", str(output), "--config", str(ROOT / "configs/qwen35_9b_course.json")]
            with (patch.dict(os.environ, {"GTTA_COURSE_SERVICE_METADATA": ""}),
                  patch("urllib.request.build_opener", return_value=fake),
                  patch("gtta.course.prepare_inputs", side_effect=tiny_inputs),
                  patch("gtta.paper.coverage", return_value=expected_coverage),
                  patch("gtta.paper.exploration_entries", return_value=explorations),
                  patch("gtta.evidence_abc.exploration_entries", return_value=explorations),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                fake.block_tag = True
                with self.assertRaises(ModelError):
                    course.main(argv)
                self.assertEqual(course.status(output)["complete"], ["adaptation", "bfcl_base"])
                committed = set((output / "base_episodes").glob("*/*.json"))
                self.assertEqual(len(committed), 3)
                prior = len(fake.posts)
                legacy = False
                fake.block_tag = False
                fake.interrupt_stream_at = 4
                with self.assertRaises(KeyboardInterrupt):
                    course.main(argv)
                self.assertEqual(course.status(output)["pending"], ["streams"])
                self.assertEqual(len(list((output / "stream_episodes").glob("*/*/*.json"))), 3)
                self.assertEqual(set((output / "base_episodes").glob("*/*.json")), committed)
                restart = fake.stream_count
                self.assertEqual(course.main(argv), 0)
                self.assertEqual(fake.stream_count - restart, 13)
                self.assertEqual(course.status(output)["state"], "complete")
                self.assertEqual(len(list((output / "holdout_episodes").glob("*/*.json"))), 12)
                self.assertEqual(len(list((output / "stream_episodes").glob("*/*/*.json"))), 16)
                self.assertIn("Server results", (output / "course_results.tex").read_text())
                summary = read_json(output / "summary.json")
                self.assertNotIn("budget", summary)
                self.assertTrue(summary["costs"])
                self.assertNotIn('"gpu_hours"', json.dumps(summary))
                self.assertFalse((output / "gpu_budget.json").exists())
                self.assertIsNone(read_json(output / "manifest.json")["service"])
                self.assertIn("Retained verified legacy cache keys", (output / "run.log").read_text())
                self.assertTrue(all("ground_truth" not in json.dumps(p["messages"]) for p in fake.posts[prior:]))
                record = read_json(output / "stream_episodes/fixture/versioned_evidence/02.json")["value"]
                self.assertEqual(record["stale_rules"], [])
                record = read_json(output / "stream_episodes/fixture/all_history/02.json")["value"]
                self.assertEqual(len(record["stale_rules"]), 1)
                request_count = len(fake.posts)
                self.assertEqual(course.main(argv), 0)
                self.assertEqual(len(fake.posts), request_count)
                next(iter(committed)).write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "changed artifact"):
                    course.main(argv)

    def test_optional_service_metadata_omits_legacy_device_ids(self):
        self.assertIsNone(course.service_identity(None))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "service.json"
            provenance = {"engine": "fixture", "engine_version": "1", "checkpoint": "fixture",
                          "revision": "1", "precision": "fp16", "quantization": "none",
                          "serving": {"max_model_len": 16384}}
            write_json(path, {**provenance, "gpu_uuids": ["GPU-legacy"]})
            self.assertEqual(course.service_identity(path), provenance)

    def test_timeout_retries_wait_twenty_seconds_and_keep_request_timeout(self):
        config = read_json(ROOT / "configs/qwen35_9b_dg_abc.json")["llm"]
        errors = [TimeoutError(), urllib.error.URLError(TimeoutError()), TimeoutError(), TimeoutError()]
        with tempfile.TemporaryDirectory() as tmp:
            with (patch("urllib.request.build_opener") as opener, patch("gtta.client.time.sleep") as sleep):
                requests = opener.return_value.open
                requests.side_effect = errors
                client = Client(config, Path(tmp) / "requests.jsonl", timeout_retry=course.TIMEOUT_RETRY)
                with self.assertRaisesRegex(ModelError, "Transport failed"):
                    client.complete([], "policy", "timeout-fixture")
                self.assertEqual([call.kwargs["timeout"] for call in requests.call_args_list], [180] * 4)
                self.assertEqual([call.args for call in sleep.call_args_list], [(20,)] * 3)

    def test_recover_interrupted_ledger_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.write_bytes(b'{"status":"ok"}\n{"broken":')
            course.repair_ledger(path)
            self.assertEqual(path.read_bytes(), b'{"status":"ok"}\n')
            path.write_bytes(b'{"status":"ok"}')
            course.repair_ledger(path)
            self.assertEqual(path.read_bytes(), b'{"status":"ok"}\n')
