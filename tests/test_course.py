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
        self.capped_requests = 0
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
        finish = "stop"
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
        elif payload.get("max_tokens") == 512:
            self.capped_requests += 1
            if self.capped_requests == 1:
                content = "[pwd("
            elif self.capped_requests in (2, 3):
                # Even a parseable prefix must not be executed after truncation.
                content = "[pwd()]"
                finish = "length"
        return io.StringIO(json.dumps({"model": "qwen3.5-9b", "usage": {"prompt_tokens": 17,
                            "completion_tokens": 3}, "choices": [
                                {"message": {"content": content}, "finish_reason": finish}]}))


class CourseTests(unittest.TestCase):
    def test_run_resume_no_requests_then_reject_changed_cache(self):
        fake = FakeEndpoint()
        prepare = course.prepare_inputs
        explorations = exploration_entries()[:1]
        expected_coverage = coverage()

        def tiny_inputs(*args):
            prepared = prepare(*args)
            bank = prepared.holdout
            entries, labels = prepared.development
            # Independent reduction of the fixture workload; real input validation ran above.
            prepared.identity["test_fixture"] = True
            indices = [next(i for i, entry in enumerate(bank["entries"]) if entry["involved_classes"] == [domain])
                       for domain in (course.course_holdout.FILES, course.course_holdout.VEHICLE)]
            bank = {**bank, "entries": [bank["entries"][i] for i in indices],
                    "labels": [bank["labels"][i] for i in indices]}
            tasks = next(iter(prepared.streams.values()))
            streams = {"fixture": [tasks[0], tasks[12], tasks[13], tasks[18]]}
            return prepared._replace(development=(entries[:1], labels[:1]), holdout=bank,
                                     streams=streams, historical_rows=prepared.historical_rows[:1])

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
                capped = [read_json(path)["value"] for path in committed]
                limited = [row for row in capped if row["score"].get("error_type") == "pipeline:generation_limit"]
                self.assertEqual(len(limited), 2)
                limited_tags = set()
                for row in limited:
                    turn = row["record"]["trajectory"]["turns"][0]
                    self.assertEqual(turn["stop_reason"], "generation_limit")
                    step = turn["steps"][0]
                    limited_tags.add(step["generation_limit_request"])
                    self.assertNotIn("calls", step)
                self.assertEqual(sum(tag.endswith("/repair1") for tag in limited_tags), 1)
                ledger = [json.loads(line) for line in (output / "abc/requests.jsonl").read_text().splitlines()]
                truncated = [row for row in ledger if row.get("finish_reason") == "length"]
                self.assertEqual({row["tag"] for row in truncated}, limited_tags)
                self.assertTrue(all((row["max_tokens"], row["response"]) == (512, "[pwd()]")
                                    for row in truncated))
                self.assertTrue(all((row["max_tokens"] == 512) == row["tag"].startswith("base/")
                                    for row in ledger))
                prior = len(fake.posts)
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

    def test_resume_only_accepts_pinned_retry_update(self):
        pins = read_json(course.RETRY_COMPAT)
        legacy = {"source": {name: pin["legacy"] for name, pin in pins.items()}}
        retry_only = {"source": {name: pin["current"] for name, pin in pins.items()}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for path in ("manifest.json", "abc/manifest.json", "stages/adaptation.json"):
                write_json(folder / path, legacy)
            self.assertEqual(course.resume_identity(folder, retry_only), legacy)
            changed = {**retry_only, "config": {"policy_max_tokens": 512}}
            self.assertEqual(course.resume_identity(folder, changed), changed)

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

    def test_aborted_partial_response_is_logged_and_raises(self):
        config = read_json(ROOT / "configs/qwen35_9b_dg_abc.json")["llm"]
        reply = {"choices": [{"message": {"content": "[pwd()]"}, "finish_reason": "abort"}]}
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.build_opener") as opener:
            ledger = Path(tmp) / "requests.jsonl"
            opener.return_value.open.return_value = io.StringIO(json.dumps(reply))
            with self.assertRaisesRegex(ModelError, "Model server aborted"):
                Client(config, ledger).complete([], "policy", "abort-fixture", allow_empty=True)
            row = json.loads(ledger.read_text())
            self.assertEqual((row["finish_reason"], row["response"]), ("abort", "[pwd()]"))

    def test_recover_interrupted_ledger_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            path.write_bytes(b'{"status":"ok"}\n{"broken":')
            course.repair_ledger(path)
            self.assertEqual(path.read_bytes(), b'{"status":"ok"}\n')
            path.write_bytes(b'{"status":"ok"}')
            course.repair_ledger(path)
            self.assertEqual(path.read_bytes(), b'{"status":"ok"}\n')
