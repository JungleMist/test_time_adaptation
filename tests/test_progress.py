"""Offline logging checks: no provider requests or changes to run artifacts."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gtta import cli, paper
from gtta.client import Client, ModelError
from gtta.io import ROOT, read_json, read_jsonl
from gtta.pipeline import cache
from gtta.progress import event, run_logging, stage


class ProgressTests(unittest.TestCase):
    def test_live_output_append_and_stream_restoration(self):
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(out), redirect_stderr(err):
            log = Path(directory) / "run.log"
            with run_logging(directory, "run"):
                print("upstream Step: 0", end="")
                event("progress", "extract 1/80 task")
                # Visible on disk and terminal before context exit, even partial lines.
                self.assertIn("upstream Step: 0", out.getvalue())
                self.assertIn("extract 1/80", err.getvalue())
                self.assertIn("extract 1/80", log.read_text())
            self.assertIs(sys.stdout, out)
            self.assertIs(sys.stderr, err)
            first = log.read_text()
            with run_logging(directory, "extract"):
                event("progress", "second invocation")
            self.assertTrue(log.read_text().startswith(first))
            self.assertIn("second invocation", log.read_text())

    def test_failure_context_cache_and_traceback(self):
        @stage
        def extract():
            return cache(path, "input", lambda: (_ for _ in ()).throw(ValueError("invalid JSON")))

        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            path = Path(directory) / "extraction/task.json"
            with self.assertRaisesRegex(ValueError, "invalid JSON"), run_logging(directory, "run"):
                extract()
            text = (Path(directory) / "run.log").read_text()
            self.assertIn("[cache] FAILED extraction/task.json", text)
            self.assertIn("[stage] FAILED extract", text)
            self.assertIn("[run] FAILED run", text)
            self.assertIn("Traceback", text)
            self.assertFalse(path.exists())

    def test_cache_hits_verify_integrity_without_recomputing(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()), run_logging(directory, "run"):
            path = Path(directory) / "extraction/task.json"
            self.assertEqual(cache(path, 1, lambda: ["rule"]), ["rule"])
            original = path.read_bytes()
            self.assertEqual(cache(path, 1, lambda: self.fail("Cache hit recomputed")), ["rule"])
            self.assertEqual(original, path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Stale/modified"):
                cache(path, 2, lambda: [], verify_fingerprints=True)
            text = (Path(directory) / "run.log").read_text()
            for message in ("SAVED extraction/task.json", "HIT extraction/task.json", "REJECTED extraction/task.json"):
                self.assertIn(message, text)

    def test_client_truncation_logs_metadata_without_content_or_key(self):
        cfg = read_json(ROOT / "configs/featherless.json")["llm"]
        cfg = {**cfg, "base_url": "https://offline.invalid/v1"}
        response = {"model": "fixture", "choices": [{"finish_reason": "length",
                    "message": {"content": "private model content"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4096}}
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()):
            root = Path(directory)
            with patch.dict("os.environ", {cfg["api_key_env"]: "private-api-key"}), patch(
                    "urllib.request.OpenerDirector.open", return_value=io.BytesIO(json.dumps(response).encode())) as request:
                with self.assertRaises(ModelError), run_logging(root, "run"):
                    Client(cfg, root / "requests.jsonl").complete([], "extract", "extract/task")
            request.assert_called_once()
            text = (root / "run.log").read_text()
            self.assertIn("START extract/task", text)
            self.assertIn("finish=length; tokens=10+4096", text)
            self.assertIn("FAILED run", text)
            self.assertNotIn("private model content", text)
            self.assertNotIn("private-api-key", text)
            self.assertEqual(read_jsonl(root / "requests.jsonl")[0]["finish_reason"], "length")

    def test_paper_run_entrypoint_logs_full_command(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            run = SimpleNamespace(run=Path(directory), cfg={"policies": ["fixture"], "protocol": paper.SUBSTITUTION},
                                  freeze=lambda: event("fixture", "freeze"), evaluate=lambda policies: {"ok": True})
            with patch.object(paper, "PaperRun", return_value=run):
                paper.main(["run", "--run-dir", directory])
            text = (Path(directory) / "run.log").read_text()
            self.assertIn("[run] START run", text)
            self.assertIn("[fixture] freeze", text)
            self.assertIn('"ok": true', text)
            self.assertIn("[run] DONE run", text)

    def test_legacy_run_entrypoint_logs_completion(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ["gtta", "run", "--config", "unused.json", "--run-dir", directory]
            run = SimpleNamespace(evaluate=lambda split: event("fixture", "evaluate " + split))
            with patch.object(sys, "argv", args), patch.object(paper, "load_config", return_value={}), patch.object(
                    cli, "Pipeline", return_value=run), patch.object(cli, "summarize", return_value={}):
                cli.main()
            text = (Path(directory) / "run.log").read_text()
            self.assertIn("[fixture] evaluate dev", text)
            self.assertIn("Completed run", text)
            self.assertIn("[run] DONE run", text)
            self.assertEqual(read_json(Path(directory) / "status.json")["status"], "stage_completed")

    def test_real_paper_freeze_and_resume_reuse_all_cached_stages(self):
        metadata = {"inference_log": [[], {"begin_of_turn_query": [
            {"role": "system", "content": "docs"}, {"role": "user", "content": "Goal: probe"}],
            "step_0": [{"role": "assistant", "content": "[pwd()]"},
                       {"role": "handler_log", "content": "decoded"},
                       {"role": "tool", "content": "/"}]}]}
        handler = SimpleNamespace(inference_multi_turn_prompting_exploration=lambda *a, **kw: ([[]], metadata))
        rules = '[{"initial_state":"s","action_taken":"a","environmental_dynamics":"d"}]'
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = ["freeze", "--config", str(ROOT / "configs/featherless.json"), "--run-dir", directory]
            with patch.object(paper.PaperRun, "handler", return_value=handler), patch.object(
                    Client, "complete", return_value=rules) as complete:
                paper.main(args)
            root = Path(directory)
            self.assertEqual(complete.call_count, 88)  # 80 extractions + 8 filters.
            self.assertTrue((root / "evaluation.freeze.json").exists())
            before = {p: p.read_bytes() for p in root.glob("resilient_v1/official/extraction/*.json")}
            self.assertEqual(len(before), 80)
            with patch.object(Client, "complete", side_effect=AssertionError("Repeated model request")):
                paper.main(args)
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            text = (root / "run.log").read_text()
            self.assertIn("[progress] extract 80/80", text)
            self.assertIn("[progress] filter 8/8", text)
            self.assertIn("[cache] HIT resilient_v1/official/exploration/", text)
            self.assertIn("[stage] DONE freeze", text)
            self.assertEqual(text.count("[run] START freeze"), 2)


if __name__ == "__main__":
    unittest.main()
