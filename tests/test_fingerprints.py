"""Debug-mode resume and explicit verification; no live model calls."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gtta import cli, paper
from gtta.io import ROOT, read_json, write_json
from gtta.pipeline import Pipeline, RunIdentityError, cache, prepare


class FingerprintTests(unittest.TestCase):
    def test_cache_default_reuses_changed_inputs_and_value_but_opt_in_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage.json"
            cache(path, "old input", lambda: ["old value"])
            value = read_json(path)
            value["value"] = ["edited debug value"]
            write_json(path, value)
            self.assertEqual(cache(path, "new input", lambda: self.fail("Recomputed")), value["value"])
            with self.assertRaisesRegex(ValueError, "Stale/modified"):
                cache(path, "new input", lambda: [], verify_fingerprints=True)
            with self.assertRaisesRegex(ValueError, "Stale/modified"):
                cache(path, "old input", lambda: [], verify_fingerprints=True)

    def test_paper_identity_and_cache_verification_are_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = ROOT / "configs/featherless.json"
            run = paper.PaperRun(config, root)
            run.cached("extraction/task", "old", lambda: ["cached"])
            manifest = read_json(root / "manifest.json")
            manifest["identity"]["sources"]["gtta/paper.py"] = "old debugging source"
            write_json(root / "manifest.json", manifest)
            before = (root / "manifest.json").read_bytes()
            resumed = paper.PaperRun(config, root)
            self.assertEqual(resumed.cached("extraction/task", "new", lambda: self.fail("Recomputed")), ["cached"])
            self.assertEqual(before, (root / "manifest.json").read_bytes())
            with self.assertRaises(RunIdentityError):
                paper.PaperRun(config, root, verify_fingerprints=True)

    def test_legacy_identity_split_and_cache_verification_are_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = read_json(ROOT / "configs/gpt_official.json")
            cfg["benchmark"].update(domains=["GorillaFileSystem"], dev_per_domain=1, test_per_domain=1)
            write_json(root / "config.json", cfg)
            prepare(root / "config.json", root / "split.json")
            run = Pipeline(root / "config.json", root / "split.json", root / "run")
            run.stage_cache("goals/task", "old", lambda: ["cached"])
            split = read_json(root / "split.json")
            split["source_sha256"] = {"debug": "changed"}
            write_json(root / "split.json", split)
            resumed = Pipeline(root / "config.json", root / "split.json", root / "run")
            self.assertEqual(resumed.stage_cache("goals/task", "new", lambda: self.fail("Recomputed")), ["cached"])
            with self.assertRaisesRegex(RunIdentityError, "Split/config/source"):
                Pipeline(root / "config.json", root / "split.json", root / "run", verify_fingerprints=True)
            with self.assertRaises(ValueError):
                prepare(root / "config.json", root / "split.json", verify_fingerprints=True)

    def test_paper_frozen_inputs_are_only_compared_with_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = paper.PaperRun(ROOT / "configs/featherless.json", root)
            write_json(root / "environment_dynamics.filtered.json", {})
            write_json(root / "evaluation.freeze.json", {"identity": "outdated"})
            with patch.object(run, "report", return_value={}):
                self.assertEqual(run.evaluate([]), {})
                run.verify_fingerprints = True
                with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
                    run.evaluate([])
            with patch.object(run, "filter"):
                with self.assertRaisesRegex(ValueError, "evaluation freeze changed"):
                    run.freeze()
                run.verify_fingerprints = False
                run.freeze()

    def test_cli_forwards_flag_to_both_protocols(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as directory:
                args = ["gtta", "run", "--config", "unused.json", "--run-dir", directory]
                if enabled:
                    args.append("--verify-fingerprints")
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.object(sys, "argv", args):
                    with patch.object(paper, "load_config", return_value={"protocol": paper.SUBSTITUTION}), patch.object(
                            paper, "main") as main:
                        cli.main()
                        self.assertEqual("--verify-fingerprints" in main.call_args.args[0], enabled)
                    with patch.object(paper, "load_config", return_value={}), patch.object(cli, "Pipeline") as pipeline, patch.object(cli, "summarize"):
                        cli.main()
                        self.assertEqual(pipeline.call_args.kwargs["verify_fingerprints"], enabled)


if __name__ == "__main__":
    unittest.main()
