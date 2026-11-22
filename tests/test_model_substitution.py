"""Model-replacement protocols: offline parity checks, never live API calls."""
import copy
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gtta.io import ROOT
from gtta.paper import PaperRun, load_config, official_episode, exploration_entries, validate

NAMES = ("featherless", "deepseek")


def experimental_settings(cfg):
    cfg = copy.deepcopy(cfg)
    for field in ("protocol", "policies", "qwen"):
        cfg.pop(field, None)
    cfg.setdefault("decoding", {"mode": "official"})
    for field in ("models", "base_url", "api_key_env"):
        cfg["llm"].pop(field)
    return cfg


class SubstitutionConfigurationTests(unittest.TestCase):
    def test_only_models_and_connection_fields_differ_from_paper(self):
        paper = load_config(ROOT / "configs/bfcl_paper_dg.json")
        for name in NAMES:
            cfg = load_config(ROOT / f"configs/{name}.json")
            validate(cfg)
            self.assertEqual(experimental_settings(cfg), experimental_settings(paper))
            self.assertTrue(cfg["llm"]["require_api_key"])
            self.assertTrue(cfg["llm"]["api_key_env"])
            self.assertEqual(cfg["decoding"], {"mode": "official"})

    def test_flexible_decoding_and_provider_parameters_allowed(self):
        original = load_config(ROOT / "configs/deepseek.json")
        for field, value in (("decoding", {"mode": "flexible"}),):
            cfg = copy.deepcopy(original)
            cfg[field] = value
            validate(cfg)
        for field, value in (("max_tokens", 8192), ("temperature", .001), ("extra_body", {"thinking": {"type": "disabled"}})):
            cfg = copy.deepcopy(original)
            cfg["llm"][field] = value
            validate(cfg)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("openai", "overrides", "tree_sitter", "tenacity")),
                     "Run in .venv-paper for upstream handler tests")
class SubstitutionRuntimeTests(unittest.TestCase):
    def test_original_handler_with_provider_credentials_and_full_exploration_freeze(self):
        from openai.types.chat import ChatCompletion
        from bfcl.model_handler.api_inference.openai import OpenAIHandler
        for name in NAMES:
            with self.subTest(provider=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cfg = load_config(ROOT / f"configs/{name}.json")
                cfg["llm"]["base_url"] = "https://offline.invalid/v1"
                config = root / "config.json"
                config.write_text(json.dumps(cfg))
                calls, clients = [], []

                def create(**kwargs):
                    calls.append(copy.deepcopy(kwargs))
                    return ChatCompletion.model_validate({"id": "offline", "created": 0, "object": "chat.completion",
                        "model": kwargs["model"], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[]"}}]})

                def client_factory(**kwargs):
                    clients.append(kwargs)
                    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

                with patch.dict(os.environ, {cfg["llm"]["api_key_env"]: "offline-fixture"}, clear=True), patch("openai.OpenAI", side_effect=client_factory):
                    run = PaperRun(config, root / "run")
                    self.assertEqual(run.check()["blockers"], [])
                    self.assertEqual(run.check()["coverage"]["evaluation_episodes"], 400)
                    handler = run.handler(cfg["policies"][0])
                    self.assertIsInstance(handler, OpenAIHandler)
                    self.assertEqual(clients[-1], {"api_key": "offline-fixture", "base_url": "https://offline.invalid/v1",
                                                     "timeout": cfg["llm"]["timeout_seconds"], "max_retries": cfg["llm"].get("retries", 2)})
                    with patch.object(run.client, "complete", side_effect=AssertionError("Unexpected adaptation request")) as complete, redirect_stdout(io.StringIO()):
                        lock = run.freeze()
                    self.assertEqual(len(lock["evaluation_ids"]), 200)
                    self.assertEqual(len(calls), 80)
                    complete.assert_not_called()
                    self.assertEqual(lock["adaptation_counts"]["extraction"], {"no_evidence": 80})
                    self.assertEqual(lock["adaptation_counts"]["filtering"], {"no_input_rules": 8})
                    self.assertTrue(all(c["model"] == cfg["policies"][0] and c["temperature"] == 0 for c in calls))
                    self.assertTrue(all("max_tokens" not in c and "extra_body" not in c for c in calls))
                    run.current_tag = "offline/evaluation"
                    with redirect_stdout(io.StringIO()):
                        official_episode(exploration_entries()[0], handler, dynamics=None)
                    self.assertEqual(len(calls), 81)
                    self.assertEqual(run.client.total_requests, 81)
                    self.assertFalse(run.report()["paper_original_models"])
                    self.assertFalse(run.report()["empirical_complete"])


if __name__ == "__main__":
    unittest.main()
