"""Local provider differences are supported without weakening original-model checks."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gtta.client import Client, ModelError
from gtta.io import ROOT, write_json
from gtta.paper import PaperRun, exploration_entries, load_config, official_episode, validate


class LocalProviderTests(unittest.TestCase):
    def config(self):
        cfg = copy.deepcopy(load_config(ROOT / "configs/local.json"))
        cfg["llm"].update(base_url="http://offline.invalid/v1", api_key_env=None, require_api_key=False)
        return cfg

    def test_model_side_differences_pass_only_substitution_protocol(self):
        cfg = self.config()
        cfg["policy_temperature"] = 0.7
        cfg["llm"].update(temperature=0.8, max_tokens=8192, extra_body={"thinking": {"type": "disabled"}},
                          sampling={"policy": {"top_p": 0.9}, "extract": {"temperature": 0.4}})
        validate(cfg)
        original = load_config(ROOT / "configs/bfcl_paper_dg.json")
        original["llm"]["require_api_key"] = False
        with self.assertRaisesRegex(ValueError, "original OpenAI service"):
            validate(original)

    def test_transport_supports_no_key_env_and_optional_auth(self):
        cfg = self.config()["llm"]
        data = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "[]"}}]}).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
                "urllib.request.OpenerDirector.open", return_value=io.BytesIO(data)) as send:
            result = Client(cfg, Path(directory) / "requests.jsonl").complete([], "extract", "fixture")
            self.assertEqual(result, "[]")
            self.assertNotIn("Authorization", send.call_args.args[0].headers)
        cfg["require_api_key"] = True
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ModelError, "llm.api_key_env"):
                Client(cfg, Path(directory) / "requests.jsonl").complete([], "extract", "fixture")

    def test_official_handler_supports_optional_auth_and_provider_parameters(self):
        from openai.types.chat import ChatCompletion
        cfg = self.config()
        cfg["policy_temperature"] = 0.7
        cfg["llm"].update(max_tokens=8192, extra_body={"custom": True}, sampling={"policy": {"top_p": 0.8}})
        sent = []

        def create(**kwargs):
            sent.append(kwargs)
            return ChatCompletion.model_validate({"id": "fixture", "created": 0, "model": "fixture",
                "object": "chat.completion", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[]"}}]})

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_json(path / "config.json", cfg)
            run = PaperRun(path / "config.json", path / "run")
            self.assertFalse(any("api_key" in b for b in run.check()["blockers"]))
            with patch("openai.OpenAI", return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))):
                handler = run.handler(cfg["policies"][0])
                run.current_tag = "fixture"
                with redirect_stdout(io.StringIO()):
                    record = official_episode(exploration_entries()[0], handler, exploration=True)
            self.assertEqual(record["result"], [["[]"]])
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["temperature"], 0.7)
            self.assertEqual(sent[0]["top_p"], 0.8)
            self.assertEqual(sent[0]["max_tokens"], 8192)
            self.assertEqual(sent[0]["extra_body"], {"custom": True})


if __name__ == "__main__":
    unittest.main()
