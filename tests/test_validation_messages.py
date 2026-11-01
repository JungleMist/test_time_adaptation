"""Configuration errors identify the mismatched field without model calls."""
import unittest

from gtta.io import ROOT, read_json
from gtta.paper import GPT, QWEN, SUBSTITUTION, validate


class PolicyValidationMessageTests(unittest.TestCase):
    def config(self, substitute=False):
        cfg = read_json(ROOT / "configs/bfcl_paper_dg.json")
        if substitute:
            cfg["protocol"] = SUBSTITUTION
            cfg["llm"]["models"]["policy"] = "local-model"
            cfg["policies"] = ["local-model"]
        return cfg

    def test_substitution_error_identifies_actual_and_expected_models(self):
        cfg = self.config(substitute=True)
        cfg["policies"] = ["other-model"]
        with self.assertRaises(ValueError) as error:
            validate(cfg)
        message = str(error.exception)
        self.assertIn("[llm.models.policy]", message)
        self.assertIn("expected ['local-model']", message)
        self.assertIn("got ['other-model']", message)
        self.assertNotIn("GPT-4.1", message)

    def test_original_protocol_error_lists_original_policies(self):
        cfg = self.config()
        cfg["policies"] = ["other-model"]
        with self.assertRaises(ValueError) as error:
            validate(cfg)
        self.assertIn(f"expected {[GPT, QWEN]!r}", str(error.exception))
        self.assertIn("got ['other-model']", str(error.exception))

    def test_original_temperature_error_identifies_field(self):
        cfg = self.config()
        cfg["policy_temperature"] = 0.7
        with self.assertRaisesRegex(ValueError, "policy_temperature must be 0, got 0.7"):
            validate(cfg)

    def test_substitute_temperature_is_allowed(self):
        cfg = self.config(substitute=True)
        cfg["policy_temperature"] = 0.7
        validate(cfg)

    def test_matching_local_policy_is_accepted(self):
        validate(self.config(substitute=True))


if __name__ == "__main__":
    unittest.main()
