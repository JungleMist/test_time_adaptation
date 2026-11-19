import copy
import unittest
from unittest.mock import Mock

from gtta.agent import RECOVERY_HINT, repeated_step, run_episode
from gtta.paper import exploration_entries
from gtta.upstream import ensure_upstream


class RepeatRecoveryTests(unittest.TestCase):
    def test_trigger_uses_both_calls_and_feedback(self):
        step = {"calls": ["pwd()"], "responses": ["here"]}
        self.assertTrue(repeated_step([step] * 3))
        for different in ({"calls": ["ls()"], "responses": ["here"]},
                          {"calls": ["pwd()"], "responses": ["there"]}, {}):
            self.assertFalse(repeated_step([step, different, step]))

    def test_hint_only_once_per_turn_and_only_if_a_step_remains(self):
        ensure_upstream()
        entry = copy.deepcopy(next(e for e in exploration_entries()
                                   if e["involved_classes"] == ["GorillaFileSystem"]))
        entry["question"] *= 2
        for enabled, limit, expected in [(True, 5, 2), (False, 5, 0), (True, 3, 0)]:
            with self.subTest(enabled=enabled, limit=limit):
                client = Mock()
                client.complete.side_effect = (["[pwd()]"] * 4 + ["Done."]) * 2
                trajectory = run_episode(entry, client, limit, decoding={"mode": "flexible"},
                                         repeat_recovery=enabled)
                marked = [(i, s["step"]) for i, t in enumerate(trajectory["turns"])
                          for s in t["steps"] if s.get("repeat_recovery_hint")]
                self.assertEqual(marked, [(0, 2), (1, 2)] if expected else [])
                self.assertEqual(sum(RECOVERY_HINT in m["content"] for m in trajectory["messages"]), expected)
                self.assertEqual(client.complete.call_count, 3 if limit == 3 else 10)
