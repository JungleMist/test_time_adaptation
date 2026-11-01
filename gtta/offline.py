"""Labeled fixture demonstration. It exercises the real API, not an LLM baseline."""
from .agent import interaction_text, run_episode
from .io import write_json
from .upstream import COMMIT


class FixtureClient:
    """Predetermined calls for infrastructure validation only."""
    def complete(self, messages, role, tag, max_tokens=None, allow_empty=False):
        actions = ["[pwd()]", "[touch(file_name='nested/probe.txt')]",
                   "[mkdir(dir_name='nested')]", "[cd(folder='nested')]",
                   "[touch(file_name='probe.txt')]", "[ls()]", "###STOP"]
        return actions[int(tag.rsplit("step", 1)[1])]


def offline_check(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"id": "fixture_file_system_0", "involved_classes": ["GorillaFileSystem"],
             "initial_config": {"GorillaFileSystem": {"root": {"sandbox": {"type": "directory", "contents": {}}}}},
             "question": [[{"role": "user", "content": "Goal: Probe whether touch accepts paths, then create a file in a subdirectory."}]]}
    trajectory = run_episode(entry, FixtureClient(), max_steps=10, exploration=True)
    failed_step = trajectory["turns"][0]["steps"][1]
    assert trajectory["tool_calls"] == 6 and trajectory["tool_errors"] >= 1
    assert "error" in failed_step["responses"][0].lower()
    assert trajectory["turns"][0]["steps"][5]["responses"] == ['{"current_directory_content": ["probe.txt"]}']
    rule = {"initial_state": "The agent is in a directory and supplies a path as file_name.",
            "action_taken": "touch(file_name='nested/probe.txt')",
            "environmental_dynamics": "touch rejects file names containing a path; create the directory and cd into it before touch."}
    write_json(run_dir / "trajectory.fixture.json", trajectory)
    write_json(run_dir / "rules.fixture.json", [{"rule": rule, "origin": "handwritten_fixture_not_llm_extraction",
               "source": {"trajectory": "trajectory.fixture.json", "turn": 0, "step": 1,
                          "responses": failed_step["responses"]}}])
    (run_dir / "interaction.fixture.txt").write_text(interaction_text(trajectory) + "\n", encoding="utf-8")
    result = {"status": "passed", "validation_kind": "scripted_fixture_real_BFCL_environment",
              "upstream_commit": COMMIT, "real_llm_calls": 0,
              "empirical_baseline_complete": False,
              "checks": ["Official simulated API executes documented calls", "Invalid touch path produces an observable error",
                         "mkdir -> cd -> touch produces a file visible to ls", "Rule evidence links to a concrete failing step"],
              "warning": "Predetermined actions and handwritten rule validate plumbing only; no model SR/transfer claim."}
    write_json(run_dir / "validation.json", result)
    return result
