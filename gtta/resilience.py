"""Observable failure isolation and validated rule parsing for the DG runner."""
import json
import re
from collections import Counter

from .agent import interaction_text
from .io import append_jsonl, read_json, write_json
from .progress import event

VERSION = "resilient_v1"
# Required triple schema for Dynamics Grounding rules across extraction, filtering, and prompt injection.
FIELDS = ("initial_state", "action_taken", "environmental_dynamics")


class StageError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise StageError("parse_error", f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def validate_rules(value):
    """Validate that `value` is a JSON list of rule dicts with non-empty DG triple strings."""
    if not isinstance(value, list):
        raise StageError("parse_error", "Expected a rule array, not an error object or scalar")
    for index, rule in enumerate(value):
        if not isinstance(rule, dict) or any(not isinstance(rule.get(k), str) or not rule[k].strip() for k in FIELDS):
            raise StageError("schema_error", f"Rule {index} requires nonempty string fields: {', '.join(FIELDS)}")
    return value


def parse_rule_array(text):
    """Decode one top-level JSON array without salvaging inner arrays from errors.

    Handles an optional single markdown code fence or prose prefix, rejects
    duplicate JSON keys (via `unique_object`), and rejects responses containing
    multiple top-level JSON values.
    """
    text = text.strip()
    fences = [] if text.startswith(("[", "{")) else list(re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL))
    if fences:
        if len(fences) != 1:
            raise StageError("parse_error", "Multiple fenced JSON candidates")
        text = fences[0].group(1).strip()
    if not text.startswith(("[", "{")):
        # Permit a prose prefix only when it leads to a single structured value.
        starts = [i for i, ch in enumerate(text) if ch in "[{"]
        if not starts:
            raise StageError("parse_error", "Response contains no JSON value")
        text = text[starts[0]:]
    try:
        value, end = json.JSONDecoder(object_pairs_hook=unique_object).raw_decode(text)
    except ValueError as exc:
        raise StageError("parse_error", f"Invalid or truncated rule JSON: {exc}") from exc
    # Trailing prose is harmless; a second structured value is ambiguous.
    tail = text[end:].lstrip()
    if tail.startswith(("[", "{")):
        raise StageError("parse_error", "Multiple top-level JSON values")
    if not isinstance(value, list):
        raise StageError("parse_error", "Expected a rule array, not an error object or scalar")
    return value


def parse_rules(text):
    """Parse a single top-level JSON rule array and enforce the 3-field DG schema."""
    return validate_rules(parse_rule_array(text))


def observed_interaction(record, environment):
    """Format executed actions and tool feedback, excluding diagnostic state.

    Supports both `flexible` records (`record["trajectory"]`) and `official`
    handler records (`record["inference_log"]`). Returns `(formatted_text,
    feedback_count)` so callers can skip zero-observation episodes as
    `no_evidence` rather than extracting ungrounded rules.
    """
    if "trajectory" in record:
        trajectory = record["trajectory"]
        count = sum(len(s.get("responses", [])) for t in trajectory["turns"] for s in t["steps"])
        return interaction_text(trajectory), count
    lines = [f"Environment:\n{environment}"]
    count = 0
    for turn in record["inference_log"]:
        if not isinstance(turn, dict):
            continue  # initial/final privileged state logs are lists
        for msg in turn.get("begin_of_turn_query", []):
            if msg.get("role") == "user":
                lines.append("Goal: " + msg["content"].removeprefix("Goal: "))
        for key, step in turn.items():
            if not key.startswith("step_") or not step:
                continue
            actions = [s["content"] for s in step if s.get("role") == "assistant"]
            feedback = [s["content"] for s in step if s.get("role") == "tool"]
            if actions and feedback:
                lines.extend([f"Step {int(key[5:]) + 1}:", "Assistant: " + actions[-1],
                              "Environment: " + "\n".join(feedback)])
                count += len(feedback)
    return "\n".join(lines), count


class TaskAudit:
    def __init__(self, root, backend):
        self.root = root
        self.path = root / "pipeline_status" / f"{VERSION}_{backend}.json"
        self.data = read_json(self.path) if self.path.exists() else {
            "version": VERSION, "backend": backend, "stages": {}}

    def record(self, stage, task, status, **details):
        item = {"status": status, **details}
        self.data["stages"].setdefault(stage, {})[task] = item
        self.data["counts"] = {s: dict(Counter(v["status"] for v in tasks.values()))
                               for s, tasks in self.data["stages"].items()}
        write_json(self.path, self.data)
        write_json(self.root / "pipeline_status.json", self.data)
        if status.endswith("error"):
            append_jsonl(self.root / "failures.jsonl", {"stage": stage, "task": task, **item})
        event("task", f"{stage}/{task}: {status}")

    def degraded(self):
        return any(v["status"].endswith("error") or v["status"] == "no_evidence"
                   for tasks in self.data["stages"].values() for v in tasks.values())
