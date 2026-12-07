"""Read-only adapter over the pinned official GTTA/BFCL source (`r2llab/GTTA@24ba3040`).

Never edit `third_party/GTTA` in place. This module isolates all upstream
interaction behind a single boundary:
  1. Per-episode namespace (`gtta_<uuid>`) and `random.Random(42)` isolation
     around `multi_turn_utils.execute_multi_turn_func_call` so stateful simulator
     globals and randomized APIs (e.g., `VehicleControlAPI`) do not leak across
     episodes or between model and reference grading replays.
  2. `task_dynamics_v2` domain-scoped rule selection (`initial_config` key
     order) and clean fallback to `DEFAULT_SYSTEM_PROMPT` when zero rules apply.
  3. Exact upstream AST call decoding (`decode_calls`) and `multi_turn_checker`
     grading, kept separate from operational error detection (`api_error`).
"""
import ast
import copy
import importlib
import inspect
import json
import random
import subprocess
import sys
import uuid
from contextlib import contextmanager

from .io import ROOT, file_hash, read_jsonl

COMMIT = "24ba3040d3131ca49367ec12898e2150eb31aa5d"
DYNAMICS_PROMPT_VERSION = "task_dynamics_v2"
VENDOR = ROOT / "third_party/GTTA"
BFCL = VENDOR / "BFCLv3/berkeley-function-call-leaderboard"
DOMAINS = {
    "GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api",
    "MessageAPI": "message_api", "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking", "VehicleControlAPI": "vehicle_control",
}


def ensure_upstream():
    if not (BFCL / "bfcl").is_dir():
        raise RuntimeError("Missing official source. Run: python3 scripts/bootstrap.py")
    if str(BFCL) not in sys.path:
        sys.path.insert(0, str(BFCL))


def utils():
    ensure_upstream()
    return importlib.import_module("bfcl.eval_checker.multi_turn_eval.multi_turn_utils")


def base_benchmark():
    questions = BFCL / "data/BFCL_v3_multi_turn_base.json"
    labels = BFCL / "data/possible_answer/BFCL_v3_multi_turn_base.json"
    return read_jsonl(questions), read_jsonl(labels)


def pinned_benchmark_identity():
    ensure_upstream()
    revision = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(VENDOR), "status", "--porcelain", "--untracked-files=all"], text=True)
    if revision != COMMIT or changes:
        raise ValueError("Course runs require the clean pinned GTTA checkout")
    return {"revision": revision, "datasets": {
        name: file_hash(BFCL / "data" / name) for name in (
            "BFCL_v3_multi_turn_base.json", "possible_answer/BFCL_v3_multi_turn_base.json",
            "multi_turn_exploration.json")}}


def docs_for(classes):
    """Load official BFCLv3 tool JSON schemas for the given domain classes.

    Classes are sorted deterministically so prompt serialization order never
    depends on caller iteration order.
    """
    return [doc for cls in sorted(classes)
            for doc in read_jsonl(BFCL / "data/multi_turn_func_doc" / f"{DOMAINS[cls]}.json")]


def prompt(name):
    """Read an upstream prompt template file (e.g., goal synthesis or extraction)."""
    return (BFCL / "prompts" / name).read_text(encoding="utf-8")


def task_dynamics(environments, dynamics):
    """Select domain-scoped dynamics rules in `initial_config` key order.

    Matches upstream `BaseHandler` selection semantics (`task_dynamics_v2`):
    rules are keyed strictly by `environments` (`entry["initial_config"].keys()`)
    rather than `involved_classes` or the full 8-domain dictionary, avoiding
    irrelevant cross-domain prompt bloat.
    """
    if dynamics is None:
        return None
    return {env: dynamics[env] for env in environments if env in dynamics}


def dynamics_text(dynamics):
    """Serialize selected dynamics rules using the pinned BFCL flat format.

    Each rule object is dumped as one JSON line within its domain, and domains
    are concatenated directly without extra headers or separators to match
    upstream `env_dynamics_prompt` formatting.
    """
    return "".join("\n".join(json.dumps(item) for item in rules)
                   for rules in (dynamics or {}).values())


def system_prompt(classes, dynamics=None, exploration=False, *, environments=None):
    """Build the upstream BFCL system prompt for exploration or evaluation.

    Routes between three upstream templates:
      - `EXPLORATION_SYSTEM_PROMPT` when `exploration=True` (no rules injected).
      - `ENV_DYNAMICS_SYSTEM_PROMPT` only when at least one non-empty rule
        serializes into `text`.
      - `DEFAULT_SYSTEM_PROMPT` fallback when `text` is empty (preventing
        upstream's empty-placeholder `KeyError` and ensuring zero-rule tasks
        receive the exact baseline system prompt without an empty dynamics header).
    """
    ensure_upstream()
    # Direct callers default to their documented classes; episodes must supply
    # initial_config keys, which need not equal involved_classes (e.g. stateless APIs).
    selected = task_dynamics(classes if environments is None else environments, dynamics)
    text = dynamics_text(selected) if not exploration else ""
    if exploration:
        from bfcl.constants.exploration_prompts import EXPLORATION_SYSTEM_PROMPT
        template = EXPLORATION_SYSTEM_PROMPT
    elif text:
        from bfcl.constants.env_dynamics_prompt import ENV_DYNAMICS_SYSTEM_PROMPT
        template = ENV_DYNAMICS_SYSTEM_PROMPT
    else:
        from bfcl.constants.default_prompts import DEFAULT_SYSTEM_PROMPT
        template = DEFAULT_SYSTEM_PROMPT
    return template.format(functions=json.dumps(docs_for(classes), ensure_ascii=False),
                           environmental_dynamics=text)


def _resolve_value(node):
    """Reproduce upstream `resolve_ast_by_type` AST-to-value conversion.

    Faithful to `bfcl/model_handler/utils.py`: arithmetic `BinOp` arguments
    are evaluated via `eval(ast.unparse(node))`, bare `Name` identifiers become
    raw strings, and nested `Call` nodes render as call strings or nested dicts.
    """
    if isinstance(node, ast.Constant):
        return "..." if node.value is Ellipsis else node.value
    if isinstance(node, ast.UnaryOp):
        return -node.operand.value
    if isinstance(node, ast.List):
        return [_resolve_value(v) for v in node.elts]
    if isinstance(node, ast.Dict):
        return {_resolve_value(k): _resolve_value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp):
        return eval(ast.unparse(node))
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return ast.unparse(node) if not node.keywords else _resolve_call(node)
    if isinstance(node, ast.Tuple):
        return tuple(_resolve_value(v) for v in node.elts)
    if isinstance(node, ast.Subscript):
        try:
            return ast.unparse(node.body[0].value)
        except (AttributeError, TypeError, IndexError):
            return ast.unparse(node.value) + "[" + ast.unparse(node.slice) + "]"
    raise ValueError(f"Unsupported AST type: {type(node)}")


def _resolve_call(node):
    """Reproduce upstream `resolve_ast_call`: dotted names allowed, positional args dropped."""
    parts = []
    part = node.func
    while isinstance(part, ast.Attribute):
        parts.append(part.attr)
        part = part.value
    if isinstance(part, ast.Name):
        parts.append(part.id)
    name = ".".join(reversed(parts))
    # Upstream maps only keyword arguments (`node.keywords`) and discards `node.args`.
    return {name: {kw.arg: _resolve_value(kw.value) for kw in node.keywords}}


def _nested_repr(value):
    """Render resolved Python/nested-call values into executable BFCL call strings."""
    if isinstance(value, dict):
        if all(isinstance(v, dict) for v in value.values()):
            name, args = next(iter(value.items()))
            return f"{name}({', '.join(f'{k}={_nested_repr(v)}' for k, v in args.items())})"
        return "{" + ", ".join(f"'{k}': {_nested_repr(v)}" for k, v in value.items()) + "}"
    return repr(value)


def decode_calls(text):
    """Reproduce official `default_decode_execute_prompting` + `ast_parse` semantics.

    Bracket completion, `strip("[]'")`, attribute chains, and `BinOp`
    evaluation follow the pinned upstream handler verbatim. Undocumented
    functions decode successfully here and fail inside the official executor
    instead, matching upstream behavior. Any parse failure raises `ValueError`
    so the official episode loop ends the current turn.
    """
    cleaned = text.strip("`\n ")
    if not cleaned.startswith("["):
        cleaned = "[" + cleaned
    if not cleaned.endswith("]"):
        cleaned = cleaned + "]"
    try:
        parsed = ast.parse(cleaned.strip("[]'"), mode="eval").body
        nodes = [parsed] if isinstance(parsed, ast.Call) else list(parsed.elts)
        if not all(isinstance(n, ast.Call) for n in nodes):
            raise ValueError("Expected function call(s)")
        return [f"{name}({', '.join(f'{k}={_nested_repr(v)}' for k, v in args.items())})"
                for node in nodes for name, args in _resolve_call(node).items()]
    except Exception as e:
        # The official loop treats any decode failure identically: end the turn.
        raise ValueError(f"Undecodable model response ({type(e).__name__})") from e


def serialize(value, seen=None):
    """Serializable diagnostic state; never supplied to the policy or extractor."""
    seen = set() if seen is None else seen
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if id(value) in seen:
        return "<cycle>"
    seen = seen | {id(value)}
    if isinstance(value, dict):
        return {str(k): serialize(v, seen) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v, seen) for v in value]
    if hasattr(value, "__dict__"):
        return {k: serialize(v, seen) for k, v in vars(value).items()
                if not k.startswith("_") and k != "parent"}
    return str(value)


class Environment:
    """Isolated per-episode BFCL simulator wrapper.

    Upstream `execute_multi_turn_func_call` caches simulator class instances as
    module-level attributes on `multi_turn_utils` keyed by namespace/task ID,
    and `VehicleControlAPI` mutates Python's global `random` state. Wrapping
    each episode in a fresh `gtta_<uuid>` namespace with its own RNG snapshot
    prevents cross-episode state and randomness leakage.
    """
    def __init__(self, entry):
        self.entry = copy.deepcopy(entry)
        self.namespace = "gtta_" + uuid.uuid4().hex
        # Pin initial RNG state per episode so randomized simulator APIs remain
        # independent of preceding episodes without modifying upstream code.
        self.random_state = random.Random(42).getstate()
        self._instances = self.execute([])[1]

    def execute(self, calls):
        """Execute a step's decoded tool call list under the episode's RNG state."""
        # Upstream vehicle uses Python's global RNG. Isolate it per episode.
        outer_state = random.getstate()
        random.setstate(self.random_state)
        try:
            result = utils().execute_multi_turn_func_call(
                calls, self.entry["initial_config"], self.entry["involved_classes"],
                self.namespace, self.entry["id"], is_evaL_run=False)
            self.random_state = random.getstate()
            return result
        finally:
            random.setstate(outer_state)

    def state(self):
        """Return serialized simulator instance state for out-of-band diagnostics only."""
        return serialize(self._instances)

    def close(self):
        """Delete module-global simulator instances created under `self.namespace`."""
        module = utils()
        for key in list(vars(module)):
            if key.startswith(self.namespace + "_"):
                delattr(module, key)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def isolated_grading():
    """Isolate `multi_turn_checker` globals and RNG during model/reference replays."""
    namespace = "grade_" + uuid.uuid4().hex
    random_state = random.getstate()
    try:
        yield namespace
    finally:
        module = utils()
        for key in list(vars(module)):
            if key.startswith(namespace + "_"):
                delattr(module, key)
        random.setstate(random_state)


def grade(entry, decoded, ground_truth):
    """Evaluate executed call turns against BFCLv3 `multi_turn_checker`.

    `multi_turn_checker` grades both final simulator instance state and
    execution-response containment against a clean reference replay. All model
    call strings are revalidated with `decode_calls` before entering the
    official evaluator.
    """
    ensure_upstream()
    from bfcl.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    if len(decoded) != len(ground_truth):
        raise ValueError("Model and reference turn counts differ")
    # All model strings are revalidated before they reach the official evaluator.
    for turn in decoded:
        for step in turn:
            decode_calls("[" + ", ".join(step) + "]")
    with isolated_grading() as namespace:
        return serialize(multi_turn_checker(decoded, ground_truth, copy.deepcopy(entry),
                                            "multi_turn_base", namespace))


def api_error(response):
    """Operational tool-error heuristic (`Error during execution:` or JSON error flag).

    Used to count visible tool-execution failures during interaction; this is
    distinct from BFCL semantic task correctness (`grade`).
    """
    if response.startswith("Error during execution:"):
        return True
    try:
        value = json.loads(response)
    except (ValueError, TypeError):
        return False
    return isinstance(value, dict) and ("error" in value or value.get("success") is False)
