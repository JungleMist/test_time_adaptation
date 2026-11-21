"""BFCL paper DG replay using the pinned upstream handlers, loops and checker.

Separate from the historical pure-domain/dev-test CLI. No model calls in prepare/check.
"""
import argparse
import copy
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .client import Client, ModelError
from .agent import run_episode
from .decoding import settings as decoding_settings
from .io import ROOT, append_jsonl, digest, file_hash, read_json, read_jsonl, write_json
from .pipeline import RunIdentityError, cache, source_files
from .progress import event, run_logging, stage
from .resilience import VERSION, StageError, TaskAudit, observed_interaction, parse_rules, validate_rules
from .upstream import (BFCL, COMMIT, DOMAINS, DYNAMICS_PROMPT_VERSION, VENDOR,
                       ensure_upstream, isolated_grading, prompt, serialize, utils)

GPT = "gpt-4.1-2025-04-14"
QWEN = "Qwen/Qwen2.5-14B-Instruct"
DEFAULT_CONFIG = ROOT / "configs/bfcl_paper_dg.json"
SUBSTITUTION = "bfcl_paper_dg_model_substitution_v1"
ABC_PROTOCOL = "bfcl_dg_evidence_abc_v1"
RECOVERY_PROTOCOL = "bfcl_raw_repeat_recovery_v1"
RECOVERY_CONDITIONS = ("gtta_raw", "gtta_raw_recovery")
FILTER_ABLATION_PROTOCOL = "bfcl_dg_filter_ablation_v1"
FILTER_ABLATION_CONDITIONS = ("gtta_raw", "gtta_raw_exact_dedup", "gtta_evidence_filtered")
SUBSTITUTION_PROTOCOLS = (SUBSTITUTION, ABC_PROTOCOL, RECOVERY_PROTOCOL, FILTER_ABLATION_PROTOCOL)
ABC_CONDITIONS = ("no_adaptation", "gtta_raw", "gtta_evidence_filtered")
PACKAGES = ("openai", "overrides", "tenacity", "tree-sitter", "tree-sitter-java",
            "tree-sitter-javascript", "mpmath", "requests", "tqdm", "transformers")


def validate(cfg):
    substitute = cfg.get("protocol") in SUBSTITUTION_PROTOCOLS
    if cfg.get("protocol") not in ("bfcl_paper_dg_v1", *SUBSTITUTION_PROTOCOLS) or cfg.get("category") != "multi_turn_base":
        raise ValueError("Paper DG requires the complete multi_turn_base category")
    if cfg.get("exploration_source") not in ("upstream_artifact", "resynthesized"):
        raise ValueError("Unknown exploration source")
    expected = [cfg["llm"]["models"]["policy"]] if substitute else [GPT, QWEN]
    if cfg.get("policies") != expected:
        source = "[llm.models.policy]" if substitute else "the original paper policy list"
        raise ValueError(f"policies must match {source}: expected {expected!r}, got {cfg.get('policies')!r}")
    if not substitute and cfg.get("policy_temperature") != 0:
        raise ValueError(f"policy_temperature must be 0, got {cfg.get('policy_temperature')!r}")
    abc = cfg["protocol"] == ABC_PROTOCOL
    if "policy_max_tokens" in cfg:
        cap = cfg["policy_max_tokens"]
        if not abc or type(cap) is not int or cap < 1:
            raise ValueError("policy_max_tokens requires ABC and a positive integer")
    if abc and (cfg.get("exploration_source") != "upstream_artifact" or cfg.get("policy_temperature") != 0):
        raise ValueError("ABC requires the published exploration tasks and policy temperature 0")
    conditions = list(ABC_CONDITIONS) if abc else ["no_adaptation", "gtta_filtered"]
    if cfg["protocol"] == RECOVERY_PROTOCOL:
        conditions = list(RECOVERY_CONDITIONS)
    if cfg["protocol"] == FILTER_ABLATION_PROTOCOL:
        conditions = list(FILTER_ABLATION_CONDITIONS)
    if cfg.get("conditions") != conditions:
        raise ValueError(f"Conditions must be {conditions}")
    llm = cfg["llm"]
    if (not substitute and llm["models"] != {"policy": GPT, "goals": "gpt-4o", "extract": "gpt-4o", "filter": "o3"}) or (
        set(llm["models"]) != {"policy", "goals", "extract", "filter"} or
        any(not isinstance(v, str) or not v.strip() for v in llm["models"].values())):
        raise ValueError("Unexpected stage models")
    if not substitute and (llm.get("temperature") != 0 or llm.get("max_tokens") is not None or llm.get("extra_body")):
        raise ValueError("Paper GPT policy uses temperature 0, no output cap or extra parameters")
    if not substitute and llm.get("sampling") != {"goals": {"temperature": 1.0, "top_p": .95},
                                                "extract": {"temperature": None}, "filter": {"temperature": None}}:
        raise ValueError("Stage sampling differs from the official notebooks")
    if not substitute and (llm["base_url"] not in ("", "https://api.openai.com/v1") or not llm.get("require_api_key")):
        raise ValueError("Paper GPT models require the original OpenAI service")
    if not substitute and llm["api_key_env"] != "OPENAI_API_KEY":
        raise ValueError("Official OpenAIHandler reads OPENAI_API_KEY")
    decoding = decoding_settings(cfg.get("decoding"))
    # extra_body stays forbidden except for chat-template flags (e.g. disabling the
    # substitute model's thinking mode), which never touch controlled sampling settings.
    if (abc or cfg["protocol"] in (RECOVERY_PROTOCOL, FILTER_ABLATION_PROTOCOL)) and (decoding["mode"] != "flexible" or decoding["repair_attempts"] != 1
                or set(llm.get("extra_body") or {}) - {"chat_template_kwargs"}
                or any(llm.get("sampling", {}).get(role, {}).get("temperature") != 0
                       for role in ("extract", "filter"))
                or "temperature" in llm.get("sampling", {}).get("policy", {})):
        raise ValueError("ABC requires flexible decoding with one repair and fixed stage temperatures")
    if not substitute and decoding["mode"] != "official":
        raise ValueError("Paper-aligned runs require the original decoder without recovery/repair")


def load_config(path):
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        import yaml
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("YAML config must be a mapping")
        return value
    return read_json(path)


def policy_slug(cfg, policy):
    if policy not in cfg["policies"]:
        raise ValueError("Policy is not configured for this run")
    return "model" if cfg["protocol"] in SUBSTITUTION_PROTOCOLS else ("gpt41" if policy == GPT else "qwen25_14b")


def full_entries():
    return read_jsonl(BFCL / "data/BFCL_v3_multi_turn_base.json")


def exploration_entries():
    # Deliberately preserve the published notebook's unwrapped scenarios/MessageAPI workaround.
    return read_jsonl(BFCL / "data/multi_turn_exploration.json")


def coverage():
    rows, goals = full_entries(), exploration_entries()
    counts = Counter(c for r in rows for c in r["involved_classes"])
    goal_counts = Counter(c for r in goals for c in r["involved_classes"])
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200 or set(counts) != set(DOMAINS):
        raise ValueError("Unexpected upstream main-task coverage")
    if len(goals) != 80 or len({r["id"] for r in goals}) != 80 or goal_counts != Counter({c: 10 for c in DOMAINS}):
        raise ValueError("Expected 10 published exploration tasks per environment")
    return {"category": "multi_turn_base", "tasks_per_condition": len(rows),
            "pure_domain_tasks": sum(len(r["involved_classes"]) == 1 for r in rows),
            "mixed_domain_tasks": sum(len(r["involved_classes"]) > 1 for r in rows),
            "domain_task_incidence": dict(sorted(counts.items())),
            "exploration_tasks": len(goals), "exploration_per_domain": dict(sorted(goal_counts.items())),
            "evaluation_episodes": 200 * 2 * 2, "evaluation_ids": [r["id"] for r in rows],
            "exploration_ids": [r["id"] for r in goals]}


def versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def jsonable(value):
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump())
    if isinstance(value, dict):
        # Environment state can mix numeric IDs with string keys. Normalize
        # before hashing, just as JSON persistence does, so cache reloads agree.
        result = {}
        for key, item in value.items():
            key = str(key)
            if key in result:
                raise ValueError(f"Duplicate JSON object key after normalization: {key!r}")
            result[key] = jsonable(item)
        return result
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return serialize(value)


@contextmanager
def flags(exploration=False, dynamics=False):
    updates = {"USE_EXPLORATION_PROMPT": str(exploration), "USE_ENV_DYNAMICS_PROMPT": str(dynamics),
               "USE_TUTORIAL_PROMPT": "False", "PA_STEPS": "0", "PA_LR": "0"}
    old = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def official_episode(entry, handler, exploration=False, dynamics=None):
    """Call the actual upstream methods, including the original >20 boundary."""
    entry = copy.deepcopy(entry)
    entry["function"] = [d for cls in entry["involved_classes"]
                         for d in read_jsonl(BFCL / "data/multi_turn_func_doc" / f"{DOMAINS[cls]}.json")]
    namespace = "paper_" + uuid.uuid4().hex
    handler.model_name_underline_replaced = namespace
    handler.environment_dynamics = dynamics
    try:
        with flags(exploration, dynamics is not None):
            method = (handler.inference_multi_turn_prompting_exploration if exploration
                      else handler.inference_multi_turn_prompting)
            result, metadata = method(entry, include_input_log=False, exclude_state_log=False)
        return jsonable({"id": entry["id"], "result": result, **metadata})
    finally:
        for key in list(vars(utils())):
            if key.startswith(namespace + "_"):
                delattr(utils(), key)


def format_interaction(record, environment):
    """Literal extract_dynamics.ipynb formatter; raise on unsupported step shapes."""
    turn = record["inference_log"][1]
    goal = turn["begin_of_turn_query"][1]["content"].replace("Goal: ", "").strip()
    output = "Environment:\n" + environment + "\nGoal:\n" + goal + "\nInteraction Log:\n"
    for key, step in turn.items():
        if key == "begin_of_turn_query" or not step:
            continue
        step_number = int(re.search(r"step_(\d+)", key).group(1)) + 1
        output += f"Step {step_number}:\n"
        if len(step) == 2:
            continue
        if len(step) != 3:
            raise ValueError(f"Upstream extraction notebook cannot format {record['id']}/{key}: "
                             f"{len(step)} log items; no silent protocol repair")
        output += f"Assistant: {step[0]['content']}\nEnvironment: {step[2]['content']}\n"
    return output


def extraction_array(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    value = json.loads(match.group(0) if match else text)
    if not isinstance(value, list):
        raise ValueError("Official dynamics extraction did not produce an array")
    # Match the notebook's explicit cleanup; retain original responses in the ledger.
    return [r for r in value if isinstance(r, dict)]


def score(record, entry, ground_truth, decoder):
    """Mirror eval_runner.multi_turn_runner without importing unrelated provider SDKs."""
    from bfcl.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response
    raw = record["result"]
    if not isinstance(raw, list) or len(raw) != len(ground_truth):
        return {"valid": False, "error_type": "multi_turn:force_terminated"}
    if "trajectory" in record:
        trajectory = record["trajectory"]
        if any(turn["stop_reason"] == "generation_limit" for turn in trajectory["turns"]):
            return {"valid": False, "error_type": "pipeline:generation_limit"}
        if trajectory["step_limit_hits"]:
            return {"valid": False, "error_type": "pipeline:step_limit"}
        with isolated_grading() as namespace:
            return jsonable(multi_turn_checker(trajectory["decoded"], ground_truth,
                                              copy.deepcopy(entry), "multi_turn_base", namespace))
    decoded = []
    for turn in raw:
        decoded_turn = []
        for step in turn:
            try:
                calls = decoder(step)
                if not is_empty_execute_response(calls):
                    decoded_turn.append(calls)
            except Exception:
                continue
        decoded.append(decoded_turn)
    # No additional step-limit failure rule: use exactly the official checker's result.
    with isolated_grading() as namespace:
        return jsonable(multi_turn_checker(decoded, ground_truth, copy.deepcopy(entry), "multi_turn_base", namespace))


class PaperRun:
    strict_task_errors = False

    evidence_experiment = False
    frozen_rules_protocol = None

    def fingerprint_sources(self):
        return source_files()

    def __init__(self, config_path, run_dir, verify_fingerprints=False):
        self.verify_fingerprints = verify_fingerprints
        self.cfg = load_config(config_path)
        validate(self.cfg)
        if (self.cfg["protocol"] == ABC_PROTOCOL) != self.evidence_experiment:
            raise ValueError("Use the ABC runner for the evidence experiment configuration")
        if self.cfg["protocol"] in (RECOVERY_PROTOCOL, FILTER_ABLATION_PROTOCOL) and self.cfg["protocol"] != self.frozen_rules_protocol:
            raise ValueError("Use the matching frozen rules runner")
        self.substitution = self.cfg["protocol"] in SUBSTITUTION_PROTOCOLS
        self.decoding = decoding_settings(self.cfg.get("decoding"))
        self.backend = self.decoding["mode"]
        self.coverage = coverage()
        self.coverage["evaluation_episodes"] = 200 * len(self.cfg["conditions"]) * len(self.cfg["policies"])
        ensure_upstream()
        commit = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(VENDOR), "status", "--porcelain", "--untracked-files=no"], text=True)
        if self.verify_fingerprints and (commit != COMMIT or dirty):
            raise ValueError("Official replay requires the clean pinned upstream commit")
        sources = self.fingerprint_sources()
        for name in ("data/multi_turn_exploration.json", "notebooks/synthesize_exploration.ipynb",
                     "notebooks/extract_dynamics.ipynb"):
            sources[str((BFCL / name).relative_to(ROOT))] = file_hash(BFCL / name)
        for p in (BFCL / "bfcl/model_handler").rglob("*.py"):
            sources[str(p.relative_to(ROOT))] = file_hash(p)
        identity = {"config": self.cfg, "coverage": self.coverage, "sources": sources,
                    "upstream_commit": commit, "python": sys.version,
                    "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))}
        self.run = Path(run_dir)
        path = self.run / "manifest.json"
        if path.exists():
            if self.verify_fingerprints and read_json(path)["identity"] != identity:
                raise RunIdentityError("Paper run inputs/runtime changed; use a new run directory")
        else:
            if self.run.exists() and any(self.run.iterdir()):
                raise ValueError("Nonempty paper run directory without a manifest")
            write_json(path, {"identity": identity, "empirical_status_at_creation": "not_started",
                              "protocol_notes": "Paper scope/temperature; pinned official handlers and loops. "
                              "Published exploration inputs preserved including notebook quirks. "
                              "Not a claim of recovered author run metadata or matching scores."})
            for source in (ROOT / "gtta").rglob("*.py"):
                target = self.run / "source_snapshot" / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            write_json(self.run / "config.snapshot.json", self.cfg)
            (self.run / "requirements.freeze.txt").write_text("".join(
                f"{name}=={version}\n" for name, version in identity["packages"].items()), encoding="utf-8")
        self.identity = digest(identity)
        self.runtime_identity = identity
        self.ledger = self.run / "requests.jsonl"
        self.client = Client(self.cfg["llm"], self.ledger)
        self.audit = TaskAudit(self.run, self.backend)
        self.handlers = {}

    def cached(self, name, inputs, fn):
        return cache(self.run / f"{name}.json", [self.identity, inputs], fn,
                     verify_fingerprints=self.verify_fingerprints)

    def task(self, stage_name, task_id, inputs, compute, validator=None):
        # New namespaces keep legacy, unvalidated caches as historical evidence.
        snapshot = self.run / "runtime_metadata" / self.identity
        if not (snapshot / "manifest.json").exists():
            for source in (ROOT / "gtta").rglob("*.py"):
                target = snapshot / "source_snapshot" / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            write_json(snapshot / "manifest.json", {"identity": self.runtime_identity,
                                                    "pipeline": self.pipeline_metadata()})
        name = f"{VERSION}/{self.backend}/{stage_name}/{task_id}"
        if stage_name == "evaluation" and self.backend == "flexible":
            # Fingerprint checks are optional; a new path is required to avoid
            # silently reusing episodes generated with global rule injection.
            name = f"{VERSION}/{self.backend}/{stage_name}/{DYNAMICS_PROMPT_VERSION}/{task_id}"
        def checked():
            value = compute()
            if validator:
                validator(value)
            return value
        try:
            value = self.cached(name, inputs, checked)
            if validator:
                validator(value)
        except Exception as exc:
            if isinstance(exc, (OSError, ImportError, AssertionError, RunIdentityError)):
                raise  # storage, dependency and invariant failures are not model failures
            if self.verify_fingerprints and str(exc).startswith("Stale/modified stage artifact"):
                raise
            provider_error = isinstance(exc, ModelError) or type(exc).__module__.startswith("openai")
            status = exc.status if isinstance(exc, StageError) else "request_error" if provider_error else "task_error"
            self.audit.record(stage_name, task_id, status, error_type=type(exc).__name__, error=str(exc),
                              traceback=traceback.format_exc())
            if self.strict_task_errors:
                raise
            return None
        self.audit.record(stage_name, task_id, "valid_empty" if value == [] else "success",
                          cache=name + ".json", **({"rule_count": len(value)} if isinstance(value, list) else {}))
        return value

    def episode_client(self, cfg):
        return Client(cfg, self.ledger)

    def episode(self, entry, policy, handler=None, exploration=False, dynamics=None, repeat_recovery=False):
        if self.backend == "official":
            if handler is None:
                if policy not in self.handlers:
                    self.handlers[policy] = self.handler(policy)
                handler = self.handlers[policy]
            return official_episode(entry, handler, exploration=exploration, dynamics=dynamics)
        cfg = copy.deepcopy(self.cfg["llm"])
        cfg["models"]["policy"] = policy
        cfg["temperature"] = self.cfg["policy_temperature"]
        client = self.episode_client(cfg)
        try:
            trajectory = run_episode(entry, client, 21, dynamics=dynamics, exploration=exploration,
                                     tag_prefix=self.current_tag.rsplit("/", 1)[0] + "/", decoding=self.decoding,
                                     improve_exploration=exploration and self.cfg["protocol"] == ABC_PROTOCOL,
                                     **({"policy_max_tokens": self.cfg["policy_max_tokens"]}
                                        if not exploration and "policy_max_tokens" in self.cfg else {}),
                                     **({"repeat_recovery": True} if repeat_recovery else {}))
        finally:
            self.client.total_requests = client.total_requests
        result = [["[" + ", ".join(s["calls"]) + "]" if s.get("calls") else s["assistant"]
                   for s in turn["steps"]] for turn in trajectory["turns"]]
        return {"id": entry["id"], "result": result, "trajectory": trajectory,
                "decoding": self.decoding, "episode_backend": "flexible_agent_v1"}

    def check(self):
        deps = versions()
        blockers = []
        required = tuple(p for p in PACKAGES if p != "transformers")
        missing = [p for p in required if deps[p] is None]
        if missing:
            blockers.append("Missing handler dependencies: " + ", ".join(missing))
        if not self.cfg["llm"]["base_url"]:
            blockers.append("llm.base_url is intentionally blank; configure the model provider endpoint before a live run")
        key_env = self.cfg["llm"].get("api_key_env")
        if self.cfg["llm"].get("require_api_key", True) and not (key_env and os.environ.get(key_env)):
            blockers.append(f"{key_env or 'llm.api_key_env'} is not configured in this process")
        if self.substitution:
            value = {"coverage": self.coverage, "packages": deps, "blockers": blockers,
                     "model_availability_checked": False, "paid_requests_sent": 0,
                     "estimated_dollar_cost": None, "empirical_complete": False,
                     "protocol": self.cfg["protocol"], "paper_original_models": False}
            write_json(self.run / "preflight.json", value)
            return value
        model_path = os.environ.get(self.cfg["qwen"]["model_path_env"])
        if not model_path or not Path(model_path).is_dir():
            blockers.append("GTTA_QWEN_MODEL_PATH must point to the original Qwen model/tokenizer directory")
        if not self.cfg["qwen"]["base_url"]:
            blockers.append("qwen.base_url is intentionally blank; configure the original-model GPU completions server before a live run")
        if deps["transformers"] is None:
            blockers.append("Qwen replay requires transformers and a GPU completions server (vLLM 0.7.3)")
        value = {"coverage": self.coverage, "packages": deps, "blockers": blockers,
                 "model_availability_checked": False, "paid_requests_sent": 0,
                 "estimated_dollar_cost": None, "empirical_complete": False}
        write_json(self.run / "preflight.json", value)
        return value

    def handler(self, policy):
        from openai import OpenAI
        # Avoid inherited shell flags accidentally loading a dynamics file in __init__.
        with flags():
            if self.substitution:
                policy_slug(self.cfg, policy)
                cfg = self.cfg["llm"]
                if not cfg["base_url"]:
                    raise ModelError("llm.base_url is blank; no model request sent")
                key_env = cfg.get("api_key_env")
                key = os.environ.get(key_env) if key_env else None
                if cfg.get("require_api_key", True) and not key:
                    raise ModelError(f"{key_env or 'llm.api_key_env'} is not configured; no model request sent")
                from bfcl.model_handler.api_inference.openai import OpenAIHandler
                from bfcl.model_handler.base_handler import BaseHandler
                from bfcl.model_handler.model_style import ModelStyle
                # Keep the original handler methods, but do not require an OpenAI key
                # or construct its default client before connecting the substitute.
                handler = OpenAIHandler.__new__(OpenAIHandler)
                BaseHandler.__init__(handler, policy, temperature=self.cfg["policy_temperature"])
                handler.model_style = ModelStyle.OpenAI
                handler.client = OpenAI(api_key=key or "local-no-auth", base_url=cfg["base_url"],
                                        timeout=cfg["timeout_seconds"], max_retries=cfg.get("retries", 2))
                original_generate = handler.generate_with_backoff

                def generate(**kwargs):
                    for name in ("temperature", "top_p"):
                        kwargs.pop(name, None)
                    sampling = {"temperature": self.cfg["policy_temperature"]}
                    sampling.update(cfg.get("sampling", {}).get("policy", {}))
                    kwargs.update({k: v for k, v in sampling.items() if v is not None})
                    if cfg.get("max_tokens") is not None:
                        kwargs["max_tokens"] = cfg["max_tokens"]
                    if cfg.get("extra_body"):
                        kwargs["extra_body"] = cfg["extra_body"]
                    return original_generate(**kwargs)

                handler.generate_with_backoff = generate
            elif policy == GPT:
                if not self.cfg["llm"]["base_url"]:
                    raise ModelError("llm.base_url is blank; no model request sent")
                if not os.environ.get("OPENAI_API_KEY"):
                    raise ModelError("OPENAI_API_KEY is not configured; no model request sent")
                from bfcl.model_handler.api_inference.openai import OpenAIHandler
                handler = OpenAIHandler(GPT, temperature=0)
                # Explicit URL prevents OPENAI_BASE_URL from silently substituting providers.
                handler.client.close()
                handler.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=self.cfg["llm"]["base_url"])
            elif policy == QWEN:
                if not self.cfg["qwen"]["base_url"]:
                    raise ModelError("qwen.base_url is blank; no model request sent")
                from transformers import AutoConfig, AutoTokenizer
                from bfcl.model_handler.local_inference.qwen import QwenHandler
                path = os.environ.get(self.cfg["qwen"]["model_path_env"])
                if not path or not Path(path).is_dir():
                    raise ModelError("Set GTTA_QWEN_MODEL_PATH to the original model/tokenizer directory")
                artifacts = {str(p.relative_to(path)): file_hash(p) for p in sorted(Path(path).rglob("*")) if p.is_file()}
                self.cached("qwen_artifacts", artifacts, lambda: artifacts)
                handler = QwenHandler(QWEN, temperature=0)
                handler.model_path_or_id = QWEN
                handler.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                model_config = AutoConfig.from_pretrained(path, local_files_only=True)
                handler.max_context_length = model_config.max_position_embeddings
                handler.client = OpenAI(base_url=self.cfg["qwen"]["base_url"], api_key="EMPTY")
            else:
                raise ValueError("Unknown paper policy")
        original = handler._query_prompting

        def audited(inference_data):
            if self.client.total_requests >= self.cfg["llm"]["max_requests"]:
                raise ModelError("Paper run request budget reached")
            record = {"role": "policy", "requested_model": policy,
                      "tag": self.current_tag, "messages": jsonable(copy.deepcopy(inference_data["message"])),
                      "sampling": {"temperature": self.cfg["policy_temperature"],
                                   **self.cfg["llm"].get("sampling", {}).get("policy", {})}}
            event("request", f"START {self.current_tag}; model={policy}; request={self.client.total_requests + 1}")
            try:
                response, latency = original(inference_data)
                record.update(status="ok", response=jsonable(response), latency_seconds=latency,
                              inference_input=jsonable(inference_data.get("inference_input_log")))
                event("request", f"DONE {self.current_tag}; {latency:.1f}s")
                return response, latency
            except Exception as e:
                record.update(status="error", error_type=type(e).__name__)
                event("request", f"FAILED {self.current_tag}; {type(e).__name__}")
                raise
            finally:
                append_jsonl(self.ledger, record)
                self.client.total_requests += 1
        handler._query_prompting = audited
        return handler

    @stage
    def synthesize(self):
        """Optional fresh goal generation; published-goal replay does not call this."""
        generated = []
        for cls, environment in DOMAINS.items():
            docs = read_jsonl(BFCL / "data/multi_turn_func_doc" / f"{environment}.json")
            def generate(environment=environment, docs=docs):
                text = self.client.complete([
                    {"role": "system", "content": prompt("goal_synthesis.txt").replace("${N}", "10")},
                    {"role": "user", "content": f"Environment: {environment}\nFunctions: " + "\n".join(json.dumps(d) for d in docs)}
                ], "goals", f"synthesize/{environment}")
                goals = json.loads(text)
                if not isinstance(goals, list) or len(goals) != 10 or any(not isinstance(g, str) or not g.strip() for g in goals):
                    raise ValueError("Expected 10 exploration goal strings")
                return goals
            goals = self.task("goals", environment, docs, generate)
            if goals is None:
                continue
            templates = [r for r in exploration_entries() if r["involved_classes"] == [cls]]
            for entry, goal in zip(templates, goals):
                entry = copy.deepcopy(entry)
                entry["question"] = [[{"role": "user", "content": "Goal: " + goal}]]
                generated.append(entry)
        write_json(self.run / "resynthesized_exploration.json", generated)
        return generated

    @stage
    def explore(self):
        rows = exploration_entries() if self.cfg["exploration_source"] == "upstream_artifact" else self.synthesize()
        output = []
        policy = self.cfg["llm"]["models"]["policy"]
        for index, entry in enumerate(rows, 1):
            event("progress", f"explore {index}/{len(rows)} {entry['id']}")
            self.current_tag = f"explore/{entry['id']}"
            record = self.task("exploration", entry["id"], [entry, self.decoding],
                               lambda entry=entry: self.episode(entry, policy, exploration=True))
            if record is not None:
                output.append(record)
        return output

    @stage
    def extract(self):
        records = self.explore()
        grouped = {cls: [] for cls in DOMAINS}
        by_id = {r["id"]: r for r in exploration_entries()}
        for index, record in enumerate(records, 1):
            task_id = record["id"]
            event("progress", f"extract {index}/{len(records)} {task_id}")
            cls = by_id[task_id]["involved_classes"][0]
            try:
                text, observations = observed_interaction(record, DOMAINS[cls])
            except (KeyError, TypeError, ValueError) as exc:
                self.audit.record("extraction", task_id, "format_error", error=str(exc))
                continue
            if not observations:
                self.audit.record("extraction", task_id, "no_evidence", rule_count=0)
                continue
            def extract_one(text=text, task_id=task_id):
                return parse_rules(self.client.complete([
                    {"role": "system", "content": prompt("env_dynamics.txt")},
                    {"role": "user", "content": text}], "extract", f"extract/{task_id}"))
            rules = self.task("extraction", task_id, text, extract_one, validate_rules)
            if rules is not None:
                grouped[cls].extend(rules)
        write_json(self.run / "environment_dynamics.raw.json", grouped)
        return grouped

    @stage
    def filter(self):
        raw = self.extract()
        grouped = {}
        for index, (cls, rules) in enumerate(raw.items(), 1):
            event("progress", f"filter {index}/{len(raw)} {cls}; input_rules={len(rules)}")
            if not rules:
                grouped[cls] = []
                self.audit.record("filtering", cls, "no_input_rules", rule_count=0)
                continue
            def filter_one(cls=cls, rules=rules):
                return parse_rules(self.client.complete([
                    {"role": "system", "content": prompt("filter_env_dynamics.txt")},
                    {"role": "user", "content": f"Environment: {cls}\nDynamics: {json.dumps(rules)}"}
                ], "filter", f"filter/{cls}"))
            value = self.task("filtering", cls, rules, filter_one, validate_rules)
            # Explicit failure is retained in pipeline_status, never a successful empty cache.
            grouped[cls] = value if value is not None else []
        write_json(self.run / "environment_dynamics.filtered.json", grouped)
        return grouped

    def pipeline_metadata(self):
        return {"version": VERSION, "decoding": self.decoding,
                "dynamics_prompt_version": DYNAMICS_PROMPT_VERSION if self.backend == "flexible" else "upstream",
                "backend": self.backend, "task_failure_isolation": True,
                "validated_rules": True, "skip_no_evidence": True,
                "runtime_metadata": f"runtime_metadata/{self.identity}/manifest.json"}

    def frozen_inputs(self):
        return {"identity": self.identity,
                "rules_sha256": file_hash(self.run / "environment_dynamics.filtered.json"),
                "evaluation_ids": coverage()["evaluation_ids"], "pipeline": self.pipeline_metadata(),
                "adaptation_counts": {k: v for k, v in self.audit.data.get("counts", {}).items()
                                      if k != "evaluation"}}

    @stage
    def freeze(self):
        self.filter()
        value = self.frozen_inputs()
        path = self.run / "evaluation.freeze.json"
        if self.verify_fingerprints and path.exists() and read_json(path) != value:
            raise ValueError("Paper evaluation freeze changed")
        write_json(path, value)
        return value

    def evaluation_order(self, entries):
        for condition in self.cfg["conditions"]:
            for index, entry in enumerate(entries, 1):
                yield index, entry, condition

    def evaluation_rules(self):
        return {"gtta_filtered": read_json(self.run / "environment_dynamics.filtered.json")}

    @stage
    def evaluate(self, policies):
        lock_path = self.run / "evaluation.freeze.json"
        if not lock_path.exists():
            raise ValueError("Run freeze after extraction/filtering before evaluating")
        lock = read_json(lock_path)
        if self.verify_fingerprints and lock != self.frozen_inputs():
            raise ValueError("Frozen inputs changed")
        rule_sets = self.evaluation_rules()
        labels = {r["id"]: r["ground_truth"] for r in read_jsonl(BFCL / "data/possible_answer/BFCL_v3_multi_turn_base.json")}
        for policy in policies:
            slug = policy_slug(self.cfg, policy)
            conditions = self.cfg["conditions"]
            outputs = {condition: ([], []) for condition in conditions}
            entries = full_entries()
            for index, entry, condition in self.evaluation_order(entries):
                records, scores = outputs[condition]
                event("progress", f"evaluate {slug}/{condition} {index}/{len(entries)} {entry['id']}")
                dynamics = rule_sets.get(condition)
                self.current_tag = f"evaluate/{slug}/{condition}/{entry['id']}"
                task_id = f"{slug}/{condition}/{entry['id']}"
                record = self.task("evaluation", task_id, [entry, dynamics, self.decoding],
                    lambda entry=entry, dynamics=dynamics: self.episode(entry, policy, dynamics=dynamics,
                        **({"repeat_recovery": True} if condition == "gtta_raw_recovery" else {})))
                if record is None:
                    record = {"id": entry["id"], "result": [[] for _ in entry["question"]],
                              "runtime_failure": True}
                    result = {"valid": False, "error_type": "pipeline:episode_error"}
                else:
                    try:
                        # Flexible records are scored from the exact executed calls.
                        from .decoding.official import decode_calls
                        result = score(record, entry, labels[entry["id"]], decode_calls)
                    except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                        result = {"valid": False, "error_type": "pipeline:grading_error"}
                        self.audit.record("evaluation", task_id, "grading_error", error=str(exc))
                records.append(record)
                scores.append({"id": entry["id"], **result})
                event("score", f"{self.current_tag}; valid={scores[-1]['valid']}")
            for condition, (records, scores) in outputs.items():
                target = self.run / f"official_results/{slug}/{condition}/BFCL_v3_multi_turn_base_result.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
                write_json(self.run / f"scores/{slug}/{condition}.json", scores)
        return self.report()

    @stage
    def report(self):
        results = {}
        for policy in self.cfg["policies"]:
            slug = policy_slug(self.cfg, policy)
            results[slug] = {}
            for condition in self.cfg["conditions"]:
                path = self.run / f"scores/{slug}/{condition}.json"
                if path.exists():
                    rows = read_json(path)
                    if [r["id"] for r in rows] != coverage()["evaluation_ids"]:
                        raise ValueError("Incomplete or mismatched main-result coverage")
                    results[slug][condition] = {"tasks": 200, "successes": sum(bool(r["valid"]) for r in rows),
                                               "task_success_rate": sum(bool(r["valid"]) for r in rows) / 200}
        complete = all(len(group) == len(self.cfg["conditions"]) for group in results.values())
        value = {"results": results, "empirical_complete": complete and not self.audit.degraded(),
                 "evaluation_coverage_complete": complete, "pipeline_degraded": self.audit.degraded(),
                 "pipeline_counts": self.audit.data.get("counts", {}),
                 "reproduction_differences": self.pipeline_metadata(),
                 "protocol": self.cfg["protocol"], "models": self.cfg["llm"]["models"],
                 "paper_original_models": not self.substitution,
                 "paper_reference_only": {"gpt41": {"no_adaptation": .555, "gtta_filtered": .64},
                                          "qwen25_14b": {"no_adaptation": .185, "gtta_filtered": .22}},
                 "note": "Paper values are targets, never measurements from this run."}
        write_json(self.run / "summary.json", value)
        return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "check", "synthesize", "explore", "extract", "filter", "freeze", "evaluate", "run", "report"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--policy", choices=["all", "gpt41", "qwen25_14b", "model"], default="all")
    parser.add_argument("--verify-fingerprints", action="store_true", help="Verify run identity, cache hashes and frozen inputs (disabled by default for debugging)")
    parser.add_argument("--reuse-adaptation-from", type=Path,
                        help="During ABC prepare, verify and import exploration/extraction caches")
    args = parser.parse_args(argv)
    if args.run_dir is None:
        args.run_dir = ROOT / "outputs" / args.config.stem
    try:
        runner = PaperRun
        protocol = load_config(args.config).get("protocol")
        if protocol == ABC_PROTOCOL:
            from .evidence_abc import EvidenceRun
            runner = EvidenceRun
        if protocol == RECOVERY_PROTOCOL:
            from .repeat_recovery import RecoveryRun
            runner = RecoveryRun
        if protocol == FILTER_ABLATION_PROTOCOL:
            from .filter_ablation import FilterAblationRun
            runner = FilterAblationRun
        if protocol in (RECOVERY_PROTOCOL, FILTER_ABLATION_PROTOCOL) and args.command not in (
            "check", "prepare", "freeze", "evaluate", "run", "report"
        ):
            raise ValueError("This evaluation uses frozen rules")
        if args.reuse_adaptation_from and (protocol != ABC_PROTOCOL or args.command != "prepare"):
            raise ValueError("--reuse-adaptation-from requires prepare with an ABC config")
        run = runner(args.config, args.run_dir, verify_fingerprints=args.verify_fingerprints)
        with run_logging(run.run, args.command):
            event("run", f"fingerprint verification={args.verify_fingerprints or runner is not PaperRun}")
            if args.command in ("prepare", "check"):
                result = run.check()
                if args.reuse_adaptation_from:
                    imported = run.reuse_adaptation(args.reuse_adaptation_from)
                    result["adaptation_import"] = imported["imported"]
            elif args.command in ("run", "evaluate"):
                policies = run.cfg["policies"] if args.policy in ("all", "model") else [GPT if args.policy == "gpt41" else QWEN]
                for policy in policies:
                    policy_slug(run.cfg, policy)
                if args.command == "run":
                    run.freeze()
                result = run.evaluate(policies)
            else:
                result = getattr(run, args.command)()
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, ImportError, OSError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
