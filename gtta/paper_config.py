"""Configuration, experiment arms, and policy validation for BFCL DG protocols.

Maps each protocol identifier to its fixed evaluation arm sequence:
  - `bfcl_paper_dg_v1`: original paper models (GPT-4.1 / Qwen2.5-14B) under
    `official` decoding comparing `no_adaptation` vs `gtta_filtered`.
  - `bfcl_paper_dg_model_substitution_v1`: single-model substitution baseline.
  - `bfcl_dg_evidence_abc_v1`: paired 3-arm comparison (`no_adaptation`,
    `gtta_raw`, `gtta_evidence_filtered`) with `flexible` decoding + 1 repair.
  - `bfcl_raw_repeat_recovery_v1` / `bfcl_dg_filter_ablation_v1`: frozen-rule
    ablations isolating loop recovery and exact deduplication.
"""

from pathlib import Path

from .decoding import settings as decoding_settings
from .io import ROOT, read_json

# Pinned original policy model IDs from the GTTA paper (Table 2).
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


# Canonical arm order enforced per protocol so condition labels remain comparable.
CONDITIONS_BY_PROTOCOL = {
    "bfcl_paper_dg_v1": ("no_adaptation", "gtta_filtered"),
    SUBSTITUTION: ("no_adaptation", "gtta_filtered"),
    ABC_PROTOCOL: ABC_CONDITIONS,
    RECOVERY_PROTOCOL: RECOVERY_CONDITIONS,
    FILTER_ABLATION_PROTOCOL: FILTER_ABLATION_CONDITIONS,
}


def validate(cfg):
    """Reject settings that would silently alter the selected DG protocol.

    Enforces category (`multi_turn_base`), exploration source, policy list,
    zero-temperature policy evaluation for paper/ABC runs, exact condition
    names, required stage model roles (`policy`, `goals`, `extract`, `filter`),
    and protocol-specific decoding/service constraints.
    """
    substitute = cfg.get("protocol") in SUBSTITUTION_PROTOCOLS
    if cfg.get("protocol") not in CONDITIONS_BY_PROTOCOL or cfg.get("category") != "multi_turn_base":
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
    conditions = list(CONDITIONS_BY_PROTOCOL[cfg["protocol"]])
    if cfg.get("conditions") != conditions:
        raise ValueError(f"Conditions must be {conditions}")
    llm = cfg["llm"]
    models = llm["models"]
    if set(models) != {"policy", "goals", "extract", "filter"} or any(
        not isinstance(model, str) or not model.strip() for model in models.values()
    ):
        raise ValueError("Unexpected stage models")
    if not substitute:
        _validate_original_service(llm)
    decoding = decoding_settings(cfg.get("decoding"))
    if cfg["protocol"] in (ABC_PROTOCOL, RECOVERY_PROTOCOL, FILTER_ABLATION_PROTOCOL):
        _validate_evidence_decoding(llm, decoding)
    if not substitute and decoding["mode"] != "official":
        raise ValueError("Paper-aligned runs require the original decoder without recovery/repair")


def _validate_original_service(llm):
    """Enforce the paper's exact multi-model stack and upstream notebook sampling."""
    if llm["models"] != {"policy": GPT, "goals": "gpt-4o", "extract": "gpt-4o", "filter": "o3"}:
        raise ValueError("Unexpected stage models")
    if (llm.get("temperature") != 0 or llm.get("max_tokens") is not None or llm.get("extra_body")):
        raise ValueError("Paper GPT policy uses temperature 0, no output cap or extra parameters")
    expected_sampling = {
        "goals": {"temperature": 1.0, "top_p": 0.95},
        "extract": {"temperature": None},
        "filter": {"temperature": None},
    }
    if llm.get("sampling") != expected_sampling:
        raise ValueError("Stage sampling differs from the official notebooks")
    if (llm["base_url"] not in ("", "https://api.openai.com/v1") or not llm.get("require_api_key")):
        raise ValueError("Paper GPT models require the original OpenAI service")
    if llm["api_key_env"] != "OPENAI_API_KEY":
        raise ValueError("Official OpenAIHandler reads OPENAI_API_KEY")


def _validate_evidence_decoding(llm, decoding):
    """Enforce `flexible` decoding (1 repair) and deterministic T=0 stage sampling.

    Allows `extra_body.chat_template_kwargs` (e.g., to disable model thinking)
    while forbidding any parameter that would alter sampling or token caps.
    """
    # Template flags may disable thinking, but must never override sampling.
    sampling = llm.get("sampling", {})
    if (
        decoding["mode"] != "flexible"
        or decoding["repair_attempts"] != 1
        or set(llm.get("extra_body") or {}) - {"chat_template_kwargs"}
        or any(sampling.get(role, {}).get("temperature") != 0 for role in ("extract", "filter"))
        or "temperature" in sampling.get("policy", {})
    ):
        raise ValueError("ABC requires flexible decoding with one repair and fixed stage temperatures")


def load_config(path):
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        import yaml
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("YAML config must be a mapping")
        return value
    return read_json(path)


def policy_slug(cfg, policy):
    """Map a configured policy model name to its directory/report slug (`model`, `gpt41`, `qwen25_14b`)."""
    if policy not in cfg["policies"]:
        raise ValueError("Policy is not configured for this run")
    if cfg["protocol"] in SUBSTITUTION_PROTOCOLS:
        return "model"
    return "gpt41" if policy == GPT else "qwen25_14b"
