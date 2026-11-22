# AGENTS.md

## What this repo is

Reproduction of course Project 9 (AIAA-4051), Part 1: non-parametric **Dynamics Grounding (DG)** from "Grounded Test-Time Adaptation for LLM Agents" (arXiv:2511.04847) on BFCLv3 `multi_turn_base`. It replays the pinned official implementation (`r2llab/GTTA@24ba3040`) through a resumable CLI pipeline: exploration → rule extraction → rule filtering → freeze → context-enhanced evaluation against `no_adaptation` / `gtta_raw` / `gtta_filtered` controls. This is a reduced-scale reproduction with substitute models in most runs — **not** a full paper-score reproduction.

All project documentation (README.md, `docs/`) is written in **Chinese** and is deliberately precise about what results may and may not be claimed. Match that language when editing docs, and preserve the claim boundaries under "Claim discipline" below.

## Layout

- `gtta/` — the only place for new project code (plain stdlib-style Python; no lint/typecheck tooling configured).
  - `cli.py` — historical two-domain small-sample entry: `python -m gtta` (stages: prepare, doctor, synthesize, explore, extract, filter, evaluate, freeze, report, run, offline-check).
  - `paper.py` — paper-protocol entry: `python -m gtta.paper`, full 200-task `multi_turn_base`. `python -m gtta` auto-forwards here for every paper protocol: `bfcl_paper_dg_v1`, `bfcl_paper_dg_model_substitution_v1`, `bfcl_dg_evidence_abc_v1`, `bfcl_raw_repeat_recovery_v1`, `bfcl_dg_filter_ablation_v1`.
  - `pipeline.py` — historical pipeline: config validation, run identity/fingerprints, resumable stage caches. `resilience.py` — per-stage/per-task failure isolation and rule validation (`resilient_v1`).
  - Experiment extensions: `evidence_abc.py` (A/B/C conditions `no_adaptation`/`gtta_raw`/`gtta_evidence_filtered`; evidence-linked extraction/filter prompts and artifacts shared by later experiments), `repeat_recovery.py` (paired recovery-hint eval on frozen B rules; `FrozenRulesRun` pins a source ABC run), `filter_ablation.py` (frozen raw vs exact-dedup vs evidence-filtered rules), `environment_switch.py` (own entry `python -m gtta.environment_switch`: synthetic echo simulator with a v1→v2 behavior switch and four memory arms).
  - `course.py` — resumable Qwen3.5-9B course suite (`aiaa4051_project9_course_v1`; stages adaptation, bfcl_base, taxonomy, bfcl_holdout, streams), with `course_holdout.py` (new simulator tasks + reference-call diagnostics), `course_rules.py` (evidence-linked rule taxonomy), `course_stream.py` (online echo stream, four memory arms). Wrapper: `scripts/run_qwen35_9b_course.sh` (`check`/`run`/`status`/`export`; `--smoke`, `--offline`).
  - `offline.py` — scripted-fixture implementation of `offline-check`: real BFCL environment, zero LLM calls; sample outputs in `examples/offline/`.
  - `upstream.py` — the thin adapter over the pinned official source; all upstream-facing access (handlers, simulators, graders, prompts, `DYNAMICS_PROMPT_VERSION`) goes through it.
  - `agent.py` (episode loop, `RECOVERY_HINT`, repeated-step detection), `client.py` (OpenAI-compatible Chat Completions), `decoding/` (`official.py` paper decoding vs `flexible.py` robust parsing/repair), `io.py` (`ROOT`, hashing, JSON/JSONL helpers), `progress.py` (run.log), `report.py`.
- `third_party/GTTA/` — pinned upstream checkout (gitignored). **Never edit it in place.**
- `configs/` — JSON configs, each declares its `protocol`: `bfcl_paper_dg.json` (original models GPT-4.1/Qwen2.5-14B), `deepseek.json` / `featherless.json` / `local.json` (model substitution), `qwen35_9b_dg_abc.json` (A/B/C), `qwen35_9b_repeat_recovery.json`, `qwen35_9b_filter_ablation.json`, `qwen35_9b_environment_switch.json` (echo stream), `qwen35_9b_course.json` (+ `qwen35_9b_course_retry_compat.json`), `gpt_official.json` (historical CLI only). API addresses/keys are intentionally left empty in substitution configs.
- `data/splits/` — frozen task-ID lists for the historical CLI (paper entry uses the full category, no dev/test split).
- `outputs/` — run directories (gitignored): `manifest.json`, `requests.jsonl`, stage caches, scores, `run.log`. `results/` — exported result packages.
- `docs/` — protocol, audit, and results documentation (Chinese); `scripts/bootstrap.py` fetches the pinned upstream.

## Commands

```bash
python3 scripts/bootstrap.py               # required once; fetches third_party/GTTA at the pinned commit
python3 -m unittest discover -s tests -v   # all tests (unittest, NOT pytest)
python3 -m gtta offline-check --config configs/deepseek.json --run-dir outputs/offline_check  # env validation, no LLM calls
.venv-paper/bin/python -m gtta.paper prepare   # paper entry (also ABC/recovery/filter-ablation via --config); then run/evaluate with --policy
bash scripts/run_qwen35_9b_course.sh run --run-dir outputs/course_qwen35_9b_v1   # Qwen course suite; check/status/export subcommands, --smoke
.venv-paper/bin/python -m gtta.environment_switch prepare --config configs/qwen35_9b_environment_switch.json --run-dir outputs/<dir> --verify-fingerprints
```

- Always pass `--config` explicitly (there is no default config). `--run-dir` defaults to `outputs/<config filename without extension>`.
- `.venv-paper/` (Python 3.13) is the pinned replay environment: `requirements-paper.lock.txt` (openai==1.76.0, transformers==4.51.3, …). System `python3` suffices for tests and stdlib-only stages.
- `run` prints progress to the terminal and appends to `<run-dir>/run.log` automatically; do not `tee`.

## Hard rules

1. **Never modify `third_party/GTTA`.** Everything upstream-facing goes through `gtta/upstream.py`. `scripts/bootstrap.py` refuses to change the revision if the checkout is dirty.
2. **Credentials stay out of the repo and chat.** Keys come from the environment (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`; `.env` is gitignored). Never write keys into configs, outputs, logs, or prompts.
3. **Run identity and caching.** Re-running reuses completed stage caches; failed episodes retry from scratch. Debug mode (default) does *not* verify fingerprints, so one output directory can mix code/model versions — never present such a directory as a clean reproduction. Formal experiments require a fresh output directory plus `--verify-fingerprints` (Python API: `verify_fingerprints=True`); identity is pinned in `manifest.json`.
4. **Claim discipline.** Substitute-model results are not paper-original-model results. Degraded runs (`pipeline_degraded=true`), deltas observed on fixed task sets, and domains left with empty rules after filter failures must not be described as statistically significant, generalizing, or causally confirmed. Synthetic-stream success rates (echo environment switch, course holdout/streams) apply only to their own task construction. Token/cost values stay `null` when unavailable — never estimate them.
5. **Protocol constants matter.** Official step boundary is `count > 20` (up to 21 actions per turn); only the exploration loop treats `###STOP` as a stop marker; evaluation temperature is 0 in the paper protocol; config `extra_body` may not override controlled generation settings (validation rejects it).
6. **Decoder semantics differ.** `flexible` decoding does not run the official handler loop; `official` decoding calls the pinned handler methods directly. Robust-decoding experiments need their own historical config and output directory.
7. **Frozen-rule lineage.** `repeat_recovery` and `filter_ablation` runs pin a completed source ABC run: identity digest, policies, decoding, evaluation IDs and rule-artifact SHA-256s via `evaluation.freeze.json` — any mismatch aborts before the first model call. Changing rules or frozen inputs requires a new run directory.
8. **Course suite specifics.** `gtta.course` always verifies fingerprints (old v1/v2 caches are audit-only; new settings need a new directory) and enforces `policy_max_tokens=512` on BFCL arms: `finish_reason=length` records a `pipeline:generation_limit` failure that stays in the denominator — state the cap when comparing results.

## Docs to read before changing sensitive areas

- `docs/REPRODUCTION.md` — implementation ↔ upstream mapping, current results and their limits
- `docs/BFCL_PAPER_DG.md` — paper protocol alignment, upstream quirks, unrecoverable information
- `docs/MODEL_SUBSTITUTION.md` — rules for model-substitution configs
- `docs/DG_ABC_OPTIMIZATION.md` — A/B/C experiment design and what it does *not* claim
- `docs/COURSE_RUN.md` — Qwen course suite server run, resume semantics, generation caps
- `docs/ENVIRONMENT_SWITCH.md`, `docs/REPEAT_RECOVERY.md` — echo-switch arms and recovery-hint pairing
- `docs/RESILIENT_PIPELINE.md`, `docs/ROBUST_DECODING.md` — resilient pipeline and decoder differences
- `docs/GTTA_ERROR_HANDLING_AUDIT.md` — upstream vs local failure-handling boundaries
