# AGENTS.md

## What this repo is

Reproduction of course Project 9 (AIAA-4051), Part 1: non-parametric **Dynamics Grounding (DG)** from "Grounded Test-Time Adaptation for LLM Agents" (arXiv:2511.04847) on BFCLv3 `multi_turn_base`. It replays the pinned official implementation (`r2llab/GTTA@24ba3040`) through a resumable CLI pipeline: exploration → rule extraction → rule filtering → freeze → context-enhanced evaluation against `no_adaptation` / `gtta_raw` / `gtta_filtered` controls. This is a reduced-scale reproduction with substitute models in most runs — **not** a full paper-score reproduction.

All project documentation (README.md, `docs/`) is written in **Chinese** and is deliberately precise about what results may and may not be claimed. Match that language when editing docs, and preserve the claim boundaries under "Claim discipline" below.

## Layout

- `gtta/` — the only place for new project code (plain stdlib-style Python; no lint/typecheck tooling configured).
  - `cli.py` — historical two-domain small-sample entry: `python -m gtta` (stages: prepare, doctor, synthesize, explore, extract, filter, evaluate, freeze, report, run, offline-check).
  - `paper.py` — paper-protocol entry: `python -m gtta.paper`, full 200-task `multi_turn_base`. `python -m gtta` auto-forwards here when the config's `protocol` is `bfcl_paper_dg_v1` or `bfcl_paper_dg_model_substitution_v1`.
  - `pipeline.py` — historical pipeline: config validation, run identity/fingerprints, resumable stage caches. `resilience.py` — per-stage/per-task failure isolation and rule validation (`resilient_v1`).
  - `upstream.py` — the thin adapter over the pinned official source; all upstream-facing access (handlers, simulators, graders, prompts, `DYNAMICS_PROMPT_VERSION`) goes through it.
  - `agent.py` (episode loop), `client.py` (OpenAI-compatible Chat Completions), `decoding/` (`official.py` paper decoding vs `flexible.py` robust parsing/repair), `io.py` (`ROOT`, hashing, JSON/JSONL helpers), `progress.py` (run.log), `report.py`.
- `third_party/GTTA/` — pinned upstream checkout (gitignored). **Never edit it in place.**
- `configs/` — JSON configs, each declares its `protocol`: `bfcl_paper_dg.json` (original models GPT-4.1/Qwen2.5-14B), `deepseek.json` / `featherless.json` / `local.json` (model substitution), `gpt_official.json` (historical CLI only). API addresses/keys are intentionally left empty in substitution configs.
- `data/splits/` — frozen task-ID lists for the historical CLI (paper entry uses the full category, no dev/test split).
- `outputs/` — run directories (gitignored): `manifest.json`, `requests.jsonl`, stage caches, scores, `run.log`. `results/` — exported result packages.
- `docs/` — protocol, audit, and results documentation (Chinese); `scripts/bootstrap.py` fetches the pinned upstream.

## Commands

```bash
python3 scripts/bootstrap.py               # required once; fetches third_party/GTTA at the pinned commit
python3 -m unittest discover -s tests -v   # all tests (unittest, NOT pytest)
python3 -m gtta offline-check --config configs/deepseek.json --run-dir outputs/offline_check  # env validation, no LLM calls
.venv-paper/bin/python -m gtta.paper prepare   # paper entry; then run/evaluate with --policy
```

- Always pass `--config` explicitly (there is no default config). `--run-dir` defaults to `outputs/<config filename without extension>`.
- `.venv-paper/` (Python 3.13) is the pinned replay environment: `requirements-paper.lock.txt` (openai==1.76.0, transformers==4.51.3, …). System `python3` suffices for tests and stdlib-only stages.
- `run` prints progress to the terminal and appends to `<run-dir>/run.log` automatically; do not `tee`.

## Hard rules

1. **Never modify `third_party/GTTA`.** Everything upstream-facing goes through `gtta/upstream.py`. `scripts/bootstrap.py` refuses to change the revision if the checkout is dirty.
2. **Credentials stay out of the repo and chat.** Keys come from the environment (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`; `.env` is gitignored). Never write keys into configs, outputs, logs, or prompts.
3. **Run identity and caching.** Re-running reuses completed stage caches; failed episodes retry from scratch. Debug mode (default) does *not* verify fingerprints, so one output directory can mix code/model versions — never present such a directory as a clean reproduction. Formal experiments require a fresh output directory plus `--verify-fingerprints` (Python API: `verify_fingerprints=True`); identity is pinned in `manifest.json`.
4. **Claim discipline.** Substitute-model results are not paper-original-model results. Degraded runs (`pipeline_degraded=true`), deltas observed on fixed task sets, and domains left with empty rules after filter failures must not be described as statistically significant, generalizing, or causally confirmed. Token/cost values stay `null` when unavailable — never estimate them.
5. **Protocol constants matter.** Official step boundary is `count > 20` (up to 21 actions per turn); only the exploration loop treats `###STOP` as a stop marker; evaluation temperature is 0 in the paper protocol; config `extra_body` may not override controlled generation settings (validation rejects it).
6. **Decoder semantics differ.** `flexible` decoding does not run the official handler loop; `official` decoding calls the pinned handler methods directly. Robust-decoding experiments need their own historical config and output directory.

## Docs to read before changing sensitive areas

- `docs/REPRODUCTION.md` — implementation ↔ upstream mapping, current results and their limits
- `docs/BFCL_PAPER_DG.md` — paper protocol alignment, upstream quirks, unrecoverable information
- `docs/MODEL_SUBSTITUTION.md` — rules for model-substitution configs
- `docs/RESILIENT_PIPELINE.md`, `docs/ROBUST_DECODING.md` — resilient pipeline and decoder differences
- `docs/GTTA_ERROR_HANDLING_AUDIT.md` — upstream vs local failure-handling boundaries
