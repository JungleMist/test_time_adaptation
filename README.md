# Knowledge Retention and Transfer in Test-Time Adaptation (AIAA-4051 Project 9)

Reproducing and auditing nonparametric **Dynamics Grounding (DG)** from *Grounded Test-Time Adaptation for LLM Agents* ([arXiv:2511.04847](https://arxiv.org/abs/2511.04847)) on BFCLv3 `multi_turn_base`, built over the pinned upstream implementation ([`r2llab/GTTA@24ba3040`](https://github.com/r2llab/GTTA/tree/24ba3040d3131ca49367ec12898e2150eb31aa5d/BFCLv3)) inside a resumable, SHA-256 fingerprint-verified harness (`gtta/`).

This repository isolates the **nonparametric DG** baseline: model weights stay fixed, and learned dynamics rules are extracted from simulator interactions, filtered per domain, cryptographically frozen, and injected into evaluation prompts without modifying `vLLM` or training weights (Syntactic Alignment and SAGM are excluded). Primary completed experiments evaluate single-model substitutes (`Qwen3.5-9B` with thinking disabled, plus an early `deepseek-flash` baseline); the original paper stack (`GPT-4.1` / `GPT-4o` / `o3` / `Qwen2.5-14B-Instruct`) is wired via [`configs/bfcl_paper_dg.json`](configs/bfcl_paper_dg.json) and verified offline only.

## Key Deliverables

- **Final Report (NeurIPS Format):** [docs/report/main.pdf](docs/report/main.pdf) ([LaTeX source](docs/report/main.tex))
- **Course Project Report:** [docs/AIAA-4051-Project-9-Report.pdf](docs/AIAA-4051-Project-9-Report.pdf) ([LaTeX source](docs/AIAA-4051-Project-9-Report.tex))
- **Project Poster:** [docs/Project_Poster.pdf](docs/Project_Poster.pdf)
- **Reproduction & Audit Harness:** [`gtta/`](gtta), [`tests/`](tests), and [`scripts/run_qwen35_9b_course.sh`](scripts/run_qwen35_9b_course.sh)

## Summary of Final Results

All primary findings below use `Qwen3.5-9B` (thinking disabled, temperature `0`, `flexible` decoding with at most 1 repair per step, up to 21 actions per turn) on fixed task pools.

### 1. BFCLv3 `multi_turn_base` Paired A/B/C Evaluation (200 Tasks)

Comparing `A: no_adaptation`, `B: gtta_raw` (evidence-linked raw rules), and `C: gtta_evidence_filtered` (recursive batch-filtered rules) with rotating arm order (`ABC`/`BCA`/`CAB`):

| Run | Condition | Passes / 200 | Single / 65 | Multi / 135 | Tool Errors / Calls | Eval Prompt Tokens |
|---|---|---:|---:|---:|---:|---:|
| **Historical Batched A/B/C** *(unbounded `max_tokens`; 2 req errors in C)* | `no_adaptation` | 43 (21.5%) | 17 | 26 | 351 / 2,578 (13.6%) | 17,386,577 |
| | `gtta_raw` | **64 (32.0%)** | **26** | **38** | 344 / 2,777 (12.4%) | 25,343,649 |
| | `gtta_evidence_filtered` | 54 (27.0%) | 23 | 31 | **212 / 2,544 (8.3%)** | 20,289,769 (-19.9% vs B) |
| **Verified Course v3** *(`verify_fingerprints=True`, `policy_max_tokens=512`; 2 gen-limit fails in C)* | `no_adaptation` | 47 (23.5%) | 18 | 29 | 343 / 2,466 (13.9%) | 16,496,063 |
| | `gtta_raw` | **59 (29.5%)** | **25** | **34** | 341 / 2,857 (11.9%) | 25,932,665 |
| | `gtta_evidence_filtered` | 49 (24.5%) | 22 | 27 | **272 / 2,577 (10.6%)** | 20,373,222 (-21.4% vs B) |

- **Raw rules vs. filtering:** `gtta_raw` consistently outperforms both `no_adaptation` (+10.5 pp Historical, +6.0 pp Course v3) and `gtta_evidence_filtered`, which loses 10 passes relative to raw rules in both rounds (-5.0 pp) despite cutting evaluation prompt tokens by 19.9%–21.4% and lowering visible tool-error rates.

### 2. Controlled Frozen-Rule Ablations (200 Tasks, Frozen Historical B/C)

| Experiment | Condition | Passes / 200 | $\Delta$ vs B | Gains / Losses vs B | Key Observation |
|---|---|---:|---:|---:|---|
| **Filter Ablation** | `gtta_raw` (224 rules) | 62 (31.0%) | 0.0 pp | — | Frozen baseline raw pool |
| | `gtta_raw_exact_dedup` (215 rules) | **64 (32.0%)** | +1.0 pp | 3 / 1 | All flips within 83 tasks with changed context |
| | `gtta_evidence_filtered` (93 rules) | 53 (26.5%) | -4.5 pp | 11 / 20 | -18.1% eval prompt tokens; semantic edits cause the drop |
| **Repeat Recovery** | `gtta_raw` (control) | 60 (30.0%) | 0.0 pp | — | 59 `pipeline:step_limit` failures |
| | `gtta_raw_recovery` (+ `RECOVERY_HINT`) | **71 (35.5%)** | **+5.5 pp** | **12 / 1** | **Pareto improvement:** `step_limit` 59→33, requests 2,790→2,570, eval prompt tokens -8.3% (25.77M→23.63M) |

### 3. Six-Arm Compositional Holdout (48 Frozen Tasks, Seed `91048`)

Constructed across 3 unseen multi-turn compositions × 8 tasks in `GorillaFileSystem` (24) and `VehicleControlAPI` (24) with zero ID/prompt/state/signature overlap against BFCL `multi_turn_base`, evaluated under `policy_max_tokens=512` using Course v3's 3×3 scope/support annotations:

| Condition | Pass / 48 | File / 24 | Vehicle / 24 | Gains / Losses vs Baseline | Exposed / 48 | Tool Errors / Calls |
|---|---:|---:|---:|---:|---:|---:|
| `no_adaptation` | 9 (18.8%) | **5** | 4 | — | 0 | 9 / 879 |
| `gtta_raw` | **11 (22.9%)** | 1 | **10** | 11 / 9 | 48 | 60 / 861 |
| `gtta_evidence_filtered` | 9 (18.8%) | 1 | 8 | 9 / 9 | 48 | **0 / 574** |
| `environment` (raw) | 10 (20.8%) | 1 | 9 | 10 / 9 | 48 | 65 / 885 |
| `task` (raw) | 5 (10.4%) | **5** | 0 | 0 / 4 | 24 | 0 / 573 |
| `mixed_or_unclear` | 9 (18.8%) | **5** | 4 | 0 / 0 | 0 | 9 / 865 |

- `gtta_raw` gains +6 Vehicle tasks and loses 4 File tasks, turning over all 9 baseline passes (`+11/-9`).
- Injecting the single `task`-labeled Vehicle rule (`0` in File) causes pure negative transfer (`4/24` → `0/24`) with zero tool errors.

### 4. Online API Semantic Shift (`echo` v1 Overwrite → v2 Append)

Across three frozen 30-task `echo` streams (seeds `40511`, `40512`, `40513`; 360 episodes total) where `echo(content, file_name)` switches from overwrite (`v1`) to append (`v2`) before task 13 with a live scratch-file probe per task:

| Memory Arm | Pre-Switch (1–12) | Post-Switch Early | Post-Switch Late | Stale Rules Exposed | Stale Rules Cited |
|---|---:|---:|---:|---:|---:|
| `reset` | 36 / 36 | 0 / 18 | 0 / 36 | 0 / 54 | 0 / 54 |
| `all_history` | 36 / 36 | 0 / 18 | 0 / 36 | **54 / 54** | **54 / 54** |
| `versioned_evidence` | 36 / 36 | 0 / 18 | 0 / 36 | **0 / 54** | **0 / 54** |
| `unscoped_task_records` | 36 / 36 | 0 / 18 | 0 / 36 | 0 / 54 | 0 / 54 |

- Version-scoped retrieval completely eliminates stale rule exposure (`54/54` → `0/54`), yet post-switch failures persist across all arms because the agent continues passing the full target string instead of the suffix delta to the `v2` append API (action-construction failure rather than retrieval failure).

### 5. End-to-End Course v3 Resource Ledger & Claim Boundaries

- **Course v3 Ledger (`outputs/course_qwen35_9b_v3`):** `12,812` successful requests, `83,517,992` prompt tokens, `419,949` completion tokens, `478` format repairs, and `11,144.0 s` client request latency across all 5 stages (`dollar_cost` and `gpu_hours` remain `null`).
- **Claim boundaries:**
  - Substitute-model runs (`Qwen3.5-9B`, `deepseek-flash`) are **not** comparable to published paper-original scores (`GPT-4.1` 55.5% → 64.0%, `Qwen2.5-14B-Instruct` 18.5% → 22.0%).
  - Course v3 enforces `policy_max_tokens=512` on BFCL arms (`pipeline:generation_limit` failures remain in the denominator) and logs `pipeline_degraded=true` solely because 4/80 upstream exploration goals yielded no tool feedback (0 extraction/filtering failures).
  - All evaluations use fixed task sets (200 BFCLv3 `multi_turn_base`, 48 holdout tasks, 3 synthetic `echo` streams) rather than statistical significance tests; 3×3 taxonomy labels are provisional model judgments; unavailable cost/GPU metrics remain `null`.

## Repository Structure

| Path | Purpose |
|---|---|
| `gtta/` | Core Python package (the only directory for project code): |
| `gtta/upstream.py` | Thin read-only adapter over pinned `third_party/GTTA` (episode/RNG isolation, `isolated_grading()`, `task_dynamics_v2` domain-scoped rule injection) |
| `gtta/paper.py`, `gtta/paper_config.py` | Full 200-task `multi_turn_base` paper & substitution runner (`python -m gtta.paper`) |
| `gtta/course.py`, `gtta/course_*.py` | Verified 5-stage course suite (`aiaa4051_project9_course_v1`: adaptation, `bfcl_base`, 3×3 `taxonomy`, 48-task `bfcl_holdout`, 3-seed `streams`) |
| `gtta/evidence_abc.py` | Evidence-linked extraction (`validate_evidence`), action-sorted recursive batch filter (`FILTER_BATCH_SIZE=6`), and paired A/B/C orchestration |
| `gtta/filter_ablation.py`, `gtta/repeat_recovery.py` | Frozen-rule exact-deduplication ablation and paired in-turn `RECOVERY_HINT` ablation |
| `gtta/environment_switch.py` | Standalone synthetic `echo` `v1` → `v2` semantic-switch runner (`python -m gtta.environment_switch`) |
| `gtta/agent.py`, `gtta/decoding/` | Episode execution loop (21 actions/turn), `official` vs `flexible` decoding, 1-step format repair, repeated-step detection |
| `gtta/resilience.py`, `gtta/client.py`, `gtta/progress.py` | Per-task failure isolation, rule schema validation, OpenAI-compatible Chat Completions client, `run.log` telemetry |
| `gtta/cli.py`, `gtta/pipeline.py`, `gtta/offline.py` | CLI dispatcher (`python -m gtta`; auto-forwards paper protocols to `gtta.paper`), historical 2-domain runner, zero-LLM `offline-check` |
| `gtta/io.py`, `gtta/report.py` | Canonical JSON/JSONL helpers, SHA-256 digests, paired metric/cost summaries |
| `configs/` | Experiment configs declaring `protocol`, models, decoding, and frozen lineage hashes |
| `data/` | Frozen task-ID splits (`data/splits/`) and historical course evidence corpus (`data/course/historical_evidence.json`) |
| `scripts/` | Upstream bootstrap (`bootstrap.py`), course suite wrapper (`run_qwen35_9b_course.sh`), and helper scripts |
| `tests/` | `unittest` test suite covering decoding, fingerprints, resilience, protocols, and course orchestration |
| `examples/offline/` | Scripted fixtures and sample outputs produced by `offline-check` |
| `docs/` | Technical notes, audit logs, final PDFs/LaTeX reports, and poster |
| `third_party/GTTA/` | Pinned upstream checkout at `24ba3040` (gitignored; **never edit in place**) |

## Installation & Quick Start

**Prerequisites:** Python ≥ 3.10 (Python 3.13 with pinned replay dependencies in `.venv-paper` via [`requirements-paper.lock.txt`](requirements-paper.lock.txt) / [`requirements-paper.txt`](requirements-paper.txt)) and Git.

```bash
# 1. Fetch the pinned official GTTA checkout (commit 24ba3040)
python3 scripts/bootstrap.py
# Bypass broken proxy environment variables if needed:
# python3 scripts/bootstrap.py --ignore-proxy

# 2. Create the pinned Python 3.13 replay environment
python3.13 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r requirements-paper.lock.txt

# 3. Run the unit test suite (unittest, not pytest)
.venv-paper/bin/python -m unittest discover -s tests -v

# 4. Run zero-LLM offline environment validation (real BFCLv3 simulators)
python3 -m gtta offline-check --config configs/deepseek.json --run-dir outputs/offline_check
```

`offline-check` exercises real BFCLv3 simulator execution with scripted calls and sample rules without making LLM requests (see [`examples/offline/trajectory.fixture.json`](examples/offline/trajectory.fixture.json) and [`examples/offline/rules.fixture.json`](examples/offline/rules.fixture.json)).

## Running Experiments

Every `gtta` CLI invocation requires `--config` explicitly (there is no default config); `--run-dir` defaults to `outputs/<config stem>` when omitted in `gtta` / `gtta.paper` and is required in `gtta.course` and `gtta.environment_switch`.

### 1. Verified 5-Stage Course Suite (`Qwen3.5-9B`)

The wrapper [`scripts/run_qwen35_9b_course.sh`](scripts/run_qwen35_9b_course.sh) executes `python -m gtta.course --config configs/qwen35_9b_course.json` with fingerprint verification enabled by default against an OpenAI-compatible serving endpoint (defaults to `http://127.0.0.1:8001/v1`, model `qwen3.5-9b`):

```bash
# Offline preflight check (upstream pin, dependencies, data, 48 holdout trajectories)
bash scripts/run_qwen35_9b_course.sh check --offline --run-dir outputs/course_qwen35_9b_v3

# Single-task live smoke check against the running model server
bash scripts/run_qwen35_9b_course.sh check --smoke --run-dir outputs/course_smoke

# Run or resume all 5 stages (adaptation -> bfcl_base -> taxonomy -> bfcl_holdout -> streams)
bash scripts/run_qwen35_9b_course.sh run --run-dir outputs/course_qwen35_9b_v3

# Inspect stage progress or export final summary tables
bash scripts/run_qwen35_9b_course.sh status --run-dir outputs/course_qwen35_9b_v3
bash scripts/run_qwen35_9b_course.sh export --run-dir outputs/course_qwen35_9b_v3
```

Optional environment overrides: `GTTA_COURSE_BASE_URL`, `GTTA_COURSE_MODEL`, `GTTA_COURSE_API_KEY`, `GTTA_PYTHON`, and `GTTA_COURSE_SERVICE_METADATA` (or `--service-metadata /path/to/service.json`). See [docs/COURSE_RUN.md](docs/COURSE_RUN.md) for server setup and artifact traceability.

### 2. Paper, Substitution, A/B/C, and Ablation Protocols (`gtta.paper`)

All `multi_turn_base` protocols run via `python -m gtta.paper` (and `python -m gtta` automatically forwards configs whose `protocol` is registered in `CONDITIONS_BY_PROTOCOL`). Pass `--verify-fingerprints` for every formal experiment:

```bash
# Prepare task manifest & verify environment (pass --policy gpt41 | qwen25_14b | model | all)
.venv-paper/bin/python -m gtta.paper prepare --config configs/qwen35_9b_dg_abc.json --run-dir outputs/abc_run --verify-fingerprints

# Run end-to-end (explore -> extract -> filter -> freeze -> evaluate -> report)
.venv-paper/bin/python -m gtta.paper run --config configs/qwen35_9b_dg_abc.json --run-dir outputs/abc_run --verify-fingerprints

# Frozen-rule ablations (pinned to a completed source ABC run via manifest/SHA-256 locks)
.venv-paper/bin/python -m gtta.paper run --config configs/qwen35_9b_filter_ablation.json --run-dir outputs/filter_ablation --verify-fingerprints
.venv-paper/bin/python -m gtta.paper run --config configs/qwen35_9b_repeat_recovery.json --run-dir outputs/repeat_recovery --verify-fingerprints

# Original paper protocol (requires OPENAI_API_KEY and unmodified vLLM 0.7.3 completions for Qwen2.5-14B)
.venv-paper/bin/python -m gtta.paper prepare --config configs/bfcl_paper_dg.json --verify-fingerprints
.venv-paper/bin/python -m gtta.paper run --config configs/bfcl_paper_dg.json --policy gpt41 --verify-fingerprints
```

### 3. Synthetic API Semantic-Switch Stream (`gtta.environment_switch`)

```bash
.venv-paper/bin/python -m gtta.environment_switch prepare --config configs/qwen35_9b_environment_switch.json --run-dir outputs/env_switch --verify-fingerprints
.venv-paper/bin/python -m gtta.environment_switch run --config configs/qwen35_9b_environment_switch.json --run-dir outputs/env_switch --verify-fingerprints
```

### 4. Resumability, Provenance, and Credentials

- **Resumable caching & identity locks:** Re-running a command reuses completed stage/episode caches and retries failed episodes from scratch. Formal runs pin configuration, source/upstream hashes, task lists, and rule SHA-256 digests in `manifest.json` and `evaluation.freeze.json`; changing rules or configs requires a fresh `--run-dir`.
- **Automatic logging:** `run` streams progress to stdout and appends to `<run-dir>/run.log` automatically (do not pipe through `tee`). Full per-request traces, token counts, and latencies are written to `requests.jsonl`.
- **Credentials:** Supply API keys strictly via environment variables (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GTTA_COURSE_API_KEY`; `.env` is gitignored). Never store keys in configs, outputs, or logs.

## Configurations

| Config | Protocol | Role |
|---|---|---|
| [`configs/qwen35_9b_course.json`](configs/qwen35_9b_course.json) | `aiaa4051_project9_course_v1` | 5-stage verified `Qwen3.5-9B` course suite (`policy_max_tokens=512`) |
| [`configs/qwen35_9b_course_retry_compat.json`](configs/qwen35_9b_course_retry_compat.json) | — | Legacy-to-current file SHA-256 retry compatibility map for course resume |
| [`configs/qwen35_9b_dg_abc.json`](configs/qwen35_9b_dg_abc.json) | `bfcl_dg_evidence_abc_v1` | Paired A/B/C (`no_adaptation` / `gtta_raw` / `gtta_evidence_filtered`) on `Qwen3.5-9B` |
| [`configs/qwen35_9b_filter_ablation.json`](configs/qwen35_9b_filter_ablation.json) | `bfcl_dg_filter_ablation_v1` | Frozen-rule ablation: raw vs exact deduplication vs evidence-filtered |
| [`configs/qwen35_9b_repeat_recovery.json`](configs/qwen35_9b_repeat_recovery.json) | `bfcl_raw_repeat_recovery_v1` | Paired control vs in-turn `RECOVERY_HINT` on frozen raw rules |
| [`configs/qwen35_9b_environment_switch.json`](configs/qwen35_9b_environment_switch.json) | `custom_echo_environment_switch_v1` | Synthetic `echo` `v1` overwrite → `v2` append stream across 4 memory arms |
| [`configs/bfcl_paper_dg.json`](configs/bfcl_paper_dg.json) | `bfcl_paper_dg_v1` | Original paper protocol (`GPT-4.1` / `GPT-4o` / `o3` and `Qwen2.5-14B-Instruct`, `official` decoding) |
| [`configs/local.json`](configs/local.json) | `bfcl_paper_dg_model_substitution_v1` | Local OpenAI-compatible server model-substitution baseline (`qwen3.5-9b`, `official` decoding) |
| [`configs/deepseek.json`](configs/deepseek.json) | `bfcl_paper_dg_model_substitution_v1` | DeepSeek Chat Completions substitution (`deepseek-flash`, `official` decoding) |
| [`configs/featherless.json`](configs/featherless.json) | `bfcl_paper_dg_model_substitution_v1` | Multi-model open-weight substitution template (`official` decoding; `base_url` left empty) |
| [`configs/gpt_official.json`](configs/gpt_official.json) | *(historical 2-domain CLI)* | Historical 2-domain small-sample `gtta.cli` configuration |

## Documentation & References

Technical design notes and audit records in `docs/` are written in Chinese alongside the English final reports:

- **Course suite & traces:** [docs/COURSE_RUN.md](docs/COURSE_RUN.md), [docs/COURSE_DEMO.md](docs/COURSE_DEMO.md)
- **Protocol & substitution notes:** [docs/REPRODUCTION.md](docs/REPRODUCTION.md), [docs/BFCL_PAPER_DG.md](docs/BFCL_PAPER_DG.md), [docs/MODEL_SUBSTITUTION.md](docs/MODEL_SUBSTITUTION.md)
- **Experiment designs & audits:** [docs/DG_ABC_OPTIMIZATION.md](docs/DG_ABC_OPTIMIZATION.md), [docs/REPEAT_RECOVERY.md](docs/REPEAT_RECOVERY.md), [docs/ENVIRONMENT_SWITCH.md](docs/ENVIRONMENT_SWITCH.md), [docs/RESILIENT_PIPELINE.md](docs/RESILIENT_PIPELINE.md), [docs/ROBUST_DECODING.md](docs/ROBUST_DECODING.md), [docs/GTTA_ERROR_HANDLING_AUDIT.md](docs/GTTA_ERROR_HANDLING_AUDIT.md)
- **Upstream paper & code:** *Grounded Test-Time Adaptation for LLM Agents* ([arXiv:2511.04847](https://arxiv.org/abs/2511.04847)); [`r2llab/GTTA@24ba3040`](https://github.com/r2llab/GTTA/tree/24ba3040d3131ca49367ec12898e2150eb31aa5d/BFCLv3); Berkeley Function Calling Leaderboard v3 (BFCLv3).
