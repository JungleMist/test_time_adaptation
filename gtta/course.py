"""Resumable Qwen3.5-9B experiment suite for AIAA-4051 Project 9."""

import argparse
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
from typing import NamedTuple
from urllib.parse import urlsplit

from . import course_holdout, course_rules, course_stream
from .client import Client, ModelError
from .course_bfcl import condition_rules, review_regressions, run_bfcl, summarize_bfcl
from .environment_switch import locked_directory, rate
from .evidence_abc import EXPLORATION_EVIDENCE_FILE, EvidenceRun
from .io import ROOT, digest, file_hash, read_json, write_json
from .paper_config import validate
from .pipeline import cache, source_files
from .progress import event, run_logging
from .report import usage_summary
from .upstream import base_benchmark, pinned_benchmark_identity

STAGES = ("adaptation", "bfcl_base", "taxonomy", "bfcl_holdout", "streams")
KEY_VAR = "GTTA_COURSE_API_KEY"
PROTOCOL = "aiaa4051_project9_course_v1"
TIMEOUT_RETRY = (3, 20)
RETRY_COMPAT = ROOT / "configs/qwen35_9b_course_retry_compat.json"


class CourseRun(EvidenceRun):
    strict_task_errors = True

    def __init__(self, config_path, run_dir, experiment_sources):
        self.experiment_sources = experiment_sources
        super().__init__(config_path, run_dir, verify_fingerprints=True)
        self.client.timeout_retry = TIMEOUT_RETRY

    def fingerprint_sources(self):
        return dict(self.experiment_sources)

    def episode_client(self, cfg):
        # The course uses the same alias and generation settings for every arm.
        if cfg != self.client.config:
            raise ValueError("Course evaluation client settings changed")
        return self.client


def effective_config(settings):
    cfg = read_json(ROOT / settings["abc_config"])
    cfg["policy_max_tokens"] = settings["policy_max_tokens"]
    llm = cfg["llm"]
    base_url = os.environ.get("GTTA_COURSE_BASE_URL", llm["base_url"]).rstrip("/")
    url = urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Configure a plain HTTP(S) API URL with credentials supplied in the environment")
    alias = os.environ.get("GTTA_COURSE_MODEL", llm["models"]["policy"])
    llm.update(base_url=base_url, models=dict.fromkeys(llm["models"], alias),
               api_key_env=KEY_VAR, require_api_key=False, ignore_proxy=True)
    cfg["policies"] = [alias]
    validate(cfg)
    return cfg


def service_identity(path):
    if path is None:
        return None
    data = read_json(path)
    fields = ("engine", "engine_version", "checkpoint", "revision", "precision", "quantization")
    if (not isinstance(data, dict)
            or any(not isinstance(data.get(k), str) or not data[k].strip() for k in fields)
            or not isinstance(data.get("serving"), dict) or not data["serving"]):
        raise ValueError("Invalid service metadata; see docs/COURSE_RUN.md")
    return {key: data[key] for key in (*fields, "serving")}


def check_endpoint(config):
    key = os.environ.get(KEY_VAR)
    headers = {"Authorization": "Bearer " + key} if key else {}
    request = urllib.request.Request(config["llm"]["base_url"] + "/models", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        models = {model["id"] for model in json.load(response)["data"]}
    if config["policies"][0] not in models:
        raise ValueError("Configured model alias is missing from /v1/models")


class CourseInputs(NamedTuple):
    """Validated inputs shared by preflight, stage execution and export."""

    identity: dict
    development: tuple[list, list]
    holdout: dict
    streams: dict
    history: dict
    historical_rows: list
    holdout_audit: dict


def prepare_inputs(settings, cfg, service):
    if settings["protocol"] != PROTOCOL:
        raise ValueError("Unexpected course protocol")
    upstream = pinned_benchmark_identity()
    lockfile = ROOT / "requirements-paper.lock.txt"
    packages = {}
    for line in lockfile.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        if actual != expected:
            raise ValueError(f"Install requirements-paper.lock.txt: {name} is {actual}, expected {expected}")
        packages[name] = actual
    dev_entries, dev_labels = base_benchmark()
    bank = course_holdout.generate(settings["holdout_seed"])
    audit = course_holdout.validate(bank, dev_entries, dev_labels)
    streams = {str(seed): course_stream.freeze(seed) for seed in settings["stream_seeds"]}
    if len(streams) != 3:
        raise ValueError("Expected three distinct stream seeds")
    history_path = ROOT / settings["historical_evidence"]
    history = read_json(history_path)
    historical_rows = course_rules.annotation_rows(history)
    if Counter(row["pool"] for row in historical_rows) != {"raw": 224, "filtered": 93}:
        raise ValueError("Unexpected historical corpus size")
    identity = {"protocol": PROTOCOL, "settings": settings, "config": cfg, "service": service,
                "upstream": upstream, "packages": packages, "python": sys.version,
                "source": source_files(), "lockfile": file_hash(lockfile),
                "shell": file_hash(ROOT / "scripts/run_qwen35_9b_course.sh"),
                "holdout": digest(bank), "streams": digest(streams), "history": file_hash(history_path)}
    return CourseInputs(identity, (dev_entries, dev_labels), bank, streams, history, historical_rows, audit)


def seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen input differs: {path}; use a fresh run directory")
    else:
        write_json(path, value)


def resume_identity(folder, current):
    """Reuse legacy course cache keys for the explicitly pinned retry-only update."""
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return current
    recorded = read_json(manifest)
    if (recorded == current or not (folder / "abc/manifest.json").is_file()
            or not (folder / "stages/adaptation.json").is_file()):
        return current
    pins = read_json(RETRY_COMPAT)
    if any(current["source"].get(name) != pair["current"] for name, pair in pins.items()):
        return current
    expected = {**current, "source": {**current["source"],
                **{name: pair["legacy"] for name, pair in pins.items()}}}
    return recorded if recorded == expected else current


def freeze(folder, identity, bank, streams, cfg):
    manifest = folder / "manifest.json"
    permitted = {"manifest.json.tmp"}
    if not manifest.exists() and any(p.name not in permitted for p in folder.iterdir()):
        raise ValueError("Use a fresh course directory or a verified course run")
    seal(manifest, identity)
    seal(folder / "frozen/holdout_questions.json", bank["entries"])
    seal(folder / "frozen/holdout_labels.json", bank["labels"])
    seal(folder / "frozen/streams.json", streams)
    seal(folder / "frozen/abc_config.json", cfg)


def smoke_check(folder, identity, cfg):
    task = course_stream.freeze(88017)[12]
    with locked_directory(folder):
        if not (folder / "smoke_manifest.json").exists() and any(
                item.name != "smoke_manifest.json.tmp" for item in folder.iterdir()):
            raise ValueError("Use a separate directory for the smoke test")
        seal(folder / "smoke_manifest.json", {"course": digest(identity), "task": task})
        repair_ledger(folder / "requests.jsonl")
        client = Client(cfg["llm"], folder / "requests.jsonl", timeout_retry=TIMEOUT_RETRY)
        result = cache(folder / "result.json", [digest(identity), task],
                       lambda: course_stream.play(client, task, "reset", []),
                       verify_fingerprints=True)
        return {"success": result["success"], "failure": result["failure"],
                "request_records": client.total_requests}


def repair_ledger(path):
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read() == b"\n":
            return
        end = stream.tell()
        start = end
        # A killed writer can leave only the final line incomplete.
        while start:
            left = max(start - 65536, 0)
            stream.seek(left)
            index = stream.read(start - left).rfind(b"\n")
            if index >= 0:
                start = left + index + 1
                break
            start = left
        stream.seek(start)
        tail = stream.read()
        try:
            json.loads(tail)
        except (ValueError, UnicodeError):
            # Preserve the prefix-independent evidence of the interruption without logging prompts.
            event("ledger", f"Discarded {len(tail)} bytes of an interrupted final ledger line")
            stream.truncate(start)
        else:
            stream.write(b"\n")


def stage(folder, name, execute, paths):
    target = folder / "stages" / f"{name}.json"
    if target.exists():
        marker = read_json(target)
        for relative, expected in marker["files"].items():
            path = folder / relative
            if not path.is_file() or file_hash(path) != expected:
                raise ValueError(f"Completed stage {name} has a missing or changed artifact: {relative}")
        return marker["result"]
    event("course", f"START {name}")
    result = execute()
    verified = {str(path.relative_to(folder)): file_hash(path) for path in sorted(set(paths()))}
    write_json(target, {"result": result, "files": verified})
    event("course", f"COMPLETE {name}")
    return result


def run_pipeline(folder, prepared):
    """Execute the 5-stage course experiment suite using shared frozen rules and scope labels.

    Stages run sequentially with shared provenance:
      1. `adaptation`: explore 80 goals, extract evidence-linked raw rules (Pool B),
         filter into Pool C, and freeze rule artifacts.
      2. `bfcl_base`: evaluate `no_adaptation`, `gtta_raw`, and `gtta_evidence_filtered`
         across all 200 BFCLv3 `multi_turn_base` tasks (`policy_max_tokens=512`).
      3. `taxonomy`: annotate both the historical corpus and fresh raw/filtered rules
         on the 3x3 scope/support rubric (`course_rules`).
      4. `bfcl_holdout`: evaluate 6 scope-separated arms on 48 unseen compositional
         tasks (`course_holdout`) and generate the regression review queue.
      5. `streams`: evaluate 3 seeded 30-task `echo` streams across 4 memory arms
         across the `v1` overwrite -> `v2` append semantic shift (`course_stream`).
    """
    run_id = digest(prepared.identity)
    runner = CourseRun(folder / "frozen/abc_config.json", folder / "abc", prepared.identity["source"])

    def adapt():
        """Run shared exploration, evidence-linked extraction, batch filtering, and freeze."""
        runner.freeze()
        bundle = course_rules.adaptation_bundle(runner.run)
        counts = runner.audit.data["counts"]
        feedback = read_json(runner.run / EXPLORATION_EVIDENCE_FILE)
        raw = [len(group) for group in bundle["raw"].values()]
        filtered = runner.evaluation_rules()["gtta_evidence_filtered"]
        return {"stage_counts": counts, "with_feedback": rate(sum(map(bool, feedback.values())), len(feedback)),
                "feedback_calls": sum(map(len, feedback.values())), "raw_rule_count": sum(raw),
                "filtered_rule_count": sum(map(len, filtered.values())),
                "domains_without_raw_rules": [domain for domain, rules in bundle["raw"].items() if not rules],
                "domains_without_filtered_rules": [domain for domain, rules in filtered.items() if not rules],
                "pipeline_degraded": runner.audit.degraded() or any(count == 0 for count in raw)}

    def adaptation_files():
        return (path for path in runner.run.rglob("*.json") if path.name != "pipeline_status.json"
                and "pipeline_status" not in path.parts)

    stage(folder, "adaptation", adapt, adaptation_files)
    adaptations = runner.evaluation_rules()
    stage(folder, "bfcl_base", lambda: summarize_bfcl(run_bfcl(
        runner, *prepared.development, {"no_adaptation": None, **adaptations}, folder / "base_episodes",
        run_id, "base")), lambda: (folder / "base_episodes").rglob("*.json"))

    def classify():
        """Annotate both historical and fresh raw/filtered rules with 3x3 scope/support labels."""
        fresh = course_rules.annotation_rows(course_rules.adaptation_bundle(runner.run))
        labels = {}
        for tag, rows in (("historical", prepared.historical_rows), ("fresh", fresh)):
            labels[tag] = course_rules.annotate(runner.client, rows, folder / "annotations" / tag, run_id)
            write_json(folder / f"annotations/{tag}.json", labels[tag])
        return {tag: course_rules.counts(rows) for tag, rows in labels.items()}

    stage(folder, "taxonomy", classify, lambda: (folder / "annotations").rglob("*.json"))
    annotations = read_json(folder / "annotations/fresh.json")
    holdout, ids = condition_rules(annotations, adaptations)
    seal(folder / "frozen/holdout_rules.json",
         {"pools": holdout, "ids": {condition: {domain: [row["id"] for row in rows]
                                                for domain, rows in by_domain.items()}
                                    for condition, by_domain in ids.items()}})

    def evaluate_holdout():
        """Evaluate the 6 scope-separated rule pools on the 48 holdout tasks and triage regressions."""
        results = run_bfcl(runner, prepared.holdout["entries"], prepared.holdout["labels"], holdout,
                           folder / "holdout_episodes", run_id, "holdout", ids)
        cases = review_regressions(results, annotations)
        write_json(folder / "holdout_review.json", cases)
        return {"conditions": summarize_bfcl(results),
                "review": {"cases": len(cases),
                           "flags": dict(Counter(flag for case in cases for flag in case["review_flags"]))}}

    stage(folder, "bfcl_holdout", evaluate_holdout,
          lambda: [folder / "holdout_review.json", folder / "frozen/holdout_rules.json",
                   *(folder / "holdout_episodes").rglob("*.json")])
    stage(folder, "streams", lambda: course_stream.run(runner.client, prepared.streams, folder / "stream_episodes", run_id),
          lambda: (folder / "stream_episodes").rglob("*.json"))


def status(folder):
    complete = [name for name in STAGES if (folder / "stages" / f"{name}.json").exists()]
    return {"state": "complete" if len(complete) == len(STAGES) else "incomplete",
            "complete": complete, "pending": [name for name in STAGES if name not in complete]}


def costs(path):
    by_stage = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                tag = row["tag"].split("/")
                key = "/".join(tag[:2]) if tag[0] in ("base", "holdout", "stream") else tag[0]
                by_stage.setdefault(key, []).append({
                    field: row.get(field) for field in ("usage", "status", "actual_model", "latency_seconds")})
    totals = {key: usage_summary(rows) for key, rows in sorted(by_stage.items())}
    for row in totals.values():
        row.pop("gpu_hours")
    return totals


def report_results(folder, summary):
    """Write a compact TeX fragment only when every formal phase has completed."""
    if summary["state"] != "complete":
        return
    sections = summary["sections"]

    def count(metric):
        return f"{metric['count']}/{metric['denominator']}"

    conditions = sections["bfcl_holdout"]["conditions"]
    base = ", ".join(count(row["overall"]["success"]) for row in sections["bfcl_base"].values())
    holdout = ", ".join(count(row["overall"]["success"]) for row in conditions.values())
    by_domain = "; ".join(
        f"{name} " + ", ".join(count(row["domains"][domain]["success"]) for row in conditions.values())
        for name, domain in (("files", course_holdout.FILES), ("vehicle", course_holdout.VEHICLE)))
    historical = sections["taxonomy"]["historical"]
    taxons = " and ".join("/".join(str(historical[pool]["types"].get(kind, 0)) for kind in course_rules.KINDS)
                         for pool in ("raw", "filtered"))
    def stream_results(arms):
        return ", ".join("/".join(str(arms[arm][phase]["success"]["count"]) for phase in course_stream.PHASES)
                         for arm in course_stream.ARMS)

    timings = "; ".join(f"{seed}: {stream_results(arms)}" for seed, arms in sections["streams"].items())
    value = (f"\\paragraph{{Server results.}} BFCL base passes (no rules, raw, filtered): {base}. "
             f"Holdout passes in the six listed conditions: {holdout}; {by_domain}. "
             f"Model-labeled historical type counts (environment/task/mixed) were {taxons} "
             "for raw and retained pools, respectively.\n\n"
             f"\\noindent Stream pass counts by seed and arm, in pre/early/late windows "
             f"of 12/6/12 tasks: {timings}. "
             "The exported summary contains paired outcomes, tool diagnostics, and request costs.\n")
    target = folder / "course_results.tex"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(target)


def export(folder, historical):
    state = status(folder)
    summary = {"protocol": PROTOCOL, **state,
               "verified_run": (folder / "manifest.json").exists(),
               "sections": {name: stage(folder, name, None, None) for name in state["complete"]},
               "costs": costs(folder / "abc/requests.jsonl"),
               "historical_echo": historical["echo"]["summary"],
               "notes": {"tokens": "Totals cover recorded responses. Interrupted requests may have unreported usage.",
                         "reference_calls": "Within-turn exact name and arguments. Equivalent calls may differ.",
                         "attribution": "A paired regression or rule exposure does not prove cause."}}
    write_json(folder / "summary.json", summary)
    report_results(folder, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "status", "export"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--service-metadata", type=Path,
                        default=os.environ.get("GTTA_COURSE_SERVICE_METADATA") or None,
                        help="Optional serving configuration for provenance")
    parser.add_argument("--offline", action="store_true", help="Check without contacting the model endpoint")
    parser.add_argument("--smoke", action="store_true", help="Run a separate one-request simulator fixture")
    args = parser.parse_args(argv)
    folder = args.run_dir.resolve()
    if args.offline and args.command != "check":
        parser.error("--offline is only supported by check")
    if args.smoke and (args.command != "check" or args.offline):
        parser.error("--smoke requires a live check")
    if args.command == "status":
        print(json.dumps(status(folder), indent=2))
        return 0
    settings = read_json(args.config)
    if args.command == "export":
        if not (folder / "manifest.json").is_file():
            raise ValueError("Cannot export a directory without a course manifest")
        with locked_directory(folder):
            corpus = ROOT / settings["historical_evidence"]
            if file_hash(corpus) != read_json(folder / "manifest.json")["history"]:
                raise ValueError("Historical evidence differs from the run manifest")
            repair_ledger(folder / "abc/requests.jsonl")
            print(json.dumps(export(folder, read_json(corpus)), indent=2))
        return 0
    cfg = effective_config(settings)
    service = None if args.offline else service_identity(args.service_metadata)
    prepared = prepare_inputs(settings, cfg, service)
    if args.command == "check":
        if not args.offline:
            check_endpoint(cfg)
        smoke = smoke_check(folder, prepared.identity, cfg) if args.smoke else None
        print(json.dumps({"holdout": prepared.holdout_audit,
                          "stream_lengths": {seed: len(tasks) for seed, tasks in prepared.streams.items()},
                          "service_checked": not args.offline, "smoke": smoke}, indent=2))
        return int(smoke is not None and not smoke["success"])
    with locked_directory(folder):
        identity = resume_identity(folder, prepared.identity)
        freeze(folder, identity, prepared.holdout, prepared.streams, cfg)
        state = status(folder)
        if state["state"] == "complete":
            print(json.dumps(export(folder, prepared.history), indent=2))
            return 0
        repair_ledger(folder / "abc/requests.jsonl")
        with run_logging(folder, "course"):
            event("transport", f"Timeout retry policy: {TIMEOUT_RETRY[0]} retries, {TIMEOUT_RETRY[1]}s between attempts")
            if identity != prepared.identity:
                event("run", "Retained verified legacy cache keys for the retry-only source update")
            try:
                check_endpoint(cfg)
                run_pipeline(folder, prepared._replace(identity=identity))
            finally:
                repair_ledger(folder / "abc/requests.jsonl")
                export(folder, prepared.history)
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, ModelError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
