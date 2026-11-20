"""Resumable Qwen3.5-9B experiment suite for AIAA-4051 Project 9."""

import argparse
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlsplit

from . import course_holdout, course_rules, course_stream
from .client import Client, ModelError
from .course_budget import Budget, BudgetStop, STOP_HOURS, verify_allocation
from .decoding.official import decode_calls
from .environment_switch import locked_directory, rate
from .evidence_abc import ARTIFACTS, EvidenceRun
from .io import ROOT, digest, file_hash, read_json, write_json
from .paper import score, validate
from .pipeline import cache, source_files
from .progress import event, run_logging
from .report import usage_summary
from .upstream import base_benchmark, pinned_benchmark_identity

STAGES = ("adaptation", "bfcl_base", "taxonomy", "bfcl_holdout", "streams")
KEY_VAR = "GTTA_COURSE_API_KEY"
PROTOCOL = "aiaa4051_project9_course_v1"


class CourseRun(EvidenceRun):
    strict_task_errors = True

    def episode_client(self, cfg):
        # The course uses the same alias and generation settings for every arm.
        if cfg != self.client.config:
            raise ValueError("Course evaluation client settings changed")
        return self.client


def effective_config(settings):
    cfg = read_json(ROOT / settings["abc_config"])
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
        raise ValueError("Use --service-metadata to record the dedicated GPU service")
    data = read_json(path)
    fields = {"engine", "engine_version", "checkpoint", "revision", "precision", "quantization", "gpu_uuids", "serving"}
    if (set(data) != fields or any(not isinstance(data[k], str) or not data[k].strip()
                                   for k in fields - {"gpu_uuids", "serving"})
            or not isinstance(data["serving"], dict) or not data["serving"]
            or not isinstance(data["gpu_uuids"], list) or not data["gpu_uuids"]
            or not all(isinstance(x, str) and x.startswith("GPU-") for x in data["gpu_uuids"])
            or len(set(data["gpu_uuids"])) != len(data["gpu_uuids"])):
        raise ValueError("Invalid service metadata; see docs/COURSE_RUN.md")
    return data


def check_endpoint(config):
    key = os.environ.get(KEY_VAR)
    headers = {"Authorization": "Bearer " + key} if key else {}
    request = urllib.request.Request(config["llm"]["base_url"] + "/models", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        models = {model["id"] for model in json.load(response)["data"]}
    if config["policies"][0] not in models:
        raise ValueError("Configured model alias is missing from /v1/models")


def prepare_inputs(settings, cfg, service):
    if settings["protocol"] != PROTOCOL or settings["gpu_hour_limit"] != STOP_HOURS:
        raise ValueError("Unexpected course protocol or GPU limit")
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
    return identity, (dev_entries, dev_labels), bank, streams, history, historical_rows, audit


def seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen input differs: {path}; use a fresh run directory")
    else:
        write_json(path, value)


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
        budget = Budget(folder / "gpu_budget.json", len(identity["service"]["gpu_uuids"]))
        with budget.session():
            client = Client(cfg["llm"], folder / "requests.jsonl", before_attempt=budget.before_attempt)
            result = cache(folder / "result.json", [digest(identity), task],
                           lambda: course_stream.play(client, task, "reset", []),
                           verify_fingerprints=True)
        return {"success": result["success"], "failure": result["failure"],
                "request_records": client.total_requests, "gpu_hours": budget.snapshot()["gpu_hours"]}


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


def run_bfcl(runner, entries, labels, conditions, folder, identity, tag, rule_ids=None):
    results = {condition: [] for condition in conditions}
    label_map = {row["id"]: row["ground_truth"] for row in labels}
    for index, entry in enumerate(entries):
        offset = index % len(conditions)
        order = list(conditions)
        for condition in order[offset:] + order[:offset]:
            dynamics = conditions[condition]
            task_id = entry["id"]
            runner.current_tag = f"{tag}/{condition}/{task_id}"
            event("progress", f"{runner.current_tag} {index + 1}/{len(entries)}")
            # The upstream path field can describe the tools used in the reference.
            visible = {key: entry[key] for key in ("id", "question", "initial_config", "involved_classes")}
            reference = label_map[task_id]
            selected_ids = [row for domain in visible["initial_config"]
                            for row in (rule_ids or {}).get(condition, {}).get(domain, [])]

            def play():
                record = runner.episode(visible, runner.cfg["policies"][0], dynamics=dynamics)
                trajectory = record["trajectory"]
                grade = score(record, visible, reference, decode_calls)
                return {"id": task_id, "domain": "+".join(visible["involved_classes"]),
                        "score": grade, "calls": course_holdout.reference_counts(trajectory, reference),
                        "injected_rules": sum(map(len, (trajectory["rules"] or {}).values())),
                        "injected_rule_ids": [row["id"] for row in selected_ids],
                        "record": record}

            row = cache(folder / condition / f"{task_id}.json",
                        [identity, condition, visible, dynamics, selected_ids, reference],
                        play, verify_fingerprints=True)
            results[condition].append(row)
    return results


def summarize_bfcl(results):
    baseline = {row["id"]: row["score"]["valid"] for row in results["no_adaptation"]}
    summary = {}
    for condition, group in results.items():
        domains = sorted({row["domain"] for row in group})
        def metrics(rows):
            n = len(rows)
            return {"success": rate(sum(row["score"]["valid"] for row in rows), n),
                    "positive_transfer": rate(sum(not baseline[row["id"]] and row["score"]["valid"]
                                                  for row in rows), n),
                    "negative_transfer": rate(sum(baseline[row["id"]] and not row["score"]["valid"]
                                                  for row in rows), n),
                    "rule_exposure": rate(sum(row["injected_rules"] > 0 for row in rows), n),
                    "injected_rule_count": sum(row["injected_rules"] for row in rows),
                    "failures": dict(Counter(row["score"].get("error_type", "unknown") for row in rows
                                             if not row["score"]["valid"])),
                    "calls": course_holdout.call_rates(rows)}
        summary[condition] = {"overall": metrics(group),
                              "domains": {d: metrics([row for row in group if row["domain"] == d])
                                          for d in domains}}
    return summary


def review_regressions(results, annotations):
    """Produce an evidence queue. Exposure alone cannot attribute a failure to a rule."""
    labels = {row["id"]: row for row in annotations}
    base = {row["id"]: row for row in results["no_adaptation"]}
    cases = []
    for condition, rows in results.items():
        if condition == "no_adaptation":
            continue
        for row in rows:
            original = base[row["id"]]
            if not original["score"]["valid"] or row["score"]["valid"]:
                continue
            outcome = row["record"]["trajectory"]
            actions = {course_holdout.normalize(call) for turn in outcome["decoded"] for step in turn for call in step}
            original_actions = {course_holdout.normalize(call) for turn in original["record"]["trajectory"]["decoded"]
                                for step in turn for call in step}
            candidates = [labels[key] for key in row["injected_rule_ids"]]
            matches = []
            for candidate in candidates:
                try:
                    action = course_holdout.normalize(candidate["rule"]["action_taken"])
                except (SyntaxError, AttributeError):
                    continue
                if action in actions - original_actions:
                    matches.append(candidate)
            extraction = [x["id"] for x in matches if x["support"] == "contradicted"]
            transfer = [x["id"] for x in matches if x["type"] == "task" and x["support"] == "supported"]
            execution = bool(outcome["tool_errors"] or outcome["decode_errors"] or outcome["step_limit_hits"])
            reasons = []
            if extraction:
                reasons.append("candidate_incorrect_extraction")
            if transfer:
                reasons.append("candidate_inappropriate_transfer")
            if execution:
                reasons.append("observable_execution_failure")
            cases.append({
                "id": row["id"], "domain": row["domain"], "condition": condition, "score": row["score"],
                "review_flags": reasons or ["insufficient_evidence"],
                "potential_extraction_error_ids": extraction,
                "potential_out_of_scope_ids": transfer,
                "attribution": "insufficient",
                "baseline_actions": original["record"]["trajectory"]["decoded"],
                "adapted_actions": outcome["decoded"],
            })
    return cases


def condition_rules(annotations, adaptations):
    holdout = {"no_adaptation": None, **adaptations}
    ids = {}
    for condition, pool in (("gtta_raw", "raw"), ("gtta_evidence_filtered", "filtered"),
                            *((kind, "raw") for kind in course_rules.KINDS)):
        grouped = {}
        for row in annotations:
            if row["pool"] == pool and (condition not in course_rules.KINDS or row["type"] == condition):
                grouped.setdefault(row["domain"], []).append(row)
        ids[condition] = grouped
        if condition in course_rules.KINDS:
            holdout[condition] = {domain: [row["rule"] for row in rows] for domain, rows in grouped.items()}
    for condition, rules in adaptations.items():
        for domain, values in rules.items():
            if values != [row["rule"] for row in ids[condition].get(domain, [])]:
                raise ValueError(f"Rule IDs do not match the frozen injection order for {condition}/{domain}")
    return holdout, ids


def run_pipeline(folder, prepared, cfg, before_attempt):
    identity, development, bank, streams, _, historical_rows, _ = prepared
    run_id = digest(identity)
    runner = CourseRun(folder / "frozen/abc_config.json", folder / "abc", verify_fingerprints=True)
    runner.client = Client(cfg["llm"], runner.ledger, before_attempt=before_attempt)

    def adapt():
        runner.freeze()
        bundle = course_rules.adaptation_bundle(runner.run)
        counts = runner.audit.data["counts"]
        feedback = read_json(runner.run / ARTIFACTS[2])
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
        runner, *development, {"no_adaptation": None, **adaptations}, folder / "base_episodes",
        run_id, "base")), lambda: (folder / "base_episodes").rglob("*.json"))

    def classify():
        fresh = course_rules.annotation_rows(course_rules.adaptation_bundle(runner.run))
        labels = {}
        for tag, rows in (("historical", historical_rows), ("fresh", fresh)):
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
        results = run_bfcl(runner, bank["entries"], bank["labels"], holdout,
                           folder / "holdout_episodes", run_id, "holdout", ids)
        cases = review_regressions(results, annotations)
        write_json(folder / "holdout_review.json", cases)
        return {"conditions": summarize_bfcl(results),
                "review": {"cases": len(cases),
                           "flags": dict(Counter(flag for case in cases for flag in case["review_flags"]))}}

    stage(folder, "bfcl_holdout", evaluate_holdout,
          lambda: [folder / "holdout_review.json", folder / "frozen/holdout_rules.json",
                   *(folder / "holdout_episodes").rglob("*.json")])
    stage(folder, "streams", lambda: course_stream.run(runner.client, streams, folder / "stream_episodes", run_id),
          lambda: (folder / "stream_episodes").rglob("*.json"))


def status(folder):
    complete = [name for name in STAGES if (folder / "stages" / f"{name}.json").exists()]
    budget = folder / "gpu_budget.json"
    accounting = read_json(budget) if budget.exists() else None
    return {"state": "complete" if len(complete) == len(STAGES) else "incomplete",
            "complete": complete, "pending": [name for name in STAGES if name not in complete],
            "budget": accounting}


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
    return {key: usage_summary(rows) for key, rows in sorted(by_stage.items())}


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
             f"Formal allocation cost was {summary['budget']['gpu_hours']:.3f} GPU-hours. "
             "The exported summary contains paired outcomes, tool diagnostics, and request costs.\n")
    target = folder / "course_results.tex"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(target)


def export(folder, historical):
    state = status(folder)
    request_costs = costs(folder / "abc/requests.jsonl")
    dispatches = (state["budget"] or {}).get("dispatches")
    summary = {"protocol": PROTOCOL, **state,
               "verified_run": (folder / "manifest.json").exists(),
               "sections": {name: stage(folder, name, None, None) for name in state["complete"]},
               "costs": request_costs,
               "dispatches_without_ledger_record": (None if dispatches is None else
                   dispatches - sum(row["requests"] for row in request_costs.values())),
               "historical_echo": historical["echo"]["summary"],
               "notes": {"gpu_hours": "Dedicated GPU allocation (wall time × verified device count).",
                         "tokens": "Totals cover recorded responses. Interrupted requests may have unreported usage.",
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
                        default=os.environ.get("GTTA_COURSE_SERVICE_METADATA"))
    parser.add_argument("--worker-pid", type=int, action="append")
    parser.add_argument("--offline", action="store_true", help="Offline check without service metadata")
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
    pids = args.worker_pid or [int(pid) for pid in os.environ.get("GTTA_COURSE_WORKER_PIDS", "").split()]
    prepared = prepare_inputs(settings, cfg, service)
    identity, _, bank, streams, history, _, audit = prepared
    if args.command == "check":
        if not args.offline:
            verify_allocation(service, pids)
            check_endpoint(cfg)
        smoke = smoke_check(folder, identity, cfg) if args.smoke else None
        print(json.dumps({"holdout": audit, "stream_lengths": {k: len(v) for k, v in streams.items()},
                          "service_checked": not args.offline, "smoke": smoke}, indent=2))
        return int(smoke is not None and not smoke["success"])
    with locked_directory(folder):
        freeze(folder, identity, bank, streams, cfg)
        state = status(folder)
        if state["state"] == "complete":
            print(json.dumps(export(folder, history), indent=2))
            return 0
        server_check = 0
        budget = Budget(folder / "gpu_budget.json", len(service["gpu_uuids"]))
        repair_ledger(folder / "abc/requests.jsonl")

        def before_attempt():
            nonlocal server_check
            now = time.monotonic()
            if now - server_check >= 60:
                verify_allocation(service, pids)
                server_check = now
            budget.before_attempt()

        exit_code = 0
        with run_logging(folder, "course"):
            try:
                with budget.session():
                    verify_allocation(service, pids)
                    check_endpoint(cfg)
                    server_check = time.monotonic()
                    run_pipeline(folder, prepared, cfg, before_attempt)
            except BudgetStop as exc:
                event("budget", str(exc))
                exit_code = 75
            finally:
                repair_ledger(folder / "abc/requests.jsonl")
                export(folder, history)
        return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, ModelError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
