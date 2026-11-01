"""Export compact, reviewable empirical evidence without duplicating full prompts."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtta.io import ROOT, append_jsonl, file_hash, read_json, read_jsonl, write_json
from gtta.report import usage_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/deepseek_smoke_v2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/deepseek_flash_dev")
    args = parser.parse_args()
    source, dest = args.run_dir, args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    files = ["manifest.json", "summary.dev.json", "metrics.dev.csv", "report.dev.md",
             "environment_dynamics.raw.json", "environment_dynamics.filtered.json",
             "rules.raw.evidence.json", "rules.filtered.evidence.json"]
    exported = {}
    for name in files:
        shutil.copyfile(source / name, dest / name)
        exported[name] = file_hash(source / name)
    representative = ["exploration/explore_VehicleControlAPI_0.json",
                      "evaluation/dev/no_adaptation/multi_turn_base_64.json",
                      "evaluation/dev/gtta_filtered/multi_turn_base_64.json",
                      "evaluation/dev/no_adaptation/multi_turn_base_37.json",
                      "evaluation/dev/gtta_raw/multi_turn_base_37.json"]
    for name in representative:
        trajectory = read_json(source / name)["value"]
        write_json(dest / "trajectories" / Path(name).parent.name / Path(name).name, trajectory)
    shutil.copytree(source / "source_snapshot", dest / "source_snapshot", dirs_exist_ok=True)
    ledger = read_jsonl(source / "requests.jsonl")
    metadata = [{k: v for k, v in row.items() if k not in ("messages", "response")} for row in ledger]
    path = dest / "requests.metadata.jsonl"
    path.write_text("", encoding="utf-8")
    for row in metadata:
        append_jsonl(path, row)
    accounting = {"effective_run": usage_summary(ledger), "excluded_runs": {}}
    for name in ("deepseek_auth_check", "deepseek_strict_decoder_diagnostic"):
        path = source.parent / name / "requests.jsonl"
        if path.exists():
            accounting["excluded_runs"][name] = usage_summary(read_jsonl(path))
    write_json(dest / "accounting.json", accounting)
    write_json(dest / "export.json", {"source_run": str(source.relative_to(ROOT)), "copied_file_sha256": exported,
                                       "original_full_ledger_sha256": file_hash(source / "requests.jsonl"),
                                       "notes": "Representative trajectories are unwrapped from cache envelopes. Request metadata excludes full prompts/responses. Full originals remain in source_run."})
    print(f"Exported results: {dest}")


if __name__ == "__main__":
    main()
