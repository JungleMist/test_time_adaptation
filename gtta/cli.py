import argparse
import json
import sys
from pathlib import Path

from .client import ModelError
from .io import ROOT, read_json, write_json
from .pipeline import Pipeline, RunIdentityError, prepare
from .report import summarize
from .progress import event, run_logging


def main():
    parser = argparse.ArgumentParser(description="Project 9 non-parametric GTTA on official BFCLv3")
    parser.add_argument("command", choices=["prepare", "doctor", "synthesize", "explore", "extract", "filter", "evaluate", "freeze", "report", "run", "offline-check"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=ROOT / "data/splits/smoke.json")
    parser.add_argument("--run-dir", type=Path, help="Output directory (default: ROOT/outputs/<config filename without extension>)")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--verify-fingerprints", action="store_true", help="Verify run identity, cache hashes and frozen inputs (disabled by default for debugging)")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = ROOT / "outputs" / args.config.stem
    try:
        from .paper import SUBSTITUTION_PROTOCOLS, load_config
        configured_protocol = load_config(args.config).get("protocol")
        if configured_protocol in ("bfcl_paper_dg_v1", *SUBSTITUTION_PROTOCOLS) and args.command != "offline-check":
            if args.command == "doctor" or args.split != "dev" or args.split_file != ROOT / "data/splits/smoke.json":
                raise ValueError("Paper protocols use the full category; use python -m gtta.paper check/run without dev/test split options")
            from .paper import main as paper_main
            paper_main([args.command, "--config", str(args.config), "--run-dir", str(args.run_dir)]
                       + (["--verify-fingerprints"] if args.verify_fingerprints else []))
            return
        if args.command == "prepare":
            result = prepare(args.config, args.split_file, verify_fingerprints=args.verify_fingerprints)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "offline-check":
            from .offline import offline_check
            result = offline_check(args.run_dir)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "report":
            result = summarize(args.run_dir, args.split)
            write_json(args.run_dir / "status.json", {"status": "stage_completed", "stage": args.command, "split": args.split})
            print(f"Completed {args.command}. Artifacts: {args.run_dir.resolve()}")
        else:
            pipeline = Pipeline(args.config, args.split_file, args.run_dir, verify_fingerprints=args.verify_fingerprints)
            with run_logging(args.run_dir, args.command):
                event("run", f"fingerprint verification={args.verify_fingerprints}")
                if args.command == "doctor":
                    result = pipeline.client.complete([{"role": "user", "content": "Reply with OK."}], "policy", "doctor", max_tokens=16)
                    write_json(args.run_dir / "doctor.json", {"status": "ok", "reply": result})
                elif args.command == "evaluate":
                    pipeline.evaluate(args.split)
                    result = summarize(args.run_dir, args.split)
                elif args.command == "run":
                    pipeline.evaluate(args.split)
                    result = summarize(args.run_dir, args.split)
                else:
                    result = getattr(pipeline, args.command)()
                write_json(args.run_dir / "status.json", {"status": "stage_completed", "stage": args.command, "split": args.split})
                print(f"Completed {args.command}. Artifacts: {args.run_dir.resolve()}")
    except Exception as e:
        expected = isinstance(e, (ModelError, ValueError, RuntimeError, FileNotFoundError))
        status = {"status": "blocked" if isinstance(e, ModelError) else "failed" if expected else "crashed",
                  "stage": args.command, "error": str(e), "error_type": type(e).__name__,
                  "empirical_baseline_complete": False}
        # Never overwrite an archived run's status if initialization rejected different inputs.
        if (args.run_dir / "manifest.json").exists() and not isinstance(e, RunIdentityError):
            write_json(args.run_dir / "last_error.json", status)
        print(json.dumps(status, ensure_ascii=False), file=sys.stderr)
        if not expected:
            # Unexpected failures keep their traceback after the status is recorded.
            raise
        raise SystemExit(1)


if __name__ == "__main__":
    main()
