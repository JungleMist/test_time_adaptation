"""Fetch the exact upstream revision without installing its unrelated model SDKs."""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtta.io import write_json
from gtta.upstream import COMMIT, VENDOR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ignore-proxy", action="store_true")
    args = parser.parse_args()
    import os
    env = os.environ.copy()
    if args.ignore_proxy:
        for key in list(env):
            if key.lower() in ("https_proxy", "http_proxy", "all_proxy"):
                env.pop(key)
    if not VENDOR.exists():
        VENDOR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "https://github.com/r2llab/GTTA.git", str(VENDOR)], check=True, env=env)
    actual = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        dirty = subprocess.check_output(["git", "-C", str(VENDOR), "status", "--porcelain"], text=True)
        if dirty.strip():
            raise SystemExit("Upstream checkout has local edits; refusing to change revision.")
        subprocess.run(["git", "-C", str(VENDOR), "fetch", "origin", COMMIT], check=True, env=env)
        subprocess.run(["git", "-C", str(VENDOR), "checkout", "--detach", COMMIT], check=True)
    write_json(VENDOR.parent / "GTTA.lock.json", {"repository": "https://github.com/r2llab/GTTA", "commit": COMMIT})
    print(f"Official GTTA ready: {COMMIT}")


if __name__ == "__main__":
    main()
