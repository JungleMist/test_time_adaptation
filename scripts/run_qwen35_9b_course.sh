#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
python="${GTTA_PYTHON:-$root/.venv-paper/bin/python}"
if ! command -v "$python" >/dev/null 2>&1; then
    printf '%s\n' "Missing $python. Install requirements-paper.lock.txt in .venv-paper or set GTTA_PYTHON." >&2
    exit 2
fi
exec "$python" -m gtta.course --config configs/qwen35_9b_course.json "$@"
