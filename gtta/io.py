import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(canonical(value) + "\n")


def json_array(text):
    """Accept an array, one fenced array, or an array with trailing commentary.

    Chat backends frequently wrap rule/goal JSON in ``` fences or append prose.
    Scanning is parse-only: the first bracket that decodes to a JSON array wins,
    and nothing is invented. The raw model text stays in the request ledger.
    """
    text = text.strip()
    # One whole-text fence, multi- or single-line, with an optional language tag.
    fenced = re.fullmatch(r"```[\w-]*\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except ValueError:
        value = None
        decoder = json.JSONDecoder()
        for start in (i for i, ch in enumerate(text) if ch == "["):
            try:
                candidate, _ = decoder.raw_decode(text[start:])
            except ValueError:
                continue
            if isinstance(candidate, list):
                value = candidate
                break
        if value is None:
            raise
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array")
    return value
