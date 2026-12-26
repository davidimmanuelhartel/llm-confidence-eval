"""Load and verify the frozen SimpleQA adaptation."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_dataset():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dataset checksum changed: {name}")
    questions = read_jsonl(ROOT / "data/questions.jsonl")
    keys = {r["id"]: r["correct_option"] for r in read_jsonl(ROOT / "data/answer_key.jsonl")}
    return manifest, questions, keys
