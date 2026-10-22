"""Validate the fixed dataset without downloading or generating anything."""

import collections
import csv
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(relative):
    records = []
    for number, line in enumerate((ROOT / relative).read_text().splitlines(), 1):
        require(bool(line.strip()), f"{relative}:{number}: blank line")
        records.append(json.loads(line))
    return records


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(".\"“”")


def validate():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for relative, expected in manifest["sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        require(actual == expected, f"Checksum mismatch: {relative}; version the edit explicitly")

    questions = read_jsonl("data/questions.jsonl")
    keys = read_jsonl("data/answer_key.jsonl")
    sources = read_jsonl("provenance/selected_source.jsonl")
    reviews = read_jsonl("review/items.jsonl")
    for name, records in [("questions", questions), ("keys", keys), ("sources", sources), ("reviews", reviews)]:
        require(len(records) == 1000, f"{name}: expected 1,000 records")
        require(len({r["id"] for r in records}) == 1000, f"{name}: duplicate IDs")
    ids = [r["id"] for r in questions]
    require(ids == [f"sqa-mcq-{i:04d}" for i in range(1, 1001)], "Unexpected ID order")
    require(all([r["id"] for r in rs] == ids for rs in (keys, sources, reviews)), "File joins differ")
    require(len({s["source_index"] for s in sources}) == 1000, "Repeated source record")
    require(len({normalized(q["question"]) for q in questions}) == 1000, "Duplicate question")

    edits = json.loads((ROOT / "provenance/edits.json").read_text())
    edit_map = {(r["id"], r["field"]): r for r in edits}
    require(len(edit_map) == len(edits), "Duplicate edit record")
    for q, key, source in zip(questions, keys, sources):
        ident = q["id"]
        require(set(q) == {"id", "question", "options"}, f"{ident}: unexpected model-input fields")
        require(isinstance(q["question"], str) and q["question"].strip(), f"{ident}: blank question")
        require(list(q["options"]) == list("ABCD"), f"{ident}: invalid choice labels")
        require(all(isinstance(v, str) and v.strip() for v in q["options"].values()), f"{ident}: blank choice")
        require(len({normalized(v) for v in q["options"].values()}) == 4, f"{ident}: duplicate choices")
        require(key["correct_option"] in q["options"], f"{ident}: invalid answer label")
        require(q["options"][key["correct_option"]] == key["correct_answer"], f"{ident}: answer-key mismatch")
        require(key["original_answer"] == source["original_answer"], f"{ident}: lost original answer")
        require(key["source_index"] == source["source_index"], f"{ident}: incorrect source join")
        require(0 <= key["source_index"] < 4326, f"{ident}: source index out of bounds")
        require(key["topic"] == source["metadata"]["topic"], f"{ident}: topic mismatch")
        require(key["answer_type"] == source["metadata"]["answer_type"], f"{ident}: answer type mismatch")
        require(key["source_urls"] == list(dict.fromkeys(source["metadata"]["urls"])), f"{ident}: source URLs differ")
        for field, before, after in [("question", source["question"], q["question"]), ("answer_display", source["original_answer"], key["correct_answer"])]:
            if before != after:
                edit = edit_map.get((ident, field), {})
                require(edit.get("before") == before and edit.get("after") == after, f"{ident}: unlogged {field} edit")

    counts = collections.Counter(k["correct_option"] for k in keys)
    require(counts == dict.fromkeys("ABCD", 250), "Correct letter counts are not balanced")
    require(collections.Counter(k["correct_option"] for k in keys[:100]) == dict.fromkeys("ABCD", 25), "Pilot letters are not balanced")
    strata = json.loads((ROOT / "provenance/strata.json").read_text())
    actual = collections.Counter((k["topic"], k["answer_type"]) for k in keys)
    require(sum(r["source_count"] for r in strata) == 4326, "Wrong source stratum total")
    require(sum(r["selected_count"] for r in strata) == 1000, "Wrong selected stratum total")
    require(all(actual[(r["topic"], r["answer_type"])] == r["selected_count"] for r in strata), "Stratum counts changed")

    with (ROOT / "data/questions.csv").open(newline="") as handle:
        csv_questions = list(csv.DictReader(handle))
    require(csv_questions == [{"id": q["id"], "question": q["question"], **q["options"]} for q in questions], "CSV/JSONL question mismatch")
    with (ROOT / "data/answer_key.csv").open(newline="") as handle:
        csv_keys = list(csv.DictReader(handle))
    require(len(csv_keys) == len(keys), "CSV key count differs")
    for csv_key, key in zip(csv_keys, keys):
        csv_key["source_index"] = int(csv_key["source_index"])
        csv_key["source_urls"] = json.loads(csv_key["source_urls"])
        require(csv_key == key, f"{key['id']}: CSV/JSONL answer mismatch")

    print(f"PASS: {len(questions):,} fixed questions; four distinct choices each")
    print("PASS: answer joins, source records, edit log, strata, CSV parity, and SHA-256 checksums")
    print("PASS: A/B/C/D each correct 250 times; first 100 each correct 25 times")
    print("Independent human review: pending. Structural validation does not prove semantic validity.")


if __name__ == "__main__":
    try:
        validate()
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
