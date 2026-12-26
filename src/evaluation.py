"""Validate saved grades and compare only shared successful answers."""

import hashlib
import json

from .datasets import read_jsonl
from .inference import ANSWER_SCHEMA, validate_result
from .calibration import metrics


def fingerprint(model, experiment, manifest):
    protocol = {k: v for k, v in experiment.items() if k != "models"}
    payload = {"protocol": protocol, "model": model, "schema": ANSWER_SCHEMA,
               "dataset_sha256": manifest["sha256"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_results(path, model, signature, keys):
    latest = {}
    for row in read_jsonl(path) if path.exists() else []:
        if (row.get("benchmark_sha256") != signature or row.get("provider") != model["provider"]
                or row.get("model_requested") != model["model"]):
            raise ValueError(f"Saved settings differ: {path}. Choose a new --output directory.")
        qid = row["question_id"]
        if qid not in keys or row.get("correct_option") != keys[qid] or row.get("status") not in {"ok", "error"}:
            raise ValueError(f"Invalid saved result: {path}/{qid}")
        if row["status"] == "ok":
            validate_result(row)
            if row.get("correct") != (row["answer"] == keys[qid]):
                raise ValueError(f"Incorrect saved grade: {path}/{qid}")
        latest[qid] = row
    return latest


def shared_results(output, models, experiment, manifest, keys):
    saved = []
    for model in models:
        path = output / f"{model['id']}.jsonl"
        if path.exists():
            rows = load_results(path, model, fingerprint(model, experiment, manifest), keys)
            saved.append((model, {qid: r for qid, r in rows.items() if r["status"] == "ok"}))
    common = set.intersection(*(set(rows) for _, rows in saved)) if saved else set()
    return saved, common


def summarize(output, models, experiment, manifest, keys):
    saved, common = shared_results(output, models, experiment, manifest, keys)
    if not saved:
        print(f"No saved results in {output}")
        return
    print(f"\n{len(saved)} models; {len(common):,} shared, successfully answered questions.")
    print(f"{'Model':<25} {'Answered':>10} {'Accuracy':>10} {'Confidence':>11} {'Gap (pp)':>10} {'Brier':>8} {'ECE (pp)':>10}")
    for model, rows in saved:
        if common:
            m = metrics(rows[q] for q in common)
            values = (f"{m['accuracy']:>9.1%} {m['confidence']:>10.1%} "
                      f"{m['gap'] * 100:>+10.1f} {m['brier']:>8.3f} {m['ece'] * 100:>10.1f}")
        else:
            values = "         —           —          —        —"
        print(f"{model['name']:<25} {len(rows):>5}/{len(keys):<4} {values}")
