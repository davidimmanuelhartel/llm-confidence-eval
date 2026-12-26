"""Reproduce the article's group comparisons from the frozen responses."""

import json
from statistics import mean

from src.calibration import metrics
from src.datasets import ROOT, load_dataset, read_jsonl
from src.evaluation import shared_results


def report():
    manifest, _, keys = load_dataset()
    config = json.loads((ROOT / "models.json").read_text())
    models = config["models"]
    saved, common = shared_results(ROOT / "results", models, config, manifest, keys)
    if len(saved) != len(models):
        raise ValueError("Missing model file in results/")
    groups = {"selected_choice_probability": {}, "verbal_probability": {}}
    for model, rows in saved:
        source, = {r["confidence_source"] for r in rows.values()}
        groups[source][model["name"]] = metrics(rows[q] for q in common)
    return len(common), groups


def averages(group):
    scores = list(group.values())
    return {
        "accuracy": mean(m["accuracy"] for m in scores),
        "absolute_gap": mean(abs(m["gap"]) for m in scores),
        "ece": mean(m["ece"] for m in scores),
        "brier": mean(m["brier"] for m in scores),
    }


if __name__ == "__main__":
    n, groups = report()
    print(f"{n:,} shared questions")
    for source, group in groups.items():
        print(source, len(group), {k: round(v, 6) for k, v in averages(group).items()})

    costs = [r["usage"]["cost"] for path in (ROOT / "results").glob("*.jsonl")
             for r in read_jsonl(path) if isinstance((r.get("usage") or {}).get("cost"), (float, int))]
    print(f"Recorded usage.cost: {sum(costs):.4f} across {len(costs):,} rows (partial)")
