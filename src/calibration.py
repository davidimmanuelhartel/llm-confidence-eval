"""Metrics for the probability that a selected answer is correct."""

from math import fsum


def metrics(rows, bins=10):
    """Use equal-width bins, including confidence 1 in the final bin."""
    if bins < 1:
        raise ValueError("Expected at least one bin")
    buckets = [[] for _ in range(bins)]
    scores, labels = [], []
    for row in rows:
        p, y = row["confidence"], row["correct"]
        if not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("Invalid probability or label")
        scores.append(p)
        labels.append(y)
        buckets[min(int(p * bins), bins - 1)].append(p - y)
    n = len(scores)
    if not n:
        raise ValueError("No shared answers")
    accuracy, confidence = fsum(labels) / n, fsum(scores) / n
    return dict(accuracy=accuracy, confidence=confidence, gap=confidence - accuracy,
                ece=fsum(abs(fsum(bucket)) for bucket in buckets) / n,
                brier=fsum((p - y) ** 2 for p, y in zip(scores, labels)) / n)
