"""
Evaluation metrics — pure functions used by all Phase 14 evaluators.

Retrieval metrics
-----------------
precision_at_k   — P@K: fraction of top-K results that are relevant
recall_at_k      — R@K: fraction of relevant items in top-K
ndcg_at_k        — NDCG@K: normalized discounted cumulative gain
reciprocal_rank  — 1/rank of first relevant result (0 if none)
average_ndcg     — mean NDCG@K over multiple query lists

Classification metrics
----------------------
average_precision — area under precision-recall curve for binary labels
precision_at_threshold — precision at a fixed score threshold

Calibration metrics
-------------------
expected_calibration_error — ECE binned over *n_bins* confidence intervals

Regression metrics
------------------
mean_absolute_error — MAE between two float lists
pearson_correlation — Pearson r between two float lists
"""

from __future__ import annotations

import math
from collections import defaultdict


# ===========================================================================
# Retrieval
# ===========================================================================


def precision_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    """Fraction of the first *k* retrieved items that are in *relevant*.

    Returns 0.0 when *k* ≤ 0 or *retrieved* is empty.
    """
    if k <= 0 or not retrieved:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    """Fraction of *relevant* items that appear in the first *k* retrieved.

    Returns 0.0 when *relevant* is empty or *k* ≤ 0.
    """
    if k <= 0 or not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def _dcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    return dcg


def ndcg_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at *k*.

    Returns 0.0 when *relevant* is empty.  Returns 1.0 when all top-*k*
    results are relevant.
    """
    if not relevant or k <= 0:
        return 0.0
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / math.log2(r + 2) for r in range(ideal_hits))
    if ideal_dcg == 0.0:
        return 0.0
    return _dcg_at_k(retrieved, relevant, k) / ideal_dcg


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal of the rank of the first relevant result.

    Returns 0.0 when no relevant item appears in *retrieved*.
    """
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def average_ndcg(
    predictions: list[list[str]],
    ground_truth: list[list[str]],
    k: int = 10,
) -> float:
    """Mean NDCG@*k* across all query/ground-truth pairs.

    Parameters
    ----------
    predictions:
        One ranked list of result IDs per query.
    ground_truth:
        One list of relevant IDs per query.
    k:
        Cutoff rank (default 10).
    """
    if not predictions:
        return 0.0
    total = sum(
        ndcg_at_k(pred, set(gt), k)
        for pred, gt in zip(predictions, ground_truth)
    )
    return total / len(predictions)


def mean_reciprocal_rank(
    predictions: list[list[str]],
    ground_truth: list[list[str]],
) -> float:
    """Mean Reciprocal Rank across all query/ground-truth pairs."""
    if not predictions:
        return 0.0
    total = sum(
        reciprocal_rank(pred, set(gt))
        for pred, gt in zip(predictions, ground_truth)
    )
    return total / len(predictions)


# ===========================================================================
# Classification / ranking
# ===========================================================================


def precision_at_threshold(
    scores: list[float],
    labels: list[int],
    threshold: float = 0.5,
) -> float:
    """Fraction of predictions above *threshold* that have label 1.

    Returns 0.0 when no prediction is above *threshold*.
    """
    asserted = [(s, l) for s, l in zip(scores, labels) if s >= threshold]
    if not asserted:
        return 0.0
    correct = sum(1 for _, l in asserted if l == 1)
    return correct / len(asserted)


def average_precision_score(
    scores: list[float],
    labels: list[int],
) -> float:
    """Area under the precision-recall curve (AP score).

    Scores are sorted descending; precision and recall are computed at each
    threshold.  Returns 0.0 on empty or all-negative inputs.

    This is the standard interpolation-free AP used in information retrieval.
    """
    if not scores or sum(labels) == 0:
        return 0.0
    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    num_positive = sum(labels)
    tp = 0
    fp = 0
    ap = 0.0
    for score, label in paired:
        if label == 1:
            tp += 1
            precision = tp / (tp + fp)
            ap += precision
        else:
            fp += 1
    return ap / num_positive


# ===========================================================================
# Calibration
# ===========================================================================


def expected_calibration_error(
    confidences: list[float],
    labels: list[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Bins predictions by confidence into *n_bins* equal-width intervals.
    ECE is the weighted average |accuracy − confidence| per bin.

    Parameters
    ----------
    confidences:
        Predicted confidence values in [0, 1].
    labels:
        Binary correctness labels (0.0 or 1.0).
    n_bins:
        Number of confidence bins (default 10).

    Returns
    -------
    float:
        ECE in [0, 1].  Lower is better.
    """
    if not confidences:
        return 0.0

    n = len(confidences)
    bin_size = 1.0 / n_bins
    bin_counts: list[int] = [0] * n_bins
    bin_correct: list[float] = [0.0] * n_bins
    bin_conf_sum: list[float] = [0.0] * n_bins

    for conf, label in zip(confidences, labels):
        idx = min(int(conf / bin_size), n_bins - 1)
        bin_counts[idx] += 1
        bin_correct[idx] += label
        bin_conf_sum[idx] += conf

    ece = 0.0
    for idx in range(n_bins):
        count = bin_counts[idx]
        if count == 0:
            continue
        avg_acc = bin_correct[idx] / count
        avg_conf = bin_conf_sum[idx] / count
        ece += (count / n) * abs(avg_acc - avg_conf)

    return ece


# ===========================================================================
# Regression
# ===========================================================================


def mean_absolute_error(
    predictions: list[float],
    targets: list[float],
) -> float:
    """Mean absolute error between *predictions* and *targets*.

    Returns 0.0 for empty inputs.
    """
    if not predictions:
        return 0.0
    return sum(abs(p - t) for p, t in zip(predictions, targets)) / len(predictions)


def pearson_correlation(a: list[float], b: list[float]) -> float:
    """Pearson correlation coefficient between *a* and *b*.

    Returns 0.0 when the variance of either sequence is zero or both are empty.
    """
    n = len(a)
    if n == 0:
        return 0.0
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    denom = math.sqrt(var_a * var_b)
    if denom == 0.0:
        return 0.0
    return cov / denom
