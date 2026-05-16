"""
RetrievalRelevanceEvaluator — Phase 14.

Measures how relevant the results returned by the hybrid retrieval engine are,
using standard IR metrics (Precision@K, Recall@K, NDCG@K, MRR).

Input contract
--------------
predictions  : list[list[str]]
    One ranked list of result IDs per query (first item = highest ranked).
ground_truth : list[list[str]]
    One list of relevant result IDs per query.

The two lists must have the same length.

Score
-----
Primary score is mean NDCG@K (default K=10), which rewards correct ranking
over simple presence.  Additional metrics are reported in ``details``.
"""

from __future__ import annotations

from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult
from .metrics import (
    ndcg_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

_DEFAULT_K = 10


class RetrievalRelevanceEvaluator:
    """Evaluate retrieval quality using NDCG, Precision, Recall, and MRR.

    Parameters
    ----------
    k:
        Rank cutoff for Precision, Recall, and NDCG (default 10).
    """

    metric: EvaluationMetric = EvaluationMetric.RETRIEVAL_RELEVANCE

    def __init__(self, k: int = _DEFAULT_K) -> None:
        if k <= 0:
            raise EvaluationError(f"k must be positive, got {k}")
        self.k = k

    def evaluate(
        self,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Score *predictions* against *ground_truth*.

        Parameters
        ----------
        predictions:
            ``list[list[str]]`` — ranked result IDs per query.
        ground_truth:
            ``list[list[str]]`` — relevant result IDs per query.

        Raises
        ------
        EvaluationError:
            If lists have different lengths or contain unexpected types.
        """
        if len(predictions) != len(ground_truth):
            raise EvaluationError(
                f"predictions and ground_truth must have the same length "
                f"({len(predictions)} vs {len(ground_truth)})"
            )
        if not predictions:
            return EvaluationResult(
                metric=self.metric,
                score=0.0,
                details={"ndcg": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0},
                predictions=predictions,
                ground_truth=ground_truth,
            )

        preds: list[list[str]] = predictions
        gt: list[list[str]] = ground_truth
        k = self.k

        # Per-query metrics
        ndcg_scores = []
        precision_scores = []
        recall_scores = []
        rr_scores = []
        for pred, rel in zip(preds, gt):
            rel_set = set(rel)
            ndcg_scores.append(ndcg_at_k(pred, rel_set, k))
            precision_scores.append(precision_at_k(pred, rel_set, k))
            recall_scores.append(recall_at_k(pred, rel_set, k))
            rr_scores.append(reciprocal_rank(pred, rel_set))

        mean_ndcg = sum(ndcg_scores) / len(ndcg_scores)
        mean_precision = sum(precision_scores) / len(precision_scores)
        mean_recall = sum(recall_scores) / len(recall_scores)
        mrr = sum(rr_scores) / len(rr_scores)

        return EvaluationResult(
            metric=self.metric,
            score=mean_ndcg,
            details={
                "ndcg_at_k": mean_ndcg,
                "precision_at_k": mean_precision,
                "recall_at_k": mean_recall,
                "mrr": mrr,
                "k": k,
                "n_queries": len(preds),
            },
            predictions=predictions,
            ground_truth=ground_truth,
        )

    def report(self, results: list[EvaluationResult]) -> dict[str, Any]:
        """Aggregate multiple :class:`EvaluationResult` objects into a summary."""
        if not results:
            return {"metric": self.metric.value, "n_results": 0, "mean_score": 0.0}
        scores = [r.score for r in results]
        return {
            "metric": self.metric.value,
            "n_results": len(results),
            "mean_score": sum(scores) / len(scores),
            "min_score": min(scores),
            "max_score": max(scores),
        }
