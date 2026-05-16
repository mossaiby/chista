"""
AnalogyQualityEvaluator — Phase 14.

Measures the quality of structural analogies produced by the analogical
reasoning engine.

Input contract
--------------
predictions  : list[float]
    Structural similarity scores in [0, 1] for each predicted analogy.
ground_truth : list[int]
    Binary correctness labels: 1 = valid/useful analogy, 0 = invalid.

The two lists must have the same length.

Score
-----
Primary score is the Average Precision (AP), which measures how well the
similarity scores rank correct analogies above incorrect ones.  Additional
metrics reported in ``details``:

* precision_at_threshold  — precision at the 0.5 similarity threshold
* mean_similarity_correct — mean score of correctly-labelled analogies
* mean_similarity_incorrect — mean score of incorrectly-labelled analogies
* n_correct                — total number of correct ground-truth analogies
"""

from __future__ import annotations

from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult
from .metrics import average_precision_score, precision_at_threshold


class AnalogyQualityEvaluator:
    """Evaluate analogy quality using Average Precision and threshold metrics.

    Parameters
    ----------
    threshold:
        Similarity score above which an analogy is considered asserted
        (default 0.5).
    """

    metric: EvaluationMetric = EvaluationMetric.ANALOGY_QUALITY

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise EvaluationError(f"threshold must be in [0, 1], got {threshold}")
        self.threshold = threshold

    def evaluate(
        self,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Score *predictions* against *ground_truth*.

        Parameters
        ----------
        predictions:
            ``list[float]`` — similarity scores in [0, 1].
        ground_truth:
            ``list[int]`` — binary labels (1=correct, 0=incorrect).

        Raises
        ------
        EvaluationError:
            If lists have different lengths or are empty.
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
                details={
                    "average_precision": 0.0,
                    "precision_at_threshold": 0.0,
                    "mean_similarity_correct": 0.0,
                    "mean_similarity_incorrect": 0.0,
                    "n_correct": 0,
                },
                predictions=predictions,
                ground_truth=ground_truth,
            )

        scores: list[float] = [float(p) for p in predictions]
        labels: list[int] = [int(g) for g in ground_truth]

        ap = average_precision_score(scores, labels)
        p_thresh = precision_at_threshold(scores, labels, self.threshold)

        correct_sims = [s for s, l in zip(scores, labels) if l == 1]
        incorrect_sims = [s for s, l in zip(scores, labels) if l == 0]
        mean_correct = sum(correct_sims) / len(correct_sims) if correct_sims else 0.0
        mean_incorrect = sum(incorrect_sims) / len(incorrect_sims) if incorrect_sims else 0.0

        return EvaluationResult(
            metric=self.metric,
            score=ap,
            details={
                "average_precision": ap,
                "precision_at_threshold": p_thresh,
                "mean_similarity_correct": mean_correct,
                "mean_similarity_incorrect": mean_incorrect,
                "n_correct": len(correct_sims),
                "n_total": len(scores),
                "threshold": self.threshold,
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
