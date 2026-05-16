"""
StructuralMatchQualityEvaluator — Phase 14.

Measures how accurately the structural pattern engine and analogical reasoning
engine score structural similarities compared to human-labelled ground truth.

Input contract
--------------
predictions  : list[float]
    Predicted structural similarity scores in [0, 1].
ground_truth : list[float]
    True structural similarity scores in [0, 1] (human-labelled).

The two lists must have the same length.

Score
-----
Primary score is ``1 − MAE`` (Mean Absolute Error), so higher is better.
Perfect predictions give score 1.0.

Additional metrics in ``details``:

* mae              — Mean Absolute Error (lower is better)
* pearson_r        — Pearson correlation coefficient (higher is better)
* mean_predicted   — mean of predicted scores
* mean_true        — mean of true scores
* n_samples        — number of evaluated pairs
"""

from __future__ import annotations

from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult
from .metrics import mean_absolute_error, pearson_correlation


class StructuralMatchQualityEvaluator:
    """Evaluate structural similarity prediction quality using MAE and correlation."""

    metric: EvaluationMetric = EvaluationMetric.STRUCTURAL_MATCH_QUALITY

    def evaluate(
        self,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Score *predictions* against *ground_truth*.

        Parameters
        ----------
        predictions:
            ``list[float]`` — predicted structural similarity scores in [0, 1].
        ground_truth:
            ``list[float]`` — true structural similarity scores in [0, 1].

        Raises
        ------
        EvaluationError:
            If lists have different lengths.
        """
        if len(predictions) != len(ground_truth):
            raise EvaluationError(
                f"predictions and ground_truth must have the same length "
                f"({len(predictions)} vs {len(ground_truth)})"
            )
        if not predictions:
            return EvaluationResult(
                metric=self.metric,
                score=1.0,
                details={
                    "mae": 0.0,
                    "pearson_r": 0.0,
                    "mean_predicted": 0.0,
                    "mean_true": 0.0,
                    "n_samples": 0,
                },
                predictions=predictions,
                ground_truth=ground_truth,
            )

        preds: list[float] = [float(p) for p in predictions]
        gt: list[float] = [float(g) for g in ground_truth]

        mae = mean_absolute_error(preds, gt)
        r = pearson_correlation(preds, gt)
        mean_pred = sum(preds) / len(preds)
        mean_true = sum(gt) / len(gt)

        return EvaluationResult(
            metric=self.metric,
            score=max(0.0, 1.0 - mae),
            details={
                "mae": mae,
                "pearson_r": r,
                "mean_predicted": mean_pred,
                "mean_true": mean_true,
                "n_samples": len(preds),
            },
            predictions=predictions,
            ground_truth=ground_truth,
        )

    def report(self, results: list[EvaluationResult]) -> dict[str, Any]:
        """Aggregate multiple :class:`EvaluationResult` objects into a summary."""
        if not results:
            return {"metric": self.metric.value, "n_results": 0, "mean_score": 0.0}
        scores = [r.score for r in results]
        mae_values = [r.details.get("mae", 0.0) for r in results]
        r_values = [r.details.get("pearson_r", 0.0) for r in results]
        return {
            "metric": self.metric.value,
            "n_results": len(results),
            "mean_score": sum(scores) / len(scores),
            "mean_mae": sum(mae_values) / len(mae_values),
            "mean_pearson_r": sum(r_values) / len(r_values),
            "min_score": min(scores),
            "max_score": max(scores),
        }
