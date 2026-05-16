"""
ConfidenceCalibrationEvaluator — Phase 14.

Measures how well the system's confidence scores reflect actual accuracy.
A perfectly calibrated model outputs confidence 0.7 when it is correct 70%
of the time among all predictions in the 0.65–0.75 bin.

Input contract
--------------
predictions  : list[float]
    Predicted confidence values in [0, 1].
ground_truth : list[float]
    Binary correctness labels: 1.0 = prediction correct, 0.0 = incorrect.

The two lists must have the same length.

Score
-----
Primary score is ``1 - ECE`` (Expected Calibration Error), so higher is
better.  ECE is a weighted average of |accuracy − confidence| per bin.

Additional metrics in ``details``:

* ece              — Expected Calibration Error (lower is better)
* mean_confidence  — average predicted confidence
* mean_accuracy    — fraction of correct predictions
* calibration_gap  — |mean_confidence − mean_accuracy|
* n_bins           — number of calibration bins used
"""

from __future__ import annotations

from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult
from .metrics import expected_calibration_error


class ConfidenceCalibrationEvaluator:
    """Evaluate confidence calibration using Expected Calibration Error.

    Parameters
    ----------
    n_bins:
        Number of equal-width calibration bins (default 10).
    """

    metric: EvaluationMetric = EvaluationMetric.CONFIDENCE_CALIBRATION

    def __init__(self, n_bins: int = 10) -> None:
        if n_bins <= 0:
            raise EvaluationError(f"n_bins must be positive, got {n_bins}")
        self.n_bins = n_bins

    def evaluate(
        self,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Score *predictions* against *ground_truth*.

        Parameters
        ----------
        predictions:
            ``list[float]`` — confidence scores in [0, 1].
        ground_truth:
            ``list[float]`` — binary correctness labels (0.0 or 1.0).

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
                    "ece": 0.0,
                    "mean_confidence": 0.0,
                    "mean_accuracy": 0.0,
                    "calibration_gap": 0.0,
                    "n_bins": self.n_bins,
                },
                predictions=predictions,
                ground_truth=ground_truth,
            )

        confs: list[float] = [float(p) for p in predictions]
        labels: list[float] = [float(g) for g in ground_truth]

        ece = expected_calibration_error(confs, labels, n_bins=self.n_bins)
        mean_conf = sum(confs) / len(confs)
        mean_acc = sum(labels) / len(labels)

        return EvaluationResult(
            metric=self.metric,
            score=max(0.0, 1.0 - ece),
            details={
                "ece": ece,
                "mean_confidence": mean_conf,
                "mean_accuracy": mean_acc,
                "calibration_gap": abs(mean_conf - mean_acc),
                "n_bins": self.n_bins,
                "n_samples": len(confs),
            },
            predictions=predictions,
            ground_truth=ground_truth,
        )

    def report(self, results: list[EvaluationResult]) -> dict[str, Any]:
        """Aggregate multiple :class:`EvaluationResult` objects into a summary."""
        if not results:
            return {"metric": self.metric.value, "n_results": 0, "mean_score": 0.0}
        scores = [r.score for r in results]
        ece_values = [r.details.get("ece", 0.0) for r in results]
        return {
            "metric": self.metric.value,
            "n_results": len(results),
            "mean_score": sum(scores) / len(scores),
            "mean_ece": sum(ece_values) / len(ece_values),
            "min_score": min(scores),
            "max_score": max(scores),
        }
