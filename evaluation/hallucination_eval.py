"""
HallucinationRateEvaluator — Phase 14.

Measures the rate at which the system produces high-confidence claims that
are not grounded in the source evidence.

Definition: A prediction is a "hallucination" when it is *asserted*
(confidence ≥ threshold) but its ground-truth label marks it as
*ungrounded* (label = 0).

Input contract
--------------
predictions  : list[float]
    Confidence scores in [0, 1] for each claim produced by the system.
ground_truth : list[int]
    Binary grounding labels: 1 = grounded in evidence, 0 = hallucinated.

The two lists must have the same length.

Score
-----
Primary score is ``1 − hallucination_rate``, so higher is better.

hallucination_rate = hallucinations / max(total_asserted, 1)
    where hallucinations = # predictions with score ≥ threshold AND label = 0
          total_asserted  = # predictions with score ≥ threshold

Additional metrics in ``details``:

* hallucination_rate    — raw rate (lower is better)
* total_asserted        — # claims asserted above the threshold
* n_hallucinations      — # asserted claims that are ungrounded
* n_grounded            — # asserted claims that are grounded
* coverage              — fraction of all claims that are asserted
* threshold             — score threshold used
"""

from __future__ import annotations

from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult


class HallucinationRateEvaluator:
    """Evaluate hallucination rate: fraction of asserted claims that are ungrounded.

    Parameters
    ----------
    threshold:
        Confidence score above which a claim is considered "asserted"
        (default 0.5).
    """

    metric: EvaluationMetric = EvaluationMetric.HALLUCINATION_RATE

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
            ``list[float]`` — confidence scores in [0, 1].
        ground_truth:
            ``list[int]`` — binary grounding labels (1 = grounded, 0 = hallucinated).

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
                    "hallucination_rate": 0.0,
                    "total_asserted": 0,
                    "n_hallucinations": 0,
                    "n_grounded": 0,
                    "coverage": 0.0,
                    "threshold": self.threshold,
                },
                predictions=predictions,
                ground_truth=ground_truth,
            )

        confs: list[float] = [float(p) for p in predictions]
        labels: list[int] = [int(g) for g in ground_truth]

        n_total = len(confs)
        asserted_pairs = [(c, l) for c, l in zip(confs, labels) if c >= self.threshold]
        total_asserted = len(asserted_pairs)
        n_hallucinations = sum(1 for _, l in asserted_pairs if l == 0)
        n_grounded = total_asserted - n_hallucinations

        hallucination_rate = n_hallucinations / total_asserted if total_asserted > 0 else 0.0
        coverage = total_asserted / n_total

        return EvaluationResult(
            metric=self.metric,
            score=max(0.0, 1.0 - hallucination_rate),
            details={
                "hallucination_rate": hallucination_rate,
                "total_asserted": total_asserted,
                "n_hallucinations": n_hallucinations,
                "n_grounded": n_grounded,
                "coverage": coverage,
                "threshold": self.threshold,
                "n_total": n_total,
            },
            predictions=predictions,
            ground_truth=ground_truth,
        )

    def report(self, results: list[EvaluationResult]) -> dict[str, Any]:
        """Aggregate multiple :class:`EvaluationResult` objects into a summary."""
        if not results:
            return {"metric": self.metric.value, "n_results": 0, "mean_score": 0.0}
        scores = [r.score for r in results]
        rates = [r.details.get("hallucination_rate", 0.0) for r in results]
        return {
            "metric": self.metric.value,
            "n_results": len(results),
            "mean_score": sum(scores) / len(scores),
            "mean_hallucination_rate": sum(rates) / len(rates),
            "min_score": min(scores),
            "max_score": max(scores),
        }
