"""
BenchmarkRunner — Phase 14.

Orchestrates multiple :class:`~evaluation.Evaluator` implementations and
aggregates their results into a :class:`BenchmarkReport`.

Usage
-----
::

    from evaluation import (
        EvaluationMetric,
        RetrievalRelevanceEvaluator,
        AnalogyQualityEvaluator,
        BenchmarkRunner,
    )

    runner = BenchmarkRunner([
        RetrievalRelevanceEvaluator(k=10),
        AnalogyQualityEvaluator(threshold=0.5),
    ])

    report = runner.run([
        (EvaluationMetric.RETRIEVAL_RELEVANCE, predictions_r, gt_r),
        (EvaluationMetric.ANALOGY_QUALITY,     predictions_a, gt_a),
    ])

    print(report.overall_score)
    print(report.summary)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import EvaluationError, EvaluationMetric, EvaluationResult
from .analogy_eval import AnalogyQualityEvaluator
from .calibration_eval import ConfidenceCalibrationEvaluator
from .hallucination_eval import HallucinationRateEvaluator
from .retrieval_eval import RetrievalRelevanceEvaluator
from .structural_eval import StructuralMatchQualityEvaluator

_EVALUATOR_MAP: dict[EvaluationMetric, type] = {
    EvaluationMetric.RETRIEVAL_RELEVANCE: RetrievalRelevanceEvaluator,
    EvaluationMetric.ANALOGY_QUALITY: AnalogyQualityEvaluator,
    EvaluationMetric.CONFIDENCE_CALIBRATION: ConfidenceCalibrationEvaluator,
    EvaluationMetric.HALLUCINATION_RATE: HallucinationRateEvaluator,
    EvaluationMetric.STRUCTURAL_MATCH_QUALITY: StructuralMatchQualityEvaluator,
}


@dataclass
class BenchmarkReport:
    """Aggregated benchmark results across all evaluators.

    Attributes
    ----------
    results:
        Individual :class:`~evaluation.EvaluationResult` per evaluator run.
    summary:
        Mapping of metric name → primary score for quick comparison.
    overall_score:
        Unweighted mean of all primary scores.
    """

    results: list[EvaluationResult] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0


class BenchmarkRunner:
    """Run multiple evaluators and produce a :class:`BenchmarkReport`.

    The runner holds one evaluator instance per metric.  Pass custom evaluator
    instances (e.g. with non-default K or thresholds) at construction time; the
    runner will fall back to default instances for any metric not supplied.

    Parameters
    ----------
    evaluators:
        Optional list of pre-configured evaluator instances.  At most one
        evaluator per metric is allowed.  If a metric is missing, the runner
        uses the default constructor.
    """

    def __init__(self, evaluators: list[Any] | None = None) -> None:
        self._evaluators: dict[EvaluationMetric, Any] = {}
        for ev in evaluators or []:
            metric = getattr(ev, "metric", None)
            if metric is None:
                raise EvaluationError(
                    f"Evaluator {ev!r} has no 'metric' attribute"
                )
            if metric in self._evaluators:
                raise EvaluationError(
                    f"Duplicate evaluator for metric '{metric.value}'"
                )
            self._evaluators[metric] = ev

    def _get_evaluator(self, metric: EvaluationMetric) -> Any:
        if metric in self._evaluators:
            return self._evaluators[metric]
        cls = _EVALUATOR_MAP.get(metric)
        if cls is None:
            raise EvaluationError(f"No evaluator registered for metric '{metric.value}'")
        ev = cls()
        self._evaluators[metric] = ev
        return ev

    def run_one(
        self,
        metric: EvaluationMetric,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Run a single evaluator for *metric* and return its result.

        Parameters
        ----------
        metric:
            Which metric to evaluate.
        predictions:
            Predictions compatible with the chosen evaluator.
        ground_truth:
            Ground truth compatible with the chosen evaluator.
        """
        evaluator = self._get_evaluator(metric)
        return evaluator.evaluate(predictions, ground_truth)

    def run(
        self,
        runs: list[tuple[EvaluationMetric, list[Any], list[Any]]],
    ) -> BenchmarkReport:
        """Execute multiple evaluation runs and aggregate into a :class:`BenchmarkReport`.

        Parameters
        ----------
        runs:
            Each element is a ``(metric, predictions, ground_truth)`` triple.

        Returns
        -------
        BenchmarkReport:
            Combined report with per-metric scores and an overall score.
        """
        results: list[EvaluationResult] = []
        for metric, predictions, ground_truth in runs:
            result = self.run_one(metric, predictions, ground_truth)
            results.append(result)

        summary = {r.metric.value: r.score for r in results}
        overall = sum(r.score for r in results) / len(results) if results else 0.0

        return BenchmarkReport(
            results=results,
            summary=summary,
            overall_score=overall,
        )

    def full_report(self, report: BenchmarkReport) -> dict[str, Any]:
        """Produce a verbose aggregated report from a :class:`BenchmarkReport`.

        Returns a dict with a top-level ``metrics`` key containing each
        evaluator's own :meth:`report` output, plus the overall score.
        """
        metrics_section: dict[str, Any] = {}
        for result in report.results:
            evaluator = self._get_evaluator(result.metric)
            metrics_section[result.metric.value] = evaluator.report([result])
        return {
            "overall_score": report.overall_score,
            "summary": report.summary,
            "metrics": metrics_section,
        }
