"""
Evaluation package — Phase 14: Benchmark Framework.

Measures:
    * retrieval relevance      (Precision@K, Recall@K, NDCG@K, MRR)
    * analogy quality          (Average Precision, threshold precision)
    * confidence calibration   (Expected Calibration Error)
    * hallucination rate       (fraction of asserted ungrounded claims)
    * structural matching quality (MAE, Pearson correlation)

Public surface
--------------
Core types:
    EvaluationMetric    — enumeration of the five supported metrics
    EvaluationResult    — scored outcome with detail breakdown
    EvaluationError     — raised on evaluation failures
    Evaluator           — protocol for all evaluator implementations

Evaluators:
    RetrievalRelevanceEvaluator    — NDCG / Precision / Recall / MRR
    AnalogyQualityEvaluator        — Average Precision score
    ConfidenceCalibrationEvaluator — 1 - ECE
    HallucinationRateEvaluator     — 1 - hallucination_rate
    StructuralMatchQualityEvaluator — 1 - MAE

Metrics (pure functions):
    precision_at_k, recall_at_k, ndcg_at_k, reciprocal_rank
    average_ndcg, mean_reciprocal_rank
    precision_at_threshold, average_precision_score
    expected_calibration_error
    mean_absolute_error, pearson_correlation

Benchmark runner:
    BenchmarkReport     — aggregated result across all evaluators
    BenchmarkRunner     — orchestrator that runs any combination of evaluators
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class EvaluationMetric(str, Enum):
    RETRIEVAL_RELEVANCE = "retrieval_relevance"
    ANALOGY_QUALITY = "analogy_quality"
    CONFIDENCE_CALIBRATION = "confidence_calibration"
    HALLUCINATION_RATE = "hallucination_rate"
    STRUCTURAL_MATCH_QUALITY = "structural_match_quality"


@dataclass
class EvaluationResult:
    """The outcome of a single evaluation pass."""

    metric: EvaluationMetric
    score: float                            # primary scalar score [0, 1]
    details: dict[str, Any] = field(default_factory=dict)
    predictions: list[Any] = field(default_factory=list)
    ground_truth: list[Any] = field(default_factory=list)


class EvaluationError(Exception):
    """Raised when an evaluation operation fails."""


@runtime_checkable
class Evaluator(Protocol):
    """Protocol for benchmark evaluator implementations."""

    metric: EvaluationMetric

    def evaluate(
        self,
        predictions: list[Any],
        ground_truth: list[Any],
    ) -> EvaluationResult:
        """Score *predictions* against *ground_truth* and return an :class:`EvaluationResult`."""
        ...

    def report(self, results: list[EvaluationResult]) -> dict[str, Any]:
        """Aggregate multiple evaluation results into a summary report."""
        ...


# Deferred imports — resolve after all sub-modules are loaded to avoid circularity
from .analogy_eval import AnalogyQualityEvaluator  # noqa: E402
from .benchmark import BenchmarkReport, BenchmarkRunner  # noqa: E402
from .calibration_eval import ConfidenceCalibrationEvaluator  # noqa: E402
from .hallucination_eval import HallucinationRateEvaluator  # noqa: E402
from .metrics import (  # noqa: E402
    average_ndcg,
    average_precision_score,
    expected_calibration_error,
    mean_absolute_error,
    mean_reciprocal_rank,
    ndcg_at_k,
    pearson_correlation,
    precision_at_k,
    precision_at_threshold,
    recall_at_k,
    reciprocal_rank,
)
from .retrieval_eval import RetrievalRelevanceEvaluator  # noqa: E402
from .structural_eval import StructuralMatchQualityEvaluator  # noqa: E402

__all__ = [
    # core types
    "EvaluationMetric",
    "EvaluationResult",
    "EvaluationError",
    "Evaluator",
    # evaluators
    "RetrievalRelevanceEvaluator",
    "AnalogyQualityEvaluator",
    "ConfidenceCalibrationEvaluator",
    "HallucinationRateEvaluator",
    "StructuralMatchQualityEvaluator",
    # metric functions
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "reciprocal_rank",
    "average_ndcg",
    "mean_reciprocal_rank",
    "precision_at_threshold",
    "average_precision_score",
    "expected_calibration_error",
    "mean_absolute_error",
    "pearson_correlation",
    # benchmark runner
    "BenchmarkReport",
    "BenchmarkRunner",
]
