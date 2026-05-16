"""
Evaluation module — benchmark framework for retrieval, analogy, and reasoning quality.

Public interface:
    EvaluationMetric — enumeration of supported metrics
    EvaluationResult — a scored evaluation outcome with detail breakdown
    Evaluator        — protocol for all evaluator implementations
    EvaluationError  — raised on evaluation failures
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


__all__ = ["EvaluationMetric", "EvaluationResult", "Evaluator", "EvaluationError"]
