"""
Autonomous hypothesis generation extension.

Provides:
  GeneratedHypothesis   — data model for a generated hypothesis
  HypothesisGenerationError — domain error
  HypothesisGenerator   — Protocol (structural subtype)
  RuleBasedHypothesisGenerator — concrete stub implementation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class GeneratedHypothesis:
    """A candidate hypothesis produced by the generator."""

    hypothesis_id: str
    statement: str
    confidence: float  # [0, 1]
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    domain: str = ""
    generated_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class HypothesisGenerationError(Exception):
    """Raised when hypothesis generation fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class HypothesisGenerator(Protocol):
    """Generates and ranks candidate hypotheses from context evidence."""

    def generate(
        self,
        context: list[str],
        max_hypotheses: int = 5,
    ) -> list[GeneratedHypothesis]:
        """
        Generate candidate hypotheses from context strings.

        Args:
            context: Evidence strings or document chunks.
            max_hypotheses: Maximum number of hypotheses to produce.

        Returns:
            List of generated hypotheses ordered by confidence descending.

        Raises:
            HypothesisGenerationError: If generation fails.
        """
        ...

    def rank(
        self,
        hypotheses: list[GeneratedHypothesis],
    ) -> list[GeneratedHypothesis]:
        """
        Re-rank an existing list of hypotheses by confidence.

        Returns:
            New list sorted by confidence descending.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------


class RuleBasedHypothesisGenerator:
    """
    Stub hypothesis generator.

    Produces template-based hypotheses from context strings.
    Intended as a baseline or placeholder for a model-backed generator.
    """

    metric = "hypothesis_generation"

    def __init__(self, confidence_decay: float = 0.1) -> None:
        if not 0.0 <= confidence_decay <= 1.0:
            raise HypothesisGenerationError(
                f"confidence_decay must be in [0, 1], got {confidence_decay}"
            )
        self._decay = confidence_decay

    def generate(
        self,
        context: list[str],
        max_hypotheses: int = 5,
    ) -> list[GeneratedHypothesis]:
        """
        Generate simple template hypotheses from context snippets.

        Each unique context string produces one hypothesis.  Confidence
        decreases with each additional hypothesis by `confidence_decay`.
        """
        if max_hypotheses <= 0:
            raise HypothesisGenerationError(
                f"max_hypotheses must be > 0, got {max_hypotheses}"
            )
        hypotheses: list[GeneratedHypothesis] = []
        base_confidence = 1.0
        seen: set[str] = set()
        for idx, snippet in enumerate(context):
            if idx >= max_hypotheses:
                break
            key = snippet.strip()
            if key in seen:
                continue
            seen.add(key)
            confidence = max(0.0, base_confidence - idx * self._decay)
            hyp = GeneratedHypothesis(
                hypothesis_id=f"hyp-{idx:04d}",
                statement=f"It is hypothesized that: {key}",
                confidence=round(confidence, 6),
                supporting_evidence=[key],
                generated_at=datetime.utcnow(),
            )
            hypotheses.append(hyp)
        return hypotheses

    def rank(
        self,
        hypotheses: list[GeneratedHypothesis],
    ) -> list[GeneratedHypothesis]:
        """Return hypotheses sorted by confidence descending."""
        return sorted(hypotheses, key=lambda h: h.confidence, reverse=True)
