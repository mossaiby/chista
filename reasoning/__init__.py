"""
Reasoning module — uncertainty-aware probabilistic reasoning layer.

Public interface:
    Evidence        — a single evidential unit with source and confidence
    Hypothesis      — a claim supported/contradicted by evidence
    ReasoningEngine — protocol for confidence propagation and conflict resolution
    ReasoningError  — raised on reasoning failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Evidence:
    """A single piece of evidence for or against a claim."""

    evidence_id: str
    source_id: str          # document / chunk / node that provides this evidence
    claim: str
    confidence: float       # posterior confidence in the claim [0, 1]
    source_reliability: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hypothesis:
    """A statement with supporting and contradicting evidence."""

    hypothesis_id: str
    statement: str
    evidence_for: list[Evidence] = field(default_factory=list)
    evidence_against: list[Evidence] = field(default_factory=list)
    confidence: float = 0.5
    status: str = "open"    # "open" | "supported" | "refuted" | "contested"


class ReasoningError(Exception):
    """Raised when a reasoning operation fails."""


@runtime_checkable
class ReasoningEngine(Protocol):
    """Protocol for uncertainty-aware reasoning implementations."""

    def propagate_confidence(self, evidence: list[Evidence]) -> float:
        """Aggregate confidence across *evidence*, returning a scalar in [0, 1]."""
        ...

    def resolve_conflicts(
        self, hypotheses: list[Hypothesis]
    ) -> Hypothesis:
        """Select or synthesize the best-supported hypothesis from competing ones."""
        ...

    def aggregate_evidence(
        self, evidence: list[Evidence], weights: list[float] | None = None
    ) -> Evidence:
        """Combine multiple evidence items into a single aggregated evidence object."""
        ...

    def track_contradiction(
        self, h1: Hypothesis, h2: Hypothesis
    ) -> dict[str, Any]:
        """Return a contradiction record describing how *h1* and *h2* conflict."""
        ...


__all__ = ["Evidence", "Hypothesis", "ReasoningEngine", "ReasoningError"]
