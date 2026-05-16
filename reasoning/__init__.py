"""
Reasoning package — Phase 8 (Probabilistic Reasoning Layer) +
                    Phase 11 (Analogical Reasoning Engine).

Public surface
--------------
Data models:
    Evidence                — single evidential unit (source, confidence, polarity)
    Claim                   — uncertain claim extracted from evidence
    Hypothesis              — statement supported and/or refuted by evidence
    Contradiction           — tracked conflict between two hypotheses
    ProbabilisticAnalogy    — cross-domain analogy with uncertainty
    ReasoningError          — raised on reasoning failures
    ReasoningEngine         — structural protocol for reasoning implementations

Confidence propagation:
    effective_confidence    — reliability-adjusted confidence for one evidence item
    weight_by_reliability   — reliability-weighted average confidence
    combine_independent     — noisy-OR combination for independent evidence
    decay_with_distance     — multiplicative confidence decay over inference hops
    propagate_confidence    — full for/against → net confidence pipeline

Evidence aggregation:
    aggregate_evidence      — weighted combination of evidence into a single item
    bayesian_update         — single-step Bayesian posterior update
    dempster_combine        — Dempster-Shafer combination for {T, F, Θ} frame
    murphy_average          — Murphy's averaging rule for multiple mass functions

Contradiction tracking:
    detect_contradiction    — compare two hypotheses for conflict
    track_contradictions    — find all pairwise contradictions in a list
    resolve_contradiction   — select best-supported hypothesis from a contradiction

Hypothesis management:
    update_hypothesis       — incorporate new evidence and recompute confidence
    rank_hypotheses         — sort hypotheses by descending confidence
    select_best_hypothesis  — return the highest-confidence hypothesis
    merge_hypotheses        — create one hypothesis from two compatible ones
    make_probabilistic_analogy — build a ProbabilisticAnalogy from evidence

Analogical reasoning (Phase 11):
    AnalogicalMatch         — one structurally similar process with full explanation
    AnalogicalExplanation   — complete response to an analogical reasoning query
    AnalogicalReasoningEngine — engine: parse text → find analogies → explain
    AnalogicalEngine        — structural protocol for analogical engines
    parse_description       — heuristic NL→ProcessNode parser
    find_matches            — find top-k structural analogues for a ProcessNode
    explain_match           — generate a rich AnalogicalMatch for one mapping
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .aggregation import (
    aggregate_evidence,
    bayesian_update,
    dempster_combine,
    murphy_average,
)
from .analogy_engine import (
    AnalogicalReasoningEngine,
    explain_match,
    find_matches,
)
from .analogy_models import AnalogicalExplanation, AnalogicalMatch
from .confidence import (
    combine_independent,
    decay_with_distance,
    effective_confidence,
    propagate_confidence,
    weight_by_reliability,
)
from .contradiction import (
    detect_contradiction,
    resolve_contradiction,
    track_contradictions,
)
from .description_parser import parse_description
from .hypotheses import (
    make_probabilistic_analogy,
    merge_hypotheses,
    rank_hypotheses,
    select_best_hypothesis,
    update_hypothesis,
)
from .models import (
    Claim,
    Contradiction,
    Evidence,
    Hypothesis,
    ProbabilisticAnalogy,
)


class ReasoningError(Exception):
    """Raised when a reasoning operation fails."""


@runtime_checkable
class ReasoningEngine(Protocol):
    """Protocol for uncertainty-aware reasoning implementations."""

    def propagate_confidence(self, evidence: list[Evidence]) -> float:
        """Aggregate confidence across *evidence*, returning a scalar in [0, 1]."""
        ...

    def resolve_conflicts(self, hypotheses: list[Hypothesis]) -> Hypothesis:
        """Select or synthesize the best-supported hypothesis from competing ones."""
        ...

    def aggregate_evidence(
        self,
        evidence: list[Evidence],
        weights: list[float] | None = None,
    ) -> Evidence:
        """Combine multiple evidence items into a single aggregated evidence object."""
        ...

    def track_contradiction(
        self, h1: Hypothesis, h2: Hypothesis
    ) -> dict[str, Any]:
        """Return a contradiction record describing how *h1* and *h2* conflict."""
        ...


@runtime_checkable
class AnalogicalEngine(Protocol):
    """Protocol for analogical reasoning engine implementations."""

    def parse(self, text: str, process_id: str | None = None) -> Any:
        """Parse a natural-language description into a ProcessNode."""
        ...

    def find_matches(
        self,
        source: Any,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[Any]:
        """Find structurally similar processes for the given source."""
        ...

    def explain(self, mapping: Any, source: Any) -> AnalogicalMatch:
        """Generate a rich explanation for one analogy mapping."""
        ...

    def reason(
        self,
        text: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        process_id: str | None = None,
    ) -> AnalogicalExplanation:
        """Parse text, find analogies, and explain each one."""
        ...


__all__ = [
    # Phase 8 models
    "Evidence",
    "Claim",
    "Hypothesis",
    "Contradiction",
    "ProbabilisticAnalogy",
    "ReasoningError",
    "ReasoningEngine",
    # Phase 8 confidence
    "effective_confidence",
    "weight_by_reliability",
    "combine_independent",
    "decay_with_distance",
    "propagate_confidence",
    # Aggregation
    "aggregate_evidence",
    "bayesian_update",
    "dempster_combine",
    "murphy_average",
    # Contradiction
    "detect_contradiction",
    "track_contradictions",
    "resolve_contradiction",
    # Hypotheses
    "update_hypothesis",
    "rank_hypotheses",
    "select_best_hypothesis",
    "merge_hypotheses",
    "make_probabilistic_analogy",
    # Phase 11 models
    "AnalogicalMatch",
    "AnalogicalExplanation",
    # Phase 11 engine
    "AnalogicalReasoningEngine",
    "AnalogicalEngine",
    "parse_description",
    "find_matches",
    "explain_match",
]
