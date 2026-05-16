"""
Data models for Phase 8 — Probabilistic Reasoning Layer.

Classes
-------
Evidence            — a single evidential unit with source, confidence and polarity
Claim               — an uncertain claim extracted from evidence
Hypothesis          — a statement supported and/or contradicted by evidence
Contradiction       — a tracked conflict between two hypotheses
ProbabilisticAnalogy — a cross-domain analogy with associated uncertainty
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Evidence:
    """A single piece of evidence for or against a claim.

    Attributes
    ----------
    evidence_id:        Unique identifier.
    source_id:          Document / chunk / node that provides the evidence.
    claim:              The claim this evidence relates to.
    confidence:         Posterior confidence in the claim [0, 1].
    source_reliability: How reliable the source is [0, 1] (default 1.0 = fully trusted).
    polarity:           ``"for"`` if the evidence supports the claim; ``"against"`` if it refutes it.
    provenance:         Arbitrary provenance metadata.
    properties:         Additional domain-specific properties.
    """

    evidence_id: str
    source_id: str
    claim: str
    confidence: float
    source_reliability: float = 1.0
    polarity: str = "for"           # "for" | "against"
    provenance: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Claim:
    """An uncertain claim extracted from a source.

    Attributes
    ----------
    claim_id:   Unique identifier.
    text:       Natural-language statement of the claim.
    confidence: Confidence in the claim's truth [0, 1].
    source_id:  Origin document / node.
    provenance: Arbitrary provenance metadata.
    properties: Additional domain-specific properties.
    """

    claim_id: str
    text: str
    confidence: float = 0.5
    source_id: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hypothesis:
    """A statement supported and/or contradicted by evidence.

    Attributes
    ----------
    hypothesis_id:    Unique identifier.
    statement:        Natural-language hypothesis statement.
    evidence_for:     Evidence items that support this hypothesis.
    evidence_against: Evidence items that refute this hypothesis.
    confidence:       Net confidence derived from evidence [0, 1].
    status:           ``"open"`` | ``"supported"`` | ``"refuted"`` | ``"contested"``.
    provenance:       Arbitrary provenance metadata.
    properties:       Additional domain-specific properties.
    """

    hypothesis_id: str
    statement: str
    evidence_for: list[Evidence] = field(default_factory=list)
    evidence_against: list[Evidence] = field(default_factory=list)
    confidence: float = 0.5
    status: str = "open"            # "open" | "supported" | "refuted" | "contested"
    provenance: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Contradiction:
    """A tracked conflict between two hypotheses.

    Attributes
    ----------
    contradiction_id: Unique identifier.
    hypothesis_id_a:  First hypothesis in the conflict.
    hypothesis_id_b:  Second hypothesis in the conflict.
    conflict_type:    ``"direct"`` (mutually exclusive confidences), ``"partial"``
                      (shared evidence used with opposite polarity), or ``"source"``
                      (conflicting sources with equal reliability).
    severity:         Degree of conflict [0, 1]; 1.0 = full mutual exclusion.
    explanation:      Human-readable description of the conflict.
    properties:       Additional domain-specific properties.
    """

    contradiction_id: str
    hypothesis_id_a: str
    hypothesis_id_b: str
    conflict_type: str = "direct"   # "direct" | "partial" | "source"
    severity: float = 1.0
    explanation: str = ""
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbabilisticAnalogy:
    """A cross-domain analogy with associated uncertainty.

    Attributes
    ----------
    analogy_id:           Unique identifier.
    source_id:            Source process / pattern identifier.
    target_id:            Target process / pattern identifier.
    structural_similarity: Topology similarity score [0, 1].
    evidence:             Evidence supporting the analogy claim.
    confidence:           Net confidence in the analogy [0, 1].
    explanation:          Human-readable explanation of the mapping.
    properties:           Additional domain-specific properties.
    """

    analogy_id: str
    source_id: str
    target_id: str
    structural_similarity: float = 0.0
    evidence: list[Evidence] = field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
