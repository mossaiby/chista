"""
Synthesis data models — Phase 12: LLM Synthesis.

These models represent the *input* and *output* of the evidence-grounded
response synthesizer.  They are deliberately plain dataclasses (no external
dependencies) so that the synthesizer can be tested without a live knowledge
base.

Input side
----------
FactItem          — one retrieved or inferred factual claim.
AnalogyItem       — one structural analogy (clearly NOT a fact).
EvidenceCitation  — a cited evidence item (supports or opposes a claim).
HypothesisItem    — a hypothesis with its status and confidence.
SynthesisRequest  — the full bundle passed to the synthesizer.

Output side
-----------
SynthesisResponse — the generated text response plus structured sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------


@dataclass
class FactItem:
    """A single factual claim retrieved from the knowledge base.

    Parameters
    ----------
    fact_id:
        Stable identifier (typically the ``result_id`` of a
        :class:`~retrieval.RetrievalResult`).
    content:
        Human-readable description of the fact.
    confidence:
        Confidence score ``[0, 1]`` for this claim.
    provenance:
        Source metadata dict (e.g. ``{"source": "doc42"}``)
    is_inferred:
        ``True`` when the fact was derived by inference rather than directly
        retrieved.
    source_type:
        Which retrieval modality produced this fact (``"symbolic"``,
        ``"semantic"``, ``"process"``, …).
    """

    fact_id: str
    content: str
    confidence: float
    provenance: dict[str, Any] = field(default_factory=dict)
    is_inferred: bool = False
    source_type: str = ""


@dataclass
class AnalogyItem:
    """A structural analogy — explicitly distinguished from a factual claim.

    Parameters
    ----------
    analogy_id:
        Stable identifier.
    source:
        Name/description of the source concept or process.
    target:
        Name/description of the analogous target concept or process.
    similarity:
        Structural similarity score ``[0, 1]``.
    stage_mapping:
        List of ``(source_stage, target_stage)`` correspondence pairs.
    confidence:
        Confidence that the analogy holds ``[0, 1]``.
    explanation:
        Free-text topology explanation (may be empty).
    """

    analogy_id: str
    source: str
    target: str
    similarity: float
    stage_mapping: list[tuple[str, str]] = field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""


@dataclass
class EvidenceCitation:
    """A single cited evidence item.

    Parameters
    ----------
    citation_id:
        Stable identifier.
    claim:
        The specific claim being evidenced.
    source_id:
        Where this evidence originates.
    confidence:
        Strength of the evidence ``[0, 1]``.
    polarity:
        ``"for"`` (supports) or ``"against"`` (opposes) the claim.
    """

    citation_id: str
    claim: str
    source_id: str
    confidence: float
    polarity: str = "for"


@dataclass
class HypothesisItem:
    """A hypothesis with its current status and confidence.

    Parameters
    ----------
    hypothesis_id:
        Stable identifier.
    statement:
        The hypothesis text.
    confidence:
        Overall confidence ``[0, 1]`` after evidence propagation.
    status:
        One of ``"open"``, ``"supported"``, ``"refuted"``, ``"contested"``.
    evidence_count:
        Total number of evidence items (for + against).
    """

    hypothesis_id: str
    statement: str
    confidence: float
    status: str = "open"
    evidence_count: int = 0


@dataclass
class SynthesisRequest:
    """Bundle of structured inputs for the evidence-grounded synthesizer.

    Parameters
    ----------
    query:
        The original user query text.
    facts:
        Retrieved factual claims.
    analogies:
        Structural analogies (distinct from facts).
    evidence:
        Evidence citations supporting or opposing claims.
    hypotheses:
        Hypotheses with status and confidence.
    context:
        Free-form context metadata (e.g. session ID, prior turns).
    """

    query: str
    facts: list[FactItem] = field(default_factory=list)
    analogies: list[AnalogyItem] = field(default_factory=list)
    evidence: list[EvidenceCitation] = field(default_factory=list)
    hypotheses: list[HypothesisItem] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------


@dataclass
class SynthesisResponse:
    """Evidence-grounded synthesized response.

    Parameters
    ----------
    response_id:
        Unique identifier for this response (UUID).
    query:
        The original user query.
    text:
        Full synthesized prose response (all sections combined).
    facts_section:
        Formatted facts block.
    analogies_section:
        Formatted analogies block (clearly marked as analogies, not facts).
    evidence_section:
        Formatted evidence citations block.
    confidence_summary:
        Plain-text summary of confidence levels across all claims.
    provenance_summary:
        Comma-separated list of sources encountered.
    overall_confidence:
        Weighted average confidence across all facts and hypotheses ``[0, 1]``.
    uncertainty_note:
        Optional note flagging specific uncertainties (non-empty when any
        claim is below the ``"uncertain"`` threshold).
    metadata:
        Extensible metadata dict.
    """

    response_id: str
    query: str
    text: str
    facts_section: str
    analogies_section: str
    evidence_section: str
    confidence_summary: str
    provenance_summary: str
    overall_confidence: float
    uncertainty_note: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
