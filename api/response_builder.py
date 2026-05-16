"""
High-level response builder — Phase 12: LLM Synthesis.

``build_request`` converts domain objects from upstream phases into a
:class:`~api.synthesis_models.SynthesisRequest` ready for the
:class:`~api.synthesizer.EvidenceGroundedSynthesizer`.

Converters
----------
facts_from_retrieval(results)         — RetrievalResult list  → list[FactItem]
citations_from_evidence(evidence)     — Evidence list         → list[EvidenceCitation]
items_from_hypotheses(hypotheses)     — Hypothesis list       → list[HypothesisItem]
analogies_from_explanation(expl)      — AnalogicalExplanation → list[AnalogyItem]
build_request(query, …)               — orchestrate all converters
"""

from __future__ import annotations

from typing import Any

from reasoning import AnalogicalExplanation, Evidence, Hypothesis
from retrieval import RetrievalResult

from .synthesis_models import (
    AnalogyItem,
    EvidenceCitation,
    FactItem,
    HypothesisItem,
    SynthesisRequest,
)


# ---------------------------------------------------------------------------
# Individual converters
# ---------------------------------------------------------------------------


def facts_from_retrieval(results: list[RetrievalResult]) -> list[FactItem]:
    """Convert :class:`~retrieval.RetrievalResult` objects to :class:`FactItem` list.

    Results from the ``"analogy"`` modality are *not* treated as facts —
    they are skipped here and should be handled by
    :func:`analogies_from_explanation`.
    """
    facts: list[FactItem] = []
    for result in results:
        if result.retrieval_type == "analogy":
            continue  # analogies are not facts
        content = _content_to_text(result.content, result.retrieval_type)
        facts.append(
            FactItem(
                fact_id=result.result_id,
                content=content,
                confidence=result.confidence,
                provenance=dict(result.provenance),
                is_inferred=False,
                source_type=result.retrieval_type,
            )
        )
    return facts


def citations_from_evidence(evidence: list[Evidence]) -> list[EvidenceCitation]:
    """Convert :class:`~reasoning.Evidence` objects to :class:`EvidenceCitation` list."""
    return [
        EvidenceCitation(
            citation_id=ev.evidence_id,
            claim=ev.claim,
            source_id=ev.source_id,
            confidence=ev.confidence,
            polarity=ev.polarity,
        )
        for ev in evidence
    ]


def items_from_hypotheses(hypotheses: list[Hypothesis]) -> list[HypothesisItem]:
    """Convert :class:`~reasoning.Hypothesis` objects to :class:`HypothesisItem` list."""
    return [
        HypothesisItem(
            hypothesis_id=h.hypothesis_id,
            statement=h.statement,
            confidence=h.confidence,
            status=h.status,
            evidence_count=len(h.evidence_for) + len(h.evidence_against),
        )
        for h in hypotheses
    ]


def analogies_from_explanation(
    explanation: AnalogicalExplanation,
) -> list[AnalogyItem]:
    """Convert an :class:`~reasoning.AnalogicalExplanation` to :class:`AnalogyItem` list.

    Each :class:`~reasoning.AnalogicalMatch` in ``explanation.matches``
    becomes one :class:`AnalogyItem`.  The ``source`` label is derived from
    the ``source_description`` (first 60 characters).
    """
    source_label = explanation.source_description[:60].rstrip()
    items: list[AnalogyItem] = []
    for match in explanation.matches:
        items.append(
            AnalogyItem(
                analogy_id=match.match_id,
                source=source_label,
                target=match.target_name,
                similarity=match.structural_similarity,
                stage_mapping=list(match.stage_mapping),
                confidence=match.confidence,
                explanation=match.topology_explanation,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------


def build_request(
    query: str,
    retrieval_results: list[RetrievalResult] | None = None,
    evidence: list[Evidence] | None = None,
    hypotheses: list[Hypothesis] | None = None,
    analogical_explanation: AnalogicalExplanation | None = None,
    context: dict[str, Any] | None = None,
) -> SynthesisRequest:
    """Build a :class:`SynthesisRequest` from upstream phase outputs.

    Parameters
    ----------
    query:
        The original user query text.
    retrieval_results:
        Results from :class:`~retrieval.HybridRetrievalEngine`.
    evidence:
        Evidence items from the reasoning layer.
    hypotheses:
        Hypotheses from the reasoning layer.
    analogical_explanation:
        Output of :class:`~reasoning.AnalogicalReasoningEngine`.
    context:
        Free-form context metadata.

    Returns
    -------
    SynthesisRequest
        Ready for :class:`~api.synthesizer.EvidenceGroundedSynthesizer`.
    """
    facts = facts_from_retrieval(retrieval_results or [])
    citations = citations_from_evidence(evidence or [])
    hyp_items = items_from_hypotheses(hypotheses or [])
    analogy_items = (
        analogies_from_explanation(analogical_explanation)
        if analogical_explanation is not None
        else []
    )

    return SynthesisRequest(
        query=query,
        facts=facts,
        analogies=analogy_items,
        evidence=citations,
        hypotheses=hyp_items,
        context=context or {},
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _content_to_text(content: dict[str, Any], retrieval_type: str) -> str:
    """Extract a readable string from a :class:`~retrieval.RetrievalResult` content dict."""
    if retrieval_type == "symbolic":
        node_type = content.get("node_type", "entity")
        props = content.get("properties", {})
        label = props.get("label", props.get("name", content.get("node_id", "unknown")))
        return f"{node_type}: {label}"
    if retrieval_type == "process":
        name = content.get("name", content.get("process_id", "unknown process"))
        ptype = content.get("process_type", "")
        return f"process '{name}'" + (f" ({ptype})" if ptype else "")
    if retrieval_type == "semantic":
        src = content.get("source_id", "unknown")
        return f"semantically matched document '{src}'"
    # fallback
    return str(content)
