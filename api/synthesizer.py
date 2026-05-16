"""
Evidence-grounded response synthesizer — Phase 12: LLM Synthesis.

``EvidenceGroundedSynthesizer`` composes a structured, human-readable
response from a :class:`~api.synthesis_models.SynthesisRequest` without
relying on an external LLM.  The output explicitly:

* **distinguishes facts from analogies** — facts are marked ``[CERTAIN]``,
  ``[PROBABLE]`` etc.; analogies are marked ``[ANALOGY]``.
* **preserves uncertainty** — confidence scores and qualitative labels are
  embedded in every claim.
* **exposes provenance** — source IDs and retrieval modalities are cited.
* **cites evidence** — supporting and opposing evidence items appear in a
  dedicated section with polarity labels.
* **explains confidence** — the confidence summary section translates
  numeric scores to plain English.

Public surface
--------------
confidence_label(c)   — map float → ``"certain|probable|uncertain|speculative"``
confidence_qualifier  — sentence opener calibrated to confidence level
SynthesisError        — raised on synthesis failures
EvidenceGroundedSynthesizer.synthesize(request) → SynthesisResponse
"""

from __future__ import annotations

import uuid

from .synthesis_models import (
    AnalogyItem,
    EvidenceCitation,
    FactItem,
    HypothesisItem,
    SynthesisRequest,
    SynthesisResponse,
)

# ---------------------------------------------------------------------------
# Confidence thresholds and label helpers
# ---------------------------------------------------------------------------

_CERTAIN_THRESHOLD: float = 0.80
_PROBABLE_THRESHOLD: float = 0.60
_UNCERTAIN_THRESHOLD: float = 0.40


def confidence_label(c: float) -> str:
    """Return a qualitative label for confidence value *c*.

    Returns
    -------
    ``"certain"``    if *c* ≥ 0.80
    ``"probable"``   if *c* ≥ 0.60
    ``"uncertain"``  if *c* ≥ 0.40
    ``"speculative"`` otherwise
    """
    if c >= _CERTAIN_THRESHOLD:
        return "certain"
    if c >= _PROBABLE_THRESHOLD:
        return "probable"
    if c >= _UNCERTAIN_THRESHOLD:
        return "uncertain"
    return "speculative"


def confidence_qualifier(c: float) -> str:
    """Return a sentence opener calibrated to *c*.

    Examples
    --------
    0.90 → ``"It is established that"``
    0.70 → ``"Evidence suggests that"``
    0.50 → ``"It is possible that"``
    0.20 → ``"It is speculative that"``
    """
    if c >= _CERTAIN_THRESHOLD:
        return "It is established that"
    if c >= _PROBABLE_THRESHOLD:
        return "Evidence suggests that"
    if c >= _UNCERTAIN_THRESHOLD:
        return "It is possible that"
    return "It is speculative that"


# ---------------------------------------------------------------------------
# Internal section formatters
# ---------------------------------------------------------------------------


def _format_facts(facts: list[FactItem]) -> str:
    if not facts:
        return "No direct facts retrieved."
    lines: list[str] = []
    for fact in facts:
        label = confidence_label(fact.confidence).upper()
        qualifier = confidence_qualifier(fact.confidence)
        inferred = " (inferred)" if fact.is_inferred else ""
        prov = fact.provenance.get("source", fact.source_type or "")
        prov_str = f" [source: {prov}]" if prov else ""
        lines.append(
            f"• [{label}]{inferred} {qualifier} {fact.content}"
            f" — confidence: {fact.confidence:.0%}{prov_str}"
        )
    return "\n".join(lines)


def _format_analogies(analogies: list[AnalogyItem]) -> str:
    if not analogies:
        return "No structural analogies found."
    lines: list[str] = []
    for analogy in analogies:
        label = confidence_label(analogy.confidence).upper()
        lines.append(
            f"• [ANALOGY][{label}] '{analogy.source}' is structurally analogous to"
            f" '{analogy.target}'"
            f" (similarity: {analogy.similarity:.0%},"
            f" confidence: {analogy.confidence:.0%})."
        )
        if analogy.explanation:
            lines.append(f"  Explanation: {analogy.explanation}")
        if analogy.stage_mapping:
            shown = analogy.stage_mapping[:4]
            mapping_str = "; ".join(f"{s} → {t}" for s, t in shown)
            if len(analogy.stage_mapping) > 4:
                mapping_str += f" … (+{len(analogy.stage_mapping) - 4} more)"
            lines.append(f"  Stage mapping: {mapping_str}")
    return "\n".join(lines)


def _format_evidence(citations: list[EvidenceCitation]) -> str:
    if not citations:
        return "No evidence citations available."
    lines: list[str] = []
    for cit in citations:
        verb = "supports" if cit.polarity == "for" else "opposes"
        lines.append(
            f"• [{cit.polarity.upper()}] \"{cit.claim}\""
            f" — {verb} (source: {cit.source_id},"
            f" confidence: {cit.confidence:.0%})"
        )
    return "\n".join(lines)


def _format_hypotheses(hypotheses: list[HypothesisItem]) -> str:
    if not hypotheses:
        return ""
    lines: list[str] = []
    for h in hypotheses:
        label = confidence_label(h.confidence).upper()
        ev_note = f" ({h.evidence_count} evidence items)" if h.evidence_count else ""
        lines.append(
            f"• [{h.status.upper()}][{label}] {h.statement}"
            f" — confidence: {h.confidence:.0%}{ev_note}"
        )
    return "\n".join(lines)


def _format_confidence_summary(request: SynthesisRequest, overall: float) -> str:
    label = confidence_label(overall)
    parts = [f"Overall confidence: {overall:.0%} ({label})."]

    n_certain = sum(
        1 for f in request.facts if f.confidence >= _CERTAIN_THRESHOLD
    )
    n_speculative = sum(
        1 for f in request.facts if f.confidence < _UNCERTAIN_THRESHOLD
    )
    if request.facts:
        parts.append(
            f"{n_certain}/{len(request.facts)} facts are certain;"
            f" {n_speculative} are speculative."
        )
    if request.analogies:
        avg_sim = sum(a.similarity for a in request.analogies) / len(request.analogies)
        parts.append(
            f"{len(request.analogies)} analogy/analogies found"
            f" (average similarity: {avg_sim:.0%})."
        )
    return " ".join(parts)


def _format_provenance(request: SynthesisRequest) -> str:
    sources: set[str] = set()
    for fact in request.facts:
        src = fact.provenance.get("source", "")
        if src:
            sources.add(str(src))
    for cit in request.evidence:
        if cit.source_id:
            sources.add(cit.source_id)
    if not sources:
        return "No explicit provenance recorded."
    return "Sources: " + "; ".join(sorted(sources))


def _compute_overall_confidence(request: SynthesisRequest) -> float:
    scores: list[float] = (
        [f.confidence for f in request.facts]
        + [h.confidence for h in request.hypotheses]
        + [a.confidence for a in request.analogies]
    )
    return sum(scores) / len(scores) if scores else 0.0


def _uncertainty_note(request: SynthesisRequest, overall: float) -> str:
    speculative_facts = [
        f for f in request.facts if f.confidence < _UNCERTAIN_THRESHOLD
    ]
    contested = [h for h in request.hypotheses if h.status == "contested"]
    parts: list[str] = []
    if speculative_facts:
        items = "; ".join(f.content[:60] for f in speculative_facts[:3])
        parts.append(f"Low-confidence claims: {items}.")
    if contested:
        items = "; ".join(h.statement[:60] for h in contested[:2])
        parts.append(f"Contested hypotheses: {items}.")
    if overall < _UNCERTAIN_THRESHOLD:
        parts.append(
            "Overall confidence is low — treat findings as preliminary."
        )
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class SynthesisError(Exception):
    """Raised when response synthesis fails."""


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------


class EvidenceGroundedSynthesizer:
    """Compose an evidence-grounded response from a :class:`SynthesisRequest`.

    The synthesizer is stateless; call :meth:`synthesize` as many times as
    needed.
    """

    def synthesize(self, request: SynthesisRequest) -> SynthesisResponse:
        """Generate a :class:`SynthesisResponse` from *request*.

        Parameters
        ----------
        request:
            Populated :class:`SynthesisRequest`.

        Returns
        -------
        SynthesisResponse
            Structured response with a full prose ``text`` field and
            individual section strings.
        """
        overall = _compute_overall_confidence(request)

        facts_section = _format_facts(request.facts)
        analogies_section = _format_analogies(request.analogies)
        evidence_section = _format_evidence(request.evidence)
        hypotheses_block = _format_hypotheses(request.hypotheses)
        confidence_summary = _format_confidence_summary(request, overall)
        provenance_summary = _format_provenance(request)
        uncertainty_note = _uncertainty_note(request, overall)

        # Assemble full prose text
        blocks: list[str] = [f"## Response to: {request.query}\n"]

        blocks.append("### Facts\n" + facts_section)

        if request.analogies:
            blocks.append(
                "### Analogies\n"
                "Note: the following are *structural analogies*, not established facts.\n"
                + analogies_section
            )

        if request.evidence:
            blocks.append("### Evidence\n" + evidence_section)

        if hypotheses_block:
            blocks.append("### Hypotheses\n" + hypotheses_block)

        blocks.append("### Confidence\n" + confidence_summary)
        blocks.append("### Provenance\n" + provenance_summary)

        if uncertainty_note:
            blocks.append("### Uncertainty Note\n" + uncertainty_note)

        text = "\n\n".join(blocks)

        return SynthesisResponse(
            response_id=str(uuid.uuid4()),
            query=request.query,
            text=text,
            facts_section=facts_section,
            analogies_section=analogies_section,
            evidence_section=evidence_section,
            confidence_summary=confidence_summary,
            provenance_summary=provenance_summary,
            overall_confidence=overall,
            uncertainty_note=uncertainty_note,
        )
