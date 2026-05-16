"""
Hypothesis management — Phase 8: Probabilistic Reasoning Layer.

Functions
---------
update_hypothesis       — incorporate a new evidence item and recompute confidence
rank_hypotheses         — sort hypotheses by descending confidence
select_best_hypothesis  — return the highest-confidence hypothesis
merge_hypotheses        — create a new hypothesis from two compatible ones
make_probabilistic_analogy — build a ProbabilisticAnalogy from evidence
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

from .confidence import propagate_confidence
from .models import Evidence, Hypothesis, ProbabilisticAnalogy


# ---------------------------------------------------------------------------
# Hypothesis updates
# ---------------------------------------------------------------------------


def update_hypothesis(hypothesis: Hypothesis, new_evidence: Evidence) -> Hypothesis:
    """Return a new ``Hypothesis`` with *new_evidence* incorporated.

    The evidence is appended to ``evidence_for`` or ``evidence_against``
    depending on its polarity, and ``confidence`` is recomputed via
    :func:`~reasoning.confidence.propagate_confidence`.

    The ``status`` field is updated according to the new confidence:

    * ≥ 0.70 → ``"supported"``
    * ≤ 0.30 → ``"refuted"``
    * otherwise → ``"contested"`` (if there is evidence on both sides)
      or the original status.

    This function does **not** mutate the original ``Hypothesis``.

    Parameters
    ----------
    hypothesis:
        The existing hypothesis.
    new_evidence:
        Evidence to incorporate.

    Returns
    -------
    Hypothesis
        Updated (copy) hypothesis.
    """
    if new_evidence.polarity == "for":
        evidence_for = list(hypothesis.evidence_for) + [new_evidence]
        evidence_against = list(hypothesis.evidence_against)
    else:
        evidence_for = list(hypothesis.evidence_for)
        evidence_against = list(hypothesis.evidence_against) + [new_evidence]

    all_evidence = evidence_for + evidence_against
    new_confidence = propagate_confidence(all_evidence)

    if evidence_for and evidence_against:
        # Both sides present → always contested, regardless of net score
        status = "contested"
    elif new_confidence >= 0.70:
        status = "supported"
    elif new_confidence <= 0.30:
        status = "refuted"
    else:
        status = hypothesis.status

    return replace(
        hypothesis,
        evidence_for=evidence_for,
        evidence_against=evidence_against,
        confidence=new_confidence,
        status=status,
    )


# ---------------------------------------------------------------------------
# Ranking and selection
# ---------------------------------------------------------------------------


def rank_hypotheses(hypotheses: list[Hypothesis]) -> list[Hypothesis]:
    """Return a copy of *hypotheses* sorted by descending confidence.

    Parameters
    ----------
    hypotheses:
        Any list of ``Hypothesis`` objects.

    Returns
    -------
    list[Hypothesis]
        New list; the original is unchanged.
    """
    return sorted(hypotheses, key=lambda h: h.confidence, reverse=True)


def select_best_hypothesis(hypotheses: list[Hypothesis]) -> Hypothesis | None:
    """Return the hypothesis with the highest confidence, or ``None`` if the list is empty.

    Parameters
    ----------
    hypotheses:
        Any list of ``Hypothesis`` objects.

    Returns
    -------
    Hypothesis or None
    """
    if not hypotheses:
        return None
    return max(hypotheses, key=lambda h: h.confidence)


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------


def merge_hypotheses(
    h1: Hypothesis,
    h2: Hypothesis,
    explanation: str = "",
) -> Hypothesis:
    """Merge two compatible hypotheses into a single combined hypothesis.

    The merged hypothesis:

    * Inherits the statement of *h1* (the "base").
    * Accumulates all ``evidence_for`` and ``evidence_against`` from both.
    * Recomputes ``confidence`` via :func:`~reasoning.confidence.propagate_confidence`.
    * Sets ``status`` using the same thresholds as :func:`update_hypothesis`.

    Parameters
    ----------
    h1:
        Base hypothesis.
    h2:
        Hypothesis to merge into *h1*.
    explanation:
        Optional human-readable note stored in ``properties["merge_explanation"]``.

    Returns
    -------
    Hypothesis
        A new ``Hypothesis`` object (neither input is mutated).
    """
    evidence_for = list(h1.evidence_for) + list(h2.evidence_for)
    evidence_against = list(h1.evidence_against) + list(h2.evidence_against)
    all_evidence = evidence_for + evidence_against
    new_confidence = propagate_confidence(all_evidence)

    if evidence_for and evidence_against:
        status = "contested"
    elif new_confidence >= 0.70:
        status = "supported"
    elif new_confidence <= 0.30:
        status = "refuted"
    else:
        status = h1.status

    merged_id = "merged_" + hashlib.sha256(
        f"{h1.hypothesis_id}_{h2.hypothesis_id}".encode()
    ).hexdigest()[:10]

    props: dict = {**h1.properties, **h2.properties}
    if explanation:
        props["merge_explanation"] = explanation

    return Hypothesis(
        hypothesis_id=merged_id,
        statement=h1.statement,
        evidence_for=evidence_for,
        evidence_against=evidence_against,
        confidence=new_confidence,
        status=status,
        provenance={
            "merged_from": [h1.hypothesis_id, h2.hypothesis_id],
            **h1.provenance,
        },
        properties=props,
    )


# ---------------------------------------------------------------------------
# Probabilistic analogies
# ---------------------------------------------------------------------------


def make_probabilistic_analogy(
    source_id: str,
    target_id: str,
    structural_similarity: float,
    evidence: list[Evidence],
    explanation: str = "",
) -> ProbabilisticAnalogy:
    """Construct a :class:`~reasoning.models.ProbabilisticAnalogy`.

    Confidence is the product of the structural similarity and the net
    confidence propagated from *evidence*.  When *evidence* is empty,
    confidence falls back to ``structural_similarity``.

    Parameters
    ----------
    source_id:
        Source process / pattern identifier.
    target_id:
        Target process / pattern identifier.
    structural_similarity:
        Topology similarity score in [0, 1].
    evidence:
        Evidence items supporting (or refuting) the analogy claim.
    explanation:
        Human-readable explanation of the mapping.

    Returns
    -------
    ProbabilisticAnalogy
    """
    ev_confidence = propagate_confidence(evidence) if evidence else structural_similarity
    confidence = max(0.0, min(1.0, structural_similarity * ev_confidence))

    analogy_id = "analogy_" + hashlib.sha256(
        f"{source_id}_{target_id}".encode()
    ).hexdigest()[:10]

    return ProbabilisticAnalogy(
        analogy_id=analogy_id,
        source_id=source_id,
        target_id=target_id,
        structural_similarity=max(0.0, min(1.0, structural_similarity)),
        evidence=list(evidence),
        confidence=confidence,
        explanation=explanation,
    )
