"""
Contradiction tracking — Phase 8: Probabilistic Reasoning Layer.

Functions
---------
detect_contradiction    — compare two hypotheses and return a Contradiction if one exists
track_contradictions    — find all pairwise contradictions in a list of hypotheses
resolve_contradiction   — pick the better-supported hypothesis from a contradiction
"""

from __future__ import annotations

from .models import Contradiction, Hypothesis


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

#: Minimum confidence gap that qualifies as a *direct* conflict.
_DIRECT_CONFLICT_THRESHOLD = 0.4

#: Minimum confidence for a hypothesis to be considered "strongly supported".
_STRONG_CONFIDENCE = 0.65

#: Minimum confidence for a hypothesis to be considered "strongly refuted".
_WEAK_CONFIDENCE = 0.35


def detect_contradiction(
    h1: Hypothesis,
    h2: Hypothesis,
) -> Contradiction | None:
    """Detect whether two hypotheses contradict each other.

    Two hypotheses are considered contradictory when at least one of:

    * **Direct conflict** — one is strongly supported (confidence ≥ 0.65)
      while the other is weakly supported (confidence ≤ 0.35) *and* the gap
      between them is at least 0.4.
    * **Shared-evidence conflict** — both hypotheses share evidence items that
      appear as *for* in one and *against* in the other.

    Parameters
    ----------
    h1, h2:
        The two ``Hypothesis`` objects to compare.

    Returns
    -------
    Contradiction or None
        A ``Contradiction`` record when a conflict is found, ``None`` otherwise.
    """
    # --- shared-evidence conflict ----------------------------------------
    h1_for_ids = {e.evidence_id for e in h1.evidence_for}
    h2_against_ids = {e.evidence_id for e in h2.evidence_against}
    h2_for_ids = {e.evidence_id for e in h2.evidence_for}
    h1_against_ids = {e.evidence_id for e in h1.evidence_against}

    shared_conflict = bool(
        (h1_for_ids & h2_against_ids) or (h2_for_ids & h1_against_ids)
    )

    # --- direct confidence conflict --------------------------------------
    gap = abs(h1.confidence - h2.confidence)
    direct_conflict = (
        gap >= _DIRECT_CONFLICT_THRESHOLD
        and (
            (h1.confidence >= _STRONG_CONFIDENCE and h2.confidence <= _WEAK_CONFIDENCE)
            or (h2.confidence >= _STRONG_CONFIDENCE and h1.confidence <= _WEAK_CONFIDENCE)
        )
    )

    if not (direct_conflict or shared_conflict):
        return None

    conflict_type = "direct" if direct_conflict else "partial"
    severity = gap if direct_conflict else 0.5 * gap + 0.5

    return Contradiction(
        contradiction_id=f"contra_{h1.hypothesis_id}_{h2.hypothesis_id}",
        hypothesis_id_a=h1.hypothesis_id,
        hypothesis_id_b=h2.hypothesis_id,
        conflict_type=conflict_type,
        severity=min(1.0, severity),
        explanation=(
            f"'{h1.statement}' (conf={h1.confidence:.2f}) conflicts with "
            f"'{h2.statement}' (conf={h2.confidence:.2f})"
        ),
    )


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


def track_contradictions(hypotheses: list[Hypothesis]) -> list[Contradiction]:
    """Find all pairwise contradictions in a list of hypotheses.

    Parameters
    ----------
    hypotheses:
        Any list of ``Hypothesis`` objects.

    Returns
    -------
    list[Contradiction]
        All detected contradictions, ordered by descending severity.
    """
    results: list[Contradiction] = []
    n = len(hypotheses)
    for i in range(n):
        for j in range(i + 1, n):
            contradiction = detect_contradiction(hypotheses[i], hypotheses[j])
            if contradiction is not None:
                results.append(contradiction)
    results.sort(key=lambda c: c.severity, reverse=True)
    return results


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def resolve_contradiction(
    contradiction: Contradiction,
    hypotheses: dict[str, Hypothesis],
    strategy: str = "confidence",
) -> Hypothesis | None:
    """Select the better-supported hypothesis from a contradiction.

    Parameters
    ----------
    contradiction:
        A ``Contradiction`` record naming the two conflicting hypotheses.
    hypotheses:
        Mapping from ``hypothesis_id`` → ``Hypothesis``.  Must contain both
        ``contradiction.hypothesis_id_a`` and ``contradiction.hypothesis_id_b``.
    strategy:
        Resolution strategy:

        * ``"confidence"`` *(default)* — pick the hypothesis with higher confidence.
        * ``"evidence_count"`` — pick the one with more supporting evidence items.
        * ``"reliability"`` — pick the one whose supporting evidence has the
          higher average source reliability.

    Returns
    -------
    Hypothesis or None
        The preferred hypothesis, or ``None`` if either hypothesis is not found
        in *hypotheses*.
    """
    ha = hypotheses.get(contradiction.hypothesis_id_a)
    hb = hypotheses.get(contradiction.hypothesis_id_b)
    if ha is None or hb is None:
        return None

    if strategy == "confidence":
        return ha if ha.confidence >= hb.confidence else hb

    if strategy == "evidence_count":
        return ha if len(ha.evidence_for) >= len(hb.evidence_for) else hb

    if strategy == "reliability":

        def avg_reliability(h: Hypothesis) -> float:
            evs = h.evidence_for
            return sum(e.source_reliability for e in evs) / len(evs) if evs else 0.0

        return ha if avg_reliability(ha) >= avg_reliability(hb) else hb

    raise ValueError(f"Unknown resolution strategy: '{strategy}'")
