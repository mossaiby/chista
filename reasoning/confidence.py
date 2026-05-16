"""
Confidence propagation — Phase 8: Probabilistic Reasoning Layer.

Functions
---------
effective_confidence        — adjust raw confidence by source reliability
weight_by_reliability       — reliability-weighted average confidence
combine_independent         — noisy-OR combination for independent evidence
decay_with_distance         — multiplicative confidence decay over hops
propagate_confidence        — full pipeline: for/against → net confidence
"""

from __future__ import annotations

from .models import Evidence


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def effective_confidence(ev: Evidence) -> float:
    """Adjust raw evidence confidence by source reliability.

    Shrinks the confidence toward the uninformative prior (0.5) proportional
    to how unreliable the source is::

        effective = 0.5 + (raw - 0.5) * reliability

    Parameters
    ----------
    ev:
        An ``Evidence`` item.

    Returns
    -------
    float
        Effective confidence in [0, 1].
    """
    c = max(0.0, min(1.0, ev.confidence))
    r = max(0.0, min(1.0, ev.source_reliability))
    return 0.5 + (c - 0.5) * r


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def weight_by_reliability(evidence: list[Evidence]) -> float:
    """Compute the reliability-weighted average confidence of a set of evidence.

    Parameters
    ----------
    evidence:
        List of ``Evidence`` items (may be empty).

    Returns
    -------
    float
        Weighted average confidence in [0, 1].  Returns ``0.5`` for an empty
        list (uninformative prior).
    """
    if not evidence:
        return 0.5
    total_weight = sum(max(0.0, e.source_reliability) for e in evidence)
    if total_weight == 0.0:
        return 0.5
    return sum(e.confidence * max(0.0, e.source_reliability) for e in evidence) / total_weight


def combine_independent(confidences: list[float]) -> float:
    """Combine independent evidence for the same claim using the noisy-OR model.

    .. math::

        P(\\text{claim}) = 1 - \\prod_{i} (1 - p_i)

    Parameters
    ----------
    confidences:
        List of individual confidence values in [0, 1].

    Returns
    -------
    float
        Combined confidence in [0, 1].  Returns ``0.0`` for an empty list.
    """
    if not confidences:
        return 0.0
    result = 1.0
    for c in confidences:
        result *= 1.0 - max(0.0, min(1.0, c))
    return 1.0 - result


def decay_with_distance(base_confidence: float, hops: int, decay: float = 0.9) -> float:
    """Decay confidence multiplicatively over a number of hops.

    .. math::

        c_{\\text{decayed}} = c_{\\text{base}} \\cdot \\text{decay}^{\\text{hops}}

    Parameters
    ----------
    base_confidence:
        Starting confidence value in [0, 1].
    hops:
        Number of inference steps / graph hops.
    decay:
        Per-hop decay factor (default ``0.9``).

    Returns
    -------
    float
        Decayed confidence clamped to [0, 1].
    """
    return max(0.0, min(1.0, base_confidence * (decay ** max(0, hops))))


def propagate_confidence(evidence: list[Evidence]) -> float:
    """Aggregate a list of evidence items into a single net confidence score.

    Algorithm
    ~~~~~~~~~
    1. Apply source-reliability shrinkage to each evidence item via
       :func:`effective_confidence`.
    2. Separate into *for* and *against* sub-lists.
    3. Combine each sub-list using noisy-OR (:func:`combine_independent`).
    4. Net confidence = ``for_score × (1 − against_score)``.

    Edge cases
    ~~~~~~~~~~
    * Empty list → ``0.5`` (no information).
    * Only *for* evidence → returns the noisy-OR of *for* confidences.
    * Only *against* evidence → returns ``1 − noisy_OR(against)``.

    Parameters
    ----------
    evidence:
        List of ``Evidence`` items with ``polarity`` set to ``"for"`` or ``"against"``.

    Returns
    -------
    float
        Net confidence in [0, 1].
    """
    if not evidence:
        return 0.5

    for_confs = [effective_confidence(e) for e in evidence if e.polarity == "for"]
    against_confs = [effective_confidence(e) for e in evidence if e.polarity == "against"]

    if not for_confs and not against_confs:
        return 0.5

    for_score = combine_independent(for_confs) if for_confs else 0.0
    against_score = combine_independent(against_confs) if against_confs else 0.0

    return for_score * (1.0 - against_score)
