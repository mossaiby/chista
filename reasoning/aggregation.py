"""
Evidence aggregation — Phase 8: Probabilistic Reasoning Layer.

Functions
---------
aggregate_evidence      — weighted combination of evidence into a single item
bayesian_update         — single-step Bayesian posterior update
dempster_combine        — Dempster-Shafer combination for a binary frame {T, F, Θ}
murphy_average          — Murphy's averaging rule for multiple Dempster-Shafer masses
"""

from __future__ import annotations

import hashlib
from typing import Any

from .models import Evidence


# ---------------------------------------------------------------------------
# Evidence aggregation
# ---------------------------------------------------------------------------


def aggregate_evidence(
    evidence: list[Evidence],
    weights: list[float] | None = None,
) -> Evidence:
    """Combine multiple ``Evidence`` items into one aggregated item.

    Confidence is computed as a weighted average of individual confidences.
    Weights default to each item's ``source_reliability``.  If the total weight
    is zero, uniform weights are used instead.

    The polarity of the result is ``"for"`` when at least half the items (by
    weight) support the claim, otherwise ``"against"``.

    Parameters
    ----------
    evidence:
        Non-empty list of ``Evidence`` items relating to the *same* claim.
    weights:
        Optional explicit weights, one per evidence item.  When ``None``,
        ``source_reliability`` is used.

    Returns
    -------
    Evidence
        A single aggregated evidence item.

    Raises
    ------
    ValueError
        If ``evidence`` is empty.
    """
    if not evidence:
        raise ValueError("Cannot aggregate an empty evidence list")

    if weights is None:
        weights = [max(0.0, e.source_reliability) for e in evidence]

    total_weight = sum(weights)
    if total_weight == 0.0:
        weights = [1.0] * len(evidence)
        total_weight = float(len(evidence))

    agg_confidence = (
        sum(e.confidence * w for e, w in zip(evidence, weights)) / total_weight
    )
    avg_reliability = sum(e.source_reliability for e in evidence) / len(evidence)

    # Polarity decided by confidence-weighted majority
    for_weight = sum(w for e, w in zip(evidence, weights) if e.polarity == "for")
    polarity = "for" if for_weight >= total_weight / 2 else "against"

    agg_id = hashlib.sha256(
        ",".join(e.evidence_id for e in evidence).encode()
    ).hexdigest()[:12]

    return Evidence(
        evidence_id=f"agg_{agg_id}",
        source_id=",".join(dict.fromkeys(e.source_id for e in evidence)),
        claim=evidence[0].claim,
        confidence=max(0.0, min(1.0, agg_confidence)),
        source_reliability=max(0.0, min(1.0, avg_reliability)),
        polarity=polarity,
        provenance={"aggregated_from": [e.evidence_id for e in evidence]},
    )


# ---------------------------------------------------------------------------
# Bayesian update
# ---------------------------------------------------------------------------


def bayesian_update(
    prior: float,
    likelihood_given_true: float,
    likelihood_given_false: float,
) -> float:
    """Apply a single Bayes step to update a prior belief.

    .. math::

        P(H \\mid E) = \\frac{P(E \\mid H) \\cdot P(H)}
                            {P(E \\mid H) \\cdot P(H) + P(E \\mid \\neg H) \\cdot (1 - P(H))}

    Parameters
    ----------
    prior:
        Prior probability of the hypothesis P(H), in [0, 1].
    likelihood_given_true:
        Probability of observing the evidence given H is true P(E|H).
    likelihood_given_false:
        Probability of observing the evidence given H is false P(E|¬H),
        i.e. the false-positive rate.

    Returns
    -------
    float
        Posterior probability P(H|E) in [0, 1].
    """
    prior = max(0.0, min(1.0, prior))
    lh_true = max(0.0, min(1.0, likelihood_given_true))
    lh_false = max(0.0, min(1.0, likelihood_given_false))

    numerator = lh_true * prior
    denominator = lh_true * prior + lh_false * (1.0 - prior)
    if denominator == 0.0:
        return prior
    return numerator / denominator


# ---------------------------------------------------------------------------
# Dempster-Shafer combination
# ---------------------------------------------------------------------------

# Frame of discernment: {"T", "F", "Theta"} where Theta = {T, F} (full ignorance).
_DS_INTERSECTION: dict[tuple[str, str], str | None] = {
    ("T", "T"): "T",
    ("T", "F"): None,       # conflict → contributes to K
    ("T", "Theta"): "T",
    ("F", "T"): None,
    ("F", "F"): "F",
    ("F", "Theta"): "F",
    ("Theta", "T"): "T",
    ("Theta", "F"): "F",
    ("Theta", "Theta"): "Theta",
}


def dempster_combine(
    m1: dict[str, float],
    m2: dict[str, float],
) -> dict[str, float]:
    """Combine two Dempster-Shafer mass functions using Dempster's rule.

    The frame of discernment is ``{"T", "F", "Theta"}``, where ``"Theta"``
    represents complete ignorance (the full set ``{T, F}``).

    Parameters
    ----------
    m1, m2:
        Mass functions.  Each is a ``dict`` with keys from
        ``{"T", "F", "Theta"}`` and non-negative values summing to ≤ 1.
        Missing keys are treated as mass 0.

    Returns
    -------
    dict[str, float]
        Combined mass function with keys ``"T"``, ``"F"``, ``"Theta"``.
        When total conflict ``K = 1``, returns a uniform distribution.
    """
    unnorm: dict[str, float] = {"T": 0.0, "F": 0.0, "Theta": 0.0}
    conflict = 0.0

    for (a, b), result in _DS_INTERSECTION.items():
        product = m1.get(a, 0.0) * m2.get(b, 0.0)
        if result is None:
            conflict += product
        else:
            unnorm[result] += product

    normalizer = 1.0 - conflict
    if normalizer <= 0.0:
        # Total conflict — return uniform (vacuous belief)
        return {"T": 1 / 3, "F": 1 / 3, "Theta": 1 / 3}

    return {key: unnorm[key] / normalizer for key in unnorm}


# ---------------------------------------------------------------------------
# Murphy's averaging rule
# ---------------------------------------------------------------------------


def murphy_average(mass_functions: list[dict[str, float]]) -> dict[str, float]:
    """Combine multiple mass functions using Murphy's averaging rule.

    Murphy's rule averages all mass functions element-wise, then applies
    Dempster combination on the result, which avoids the counter-intuitive
    outputs of direct Dempster combination with highly conflicting sources.

    Parameters
    ----------
    mass_functions:
        Non-empty list of Dempster-Shafer mass functions
        (each a ``dict[str, float]``).

    Returns
    -------
    dict[str, float]
        Combined mass function with keys ``"T"``, ``"F"``, ``"Theta"``.

    Raises
    ------
    ValueError
        If ``mass_functions`` is empty.
    """
    if not mass_functions:
        raise ValueError("Cannot average an empty list of mass functions")

    n = float(len(mass_functions))
    averaged: dict[str, float] = {"T": 0.0, "F": 0.0, "Theta": 0.0}
    for m in mass_functions:
        for key in averaged:
            averaged[key] += m.get(key, 0.0) / n

    # Apply Dempster n−1 times on the averaged mass (Murphy's approach)
    result = averaged
    for _ in range(max(0, len(mass_functions) - 1)):
        result = dempster_combine(result, averaged)
    return result
