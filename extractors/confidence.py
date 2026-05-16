"""
Confidence scoring utilities for rule-based extraction.

:func:`score_text` computes a confidence value in [0.05, 1.0] by starting
from a *base* score and applying additive deltas for recognised hedge words
and certainty boosters.

:func:`hedge_words_in` returns the hedge words present in a text snippet.
:func:`certainty_words_in` returns the certainty boosters present.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Hedge-word table  (word → confidence delta; all negative)
# ---------------------------------------------------------------------------

_HEDGE_DELTAS: dict[str, float] = {
    # Modal verbs
    "may":           -0.20,
    "might":         -0.20,
    "could":         -0.15,
    "would":         -0.10,
    # Adverbs of probability
    "possibly":      -0.25,
    "perhaps":       -0.25,
    "probably":      -0.15,
    "likely":        -0.10,
    "unlikely":      -0.20,
    "arguably":      -0.20,
    "presumably":    -0.20,
    "apparently":    -0.15,
    "seemingly":     -0.20,
    "allegedly":     -0.30,
    # Epistemic phrases (matched as phrases below)
    "we believe":    -0.15,
    "we think":      -0.15,
    "we expect":     -0.10,
    "it appears":    -0.20,
    "it seems":      -0.20,
    "it is possible": -0.30,
    "it is likely":  -0.10,
    # Approximation / numeric uncertainty
    "approximately": -0.10,
    "roughly":       -0.10,
    "about":         -0.05,
    "around":        -0.05,
    # Knowledge limitation
    "unclear":       -0.35,
    "uncertain":     -0.35,
    "unknown":       -0.30,
    "not known":     -0.30,
    "ambiguous":     -0.25,
    "controversial": -0.20,
}

# ---------------------------------------------------------------------------
# Certainty-booster table  (word → confidence delta; all positive)
# ---------------------------------------------------------------------------

_CERTAINTY_DELTAS: dict[str, float] = {
    "clearly":        0.10,
    "obviously":      0.08,
    "definitively":   0.10,
    "certainly":      0.10,
    "undoubtedly":    0.10,
    "unambiguously":  0.10,
    "demonstrates":   0.07,
    "prove":          0.10,
    "proven":         0.10,
    "confirms":       0.07,
    "confirmed":      0.07,
    "verified":       0.10,
    "significant":    0.05,
    "consistently":   0.05,
    "reproducibly":   0.07,
    "robustly":       0.05,
}

# Pre-compile word-boundary patterns for each entry
_HEDGE_RES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE), d)
    for w, d in _HEDGE_DELTAS.items()
]

_CERTAINTY_RES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE), d)
    for w, d in _CERTAINTY_DELTAS.items()
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def score_text(text: str, base: float = 0.80) -> float:
    """Return a confidence score in [0.05, 1.0] for *text*.

    Parameters
    ----------
    text:
        The text whose language-level confidence is being estimated.
    base:
        Starting confidence before hedge/certainty adjustments.

    Returns
    -------
    float
        Confidence score clamped to [0.05, 1.0].
    """
    total = base
    for pattern, delta in _HEDGE_RES:
        if pattern.search(text):
            total += delta
    for pattern, delta in _CERTAINTY_RES:
        if pattern.search(text):
            total += delta
    return max(0.05, min(1.0, round(total, 3)))


def hedge_words_in(text: str) -> list[str]:
    """Return hedge words / phrases found in *text*."""
    return [
        w for w, _pat in zip(_HEDGE_DELTAS.keys(), _HEDGE_RES)
        if _pat[0].search(text)
    ]


def certainty_words_in(text: str) -> list[str]:
    """Return certainty-booster words found in *text*."""
    return [
        w for w, _pat in zip(_CERTAINTY_DELTAS.keys(), _CERTAINTY_RES)
        if _pat[0].search(text)
    ]


def confidence_modifier_for_hedges(text: str) -> float:
    """Return the total absolute confidence reduction due to hedge words.

    Useful for :class:`~extractors.models.UncertaintyIndicator`.
    """
    total = 0.0
    for pattern, delta in _HEDGE_RES:
        if pattern.search(text):
            total += abs(delta)
    return round(min(1.0, total), 3)
