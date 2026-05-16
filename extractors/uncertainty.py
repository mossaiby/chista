"""
UncertaintyExtractor — detect epistemic and aleatory uncertainty markers.

Uncertainty indicators are linguistic signals that qualify a claim's
reliability:

- **epistemic**: knowledge limitation ("we believe", "it appears")
- **aleatory**: inherent randomness ("stochastic", "random variable")
- **hedged**: modal / hedge word qualifiers ("may", "might", "possibly")
- **numeric**: explicit numeric ranges ("±", "~", "between X and Y",
  "confidence interval", "standard deviation")
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import confidence_modifier_for_hedges, hedge_words_in, score_text
from .models import UncertaintyIndicator

# ---------------------------------------------------------------------------
# Type-specific patterns
# ---------------------------------------------------------------------------

_EPISTEMIC_RE = re.compile(
    r'\b(?:we\s+(?:believe|think|expect|assume)|'
    r'it\s+(?:appears?|seems?)|'
    r'(?:appears?|seems?)\s+to|'
    r'it\s+is\s+(?:likely|plausible|reasonable\s+to\s+assume)|'
    r'(?:appears?|suggests?)\s+that|'
    r'(?:believed?|thought?|considered?|regarded?)\s+to\s+be|'
    r'our\s+understanding|to\s+our\s+knowledge|'
    r'to\s+the\s+best\s+of\s+our\s+knowledge)\b',
    re.IGNORECASE,
)

_ALEATORY_RE = re.compile(
    r'\b(?:stochastic|random\s+(?:variable|process|noise)|'
    r'probabilistic|noisy|variance|entropy|'
    r'inherently\s+uncertain|inherent\s+(?:noise|variability)|'
    r'non-?deterministic|unpredictable)\b',
    re.IGNORECASE,
)

_NUMERIC_RE = re.compile(
    r'(?:±\s*[\d.]+|~\s*[\d.]+|'
    r'approximately\s+[\d.]+|roughly\s+[\d.]+|'
    r'between\s+[\d.]+\s+and\s+[\d.]+|'
    r'[\d.]+\s*[–—-]\s*[\d.]+|'
    r'confidence\s+interval|'
    r'standard\s+(?:deviation|error)|'
    r'p-?value\s*[<>=]\s*[\d.]+|'
    r'variance\s+of\s+[\d.]+)',
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r'\b(?:may|might|could|possibly|perhaps|probably|'
    r'likely|unlikely|arguably|presumably|apparently|'
    r'seemingly|unclear|uncertain|unknown)\b',
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')


def _classify_uncertainty(text: str) -> str:
    if _EPISTEMIC_RE.search(text):
        return "epistemic"
    if _ALEATORY_RE.search(text):
        return "aleatory"
    if _NUMERIC_RE.search(text):
        return "numeric"
    return "hedged"


class UncertaintyExtractor:
    """Detect uncertainty markers in chunk text."""

    extractor_id = "uncertainty_extractor_v1"

    def extraction_type(self) -> str:
        return "uncertainty"

    def extract(
        self, chunk_id: str, document_id: str, text: str
    ) -> list[UncertaintyIndicator]:
        """Extract uncertainty indicators from *text*."""
        indicators: list[UncertaintyIndicator] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            has_epistemic = bool(_EPISTEMIC_RE.search(sent))
            has_aleatory = bool(_ALEATORY_RE.search(sent))
            has_numeric = bool(_NUMERIC_RE.search(sent))
            has_hedge = bool(_HEDGE_RE.search(sent))

            if not (has_epistemic or has_aleatory or has_numeric or has_hedge):
                continue

            indicator_type = _classify_uncertainty(sent)
            hedges = hedge_words_in(sent)
            modifier = confidence_modifier_for_hedges(sent)
            if not modifier and has_numeric:
                modifier = 0.10   # numeric uncertainty has a small base modifier

            uid = make_eid("unc", document_id, chunk_id, sent[:40])
            indicators.append(
                UncertaintyIndicator(
                    indicator_id=uid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=sent,
                    indicator_type=indicator_type,
                    hedge_words=hedges,
                    confidence_modifier=modifier,
                )
            )

        return indicators
