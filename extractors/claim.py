"""
ClaimExtractor — extract asserted propositions from chunk text.

A *claim* is a declarative sentence expressing a finding, contribution,
or limitation.  The extractor:

1. Splits the text into sentences.
2. Tests each sentence against contribution, finding, and limitation
   trigger patterns.
3. Scores confidence using hedge/certainty word analysis.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import hedge_words_in, score_text
from .models import Claim

# ---------------------------------------------------------------------------
# Trigger patterns by claim type
# ---------------------------------------------------------------------------

_CONTRIBUTION_RE = re.compile(
    r'\b(?:we\s+(?:propose|introduce|present|develop|design|describe|build|create|'
    r'establish|define|extend|generalize)|'
    r'this\s+(?:paper|work|study|article)\s+(?:proposes?|introduces?|presents?|'
    r'develops?|describes?|provides?|contributes?))\b',
    re.IGNORECASE,
)

_FINDING_RE = re.compile(
    r'\b(?:we\s+(?:show|demonstrate|find|observe|report|confirm|verify|establish|prove)|'
    r'results?\s+(?:show|indicate|suggest|demonstrate|confirm|reveal|support)|'
    r'(?:our\s+)?(?:experiments?|evaluation|analysis)\s+(?:show|indicate|suggest|'
    r'demonstrate|confirm|reveal)|'
    r'(?:it\s+(?:is|has\s+been)\s+(?:shown|demonstrated|observed|found)\s+that)|'
    r'(?:we\s+(?:have\s+)?(?:shown|demonstrated|found|confirmed)))\b',
    re.IGNORECASE,
)

_LIMITATION_RE = re.compile(
    r'\b(?:however|unfortunately|despite|although|even\s+though|'
    r'fails?\s+to|does?\s+not|do\s+not|cannot|can\s+not|unable\s+to|'
    r'limited\s+by|constrained\s+by|drawback|limitation|weakness|'
    r'challenge|difficulty|not\s+sufficient|inadequate)\b',
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')

_MIN_CLAIM_CHARS = 20


def _classify_claim(sentence: str) -> str:
    if _CONTRIBUTION_RE.search(sentence):
        return "contribution"
    if _FINDING_RE.search(sentence):
        return "finding"
    if _LIMITATION_RE.search(sentence):
        return "limitation"
    return "general"


class ClaimExtractor:
    """Extract declarative claims from chunk text."""

    extractor_id = "claim_extractor_v1"

    def extraction_type(self) -> str:
        return "claim"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Claim]:
        """Extract claims from *text*."""
        claims: list[Claim] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < _MIN_CLAIM_CHARS:
                continue
            claim_type = _classify_claim(sent)
            # Only emit "general" claims that look like present-tense assertions
            if claim_type == "general":
                # Require a subject-verb pattern to reduce noise
                if not re.search(
                    r'\b(?:is|are|was|were|has|have|shows?|indicates?|'
                    r'suggests?|achieves?|performs?|enables?|allows?)\b',
                    sent,
                    re.IGNORECASE,
                ):
                    continue
            hedges = hedge_words_in(sent)
            conf = score_text(sent, base=0.80)
            cid = make_eid("claim", document_id, chunk_id, sent[:40])
            claims.append(
                Claim(
                    claim_id=cid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=sent,
                    claim_type=claim_type,
                    confidence=conf,
                    hedging_words=hedges,
                )
            )

        return claims
