"""
HypothesisExtractor — detect hypothetical or speculative statements.

A sentence is flagged as a hypothesis when it contains an explicit
hypothesis trigger phrase (e.g. "we hypothesize", "we conjecture") or
a strong speculative modal construction ("it is possible that").
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import Hypothesis

_TRIGGER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r'\bwe\s+hypothesize\b', re.IGNORECASE), "we hypothesize"),
    (re.compile(r'\bwe\s+conjecture\b', re.IGNORECASE), "we conjecture"),
    (re.compile(r'\bwe\s+postulate\b', re.IGNORECASE), "we postulate"),
    (re.compile(r'\bwe\s+speculate\b', re.IGNORECASE), "we speculate"),
    (re.compile(r'\bour\s+hypothesis\b', re.IGNORECASE), "our hypothesis"),
    (re.compile(r'\bour\s+conjecture\b', re.IGNORECASE), "our conjecture"),
    (re.compile(r'\bit\s+(?:is|has\s+been)\s+hypothesized\b', re.IGNORECASE), "it is hypothesized"),
    (re.compile(r'\bit\s+is\s+possible\s+that\b', re.IGNORECASE), "it is possible that"),
    (re.compile(r'\bit\s+is\s+(?:reasonable|plausible)\s+to\s+(?:assume|expect|believe)\b',
                re.IGNORECASE), "it is reasonable to assume"),
    (re.compile(r'\bwe\s+(?:assume|expect|believe|suggest)\s+that\b', re.IGNORECASE),
     "we assume/expect/believe/suggest that"),
    (re.compile(r'\bwe\s+predict\b', re.IGNORECASE), "we predict"),
    (re.compile(r'\bone\s+(?:would|might|could)\s+expect\b', re.IGNORECASE),
     "one would/might/could expect"),
]

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')


class HypothesisExtractor:
    """Detect and extract hypothetical statements from chunk text."""

    extractor_id = "hypothesis_extractor_v1"

    def extraction_type(self) -> str:
        return "hypothesis"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Hypothesis]:
        """Extract hypotheses from *text*."""
        hypotheses: list[Hypothesis] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            for pattern, trigger_label in _TRIGGER_PATTERNS:
                if pattern.search(sent):
                    conf = score_text(sent, base=0.72)
                    hid = make_eid("hyp", document_id, chunk_id, sent[:40])
                    hypotheses.append(
                        Hypothesis(
                            hypothesis_id=hid,
                            document_id=document_id,
                            chunk_id=chunk_id,
                            text=sent,
                            trigger_phrase=trigger_label,
                            confidence=conf,
                        )
                    )
                    break  # one trigger per sentence is enough

        return hypotheses
