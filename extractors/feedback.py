"""
FeedbackExtractor — detect feedback loops and cyclic causal structures.

A *feedback loop* is a cyclic system in which the output of a process
feeds back as input, either amplifying (positive) or dampening (negative)
the signal.

Detection relies on explicit feedback terminology and cyclic language.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import FeedbackLoop

# ---------------------------------------------------------------------------
# Feedback loop indicator patterns
# ---------------------------------------------------------------------------

_FEEDBACK_CORE_RE = re.compile(
    r'(?:feedback\s+loop|feedback\s+cycle|feedback\s+mechanism|'
    r'feedback\s+effect|feedback\s+signal|feedback\s+path|'
    r'positive\s+feedback|negative\s+feedback|'
    r'self[-\s]reinforc\w*|self[-\s]limiting\w*|self[-\s]correct\w*|'
    r'self[-\s]regulat\w*|self[-\s]sustain\w*|'
    r'self[-\s]amplif\w*|self[-\s]dampen\w*|'
    r'vicious\s+cycle|virtuous\s+cycle|'
    r'circular\s+(?:dependency|causation|relation)|'
    r'recursive\s+(?:loop|process|structure)|'
    r'iterative\s+feedback|cyclic\s+(?:process|loop|behaviour|behavior))',
    re.IGNORECASE,
)

_POSITIVE_RE = re.compile(
    r'(?:positive\s+feedback|self[-\s]reinforc\w*|self[-\s]amplif\w*|'
    r'virtuous\s+cycle|amplif\w+|reinfor\w+|grow(?:th|s|ing|n)?)',
    re.IGNORECASE,
)

_NEGATIVE_RE = re.compile(
    r'(?:negative\s+feedback|self[-\s]limit\w*|self[-\s]correct\w*|'
    r'self[-\s]regulat\w*|self[-\s]dampen\w*|vicious\s+cycle|'
    r'dampen\w*|attenuate\w*|stabiliz\w*|correct\w*)',
    re.IGNORECASE,
)

# Component extractor: capitalised noun phrases near the feedback mention
_COMPONENT_RE = re.compile(
    r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
)

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')


def _classify_loop(text: str) -> str:
    if _POSITIVE_RE.search(text):
        return "positive"
    if _NEGATIVE_RE.search(text):
        return "negative"
    return "unspecified"


def _extract_components(text: str) -> list[str]:
    found = _COMPONENT_RE.findall(text)
    # Filter out sentence-start capitals by requiring length ≥ 4
    return list(dict.fromkeys(c for c in found if len(c) >= 4))


class FeedbackExtractor:
    """Detect feedback loops and cyclic structures in chunk text."""

    extractor_id = "feedback_extractor_v1"

    def extraction_type(self) -> str:
        return "feedback_loop"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[FeedbackLoop]:
        """Extract feedback loops from *text*."""
        loops: list[FeedbackLoop] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if not _FEEDBACK_CORE_RE.search(sent):
                continue
            loop_type = _classify_loop(sent)
            components = _extract_components(sent)
            conf = score_text(sent, base=0.73)
            lid = make_eid("feed", document_id, chunk_id, sent[:40])
            loops.append(
                FeedbackLoop(
                    loop_id=lid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=sent,
                    loop_type=loop_type,
                    components=components,
                    confidence=conf,
                )
            )

        return loops
