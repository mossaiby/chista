"""
CausalExtractor — extract causal chains from chunk text.

A *causal chain* is a sequence of two or more cause-effect links:
    A → B → C → ...

The extractor operates at the sentence level and assembles multi-hop
chains by joining causally connected sentences.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import CausalChain

# ---------------------------------------------------------------------------
# Single-hop causal markers
# ---------------------------------------------------------------------------

_CAUSAL_VERB_RE = re.compile(
    r'\b(?:causes?|leads?\s+to|results?\s+in|produces?|generates?|'
    r'triggers?|induces?|enables?|prevents?|inhibits?|'
    r'(?:is|are)\s+caused\s+by|(?:is|are)\s+driven\s+by|'
    r'(?:is|are)\s+(?:the\s+)?(?:result|consequence|outcome)\s+of|'
    r'due\s+to|because\s+(?:of)?|since|therefore|thus|hence|'
    r'consequently|as\s+a\s+result|for\s+this\s+reason|'
    r'increases?\s+(?:the|a)?|decreases?\s+(?:the|a)?)\b',
    re.IGNORECASE,
)

# Conditional causal prefix
_CONDITIONAL_RE = re.compile(
    r'\b(?:if|when|once|provided\s+that|assuming\s+that)\b',
    re.IGNORECASE,
)

# Multi-hop connectors: "X, which in turn ..."
_MULTIHOP_RE = re.compile(
    r'\b(?:which\s+in\s+turn|thereby|in\s+turn|subsequently\s+causing|'
    r'and\s+(?:thus|therefore|consequently|as\s+a\s+result))\b',
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')

# Minimum number of causal markers in a sentence to qualify
_MIN_CAUSAL_HITS = 1


def _classify_chain(text: str) -> str:
    if _CONDITIONAL_RE.search(text):
        return "conditional"
    if _MULTIHOP_RE.search(text):
        return "mediated"
    return "direct"


# Conditional-causal: "if/when X, Y"
_COND_CAUSAL_RE = re.compile(
    r'^(?P<cond>(?:if|when|once|provided\s+that)\s+[^,]{5,120}),\s*(?P<conseq>.+)',
    re.IGNORECASE,
)


def _extract_links(text: str) -> list[str]:
    """Split on causal markers to extract chain links."""
    parts = _CAUSAL_VERB_RE.split(text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]


class CausalExtractor:
    """Extract causal chains from chunk text."""

    extractor_id = "causal_extractor_v1"

    def extraction_type(self) -> str:
        return "causal_chain"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[CausalChain]:
        """Extract causal chains from *text*."""
        chains: list[CausalChain] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            # Detect explicit conditional-causal structure ("if X, Y")
            cond_m = _COND_CAUSAL_RE.match(sent)
            if cond_m:
                links = [cond_m.group("cond").strip(), cond_m.group("conseq").strip()]
                conf = score_text(sent, base=0.76)
                cid = make_eid("cau", document_id, chunk_id, sent[:40])
                chains.append(
                    CausalChain(
                        chain_id=cid,
                        document_id=document_id,
                        chunk_id=chunk_id,
                        text=sent,
                        links=links,
                        chain_type="conditional",
                        confidence=conf,
                    )
                )
                continue

            hits = _CAUSAL_VERB_RE.findall(sent)
            if len(hits) < _MIN_CAUSAL_HITS:
                continue
            chain_type = _classify_chain(sent)
            links = _extract_links(sent)
            if len(links) < 2:
                links = [sent]
            conf = score_text(sent, base=0.76)
            cid = make_eid("cau", document_id, chunk_id, sent[:40])
            chains.append(
                CausalChain(
                    chain_id=cid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=sent,
                    links=links,
                    chain_type=chain_type,
                    confidence=conf,
                )
            )

        return chains
