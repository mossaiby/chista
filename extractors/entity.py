"""
EntityExtractor — rule-based named / technical entity extraction.

Detection strategy
------------------
1. Quoted terms (single or double quotes) → high-confidence entities.
2. ALL-CAPS tokens of ≥ 2 letters → acronyms.
3. Capitalised multi-word noun phrases not at sentence start.
4. Context-typed terms: words following "method", "model", "dataset", etc.
5. Mathematical variables ($x$, single-letter + subscript, Greek letters).

Each candidate is classified into one of the ``ENTITY_TYPES`` using the
local textual context (preceding nouns).
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import Entity

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(r'["\u201c\u201d]([\w][\w\s\-]{1,60}?)["\u201d]|\'([\w][\w\s\-]{1,60}?)\'')
_ACRONYM_RE = re.compile(r'\b([A-Z]{2,}(?:-[A-Z0-9]+)*)\b')
_CAPCAP_RE = re.compile(
    r'(?<![.!?]\s)'           # not after sentence-end punctuation
    r'\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,5})\b'
)

_LEADING_STOPWORD_RE = re.compile(
    r'^(?:the|a|an|this|that|these|those|in|on|at|by|for|with|from|to)\s+',
    re.IGNORECASE,
)
_MATH_VAR_RE = re.compile(
    r'\$([A-Za-z](?:_\{[^}]{1,10}\}|_[A-Za-z0-9])?)\$'
    r'|(?<!\w)([αβγδεζηθικλμνξπρστυφχψωΑΒΓΔΘΛΞΠΣΦΨΩ](?:_\{?[A-Za-z0-9]\}?)?)\b'
)

# Context markers that reveal entity type
_METHOD_CTX_RE = re.compile(
    r'\b(?:method|algorithm|model|network|framework|architecture|approach|technique|'
    r'system|pipeline|module|layer|classifier|encoder|decoder|transformer|'
    r'optimizer|loss\s+function)\b',
    re.IGNORECASE,
)
_DATASET_CTX_RE = re.compile(
    r'\b(?:dataset|corpus|benchmark|collection|split|partition|test\s+set|'
    r'training\s+set|evaluation\s+set|evaluation\s+data)\b',
    re.IGNORECASE,
)
_METRIC_CTX_RE = re.compile(
    r'\b(?:accuracy|precision|recall|f1|f-1|bleu|rouge|auc|'
    r'perplexity|score|metric|measure|rate|error)\b',
    re.IGNORECASE,
)
_PERSON_CTX_RE = re.compile(
    r'\b(?:dr\.|prof\.|professor|author|researcher)\b',
    re.IGNORECASE,
)
_ORG_CTX_RE = re.compile(
    r'\b(?:university|institute|lab|laboratory|company|corporation|team|group|at|from|by)\b',
    re.IGNORECASE,
)


def _classify_entity(surface: str, context_window: str) -> str:
    cw = context_window.lower()
    if _MATH_VAR_RE.search(surface):
        return "variable"
    if re.match(r'^[A-Z]{2,}(?:-[A-Z0-9]+)*$', surface):
        return "acronym"
    if _DATASET_CTX_RE.search(cw):
        return "dataset"
    if _METHOD_CTX_RE.search(cw):
        return "method"
    if _METRIC_CTX_RE.search(cw):
        return "metric"
    if _PERSON_CTX_RE.search(cw):
        return "person"
    if _ORG_CTX_RE.search(cw):
        return "organization"
    return "concept"


def _context_window(text: str, start: int, end: int, radius: int = 60) -> str:
    return text[max(0, start - radius): min(len(text), end + radius)]


class EntityExtractor:
    """Rule-based entity extractor.

    Parameters
    ----------
    min_term_len:
        Minimum character length for a surface form to be extracted.
    """

    extractor_id = "entity_extractor_v1"

    def __init__(self, min_term_len: int = 2) -> None:
        self.min_term_len = min_term_len

    def extraction_type(self) -> str:
        return "entity"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Entity]:
        """Extract entities from *text*.

        Parameters
        ----------
        chunk_id, document_id:
            Provenance identifiers.
        text:
            Chunk text to analyse.

        Returns
        -------
        list[Entity]
            Deduplicated entity list, ordered by span start.
        """
        seen_spans: set[tuple[int, int]] = set()
        entities: list[Entity] = []

        def _add(surface: str, start: int, end: int, etype: str, conf: float) -> None:
            span = (start, end)
            if span in seen_spans:
                return
            if len(surface.strip()) < self.min_term_len:
                return
            seen_spans.add(span)
            eid = make_eid("ent", document_id, chunk_id, surface, str(start))
            entities.append(
                Entity(
                    entity_id=eid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=surface.strip(),
                    entity_type=etype,
                    confidence=conf,
                    span=span,
                )
            )

        # 1. Quoted terms — high confidence
        for m in _QUOTED_RE.finditer(text):
            surface = m.group(1) or m.group(2) or ""
            if surface:
                ctx = _context_window(text, m.start(), m.end())
                _add(surface, m.start(), m.end(), _classify_entity(surface, ctx), 0.85)

        # 2. ALL-CAPS acronyms
        for m in _ACRONYM_RE.finditer(text):
            surface = m.group(1)
            ctx = _context_window(text, m.start(), m.end())
            _add(surface, m.start(), m.end(), _classify_entity(surface, ctx), 0.78)

        # 3. Capitalised multi-word noun phrases
        for m in _CAPCAP_RE.finditer(text):
            surface = m.group(1)
            # Strip leading determiners / prepositions that aren't part of the name
            surface_clean = _LEADING_STOPWORD_RE.sub('', surface).strip()
            if not surface_clean:
                continue
            span_start = m.start() + (len(surface) - len(surface_clean.lstrip()))
            ctx = _context_window(text, m.start(), m.end())
            _add(surface_clean, span_start, m.end(), _classify_entity(surface_clean, ctx), 0.65)

        # 4. Math variables — single-letter variables are valid; bypass min_term_len
        for m in _MATH_VAR_RE.finditer(text):
            surface = m.group(1) or m.group(2) or ""
            if surface and surface.strip():
                eid = make_eid("ent", document_id, chunk_id, "var", surface, str(m.start()))
                span = (m.start(), m.end())
                if span not in seen_spans:
                    seen_spans.add(span)
                    entities.append(
                        Entity(
                            entity_id=eid,
                            document_id=document_id,
                            chunk_id=chunk_id,
                            text=surface.strip(),
                            entity_type="variable",
                            confidence=0.80,
                            span=span,
                        )
                    )

        entities.sort(key=lambda e: e.span[0])
        return entities
