"""
RelationExtractor — rule-based typed relation extraction.

For each sentence the extractor checks a priority-ordered list of pattern
groups (causal → definitional → comparative → temporal → part-of → general).
The first matching group determines the relation type; the verb phrase is
captured as the predicate.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import Relation

# ---------------------------------------------------------------------------
# Pattern groups
# Each entry: (compiled regex, relation_type, predicate_group_index)
# The regex must have two named groups: ``subj`` and ``obj``.
# For multi-word predicates a ``pred`` group may optionally be provided.
# ---------------------------------------------------------------------------

def _pg(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)


_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    # --- causal ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>causes?|leads?\s+to|results?\s+in|'
         r'generates?|produces?|triggers?|induces?|enables?|prevents?)\s+(?P<obj>[^.;]{3,120})'),
     "causal", "pred"),
    (_pg(r'(?P<obj>[^.;]{3,80}?)\s+(?P<pred>(?:is|are)\s+caused\s+by|'
         r'(?:is|are)\s+induced\s+by|(?:is|are)\s+triggered\s+by)\s+(?P<subj>[^.;]{3,120})'),
     "causal", "pred"),
    (_pg(r'(?P<obj>[^.;]{3,80}?)\s+(?P<pred>due\s+to|because\s+of|owing\s+to)\s+(?P<subj>[^.;]{3,120})'),
     "causal", "pred"),
    # --- definitional ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>(?:is|are)\s+defined\s+as|'
         r'(?:is|are)\s+known\s+as|refers?\s+to|denotes?|represents?|'
         r'(?:is|are)\s+called)\s+(?P<obj>[^.;]{3,120})'),
     "definitional", "pred"),
    # --- part-of  (must come before generic is-a checks) ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>(?:is|are)\s+(?:a\s+)?'
         r'(?:part|component|sub(?:set|module|system)?|element)\s+of|'
         r'(?:consists?|comprises?)\s+of|(?:belongs?|pertains?)\s+to)\s+(?P<obj>[^.;]{3,120})'),
     "part_of", "pred"),
    # --- comparative ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>outperforms?|surpasses?|exceeds?|'
         r'is\s+better\s+than|is\s+worse\s+than|is\s+comparable\s+to|'
         r'is\s+equivalent\s+to|is\s+similar\s+to|is\s+analogous\s+to|'
         r'(?:significantly|substantially)?\s+improves?\s+over)\s+(?P<obj>[^.;]{3,120})'),
     "comparative", "pred"),
    # --- temporal ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>precedes?|follows?|comes?\s+before|'
         r'comes?\s+after)\s+(?P<obj>[^.;]{3,120})'),
     "temporal", "pred"),

    # --- correlative ---
    (_pg(r'(?P<subj>[^.;]{3,80}?)\s+(?P<pred>correlates?\s+with|'
         r'is\s+associated\s+with|co-?occurs?\s+with|is\s+linked\s+to|'
         r'varies?\s+with|depends?\s+on)\s+(?P<obj>[^.;]{3,120})'),
     "correlative", "pred"),
]

_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')


def _split_sentences(text: str) -> list[str]:
    return _SENT_SPLIT_RE.split(text)


class RelationExtractor:
    """Extract typed binary relations from chunk text."""

    extractor_id = "relation_extractor_v1"

    def extraction_type(self) -> str:
        return "relation"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Relation]:
        """Extract relations from *text*.

        One pass per sentence; priority-ordered patterns; first match wins.
        """
        relations: list[Relation] = []
        offset = 0

        for sentence in _split_sentences(text):
            sent_start = text.find(sentence, offset)
            if sent_start < 0:
                sent_start = offset
            offset = sent_start + len(sentence)

            for pattern, rel_type, pred_group in _PATTERNS:
                m = pattern.search(sentence)
                if not m:
                    continue
                subj = m.group("subj").strip()
                obj = m.group("obj").strip()
                try:
                    pred = m.group(pred_group).strip()
                except IndexError:
                    pred = rel_type
                # Filter: both subj and obj must have at least 2 chars
                if len(subj) < 2 or len(obj) < 2:
                    continue
                span = (sent_start + m.start(), sent_start + m.end())
                conf = score_text(sentence, base=0.78)
                rid = make_eid("rel", document_id, chunk_id, subj, pred, obj)
                relations.append(
                    Relation(
                        relation_id=rid,
                        document_id=document_id,
                        chunk_id=chunk_id,
                        subject_text=subj,
                        predicate=pred,
                        object_text=obj,
                        relation_type=rel_type,
                        confidence=conf,
                        span=span,
                    )
                )
                break   # first matching pattern group wins

        return relations
