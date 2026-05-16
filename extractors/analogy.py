"""
AnalogyExtractor — detect structural analogies between domains.

An *analogy* is a statement of the form "X is similar to Y" or
"X can be compared to Y".  The extractor uses a catalogue of analogy
trigger phrases and captures the source and target domain descriptions
from the surrounding context.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import AnalogicalStructure

# ---------------------------------------------------------------------------
# Analogy trigger patterns
# Each tuple: (pattern with named groups ``src`` and ``tgt``, trigger_phrase)
# ---------------------------------------------------------------------------

def _ap(pat: str) -> re.Pattern[str]:
    return re.compile(pat, re.IGNORECASE | re.DOTALL)


_ANALOGY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>is\s+(?:analogous|equivalent|similar)\s+to)\s+(?P<tgt>[^.;]{3,120})'),
     "is analogous/similar/equivalent to"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>can\s+be\s+(?:compared|likened|mapped)\s+to)\s+(?P<tgt>[^.;]{3,120})'),
     "can be compared/likened/mapped to"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>resembles?)\s+(?P<tgt>[^.;]{3,120})'),
     "resembles"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>mirrors?)\s+(?P<tgt>[^.;]{3,120})'),
     "mirrors"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>parallels?)\s+(?P<tgt>[^.;]{3,120})'),
     "parallels"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>corresponds?\s+to)\s+(?P<tgt>[^.;]{3,120})'),
     "corresponds to"),
    (_ap(r'(?P<src>[^.;,]{3,100}?)\s+(?P<trigger>in\s+the\s+same\s+way\s+as|just\s+like)\s+(?P<tgt>[^.;]{3,120})'),
     "in the same way as / just like"),
    # "like X, Y ..."
    (_ap(r'(?P<trigger>[Ll]ike)\s+(?P<src>[^,;.]{3,80}),\s+(?P<tgt>[^.;]{3,120})'),
     "like"),
]

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')


class AnalogyExtractor:
    """Detect structural analogies between domain descriptions."""

    extractor_id = "analogy_extractor_v1"

    def extraction_type(self) -> str:
        return "analogy"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[AnalogicalStructure]:
        """Extract analogical structures from *text*."""
        analogies: list[AnalogicalStructure] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            for pattern, trigger_label in _ANALOGY_PATTERNS:
                m = pattern.search(sent)
                if not m:
                    continue
                src = m.group("src").strip()
                tgt = m.group("tgt").strip()
                if len(src) < 3 or len(tgt) < 3:
                    continue
                conf = score_text(sent, base=0.72)
                aid = make_eid("ana", document_id, chunk_id, src[:20], tgt[:20])
                analogies.append(
                    AnalogicalStructure(
                        analogy_id=aid,
                        document_id=document_id,
                        chunk_id=chunk_id,
                        source_text=src,
                        target_text=tgt,
                        mapping_phrase=trigger_label,
                        confidence=conf,
                    )
                )
                break   # one analogy pattern per sentence

        return analogies
