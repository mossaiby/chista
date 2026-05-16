"""
EventExtractor — extract discrete occurrences and state changes.

An *event* is a sentence that describes something that happened:
- An observation ("We observed that ...", "X was found to ...")
- An action ("We trained the model on ...", "The experiment was run ...")
- A state change ("The accuracy dropped ...", "Performance improved ...")
- A result ("The model achieved ...", "The system produced ...")

Optional temporal context is extracted when present.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import Event

# ---------------------------------------------------------------------------
# Trigger patterns (pattern, event_type)
# ---------------------------------------------------------------------------

_EVENT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Observations
    (re.compile(
        r'\bwe\s+(?:observed?|noticed?|found|detected?|identified|measured?|'
        r'recorded?|sampled?|collected?)\b',
        re.IGNORECASE,
    ), "observation"),
    (re.compile(
        r'\b(?:was|were|has\s+been|have\s+been)\s+(?:observed?|found|detected?|'
        r'identified|measured?|recorded?)\b',
        re.IGNORECASE,
    ), "observation"),
    # Actions
    (re.compile(
        r'\bwe\s+(?:train(?:ed)?|fine-?tun(?:ed)?|ran|run|tested?|applied?|'
        r'implemented?|evaluated?|conducted?|performed?|executed?|deployed?)\b',
        re.IGNORECASE,
    ), "action"),
    # State changes
    (re.compile(
        r'\b(?:increased?|decreased?|improved?|deteriorated?|dropped?|rose?|'
        r'fell?|declined?|grew?|converged?|diverged?|stabilized?|changed?)\b',
        re.IGNORECASE,
    ), "state_change"),
    # Results
    (re.compile(
        r'\b(?:achieved?|attained?|reached?|obtained?|produced?|yielded?|'
        r'resulted?\s+in|outperformed?|exceeded?)\b',
        re.IGNORECASE,
    ), "result"),
]

# Temporal marker words
_TEMPORAL_RE = re.compile(
    r'\b(?:at\s+(?:time|step|epoch|iteration|stage|phase)\s+[t\d]+|'
    r'after\s+\d+\s+(?:epoch|step|iteration|day|hour|year)s?|'
    r'during\s+(?:training|inference|evaluation|phase\s+\d+)|'
    r'(?:before|after)\s+(?:fine-?tuning|training|evaluation)|'
    r'(?:initially|subsequently|finally|previously|then|next|when|while)|'
    r'in\s+(?:epoch|step|phase|round)\s+\d+|'
    r'\d{4})\b',
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\(])')


class EventExtractor:
    """Extract events (observations, actions, state changes, results)."""

    extractor_id = "event_extractor_v1"

    def extraction_type(self) -> str:
        return "event"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Event]:
        """Extract events from *text*."""
        events: list[Event] = []
        sentences = _SENTENCE_END_RE.split(text)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            for pattern, event_type in _EVENT_PATTERNS:
                if pattern.search(sent):
                    temporal_m = _TEMPORAL_RE.search(sent)
                    temporal_marker = temporal_m.group(0) if temporal_m else ""
                    conf = score_text(sent, base=0.75)
                    eid = make_eid("evt", document_id, chunk_id, sent[:40])
                    events.append(
                        Event(
                            event_id=eid,
                            document_id=document_id,
                            chunk_id=chunk_id,
                            text=sent,
                            event_type=event_type,
                            temporal_marker=temporal_marker,
                            confidence=conf,
                        )
                    )
                    break   # one event type per sentence

        return events
