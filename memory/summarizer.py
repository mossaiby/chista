"""
Memory summarizer — distill a list of interactions into a MemorySummary.

The summarizer uses simple token-frequency topic extraction (no external LLM).
The resulting :class:`~memory.models.MemorySummary` contains:

* a human-readable prose summary sentence,
* a ranked list of key topic words,
* an average confidence score,
* a deterministic ``summary_id`` derived from the sorted interaction IDs.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256

from .models import Interaction, MemorySummary

_STOP_WORDS: frozenset[str] = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "could should may might shall can must to of in for on with at by from as or "
    "and but not this that it its we you he she they them their there here i me my "
    "what how who when where which why".split()
)


def extract_topics(text: str, max_topics: int = 10) -> list[str]:
    """Return the *max_topics* most frequent content words in *text*.

    Stop words and tokens shorter than 4 characters are excluded.  Words are
    returned in descending frequency order.

    Parameters
    ----------
    text:
        Arbitrary prose text.
    max_topics:
        Upper bound on the number of topics returned (default 10).
    """
    tokens = re.findall(r"[a-z]+", text.lower())
    filtered = [t for t in tokens if t not in _STOP_WORDS and len(t) > 3]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(max_topics)]


def summarize_interactions(
    interactions: list[Interaction],
    max_topics: int = 10,
) -> MemorySummary:
    """Generate a :class:`~memory.models.MemorySummary` from *interactions*.

    Parameters
    ----------
    interactions:
        Non-empty list of :class:`~memory.models.Interaction` objects to
        summarise.  Raises :exc:`ValueError` for an empty list.
    max_topics:
        Maximum number of key topics extracted (default 10).

    Returns
    -------
    MemorySummary:
        A new summary with a deterministic ``summary_id`` computed from the
        sorted interaction IDs, so re-summarising the same set of interactions
        always produces the same ID.
    """
    if not interactions:
        raise ValueError("Cannot summarize an empty list of interactions")

    combined_text = " ".join(
        f"{i.query} {i.response}" for i in interactions
    )
    key_topics = extract_topics(combined_text, max_topics=max_topics)

    n = len(interactions)
    topic_str = ", ".join(key_topics[:5]) if key_topics else "general"
    summary_text = (
        f"Summary of {n} interaction{'s' if n != 1 else ''} "
        f"covering topics: {topic_str}."
    )

    avg_confidence = sum(i.confidence for i in interactions) / n
    ids_key = " ".join(sorted(i.interaction_id for i in interactions))
    summary_id = sha256(ids_key.encode()).hexdigest()[:16]
    now = datetime.now(timezone.utc).isoformat()

    return MemorySummary(
        summary_id=summary_id,
        interaction_ids=[i.interaction_id for i in interactions],
        summary_text=summary_text,
        key_topics=key_topics,
        confidence=avg_confidence,
        created_at=now,
        updated_at=now,
    )
