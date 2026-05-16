"""
Memory consolidator — merge overlapping summaries and discover interaction patterns.

consolidate_summaries
    Groups summaries by shared key topics and merges each group into one
    consolidated :class:`~memory.models.MemorySummary`.  Summaries whose
    topics do not overlap enough with any other summary are kept as-is.

find_patterns
    Scans interaction queries for frequently recurring topic words and returns
    one :class:`~memory.models.MemoryPattern` per qualifying word.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from hashlib import sha256

from .models import Interaction, MemoryPattern, MemorySummary

_STOP_WORDS: frozenset[str] = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "could should may might shall can must to of in for on with at by from as or "
    "and but not this that it its we you he she they them their there here i me my "
    "what how who when where which why".split()
)


def _topic_overlap(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 3]


def consolidate_summaries(
    summaries: list[MemorySummary],
    overlap_threshold: float = 0.3,
) -> list[MemorySummary]:
    """Merge summaries whose key topics overlap by at least *overlap_threshold*.

    The algorithm performs greedy single-pass grouping: for each un-grouped
    summary it collects all other un-grouped summaries with sufficient topic
    overlap into the same group, then produces one merged summary per group.
    Summaries that have no overlap with any other are returned unchanged.

    Parameters
    ----------
    summaries:
        List of :class:`~memory.models.MemorySummary` objects to consolidate.
    overlap_threshold:
        Minimum Jaccard topic-overlap ratio to trigger merging (default 0.3).

    Returns
    -------
    list[MemorySummary]:
        Consolidated (possibly shorter) list.  Empty input returns ``[]``.
    """
    if not summaries:
        return []

    used = [False] * len(summaries)
    groups: list[list[int]] = []

    for i in range(len(summaries)):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j in range(i + 1, len(summaries)):
            if not used[j] and _topic_overlap(
                summaries[i].key_topics, summaries[j].key_topics
            ) >= overlap_threshold:
                group.append(j)
                used[j] = True
        groups.append(group)

    now = datetime.now(timezone.utc).isoformat()
    consolidated: list[MemorySummary] = []

    for group in groups:
        group_summaries = [summaries[k] for k in group]
        if len(group_summaries) == 1:
            consolidated.append(group_summaries[0])
            continue

        # Merge interaction IDs (dedup, preserve order)
        all_interaction_ids: list[str] = []
        seen_ids: set[str] = set()
        for s in group_summaries:
            for iid in s.interaction_ids:
                if iid not in seen_ids:
                    all_interaction_ids.append(iid)
                    seen_ids.add(iid)

        # Merge key topics (dedup, preserve order)
        combined_topics: list[str] = []
        seen_topics: set[str] = set()
        for s in group_summaries:
            for t in s.key_topics:
                if t not in seen_topics:
                    combined_topics.append(t)
                    seen_topics.add(t)

        avg_confidence = (
            sum(s.confidence for s in group_summaries) / len(group_summaries)
        )
        topic_str = ", ".join(combined_topics[:5]) if combined_topics else "general"
        n = len(all_interaction_ids)
        summary_text = (
            f"Consolidated summary of {n} interaction{'s' if n != 1 else ''} "
            f"covering topics: {topic_str}."
        )
        summary_id = sha256(
            (" ".join(sorted(all_interaction_ids))).encode()
        ).hexdigest()[:16]

        consolidated.append(
            MemorySummary(
                summary_id=summary_id,
                interaction_ids=all_interaction_ids,
                summary_text=summary_text,
                key_topics=combined_topics[:10],
                confidence=avg_confidence,
                created_at=group_summaries[0].created_at,
                updated_at=now,
            )
        )

    return consolidated


def find_patterns(
    interactions: list[Interaction],
    min_frequency: int = 2,
) -> list[MemoryPattern]:
    """Discover recurring topic words across interaction queries.

    A topic word is one that appears in at least *min_frequency* distinct
    interaction queries (after stop-word removal and length filtering).  One
    :class:`~memory.models.MemoryPattern` is produced per qualifying word, with
    confidence = ``frequency / total_interactions``.

    Parameters
    ----------
    interactions:
        Stored interactions to analyse.
    min_frequency:
        Minimum number of distinct queries a topic must appear in (default 2).

    Returns
    -------
    list[MemoryPattern]:
        Patterns sorted by frequency descending.  Empty if *interactions* is
        empty or no topic meets *min_frequency*.
    """
    if not interactions:
        return []

    topic_to_ids: dict[str, list[str]] = {}
    for interaction in interactions:
        tokens = set(_tokenize(interaction.query))
        for token in tokens:
            topic_to_ids.setdefault(token, []).append(interaction.interaction_id)

    total = len(interactions)
    patterns: list[MemoryPattern] = []
    for topic, ids in topic_to_ids.items():
        freq = len(ids)
        if freq < min_frequency:
            continue
        pattern_id = sha256(topic.encode()).hexdigest()[:16]
        patterns.append(
            MemoryPattern(
                pattern_id=pattern_id,
                description=f"Recurring topic: '{topic}' (appears in {freq} interactions)",
                frequency=freq,
                example_ids=list(dict.fromkeys(ids)),  # dedup, preserve order
                confidence=min(1.0, freq / total),
            )
        )

    patterns.sort(key=lambda p: p.frequency, reverse=True)
    return patterns
