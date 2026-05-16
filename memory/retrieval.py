"""
Memory retrieval — keyword-overlap scoring for prior interactions and summaries.

Scoring uses Jaccard similarity between the tokenised query and the tokenised
content of each stored item (query + response text for interactions; summary
text + topics for summaries).  Stop words and very short tokens are excluded.
"""

from __future__ import annotations

import re

from .models import Interaction, MemorySummary
from .store import MemoryStore

_STOP_WORDS: frozenset[str] = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "could should may might shall can must to of in for on with at by from as or "
    "and but not this that it its we you he she they them their there here i me my "
    "what how who when where which why".split()
)


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    return {t for t in tokens if t not in _STOP_WORDS and len(t) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def retrieve_interactions(
    store: MemoryStore,
    query_text: str,
    top_k: int = 5,
) -> list[tuple[Interaction, float]]:
    """Return the *top_k* stored interactions most similar to *query_text*.

    Similarity is Jaccard overlap between the query token set and the combined
    token set of each interaction's ``query`` + ``response`` text.  Items with
    zero overlap are excluded.

    Parameters
    ----------
    store:
        The :class:`~memory.store.MemoryStore` to search.
    query_text:
        Natural language query.
    top_k:
        Maximum number of results to return (default 5).
    """
    q_tokens = _tokenize(query_text)
    results: list[tuple[Interaction, float]] = []
    for interaction in store.get_all_interactions():
        text = f"{interaction.query} {interaction.response}"
        score = _jaccard(q_tokens, _tokenize(text))
        if score > 0.0:
            results.append((interaction, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def retrieve_summaries(
    store: MemoryStore,
    query_text: str,
    top_k: int = 5,
) -> list[tuple[MemorySummary, float]]:
    """Return the *top_k* stored summaries most similar to *query_text*.

    Similarity is Jaccard overlap between the query token set and the combined
    token set of each summary's ``summary_text`` + ``key_topics``.  Items with
    zero overlap are excluded.

    Parameters
    ----------
    store:
        The :class:`~memory.store.MemoryStore` to search.
    query_text:
        Natural language query.
    top_k:
        Maximum number of results to return (default 5).
    """
    q_tokens = _tokenize(query_text)
    results: list[tuple[MemorySummary, float]] = []
    for summary in store.get_all_summaries():
        text = f"{summary.summary_text} {' '.join(summary.key_topics)}"
        score = _jaccard(q_tokens, _tokenize(text))
        if score > 0.0:
            results.append((summary, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]
