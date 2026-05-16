"""
Symbolic graph search — Phase 10: Hybrid Retrieval Engine.

``symbolic_search`` scans every node in a :class:`~graphs.PropertyHypergraphStore`
for keyword matches against the query text, optionally filtered by ``node_type``.

Scoring
-------
*score* = (number of matched keywords / total keywords) × node.confidence

If the query text is empty the function returns an empty list.  Nodes whose
``confidence`` is below ``query.min_confidence`` are excluded.
"""

from __future__ import annotations

import re

from graphs import PropertyHypergraphStore

from .models import Query, RetrievalResult


def _keywords(text: str) -> list[str]:
    """Extract lowercase words of length ≥ 3 from *text*."""
    return [w.lower() for w in re.findall(r"\w+", text) if len(w) >= 3]


def symbolic_search(
    store: PropertyHypergraphStore,
    query: Query,
) -> list[RetrievalResult]:
    """Return graph nodes that match the query keywords.

    Parameters
    ----------
    store:
        The :class:`~graphs.PropertyHypergraphStore` to search.
    query:
        The :class:`~retrieval.models.Query` to execute.

    Returns
    -------
    list[RetrievalResult]
        Results sorted by score descending, capped at ``query.top_k``.
    """
    keywords = _keywords(query.text)
    if not keywords:
        return []

    node_type_filter: str | None = query.filters.get("node_type")
    all_nodes = store.query({"node_type": node_type_filter} if node_type_filter else {})

    results: list[RetrievalResult] = []
    for node in all_nodes:
        if node.confidence < query.min_confidence:
            continue

        # Build a searchable text blob from node_type + all property values
        text_parts: list[str] = [node.node_type]
        for v in node.properties.values():
            text_parts.append(str(v).lower())
        blob = " ".join(text_parts)

        matches = sum(1 for kw in keywords if kw in blob)
        if matches == 0:
            continue

        score = (matches / len(keywords)) * node.confidence
        results.append(
            RetrievalResult(
                result_id=node.node_id,
                content={
                    "node_id": node.node_id,
                    "node_type": node.node_type,
                    "properties": dict(node.properties),
                },
                score=score,
                retrieval_type="symbolic",
                provenance=dict(node.provenance),
                confidence=node.confidence,
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results[: query.top_k]
