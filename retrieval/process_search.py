"""
Process search — Phase 10: Hybrid Retrieval Engine.

``process_search`` retrieves :class:`~processes.ProcessNode` objects from a
:class:`~processes.ProcessGraph` by computing a Jaccard keyword-overlap
between the query text and the encoded process text
(:func:`~embeddings.encode_process`).

Scoring
-------
*score* = Jaccard(query_keywords, process_keywords) × process.confidence
"""

from __future__ import annotations

import re

from embeddings import encode_process

from .models import Query, RetrievalResult


def _jaccard(text_a: str, text_b: str) -> float:
    """Token-level Jaccard similarity between two strings."""
    kw_a = set(re.findall(r"\w+", text_a.lower()))
    kw_b = set(re.findall(r"\w+", text_b.lower()))
    if not kw_a and not kw_b:
        return 1.0
    if not kw_a or not kw_b:
        return 0.0
    return len(kw_a & kw_b) / len(kw_a | kw_b)


def process_search(
    graph: object,
    query: Query,
) -> list[RetrievalResult]:
    """Return processes from *graph* that match the query text.

    Parameters
    ----------
    graph:
        A :class:`~processes.ProcessGraph` that exposes
        ``get_all_processes() -> list[ProcessNode]``.
    query:
        The :class:`~retrieval.models.Query` to execute.

    Returns
    -------
    list[RetrievalResult]
        Results sorted by score descending, capped at ``query.top_k``.
    """
    processes = graph.get_all_processes()
    results: list[RetrievalResult] = []

    for process in processes:
        if process.confidence < query.min_confidence:
            continue

        process_text = encode_process(process)
        score = _jaccard(query.text, process_text) * process.confidence
        if score <= 0.0:
            continue

        results.append(
            RetrievalResult(
                result_id=process.process_id,
                content={
                    "process_id": process.process_id,
                    "name": process.name,
                    "process_type": str(process.process_type),
                    "confidence": process.confidence,
                },
                score=score,
                retrieval_type="process",
                provenance=dict(process.provenance),
                confidence=process.confidence,
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results[: query.top_k]
