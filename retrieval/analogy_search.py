"""
Pattern analogy search — Phase 10: Hybrid Retrieval Engine.

``analogy_search`` delegates to :func:`patterns.find_analogies` to locate
processes that are *structurally* analogous to a nominated source process.

The source process is identified via ``query.filters["source_process_id"]``.
If this key is absent the function returns an empty list (no analogy search
can be performed without a source).

Scoring
-------
Each :class:`~patterns.AnalogicalMapping` contributes a result whose score
equals its ``structural_similarity``, scaled by ``confidence``.
"""

from __future__ import annotations

from patterns import find_analogies

from .models import Query, RetrievalResult


def analogy_search(
    graph: object,
    query: Query,
) -> list[RetrievalResult]:
    """Search for processes structurally analogous to the source process.

    Parameters
    ----------
    graph:
        A :class:`~processes.ProcessGraph` used by
        :func:`~patterns.find_analogies`.
    query:
        The :class:`~retrieval.models.Query` to execute.  Must contain
        ``query.filters["source_process_id"]`` to activate this modality.

    Returns
    -------
    list[RetrievalResult]
        Results sorted by score descending, capped at ``query.top_k``.
        Returns ``[]`` when ``source_process_id`` is not in the filters.
    """
    source_id: str | None = query.filters.get("source_process_id")
    if not source_id:
        return []

    analogies = find_analogies(
        source_id,
        graph,
        top_k=query.top_k,
        min_similarity=query.min_confidence,
    )

    results: list[RetrievalResult] = []
    for mapping in analogies:
        score = mapping.structural_similarity * mapping.confidence
        results.append(
            RetrievalResult(
                result_id=mapping.target_id,
                content={
                    "source_id": mapping.source_id,
                    "target_id": mapping.target_id,
                    "structural_similarity": mapping.structural_similarity,
                    "node_mapping": mapping.node_mapping,
                    "explanation": mapping.explanation,
                },
                score=score,
                retrieval_type="analogy",
                confidence=mapping.confidence,
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    return results[: query.top_k]
