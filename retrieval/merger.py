"""
Result merging and re-ranking — Phase 10: Hybrid Retrieval Engine.

Merging strategy
----------------
1. Each modality contributes a list of :class:`~retrieval.models.RetrievalResult`.
2. Each result's raw score is multiplied by its modality weight.
3. When the same ``result_id`` appears in multiple modalities, the entry
   with the **highest weighted score** is kept (best-of-modality dedup).
4. The merged list is passed to :func:`rank_results` for final ordering.

Ranking strategy
----------------
Final rank score = ``weighted_score × confidence + provenance_boost``

where ``provenance_boost = 0.02`` if the result carries non-empty provenance
metadata, otherwise 0.  This rewards structurally grounded results.

Results whose ``confidence`` is below ``query.min_confidence`` are dropped
before sorting.
"""

from __future__ import annotations

from .models import Query, RetrievalResult

# Default per-modality weights used when the caller supplies none.
DEFAULT_WEIGHTS: dict[str, float] = {
    "symbolic": 0.40,
    "semantic": 0.30,
    "process": 0.20,
    "analogy": 0.10,
}


def merge_results(
    result_groups: dict[str, list[RetrievalResult]],
    query: Query,
    weights: dict[str, float] | None = None,
) -> list[RetrievalResult]:
    """Merge results from multiple modalities into a single ranked list.

    Parameters
    ----------
    result_groups:
        Mapping of modality name → result list.
    query:
        The original :class:`~retrieval.models.Query`; used for ``top_k``
        and ``min_confidence``.
    weights:
        Per-modality weights.  Defaults to :data:`DEFAULT_WEIGHTS`; any
        modality absent from the dict defaults to ``0.25``.

    Returns
    -------
    list[RetrievalResult]
        Merged, ranked, and capped list of at most ``query.top_k`` results.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    # Best-of-modality deduplication keyed by result_id
    merged: dict[str, RetrievalResult] = {}
    for modality, results in result_groups.items():
        w = weights.get(modality, 0.25)
        for result in results:
            weighted_score = result.score * w
            existing = merged.get(result.result_id)
            if existing is None or weighted_score > existing.score:
                merged[result.result_id] = RetrievalResult(
                    result_id=result.result_id,
                    content=result.content,
                    score=weighted_score,
                    retrieval_type=result.retrieval_type,
                    provenance=result.provenance,
                    confidence=result.confidence,
                )

    return rank_results(list(merged.values()), query)


def rank_results(
    results: list[RetrievalResult],
    query: Query,
) -> list[RetrievalResult]:
    """Re-rank *results* by confidence-weighted score and provenance quality.

    Parameters
    ----------
    results:
        Flat list of results to rank.
    query:
        Used for ``min_confidence`` filtering and ``top_k`` capping.

    Returns
    -------
    list[RetrievalResult]
        Filtered, sorted, and capped list.
    """
    def _rank_key(r: RetrievalResult) -> float:
        provenance_boost = 0.02 if r.provenance else 0.0
        return r.score * r.confidence + provenance_boost

    filtered = [r for r in results if r.confidence >= query.min_confidence]
    filtered.sort(key=_rank_key, reverse=True)
    return filtered[: query.top_k]
