"""
Semantic (embedding) search — Phase 10: Hybrid Retrieval Engine.

``semantic_search`` embeds the query text with the supplied model, then
performs an approximate nearest-neighbour lookup in the :class:`~embeddings.FaissIndex`.

Score conversion
----------------
* **L2** index — FAISS returns squared Euclidean distance.  Score is
  ``1 / (1 + sqrt(distance))``, mapping *distance 0* → 1.0.
* **Cosine** index — FAISS returns the inner product of L2-normalised
  vectors, which equals the cosine similarity ∈ ``[−1, 1]``.  Score is
  clamped to ``[0, 1]``.
"""

from __future__ import annotations

import math

import numpy as np

from .models import Query, RetrievalResult


def semantic_search(
    index: object,
    model: object,
    query: Query,
) -> list[RetrievalResult]:
    """Search the embedding index for records similar to ``query.text``.

    Parameters
    ----------
    index:
        A :class:`~embeddings.FaissIndex` (or any object satisfying the
        ``VectorIndex`` protocol with a ``metric`` attribute).
    model:
        An :class:`~embeddings.EmbeddingModel` used to embed the query text.
    query:
        The :class:`~retrieval.models.Query` to execute.

    Returns
    -------
    list[RetrievalResult]
        Results sorted by score descending, capped at ``query.top_k``.
    """
    query_vec: np.ndarray = model.embed(query.text)
    raw = index.search(query_vec, top_k=query.top_k)

    is_cosine = getattr(index, "metric", "l2") == "cosine"

    results: list[RetrievalResult] = []
    for source_id, distance in raw:
        if is_cosine:
            # Inner-product ∈ [−1, 1] for unit vectors → normalise to [0, 1]
            score = max(0.0, min(1.0, float(distance)))
        else:
            # Squared L2 distance → similarity
            score = 1.0 / (1.0 + math.sqrt(max(0.0, float(distance))))

        if score < query.min_confidence:
            continue

        results.append(
            RetrievalResult(
                result_id=source_id,
                content={"source_id": source_id},
                score=score,
                retrieval_type="semantic",
                confidence=score,
            )
        )

    return results
