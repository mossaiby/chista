"""
HybridRetrievalEngine — Phase 10: Hybrid Retrieval Engine.

``HybridRetrievalEngine`` satisfies the :class:`~retrieval.RetrievalEngine`
protocol and orchestrates all four search modalities:

* **symbolic**  — keyword search over the property hypergraph.
* **semantic**  — embedding nearest-neighbour search via FAISS.
* **process**   — keyword search over process nodes.
* **analogy**   — structural analogy search via ``patterns.find_analogies``.

Any component can be omitted (``None``); the engine silently skips that
modality.  ``decompose`` returns one sub-query per active query type.
"""

from __future__ import annotations

from .analogy_search import analogy_search
from .merger import DEFAULT_WEIGHTS, merge_results, rank_results
from .models import Query, RetrievalResult
from .process_search import process_search
from .semantic import semantic_search
from .symbolic import symbolic_search


class HybridRetrievalEngine:
    """Hybrid retrieval engine combining symbolic and neural search.

    Parameters
    ----------
    graph_store:
        :class:`~graphs.PropertyHypergraphStore` for symbolic search.
        Pass ``None`` to skip this modality.
    embedding_index:
        :class:`~embeddings.FaissIndex` for semantic search.
        Pass ``None`` to skip this modality.
    embedding_model:
        :class:`~embeddings.EmbeddingModel` used to embed query text.
        Pass ``None`` to skip semantic search even if an index is provided.
    process_graph:
        :class:`~processes.ProcessGraph` for process and analogy search.
        Pass ``None`` to skip both modalities.
    weights:
        Per-modality score weights for result merging.
        Defaults to :data:`~retrieval.merger.DEFAULT_WEIGHTS`.
    """

    def __init__(
        self,
        graph_store: object = None,
        embedding_index: object = None,
        embedding_model: object = None,
        process_graph: object = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self._graph_store = graph_store
        self._embedding_index = embedding_index
        self._embedding_model = embedding_model
        self._process_graph = process_graph
        self._weights = weights or DEFAULT_WEIGHTS

    # ------------------------------------------------------------------
    # RetrievalEngine protocol
    # ------------------------------------------------------------------

    def decompose(self, query: Query) -> list[Query]:
        """Return one modality-specific sub-query per active query type.

        Each sub-query shares the same text and filters as *query* but has
        ``query_types`` restricted to a single modality.
        """
        return [
            Query(
                query_id=f"{query.query_id}:{qtype}",
                text=query.text,
                query_types=[qtype],
                filters=dict(query.filters),
                top_k=query.top_k,
                min_confidence=query.min_confidence,
            )
            for qtype in query.query_types
        ]

    def search(self, query: Query) -> list[RetrievalResult]:
        """Execute *query* across all available, active modalities.

        Modalities not configured (``None`` components) are silently skipped.

        Returns
        -------
        list[RetrievalResult]
            Merged and ranked results, capped at ``query.top_k``.
        """
        active = set(query.query_types)
        result_groups: dict[str, list[RetrievalResult]] = {}

        if "symbolic" in active and self._graph_store is not None:
            result_groups["symbolic"] = symbolic_search(self._graph_store, query)

        if (
            "semantic" in active
            and self._embedding_index is not None
            and self._embedding_model is not None
        ):
            result_groups["semantic"] = semantic_search(
                self._embedding_index, self._embedding_model, query
            )

        if "process" in active and self._process_graph is not None:
            result_groups["process"] = process_search(self._process_graph, query)

        if "analogy" in active and self._process_graph is not None:
            result_groups["analogy"] = analogy_search(self._process_graph, query)

        if not result_groups:
            return []

        return merge_results(result_groups, query, self._weights)

    def rank(
        self,
        results: list[RetrievalResult],
        query: Query,
    ) -> list[RetrievalResult]:
        """Re-rank an existing result list using confidence and provenance.

        This is useful for re-ranking results that were produced externally or
        that need a second pass after modality-specific filtering.
        """
        return rank_results(results, query)
