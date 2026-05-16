"""
Retrieval package — Phase 10: Hybrid Retrieval Engine.

Public surface
--------------
Data models:
    Query             — structured retrieval query with modality hints
    RetrievalResult   — single ranked result with score and provenance

Search functions (one per modality):
    symbolic_search   — keyword search over the property hypergraph
    semantic_search   — embedding nearest-neighbour search via FAISS
    process_search    — keyword search over process nodes
    analogy_search    — structural analogy search via find_analogies

Merging:
    merge_results     — combine modality result lists with weighted scores
    rank_results      — re-rank a flat list by confidence and provenance
    DEFAULT_WEIGHTS   — default per-modality weight dict

Engine:
    HybridRetrievalEngine — implements RetrievalEngine protocol

Protocol / error:
    RetrievalEngine   — structural subtyping protocol
    RetrievalError    — raised on retrieval failures
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .analogy_search import analogy_search
from .engine import HybridRetrievalEngine
from .merger import DEFAULT_WEIGHTS, merge_results, rank_results
from .models import Query, RetrievalResult
from .process_search import process_search
from .semantic import semantic_search
from .symbolic import symbolic_search


class RetrievalError(Exception):
    """Raised when retrieval fails."""


@runtime_checkable
class RetrievalEngine(Protocol):
    """Protocol for hybrid retrieval implementations.

    Any object that provides ``search``, ``rank``, and ``decompose`` with
    matching signatures satisfies this protocol at runtime.
    """

    def search(self, query: Query) -> list[RetrievalResult]:
        """Execute *query* across all active modalities and return results."""
        ...

    def rank(
        self,
        results: list[RetrievalResult],
        query: Query,
    ) -> list[RetrievalResult]:
        """Re-rank *results* using confidence, provenance, and structural similarity."""
        ...

    def decompose(self, query: Query) -> list[Query]:
        """Break a composite query into modality-specific sub-queries."""
        ...


__all__ = [
    # data models
    "Query",
    "RetrievalResult",
    # search functions
    "symbolic_search",
    "semantic_search",
    "process_search",
    "analogy_search",
    # merging
    "merge_results",
    "rank_results",
    "DEFAULT_WEIGHTS",
    # engine
    "HybridRetrievalEngine",
    # protocol / error
    "RetrievalEngine",
    "RetrievalError",
]
