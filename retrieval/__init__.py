"""
Retrieval module — hybrid symbolic/neural retrieval engine.

Public interface:
    Query           — a decomposed retrieval query with type hints
    RetrievalResult — a single ranked result with provenance and score
    RetrievalEngine — protocol for hybrid retrieval implementations
    RetrievalError  — raised on retrieval failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Query:
    """A structured retrieval query supporting multiple search modalities."""

    query_id: str
    text: str
    query_types: list[str] = field(
        default_factory=lambda: ["symbolic", "semantic", "process", "pattern"]
    )
    filters: dict[str, Any] = field(default_factory=dict)
    top_k: int = 10
    min_confidence: float = 0.0


@dataclass
class RetrievalResult:
    """A single result returned by the retrieval engine."""

    result_id: str
    content: dict[str, Any]
    score: float                # merged relevance score [0, 1]
    retrieval_type: str         # which modality produced this result
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0


class RetrievalError(Exception):
    """Raised when retrieval fails."""


@runtime_checkable
class RetrievalEngine(Protocol):
    """Protocol for hybrid retrieval implementations."""

    def search(self, query: Query) -> list[RetrievalResult]:
        """Execute *query* across all active modalities and return raw results."""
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


__all__ = ["Query", "RetrievalResult", "RetrievalEngine", "RetrievalError"]
