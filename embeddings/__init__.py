"""
Embeddings module — local embedding models and FAISS vector index wrappers.

Public interface:
    EmbeddingRecord — a stored embedding with its source identifier
    EmbeddingModel  — protocol for local text embedding models
    VectorIndex     — protocol for approximate nearest-neighbour indices
    EmbeddingError  — raised on embedding or index failures

Note: embeddings are auxiliary retrieval signals only.  They must never
replace symbolic memory (see PLAN.md, Phase 9).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class EmbeddingRecord:
    """An embedding vector paired with its source identifier and metadata."""

    source_id: str
    source_type: str          # "chunk" | "process" | "pattern" | "neighborhood"
    vector: np.ndarray
    model_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


@runtime_checkable
class EmbeddingModel(Protocol):
    """Protocol for local text embedding models."""

    model_id: str
    dimension: int

    def embed(self, text: str) -> np.ndarray:
        """Return a 1-D float32 embedding vector for *text*."""
        ...

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return a 2-D float32 array of shape ``(len(texts), dimension)``."""
        ...


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol for FAISS-backed approximate nearest-neighbour indices."""

    def add(self, records: list[EmbeddingRecord]) -> None:
        """Add *records* to the index."""
        ...

    def search(
        self, query: np.ndarray, top_k: int = 10
    ) -> list[tuple[str, float]]:
        """Return ``(source_id, distance)`` pairs for the *top_k* nearest neighbours."""
        ...

    def remove(self, source_ids: list[str]) -> None:
        """Remove vectors associated with *source_ids* from the index."""
        ...

    def save(self, path: str) -> None:
        """Persist the index to *path*."""
        ...

    def load(self, path: str) -> None:
        """Restore the index from *path*."""
        ...


class EmbeddingError(Exception):
    """Raised when an embedding or index operation fails."""


__all__ = ["EmbeddingRecord", "EmbeddingModel", "VectorIndex", "EmbeddingError"]
