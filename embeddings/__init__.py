"""
Embeddings package — Phase 9: Embedding Layer.

Embeddings are *auxiliary retrieval signals only* and must never replace
symbolic memory (see PLAN.md, Phase 9).

Public surface
--------------
Data model:
    EmbeddingRecord         — embedding vector paired with source metadata

Local models:
    HashEmbeddingModel      — deterministic hash-projection model (no downloads)
    SentenceTransformerModel — neural model wrapper (requires sentence-transformers)

FAISS index:
    FaissIndex              — FAISS-backed ANN index implementing VectorIndex

Encoders:
    encode_chunk            — text representation of a Chunk
    encode_process          — text representation of a ProcessNode
    encode_pattern          — text representation of a Motif
    encode_neighborhood     — text representation of a graph k-hop neighbourhood

Protocols / errors (interface contract):
    EmbeddingModel          — protocol for embedding model implementations
    VectorIndex             — protocol for ANN index implementations
    EmbeddingError          — raised on embedding or index failures
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from .encoders import encode_chunk, encode_neighborhood, encode_pattern, encode_process
from .hash_model import HashEmbeddingModel
from .index import FaissIndex
from .models import EmbeddingRecord
from .sentence_model import SentenceTransformerModel


class EmbeddingError(Exception):
    """Raised when an embedding or index operation fails."""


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


__all__ = [
    # Data model
    "EmbeddingRecord",
    # Models
    "HashEmbeddingModel",
    "SentenceTransformerModel",
    # Index
    "FaissIndex",
    # Encoders
    "encode_chunk",
    "encode_process",
    "encode_pattern",
    "encode_neighborhood",
    # Protocols / errors
    "EmbeddingModel",
    "VectorIndex",
    "EmbeddingError",
]


__all__ = ["EmbeddingRecord", "EmbeddingModel", "VectorIndex", "EmbeddingError"]
