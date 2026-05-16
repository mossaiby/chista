"""
Hash-based local embedding model — Phase 9: Embedding Layer.

``HashEmbeddingModel`` produces deterministic, L2-normalised embeddings
using the random-feature hashing trick.  It requires no external downloads,
making it suitable for testing, cold-start scenarios, and offline deployment.

Algorithm
~~~~~~~~~
1. Tokenise text (lowercase word tokens).
2. For each token, look up a deterministic unit vector in a pre-computed
   random-projection table (seeded from *seed*) using::

       index = SHA-256(token)[:8] mod table_size

3. Sum all token vectors.
4. L2-normalise the result.

Similarity properties
~~~~~~~~~~~~~~~~~~~~~
* Identical texts → cosine similarity ≈ 1.0.
* Texts sharing many words → higher cosine similarity.
* Completely disjoint vocabulary → near-zero cosine similarity.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from .models import EmbeddingRecord


class HashEmbeddingModel:
    """Deterministic hash-projection embedding model.

    Parameters
    ----------
    dimension:
        Dimensionality of the output vectors (default 128).
    seed:
        Random seed used to build the projection table (default 42).
    """

    def __init__(self, dimension: int = 128, seed: int = 42) -> None:
        self.model_id = f"hash-{dimension}-seed{seed}"
        self.dimension = dimension

        rng = np.random.default_rng(seed)
        self._table_size = 65536
        # Build a table of unit vectors: shape (table_size, dimension)
        table = rng.standard_normal((self._table_size, dimension)).astype(np.float32)
        norms = np.linalg.norm(table, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._table: np.ndarray = table / norms

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _token_index(self, token: str) -> int:
        return int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % self._table_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """Return a 1-D ``float32`` unit-norm vector of length ``dimension``.

        Parameters
        ----------
        text:
            Input text string.

        Returns
        -------
        np.ndarray
            Shape ``(dimension,)``, dtype ``float32``.  Returns a zero vector
            for empty or whitespace-only input.
        """
        tokens = self._tokenize(text)
        if not tokens:
            return np.zeros(self.dimension, dtype=np.float32)

        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in tokens:
            vec += self._table[self._token_index(token)]

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return a 2-D ``float32`` array of shape ``(len(texts), dimension)``.

        Parameters
        ----------
        texts:
            List of input strings.

        Returns
        -------
        np.ndarray
            Shape ``(N, dimension)``, dtype ``float32``.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack([self.embed(t) for t in texts], axis=0)

    def embed_record(
        self,
        text: str,
        source_id: str,
        source_type: str,
        metadata: dict | None = None,
    ) -> EmbeddingRecord:
        """Embed *text* and wrap the result in an :class:`~embeddings.models.EmbeddingRecord`.

        Parameters
        ----------
        text:
            Text to embed.
        source_id:
            Identifier of the originating object.
        source_type:
            Category: ``"chunk"``, ``"process"``, ``"pattern"``, or ``"neighborhood"``.
        metadata:
            Optional metadata dict.

        Returns
        -------
        EmbeddingRecord
        """
        return EmbeddingRecord(
            source_id=source_id,
            source_type=source_type,
            vector=self.embed(text),
            model_id=self.model_id,
            metadata=metadata or {},
        )
