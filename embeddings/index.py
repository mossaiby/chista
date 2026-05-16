"""
FAISS-backed vector index — Phase 9: Embedding Layer.

``FaissIndex`` provides approximate nearest-neighbour search using a
``faiss.IndexFlatL2`` (Euclidean) or ``faiss.IndexFlatIP`` (inner-product /
cosine for normalised vectors) backend.

Because FAISS ``IndexFlat`` does not support in-place deletion, ``remove()``
rebuilds the underlying index from the retained records, keeping the logical
interface clean at a modest rebuild cost.

Persistence is handled via ``faiss.write_index`` / ``faiss.read_index`` for
the FAISS data, combined with a plain-Python metadata file so that
``source_id`` mappings survive a round-trip.
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Any

import faiss
import numpy as np

from .models import EmbeddingRecord


class FaissIndex:
    """FAISS-backed vector index implementing the ``VectorIndex`` protocol.

    Parameters
    ----------
    dimension:
        Dimensionality of the stored vectors.  Every record added to the index
        must have a vector of exactly this length.
    metric:
        Distance metric:

        * ``"l2"`` *(default)* — Euclidean (L2) distance.
        * ``"cosine"`` — cosine distance (input vectors are L2-normalised
          internally before storage and search).
    """

    def __init__(self, dimension: int, metric: str = "l2") -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be > 0, got {dimension}")
        if metric not in ("l2", "cosine"):
            raise ValueError(f"metric must be 'l2' or 'cosine', got '{metric}'")

        self._dim = dimension
        self._metric = metric
        self._index: faiss.Index = self._make_index()

        # Ordered list of source_ids parallel to FAISS internal row indices
        self._ids: list[str] = []
        # Full record store keyed by source_id (last write wins on duplicate)
        self._records: dict[str, EmbeddingRecord] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_index(self) -> faiss.Index:
        if self._metric == "cosine":
            return faiss.IndexFlatIP(self._dim)
        return faiss.IndexFlatL2(self._dim)

    def _prepare_vector(self, vec: np.ndarray) -> np.ndarray:
        """Cast to float32, ensure shape (1, dim), optionally L2-normalise."""
        v = vec.astype(np.float32).reshape(1, self._dim)
        if self._metric == "cosine":
            faiss.normalize_L2(v)
        return v

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def total(self) -> int:
        """Number of vectors currently stored in the index."""
        return self._index.ntotal

    @property
    def metric(self) -> str:
        """Distance metric used by this index: ``"l2"`` or ``"cosine"``."""
        return self._metric

    def add(self, records: list[EmbeddingRecord]) -> None:
        """Add *records* to the index.

        Vectors must have shape ``(dimension,)``.  Adding a record whose
        ``source_id`` already exists appends a new entry (the old one is *not*
        removed automatically); call :meth:`remove` first if deduplication is
        needed.

        Parameters
        ----------
        records:
            List of :class:`~embeddings.models.EmbeddingRecord` objects.

        Raises
        ------
        EmbeddingError
            If any vector has the wrong dimension.
        """
        from .models import EmbeddingRecord as _ER  # local import to avoid circular ref

        if not records:
            return

        from embeddings import EmbeddingError  # type: ignore[attr-defined]

        for rec in records:
            if rec.vector.shape[-1] != self._dim:
                raise EmbeddingError(
                    f"Vector dimension mismatch: expected {self._dim}, "
                    f"got {rec.vector.shape[-1]} for source_id='{rec.source_id}'"
                )
            mat = self._prepare_vector(rec.vector)
            self._index.add(mat)
            self._ids.append(rec.source_id)
            self._records[rec.source_id] = rec

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Return the *top_k* nearest neighbours for *query*.

        Parameters
        ----------
        query:
            Query vector of shape ``(dimension,)`` or ``(1, dimension)``.
        top_k:
            Maximum number of results to return.

        Returns
        -------
        list of (source_id, distance) pairs
            Sorted by ascending distance (L2) or descending score (cosine).
            May contain fewer than *top_k* entries if the index is small.
        """
        if self._index.ntotal == 0:
            return []
        k = min(top_k, self._index.ntotal)
        q = self._prepare_vector(query)
        distances, indices = self._index.search(q, k)

        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            source_id = self._ids[int(idx)]
            results.append((source_id, float(dist)))
        return results

    def remove(self, source_ids: list[str]) -> None:
        """Remove all vectors associated with *source_ids* from the index.

        Because ``IndexFlat`` does not support in-place deletion, this method
        rebuilds the index from the retained records.

        Parameters
        ----------
        source_ids:
            List of source IDs to remove.
        """
        to_remove = set(source_ids)
        if not to_remove:
            return

        # Collect retained records in insertion order (no duplicates by sid)
        seen: set[str] = set()
        retained: list[EmbeddingRecord] = []
        for sid in self._ids:
            if sid in to_remove:
                continue
            if sid not in seen:
                seen.add(sid)
                if sid in self._records:
                    retained.append(self._records[sid])

        # Rebuild
        self._index = self._make_index()
        self._ids = []
        for sid in to_remove:
            self._records.pop(sid, None)

        if retained:
            mat = np.stack(
                [self._prepare_vector(r.vector).reshape(self._dim) for r in retained]
            ).astype(np.float32)
            if self._metric == "cosine":
                faiss.normalize_L2(mat)
            self._index.add(mat)
            self._ids = [r.source_id for r in retained]

    def save(self, path: str) -> None:
        """Persist the index to *path*.

        Two files are written:
        * ``{path}.faiss`` — the FAISS index binary.
        * ``{path}.meta`` — a pickle of ``_ids``, ``_records``, ``_metric``,
          ``_dim``.

        Parameters
        ----------
        path:
            Base file path (without extension).
        """
        faiss.write_index(self._index, f"{path}.faiss")
        meta: dict[str, Any] = {
            "ids": self._ids,
            "records": self._records,
            "metric": self._metric,
            "dim": self._dim,
        }
        with open(f"{path}.meta", "wb") as fh:
            pickle.dump(meta, fh)

    def load(self, path: str) -> None:
        """Restore the index from *path*.

        Parameters
        ----------
        path:
            Base file path (without extension), matching what was used in
            :meth:`save`.

        Raises
        ------
        FileNotFoundError
            If either ``{path}.faiss`` or ``{path}.meta`` does not exist.
        """
        faiss_path = f"{path}.faiss"
        meta_path = f"{path}.meta"
        if not os.path.exists(faiss_path):
            raise FileNotFoundError(f"FAISS index file not found: {faiss_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Index metadata file not found: {meta_path}")

        self._index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as fh:
            meta: dict[str, Any] = pickle.load(fh)
        self._ids = meta["ids"]
        self._records = meta["records"]
        self._metric = meta["metric"]
        self._dim = meta["dim"]
