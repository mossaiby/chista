"""
Sentence-Transformers embedding model wrapper — Phase 9: Embedding Layer.

``SentenceTransformerModel`` wraps the ``sentence_transformers`` library to
provide neural embeddings from locally cached HuggingFace models.

The import of ``sentence_transformers`` is deferred to first use so that the
rest of the package remains functional when the library is not installed.

Usage example
~~~~~~~~~~~~~
::

    model = SentenceTransformerModel("all-MiniLM-L6-v2")
    vec = model.embed("The quick brown fox")

Note: embeddings are auxiliary signals only and must never replace the
symbolic memory (see PLAN.md, Phase 9).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .models import EmbeddingRecord

if TYPE_CHECKING:
    # Only imported for type-checking; the real import is deferred.
    import sentence_transformers  # noqa: F401


class SentenceTransformerModel:
    """Neural embedding model backed by ``sentence_transformers``.

    Parameters
    ----------
    model_name:
        Name of the HuggingFace model to use (e.g. ``"all-MiniLM-L6-v2"``).
    device:
        Torch device string (``"cpu"`` or ``"cuda"``).  Defaults to ``"cpu"``.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None
        # dimension is resolved lazily on first embed
        self._dimension: int | None = None

    @property
    def model_id(self) -> str:
        return f"sentence-transformer:{self._model_name}"

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load()
        assert self._dimension is not None
        return self._dimension

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Lazily load the sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self._model = SentenceTransformer(self._model_name, device=self._device)
        # Probe the output dimension
        probe = self._model.encode(["probe"], convert_to_numpy=True)
        self._dimension = int(probe.shape[1])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """Return a 1-D ``float32`` embedding vector.

        Parameters
        ----------
        text:
            Input text.

        Returns
        -------
        np.ndarray
            Shape ``(dimension,)``, dtype ``float32``.
        """
        if self._model is None:
            self._load()
        result: np.ndarray = self._model.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True
        )
        return result[0].astype(np.float32)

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
        if self._model is None:
            self._load()
        result: np.ndarray = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return result.astype(np.float32)

    def embed_record(
        self,
        text: str,
        source_id: str,
        source_type: str,
        metadata: dict | None = None,
    ) -> EmbeddingRecord:
        """Embed *text* and return an :class:`~embeddings.models.EmbeddingRecord`.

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
