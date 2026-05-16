"""
Data model for Phase 9 — Embedding Layer.

Classes
-------
EmbeddingRecord     — an embedding vector paired with its source and metadata
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EmbeddingRecord:
    """An embedding vector paired with its source identifier and metadata.

    Attributes
    ----------
    source_id:
        Identifier of the object that was embedded (chunk ID, process ID, etc.).
    source_type:
        Category of the embedded object: ``"chunk"``, ``"process"``,
        ``"pattern"``, or ``"neighborhood"``.
    vector:
        The embedding as a 1-D ``float32`` NumPy array of length ``dimension``.
    model_id:
        Identifier of the model that produced the embedding.
    metadata:
        Optional arbitrary metadata (provenance, timestamps, etc.).
    """

    source_id: str
    source_type: str            # "chunk" | "process" | "pattern" | "neighborhood"
    vector: np.ndarray
    model_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
