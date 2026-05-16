"""
Data models for the Hybrid Retrieval Engine (Phase 10).

These are the canonical definitions; ``retrieval/__init__.py`` re-exports
them as the public surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Query:
    """A structured retrieval query supporting multiple search modalities.

    Parameters
    ----------
    query_id:
        Unique identifier for this query (used to correlate sub-queries).
    text:
        Natural language query string.
    query_types:
        Which search modalities to activate.  Supported values:
        ``"symbolic"``, ``"semantic"``, ``"process"``, ``"analogy"``.
    filters:
        Modality-specific filter hints.  Recognised keys:

        * ``"node_type"``         — restrict symbolic search to this node type.
        * ``"source_process_id"`` — source process for analogy search.
    top_k:
        Maximum results to return per modality (and from the merged list).
    min_confidence:
        Minimum confidence threshold; results below this are discarded.
    """

    query_id: str
    text: str
    query_types: list[str] = field(
        default_factory=lambda: ["symbolic", "semantic", "process", "analogy"]
    )
    filters: dict[str, Any] = field(default_factory=dict)
    top_k: int = 10
    min_confidence: float = 0.0


@dataclass
class RetrievalResult:
    """A single ranked result produced by one retrieval modality.

    Parameters
    ----------
    result_id:
        Stable identifier for the retrieved item (node_id, process_id, …).
    content:
        Modality-specific payload dict (node properties, process fields, …).
    score:
        Raw relevance score in ``[0, 1]`` before cross-modality merging.
    retrieval_type:
        Which modality produced this result: ``"symbolic"``, ``"semantic"``,
        ``"process"``, or ``"analogy"``.
    provenance:
        Source provenance metadata inherited from the underlying object.
    confidence:
        Confidence of the underlying graph / process node ``[0, 1]``.
    """

    result_id: str
    content: dict[str, Any]
    score: float
    retrieval_type: str
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
