"""
Patterns module — structural pattern and analogical motif engine.

Public interface:
    Motif         — a canonical graph topology fragment
    PatternMatch  — a scored alignment between a motif and a subgraph
    PatternEngine — protocol for motif extraction and analogy retrieval
    PatternError  — raised on pattern operation failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Motif:
    """A canonical structural motif extracted from the knowledge graph."""

    motif_id: str
    topology: dict[str, Any]          # adjacency/edge-type description
    abstraction_level: str            # e.g. "process", "causal_chain", "feedback"
    instances: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatternMatch:
    """A scored alignment between a query motif and a candidate motif."""

    query_motif_id: str
    matched_motif_id: str
    node_mapping: dict[str, str]       # query node → matched node
    similarity: float
    explanation: str = ""


class PatternError(Exception):
    """Raised when a pattern operation fails."""


@runtime_checkable
class PatternEngine(Protocol):
    """Protocol for structural pattern discovery and analogy retrieval."""

    def extract_motifs(self, subgraph: tuple) -> list[Motif]:
        """Extract canonical motifs from a (nodes, edges) subgraph tuple."""
        ...

    def find_similar(self, motif: Motif, top_k: int = 10) -> list[PatternMatch]:
        """Return the *top_k* most structurally similar motifs."""
        ...

    def cluster_motifs(self, motifs: list[Motif]) -> dict[str, list[Motif]]:
        """Group motifs into clusters by topological similarity."""
        ...

    def normalize(self, motif: Motif) -> Motif:
        """Return a canonicalized (domain-agnostic) form of *motif*."""
        ...


__all__ = ["Motif", "PatternMatch", "PatternEngine", "PatternError"]
