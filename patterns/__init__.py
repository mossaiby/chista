"""
Patterns package — Phase 7: Structural Pattern Engine.

Public surface
--------------
Data models:
    Motif               — recurring topology fragment
    MotifMatch          — concrete occurrence of a Motif in the graph
    PatternCluster      — cluster of structurally similar items
    AnalogicalMapping   — cross-domain structural analogy

Motif extraction:
    compute_fingerprint     — topology fingerprint for a single node
    extract_motifs          — discover recurring motifs in a graph store
    find_motif_matches      — find all occurrences of a motif

Similarity:
    jaccard                 — set Jaccard index
    multiset_jaccard        — multiset Jaccard index
    process_similarity      — similarity between two ProcessNode objects
    topology_feature_bag    — k-hop feature bag for a node
    neighborhood_similarity — similarity of two nodes' k-hop neighbourhoods

Normalization:
    normalize_process       — produce canonical-form ProcessNode
    canonical_signature     — stable hash of a process structure
    canonical_graph_signature — stable hash of a subgraph

Analogies:
    map_processes           — structural alignment of two processes
    find_analogies          — top-k analogous processes in a ProcessGraph
    cluster_by_similarity   — single-linkage agglomerative clustering
"""

from __future__ import annotations

from .analogies import cluster_by_similarity, find_analogies, map_processes
from .models import AnalogicalMapping, Motif, MotifMatch, PatternCluster
from .motifs import compute_fingerprint, extract_motifs, find_motif_matches
from .normalization import (
    canonical_graph_signature,
    canonical_signature,
    normalize_process,
)
from .similarity import (
    jaccard,
    multiset_jaccard,
    neighborhood_similarity,
    process_similarity,
    topology_feature_bag,
)

__all__ = [
    # Models
    "Motif",
    "MotifMatch",
    "PatternCluster",
    "AnalogicalMapping",
    # Motif extraction
    "compute_fingerprint",
    "extract_motifs",
    "find_motif_matches",
    # Similarity
    "jaccard",
    "multiset_jaccard",
    "process_similarity",
    "topology_feature_bag",
    "neighborhood_similarity",
    # Normalization
    "normalize_process",
    "canonical_signature",
    "canonical_graph_signature",
    # Analogies
    "map_processes",
    "find_analogies",
    "cluster_by_similarity",
    # Legacy / interface-contract aliases (kept for backward compatibility)
    "PatternMatch",
    "PatternEngine",
    "PatternError",
]

# ---------------------------------------------------------------------------
# Legacy aliases — satisfy the Phase-1 interface contract in test_interfaces.py
# ---------------------------------------------------------------------------

#: PatternMatch is the MotifMatch type re-exported under its legacy name.
PatternMatch = MotifMatch


class PatternError(Exception):
    """Raised when a pattern operation fails."""


from typing import Protocol, runtime_checkable  # noqa: E402


@runtime_checkable
class PatternEngine(Protocol):
    """Structural pattern discovery and analogy retrieval protocol."""

    def extract_motifs(self, subgraph: tuple) -> list[Motif]:  # type: ignore[empty-body]
        """Extract canonical motifs from a (nodes, edges) subgraph tuple."""
        ...

