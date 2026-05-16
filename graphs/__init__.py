"""
Graphs package — Phase 5: Property Hypergraph Store.

Public surface
--------------
Data models:
    Node       — typed graph node with probabilistic confidence and hierarchy
    Edge       — hyperedge: multi-node, temporal, probabilistic, provenance-tracked

Protocol:
    GraphStore — structural subtyping interface for all store implementations
    GraphError — raised on graph operation failures

Implementation:
    PropertyHypergraphStore — SQLite-backed store with in-memory adjacency index

Traversal:
    bfs, dfs, shortest_path, k_hop_neighborhood

Provenance:
    propagate_confidence, collect_provenance

Index:
    AdjacencyIndex — fast in-memory adjacency / neighbor lookups
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Node:
    """A typed graph node with probabilistic confidence and optional hierarchy.

    Hierarchy fields (``parent_id`` / ``children_ids``) are used by process
    nodes to model hierarchical composition.  They are ignored for other node
    types.
    """

    node_id: str
    node_type: str          # "entity" | "process" | "event" | "concept" | "claim" | …
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    # Hierarchy support (primarily for process nodes)
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)


@dataclass
class Edge:
    """A probabilistic, provenance-tracked hyperedge.

    Supports multi-node relations (``source_ids`` / ``target_ids`` may each
    have more than one element) and optional temporal extent expressed as
    ISO-8601 strings.
    """

    edge_id: str
    relation: str
    source_ids: list[str]
    target_ids: list[str]
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    valid_from: str | None = None    # ISO-8601 timestamp (inclusive)
    valid_until: str | None = None   # ISO-8601 timestamp (exclusive)


class GraphError(Exception):
    """Raised when a graph operation fails."""


@runtime_checkable
class GraphStore(Protocol):
    """Protocol for property hypergraph storage implementations."""

    def add_node(self, node: Node) -> str:
        """Persist *node* and return its ``node_id``."""
        ...

    def add_edge(self, edge: Edge) -> str:
        """Persist *edge* and return its ``edge_id``."""
        ...

    def get_node(self, node_id: str) -> Node | None:
        """Return the node with *node_id*, or ``None`` if absent."""
        ...

    def get_edge(self, edge_id: str) -> Edge | None:
        """Return the edge with *edge_id*, or ``None`` if absent."""
        ...

    def get_neighbors(self, node_id: str, relation: str | None = None) -> list[Node]:
        """Return nodes directly connected to *node_id*."""
        ...

    def get_subgraph(self, node_ids: list[str]) -> tuple[list[Node], list[Edge]]:
        """Return the induced subgraph for the given node IDs."""
        ...

    def query(self, filters: dict[str, Any]) -> list[Node]:
        """Return nodes matching *filters*."""
        ...


# ---------------------------------------------------------------------------
# Implementation — imported after Protocol to avoid forward-reference issues
# ---------------------------------------------------------------------------

from .index import AdjacencyIndex  # noqa: E402
from .store import PropertyHypergraphStore  # noqa: E402
from .traversal import bfs, dfs, k_hop_neighborhood, shortest_path  # noqa: E402
from .provenance import collect_provenance, propagate_confidence  # noqa: E402

__all__ = [
    # Data models
    "Node",
    "Edge",
    # Protocol / error
    "GraphStore",
    "GraphError",
    # Implementation
    "AdjacencyIndex",
    "PropertyHypergraphStore",
    # Traversal
    "bfs",
    "dfs",
    "shortest_path",
    "k_hop_neighborhood",
    # Provenance
    "propagate_confidence",
    "collect_provenance",
]
