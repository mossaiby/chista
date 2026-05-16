"""
Graphs module — property hypergraph store with probabilistic and temporal edges.

Public interface:
    Node       — graph node with typed properties and confidence
    Edge       — hyperedge supporting multi-node relations, provenance, and temporality
    GraphStore — protocol for all graph storage implementations
    GraphError — raised on graph operation failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Node:
    """A typed graph node with probabilistic confidence."""

    node_id: str
    node_type: str  # e.g. "entity", "process", "event", "concept"
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    """A probabilistic, provenance-tracked hyperedge.

    Supports multi-node relations (source_ids / target_ids may each have
    more than one element) and optional temporal extent.
    """

    edge_id: str
    relation: str
    source_ids: list[str]
    target_ids: list[str]
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    valid_from: str | None = None  # ISO-8601 timestamp
    valid_until: str | None = None  # ISO-8601 timestamp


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

    def delete_node(self, node_id: str) -> None:
        """Remove *node_id* and all its incident edges."""
        ...


__all__ = ["Node", "Edge", "GraphStore", "GraphError"]
