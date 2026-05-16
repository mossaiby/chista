"""
Graph traversal algorithms for the property hypergraph.

All functions operate on an :class:`~graphs.index.AdjacencyIndex` (or any
object that exposes a compatible ``get_out_edges`` / ``get_in_edges`` /
``get_node`` interface).  :class:`~graphs.store.PropertyHypergraphStore`
satisfies this interface via delegation to its internal index.

Algorithms
----------
bfs                  — breadth-first search (outgoing edges)
dfs                  — depth-first search (outgoing edges)
shortest_path        — unweighted shortest path (BFS-based)
k_hop_neighborhood   — all nodes + edges within *k* hops

Confidence filtering
--------------------
All traversal functions accept a ``min_confidence`` parameter.  An edge is
traversed only if ``edge.confidence >= min_confidence``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from . import Edge, Node


# ---------------------------------------------------------------------------
# Type alias for index-compatible objects
# ---------------------------------------------------------------------------

class _IndexLike:
    """Structural typing duck for AdjacencyIndex / PropertyHypergraphStore."""

    def get_out_edges(self, node_id: str, relation: str | None = None) -> list[Edge]: ...
    def get_in_edges(self, node_id: str, relation: str | None = None) -> list[Edge]: ...
    def get_node(self, node_id: str) -> Node | None: ...
    def get_all_edges_for(self, node_id: str, relation: str | None = None) -> list[Edge]: ...


# ---------------------------------------------------------------------------
# BFS
# ---------------------------------------------------------------------------


def bfs(
    store: Any,
    start_id: str,
    max_hops: int = 3,
    relation: str | None = None,
    min_confidence: float = 0.0,
    direction: str = "out",   # "out" | "in" | "both"
) -> list[Node]:
    """Breadth-first traversal starting from *start_id*.

    Parameters
    ----------
    store:
        Graph store or index with adjacency lookup methods.
    start_id:
        ID of the starting node.
    max_hops:
        Maximum edge hops from the start node.
    relation:
        If given, only traverse edges with this relation label.
    min_confidence:
        Minimum edge confidence to traverse.
    direction:
        ``"out"`` (default), ``"in"``, or ``"both"``.

    Returns
    -------
    list[Node]
        Visited nodes (excluding the start node), in BFS order.
    """
    visited: set[str] = {start_id}
    queue: deque[tuple[str, int]] = deque([(start_id, 0)])
    result: list[Node] = []

    while queue:
        current_id, hops = queue.popleft()
        if hops >= max_hops:
            continue

        edges = _get_edges(store, current_id, relation, direction)
        for edge in edges:
            if edge.confidence < min_confidence:
                continue
            neighbor_ids = _neighbor_ids(edge, current_id, direction)
            for nid in neighbor_ids:
                if nid not in visited:
                    node = store.get_node(nid)
                    if node is not None:
                        visited.add(nid)
                        result.append(node)
                        queue.append((nid, hops + 1))

    return result


# ---------------------------------------------------------------------------
# DFS
# ---------------------------------------------------------------------------


def dfs(
    store: Any,
    start_id: str,
    max_hops: int = 3,
    relation: str | None = None,
    min_confidence: float = 0.0,
    direction: str = "out",
) -> list[Node]:
    """Depth-first traversal starting from *start_id*.

    Returns visited nodes (excluding start) in DFS order.
    """
    visited: set[str] = {start_id}
    result: list[Node] = []

    def _visit(node_id: str, hops: int) -> None:
        if hops >= max_hops:
            return
        edges = _get_edges(store, node_id, relation, direction)
        for edge in edges:
            if edge.confidence < min_confidence:
                continue
            for nid in _neighbor_ids(edge, node_id, direction):
                if nid not in visited:
                    node = store.get_node(nid)
                    if node is not None:
                        visited.add(nid)
                        result.append(node)
                        _visit(nid, hops + 1)

    _visit(start_id, 0)
    return result


# ---------------------------------------------------------------------------
# Shortest path
# ---------------------------------------------------------------------------


def shortest_path(
    store: Any,
    source_id: str,
    target_id: str,
    relation: str | None = None,
    min_confidence: float = 0.0,
    max_hops: int = 10,
) -> list[Node]:
    """Return the shortest path from *source_id* to *target_id*.

    Uses unweighted BFS.  Returns ``[]`` if no path exists within *max_hops*.
    The returned list includes both the source and target nodes.
    """
    if source_id == target_id:
        node = store.get_node(source_id)
        return [node] if node else []

    parent: dict[str, str | None] = {source_id: None}
    queue: deque[tuple[str, int]] = deque([(source_id, 0)])

    while queue:
        current_id, hops = queue.popleft()
        if hops >= max_hops:
            continue
        for edge in _get_edges(store, current_id, relation, "out"):
            if edge.confidence < min_confidence:
                continue
            for nid in edge.target_ids:
                if nid not in parent:
                    parent[nid] = current_id
                    if nid == target_id:
                        return _reconstruct_path(store, parent, source_id, target_id)
                    queue.append((nid, hops + 1))

    return []   # no path found


def _reconstruct_path(
    store: Any,
    parent: dict[str, str | None],
    source_id: str,
    target_id: str,
) -> list[Node]:
    path_ids: list[str] = []
    current: str | None = target_id
    while current is not None:
        path_ids.append(current)
        current = parent.get(current)
    path_ids.reverse()

    nodes: list[Node] = []
    for nid in path_ids:
        node = store.get_node(nid)
        if node:
            nodes.append(node)
    return nodes


# ---------------------------------------------------------------------------
# k-hop neighbourhood
# ---------------------------------------------------------------------------


def k_hop_neighborhood(
    store: Any,
    node_id: str,
    k: int,
    relation: str | None = None,
    min_confidence: float = 0.0,
) -> tuple[list[Node], list[Edge]]:
    """Return all nodes and edges within *k* hops of *node_id*.

    Both incoming and outgoing edges are traversed.

    Returns
    -------
    tuple[list[Node], list[Edge]]
        ``(nodes, edges)`` where *nodes* includes the start node.
    """
    visited_nodes: dict[str, Node] = {}
    visited_edges: dict[str, Edge] = {}
    queue: deque[tuple[str, int]] = deque([(node_id, 0)])
    seen_ids: set[str] = {node_id}

    start = store.get_node(node_id)
    if start:
        visited_nodes[node_id] = start

    while queue:
        current_id, hops = queue.popleft()
        if hops >= k:
            continue

        edges: list[Edge] = []
        if hasattr(store, "get_all_edges_for"):
            edges = store.get_all_edges_for(current_id, relation)
        else:
            edges = (
                store.get_out_edges(current_id, relation)
                + store.get_in_edges(current_id, relation)
            )

        for edge in edges:
            if edge.confidence < min_confidence:
                continue
            visited_edges[edge.edge_id] = edge
            all_endpoints = set(edge.source_ids) | set(edge.target_ids)
            for nid in all_endpoints:
                if nid not in seen_ids:
                    node = store.get_node(nid)
                    if node is not None:
                        seen_ids.add(nid)
                        visited_nodes[nid] = node
                        queue.append((nid, hops + 1))

    return list(visited_nodes.values()), list(visited_edges.values())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_edges(
    store: Any,
    node_id: str,
    relation: str | None,
    direction: str,
) -> list[Edge]:
    if direction == "out":
        return store.get_out_edges(node_id, relation)
    if direction == "in":
        return store.get_in_edges(node_id, relation)
    # both
    out = store.get_out_edges(node_id, relation)
    inp = store.get_in_edges(node_id, relation)
    # deduplicate
    seen: set[str] = set()
    result: list[Edge] = []
    for e in out + inp:
        if e.edge_id not in seen:
            seen.add(e.edge_id)
            result.append(e)
    return result


def _neighbor_ids(edge: Edge, current_id: str, direction: str) -> list[str]:
    if direction == "out":
        return edge.target_ids
    if direction == "in":
        return edge.source_ids
    # both — return the other side(s)
    all_ids = set(edge.source_ids) | set(edge.target_ids)
    all_ids.discard(current_id)
    return list(all_ids)
