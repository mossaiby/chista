"""
AdjacencyIndex — fast in-memory adjacency lookups for the property hypergraph.

The index stores all :class:`~graphs.Node` and :class:`~graphs.Edge` objects
in Python dicts and maintains separate in/out edge sets per node.  It is the
read-acceleration layer used by :class:`~graphs.store.PropertyHypergraphStore`
and the traversal functions.

For *hyperedges* (edges with multiple source or target nodes) every
participating node gets an entry in the index, so a single edge may appear in
many adjacency sets.

Thread safety
-------------
The index is **not** thread-safe.  External locking is required if shared
between threads.
"""

from __future__ import annotations

from typing import Any

from . import Edge, Node


class AdjacencyIndex:
    """In-memory adjacency index for fast graph lookups.

    Maintains:
    - ``_nodes``: node_id → Node
    - ``_edges``: edge_id → Edge
    - ``_out``: node_id → {edge_id, …}  (node appears in source_ids)
    - ``_in``:  node_id → {edge_id, …}  (node appears in target_ids)
    """

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, Edge] = {}
        self._out: dict[str, set[str]] = {}   # node_id → out edge_ids
        self._in: dict[str, set[str]] = {}    # node_id → in edge_ids

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def add_node(self, node: Node) -> None:
        """Index *node*.  Replaces any existing node with the same ID."""
        self._nodes[node.node_id] = node
        self._out.setdefault(node.node_id, set())
        self._in.setdefault(node.node_id, set())

    def add_edge(self, edge: Edge) -> None:
        """Index *edge* and update adjacency sets for all endpoint nodes."""
        self._edges[edge.edge_id] = edge
        for src_id in edge.source_ids:
            self._out.setdefault(src_id, set()).add(edge.edge_id)
            self._in.setdefault(src_id, set())    # ensure entry exists
        for tgt_id in edge.target_ids:
            self._in.setdefault(tgt_id, set()).add(edge.edge_id)
            self._out.setdefault(tgt_id, set())   # ensure entry exists

    def remove_node(self, node_id: str) -> bool:
        """Remove *node_id* from the index.  Does not cascade to edges.

        Returns ``True`` if the node existed.
        """
        if node_id not in self._nodes:
            return False
        del self._nodes[node_id]
        self._out.pop(node_id, None)
        self._in.pop(node_id, None)
        return True

    def remove_edge(self, edge_id: str) -> bool:
        """Remove *edge_id* from the index and clean up adjacency sets.

        Returns ``True`` if the edge existed.
        """
        edge = self._edges.pop(edge_id, None)
        if edge is None:
            return False
        for src_id in edge.source_ids:
            self._out.get(src_id, set()).discard(edge_id)
        for tgt_id in edge.target_ids:
            self._in.get(tgt_id, set()).discard(edge_id)
        return True

    def update_node(self, node: Node) -> None:
        """Replace an existing node (upsert)."""
        self.add_node(node)

    # ------------------------------------------------------------------
    # Reads — nodes
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def all_nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def node_count(self) -> int:
        return len(self._nodes)

    # ------------------------------------------------------------------
    # Reads — edges
    # ------------------------------------------------------------------

    def get_edge(self, edge_id: str) -> Edge | None:
        return self._edges.get(edge_id)

    def all_edges(self) -> list[Edge]:
        return list(self._edges.values())

    def edge_count(self) -> int:
        return len(self._edges)

    # ------------------------------------------------------------------
    # Reads — adjacency
    # ------------------------------------------------------------------

    def get_out_edges(
        self, node_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return edges where *node_id* is a source.

        If *relation* is given, only edges with that relation label are
        returned.
        """
        edge_ids = self._out.get(node_id, set())
        edges = [self._edges[eid] for eid in edge_ids if eid in self._edges]
        if relation is not None:
            edges = [e for e in edges if e.relation == relation]
        return edges

    def get_in_edges(
        self, node_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return edges where *node_id* is a target."""
        edge_ids = self._in.get(node_id, set())
        edges = [self._edges[eid] for eid in edge_ids if eid in self._edges]
        if relation is not None:
            edges = [e for e in edges if e.relation == relation]
        return edges

    def get_all_edges_for(
        self, node_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return all edges (in and out) that involve *node_id*."""
        out = set(self._out.get(node_id, set()))
        inp = set(self._in.get(node_id, set()))
        all_ids = out | inp
        edges = [self._edges[eid] for eid in all_ids if eid in self._edges]
        if relation is not None:
            edges = [e for e in edges if e.relation == relation]
        return edges

    def get_neighbors(
        self,
        node_id: str,
        relation: str | None = None,
        direction: str = "out",   # "out" | "in" | "both"
    ) -> list[Node]:
        """Return nodes adjacent to *node_id*.

        Parameters
        ----------
        node_id:
            Starting node.
        relation:
            If given, only traverse edges with this relation label.
        direction:
            - ``"out"``: follow outgoing edges (node is source)
            - ``"in"``: follow incoming edges (node is target)
            - ``"both"``: both directions
        """
        neighbor_ids: set[str] = set()

        if direction in ("out", "both"):
            for edge in self.get_out_edges(node_id, relation):
                neighbor_ids.update(edge.target_ids)

        if direction in ("in", "both"):
            for edge in self.get_in_edges(node_id, relation):
                neighbor_ids.update(edge.source_ids)

        neighbor_ids.discard(node_id)   # exclude self
        return [self._nodes[nid] for nid in neighbor_ids if nid in self._nodes]

    def get_edges_between(
        self,
        source_id: str,
        target_id: str,
        relation: str | None = None,
    ) -> list[Edge]:
        """Return edges from *source_id* to *target_id*."""
        out_ids = self._out.get(source_id, set())
        in_ids = self._in.get(target_id, set())
        shared = out_ids & in_ids
        edges = [self._edges[eid] for eid in shared if eid in self._edges]
        if relation is not None:
            edges = [e for e in edges if e.relation == relation]
        return edges

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def query(self, filters: dict[str, Any]) -> list[Node]:
        """Return nodes matching all supplied *filters*.

        Supported keys:
        - ``node_type``        — exact string match
        - ``confidence_min``   — inclusive lower bound
        - ``confidence_max``   — inclusive upper bound
        - ``properties``       — dict subset check (all k/v must match)
        - ``parent_id``        — exact match on ``node.parent_id``
        """
        results = list(self._nodes.values())

        if "node_type" in filters:
            nt = filters["node_type"]
            results = [n for n in results if n.node_type == nt]

        if "confidence_min" in filters:
            lo = float(filters["confidence_min"])
            results = [n for n in results if n.confidence >= lo]

        if "confidence_max" in filters:
            hi = float(filters["confidence_max"])
            results = [n for n in results if n.confidence <= hi]

        if "properties" in filters:
            required: dict[str, Any] = filters["properties"]
            results = [
                n for n in results
                if all(n.properties.get(k) == v for k, v in required.items())
            ]

        if "parent_id" in filters:
            pid = filters["parent_id"]
            results = [n for n in results if n.parent_id == pid]

        return results

    def get_temporal_edges(self, at_time: str) -> list[Edge]:
        """Return edges whose temporal window includes *at_time*.

        Comparison uses ISO-8601 lexicographic ordering.
        An edge with ``valid_from=None`` and ``valid_until=None`` is always
        valid.
        """
        result: list[Edge] = []
        for edge in self._edges.values():
            vf = edge.valid_from
            vu = edge.valid_until
            if vf is not None and at_time < vf:
                continue
            if vu is not None and at_time >= vu:
                continue
            result.append(edge)
        return result

    # ------------------------------------------------------------------
    # Hierarchy helpers
    # ------------------------------------------------------------------

    def get_children(self, node_id: str) -> list[Node]:
        """Return direct children of a process node."""
        node = self._nodes.get(node_id)
        if node is None:
            return []
        return [self._nodes[c] for c in node.children_ids if c in self._nodes]

    def get_ancestors(self, node_id: str) -> list[Node]:
        """Return all ancestors (parent chain) of *node_id*."""
        ancestors: list[Node] = []
        current_id: str | None = node_id
        visited: set[str] = {node_id}
        while True:
            node = self._nodes.get(current_id)  # type: ignore[arg-type]
            if node is None or node.parent_id is None:
                break
            pid = node.parent_id
            if pid in visited:
                break   # cycle guard
            parent = self._nodes.get(pid)
            if parent is None:
                break
            ancestors.append(parent)
            visited.add(pid)
            current_id = pid
        return ancestors

    def get_descendants(self, node_id: str, max_depth: int = 10) -> list[Node]:
        """Return all descendants (child chain) of *node_id* up to *max_depth*."""
        result: list[Node] = []
        queue: list[tuple[str, int]] = [(node_id, 0)]
        visited: set[str] = {node_id}
        while queue:
            nid, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for child in self.get_children(nid):
                if child.node_id not in visited:
                    visited.add(child.node_id)
                    result.append(child)
                    queue.append((child.node_id, depth + 1))
        return result
