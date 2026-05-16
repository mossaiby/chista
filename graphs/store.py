"""
PropertyHypergraphStore — SQLite-backed property hypergraph implementation.

Architecture
------------
Every write is immediately persisted to SQLite and also reflected in the
in-memory :class:`~graphs.index.AdjacencyIndex`.  Reads always go through
the in-memory index (O(1) for most lookups) while the SQLite layer provides
durability and optional offline querying.

Database schema
---------------
``nodes``
    node_id (PK), node_type, confidence, properties (JSON), provenance (JSON),
    parent_id, children_ids (JSON)

``edges``
    edge_id (PK), relation, source_ids (JSON), target_ids (JSON),
    properties (JSON), confidence, provenance (JSON), valid_from, valid_until

``adjacency``
    (node_id, edge_id, direction) — flattened hyperedge adjacency for fast
    SQL-level neighbour queries without deserialising JSON arrays

Hyperedges
----------
An edge with *n* source nodes and *m* target nodes produces *n + m* rows in
the ``adjacency`` table.  The in-memory index mirrors this exactly.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from . import Edge, GraphError, Node
from ._utils import from_json, to_json
from .index import AdjacencyIndex

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS nodes (
    node_id      TEXT PRIMARY KEY,
    node_type    TEXT NOT NULL,
    confidence   REAL NOT NULL DEFAULT 1.0,
    properties   TEXT NOT NULL DEFAULT '{}',
    provenance   TEXT NOT NULL DEFAULT '{}',
    parent_id    TEXT,
    children_ids TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS edges (
    edge_id     TEXT PRIMARY KEY,
    relation    TEXT NOT NULL,
    source_ids  TEXT NOT NULL,
    target_ids  TEXT NOT NULL,
    properties  TEXT NOT NULL DEFAULT '{}',
    confidence  REAL NOT NULL DEFAULT 1.0,
    provenance  TEXT NOT NULL DEFAULT '{}',
    valid_from  TEXT,
    valid_until TEXT
);

CREATE TABLE IF NOT EXISTS adjacency (
    node_id   TEXT NOT NULL,
    edge_id   TEXT NOT NULL,
    direction TEXT NOT NULL,
    PRIMARY KEY (node_id, edge_id, direction)
);

CREATE INDEX IF NOT EXISTS idx_nodes_type    ON nodes (node_type);
CREATE INDEX IF NOT EXISTS idx_nodes_parent  ON nodes (parent_id);
CREATE INDEX IF NOT EXISTS idx_edges_rel     ON edges (relation);
CREATE INDEX IF NOT EXISTS idx_adj_node      ON adjacency (node_id);
CREATE INDEX IF NOT EXISTS idx_adj_edge      ON adjacency (edge_id);
"""


class PropertyHypergraphStore:
    """SQLite-backed property hypergraph with in-memory adjacency acceleration.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Pass ``":memory:"`` (default)
        for an in-process database that is discarded on close.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()
        self._index = AdjacencyIndex()
        self._load_index()

    # ------------------------------------------------------------------
    # GraphStore Protocol — write
    # ------------------------------------------------------------------

    def add_node(self, node: Node) -> str:
        """Persist *node* and return its ``node_id``."""
        sql = """
        INSERT OR REPLACE INTO nodes
            (node_id, node_type, confidence, properties, provenance,
             parent_id, children_ids)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        self._conn.execute(
            sql,
            (
                node.node_id,
                node.node_type,
                node.confidence,
                to_json(node.properties),
                to_json(node.provenance),
                node.parent_id,
                to_json(node.children_ids),
            ),
        )
        self._conn.commit()
        self._index.add_node(node)
        return node.node_id

    def add_edge(self, edge: Edge) -> str:
        """Persist *edge* and return its ``edge_id``."""
        sql = """
        INSERT OR REPLACE INTO edges
            (edge_id, relation, source_ids, target_ids, properties,
             confidence, provenance, valid_from, valid_until)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        self._conn.execute(
            sql,
            (
                edge.edge_id,
                edge.relation,
                to_json(edge.source_ids),
                to_json(edge.target_ids),
                to_json(edge.properties),
                edge.confidence,
                to_json(edge.provenance),
                edge.valid_from,
                edge.valid_until,
            ),
        )
        # Flatten hyperedge into adjacency table
        self._conn.execute(
            "DELETE FROM adjacency WHERE edge_id = ?", (edge.edge_id,)
        )
        rows = (
            [(sid, edge.edge_id, "source") for sid in edge.source_ids]
            + [(tid, edge.edge_id, "target") for tid in edge.target_ids]
        )
        self._conn.executemany(
            "INSERT OR IGNORE INTO adjacency (node_id, edge_id, direction) VALUES (?, ?, ?)",
            rows,
        )
        self._conn.commit()
        self._index.add_edge(edge)
        return edge.edge_id

    def update_node(self, node: Node) -> None:
        """Update (upsert) an existing node."""
        self.add_node(node)

    def remove_node(self, node_id: str) -> bool:
        """Delete a node by ID.  Does **not** cascade to edges.

        Returns ``True`` if the node existed.
        """
        cursor = self._conn.execute(
            "DELETE FROM nodes WHERE node_id = ?", (node_id,)
        )
        self._conn.commit()
        existed = cursor.rowcount > 0
        self._index.remove_node(node_id)
        return existed

    def remove_edge(self, edge_id: str) -> bool:
        """Delete an edge by ID.

        Returns ``True`` if the edge existed.
        """
        self._conn.execute(
            "DELETE FROM adjacency WHERE edge_id = ?", (edge_id,)
        )
        cursor = self._conn.execute(
            "DELETE FROM edges WHERE edge_id = ?", (edge_id,)
        )
        self._conn.commit()
        return self._index.remove_edge(edge_id) or cursor.rowcount > 0

    # ------------------------------------------------------------------
    # GraphStore Protocol — read
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Node | None:
        return self._index.get_node(node_id)

    def get_edge(self, edge_id: str) -> Edge | None:
        return self._index.get_edge(edge_id)

    def get_neighbors(
        self, node_id: str, relation: str | None = None
    ) -> list[Node]:
        """Return nodes reachable from *node_id* (outgoing edges only)."""
        return self._index.get_neighbors(node_id, relation=relation, direction="out")

    def get_subgraph(
        self, node_ids: list[str]
    ) -> tuple[list[Node], list[Edge]]:
        """Return the induced subgraph for *node_ids*.

        An edge is included if **all** its endpoint nodes are in *node_ids*.
        """
        id_set = set(node_ids)
        nodes = [self._index.get_node(nid) for nid in node_ids]
        nodes_clean = [n for n in nodes if n is not None]

        # Include edges whose endpoints are all within id_set
        edges: list[Edge] = []
        candidate_ids: set[str] = set()
        for nid in id_set:
            for edge in self._index.get_all_edges_for(nid):
                candidate_ids.add(edge.edge_id)

        for eid in candidate_ids:
            edge = self._index.get_edge(eid)
            if edge is None:
                continue
            all_endpoints = set(edge.source_ids) | set(edge.target_ids)
            if all_endpoints <= id_set:
                edges.append(edge)

        return nodes_clean, edges

    def query(self, filters: dict[str, Any]) -> list[Node]:
        """Return nodes matching all *filters*. Delegates to :class:`AdjacencyIndex`."""
        return self._index.query(filters)

    # ------------------------------------------------------------------
    # Extended API
    # ------------------------------------------------------------------

    def get_edges_between(
        self,
        source_id: str,
        target_id: str,
        relation: str | None = None,
    ) -> list[Edge]:
        """Return edges from *source_id* to *target_id*."""
        return self._index.get_edges_between(source_id, target_id, relation)

    def get_temporal_edges(self, at_time: str) -> list[Edge]:
        """Return edges valid at *at_time* (ISO-8601 string)."""
        return self._index.get_temporal_edges(at_time)

    def get_children(self, node_id: str) -> list[Node]:
        """Return direct child nodes of *node_id*."""
        return self._index.get_children(node_id)

    def get_ancestors(self, node_id: str) -> list[Node]:
        """Return ancestor chain of *node_id*."""
        return self._index.get_ancestors(node_id)

    def get_descendants(self, node_id: str, max_depth: int = 10) -> list[Node]:
        """Return all descendants of *node_id* up to *max_depth* levels."""
        return self._index.get_descendants(node_id, max_depth)

    def get_in_edges(
        self, node_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return incoming edges for *node_id*."""
        return self._index.get_in_edges(node_id, relation)

    def get_out_edges(
        self, node_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return outgoing edges for *node_id*."""
        return self._index.get_out_edges(node_id, relation)

    def node_count(self) -> int:
        return self._index.node_count()

    def edge_count(self) -> int:
        return self._index.edge_count()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Flush and close the SQLite connection."""
        self._conn.close()

    def __enter__(self) -> "PropertyHypergraphStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_index(self) -> None:
        """Populate the in-memory index from the SQLite database."""
        for row in self._conn.execute("SELECT * FROM nodes"):
            self._index.add_node(_node_from_row(row))
        for row in self._conn.execute("SELECT * FROM edges"):
            self._index.add_edge(_edge_from_row(row))


# ---------------------------------------------------------------------------
# Row deserialisation helpers
# ---------------------------------------------------------------------------


def _node_from_row(row: sqlite3.Row) -> Node:
    return Node(
        node_id=row["node_id"],
        node_type=row["node_type"],
        confidence=row["confidence"],
        properties=from_json(row["properties"]),
        provenance=from_json(row["provenance"]),
        parent_id=row["parent_id"],
        children_ids=from_json(row["children_ids"]),
    )


def _edge_from_row(row: sqlite3.Row) -> Edge:
    return Edge(
        edge_id=row["edge_id"],
        relation=row["relation"],
        source_ids=from_json(row["source_ids"]),
        target_ids=from_json(row["target_ids"]),
        properties=from_json(row["properties"]),
        confidence=row["confidence"],
        provenance=from_json(row["provenance"]),
        valid_from=row["valid_from"],
        valid_until=row["valid_until"],
    )
