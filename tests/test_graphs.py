"""
Phase 5 — Property Hypergraph Store tests.

Covers:
- Node / Edge dataclass fields (including hierarchy fields)
- AdjacencyIndex: add/get/remove nodes and edges, adjacency, temporal, hierarchy
- PropertyHypergraphStore: CRUD, query, subgraph, persistence round-trip
- Hyperedge (multi-source / multi-target) correctness
- Temporal edge filtering
- GraphStore Protocol conformance
- BFS traversal: basic, hop limit, relation filter, confidence filter
- DFS traversal: basic, cycle safety
- shortest_path: direct path, multi-hop, unreachable
- k_hop_neighborhood: node and edge inclusion
- Hierarchy: parent/children, get_ancestors, get_descendants
- Provenance: propagate_confidence decay, collect_provenance records
- Persistence: close + reopen SQLite file
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from graphs import (
    AdjacencyIndex,
    Edge,
    GraphError,
    GraphStore,
    Node,
    PropertyHypergraphStore,
    bfs,
    collect_provenance,
    dfs,
    k_hop_neighborhood,
    propagate_confidence,
    shortest_path,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_node(
    nid: str,
    ntype: str = "entity",
    confidence: float = 1.0,
    properties: dict | None = None,
    provenance: dict | None = None,
    parent_id: str | None = None,
    children_ids: list[str] | None = None,
) -> Node:
    return Node(
        node_id=nid,
        node_type=ntype,
        confidence=confidence,
        properties=properties or {},
        provenance=provenance or {},
        parent_id=parent_id,
        children_ids=children_ids or [],
    )


def make_edge(
    eid: str,
    relation: str,
    sources: list[str],
    targets: list[str],
    confidence: float = 1.0,
    properties: dict | None = None,
    provenance: dict | None = None,
    valid_from: str | None = None,
    valid_until: str | None = None,
) -> Edge:
    return Edge(
        edge_id=eid,
        relation=relation,
        source_ids=sources,
        target_ids=targets,
        confidence=confidence,
        properties=properties or {},
        provenance=provenance or {},
        valid_from=valid_from,
        valid_until=valid_until,
    )


@pytest.fixture
def store() -> PropertyHypergraphStore:
    return PropertyHypergraphStore(db_path=":memory:")


@pytest.fixture
def index() -> AdjacencyIndex:
    return AdjacencyIndex()


# ===========================================================================
# Node / Edge dataclass
# ===========================================================================


def test_node_defaults() -> None:
    n = Node(node_id="n1", node_type="concept")
    assert n.confidence == 1.0
    assert n.properties == {}
    assert n.provenance == {}
    assert n.parent_id is None
    assert n.children_ids == []


def test_node_hierarchy_fields() -> None:
    n = make_node("child", parent_id="parent", children_ids=["c1", "c2"])
    assert n.parent_id == "parent"
    assert n.children_ids == ["c1", "c2"]


def test_edge_defaults() -> None:
    e = Edge(edge_id="e1", relation="causes", source_ids=["a"], target_ids=["b"])
    assert e.confidence == 1.0
    assert e.valid_from is None
    assert e.valid_until is None


def test_edge_temporal_fields() -> None:
    e = make_edge("e1", "precedes", ["a"], ["b"],
                  valid_from="2024-01-01T00:00:00Z",
                  valid_until="2025-01-01T00:00:00Z")
    assert e.valid_from == "2024-01-01T00:00:00Z"
    assert e.valid_until == "2025-01-01T00:00:00Z"


# ===========================================================================
# AdjacencyIndex
# ===========================================================================


def test_index_add_get_node(index: AdjacencyIndex) -> None:
    n = make_node("n1")
    index.add_node(n)
    assert index.get_node("n1") is n


def test_index_get_missing_node_returns_none(index: AdjacencyIndex) -> None:
    assert index.get_node("absent") is None


def test_index_add_get_edge(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    e = make_edge("e1", "causes", ["a"], ["b"])
    index.add_edge(e)
    assert index.get_edge("e1") is e


def test_index_out_edges(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    e = make_edge("e1", "causes", ["a"], ["b"])
    index.add_edge(e)
    out = index.get_out_edges("a")
    assert len(out) == 1
    assert out[0].edge_id == "e1"


def test_index_in_edges(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    e = make_edge("e1", "causes", ["a"], ["b"])
    index.add_edge(e)
    inp = index.get_in_edges("b")
    assert len(inp) == 1
    assert inp[0].edge_id == "e1"


def test_index_get_neighbors(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    index.add_node(make_node("c"))
    index.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    index.add_edge(make_edge("e2", "r", ["a"], ["c"]))
    neighbors = index.get_neighbors("a")
    nids = {n.node_id for n in neighbors}
    assert nids == {"b", "c"}


def test_index_remove_node(index: AdjacencyIndex) -> None:
    index.add_node(make_node("n1"))
    assert index.remove_node("n1") is True
    assert index.get_node("n1") is None
    assert index.remove_node("absent") is False


def test_index_remove_edge(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    e = make_edge("e1", "r", ["a"], ["b"])
    index.add_edge(e)
    assert index.remove_edge("e1") is True
    assert index.get_edge("e1") is None
    # adjacency cleaned up
    assert index.get_out_edges("a") == []
    assert index.remove_edge("absent") is False


def test_index_relation_filter(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    index.add_node(make_node("c"))
    index.add_edge(make_edge("e1", "causes", ["a"], ["b"]))
    index.add_edge(make_edge("e2", "defines", ["a"], ["c"]))
    causes_out = index.get_out_edges("a", relation="causes")
    assert len(causes_out) == 1
    assert causes_out[0].edge_id == "e1"


def test_index_hyperedge(index: AdjacencyIndex) -> None:
    """Hyperedge with multiple sources and targets."""
    for nid in ["a", "b", "c", "d"]:
        index.add_node(make_node(nid))
    e = make_edge("hyper", "group_rel", ["a", "b"], ["c", "d"])
    index.add_edge(e)
    # All source nodes should have this edge as out-edge
    assert any(e.edge_id == "hyper" for e in index.get_out_edges("a"))
    assert any(e.edge_id == "hyper" for e in index.get_out_edges("b"))
    # All target nodes should have it as in-edge
    assert any(e.edge_id == "hyper" for e in index.get_in_edges("c"))
    assert any(e.edge_id == "hyper" for e in index.get_in_edges("d"))


def test_index_temporal_edges(index: AdjacencyIndex) -> None:
    index.add_node(make_node("a"))
    index.add_node(make_node("b"))
    e_past = make_edge("past", "r", ["a"], ["b"],
                       valid_from="2020-01-01T00:00:00Z",
                       valid_until="2022-01-01T00:00:00Z")
    e_current = make_edge("cur", "r", ["a"], ["b"],
                          valid_from="2023-01-01T00:00:00Z",
                          valid_until="2026-12-31T23:59:59Z")
    e_always = make_edge("always", "r", ["a"], ["b"])
    for e in [e_past, e_current, e_always]:
        index.add_edge(e)
    at_2024 = "2024-06-01T00:00:00Z"
    temporal = index.get_temporal_edges(at_2024)
    eids = {e.edge_id for e in temporal}
    assert "cur" in eids
    assert "always" in eids
    assert "past" not in eids


def test_index_query_node_type(index: AdjacencyIndex) -> None:
    index.add_node(make_node("n1", ntype="entity"))
    index.add_node(make_node("n2", ntype="process"))
    index.add_node(make_node("n3", ntype="entity"))
    results = index.query({"node_type": "entity"})
    assert len(results) == 2
    assert all(n.node_type == "entity" for n in results)


def test_index_query_confidence(index: AdjacencyIndex) -> None:
    index.add_node(make_node("lo", confidence=0.3))
    index.add_node(make_node("hi", confidence=0.9))
    results = index.query({"confidence_min": 0.5})
    assert all(n.confidence >= 0.5 for n in results)
    assert any(n.node_id == "hi" for n in results)
    assert not any(n.node_id == "lo" for n in results)


def test_index_query_properties(index: AdjacencyIndex) -> None:
    index.add_node(make_node("n1", properties={"domain": "NLP"}))
    index.add_node(make_node("n2", properties={"domain": "CV"}))
    results = index.query({"properties": {"domain": "NLP"}})
    assert len(results) == 1
    assert results[0].node_id == "n1"


def test_index_edges_between(index: AdjacencyIndex) -> None:
    for nid in ["a", "b"]:
        index.add_node(make_node(nid))
    e1 = make_edge("e1", "causes", ["a"], ["b"])
    e2 = make_edge("e2", "defines", ["a"], ["b"])
    index.add_edge(e1)
    index.add_edge(e2)
    between = index.get_edges_between("a", "b")
    assert len(between) == 2
    filtered = index.get_edges_between("a", "b", relation="causes")
    assert len(filtered) == 1


# ===========================================================================
# AdjacencyIndex — hierarchy
# ===========================================================================


def test_index_hierarchy_children(index: AdjacencyIndex) -> None:
    root = make_node("root", ntype="process", children_ids=["c1", "c2"])
    c1 = make_node("c1", ntype="process", parent_id="root")
    c2 = make_node("c2", ntype="process", parent_id="root")
    for n in [root, c1, c2]:
        index.add_node(n)
    children = index.get_children("root")
    cids = {c.node_id for c in children}
    assert cids == {"c1", "c2"}


def test_index_hierarchy_ancestors(index: AdjacencyIndex) -> None:
    grandparent = make_node("gp", ntype="process")
    parent = make_node("p", ntype="process", parent_id="gp")
    child = make_node("ch", ntype="process", parent_id="p")
    for n in [grandparent, parent, child]:
        index.add_node(n)
    ancestors = index.get_ancestors("ch")
    aids = [a.node_id for a in ancestors]
    assert "p" in aids
    assert "gp" in aids


def test_index_hierarchy_descendants(index: AdjacencyIndex) -> None:
    root = make_node("root", children_ids=["c1"])
    c1 = make_node("c1", parent_id="root", children_ids=["gc1"])
    gc1 = make_node("gc1", parent_id="c1")
    for n in [root, c1, gc1]:
        index.add_node(n)
    descendants = index.get_descendants("root")
    dids = {d.node_id for d in descendants}
    assert "c1" in dids
    assert "gc1" in dids


# ===========================================================================
# PropertyHypergraphStore
# ===========================================================================


def test_store_add_get_node(store: PropertyHypergraphStore) -> None:
    n = make_node("n1", ntype="entity", confidence=0.8,
                  provenance={"doc_id": "doc1"})
    store.add_node(n)
    retrieved = store.get_node("n1")
    assert retrieved is not None
    assert retrieved.node_id == "n1"
    assert retrieved.node_type == "entity"
    assert retrieved.confidence == 0.8
    assert retrieved.provenance["doc_id"] == "doc1"


def test_store_add_get_edge(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    e = make_edge("e1", "causes", ["a"], ["b"], confidence=0.9)
    store.add_edge(e)
    retrieved = store.get_edge("e1")
    assert retrieved is not None
    assert retrieved.relation == "causes"
    assert retrieved.confidence == 0.9


def test_store_missing_node_returns_none(store: PropertyHypergraphStore) -> None:
    assert store.get_node("absent") is None


def test_store_missing_edge_returns_none(store: PropertyHypergraphStore) -> None:
    assert store.get_edge("absent") is None


def test_store_node_count(store: PropertyHypergraphStore) -> None:
    assert store.node_count() == 0
    store.add_node(make_node("n1"))
    store.add_node(make_node("n2"))
    assert store.node_count() == 2


def test_store_edge_count(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    store.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    assert store.edge_count() == 1


def test_store_remove_node(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("n1"))
    assert store.remove_node("n1") is True
    assert store.get_node("n1") is None
    assert store.remove_node("absent") is False


def test_store_remove_edge(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    store.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    assert store.remove_edge("e1") is True
    assert store.get_edge("e1") is None


def test_store_get_neighbors(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    store.add_node(make_node("c"))
    store.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    store.add_edge(make_edge("e2", "r", ["a"], ["c"]))
    neighbors = store.get_neighbors("a")
    nids = {n.node_id for n in neighbors}
    assert nids == {"b", "c"}


def test_store_get_neighbors_relation_filter(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    store.add_node(make_node("c"))
    store.add_edge(make_edge("e1", "causes", ["a"], ["b"]))
    store.add_edge(make_edge("e2", "defines", ["a"], ["c"]))
    neighbors = store.get_neighbors("a", relation="causes")
    assert len(neighbors) == 1
    assert neighbors[0].node_id == "b"


def test_store_get_subgraph(store: PropertyHypergraphStore) -> None:
    for nid in ["a", "b", "c"]:
        store.add_node(make_node(nid))
    store.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    store.add_edge(make_edge("e2", "r", ["b"], ["c"]))
    store.add_edge(make_edge("e3", "r", ["a"], ["c"]))
    nodes, edges = store.get_subgraph(["a", "b"])
    eids = {e.edge_id for e in edges}
    assert "e1" in eids           # a→b: both in subgraph
    assert "e2" not in eids       # b→c: c not in subgraph
    assert "e3" not in eids       # a→c: c not in subgraph


def test_store_query(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("n1", ntype="entity"))
    store.add_node(make_node("n2", ntype="process"))
    store.add_node(make_node("n3", ntype="entity"))
    results = store.query({"node_type": "entity"})
    assert len(results) == 2


def test_store_query_confidence_min(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("lo", confidence=0.3))
    store.add_node(make_node("hi", confidence=0.9))
    results = store.query({"confidence_min": 0.5})
    assert all(n.confidence >= 0.5 for n in results)


def test_store_temporal_edges(store: PropertyHypergraphStore) -> None:
    store.add_node(make_node("a"))
    store.add_node(make_node("b"))
    store.add_edge(make_edge("old", "r", ["a"], ["b"],
                             valid_from="2020-01-01T00:00:00Z",
                             valid_until="2021-01-01T00:00:00Z"))
    store.add_edge(make_edge("new", "r", ["a"], ["b"],
                             valid_from="2024-01-01T00:00:00Z",
                             valid_until="2027-01-01T00:00:00Z"))
    temporal = store.get_temporal_edges("2024-06-01T00:00:00Z")
    eids = {e.edge_id for e in temporal}
    assert "new" in eids
    assert "old" not in eids


def test_store_upsert_node(store: PropertyHypergraphStore) -> None:
    n = make_node("n1", confidence=0.5)
    store.add_node(n)
    n2 = make_node("n1", confidence=0.9)
    store.add_node(n2)   # upsert
    assert store.get_node("n1").confidence == 0.9  # type: ignore[union-attr]


def test_store_hyperedge(store: PropertyHypergraphStore) -> None:
    for nid in ["a", "b", "c"]:
        store.add_node(make_node(nid))
    e = make_edge("hyper", "group", ["a", "b"], ["c"])
    store.add_edge(e)
    retrieved = store.get_edge("hyper")
    assert retrieved is not None
    assert set(retrieved.source_ids) == {"a", "b"}
    assert retrieved.target_ids == ["c"]
    # Both "a" and "b" should have this as out-edge
    a_out = {e.edge_id for e in store.get_out_edges("a")}
    b_out = {e.edge_id for e in store.get_out_edges("b")}
    assert "hyper" in a_out
    assert "hyper" in b_out


def test_store_hierarchy_children(store: PropertyHypergraphStore) -> None:
    root = make_node("root", ntype="process", children_ids=["c1"])
    c1 = make_node("c1", ntype="process", parent_id="root")
    store.add_node(root)
    store.add_node(c1)
    children = store.get_children("root")
    assert len(children) == 1
    assert children[0].node_id == "c1"


def test_store_hierarchy_ancestors(store: PropertyHypergraphStore) -> None:
    gp = make_node("gp")
    p = make_node("p", parent_id="gp")
    ch = make_node("ch", parent_id="p")
    for n in [gp, p, ch]:
        store.add_node(n)
    ancestors = store.get_ancestors("ch")
    aids = {a.node_id for a in ancestors}
    assert "p" in aids
    assert "gp" in aids


# ===========================================================================
# Persistence — SQLite round-trip
# ===========================================================================


def test_store_persistence_round_trip(tmp_path: Path) -> None:
    db_file = tmp_path / "graph.db"
    # Write
    with PropertyHypergraphStore(db_path=db_file) as s1:
        s1.add_node(make_node("n1", ntype="entity", confidence=0.85,
                              provenance={"doc": "d1"}))
        s1.add_node(make_node("n2", ntype="concept"))
        s1.add_edge(make_edge("e1", "relates", ["n1"], ["n2"], confidence=0.7))
    # Re-open and verify
    with PropertyHypergraphStore(db_path=db_file) as s2:
        assert s2.node_count() == 2
        assert s2.edge_count() == 1
        n1 = s2.get_node("n1")
        assert n1 is not None
        assert n1.confidence == 0.85
        assert n1.provenance["doc"] == "d1"
        e1 = s2.get_edge("e1")
        assert e1 is not None
        assert e1.relation == "relates"


def test_store_persistence_hierarchy_round_trip(tmp_path: Path) -> None:
    db_file = tmp_path / "hier.db"
    with PropertyHypergraphStore(db_path=db_file) as s1:
        s1.add_node(make_node("root", ntype="process", children_ids=["c1"]))
        s1.add_node(make_node("c1", ntype="process", parent_id="root"))
    with PropertyHypergraphStore(db_path=db_file) as s2:
        root = s2.get_node("root")
        assert root is not None
        assert root.children_ids == ["c1"]
        c1 = s2.get_node("c1")
        assert c1 is not None
        assert c1.parent_id == "root"


# ===========================================================================
# GraphStore Protocol conformance
# ===========================================================================


def test_graph_store_protocol_conformance() -> None:
    store = PropertyHypergraphStore(db_path=":memory:")
    assert isinstance(store, GraphStore)


# ===========================================================================
# Traversal — BFS
# ===========================================================================


def _chain_store(n: int) -> PropertyHypergraphStore:
    """Build a linear chain: 0 → 1 → 2 → … → n-1."""
    s = PropertyHypergraphStore(db_path=":memory:")
    for i in range(n):
        s.add_node(make_node(str(i)))
    for i in range(n - 1):
        s.add_edge(make_edge(f"e{i}", "next", [str(i)], [str(i + 1)]))
    return s


def test_bfs_basic() -> None:
    s = _chain_store(5)
    visited = bfs(s, "0")
    vids = [n.node_id for n in visited]
    assert "1" in vids
    assert "2" in vids


def test_bfs_hop_limit() -> None:
    s = _chain_store(6)
    visited = bfs(s, "0", max_hops=2)
    vids = {n.node_id for n in visited}
    assert "1" in vids
    assert "2" in vids
    assert "3" not in vids


def test_bfs_relation_filter() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b", "c"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("e1", "causes", ["a"], ["b"]))
    s.add_edge(make_edge("e2", "unrelated", ["a"], ["c"]))
    visited = bfs(s, "a", relation="causes")
    vids = {n.node_id for n in visited}
    assert "b" in vids
    assert "c" not in vids


def test_bfs_confidence_filter() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b", "c"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("e1", "r", ["a"], ["b"], confidence=0.9))
    s.add_edge(make_edge("e2", "r", ["a"], ["c"], confidence=0.2))
    visited = bfs(s, "a", min_confidence=0.5)
    vids = {n.node_id for n in visited}
    assert "b" in vids
    assert "c" not in vids


def test_bfs_disconnected_node() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("a"))
    s.add_node(make_node("isolated"))
    visited = bfs(s, "a")
    assert all(n.node_id != "isolated" for n in visited)


# ===========================================================================
# Traversal — DFS
# ===========================================================================


def test_dfs_basic() -> None:
    s = _chain_store(4)
    visited = dfs(s, "0")
    vids = {n.node_id for n in visited}
    assert "1" in vids
    assert "2" in vids


def test_dfs_hop_limit() -> None:
    s = _chain_store(5)
    visited = dfs(s, "0", max_hops=1)
    vids = {n.node_id for n in visited}
    assert "1" in vids
    assert "2" not in vids


def test_dfs_cycle_safety() -> None:
    """DFS must not loop on cyclic graphs."""
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b", "c"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("ab", "r", ["a"], ["b"]))
    s.add_edge(make_edge("bc", "r", ["b"], ["c"]))
    s.add_edge(make_edge("ca", "r", ["c"], ["a"]))  # cycle back
    visited = dfs(s, "a", max_hops=10)
    # Should terminate without infinite loop; each node visited at most once
    vids = [n.node_id for n in visited]
    assert len(vids) == len(set(vids))


# ===========================================================================
# Traversal — shortest_path
# ===========================================================================


def test_shortest_path_direct() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("e1", "r", ["a"], ["b"]))
    path = shortest_path(s, "a", "b")
    pids = [n.node_id for n in path]
    assert pids == ["a", "b"]


def test_shortest_path_multi_hop() -> None:
    s = _chain_store(5)
    path = shortest_path(s, "0", "4")
    pids = [n.node_id for n in path]
    assert pids[0] == "0"
    assert pids[-1] == "4"
    assert len(pids) == 5


def test_shortest_path_unreachable() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("a"))
    s.add_node(make_node("b"))
    assert shortest_path(s, "a", "b") == []


def test_shortest_path_same_node() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("a"))
    path = shortest_path(s, "a", "a")
    assert len(path) == 1
    assert path[0].node_id == "a"


# ===========================================================================
# Traversal — k_hop_neighborhood
# ===========================================================================


def test_k_hop_includes_start_node() -> None:
    s = _chain_store(3)
    nodes, _ = k_hop_neighborhood(s, "0", k=1)
    nids = {n.node_id for n in nodes}
    assert "0" in nids


def test_k_hop_includes_edges() -> None:
    s = _chain_store(3)
    nodes, edges = k_hop_neighborhood(s, "0", k=2)
    eids = {e.edge_id for e in edges}
    assert "e0" in eids    # 0→1
    assert "e1" in eids    # 1→2


def test_k_hop_confidence_filter() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b", "c"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("e1", "r", ["a"], ["b"], confidence=0.9))
    s.add_edge(make_edge("e2", "r", ["a"], ["c"], confidence=0.1))
    nodes, edges = k_hop_neighborhood(s, "a", k=1, min_confidence=0.5)
    nids = {n.node_id for n in nodes}
    assert "b" in nids
    assert "c" not in nids


# ===========================================================================
# Provenance — propagate_confidence
# ===========================================================================


def test_propagate_confidence_includes_start() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("sink"))
    conf_map = propagate_confidence(s, "sink")
    assert "sink" in conf_map
    assert conf_map["sink"] == 1.0


def test_propagate_confidence_decay() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["src", "sink"]:
        s.add_node(make_node(nid))
    s.add_edge(make_edge("e1", "r", ["src"], ["sink"], confidence=1.0))
    conf_map = propagate_confidence(s, "sink", decay=0.9)
    assert "src" in conf_map
    assert conf_map["src"] < 1.0
    assert conf_map["src"] == pytest.approx(0.9, abs=1e-4)


def test_propagate_confidence_missing_node() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    result = propagate_confidence(s, "ghost")
    assert result == {}


def test_propagate_confidence_hop_limit() -> None:
    s = _chain_store(6)
    # Build backward chain: 5←4←3←2←1←0
    for i in range(5):
        s.add_edge(make_edge(f"back_{i}", "back", [str(i)], [str(i + 1)]))
    conf_map = propagate_confidence(s, "5", max_hops=2)
    # Only nodes within 2 hops should appear (plus start)
    assert "5" in conf_map
    # Hop 1: "4"; hop 2: "3"
    assert "4" in conf_map
    assert "3" in conf_map
    assert "2" not in conf_map


# ===========================================================================
# Provenance — collect_provenance
# ===========================================================================


def test_collect_provenance_empty_no_incoming() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("n1", provenance={"doc": "d1"}))
    records = collect_provenance(s, "n1")
    assert records == []


def test_collect_provenance_one_hop() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    s.add_node(make_node("src", provenance={"doc": "d1", "chunk": "c1"}))
    s.add_node(make_node("sink"))
    s.add_edge(make_edge("e1", "r", ["src"], ["sink"],
                         provenance={"extractor": "entity"}))
    records = collect_provenance(s, "sink", max_hops=1)
    assert len(records) >= 1
    assert records[0]["source_node_id"] == "src"
    assert records[0]["edge_provenance"]["extractor"] == "entity"
    assert records[0]["node_provenance"]["doc"] == "d1"
    assert records[0]["hop"] == 1


def test_collect_provenance_multi_hop() -> None:
    s = PropertyHypergraphStore(db_path=":memory:")
    for nid in ["a", "b", "c"]:
        s.add_node(make_node(nid, provenance={"src": nid}))
    s.add_edge(make_edge("ab", "r", ["a"], ["b"]))
    s.add_edge(make_edge("bc", "r", ["b"], ["c"]))
    records = collect_provenance(s, "c", max_hops=2)
    hops = {r["source_node_id"]: r["hop"] for r in records}
    assert "b" in hops and hops["b"] == 1
    assert "a" in hops and hops["a"] == 2
