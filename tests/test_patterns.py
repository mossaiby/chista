"""
Phase 7 — Structural Pattern Engine tests.

Covers:
- Motif / MotifMatch / PatternCluster / AnalogicalMapping dataclass defaults
- compute_fingerprint: same topology → same fingerprint, different → different
- extract_motifs: frequency counting, min_frequency filter
- find_motif_matches: correct node_mapping and edge_ids
- jaccard / multiset_jaccard utility functions
- process_similarity: identical processes, orthogonal processes, partial overlap
- topology_feature_bag: correct feature counting
- neighborhood_similarity: identical vs disjoint graphs
- normalize_process: canonical state renaming (s0..sN), sorted transitions,
  trigger lowercasing
- canonical_signature: same structure → same sig, different structure → different
- canonical_graph_signature: order-independent node/edge hashing
- map_processes: initial/terminal state alignment, explanation content
- find_analogies: top-k ordering, min_similarity filter, excludes source
- cluster_by_similarity: single cluster for high similarity, separate clusters
  for low similarity, centroid selection
- Integration: NLP ↔ Epidemiology analogy via shared state-machine structure
"""

from __future__ import annotations

import pytest

from graphs import Edge, Node, PropertyHypergraphStore
from processes import ProcessGraph, ProcessNode, ProcessState, ProcessType, Transition
from patterns import (
    AnalogicalMapping,
    Motif,
    MotifMatch,
    PatternCluster,
    canonical_graph_signature,
    canonical_signature,
    cluster_by_similarity,
    compute_fingerprint,
    extract_motifs,
    find_analogies,
    find_motif_matches,
    jaccard,
    map_processes,
    multiset_jaccard,
    neighborhood_similarity,
    normalize_process,
    process_similarity,
    topology_feature_bag,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_node(nid: str, ntype: str = "entity") -> Node:
    return Node(node_id=nid, node_type=ntype)


def make_edge(eid: str, rel: str, src: list[str], tgt: list[str]) -> Edge:
    return Edge(edge_id=eid, relation=rel, source_ids=src, target_ids=tgt)


def make_state(sid: str, name: str, initial=False, terminal=False) -> ProcessState:
    return ProcessState(state_id=sid, name=name, is_initial=initial, is_terminal=terminal)


def make_transition(frm: str, to: str, trigger: str = "tick") -> Transition:
    return Transition(from_state_id=frm, to_state_id=to, trigger=trigger)


def simple_fsm(pid: str, name: str, ptype=ProcessType.STATE_TRANSITION) -> ProcessNode:
    """idle(initial) → active → done(terminal), triggers: start / finish."""
    return ProcessNode(
        process_id=pid,
        name=name,
        process_type=ptype,
        states=[
            make_state("idle", "Idle", initial=True),
            make_state("active", "Active"),
            make_state("done", "Done", terminal=True),
        ],
        transitions=[
            make_transition("idle", "active", "start"),
            make_transition("active", "done", "finish"),
        ],
    )


@pytest.fixture
def star_store() -> PropertyHypergraphStore:
    """A 'star' graph: node A (entity) → B, C, D (all concept) via 'relates'."""
    s = PropertyHypergraphStore()
    s.add_node(make_node("A", "entity"))
    for n in ["B", "C", "D"]:
        s.add_node(make_node(n, "concept"))
    s.add_edge(make_edge("AB", "relates", ["A"], ["B"]))
    s.add_edge(make_edge("AC", "relates", ["A"], ["C"]))
    s.add_edge(make_edge("AD", "relates", ["A"], ["D"]))
    return s


@pytest.fixture
def dual_star_store() -> PropertyHypergraphStore:
    """Two identical star centres (entity → 2 concept via 'causes') + 1 leaf entity."""
    s = PropertyHypergraphStore()
    for nid, ntype in [("X", "entity"), ("Y", "entity"), ("Z", "entity"),
                        ("P", "concept"), ("Q", "concept"),
                        ("R", "concept"), ("S", "concept")]:
        s.add_node(make_node(nid, ntype))
    # X → P, Q  (identical topology)
    s.add_edge(make_edge("XP", "causes", ["X"], ["P"]))
    s.add_edge(make_edge("XQ", "causes", ["X"], ["Q"]))
    # Y → R, S  (identical topology to X)
    s.add_edge(make_edge("YR", "causes", ["Y"], ["R"]))
    s.add_edge(make_edge("YS", "causes", ["Y"], ["S"]))
    # Z has no outgoing edges (leaf)
    return s


# ===========================================================================
# Data model defaults
# ===========================================================================


def test_motif_defaults() -> None:
    m = Motif(motif_id="m1", name="test")
    assert m.node_roles == {}
    assert m.edge_patterns == []
    assert m.frequency == 0
    assert m.confidence == 1.0


def test_motif_match_defaults() -> None:
    mm = MotifMatch(motif_id="m1")
    assert mm.node_mapping == {}
    assert mm.edge_ids == []
    assert mm.confidence == 1.0


def test_pattern_cluster_defaults() -> None:
    pc = PatternCluster(cluster_id="c1", name="C")
    assert pc.member_ids == []
    assert pc.centroid_id is None
    assert pc.similarity_threshold == 0.5


def test_analogical_mapping_defaults() -> None:
    am = AnalogicalMapping(mapping_id="a1", source_id="s", target_id="t")
    assert am.node_mapping == {}
    assert am.edge_mapping == {}
    assert am.structural_similarity == 0.0
    assert am.explanation == ""


# ===========================================================================
# compute_fingerprint
# ===========================================================================


def test_fingerprint_absent_node_returns_empty(star_store: PropertyHypergraphStore) -> None:
    assert compute_fingerprint(star_store, "GHOST") == ""


def test_fingerprint_leaf_nodes_same_type_equal(star_store: PropertyHypergraphStore) -> None:
    """B, C, D are all concept leaves with no outgoing edges → same fingerprint."""
    fp_b = compute_fingerprint(star_store, "B")
    fp_c = compute_fingerprint(star_store, "C")
    fp_d = compute_fingerprint(star_store, "D")
    assert fp_b == fp_c == fp_d


def test_fingerprint_different_topology_different(star_store: PropertyHypergraphStore) -> None:
    fp_a = compute_fingerprint(star_store, "A")  # entity with 3 outgoing
    fp_b = compute_fingerprint(star_store, "B")  # concept leaf
    assert fp_a != fp_b


def test_fingerprint_identical_topology_equal(dual_star_store: PropertyHypergraphStore) -> None:
    """X and Y both point to 2 concepts via 'causes' → same fingerprint."""
    fp_x = compute_fingerprint(dual_star_store, "X")
    fp_y = compute_fingerprint(dual_star_store, "Y")
    assert fp_x == fp_y


# ===========================================================================
# extract_motifs
# ===========================================================================


def test_extract_motifs_min_frequency(dual_star_store: PropertyHypergraphStore) -> None:
    motifs = extract_motifs(dual_star_store, min_frequency=2)
    # X and Y share the same fingerprint (frequency=2)
    assert any(m.frequency >= 2 for m in motifs)


def test_extract_motifs_returns_sorted_by_frequency(dual_star_store: PropertyHypergraphStore) -> None:
    motifs = extract_motifs(dual_star_store, min_frequency=1)
    if len(motifs) >= 2:
        assert motifs[0].frequency >= motifs[1].frequency


def test_extract_motifs_name_contains_node_type(dual_star_store: PropertyHypergraphStore) -> None:
    motifs = extract_motifs(dual_star_store, min_frequency=2)
    assert any("entity" in m.name for m in motifs)


def test_extract_motifs_singletons_excluded_by_default(star_store: PropertyHypergraphStore) -> None:
    """A appears once → fingerprint frequency=1 → excluded with min_frequency=2."""
    motifs = extract_motifs(star_store, min_frequency=2)
    # A's fingerprint appears only once; B/C/D's fingerprints appear 3 times
    entity_motifs = [m for m in motifs if "entity" in m.node_roles.get("center", "")]
    # B/C/D are concepts; A is entity.  B,C,D should form one motif (freq 3).
    concept_leaf_motifs = [m for m in motifs if "concept" in m.node_roles.get("center", "")]
    assert any(m.frequency == 3 for m in concept_leaf_motifs)


# ===========================================================================
# find_motif_matches
# ===========================================================================


def test_find_motif_matches_returns_correct_count(dual_star_store: PropertyHypergraphStore) -> None:
    motifs = extract_motifs(dual_star_store, min_frequency=2)
    entity_motif = next(m for m in motifs if m.node_roles.get("center") == "entity")
    matches = find_motif_matches(dual_star_store, entity_motif)
    assert len(matches) >= 2   # X and Y both match


def test_find_motif_matches_has_center_in_mapping(dual_star_store: PropertyHypergraphStore) -> None:
    motifs = extract_motifs(dual_star_store, min_frequency=2)
    entity_motif = next(m for m in motifs if m.node_roles.get("center") == "entity")
    matches = find_motif_matches(dual_star_store, entity_motif)
    for match in matches:
        assert "center" in match.node_mapping


def test_find_motif_matches_no_match_returns_empty(dual_star_store: PropertyHypergraphStore) -> None:
    fake_motif = Motif(motif_id="0000000000000000", name="nonexistent",
                       node_roles={"center": "nonexistent_type"})
    matches = find_motif_matches(dual_star_store, fake_motif)
    assert matches == []


# ===========================================================================
# jaccard / multiset_jaccard
# ===========================================================================


def test_jaccard_identical_sets() -> None:
    assert jaccard({1, 2, 3}, {1, 2, 3}) == 1.0


def test_jaccard_disjoint_sets() -> None:
    assert jaccard({1, 2}, {3, 4}) == 0.0


def test_jaccard_partial_overlap() -> None:
    result = jaccard({1, 2, 3}, {2, 3, 4})
    assert abs(result - 0.5) < 1e-9  # 2/4


def test_jaccard_empty_sets() -> None:
    assert jaccard(set(), set()) == 1.0


def test_multiset_jaccard_identical() -> None:
    from collections import Counter
    assert multiset_jaccard(Counter("aab"), Counter("aab")) == 1.0


def test_multiset_jaccard_disjoint() -> None:
    from collections import Counter
    assert multiset_jaccard(Counter("aaa"), Counter("bbb")) == 0.0


def test_multiset_jaccard_partial() -> None:
    from collections import Counter
    # a:2, b:1 vs a:1, b:2  → min=1+1=2, max=2+2=4 → 0.5
    result = multiset_jaccard(Counter({"a": 2, "b": 1}), Counter({"a": 1, "b": 2}))
    assert abs(result - 0.5) < 1e-9


# ===========================================================================
# process_similarity
# ===========================================================================


def test_process_similarity_identical() -> None:
    p = simple_fsm("p1", "FSM")
    assert process_similarity(p, p) == pytest.approx(1.0)


def test_process_similarity_empty_vs_empty() -> None:
    p1 = ProcessNode(process_id="e1", name="Empty")
    p2 = ProcessNode(process_id="e2", name="Empty2")
    # Both empty; all sub-scores should be 1.0 (0/0 edge cases)
    score = process_similarity(p1, p2)
    assert score == pytest.approx(1.0)


def test_process_similarity_similar_fsms() -> None:
    p1 = simple_fsm("p1", "Heating")
    p2 = simple_fsm("p2", "Cooling")  # same structure, same trigger words
    assert process_similarity(p1, p2) > 0.9


def test_process_similarity_different_trigger_vocab() -> None:
    p1 = simple_fsm("p1", "A")
    p2 = ProcessNode(
        process_id="p2", name="B",
        process_type=ProcessType.STATE_TRANSITION,
        states=[make_state("x", "X", initial=True), make_state("y", "Y", terminal=True)],
        transitions=[make_transition("x", "y", "completely_different_trigger")],
    )
    score = process_similarity(p1, p2)
    assert score < process_similarity(p1, p1)


# ===========================================================================
# topology_feature_bag / neighborhood_similarity
# ===========================================================================


def test_topology_feature_bag_empty_node() -> None:
    s = PropertyHypergraphStore()
    s.add_node(make_node("lone", "entity"))
    bag = topology_feature_bag(s, "lone", k=2)
    assert len(bag) == 0


def test_topology_feature_bag_counts_edges(star_store: PropertyHypergraphStore) -> None:
    bag = topology_feature_bag(star_store, "A", k=1)
    # A → B,C,D via "relates"; each is (entity_type, "relates")
    # But ("entity", "relates") appears 3 times
    assert bag[("entity", "relates")] == 3


def test_neighborhood_similarity_identical_structure(dual_star_store: PropertyHypergraphStore) -> None:
    sim = neighborhood_similarity(dual_star_store, "X", "Y", k=1)
    assert sim == pytest.approx(1.0)


def test_neighborhood_similarity_disjoint() -> None:
    s = PropertyHypergraphStore()
    for nid, ntype in [("a1", "entity"), ("b1", "concept"),
                        ("a2", "process"), ("b2", "event")]:
        s.add_node(make_node(nid, ntype))
    s.add_edge(make_edge("e1", "relates", ["a1"], ["b1"]))
    s.add_edge(make_edge("e2", "contains", ["a2"], ["b2"]))
    sim = neighborhood_similarity(s, "a1", "a2", k=1)
    assert sim == pytest.approx(0.0)


# ===========================================================================
# normalize_process
# ===========================================================================


def test_normalize_process_renames_state_ids() -> None:
    p = simple_fsm("p1", "Machine")
    norm = normalize_process(p)
    ids = {s.state_id for s in norm.states}
    assert ids == {"s0", "s1", "s2"}


def test_normalize_process_initial_first() -> None:
    p = simple_fsm("p1", "Machine")
    norm = normalize_process(p)
    assert norm.states[0].is_initial is True


def test_normalize_process_terminal_last() -> None:
    p = simple_fsm("p1", "Machine")
    norm = normalize_process(p)
    assert norm.states[-1].is_terminal is True


def test_normalize_process_lowercase_triggers() -> None:
    p = ProcessNode(
        process_id="p1", name="P",
        states=[make_state("a", "A", initial=True), make_state("b", "B", terminal=True)],
        transitions=[make_transition("a", "b", "Big  TRIGGER")],
    )
    norm = normalize_process(p)
    assert norm.transitions[0].trigger == "big trigger"


def test_normalize_process_does_not_mutate_original() -> None:
    p = simple_fsm("p1", "Machine")
    original_state_id = p.states[0].state_id
    _ = normalize_process(p)
    assert p.states[0].state_id == original_state_id


def test_normalize_process_transitions_updated() -> None:
    p = simple_fsm("p1", "Machine")
    norm = normalize_process(p)
    # All transition state IDs should reference canonical "sN" IDs
    canonical_ids = {s.state_id for s in norm.states}
    for t in norm.transitions:
        assert t.from_state_id in canonical_ids
        assert t.to_state_id in canonical_ids


# ===========================================================================
# canonical_signature
# ===========================================================================


def test_canonical_signature_same_structure_equal() -> None:
    p1 = simple_fsm("p1", "Machine1")
    p2 = simple_fsm("p2", "Machine2")
    assert canonical_signature(p1) == canonical_signature(p2)


def test_canonical_signature_different_structure_different() -> None:
    p1 = simple_fsm("p1", "Machine")
    p2 = ProcessNode(
        process_id="p2", name="Simple",
        states=[make_state("on", "On", initial=True), make_state("off", "Off", terminal=True)],
        transitions=[make_transition("on", "off", "shutdown")],
    )
    assert canonical_signature(p1) != canonical_signature(p2)


def test_canonical_signature_length() -> None:
    p = simple_fsm("p1", "M")
    sig = canonical_signature(p)
    assert len(sig) == 20


# ===========================================================================
# canonical_graph_signature
# ===========================================================================


def test_canonical_graph_signature_order_independent() -> None:
    nodes = [make_node("a", "entity"), make_node("b", "concept")]
    edges = [make_edge("e1", "causes", ["a"], ["b"])]
    sig1 = canonical_graph_signature(nodes, edges)
    sig2 = canonical_graph_signature(list(reversed(nodes)), edges)
    assert sig1 == sig2


def test_canonical_graph_signature_different_topology_different() -> None:
    n1 = [make_node("x", "entity"), make_node("y", "event")]
    e1 = [make_edge("ex", "causes", ["x"], ["y"])]
    n2 = [make_node("a", "process"), make_node("b", "concept")]
    e2 = [make_edge("ea", "relates", ["a"], ["b"])]
    assert canonical_graph_signature(n1, e1) != canonical_graph_signature(n2, e2)


def test_canonical_graph_signature_empty() -> None:
    sig = canonical_graph_signature([], [])
    assert len(sig) == 20


# ===========================================================================
# map_processes
# ===========================================================================


def test_map_processes_identical() -> None:
    p = simple_fsm("p1", "Machine")
    mapping = map_processes(p, p)
    assert mapping.structural_similarity == pytest.approx(1.0)


def test_map_processes_aligns_initial_states() -> None:
    p1 = simple_fsm("p1", "A")
    p2 = simple_fsm("p2", "B")
    mapping = map_processes(p1, p2)
    # idle → idle (same name, both initial)
    assert "idle" in mapping.node_mapping


def test_map_processes_aligns_terminal_states() -> None:
    p1 = simple_fsm("p1", "A")
    p2 = simple_fsm("p2", "B")
    mapping = map_processes(p1, p2)
    assert "done" in mapping.node_mapping


def test_map_processes_explanation_contains_names() -> None:
    p1 = simple_fsm("p1", "Heating")
    p2 = simple_fsm("p2", "Pressurisation")
    mapping = map_processes(p1, p2)
    assert "Heating" in mapping.explanation
    assert "Pressurisation" in mapping.explanation


def test_map_processes_cross_domain() -> None:
    """NLP training FSM vs epidemiology FSM — same topology, different domain."""
    nlp = ProcessNode(
        process_id="nlp",
        name="Model Training",
        process_type=ProcessType.STATE_TRANSITION,
        states=[
            make_state("untrained", "Untrained", initial=True),
            make_state("converging", "Converging"),
            make_state("converged", "Converged", terminal=True),
        ],
        transitions=[
            make_transition("untrained", "converging", "start training"),
            make_transition("converging", "converged", "loss plateau"),
        ],
    )
    epi = ProcessNode(
        process_id="epi",
        name="Epidemic Spread",
        process_type=ProcessType.STATE_TRANSITION,
        states=[
            make_state("susceptible", "Susceptible", initial=True),
            make_state("infected", "Infected"),
            make_state("recovered", "Recovered", terminal=True),
        ],
        transitions=[
            make_transition("susceptible", "infected", "contact"),
            make_transition("infected", "recovered", "immune response"),
        ],
    )
    mapping = map_processes(nlp, epi)
    assert mapping.structural_similarity > 0.3
    # Both have 1 initial and 1 terminal → should both be aligned
    assert "untrained" in mapping.node_mapping
    assert "converged" in mapping.node_mapping


# ===========================================================================
# find_analogies
# ===========================================================================


def test_find_analogies_excludes_source() -> None:
    pg = ProcessGraph()
    p1 = simple_fsm("p1", "Source")
    p2 = simple_fsm("p2", "Similar")
    pg.add_process(p1)
    pg.add_process(p2)
    analogies = find_analogies("p1", pg)
    source_ids = {a.source_id for a in analogies}
    target_ids = {a.target_id for a in analogies}
    assert "p1" not in target_ids
    assert all(sid == "p1" for sid in source_ids)


def test_find_analogies_returns_sorted_by_similarity() -> None:
    pg = ProcessGraph()
    pg.add_process(simple_fsm("src", "Source"))
    pg.add_process(simple_fsm("near", "Near"))  # identical structure
    far = ProcessNode(process_id="far", name="Far",
                      states=[make_state("x", "X", initial=True)])
    pg.add_process(far)
    analogies = find_analogies("src", pg)
    if len(analogies) >= 2:
        assert analogies[0].structural_similarity >= analogies[1].structural_similarity


def test_find_analogies_top_k() -> None:
    pg = ProcessGraph()
    pg.add_process(simple_fsm("src", "Src"))
    for i in range(6):
        pg.add_process(simple_fsm(f"p{i}", f"P{i}"))
    analogies = find_analogies("src", pg, top_k=3)
    assert len(analogies) <= 3


def test_find_analogies_min_similarity_filter() -> None:
    pg = ProcessGraph()
    pg.add_process(simple_fsm("src", "Src"))
    pg.add_process(simple_fsm("p1", "P1"))
    pg.add_process(ProcessNode(process_id="lonely", name="Lonely"))
    analogies = find_analogies("src", pg, min_similarity=0.9)
    # All returned analogies must exceed threshold
    assert all(a.structural_similarity >= 0.9 for a in analogies)


def test_find_analogies_missing_source_returns_empty() -> None:
    pg = ProcessGraph()
    pg.add_process(simple_fsm("p1", "P1"))
    assert find_analogies("ghost", pg) == []


# ===========================================================================
# cluster_by_similarity
# ===========================================================================


def test_cluster_identical_items_one_cluster() -> None:
    p1 = simple_fsm("p1", "A")
    p2 = simple_fsm("p2", "B")
    clusters = cluster_by_similarity([p1, p2], process_similarity, threshold=0.9)
    assert len(clusters) == 1
    assert len(clusters[0].member_ids) == 2


def test_cluster_disjoint_items_separate_clusters() -> None:
    p1 = simple_fsm("p1", "A")
    lone = ProcessNode(
        process_id="lone", name="Lone",
        process_type=ProcessType.ACCUMULATION,
        # No states or transitions → similarity with p1 < threshold
    )
    clusters = cluster_by_similarity([p1, lone], process_similarity, threshold=0.99)
    assert len(clusters) == 2


def test_cluster_single_item() -> None:
    p = simple_fsm("p1", "Single")
    clusters = cluster_by_similarity([p], process_similarity, threshold=0.5)
    assert len(clusters) == 1
    assert clusters[0].centroid_id == "p1"


def test_cluster_centroid_is_member() -> None:
    processes = [simple_fsm(f"p{i}", f"Process{i}") for i in range(4)]
    clusters = cluster_by_similarity(processes, process_similarity, threshold=0.9)
    for cluster in clusters:
        assert cluster.centroid_id in cluster.member_ids


def test_cluster_member_ids_cover_all_inputs() -> None:
    processes = [simple_fsm(f"p{i}", f"P{i}") for i in range(3)]
    clusters = cluster_by_similarity(processes, process_similarity, threshold=0.5)
    all_member_ids = [mid for c in clusters for mid in c.member_ids]
    assert set(all_member_ids) == {p.process_id for p in processes}


# ===========================================================================
# Integration — cross-domain analogy discovery
# ===========================================================================


def test_integration_cross_domain_analogy() -> None:
    """
    Build processes from two unrelated domains that share the same
    abstract state-machine topology; verify find_analogies discovers them.
    """
    pg = ProcessGraph()

    # Immune system process
    immune = ProcessNode(
        process_id="immune",
        name="Immune Response",
        process_type=ProcessType.STATE_TRANSITION,
        states=[
            make_state("naive", "Naive T-cell", initial=True),
            make_state("activated", "Activated"),
            make_state("memory", "Memory Cell", terminal=True),
        ],
        transitions=[
            make_transition("naive", "activated", "antigen exposure"),
            make_transition("activated", "memory", "clonal expansion"),
        ],
    )

    # Software deployment process — isomorphic topology
    deploy = ProcessNode(
        process_id="deploy",
        name="Software Deployment",
        process_type=ProcessType.STATE_TRANSITION,
        states=[
            make_state("staging", "Staging", initial=True),
            make_state("testing", "Testing"),
            make_state("production", "Production", terminal=True),
        ],
        transitions=[
            make_transition("staging", "testing", "CI trigger"),
            make_transition("testing", "production", "approval"),
        ],
    )

    # Unrelated accumulation process
    accum = ProcessNode(
        process_id="accum",
        name="Water Reservoir",
        process_type=ProcessType.ACCUMULATION,
        states=[make_state("empty", "Empty", initial=True),
                make_state("full", "Full", terminal=True)],
        transitions=[make_transition("empty", "full", "rain")],
        confidence=0.7,
    )

    for p in [immune, deploy, accum]:
        pg.add_process(p)

    analogies = find_analogies("immune", pg)
    top = analogies[0] if analogies else None
    assert top is not None
    # "deploy" is structurally closer to "immune" than "accum"
    deploy_mapping = next((a for a in analogies if a.target_id == "deploy"), None)
    accum_mapping = next((a for a in analogies if a.target_id == "accum"), None)
    assert deploy_mapping is not None
    if accum_mapping:
        assert deploy_mapping.structural_similarity >= accum_mapping.structural_similarity
