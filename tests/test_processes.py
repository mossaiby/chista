"""
Phase 6 — Process Graph Layer tests.

Covers:
- ProcessType enum values
- ProcessState defaults and fields
- Transition defaults and fields
- ProcessNode helpers (get_state, initial_states, terminal_states,
  transitions_from, transitions_to)
- ProcessGraph CRUD (add/get/update/remove process)
- ProcessGraph cross-edges (add, get_from, get_to, relation filter)
- ProcessGraph query by type
- ProcessGraph subprocesses and root processes
- ProcessGraph topology helpers (triggered_processes, causal_descendants,
  feedback_partners)
- Persistence round-trip via SQLite file
- Composition: compose_process — parent creation, child parent_id update
- Composition: abstract_over — abstract_of field, abstracts edge
- Composition: specialize_process — inherits states/transitions, specializes field
- Composition: inherit_transitions — adds missing transitions, skips duplicates
- Composition: get_full_hierarchy — BFS subtree list
- Composition: flatten_transitions — aggregates all transitions in hierarchy
- ProcessGraph.process_count()
- Integration: state-machine process with multiple states and transitions
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from processes import (
    ProcessGraph,
    ProcessNode,
    ProcessState,
    ProcessType,
    REL_ABSTRACTS,
    REL_CAUSES,
    REL_FEEDBACK,
    REL_PART_OF,
    REL_SPECIALIZES,
    REL_TRANSITION,
    Transition,
    abstract_over,
    compose_process,
    flatten_transitions,
    get_full_hierarchy,
    inherit_transitions,
    specialize_process,
)
from graphs import PropertyHypergraphStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_state(sid: str, name: str, initial: bool = False, terminal: bool = False) -> ProcessState:
    return ProcessState(
        state_id=sid, name=name, is_initial=initial, is_terminal=terminal
    )


def make_transition(frm: str, to: str, trigger: str = "tick") -> Transition:
    return Transition(from_state_id=frm, to_state_id=to, trigger=trigger)


def simple_process(pid: str, name: str, ptype: ProcessType = ProcessType.GENERIC) -> ProcessNode:
    return ProcessNode(process_id=pid, name=name, process_type=ptype)


def state_machine_process(pid: str, name: str) -> ProcessNode:
    """Three-state linear machine: idle → active → done."""
    return ProcessNode(
        process_id=pid,
        name=name,
        process_type=ProcessType.STATE_TRANSITION,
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
def pg() -> ProcessGraph:
    return ProcessGraph()


# ===========================================================================
# Models
# ===========================================================================


def test_process_type_values() -> None:
    assert ProcessType.STATE_TRANSITION.value == "state_transition"
    assert ProcessType.ACCUMULATION.value == "accumulation"
    assert ProcessType.THRESHOLD_EVENT.value == "threshold_event"
    assert ProcessType.FEEDBACK.value == "feedback"
    assert ProcessType.CASCADING_FAILURE.value == "cascading_failure"
    assert ProcessType.STABILIZATION.value == "stabilization"
    assert ProcessType.GENERIC.value == "generic"


def test_process_state_defaults() -> None:
    s = ProcessState(state_id="s1", name="Start")
    assert s.is_initial is False
    assert s.is_terminal is False
    assert s.confidence == 1.0
    assert s.properties == {}


def test_transition_defaults() -> None:
    t = Transition(from_state_id="a", to_state_id="b", trigger="event")
    assert t.condition is None
    assert t.confidence == 1.0
    assert t.properties == {}


def test_process_node_defaults() -> None:
    p = ProcessNode(process_id="p1", name="Test")
    assert p.process_type == ProcessType.GENERIC
    assert p.states == []
    assert p.transitions == []
    assert p.confidence == 1.0
    assert p.parent_id is None
    assert p.children_ids == []
    assert p.abstract_of == []
    assert p.specializes is None


def test_process_node_get_state() -> None:
    p = state_machine_process("p1", "Machine")
    s = p.get_state("idle")
    assert s is not None
    assert s.name == "Idle"
    assert p.get_state("nonexistent") is None


def test_process_node_initial_and_terminal_states() -> None:
    p = state_machine_process("p1", "Machine")
    initials = p.initial_states()
    terminals = p.terminal_states()
    assert len(initials) == 1
    assert initials[0].state_id == "idle"
    assert len(terminals) == 1
    assert terminals[0].state_id == "done"


def test_process_node_transitions_from_to() -> None:
    p = state_machine_process("p1", "Machine")
    from_idle = p.transitions_from("idle")
    assert len(from_idle) == 1
    assert from_idle[0].to_state_id == "active"
    to_done = p.transitions_to("done")
    assert len(to_done) == 1
    assert to_done[0].from_state_id == "active"


# ===========================================================================
# ProcessGraph CRUD
# ===========================================================================


def test_graph_add_get_process(pg: ProcessGraph) -> None:
    p = simple_process("p1", "MyProcess", ProcessType.ACCUMULATION)
    pg.add_process(p)
    retrieved = pg.get_process("p1")
    assert retrieved is not None
    assert retrieved.process_id == "p1"
    assert retrieved.name == "MyProcess"
    assert retrieved.process_type == ProcessType.ACCUMULATION


def test_graph_get_missing_returns_none(pg: ProcessGraph) -> None:
    assert pg.get_process("ghost") is None


def test_graph_remove_process(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("p1", "P1"))
    assert pg.remove_process("p1") is True
    assert pg.get_process("p1") is None
    assert pg.remove_process("absent") is False


def test_graph_update_process(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("p1", "Old"))
    updated = ProcessNode(process_id="p1", name="New",
                          process_type=ProcessType.FEEDBACK)
    pg.update_process(updated)
    retrieved = pg.get_process("p1")
    assert retrieved is not None
    assert retrieved.name == "New"
    assert retrieved.process_type == ProcessType.FEEDBACK


def test_graph_process_count(pg: ProcessGraph) -> None:
    assert pg.process_count() == 0
    pg.add_process(simple_process("p1", "A"))
    pg.add_process(simple_process("p2", "B"))
    assert pg.process_count() == 2


def test_graph_preserves_states_and_transitions(pg: ProcessGraph) -> None:
    p = state_machine_process("sm1", "StateMachine")
    pg.add_process(p)
    retrieved = pg.get_process("sm1")
    assert retrieved is not None
    assert len(retrieved.states) == 3
    assert len(retrieved.transitions) == 2
    assert retrieved.initial_states()[0].state_id == "idle"


def test_graph_preserves_provenance(pg: ProcessGraph) -> None:
    p = ProcessNode(
        process_id="p1",
        name="Tracked",
        provenance={"doc_id": "d1", "chunk_id": "c3"},
    )
    pg.add_process(p)
    retrieved = pg.get_process("p1")
    assert retrieved is not None
    assert retrieved.provenance["doc_id"] == "d1"


# ===========================================================================
# Cross-process edges
# ===========================================================================


def test_graph_add_cross_edge(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("a", "A"))
    pg.add_process(simple_process("b", "B"))
    eid = pg.add_cross_edge("a", "b", REL_TRANSITION, confidence=0.8)
    assert eid is not None
    edges = pg.get_cross_edges_from("a")
    assert len(edges) == 1
    assert edges[0].relation == REL_TRANSITION
    assert edges[0].confidence == 0.8


def test_graph_cross_edges_to(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("a", "A"))
    pg.add_process(simple_process("b", "B"))
    pg.add_cross_edge("a", "b", REL_CAUSES)
    edges = pg.get_cross_edges_to("b")
    assert len(edges) == 1
    assert edges[0].relation == REL_CAUSES


def test_graph_cross_edge_relation_filter(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("a", "A"))
    pg.add_process(simple_process("b", "B"))
    pg.add_process(simple_process("c", "C"))
    pg.add_cross_edge("a", "b", REL_TRANSITION)
    pg.add_cross_edge("a", "c", REL_CAUSES)
    only_transition = pg.get_cross_edges_from("a", relation=REL_TRANSITION)
    assert len(only_transition) == 1
    assert only_transition[0].target_ids == ["b"]


# ===========================================================================
# ProcessGraph queries
# ===========================================================================


def test_graph_query_by_type(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("p1", "A", ProcessType.FEEDBACK))
    pg.add_process(simple_process("p2", "B", ProcessType.FEEDBACK))
    pg.add_process(simple_process("p3", "C", ProcessType.ACCUMULATION))
    feedback = pg.get_processes_by_type(ProcessType.FEEDBACK)
    assert len(feedback) == 2
    assert all(p.process_type == ProcessType.FEEDBACK for p in feedback)


def test_graph_root_processes(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("root1", "Root1"))
    pg.add_process(simple_process("root2", "Root2"))
    child = ProcessNode(process_id="child", name="Child", parent_id="root1")
    pg.add_process(child)
    roots = pg.get_root_processes()
    root_ids = {r.process_id for r in roots}
    assert "root1" in root_ids
    assert "root2" in root_ids
    assert "child" not in root_ids


def test_graph_subprocesses(pg: ProcessGraph) -> None:
    parent = ProcessNode(
        process_id="parent", name="Parent", children_ids=["c1", "c2"]
    )
    c1 = ProcessNode(process_id="c1", name="C1", parent_id="parent")
    c2 = ProcessNode(process_id="c2", name="C2", parent_id="parent")
    for p in [parent, c1, c2]:
        pg.add_process(p)
    children = pg.get_subprocesses("parent")
    cids = {c.process_id for c in children}
    assert cids == {"c1", "c2"}


# ===========================================================================
# ProcessGraph topology helpers
# ===========================================================================


def test_graph_triggered_processes(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("trigger_src", "Source"))
    pg.add_process(simple_process("triggered", "Triggered"))
    pg.add_cross_edge("trigger_src", "triggered", REL_TRANSITION)
    results = pg.get_triggered_processes("trigger_src")
    assert any(p.process_id == "triggered" for p in results)


def test_graph_causal_descendants(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("cause", "Cause"))
    pg.add_process(simple_process("effect", "Effect"))
    pg.add_cross_edge("cause", "effect", REL_CAUSES)
    descendants = pg.get_causal_descendants("cause")
    assert any(p.process_id == "effect" for p in descendants)


def test_graph_feedback_partners(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("a", "A"))
    pg.add_process(simple_process("b", "B"))
    pg.add_cross_edge("a", "b", REL_FEEDBACK)
    partners = pg.get_feedback_partners("a")
    assert any(p.process_id == "b" for p in partners)
    # Also check from "b"'s perspective (incoming edge)
    partners_b = pg.get_feedback_partners("b")
    assert any(p.process_id == "a" for p in partners_b)


# ===========================================================================
# Persistence round-trip
# ===========================================================================


def test_process_graph_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "proc.db"
    with PropertyHypergraphStore(db_path=db_file) as store:
        pg1 = ProcessGraph(store=store)
        p = ProcessNode(
            process_id="stable1",
            name="Stabilisation",
            process_type=ProcessType.STABILIZATION,
            description="Returns to equilibrium",
            provenance={"doc": "paper1"},
            states=[make_state("perturbed", "Perturbed", initial=True),
                    make_state("equilibrium", "Equilibrium", terminal=True)],
            transitions=[make_transition("perturbed", "equilibrium", "damping")],
        )
        pg1.add_process(p)

    with PropertyHypergraphStore(db_path=db_file) as store2:
        pg2 = ProcessGraph(store=store2)
        reloaded = pg2.get_process("stable1")
        assert reloaded is not None
        assert reloaded.process_type == ProcessType.STABILIZATION
        assert reloaded.description == "Returns to equilibrium"
        assert reloaded.provenance["doc"] == "paper1"
        assert len(reloaded.states) == 2
        assert len(reloaded.transitions) == 1
        assert reloaded.transitions[0].trigger == "damping"


# ===========================================================================
# Composition — compose_process
# ===========================================================================


def test_compose_process_creates_parent(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("c1", "Child1"))
    pg.add_process(simple_process("c2", "Child2"))
    parent = compose_process("BigProcess", ["c1", "c2"], pg)
    assert pg.get_process(parent.process_id) is not None
    assert set(parent.children_ids) == {"c1", "c2"}


def test_compose_process_updates_child_parent_id(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("c1", "Child1"))
    parent = compose_process("Big", ["c1"], pg)
    c1 = pg.get_process("c1")
    assert c1 is not None
    assert c1.parent_id == parent.process_id


def test_compose_process_part_of_edges(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("c1", "Child1"))
    parent = compose_process("Big", ["c1"], pg)
    # part_of edge from c1 → parent
    edges = pg.get_cross_edges_from("c1", relation=REL_PART_OF)
    assert any(parent.process_id in e.target_ids for e in edges)


# ===========================================================================
# Composition — abstract_over
# ===========================================================================


def test_abstract_over_creates_abstraction(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("concrete1", "C1"))
    pg.add_process(simple_process("concrete2", "C2"))
    abstraction = abstract_over(["concrete1", "concrete2"], "AbstractProc", pg)
    retrieved = pg.get_process(abstraction.process_id)
    assert retrieved is not None
    assert set(retrieved.abstract_of) == {"concrete1", "concrete2"}


def test_abstract_over_adds_abstracts_edges(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("c1", "C1"))
    abstraction = abstract_over(["c1"], "Abs", pg)
    edges = pg.get_cross_edges_from(abstraction.process_id, relation=REL_ABSTRACTS)
    assert any("c1" in e.target_ids for e in edges)


# ===========================================================================
# Composition — specialize_process
# ===========================================================================


def test_specialize_inherits_states(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    specialised = specialize_process("base", "Specialised", pg)
    assert len(specialised.states) == len(base.states)


def test_specialize_inherits_transitions(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    specialised = specialize_process("base", "Specialised", pg)
    assert len(specialised.transitions) == len(base.transitions)


def test_specialize_records_specializes_field(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    specialised = specialize_process("base", "Specialised", pg)
    retrieved = pg.get_process(specialised.process_id)
    assert retrieved is not None
    assert retrieved.specializes == "base"


def test_specialize_adds_extra_states(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    extra = [make_state("error", "Error", terminal=True)]
    specialised = specialize_process("base", "WithError", pg, extra_states=extra)
    assert len(specialised.states) == len(base.states) + 1
    sids = {s.state_id for s in specialised.states}
    assert "error" in sids


def test_specialize_unknown_base_raises(pg: ProcessGraph) -> None:
    with pytest.raises(KeyError):
        specialize_process("nonexistent", "Bad", pg)


def test_specialize_adds_specializes_edge(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    specialised = specialize_process("base", "Spec", pg)
    edges = pg.get_cross_edges_from(specialised.process_id, relation=REL_SPECIALIZES)
    assert any("base" in e.target_ids for e in edges)


# ===========================================================================
# Composition — inherit_transitions
# ===========================================================================


def test_inherit_transitions_adds_missing(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    target = ProcessNode(
        process_id="target",
        name="Target",
        states=[make_state("idle", "Idle", initial=True),
                make_state("active", "Active"),
                make_state("done", "Done", terminal=True)],
    )
    pg.add_process(target)
    added = inherit_transitions("base", "target", pg)
    assert len(added) == 2
    t_updated = pg.get_process("target")
    assert t_updated is not None
    assert len(t_updated.transitions) == 2


def test_inherit_transitions_skips_duplicates(pg: ProcessGraph) -> None:
    base = state_machine_process("base", "Base")
    pg.add_process(base)
    # Target already has one of the base transitions
    target = ProcessNode(
        process_id="target2",
        name="Target2",
        states=base.states[:],
        transitions=[make_transition("idle", "active", "start")],  # already exists
    )
    pg.add_process(target)
    added = inherit_transitions("base", "target2", pg)
    # Only the missing "active→done" transition should be added
    assert len(added) == 1
    assert added[0].from_state_id == "active"


def test_inherit_transitions_unknown_base_raises(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("t", "T"))
    with pytest.raises(KeyError):
        inherit_transitions("ghost_base", "t", pg)


def test_inherit_transitions_unknown_target_raises(pg: ProcessGraph) -> None:
    pg.add_process(state_machine_process("base", "Base"))
    with pytest.raises(KeyError):
        inherit_transitions("base", "ghost_target", pg)


# ===========================================================================
# Composition — get_full_hierarchy / flatten_transitions
# ===========================================================================


def test_get_full_hierarchy_includes_root(pg: ProcessGraph) -> None:
    pg.add_process(simple_process("root", "Root"))
    hierarchy = get_full_hierarchy("root", pg)
    assert len(hierarchy) >= 1
    assert hierarchy[0].process_id == "root"


def test_get_full_hierarchy_includes_descendants(pg: ProcessGraph) -> None:
    grandparent = ProcessNode(
        process_id="gp", name="GP", children_ids=["p"]
    )
    parent = ProcessNode(
        process_id="p", name="Parent", parent_id="gp", children_ids=["ch"]
    )
    child = ProcessNode(process_id="ch", name="Child", parent_id="p")
    for proc in [grandparent, parent, child]:
        pg.add_process(proc)
    hierarchy = get_full_hierarchy("gp", pg)
    pids = {h.process_id for h in hierarchy}
    assert pids == {"gp", "p", "ch"}


def test_get_full_hierarchy_missing_root_returns_empty(pg: ProcessGraph) -> None:
    assert get_full_hierarchy("ghost", pg) == []


def test_flatten_transitions_aggregates(pg: ProcessGraph) -> None:
    parent = ProcessNode(
        process_id="parent", name="Parent", children_ids=["child1"]
    )
    child1 = state_machine_process("child1", "Child1")
    child1 = ProcessNode(
        process_id="child1",
        name="Child1",
        parent_id="parent",
        process_type=ProcessType.STATE_TRANSITION,
        states=child1.states,
        transitions=child1.transitions,
    )
    for proc in [parent, child1]:
        pg.add_process(proc)
    transitions = flatten_transitions("parent", pg)
    assert len(transitions) == 2  # from child1's state machine


# ===========================================================================
# Integration — cascading failure graph
# ===========================================================================


def test_cascading_failure_scenario() -> None:
    """Build a small cascading failure chain and verify topology."""
    pg = ProcessGraph()

    disk_failure = ProcessNode(
        process_id="disk_fail",
        name="Disk Failure",
        process_type=ProcessType.CASCADING_FAILURE,
        states=[
            make_state("ok", "Healthy", initial=True),
            make_state("failed", "Failed", terminal=True),
        ],
        transitions=[make_transition("ok", "failed", "sector_error")],
        confidence=0.95,
    )
    db_crash = ProcessNode(
        process_id="db_crash",
        name="Database Crash",
        process_type=ProcessType.CASCADING_FAILURE,
    )
    service_down = ProcessNode(
        process_id="svc_down",
        name="Service Down",
        process_type=ProcessType.CASCADING_FAILURE,
    )

    pg.add_process(disk_failure)
    pg.add_process(db_crash)
    pg.add_process(service_down)
    pg.add_cross_edge("disk_fail", "db_crash", REL_CAUSES, confidence=0.9)
    pg.add_cross_edge("db_crash", "svc_down", REL_CAUSES, confidence=0.85)

    # Verify causal chain
    step1 = pg.get_causal_descendants("disk_fail")
    assert any(p.process_id == "db_crash" for p in step1)
    step2 = pg.get_causal_descendants("db_crash")
    assert any(p.process_id == "svc_down" for p in step2)

    # Verify state machine
    r = pg.get_process("disk_fail")
    assert r is not None
    assert len(r.states) == 2
    assert r.confidence == 0.95


def test_feedback_system_scenario() -> None:
    """Build a positive feedback loop and verify bidirectional discovery."""
    pg = ProcessGraph()
    for pid, name in [("heat", "Heating"), ("pressure", "Pressurisation")]:
        pg.add_process(ProcessNode(
            process_id=pid, name=name, process_type=ProcessType.FEEDBACK
        ))
    pg.add_cross_edge("heat", "pressure", REL_FEEDBACK)
    pg.add_cross_edge("pressure", "heat", REL_FEEDBACK)

    heat_partners = pg.get_feedback_partners("heat")
    pressure_partners = pg.get_feedback_partners("pressure")
    assert any(p.process_id == "pressure" for p in heat_partners)
    assert any(p.process_id == "heat" for p in pressure_partners)
