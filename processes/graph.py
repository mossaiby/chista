"""
ProcessGraph — process-centric graph layer built on the Phase 5 hypergraph store.

Storage conventions
-------------------
Each :class:`~processes.models.ProcessNode` is stored as a
:class:`~graphs.Node` with:

  ``node_type``    = ``"process"``
  ``properties``   includes ``process_type``, ``description``, ``states``
                   (serialised), ``transitions`` (serialised), ``abstract_of``,
                   ``specializes``

Process states are stored **inline** in the parent process's ``properties``
dict (they are not separate graph nodes) for simplicity.  Transitions *between
processes* (cross-process edges) are stored as :class:`~graphs.Edge` objects
in the hypergraph.

Intra-process state transitions are stored inline in
``ProcessNode.transitions`` only; they do not appear as hypergraph edges.

Cross-process edge relations
-----------------------------
``"transition"``   — one process leads to / triggers another
``"causes"``       — causal influence between processes
``"triggers"``     — external event triggers a process
``"part_of"``      — sub-process membership (mirrors hierarchy fields)
``"specializes"``  — specialisation relationship
``"abstracts"``    — abstraction captures a set of concrete processes
``"feedback"``     — feedback loop connection
``"stabilizes"``   — stabilisation link

Public API
----------
ProcessGraph(store)           — wrap an existing store or create an in-memory one
add_process(process)          — persist a ProcessNode; return process_id
get_process(process_id)       — retrieve ProcessNode by ID
remove_process(process_id)    — delete a process (does not cascade to edges)
update_process(process)       — upsert a ProcessNode
add_cross_edge(src, tgt, rel, …) — add a typed edge between two process nodes
get_cross_edges_from(pid)     — outgoing cross-process edges
get_cross_edges_to(pid)       — incoming cross-process edges
get_processes_by_type(ptype)  — all processes with a given ProcessType
get_subprocesses(pid)         — direct child processes
get_root_processes()          — processes with no parent
process_count()               — total process count
"""

from __future__ import annotations

import json
from typing import Any

from graphs import Edge, Node, PropertyHypergraphStore
from graphs._utils import make_gid

from .models import ProcessNode, ProcessState, ProcessType, Transition

# Relation constants
REL_TRANSITION = "transition"
REL_CAUSES = "causes"
REL_TRIGGERS = "triggers"
REL_PART_OF = "part_of"
REL_SPECIALIZES = "specializes"
REL_ABSTRACTS = "abstracts"
REL_FEEDBACK = "feedback"
REL_STABILIZES = "stabilizes"


class ProcessGraph:
    """Process-centric graph layer.

    Parameters
    ----------
    store:
        Backing :class:`~graphs.PropertyHypergraphStore`.  If ``None``, an
        in-memory store is created automatically.
    """

    def __init__(self, store: PropertyHypergraphStore | None = None) -> None:
        self._store = store if store is not None else PropertyHypergraphStore(":memory:")

    # ------------------------------------------------------------------
    # Process CRUD
    # ------------------------------------------------------------------

    def add_process(self, process: ProcessNode) -> str:
        """Persist *process* and return its ``process_id``."""
        node = _process_to_node(process)
        self._store.add_node(node)
        # Add part_of edges for children
        for child_id in process.children_ids:
            self._ensure_part_of_edge(child_id, process.process_id)
        # Add specializes edge
        if process.specializes:
            self._ensure_relation_edge(
                process.process_id, process.specializes, REL_SPECIALIZES
            )
        # Add abstracts edges
        for concrete_id in process.abstract_of:
            self._ensure_relation_edge(
                process.process_id, concrete_id, REL_ABSTRACTS
            )
        return process.process_id

    def get_process(self, process_id: str) -> ProcessNode | None:
        """Return the :class:`ProcessNode` with *process_id*, or ``None``."""
        node = self._store.get_node(process_id)
        if node is None or node.node_type != "process":
            return None
        return _node_to_process(node)

    def update_process(self, process: ProcessNode) -> None:
        """Upsert a :class:`ProcessNode`."""
        self.add_process(process)

    def remove_process(self, process_id: str) -> bool:
        """Remove a process node.  Returns ``True`` if it existed."""
        return self._store.remove_node(process_id)

    # ------------------------------------------------------------------
    # Cross-process edges
    # ------------------------------------------------------------------

    def add_cross_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        confidence: float = 1.0,
        properties: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> str:
        """Add a typed edge between two process nodes.

        Returns the generated ``edge_id``.
        """
        edge_id = make_gid("pedge", source_id, target_id, relation)
        edge = Edge(
            edge_id=edge_id,
            relation=relation,
            source_ids=[source_id],
            target_ids=[target_id],
            confidence=confidence,
            properties=properties or {},
            provenance=provenance or {},
        )
        self._store.add_edge(edge)
        return edge_id

    def get_cross_edges_from(
        self, process_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return outgoing cross-process edges for *process_id*."""
        return self._store.get_out_edges(process_id, relation=relation)

    def get_cross_edges_to(
        self, process_id: str, relation: str | None = None
    ) -> list[Edge]:
        """Return incoming cross-process edges for *process_id*."""
        return self._store.get_in_edges(process_id, relation=relation)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_processes_by_type(self, process_type: ProcessType) -> list[ProcessNode]:
        """Return all processes with the given :class:`ProcessType`."""
        nodes = self._store.query(
            {"node_type": "process", "properties": {"process_type": process_type.value}}
        )
        return [_node_to_process(n) for n in nodes]

    def get_subprocesses(self, process_id: str) -> list[ProcessNode]:
        """Return direct child processes of *process_id*."""
        children = self._store.get_children(process_id)
        return [_node_to_process(c) for c in children if c.node_type == "process"]

    def get_root_processes(self) -> list[ProcessNode]:
        """Return all processes with no parent."""
        nodes = self._store.query({"node_type": "process", "parent_id": None})
        return [_node_to_process(n) for n in nodes]

    def process_count(self) -> int:
        """Return the total number of process nodes."""
        return len(self._store.query({"node_type": "process"}))

    def get_all_processes(self) -> list[ProcessNode]:
        """Return all processes in the graph."""
        nodes = self._store.query({"node_type": "process"})
        return [_node_to_process(n) for n in nodes]

    # ------------------------------------------------------------------
    # Process-specific topology helpers
    # ------------------------------------------------------------------

    def get_triggered_processes(self, process_id: str) -> list[ProcessNode]:
        """Return processes that *process_id* triggers or transitions to."""
        edges = self.get_cross_edges_from(process_id, relation=REL_TRANSITION)
        edges += self.get_cross_edges_from(process_id, relation=REL_TRIGGERS)
        result: list[ProcessNode] = []
        for edge in edges:
            for tid in edge.target_ids:
                proc = self.get_process(tid)
                if proc:
                    result.append(proc)
        return result

    def get_causal_descendants(self, process_id: str) -> list[ProcessNode]:
        """Return processes causally downstream of *process_id*."""
        edges = self.get_cross_edges_from(process_id, relation=REL_CAUSES)
        result: list[ProcessNode] = []
        for edge in edges:
            for tid in edge.target_ids:
                proc = self.get_process(tid)
                if proc:
                    result.append(proc)
        return result

    def get_feedback_partners(self, process_id: str) -> list[ProcessNode]:
        """Return processes connected via a feedback edge."""
        out_edges = self.get_cross_edges_from(process_id, relation=REL_FEEDBACK)
        in_edges = self.get_cross_edges_to(process_id, relation=REL_FEEDBACK)
        result: list[ProcessNode] = []
        for edge in out_edges:
            for tid in edge.target_ids:
                proc = self.get_process(tid)
                if proc:
                    result.append(proc)
        for edge in in_edges:
            for sid in edge.source_ids:
                proc = self.get_process(sid)
                if proc:
                    result.append(proc)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_part_of_edge(self, child_id: str, parent_id: str) -> None:
        edge_id = make_gid("pedge", child_id, parent_id, REL_PART_OF)
        existing = self._store.get_edge(edge_id)
        if existing is None:
            self._store.add_edge(
                Edge(
                    edge_id=edge_id,
                    relation=REL_PART_OF,
                    source_ids=[child_id],
                    target_ids=[parent_id],
                )
            )

    def _ensure_relation_edge(
        self, source_id: str, target_id: str, relation: str
    ) -> None:
        edge_id = make_gid("pedge", source_id, target_id, relation)
        if self._store.get_edge(edge_id) is None:
            self._store.add_edge(
                Edge(
                    edge_id=edge_id,
                    relation=relation,
                    source_ids=[source_id],
                    target_ids=[target_id],
                )
            )


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _process_to_node(process: ProcessNode) -> Node:
    """Convert a :class:`ProcessNode` to a :class:`~graphs.Node`."""
    props: dict[str, Any] = {
        "name": process.name,
        "process_type": process.process_type.value,
        "description": process.description,
        "states": [_state_to_dict(s) for s in process.states],
        "transitions": [_transition_to_dict(t) for t in process.transitions],
        "abstract_of": process.abstract_of,
        "specializes": process.specializes,
    }
    props.update(process.properties)
    return Node(
        node_id=process.process_id,
        node_type="process",
        properties=props,
        confidence=process.confidence,
        provenance=process.provenance,
        parent_id=process.parent_id,
        children_ids=process.children_ids,
    )


def _node_to_process(node: Node) -> ProcessNode:
    """Convert a :class:`~graphs.Node` back to a :class:`ProcessNode`."""
    props = dict(node.properties)
    process_type = ProcessType(props.pop("process_type", ProcessType.GENERIC.value))
    description = props.pop("description", "")
    raw_states: list[dict[str, Any]] = props.pop("states", [])
    raw_transitions: list[dict[str, Any]] = props.pop("transitions", [])
    abstract_of: list[str] = props.pop("abstract_of", [])
    specializes: str | None = props.pop("specializes", None)

    return ProcessNode(
        process_id=node.node_id,
        name=props.pop("name", node.node_id),
        process_type=process_type,
        description=description,
        states=[_dict_to_state(s) for s in raw_states],
        transitions=[_dict_to_transition(t) for t in raw_transitions],
        confidence=node.confidence,
        provenance=node.provenance,
        parent_id=node.parent_id,
        children_ids=node.children_ids,
        abstract_of=abstract_of,
        specializes=specializes,
        properties=props,
    )


def _state_to_dict(state: ProcessState) -> dict[str, Any]:
    return {
        "state_id": state.state_id,
        "name": state.name,
        "is_initial": state.is_initial,
        "is_terminal": state.is_terminal,
        "properties": state.properties,
        "confidence": state.confidence,
    }


def _dict_to_state(d: dict[str, Any]) -> ProcessState:
    return ProcessState(
        state_id=d["state_id"],
        name=d["name"],
        is_initial=d.get("is_initial", False),
        is_terminal=d.get("is_terminal", False),
        properties=d.get("properties", {}),
        confidence=d.get("confidence", 1.0),
    )


def _transition_to_dict(t: Transition) -> dict[str, Any]:
    return {
        "from_state_id": t.from_state_id,
        "to_state_id": t.to_state_id,
        "trigger": t.trigger,
        "condition": t.condition,
        "confidence": t.confidence,
        "properties": t.properties,
    }


def _dict_to_transition(d: dict[str, Any]) -> Transition:
    return Transition(
        from_state_id=d["from_state_id"],
        to_state_id=d["to_state_id"],
        trigger=d["trigger"],
        condition=d.get("condition"),
        confidence=d.get("confidence", 1.0),
        properties=d.get("properties", {}),
    )
