"""
Canonical normalization of process graphs.

Normalization produces a *canonical form* of a
:class:`~processes.models.ProcessNode` in which:

1. States are sorted by role (initial first, terminal last, others
   alphabetically by name) and renamed ``"s0"``, ``"s1"``, …
2. Transitions are sorted by ``(from_state_id, to_state_id)`` and all
   state ID references updated to the canonical names.
3. Trigger labels are lowercased and whitespace-normalised.

The resulting canonical process can be hashed with ``canonical_signature``
to produce a stable, human-comparable string.

Public API
----------
normalize_process(process) -> ProcessNode
    Return a new :class:`~processes.models.ProcessNode` in canonical form.

canonical_signature(process) -> str
    Return a stable SHA-256 (20-char) string for the process structure.

canonical_graph_signature(nodes, edges) -> str
    Return a stable signature for a subgraph (list of Nodes + Edges).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from graphs import Edge, Node


def normalize_process(process: Any) -> Any:
    """Return a normalized copy of *process*.

    The returned object has the same type as the input but with:

    * State IDs renamed ``"s0"``, ``"s1"``, … (sorted: initial → middle → terminal)
    * Transitions sorted and state ID references updated
    * Trigger strings lowercased and whitespace-collapsed

    The original *process* is **not** mutated.

    Parameters
    ----------
    process:
        A :class:`~processes.models.ProcessNode` instance.

    Returns
    -------
    ProcessNode
        A new normalized :class:`~processes.models.ProcessNode`.
    """
    from processes.models import ProcessNode, ProcessState, Transition

    # Sort states: initial first, terminal last, others alphabetically
    initial = sorted([s for s in process.states if s.is_initial], key=lambda s: s.name)
    terminal = sorted([s for s in process.states if s.is_terminal], key=lambda s: s.name)
    middle = sorted(
        [s for s in process.states if not s.is_initial and not s.is_terminal],
        key=lambda s: s.name,
    )
    ordered_states = initial + middle + terminal

    # Build renaming map: original_id → "sN"
    id_map: dict[str, str] = {
        s.state_id: f"s{i}" for i, s in enumerate(ordered_states)
    }

    # Rebuild states with canonical IDs
    norm_states = [
        ProcessState(
            state_id=id_map[s.state_id],
            name=s.name,
            is_initial=s.is_initial,
            is_terminal=s.is_terminal,
            properties=s.properties,
            confidence=s.confidence,
        )
        for s in ordered_states
    ]

    # Rebuild transitions with canonical IDs
    norm_transitions = sorted(
        [
            _norm_transition(t, id_map)
            for t in process.transitions
            if t.from_state_id in id_map and t.to_state_id in id_map
        ],
        key=lambda t: (t.from_state_id, t.to_state_id, t.trigger),
    )

    return ProcessNode(
        process_id=process.process_id,
        name=process.name,
        process_type=process.process_type,
        description=process.description,
        states=norm_states,
        transitions=norm_transitions,
        confidence=process.confidence,
        provenance=process.provenance,
        parent_id=process.parent_id,
        children_ids=process.children_ids,
        abstract_of=process.abstract_of,
        specializes=process.specializes,
        properties=process.properties,
    )


def canonical_signature(process: Any) -> str:
    """Compute a stable signature string for a process's structure.

    The signature is a 20-character hex string (SHA-256 of the canonical
    JSON descriptor).  Two processes with identical state/transition
    structure will produce the same signature regardless of original ID
    naming.

    Parameters
    ----------
    process:
        A :class:`~processes.models.ProcessNode` instance.

    Returns
    -------
    str
        20-character hexadecimal signature.
    """
    norm = normalize_process(process)
    descriptor = {
        "process_type": norm.process_type.value if hasattr(norm.process_type, "value") else str(norm.process_type),
        "states": [
            {
                "id": s.state_id,
                "is_initial": s.is_initial,
                "is_terminal": s.is_terminal,
            }
            for s in norm.states
        ],
        "transitions": [
            {
                "from": t.from_state_id,
                "to": t.to_state_id,
                "trigger": t.trigger,
            }
            for t in norm.transitions
        ],
    }
    raw = json.dumps(descriptor, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def canonical_graph_signature(nodes: list[Node], edges: list[Edge]) -> str:
    """Compute a stable signature for a subgraph.

    The signature is order-independent: nodes are sorted by ``node_type``
    and edges by ``(relation, sorted_source_types, sorted_target_types)``.

    Parameters
    ----------
    nodes:
        List of :class:`~graphs.Node` objects.
    edges:
        List of :class:`~graphs.Edge` objects.

    Returns
    -------
    str
        20-character hexadecimal signature.
    """
    node_id_to_type = {n.node_id: n.node_type for n in nodes}

    # Canonical node list: sorted multiset of node_types
    node_types = sorted(n.node_type for n in nodes)

    # Canonical edge list: sorted (relation, [src_types], [tgt_types])
    edge_descriptors = []
    for edge in edges:
        src_types = sorted(
            node_id_to_type.get(sid, "?") for sid in edge.source_ids
        )
        tgt_types = sorted(
            node_id_to_type.get(tid, "?") for tid in edge.target_ids
        )
        edge_descriptors.append((edge.relation, src_types, tgt_types))
    edge_descriptors.sort()

    descriptor = {"node_types": node_types, "edges": edge_descriptors}
    raw = json.dumps(descriptor, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _norm_transition(transition: Any, id_map: dict[str, str]) -> Any:
    from processes.models import Transition

    return Transition(
        from_state_id=id_map.get(transition.from_state_id, transition.from_state_id),
        to_state_id=id_map.get(transition.to_state_id, transition.to_state_id),
        trigger=" ".join(transition.trigger.lower().split()),
        condition=transition.condition,
        confidence=transition.confidence,
        properties=transition.properties,
    )
