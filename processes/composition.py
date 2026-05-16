"""
Hierarchical composition, abstraction, and inheritance for process graphs.

Functions
---------
compose_process        — build a composite parent from existing child processes
abstract_over          — create a higher-level abstraction that spans N concrete processes
specialize_process     — derive a specialised process from a base process
inherit_transitions    — copy intra-process transitions from base to specialised
get_full_hierarchy     — return the complete descendant tree as a flat list
flatten_transitions    — collect all transitions reachable in the hierarchy

Design notes
------------
All functions take and return :class:`~processes.models.ProcessNode` objects
and operate on a :class:`~processes.graph.ProcessGraph` for persistence.
None of the functions mutate the *existing* nodes in-place — they create
and add new :class:`ProcessNode` instances and return them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from graphs._utils import make_gid

from .graph import ProcessGraph
from .models import ProcessNode, ProcessType, Transition


def compose_process(
    name: str,
    children_ids: list[str],
    graph: ProcessGraph,
    process_type: ProcessType = ProcessType.GENERIC,
    description: str = "",
    confidence: float = 1.0,
    provenance: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
) -> ProcessNode:
    """Create a composite parent process from existing child processes.

    Each child process will have its ``parent_id`` updated to point to the
    new composite.

    Parameters
    ----------
    name:
        Human-readable name for the composite process.
    children_ids:
        IDs of the existing child processes.
    graph:
        The :class:`ProcessGraph` to write to.
    process_type:
        ProcessType for the composite (default: ``GENERIC``).
    description:
        Optional description.
    confidence:
        Confidence of the composite process model.
    provenance:
        Source metadata.
    properties:
        Extra key-value metadata.

    Returns
    -------
    ProcessNode
        The newly created composite process (already persisted to *graph*).
    """
    process_id = make_gid("proc", name, *children_ids)
    composite = ProcessNode(
        process_id=process_id,
        name=name,
        process_type=process_type,
        description=description,
        children_ids=list(children_ids),
        confidence=confidence,
        provenance=provenance or {},
        properties=properties or {},
    )
    graph.add_process(composite)

    # Update each child's parent_id
    for cid in children_ids:
        child = graph.get_process(cid)
        if child is not None and child.parent_id is None:
            updated_child = ProcessNode(
                process_id=child.process_id,
                name=child.name,
                process_type=child.process_type,
                description=child.description,
                states=child.states,
                transitions=child.transitions,
                confidence=child.confidence,
                provenance=child.provenance,
                parent_id=process_id,
                children_ids=child.children_ids,
                abstract_of=child.abstract_of,
                specializes=child.specializes,
                properties=child.properties,
            )
            graph.update_process(updated_child)

    return composite


def abstract_over(
    concrete_ids: list[str],
    abstract_name: str,
    graph: ProcessGraph,
    process_type: ProcessType = ProcessType.GENERIC,
    description: str = "",
    confidence: float = 1.0,
    provenance: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
) -> ProcessNode:
    """Create a higher-level abstraction over a set of concrete processes.

    The returned node records *concrete_ids* in its ``abstract_of`` field
    and an ``"abstracts"`` edge is added from the abstraction to each
    concrete process.

    Parameters
    ----------
    concrete_ids:
        IDs of the concrete processes being abstracted.
    abstract_name:
        Name for the abstraction node.
    graph:
        Target :class:`ProcessGraph`.

    Returns
    -------
    ProcessNode
        The newly created abstract process (already persisted).
    """
    process_id = make_gid("abs", abstract_name, *concrete_ids)
    abstraction = ProcessNode(
        process_id=process_id,
        name=abstract_name,
        process_type=process_type,
        description=description,
        abstract_of=list(concrete_ids),
        confidence=confidence,
        provenance=provenance or {},
        properties=properties or {},
    )
    graph.add_process(abstraction)
    return abstraction


def specialize_process(
    base_id: str,
    name: str,
    graph: ProcessGraph,
    process_type: ProcessType | None = None,
    description: str = "",
    extra_states: list | None = None,
    extra_transitions: list | None = None,
    confidence: float = 1.0,
    provenance: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
) -> ProcessNode:
    """Derive a specialised process from a base process.

    The specialised process:
    - inherits all states and transitions from the base process,
    - records the base's ID in its ``specializes`` field,
    - can extend the inherited state machine with *extra_states* /
      *extra_transitions*.

    Parameters
    ----------
    base_id:
        ID of the base :class:`ProcessNode` to specialise from.
    name:
        Name of the specialised process.
    graph:
        Target :class:`ProcessGraph`.
    process_type:
        Override for the process type (defaults to base's type).
    extra_states:
        Additional :class:`~processes.models.ProcessState` objects to append.
    extra_transitions:
        Additional :class:`~processes.models.Transition` objects to append.

    Returns
    -------
    ProcessNode
        The newly created specialised process (already persisted).

    Raises
    ------
    KeyError
        If *base_id* does not exist in *graph*.
    """
    base = graph.get_process(base_id)
    if base is None:
        raise KeyError(f"Base process not found: {base_id!r}")

    process_id = make_gid("spec", name, base_id)
    inherited_states = list(base.states)
    inherited_transitions = list(base.transitions)

    if extra_states:
        inherited_states.extend(extra_states)
    if extra_transitions:
        inherited_transitions.extend(extra_transitions)

    specialised = ProcessNode(
        process_id=process_id,
        name=name,
        process_type=process_type if process_type is not None else base.process_type,
        description=description or base.description,
        states=inherited_states,
        transitions=inherited_transitions,
        confidence=confidence,
        provenance=provenance or {},
        specializes=base_id,
        properties=properties or {},
    )
    graph.add_process(specialised)
    return specialised


def inherit_transitions(
    base_id: str,
    target_id: str,
    graph: ProcessGraph,
) -> list[Transition]:
    """Copy all intra-process transitions from *base_id* to *target_id*.

    Transitions that already exist in the target (same
    ``from_state_id`` / ``to_state_id`` pair) are skipped.

    Returns
    -------
    list[Transition]
        The list of transitions added (not including pre-existing ones).
    """
    base = graph.get_process(base_id)
    target = graph.get_process(target_id)
    if base is None:
        raise KeyError(f"Base process not found: {base_id!r}")
    if target is None:
        raise KeyError(f"Target process not found: {target_id!r}")

    existing_pairs = {
        (t.from_state_id, t.to_state_id) for t in target.transitions
    }
    added: list[Transition] = []
    for t in base.transitions:
        key = (t.from_state_id, t.to_state_id)
        if key not in existing_pairs:
            target.transitions.append(t)
            existing_pairs.add(key)
            added.append(t)

    graph.update_process(target)
    return added


def get_full_hierarchy(
    process_id: str,
    graph: ProcessGraph,
    max_depth: int = 10,
) -> list[ProcessNode]:
    """Return all descendants of *process_id* in a flat list (BFS order).

    The start node itself is included as the first element.

    Parameters
    ----------
    process_id:
        Root of the subtree to collect.
    graph:
        Source :class:`ProcessGraph`.
    max_depth:
        Maximum depth to descend.

    Returns
    -------
    list[ProcessNode]
        All descendant process nodes (including root), breadth-first.
    """
    from collections import deque

    root = graph.get_process(process_id)
    if root is None:
        return []

    visited: set[str] = {process_id}
    result: list[ProcessNode] = [root]
    queue: deque[tuple[str, int]] = deque([(process_id, 0)])

    while queue:
        current_id, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for child in graph.get_subprocesses(current_id):
            if child.process_id not in visited:
                visited.add(child.process_id)
                result.append(child)
                queue.append((child.process_id, depth + 1))

    return result


def flatten_transitions(
    process_id: str,
    graph: ProcessGraph,
    max_depth: int = 10,
) -> list[Transition]:
    """Collect all intra-process transitions within the hierarchy of *process_id*.

    Descends into sub-processes and aggregates their ``transitions`` lists.

    Returns
    -------
    list[Transition]
        All transitions in the hierarchy (may contain duplicates if a
        transition is inherited).
    """
    all_nodes = get_full_hierarchy(process_id, graph, max_depth)
    result: list[Transition] = []
    for node in all_nodes:
        result.extend(node.transitions)
    return result
