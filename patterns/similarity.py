"""
Topology similarity metrics for processes and graph neighbourhoods.

All functions return a score in [0.0, 1.0] where 1.0 means identical.

Process similarity
------------------
``process_similarity(p1, p2)``
    Aggregate similarity of two :class:`~processes.models.ProcessNode` objects
    based on a weighted combination of:

    - state count ratio  (25 %)
    - transition count ratio  (25 %)
    - shared initial / terminal role names  (20 %)
    - shared transition trigger vocabulary  (30 %)

Neighbourhood similarity
------------------------
``neighborhood_similarity(store, node_id_a, node_id_b, k)``
    Jaccard similarity of the k-hop (node_type, relation) feature bags for
    two nodes in the graph.

General utilities
-----------------
``jaccard(a, b)``                   — Jaccard index of two sets
``multiset_jaccard(a, b)``          — Jaccard on two counter / multiset dicts
``topology_feature_bag(store, node_id, k)`` — Counter of (node_type, relation) features
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from graphs import PropertyHypergraphStore


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def jaccard(a: set, b: set) -> float:
    """Return the Jaccard index ``|A ∩ B| / |A ∪ B|``."""
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def multiset_jaccard(a: Counter, b: Counter) -> float:
    """Return the multiset Jaccard index.

    Computed as ``sum(min(a[k], b[k])) / sum(max(a[k], b[k]))``.
    """
    if not a and not b:
        return 1.0
    keys = set(a.keys()) | set(b.keys())
    inter = sum(min(a.get(k, 0), b.get(k, 0)) for k in keys)
    union = sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Process similarity
# ---------------------------------------------------------------------------


def process_similarity(p1: Any, p2: Any) -> float:
    """Compute structural similarity between two ProcessNode objects.

    Weights
    -------
    - State count ratio       25 %
    - Transition count ratio  25 %
    - Role name overlap       20 %
    - Trigger vocabulary      30 %

    Parameters
    ----------
    p1, p2:
        :class:`~processes.models.ProcessNode` instances to compare.

    Returns
    -------
    float
        Similarity score in [0.0, 1.0].
    """
    # State count ratio
    s1, s2 = len(p1.states), len(p2.states)
    state_ratio = min(s1, s2) / max(s1, s2) if max(s1, s2) > 0 else 1.0

    # Transition count ratio
    t1, t2 = len(p1.transitions), len(p2.transitions)
    trans_ratio = min(t1, t2) / max(t1, t2) if max(t1, t2) > 0 else 1.0

    # Role name overlap: initial/terminal state names
    init1 = {s.name.lower() for s in p1.states if s.is_initial}
    init2 = {s.name.lower() for s in p2.states if s.is_initial}
    term1 = {s.name.lower() for s in p1.states if s.is_terminal}
    term2 = {s.name.lower() for s in p2.states if s.is_terminal}
    role_sim = (jaccard(init1, init2) + jaccard(term1, term2)) / 2

    # Trigger vocabulary overlap
    triggers1: Counter[str] = Counter(
        tok
        for t in p1.transitions
        for tok in t.trigger.lower().split()
    )
    triggers2: Counter[str] = Counter(
        tok
        for t in p2.transitions
        for tok in t.trigger.lower().split()
    )
    trigger_sim = multiset_jaccard(triggers1, triggers2)

    return (
        0.25 * state_ratio
        + 0.25 * trans_ratio
        + 0.20 * role_sim
        + 0.30 * trigger_sim
    )


# ---------------------------------------------------------------------------
# Graph neighbourhood similarity
# ---------------------------------------------------------------------------


def topology_feature_bag(
    store: PropertyHypergraphStore,
    node_id: str,
    k: int = 2,
) -> Counter:
    """Build a feature bag for the k-hop outgoing neighbourhood of *node_id*.

    Each feature is a ``(node_type, relation)`` pair collected from every
    (node, outgoing edge) pair within *k* hops.

    Parameters
    ----------
    store:
        The graph store.
    node_id:
        Centre node.
    k:
        Number of hops (default 2).

    Returns
    -------
    Counter
        Multiset of ``(node_type, relation)`` feature pairs.
    """
    bag: Counter = Counter()
    visited: set[str] = {node_id}
    frontier: set[str] = {node_id}

    for _ in range(k):
        next_frontier: set[str] = set()
        for nid in frontier:
            node = store.get_node(nid)
            if node is None:
                continue
            for edge in store.get_out_edges(nid):
                bag[(node.node_type, edge.relation)] += 1
                for tid in edge.target_ids:
                    if tid not in visited:
                        visited.add(tid)
                        next_frontier.add(tid)
        frontier = next_frontier

    return bag


def neighborhood_similarity(
    store: PropertyHypergraphStore,
    node_id_a: str,
    node_id_b: str,
    k: int = 2,
) -> float:
    """Compare the k-hop topology feature bags of two nodes.

    Returns the multiset Jaccard similarity of their ``(node_type, relation)``
    feature bags.

    Parameters
    ----------
    store:
        The graph store.
    node_id_a, node_id_b:
        The two node IDs to compare.
    k:
        Neighbourhood depth (default 2).

    Returns
    -------
    float
        Similarity in [0.0, 1.0].
    """
    bag_a = topology_feature_bag(store, node_id_a, k)
    bag_b = topology_feature_bag(store, node_id_b, k)
    return multiset_jaccard(bag_a, bag_b)
