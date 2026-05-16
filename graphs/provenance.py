"""
Provenance propagation for the property hypergraph.

Two public functions:

``propagate_confidence``
    Walk the incoming edge chain from a node, applying a multiplicative decay
    to confidence at each hop.  Returns ``{node_id: effective_confidence}``.

``collect_provenance``
    Collect raw provenance dicts from a node's ancestors (up to *max_hops*
    edge hops back).  Returns a flat list of provenance records annotated with
    ``hop`` and ``source_node_id``.

Design notes
------------
- Confidence decays multiplicatively per hop: ``conf(n) = conf(n-1) × decay``.
- Cycles are detected and broken to avoid infinite loops.
- Both functions operate on any store that exposes ``get_node``,
  ``get_in_edges``, and ``get_out_edges``.
"""

from __future__ import annotations

from collections import deque
from typing import Any


def propagate_confidence(
    store: Any,
    node_id: str,
    decay: float = 0.9,
    max_hops: int = 5,
    min_confidence: float = 0.01,
) -> dict[str, float]:
    """Propagate confidence backward through incoming edges.

    Starting from *node_id* (confidence 1.0 at hop 0), walk incoming edges
    and assign each reachable ancestor node an effective confidence equal to
    the product of all edge confidences along the path, attenuated by
    *decay* per hop.

    Parameters
    ----------
    store:
        Graph store with ``get_node`` / ``get_in_edges`` methods.
    node_id:
        Starting (sink) node.
    decay:
        Multiplicative factor applied per hop (default 0.9).
    max_hops:
        Maximum hops backward (default 5).
    min_confidence:
        Nodes whose effective confidence drops below this threshold are
        excluded from the result.

    Returns
    -------
    dict[str, float]
        ``{node_id: effective_confidence}`` for all reached nodes including
        the start node (confidence = 1.0).
    """
    start_node = store.get_node(node_id)
    if start_node is None:
        return {}

    result: dict[str, float] = {node_id: 1.0}
    # queue: (current_node_id, accumulated_confidence, hop)
    queue: deque[tuple[str, float, int]] = deque([(node_id, 1.0, 0)])
    visited: set[str] = {node_id}

    while queue:
        current_id, acc_conf, hop = queue.popleft()
        if hop >= max_hops:
            continue

        for edge in store.get_in_edges(current_id):
            hop_conf = acc_conf * edge.confidence * decay
            if hop_conf < min_confidence:
                continue
            for src_id in edge.source_ids:
                if src_id in visited:
                    continue
                src_node = store.get_node(src_id)
                if src_node is None:
                    continue
                visited.add(src_id)
                # Take the maximum effective confidence if reached by multiple paths
                if hop_conf > result.get(src_id, 0.0):
                    result[src_id] = round(hop_conf, 6)
                queue.append((src_id, hop_conf, hop + 1))

    return result


def collect_provenance(
    store: Any,
    node_id: str,
    max_hops: int = 2,
) -> list[dict[str, Any]]:
    """Collect provenance records from a node's ancestors.

    Walks *incoming* edges up to *max_hops* steps and gathers the
    ``provenance`` dict from each visited node and edge, annotating each
    record with the hop distance and the source node / edge ID.

    Parameters
    ----------
    store:
        Graph store with ``get_node`` / ``get_in_edges`` methods.
    node_id:
        Starting node whose provenance ancestry is collected.
    max_hops:
        How many edge hops to walk back (default 2).

    Returns
    -------
    list[dict]
        Each entry has the form::

            {
                "hop": int,
                "source_node_id": str,
                "edge_id": str,
                "node_provenance": dict,
                "edge_provenance": dict,
            }
    """
    records: list[dict[str, Any]] = []
    queue: deque[tuple[str, int]] = deque([(node_id, 0)])
    visited: set[str] = {node_id}

    while queue:
        current_id, hop = queue.popleft()
        if hop >= max_hops:
            continue

        for edge in store.get_in_edges(current_id):
            for src_id in edge.source_ids:
                src_node = store.get_node(src_id)
                if src_node is None:
                    continue
                records.append(
                    {
                        "hop": hop + 1,
                        "source_node_id": src_id,
                        "edge_id": edge.edge_id,
                        "node_provenance": dict(src_node.provenance),
                        "edge_provenance": dict(edge.provenance),
                    }
                )
                if src_id not in visited:
                    visited.add(src_id)
                    queue.append((src_id, hop + 1))

    return records
