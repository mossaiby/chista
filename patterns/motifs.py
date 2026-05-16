"""
Graph motif extraction and matching.

Algorithm overview
------------------
A **motif** is a recurring local topology in the property hypergraph.
We represent each node's local structure as a *topology fingerprint*:

    NodeFingerprint = (node_type, sorted_outgoing_pairs)

where ``sorted_outgoing_pairs`` is the lexicographically sorted tuple of
``(edge.relation, neighbor.node_type)`` for every outgoing edge from the node.

Two nodes share a motif if they have the **same fingerprint** (same node type,
same multiset of (relation, neighbor_type) pairs).

The extracted :class:`~patterns.models.Motif` captures:

* ``node_roles``   — ``{"center": node_type, "neighbor_N": neighbor_type, …}``
* ``edge_patterns``— ``[("center", relation, "neighbor_N"), …]``

Motif matching
--------------
``find_motif_matches`` locates all nodes whose fingerprint equals the
motif's fingerprint, returning a :class:`~patterns.models.MotifMatch` per
occurrence.

Public API
----------
compute_fingerprint(store, node_id) -> str
    Return the topology fingerprint for a single node.

extract_motifs(store, min_frequency, include_singletons) -> list[Motif]
    Extract all motifs occurring >= min_frequency times.

find_motif_matches(store, motif) -> list[MotifMatch]
    Find all occurrences of *motif* in the store.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Any

from graphs import Node, PropertyHypergraphStore

from .models import Motif, MotifMatch


def compute_fingerprint(store: PropertyHypergraphStore, node_id: str) -> str:
    """Compute a topology fingerprint for *node_id*.

    The fingerprint is the SHA-256 (12-char prefix) of the JSON-encoded
    canonical descriptor:

    .. code-block:: python

        {
            "node_type": "entity",
            "out_edges": [["causes", "event"], ["relates", "concept"]],  # sorted
        }

    Parameters
    ----------
    store:
        The graph store.
    node_id:
        Node whose fingerprint to compute.

    Returns
    -------
    str
        12-character hex fingerprint, or empty string if node is absent.
    """
    node = store.get_node(node_id)
    if node is None:
        return ""
    out_edges = store.get_out_edges(node_id)
    pairs: list[tuple[str, str]] = []
    for edge in out_edges:
        for tid in edge.target_ids:
            neighbor = store.get_node(tid)
            if neighbor is not None:
                pairs.append((edge.relation, neighbor.node_type))
    pairs.sort()
    descriptor = json.dumps(
        {"node_type": node.node_type, "out_edges": pairs}, sort_keys=True
    )
    return hashlib.sha256(descriptor.encode()).hexdigest()[:12]


def extract_motifs(
    store: PropertyHypergraphStore,
    min_frequency: int = 2,
    include_singletons: bool = False,
) -> list[Motif]:
    """Extract recurring topology motifs from *store*.

    Each motif corresponds to a unique local topology fingerprint observed
    at least *min_frequency* times across all nodes.

    Parameters
    ----------
    store:
        Source graph store.
    min_frequency:
        Minimum number of occurrences required (default 2).  Set to 1 to
        include singletons (equivalent to ``include_singletons=True``).
    include_singletons:
        If ``True``, include fingerprints that appear exactly once even if
        *min_frequency* > 1.

    Returns
    -------
    list[Motif]
        Discovered motifs, ordered by descending frequency.
    """
    threshold = 1 if include_singletons else max(1, min_frequency)

    # Compute fingerprint → (canonical_descriptor, [node_ids])
    fp_to_descriptor: dict[str, dict[str, Any]] = {}
    fp_to_nodes: dict[str, list[str]] = defaultdict(list)

    for node in store.query({}):
        fp = compute_fingerprint(store, node.node_id)
        if not fp:
            continue
        fp_to_nodes[fp].append(node.node_id)
        if fp not in fp_to_descriptor:
            fp_to_descriptor[fp] = _build_descriptor(store, node)

    motifs: list[Motif] = []
    for fp, node_ids in fp_to_nodes.items():
        freq = len(node_ids)
        if freq < threshold:
            continue
        desc = fp_to_descriptor[fp]
        motif = Motif(
            motif_id=fp,
            name=_motif_name(desc),
            node_roles=desc["node_roles"],
            edge_patterns=desc["edge_patterns"],
            frequency=freq,
            confidence=1.0,
        )
        motifs.append(motif)

    motifs.sort(key=lambda m: m.frequency, reverse=True)
    return motifs


def find_motif_matches(
    store: PropertyHypergraphStore, motif: Motif
) -> list[MotifMatch]:
    """Find all occurrences of *motif* in *store*.

    A node *n* matches the motif if ``compute_fingerprint(store, n)``
    equals ``motif.motif_id``.  Each match produces a
    :class:`~patterns.models.MotifMatch` with the role-to-node mapping
    for the centre node and its outgoing neighbours.

    Parameters
    ----------
    store:
        Source graph store.
    motif:
        The :class:`~patterns.models.Motif` to search for.

    Returns
    -------
    list[MotifMatch]
        One :class:`MotifMatch` per matching node.
    """
    matches: list[MotifMatch] = []
    for node in store.query({}):
        fp = compute_fingerprint(store, node.node_id)
        if fp != motif.motif_id:
            continue
        node_mapping, edge_ids = _build_match_mapping(store, node, motif)
        matches.append(
            MotifMatch(
                motif_id=motif.motif_id,
                node_mapping=node_mapping,
                edge_ids=edge_ids,
                confidence=node.confidence,
            )
        )
    return matches


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_descriptor(
    store: PropertyHypergraphStore, node: Node
) -> dict[str, Any]:
    """Build the canonical descriptor dict for a node's local topology."""
    out_edges = store.get_out_edges(node.node_id)
    node_roles: dict[str, str] = {"center": node.node_type}
    edge_patterns: list[tuple[str, str, str]] = []
    neighbor_counter: Counter[str] = Counter()
    for edge in out_edges:
        for tid in edge.target_ids:
            neighbor = store.get_node(tid)
            if neighbor is None:
                continue
            ntype = neighbor.node_type
            count = neighbor_counter[ntype]
            role = f"neighbor_{ntype}_{count}"
            neighbor_counter[ntype] += 1
            node_roles[role] = ntype
            edge_patterns.append(("center", edge.relation, role))
    edge_patterns.sort()
    return {"node_roles": node_roles, "edge_patterns": edge_patterns}


def _motif_name(desc: dict[str, Any]) -> str:
    """Generate a human-readable motif name from a descriptor."""
    center_type = desc["node_roles"].get("center", "node")
    edge_labels = sorted({ep[1] for ep in desc["edge_patterns"]})
    if edge_labels:
        return f"{center_type}→[{','.join(edge_labels)}]"
    return f"{center_type}(leaf)"


def _build_match_mapping(
    store: PropertyHypergraphStore,
    node: Node,
    motif: Motif,
) -> tuple[dict[str, str], list[str]]:
    """Build the node_mapping and edge_ids for a motif match."""
    node_mapping: dict[str, str] = {"center": node.node_id}
    edge_ids: list[str] = []
    out_edges = store.get_out_edges(node.node_id)
    neighbor_counter: Counter[str] = Counter()
    for edge in out_edges:
        for tid in edge.target_ids:
            neighbor = store.get_node(tid)
            if neighbor is None:
                continue
            ntype = neighbor.node_type
            count = neighbor_counter[ntype]
            role = f"neighbor_{ntype}_{count}"
            neighbor_counter[ntype] += 1
            node_mapping[role] = tid
            edge_ids.append(edge.edge_id)
    return node_mapping, edge_ids
