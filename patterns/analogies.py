"""
Analogical mapping and motif clustering.

Cross-domain analogy
--------------------
``map_processes(source, target)``
    Align two :class:`~processes.models.ProcessNode` objects structurally.
    States are matched by role (initial→initial, terminal→terminal, then
    greedy name-similarity for intermediates).  The returned
    :class:`~patterns.models.AnalogicalMapping` records the node alignment
    and an aggregate ``structural_similarity`` score.

Top-k analogy search
--------------------
``find_analogies(source_id, graph, top_k)``
    Compare a source process against all other processes in a
    :class:`~processes.graph.ProcessGraph` and return the top-k most
    structurally similar ones as :class:`~patterns.models.AnalogicalMapping`
    objects.

Motif / process clustering
--------------------------
``cluster_by_similarity(items, similarity_fn, threshold)``
    Single-linkage agglomerative clustering: merge two clusters if any
    pair of members has similarity ≥ *threshold*.  Returns a list of
    :class:`~patterns.models.PatternCluster` objects.
"""

from __future__ import annotations

from typing import Any, Callable

from graphs._utils import make_gid

from .models import AnalogicalMapping, PatternCluster
from .similarity import process_similarity


# ---------------------------------------------------------------------------
# Process analogy mapping
# ---------------------------------------------------------------------------


def map_processes(source: Any, target: Any) -> AnalogicalMapping:
    """Compute a structural mapping between two processes.

    Algorithm
    ---------
    1. Match initial states (source→target, by index).
    2. Match terminal states (by index).
    3. Match remaining intermediate states greedily by name similarity
       (longest common subsequence length / max name length).
    4. The aggregate ``structural_similarity`` is ``process_similarity(source, target)``.

    Parameters
    ----------
    source, target:
        :class:`~processes.models.ProcessNode` instances.

    Returns
    -------
    AnalogicalMapping
        Structural alignment result.
    """
    mapping_id = make_gid("analogy", source.process_id, target.process_id)

    # Categorise states
    src_initial = [s for s in source.states if s.is_initial]
    tgt_initial = [t for t in target.states if t.is_initial]
    src_terminal = [s for s in source.states if s.is_terminal]
    tgt_terminal = [t for t in target.states if t.is_terminal]
    src_middle = [s for s in source.states if not s.is_initial and not s.is_terminal]
    tgt_middle = [t for t in target.states if not t.is_initial and not t.is_terminal]

    node_mapping: dict[str, str] = {}

    # Map initials by position
    for s, t in zip(src_initial, tgt_initial):
        node_mapping[s.state_id] = t.state_id

    # Map terminals by position
    for s, t in zip(src_terminal, tgt_terminal):
        node_mapping[s.state_id] = t.state_id

    # Greedy match for intermediates (best name similarity)
    used_tgt: set[str] = set(node_mapping.values())
    for src_state in src_middle:
        best_tgt = None
        best_score = -1.0
        for tgt_state in tgt_middle:
            if tgt_state.state_id in used_tgt:
                continue
            score = _name_similarity(src_state.name, tgt_state.name)
            if score > best_score:
                best_score = score
                best_tgt = tgt_state
        if best_tgt is not None:
            node_mapping[src_state.state_id] = best_tgt.state_id
            used_tgt.add(best_tgt.state_id)

    sim = process_similarity(source, target)
    explanation = _build_explanation(source, target, node_mapping, sim)

    return AnalogicalMapping(
        mapping_id=mapping_id,
        source_id=source.process_id,
        target_id=target.process_id,
        node_mapping=node_mapping,
        structural_similarity=sim,
        confidence=sim,
        explanation=explanation,
    )


def find_analogies(
    source_id: str,
    graph: Any,  # ProcessGraph
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> list[AnalogicalMapping]:
    """Find the top-k processes most analogous to *source_id*.

    Compares *source_id* against every other process in *graph* using
    :func:`map_processes` and returns the top-k results sorted by descending
    ``structural_similarity``.

    Parameters
    ----------
    source_id:
        Process ID to search from.
    graph:
        :class:`~processes.graph.ProcessGraph` to search within.
    top_k:
        Maximum number of results (default 5).
    min_similarity:
        Minimum ``structural_similarity`` threshold (default 0.0).

    Returns
    -------
    list[AnalogicalMapping]
        Top-k analogies, sorted by descending similarity.  Empty if source
        is not found or no candidates exceed *min_similarity*.
    """
    source = graph.get_process(source_id)
    if source is None:
        return []

    store = graph._store
    all_nodes = store.query({"node_type": "process"})
    mappings: list[AnalogicalMapping] = []

    for node in all_nodes:
        if node.node_id == source_id:
            continue
        target = graph.get_process(node.node_id)
        if target is None:
            continue
        mapping = map_processes(source, target)
        if mapping.structural_similarity >= min_similarity:
            mappings.append(mapping)

    mappings.sort(key=lambda m: m.structural_similarity, reverse=True)
    return mappings[:top_k]


# ---------------------------------------------------------------------------
# Motif / process clustering
# ---------------------------------------------------------------------------


def cluster_by_similarity(
    items: list[Any],
    similarity_fn: Callable[[Any, Any], float],
    threshold: float = 0.5,
    id_fn: Callable[[Any], str] | None = None,
    name_fn: Callable[[Any], str] | None = None,
) -> list[PatternCluster]:
    """Single-linkage agglomerative clustering.

    Two items are merged into the same cluster if any pair of members has
    ``similarity_fn(a, b) >= threshold``.

    Parameters
    ----------
    items:
        Objects to cluster (processes, motifs, etc.).
    similarity_fn:
        Function ``(a, b) -> float`` returning similarity in [0, 1].
    threshold:
        Minimum similarity to trigger a merge (default 0.5).
    id_fn:
        Extract a string ID from an item.  Defaults to ``item.process_id``
        or ``item.motif_id`` or ``str(id(item))``.
    name_fn:
        Extract a display name from an item.  Defaults to ``item.name``.

    Returns
    -------
    list[PatternCluster]
        One :class:`PatternCluster` per discovered cluster.
    """
    if id_fn is None:
        def id_fn(x: Any) -> str:  # type: ignore[misc]
            return (
                getattr(x, "process_id", None)
                or getattr(x, "motif_id", None)
                or str(id(x))
            )

    if name_fn is None:
        def name_fn(x: Any) -> str:  # type: ignore[misc]
            return getattr(x, "name", id_fn(x))  # type: ignore[arg-type]

    # Start with each item in its own cluster (by index)
    clusters: list[list[int]] = [[i] for i in range(len(items))]

    # Compute pairwise similarity matrix (upper triangle)
    n = len(items)
    sim_cache: dict[tuple[int, int], float] = {}

    def get_sim(i: int, j: int) -> float:
        if i > j:
            i, j = j, i
        if (i, j) not in sim_cache:
            sim_cache[(i, j)] = similarity_fn(items[i], items[j])
        return sim_cache[(i, j)]

    # Single-linkage: merge if max inter-cluster similarity >= threshold
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                # Check if any cross-cluster pair exceeds threshold
                max_sim = max(
                    get_sim(a, b)
                    for a in clusters[i]
                    for b in clusters[j]
                )
                if max_sim >= threshold:
                    # Merge cluster j into cluster i
                    clusters[i] = clusters[i] + clusters[j]
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break

    # Build PatternCluster objects
    result: list[PatternCluster] = []
    for idx, member_indices in enumerate(clusters):
        member_ids = [id_fn(items[k]) for k in member_indices]
        member_names = [name_fn(items[k]) for k in member_indices]

        # Centroid = member with highest average similarity to others
        if len(member_indices) == 1:
            centroid_id = member_ids[0]
        else:
            avg_sims = {
                k: sum(get_sim(k, k2) for k2 in member_indices if k2 != k)
                / (len(member_indices) - 1)
                for k in member_indices
            }
            centroid_idx = max(avg_sims, key=avg_sims.__getitem__)
            centroid_id = id_fn(items[centroid_idx])

        cluster_id = make_gid("cluster", str(idx), *member_ids)
        cluster_name = f"cluster_{idx}: " + ", ".join(member_names[:3])
        if len(member_names) > 3:
            cluster_name += f" (+{len(member_names) - 3} more)"

        result.append(
            PatternCluster(
                cluster_id=cluster_id,
                name=cluster_name,
                member_ids=member_ids,
                centroid_id=centroid_id,
                similarity_threshold=threshold,
            )
        )

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _name_similarity(a: str, b: str) -> float:
    """Simple LCS-based name similarity in [0, 1]."""
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    lcs = _lcs_length(a, b)
    return lcs / max(len(a), len(b)) if max(len(a), len(b)) > 0 else 0.0


def _lcs_length(a: str, b: str) -> int:
    """Length of the longest common subsequence of *a* and *b*."""
    m, n = len(a), len(b)
    # Use two-row DP to save memory
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev = curr
    return prev[n]


def _build_explanation(
    source: Any, target: Any, node_mapping: dict[str, str], sim: float
) -> str:
    parts = [
        f'Process "{source.name}" ({source.process_type.value}) maps to '
        f'"{target.name}" ({target.process_type.value})',
        f"with {len(node_mapping)} aligned states "
        f"(structural similarity: {sim:.2f}).",
    ]
    mapped_pairs = list(node_mapping.items())[:3]
    if mapped_pairs:
        pair_strs = [f"{k}→{v}" for k, v in mapped_pairs]
        parts.append("Aligned states: " + ", ".join(pair_strs) + ".")
    return " ".join(parts)
