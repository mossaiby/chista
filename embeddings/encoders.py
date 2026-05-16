"""
Source-type text encoders — Phase 9: Embedding Layer.

Functions that convert domain objects into a canonical text representation
suitable for embedding.  Each encoder accepts a domain object and returns a
plain ``str`` that can be passed to any :class:`~embeddings.hash_model.HashEmbeddingModel`
or :class:`~embeddings.sentence_model.SentenceTransformerModel`.

Functions
---------
encode_chunk            — encode a ``Chunk`` (from the ``extractors`` package)
encode_process          — encode a ``ProcessNode`` (from the ``processes`` package)
encode_pattern          — encode a ``Motif`` (from the ``patterns`` package)
encode_neighborhood     — encode the k-hop neighbourhood of a graph node
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphs import GraphStore


# ---------------------------------------------------------------------------
# Chunk encoder
# ---------------------------------------------------------------------------


def encode_chunk(chunk: Any) -> str:
    """Encode a ``Chunk`` object to a text string.

    Reads ``chunk.text`` (required) and, when present,
    ``chunk.section_path`` (joined with " > ") and ``chunk.semantic_tags``
    (joined with " ").

    Parameters
    ----------
    chunk:
        Any object with a ``text`` attribute and optional ``section_path``
        and ``semantic_tags`` attributes (duck-typed).

    Returns
    -------
    str
        A single text representation of the chunk.
    """
    parts: list[str] = []

    section_path = getattr(chunk, "section_path", None)
    if section_path:
        parts.append(" > ".join(str(s) for s in section_path))

    text = getattr(chunk, "text", "") or ""
    if text:
        parts.append(text)

    semantic_tags = getattr(chunk, "semantic_tags", None)
    if semantic_tags:
        parts.append(" ".join(str(t) for t in semantic_tags))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Process encoder
# ---------------------------------------------------------------------------


def encode_process(process: Any) -> str:
    """Encode a ``ProcessNode`` to a text string.

    Captures: name, description, process_type, state names, and transition
    trigger words.

    Parameters
    ----------
    process:
        Any object with ``name``, ``process_type``, ``states``, and
        ``transitions`` attributes (duck-typed to ``ProcessNode``).

    Returns
    -------
    str
    """
    parts: list[str] = []

    name = getattr(process, "name", "") or ""
    if name:
        parts.append(name)

    description = getattr(process, "description", "") or ""
    if description:
        parts.append(description)

    process_type = getattr(process, "process_type", None)
    if process_type is not None:
        parts.append(str(process_type.value if hasattr(process_type, "value") else process_type))

    states = getattr(process, "states", None) or []
    state_names = [getattr(s, "name", "") for s in states if getattr(s, "name", "")]
    if state_names:
        parts.append("states: " + " ".join(state_names))

    transitions = getattr(process, "transitions", None) or []
    triggers = [
        getattr(t, "trigger", "") for t in transitions if getattr(t, "trigger", "")
    ]
    if triggers:
        parts.append("transitions: " + " ".join(triggers))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Pattern (Motif) encoder
# ---------------------------------------------------------------------------


def encode_pattern(motif: Any) -> str:
    """Encode a ``Motif`` to a text string.

    Captures: name, node role types, and edge relation names.

    Parameters
    ----------
    motif:
        Any object with ``name``, ``node_roles``, and ``edge_patterns``
        attributes (duck-typed to ``Motif``).

    Returns
    -------
    str
    """
    parts: list[str] = []

    name = getattr(motif, "name", "") or ""
    if name:
        parts.append(name)

    node_roles: dict[str, str] = getattr(motif, "node_roles", {}) or {}
    if node_roles:
        role_text = " ".join(f"{role}:{ntype}" for role, ntype in node_roles.items())
        parts.append("roles: " + role_text)

    edge_patterns: list = getattr(motif, "edge_patterns", []) or []
    relations = [str(ep[1]) for ep in edge_patterns if len(ep) >= 2]
    if relations:
        parts.append("relations: " + " ".join(relations))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Graph neighbourhood encoder
# ---------------------------------------------------------------------------


def encode_neighborhood(store: "GraphStore", node_id: str, k: int = 2) -> str:
    """Encode the k-hop neighbourhood of *node_id* to a text string.

    Walks up to *k* hops outward from *node_id*, collecting node types and
    edge relation names.

    Parameters
    ----------
    store:
        A :class:`~graphs.GraphStore`-compatible graph store.
    node_id:
        Starting node identifier.
    k:
        Maximum hop depth (default 2).

    Returns
    -------
    str
        A text representation of the neighbourhood, or an empty string if
        *node_id* is not found.
    """
    root = store.get_node(node_id)
    if root is None:
        return ""

    parts: list[str] = [root.node_type]
    visited_nodes: set[str] = {node_id}
    frontier: list[str] = [node_id]

    for _ in range(k):
        next_frontier: list[str] = []
        for nid in frontier:
            edges = store.get_out_edges(nid)
            for edge in edges:
                parts.append(edge.relation)
                for tid in edge.target_ids:
                    if tid not in visited_nodes:
                        visited_nodes.add(tid)
                        neighbour = store.get_node(tid)
                        if neighbour is not None:
                            parts.append(neighbour.node_type)
                            next_frontier.append(tid)
        frontier = next_frontier
        if not frontier:
            break

    return " ".join(parts)
