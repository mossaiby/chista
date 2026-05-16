"""
Data models for the Structural Pattern Engine (Phase 7).

Models
------
Motif               — a canonical topology fragment (recurring structural pattern)
MotifMatch          — a scored alignment of a Motif onto a concrete subgraph
PatternCluster      — a cluster of structurally similar motifs or processes
AnalogicalMapping   — a cross-domain structural analogy between two processes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Motif:
    """A canonical recurring structural pattern in the graph.

    A motif is defined by a set of typed node roles and the edge patterns
    (relation + role pairs) that connect them.

    Parameters
    ----------
    motif_id:
        Unique identifier (usually a hash of the canonical topology).
    name:
        Human-readable label for the motif.
    node_roles:
        Mapping from role name to expected ``node_type``
        (e.g. ``{"source": "entity", "sink": "event"}``).
    edge_patterns:
        List of ``(source_role, relation, target_role)`` triples that define
        the edge topology of the motif.
    process_type:
        Optional ProcessType association.
    frequency:
        Number of times this motif was observed in the source graph.
    confidence:
        Confidence in this motif's validity (0–1).
    provenance:
        Source metadata.
    properties:
        Arbitrary metadata.
    """

    motif_id: str
    name: str
    node_roles: dict[str, str] = field(default_factory=dict)
    edge_patterns: list[tuple[str, str, str]] = field(default_factory=list)
    process_type: str | None = None
    frequency: int = 0
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class MotifMatch:
    """A concrete occurrence of a :class:`Motif` in the graph.

    Parameters
    ----------
    motif_id:
        ID of the matched :class:`Motif`.
    node_mapping:
        Mapping from role name to concrete ``node_id``.
    edge_ids:
        IDs of the concrete edges that participate in the match.
    confidence:
        Confidence of this particular match (0–1).
    properties:
        Arbitrary metadata.
    """

    motif_id: str
    node_mapping: dict[str, str] = field(default_factory=dict)
    edge_ids: list[str] = field(default_factory=list)
    confidence: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatternCluster:
    """A cluster of structurally similar motifs or processes.

    Parameters
    ----------
    cluster_id:
        Unique cluster identifier.
    name:
        Human-readable cluster label.
    member_ids:
        IDs of member motifs or processes.
    centroid_id:
        ID of the member that best represents the cluster (may be ``None``
        for singletons).
    similarity_threshold:
        Minimum pairwise similarity required for cluster membership.
    confidence:
        Overall confidence in the cluster's coherence.
    properties:
        Arbitrary metadata.
    """

    cluster_id: str
    name: str
    member_ids: list[str] = field(default_factory=list)
    centroid_id: str | None = None
    similarity_threshold: float = 0.5
    confidence: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalogicalMapping:
    """A structural analogy between two processes or subgraphs.

    Parameters
    ----------
    mapping_id:
        Unique identifier for this mapping.
    source_id:
        Process/motif ID in the *source* domain.
    target_id:
        Process/motif ID in the *target* domain.
    node_mapping:
        Mapping from source-domain ``node_id`` / role name to target-domain
        ``node_id`` / role name.
    edge_mapping:
        Mapping from source edge_id to target edge_id.
    structural_similarity:
        Aggregate structural similarity score (0–1).
    confidence:
        Confidence in the analogy's validity (0–1).
    explanation:
        Human-readable explanation of the analogy.
    properties:
        Arbitrary metadata.
    """

    mapping_id: str
    source_id: str
    target_id: str
    node_mapping: dict[str, str] = field(default_factory=dict)
    edge_mapping: dict[str, str] = field(default_factory=dict)
    structural_similarity: float = 0.0
    confidence: float = 1.0
    explanation: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
