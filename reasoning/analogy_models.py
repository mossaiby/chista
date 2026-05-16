"""
Analogy-specific data models — Phase 11: Analogical Reasoning Engine.

These models represent the *explanatory* output of the analogical reasoning
engine and are distinct from the probabilistic-analogy model in
:mod:`reasoning.models` (which focuses on Bayesian uncertainty propagation).

``AnalogicalMatch``
    One target process found to be structurally analogous to the query.
    Captures topology explanation, state-level stage mapping, abstraction
    mappings, and a confidence score.

``AnalogicalExplanation``
    Full response to one analogical reasoning query: the parsed source
    process plus a ranked list of :class:`AnalogicalMatch` objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AnalogicalMatch:
    """A single structurally similar process returned by the reasoning engine.

    Parameters
    ----------
    match_id:
        Stable identifier for this match (derived from the underlying
        :class:`~patterns.AnalogicalMapping`).
    target_process_id:
        ID of the matched process in the knowledge graph.
    target_name:
        Human-readable name of the matched process.
    structural_similarity:
        Topology similarity score ``[0, 1]`` from
        :func:`~patterns.map_processes`.
    topology_explanation:
        Natural language summary of how the source and target topologies align
        (number of states/transitions, fraction matched).
    stage_mapping:
        Ordered list of ``(source_stage_name, target_stage_name)`` pairs
        showing which states correspond across domains.
    confidence:
        Composite confidence in the analogy ``[0, 1]``.
    abstraction_mapping:
        Dict mapping abstract roles (``"onset"``, ``"completion"``,
        ``"intermediate_*"``) to a ``"source_state ↔ target_state"`` string,
        enabling cross-domain abstraction.
    properties:
        Extensible metadata dict.
    """

    match_id: str
    target_process_id: str
    target_name: str
    structural_similarity: float
    topology_explanation: str
    stage_mapping: list[tuple[str, str]]
    confidence: float
    abstraction_mapping: dict[str, str]
    properties: dict = field(default_factory=dict)


@dataclass
class AnalogicalExplanation:
    """Complete analogical reasoning response for one natural-language query.

    Parameters
    ----------
    explanation_id:
        Unique identifier for this explanation (UUID).
    source_description:
        The original natural language query text.
    source_process_id:
        Process ID assigned to the heuristically parsed source process.
    matches:
        Ranked list of :class:`AnalogicalMatch` objects (best first).
    overall_confidence:
        Weighted-average confidence across all matches, or ``0.0`` if no
        matches were found.
    properties:
        Extensible metadata dict.
    """

    explanation_id: str
    source_description: str
    source_process_id: str
    matches: list[AnalogicalMatch]
    overall_confidence: float
    properties: dict = field(default_factory=dict)
