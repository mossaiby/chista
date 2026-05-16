"""
Analogical Reasoning Engine — Phase 11.

``AnalogicalReasoningEngine`` is the main entry point for Phase 11.  Given a
natural-language description of a process it:

1. Parses the description into a :class:`~processes.ProcessNode` using
   :func:`~reasoning.description_parser.parse_description`.
2. Compares the parsed process against every process stored in the supplied
   :class:`~processes.ProcessGraph` using
   :func:`~patterns.map_processes`.
3. For each high-similarity mapping generates a rich
   :class:`~reasoning.analogy_models.AnalogicalMatch` that records:

   * topology explanation — how many states/transitions match,
   * stage mapping     — state-by-state correspondence with names,
   * abstraction mapping — abstract roles mapped to concrete state names,
   * confidence.

4. Wraps everything in an :class:`~reasoning.analogy_models.AnalogicalExplanation`.

The module also exposes free functions (``find_matches``, ``explain_match``)
so that callers can use the pipeline step-by-step without instantiating the
full engine.
"""

from __future__ import annotations

import uuid

from patterns import AnalogicalMapping, map_processes
from processes import ProcessGraph, ProcessNode

from .analogy_models import AnalogicalExplanation, AnalogicalMatch
from .description_parser import parse_description


# ---------------------------------------------------------------------------
# Free functions — usable independently of the engine class
# ---------------------------------------------------------------------------


def find_matches(
    source: ProcessNode,
    graph: ProcessGraph,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> list[AnalogicalMapping]:
    """Compare *source* against every process in *graph*.

    Parameters
    ----------
    source:
        The query :class:`~processes.ProcessNode` (need not be stored in *graph*).
    graph:
        The :class:`~processes.ProcessGraph` to search.
    top_k:
        Maximum number of results to return.
    min_similarity:
        Discard mappings whose ``structural_similarity`` is below this threshold.

    Returns
    -------
    list[AnalogicalMapping]
        Mappings sorted by *structural_similarity* descending, capped at *top_k*.
    """
    mappings: list[AnalogicalMapping] = []
    for target in graph.get_all_processes():
        if target.process_id == source.process_id:
            continue
        mapping = map_processes(source, target)
        if mapping.structural_similarity >= min_similarity:
            mappings.append(mapping)
    mappings.sort(key=lambda m: m.structural_similarity, reverse=True)
    return mappings[:top_k]


def explain_match(
    mapping: AnalogicalMapping,
    source: ProcessNode,
    graph: ProcessGraph,
) -> AnalogicalMatch:
    """Build a rich :class:`AnalogicalMatch` explanation for *mapping*.

    Parameters
    ----------
    mapping:
        The :class:`~patterns.AnalogicalMapping` to explain.
    source:
        The source :class:`~processes.ProcessNode`.
    graph:
        The graph used to look up the target process by its ID.

    Returns
    -------
    AnalogicalMatch
        Explanation with topology description, stage mapping, abstraction
        mapping, and confidence.
    """
    target = graph.get_process(mapping.target_id)
    target_name = target.name if target is not None else mapping.target_id

    # Index states by ID for fast lookup
    src_states = {s.state_id: s for s in source.states}
    tgt_states = {s.state_id: s for s in (target.states if target is not None else [])}

    # --- Stage mapping: (source_state_name, target_state_name) pairs ----------
    stage_mapping: list[tuple[str, str]] = []
    for src_id, tgt_id in mapping.node_mapping.items():
        src_s = src_states.get(src_id)
        tgt_s = tgt_states.get(tgt_id)
        if src_s is not None and tgt_s is not None:
            stage_mapping.append((src_s.name, tgt_s.name))

    # --- Abstraction mapping: abstract_role → "source_state ↔ target_state" --
    abstraction_mapping: dict[str, str] = {}
    for src_id, tgt_id in mapping.node_mapping.items():
        src_s = src_states.get(src_id)
        tgt_s = tgt_states.get(tgt_id)
        if src_s is None or tgt_s is None:
            continue
        if src_s.is_initial:
            role = "onset"
        elif src_s.is_terminal:
            role = "completion"
        else:
            slug = src_s.name.lower().replace(" ", "_")
            role = f"intermediate_{slug}"
        abstraction_mapping[role] = f"{src_s.name} ↔ {tgt_s.name}"

    # --- Topology explanation ------------------------------------------------
    n_src_s = len(source.states)
    n_src_t = len(source.transitions)
    n_tgt_s = len(target.states) if target is not None else 0
    n_tgt_t = len(target.transitions) if target is not None else 0
    n_matched = len(stage_mapping)
    topology_explanation = (
        f"'{source.name}' ({n_src_s} states, {n_src_t} transitions) "
        f"maps to '{target_name}' ({n_tgt_s} states, {n_tgt_t} transitions). "
        f"{n_matched}/{n_src_s} states structurally matched "
        f"(similarity={mapping.structural_similarity:.2f})."
    )

    return AnalogicalMatch(
        match_id=mapping.mapping_id,
        target_process_id=mapping.target_id,
        target_name=target_name,
        structural_similarity=mapping.structural_similarity,
        topology_explanation=topology_explanation,
        stage_mapping=stage_mapping,
        confidence=mapping.confidence,
        abstraction_mapping=abstraction_mapping,
    )


# ---------------------------------------------------------------------------
# Engine class
# ---------------------------------------------------------------------------


class AnalogicalReasoningEngine:
    """Analogical reasoning engine for natural-language process descriptions.

    Parameters
    ----------
    process_graph:
        The :class:`~processes.ProcessGraph` to search for analogues.
    top_k:
        Default number of analogical matches to return.
    min_similarity:
        Default minimum structural similarity threshold.
    """

    def __init__(
        self,
        process_graph: ProcessGraph,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> None:
        self._graph = process_graph
        self._top_k = top_k
        self._min_similarity = min_similarity

    # ------------------------------------------------------------------
    # Step-by-step API
    # ------------------------------------------------------------------

    def parse(
        self,
        text: str,
        process_id: str | None = None,
    ) -> ProcessNode:
        """Parse a natural-language description into a :class:`ProcessNode`.

        The returned node is **not** added to the engine's graph.
        """
        return parse_description(text, process_id=process_id)

    def find_matches(
        self,
        source: ProcessNode,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[AnalogicalMapping]:
        """Return analogical mappings for *source* against the engine's graph."""
        return find_matches(
            source,
            self._graph,
            top_k=top_k if top_k is not None else self._top_k,
            min_similarity=(
                min_similarity if min_similarity is not None else self._min_similarity
            ),
        )

    def explain(
        self,
        mapping: AnalogicalMapping,
        source: ProcessNode,
    ) -> AnalogicalMatch:
        """Generate a rich :class:`AnalogicalMatch` explanation for *mapping*."""
        return explain_match(mapping, source, self._graph)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def reason(
        self,
        text: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        process_id: str | None = None,
    ) -> AnalogicalExplanation:
        """Parse *text*, find analogical matches, and explain each one.

        Parameters
        ----------
        text:
            Natural-language description of the query process.
        top_k:
            Override the engine's default ``top_k``.
        min_similarity:
            Override the engine's default ``min_similarity``.
        process_id:
            Optional explicit ID for the parsed source process.

        Returns
        -------
        AnalogicalExplanation
            Contains the parsed source process ID, the ranked list of
            :class:`AnalogicalMatch` objects, and an ``overall_confidence``
            score.
        """
        k = top_k if top_k is not None else self._top_k
        min_sim = min_similarity if min_similarity is not None else self._min_similarity

        source = parse_description(text, process_id=process_id)
        mappings = find_matches(source, self._graph, top_k=k, min_similarity=min_sim)
        matches = [explain_match(m, source, self._graph) for m in mappings]

        # Overall confidence: structural-similarity-weighted average
        if matches:
            total_weight = sum(m.structural_similarity for m in matches)
            if total_weight > 0.0:
                overall = (
                    sum(m.confidence * m.structural_similarity for m in matches)
                    / total_weight
                )
            else:
                overall = sum(m.confidence for m in matches) / len(matches)
        else:
            overall = 0.0

        return AnalogicalExplanation(
            explanation_id=str(uuid.uuid4()),
            source_description=text,
            source_process_id=source.process_id,
            matches=matches,
            overall_confidence=overall,
        )
