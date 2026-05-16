"""
Phase 11 — Analogical Reasoning Engine tests.

Coverage
--------
AnalogicalMatch / AnalogicalExplanation models:
  - default properties field is empty dict
  - all required fields stored

parse_description:
  - empty / whitespace text → fallback two-state process
  - text with no transition words → fallback two-state process
  - text with "then" → 3 states, 2 transitions
  - text with multiple transition words → correct number of states
  - first state is is_initial=True
  - last state is is_terminal=True
  - explicit process_id respected
  - deterministic ID: same text → same ID
  - different texts → different IDs
  - process name derived from first sentence
  - transitions link consecutive states

find_matches (free function):
  - empty graph → empty list
  - single process in graph → one match returned (self excluded)
  - top_k limits results
  - min_similarity filter works
  - results sorted by structural_similarity descending

explain_match (free function):
  - topology_explanation is a non-empty string mentioning source and target names
  - topology_explanation mentions structural similarity value
  - stage_mapping is list of (str, str) tuples
  - abstraction_mapping has "onset" key when source has initial state
  - abstraction_mapping has "completion" key when source has terminal state
  - confidence is float in [0, 1]
  - target_process_id matches mapping.target_id
  - target_name matches target process name

AnalogicalReasoningEngine.parse:
  - delegates correctly to parse_description

AnalogicalReasoningEngine.find_matches:
  - returns AnalogicalMapping objects
  - top_k override works
  - min_similarity override works

AnalogicalReasoningEngine.explain:
  - returns AnalogicalMatch

AnalogicalReasoningEngine.reason:
  - returns AnalogicalExplanation
  - source_description stored correctly
  - source_process_id is set (non-empty string)
  - matches sorted by structural_similarity descending
  - overall_confidence == 0.0 for empty graph
  - overall_confidence in [0, 1] for non-empty matches
  - explanation_id is a non-empty string
  - process_id override respected
  - top_k override limits matches
  - min_similarity override filters results

Protocol / error:
  - AnalogicalReasoningEngine satisfies AnalogicalEngine protocol
"""

from __future__ import annotations

import pytest

from processes import ProcessGraph, ProcessNode, ProcessState, Transition
from reasoning import (
    AnalogicalEngine,
    AnalogicalExplanation,
    AnalogicalMatch,
    AnalogicalReasoningEngine,
    explain_match,
    find_matches,
    parse_description,
)
from patterns import map_processes


# ===========================================================================
# Helpers
# ===========================================================================


def make_linear_process(pid: str, name: str, n_states: int = 2,
                        confidence: float = 1.0) -> ProcessNode:
    """Build a linear chain process with *n_states* states."""
    states = [
        ProcessState(
            state_id=f"{pid}_s{i}",
            name=f"Stage{i}",
            is_initial=(i == 0),
            is_terminal=(i == n_states - 1),
        )
        for i in range(n_states)
    ]
    transitions = [
        Transition(from_state_id=f"{pid}_s{i}", to_state_id=f"{pid}_s{i+1}",
                   trigger="go")
        for i in range(n_states - 1)
    ]
    return ProcessNode(process_id=pid, name=name, states=states,
                       transitions=transitions, confidence=confidence)


def make_graph(*processes: ProcessNode) -> ProcessGraph:
    pg = ProcessGraph()
    for p in processes:
        pg.add_process(p)
    return pg


# ===========================================================================
# Model defaults
# ===========================================================================


def test_analogical_match_default_properties() -> None:
    m = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="T",
        structural_similarity=0.8, topology_explanation="x",
        stage_mapping=[], confidence=0.8, abstraction_mapping={},
    )
    assert m.properties == {}


def test_analogical_explanation_default_properties() -> None:
    e = AnalogicalExplanation(
        explanation_id="e1", source_description="x",
        source_process_id="s1", matches=[], overall_confidence=0.0,
    )
    assert e.properties == {}


def test_analogical_match_stores_fields() -> None:
    m = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="Target",
        structural_similarity=0.75, topology_explanation="maps well",
        stage_mapping=[("A", "X")], confidence=0.75,
        abstraction_mapping={"onset": "A ↔ X"},
    )
    assert m.structural_similarity == 0.75
    assert m.stage_mapping == [("A", "X")]
    assert m.abstraction_mapping["onset"] == "A ↔ X"


# ===========================================================================
# parse_description
# ===========================================================================


def test_parse_empty_text_fallback() -> None:
    p = parse_description("")
    assert len(p.states) == 2
    assert p.states[0].is_initial
    assert p.states[-1].is_terminal


def test_parse_no_transition_words_fallback() -> None:
    p = parse_description("A complex quantum phenomenon occurs.")
    assert len(p.states) == 2
    assert p.states[0].name == "Onset"
    assert p.states[-1].name == "Completion"


def test_parse_then_gives_three_states() -> None:
    p = parse_description("Water evaporates, then rises, then condenses.")
    assert len(p.states) == 3
    assert len(p.transitions) == 2


def test_parse_multiple_transition_words() -> None:
    p = parse_description("Starts, then processes, then validates, finally completes.")
    assert len(p.states) >= 3


def test_parse_first_state_is_initial() -> None:
    p = parse_description("A begins, then B happens, then C ends.")
    assert p.states[0].is_initial is True


def test_parse_last_state_is_terminal() -> None:
    p = parse_description("A begins, then B happens, then C ends.")
    assert p.states[-1].is_terminal is True


def test_parse_explicit_process_id() -> None:
    p = parse_description("Something happens.", process_id="my_pid")
    assert p.process_id == "my_pid"


def test_parse_deterministic_id_same_text() -> None:
    p1 = parse_description("same text for determinism")
    p2 = parse_description("same text for determinism")
    assert p1.process_id == p2.process_id


def test_parse_different_texts_different_ids() -> None:
    p1 = parse_description("text one")
    p2 = parse_description("text two")
    assert p1.process_id != p2.process_id


def test_parse_name_from_first_sentence() -> None:
    p = parse_description("First sentence. Second sentence.")
    assert "First sentence" in p.name


def test_parse_transitions_link_consecutive_states() -> None:
    p = parse_description("A, then B, then C.")
    assert len(p.transitions) == 2
    assert p.transitions[0].from_state_id == p.states[0].state_id
    assert p.transitions[0].to_state_id == p.states[1].state_id
    assert p.transitions[1].from_state_id == p.states[1].state_id
    assert p.transitions[1].to_state_id == p.states[2].state_id


def test_parse_with_leads_to() -> None:
    p = parse_description("Signal received, leads to activation, leads to response.")
    assert len(p.states) == 3


def test_parse_with_finally() -> None:
    p = parse_description("System initializes, then processes data, finally terminates.")
    assert len(p.states) == 3
    assert p.states[-1].is_terminal is True


# ===========================================================================
# find_matches (free function)
# ===========================================================================


def test_find_matches_empty_graph() -> None:
    source = make_linear_process("src", "Source")
    pg = ProcessGraph()
    assert find_matches(source, pg) == []


def test_find_matches_single_process_returns_it() -> None:
    source = make_linear_process("src", "Source")
    target = make_linear_process("tgt", "Target")
    pg = make_graph(target)
    results = find_matches(source, pg)
    assert len(results) == 1
    assert results[0].target_id == "tgt"


def test_find_matches_excludes_self() -> None:
    p = make_linear_process("src", "Source")
    pg = make_graph(p)
    results = find_matches(p, pg)
    assert all(r.target_id != "src" for r in results)


def test_find_matches_top_k_limit() -> None:
    source = make_linear_process("src", "Source")
    pg = make_graph(*[make_linear_process(f"t{i}", f"Target {i}") for i in range(5)])
    results = find_matches(source, pg, top_k=2)
    assert len(results) <= 2


def test_find_matches_min_similarity_filter() -> None:
    source = make_linear_process("src", "Source")
    target = make_linear_process("tgt", "Target")
    pg = make_graph(target)
    # With min_similarity=1.0 only identical processes would pass
    results = find_matches(source, pg, min_similarity=1.0)
    # source and target have same structure so similarity should be 1.0
    assert all(r.structural_similarity >= 1.0 for r in results)


def test_find_matches_sorted_by_similarity() -> None:
    # Create two targets: one 2-state (matches source well), one 3-state (partial match)
    source = make_linear_process("src", "Source", n_states=2)
    tgt2 = make_linear_process("tgt2", "Two States", n_states=2)
    tgt3 = make_linear_process("tgt3", "Three States", n_states=3)
    pg = make_graph(tgt2, tgt3)
    results = find_matches(source, pg)
    sims = [r.structural_similarity for r in results]
    assert sims == sorted(sims, reverse=True)


# ===========================================================================
# explain_match (free function)
# ===========================================================================


def test_explain_topology_explanation_non_empty() -> None:
    source = make_linear_process("src", "SourceProc")
    target = make_linear_process("tgt", "TargetProc")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert len(match.topology_explanation) > 0


def test_explain_topology_mentions_names() -> None:
    source = make_linear_process("src", "AlphaProcess")
    target = make_linear_process("tgt", "BetaProcess")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert "AlphaProcess" in match.topology_explanation
    assert "BetaProcess" in match.topology_explanation


def test_explain_topology_mentions_similarity() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert "similarity=" in match.topology_explanation


def test_explain_stage_mapping_is_list_of_tuples() -> None:
    source = make_linear_process("src", "Src", n_states=2)
    target = make_linear_process("tgt", "Tgt", n_states=2)
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert isinstance(match.stage_mapping, list)
    for item in match.stage_mapping:
        assert isinstance(item, tuple)
        assert len(item) == 2


def test_explain_abstraction_mapping_has_onset() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert "onset" in match.abstraction_mapping


def test_explain_abstraction_mapping_has_completion() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert "completion" in match.abstraction_mapping


def test_explain_confidence_in_range() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert 0.0 <= match.confidence <= 1.0


def test_explain_target_fields_correct() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "TargetName")
    pg = make_graph(target)
    mapping = map_processes(source, target)
    match = explain_match(mapping, source, pg)
    assert match.target_process_id == "tgt"
    assert match.target_name == "TargetName"


# ===========================================================================
# AnalogicalReasoningEngine
# ===========================================================================


def test_engine_parse_delegates() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    p = engine.parse("A then B then C.", process_id="my_id")
    assert p.process_id == "my_id"
    assert len(p.states) == 3


def test_engine_find_matches_returns_mappings() -> None:
    source = make_linear_process("src", "Source")
    target = make_linear_process("tgt", "Target")
    pg = make_graph(target)
    engine = AnalogicalReasoningEngine(pg)
    results = engine.find_matches(source)
    assert len(results) == 1


def test_engine_find_matches_top_k_override() -> None:
    source = make_linear_process("src", "Source")
    pg = make_graph(*[make_linear_process(f"t{i}", f"T{i}") for i in range(5)])
    engine = AnalogicalReasoningEngine(pg, top_k=10)
    results = engine.find_matches(source, top_k=2)
    assert len(results) <= 2


def test_engine_find_matches_min_similarity_override() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    engine = AnalogicalReasoningEngine(pg)
    # Identical structure → similarity == 1.0 → passes min_similarity=1.0
    results = engine.find_matches(source, min_similarity=1.0)
    assert len(results) == 1


def test_engine_explain_returns_match() -> None:
    source = make_linear_process("src", "Src")
    target = make_linear_process("tgt", "Tgt")
    pg = make_graph(target)
    engine = AnalogicalReasoningEngine(pg)
    mappings = engine.find_matches(source)
    match = engine.explain(mappings[0], source)
    assert isinstance(match, AnalogicalMatch)


def test_engine_reason_returns_explanation() -> None:
    target = make_linear_process("tgt", "Cell Division")
    pg = make_graph(target)
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("Something begins, then processes, then ends.")
    assert isinstance(result, AnalogicalExplanation)


def test_engine_reason_source_description_stored() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    text = "Some process starts, then finishes."
    result = engine.reason(text)
    assert result.source_description == text


def test_engine_reason_source_process_id_set() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("A then B.")
    assert result.source_process_id  # non-empty


def test_engine_reason_empty_graph_no_matches() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("Something begins, then ends.")
    assert result.matches == []
    assert result.overall_confidence == 0.0


def test_engine_reason_overall_confidence_in_range() -> None:
    target = make_linear_process("tgt", "Target")
    pg = make_graph(target)
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("Start, then finish.")
    if result.matches:
        assert 0.0 <= result.overall_confidence <= 1.0


def test_engine_reason_explanation_id_non_empty() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("A then B.")
    assert result.explanation_id


def test_engine_reason_process_id_override() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("A then B.", process_id="custom_pid")
    assert result.source_process_id == "custom_pid"


def test_engine_reason_top_k_override() -> None:
    pg = make_graph(*[make_linear_process(f"t{i}", f"T{i}") for i in range(6)])
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("Start then middle then end.", top_k=2)
    assert len(result.matches) <= 2


def test_engine_reason_matches_sorted_by_similarity() -> None:
    pg = make_graph(
        make_linear_process("t2", "Two", n_states=2),
        make_linear_process("t3", "Three", n_states=3),
    )
    engine = AnalogicalReasoningEngine(pg)
    result = engine.reason("Start then end.")
    sims = [m.structural_similarity for m in result.matches]
    assert sims == sorted(sims, reverse=True)


def test_engine_reason_min_similarity_override() -> None:
    pg = make_graph(make_linear_process("tgt", "Tgt"))
    engine = AnalogicalReasoningEngine(pg)
    # Identical 2-state structure → similarity 1.0 → passes
    result = engine.reason("Begin then complete.", min_similarity=1.0)
    assert all(m.structural_similarity >= 1.0 for m in result.matches)


# ===========================================================================
# Protocol
# ===========================================================================


def test_analogical_engine_protocol() -> None:
    pg = ProcessGraph()
    engine = AnalogicalReasoningEngine(pg)
    assert isinstance(engine, AnalogicalEngine)
