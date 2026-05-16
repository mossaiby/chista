"""
Phase 15 — Future Extensions test suite.

Coverage
--------
RuleBasedHypothesisGenerator:
  - generate returns list of GeneratedHypothesis
  - count respects max_hypotheses
  - confidences decrease with each hypothesis
  - all confidences in [0, 1]
  - empty context → empty list
  - duplicate context strings → deduplicated
  - max_hypotheses=0 → HypothesisGenerationError
  - invalid confidence_decay → HypothesisGenerationError
  - rank returns descending confidence order
  - HypothesisGenerator protocol satisfied

IncrementalOntologyEvolver:
  - add_concept returns concept_id
  - get_concept returns added concept
  - duplicate concept raises OntologyEvolutionError
  - empty name raises OntologyEvolutionError
  - invalid confidence raises OntologyEvolutionError
  - remove_concept removes it and returns event
  - remove_concept nonexistent raises OntologyEvolutionError
  - merge_concepts produces merged concept, removes sources
  - merge_concepts < 2 sources raises OntologyEvolutionError
  - merge_concepts missing source raises OntologyEvolutionError
  - evolve adds new concepts for unseen observations
  - evolve skips duplicate observation names
  - OntologyEvolver protocol satisfied

DiscreteEventSimulator:
  - dt=0 raises TemporalSimulationError
  - negative dt raises TemporalSimulationError
  - step advances step counter by 1
  - step advances time by dt
  - step applies dynamics correctly (Euler)
  - identity dynamics leaves values unchanged
  - run returns SimulationResult
  - run trajectory length = n_steps + 1 (including initial)
  - run n_steps=0 raises TemporalSimulationError
  - run metrics contain n_steps, dt, final values
  - TemporalSimulator protocol satisfied

CorrelationCausalEngine:
  - discover with empty observations returns empty graph
  - discover with insufficient observations raises CausalInferenceError
  - discover produces edge for perfectly correlated variables
  - discover does not produce edge for uncorrelated variables
  - discover raises CausalInferenceError for unequal-length observations
  - invalid threshold raises CausalInferenceError
  - infer direct edge returns correct effect
  - infer indirect path returns correct intermediate strength
  - infer no path returns zero effects
  - infer unknown cause raises CausalInferenceError
  - infer unknown effect raises CausalInferenceError
  - CausalInferenceEngine protocol satisfied

LocalDistributedGraphStore:
  - add_shard returns shard_id
  - duplicate shard raises DistributedGraphError
  - get_shard returns added shard
  - get_shard missing raises DistributedGraphError
  - remove_shard removes it
  - remove_shard missing raises DistributedGraphError
  - query finds nodes across shards
  - query skips offline shards
  - query returns DistributedQueryResult with latency_ms
  - rebalance redistributes nodes evenly across online shards
  - rebalance on empty store returns empty list
  - DistributedGraphStore protocol satisfied

RuleBasedResearchAgent:
  - plan returns list of ResearchTask for multi-sentence goal
  - plan empty goal raises AgentError
  - plan respects max_tasks
  - max_tasks=0 raises AgentError
  - execute returns ResearchFinding with task_id
  - execute sets task status to COMPLETED
  - execute empty description raises AgentError
  - report returns AgentReport with overall_confidence
  - report empty findings → overall_confidence = 0.0
  - all_findings accumulates across execute calls
  - ResearchAgent protocol satisfied

Errors:
  - HypothesisGenerationError is Exception
  - OntologyEvolutionError is Exception
  - TemporalSimulationError is Exception
  - CausalInferenceError is Exception
  - DistributedGraphError is Exception
  - AgentError is Exception
"""

from __future__ import annotations

import pytest

from extensions import (
    AgentError,
    AgentReport,
    CausalEdge,
    CausalGraph,
    CausalInferenceEngine,
    CausalInferenceError,
    CausalInferenceResult,
    CorrelationCausalEngine,
    DiscreteEventSimulator,
    DistributedGraphError,
    DistributedGraphStore,
    DistributedQueryResult,
    EvolutionEventType,
    GeneratedHypothesis,
    GraphShard,
    HypothesisGenerationError,
    HypothesisGenerator,
    IncrementalOntologyEvolver,
    LocalDistributedGraphStore,
    OntologyConcept,
    OntologyEvolutionError,
    OntologyEvolver,
    ResearchAgent,
    ResearchFinding,
    ResearchTask,
    RuleBasedHypothesisGenerator,
    RuleBasedResearchAgent,
    ShardStatus,
    SimulationState,
    SimulationVariable,
    TaskStatus,
    TemporalSimulationError,
    TemporalSimulator,
)


# ===========================================================================
# RuleBasedHypothesisGenerator
# ===========================================================================


def test_hypothesis_generate_returns_list() -> None:
    gen = RuleBasedHypothesisGenerator()
    results = gen.generate(["cats sleep", "dogs run"])
    assert isinstance(results, list)
    assert all(isinstance(h, GeneratedHypothesis) for h in results)


def test_hypothesis_generate_count_respects_max() -> None:
    gen = RuleBasedHypothesisGenerator()
    results = gen.generate(["a", "b", "c", "d", "e"], max_hypotheses=3)
    assert len(results) == 3


def test_hypothesis_generate_confidences_decrease() -> None:
    gen = RuleBasedHypothesisGenerator(confidence_decay=0.1)
    results = gen.generate(["a", "b", "c", "d"], max_hypotheses=4)
    confs = [h.confidence for h in results]
    assert confs == sorted(confs, reverse=True)


def test_hypothesis_generate_all_in_range() -> None:
    gen = RuleBasedHypothesisGenerator()
    results = gen.generate(["x", "y", "z"])
    for h in results:
        assert 0.0 <= h.confidence <= 1.0


def test_hypothesis_generate_empty_context() -> None:
    gen = RuleBasedHypothesisGenerator()
    assert gen.generate([]) == []


def test_hypothesis_generate_deduplicates_context() -> None:
    gen = RuleBasedHypothesisGenerator()
    results = gen.generate(["same", "same", "same"], max_hypotheses=5)
    assert len(results) == 1


def test_hypothesis_generate_max_zero_raises() -> None:
    gen = RuleBasedHypothesisGenerator()
    with pytest.raises(HypothesisGenerationError):
        gen.generate(["a"], max_hypotheses=0)


def test_hypothesis_invalid_decay_raises() -> None:
    with pytest.raises(HypothesisGenerationError):
        RuleBasedHypothesisGenerator(confidence_decay=2.0)


def test_hypothesis_rank_descending() -> None:
    gen = RuleBasedHypothesisGenerator()
    hypotheses = [
        GeneratedHypothesis("h1", "stmt1", 0.3),
        GeneratedHypothesis("h2", "stmt2", 0.9),
        GeneratedHypothesis("h3", "stmt3", 0.6),
    ]
    ranked = gen.rank(hypotheses)
    assert [h.confidence for h in ranked] == [0.9, 0.6, 0.3]


def test_hypothesis_protocol_satisfied() -> None:
    gen = RuleBasedHypothesisGenerator()
    assert isinstance(gen, HypothesisGenerator)


# ===========================================================================
# IncrementalOntologyEvolver
# ===========================================================================


def _concept(name: str, cid: str | None = None) -> OntologyConcept:
    return OntologyConcept(
        concept_id=cid or name,
        name=name,
        confidence=0.8,
    )


def test_ontology_add_returns_id() -> None:
    ev = IncrementalOntologyEvolver()
    cid = ev.add_concept(_concept("apple"))
    assert cid == "apple"


def test_ontology_get_concept_found() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("banana"))
    c = ev.get_concept("banana")
    assert c.name == "banana"


def test_ontology_add_duplicate_raises() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("apple"))
    with pytest.raises(OntologyEvolutionError):
        ev.add_concept(_concept("apple"))


def test_ontology_empty_name_raises() -> None:
    ev = IncrementalOntologyEvolver()
    c = OntologyConcept(concept_id="x", name="   ")
    with pytest.raises(OntologyEvolutionError):
        ev.add_concept(c)


def test_ontology_invalid_confidence_raises() -> None:
    ev = IncrementalOntologyEvolver()
    c = OntologyConcept(concept_id="y", name="valid", confidence=1.5)
    with pytest.raises(OntologyEvolutionError):
        ev.add_concept(c)


def test_ontology_remove_concept() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("mango"))
    event = ev.remove_concept("mango")
    assert event.event_type == EvolutionEventType.REMOVE
    with pytest.raises(OntologyEvolutionError):
        ev.get_concept("mango")


def test_ontology_remove_missing_raises() -> None:
    ev = IncrementalOntologyEvolver()
    with pytest.raises(OntologyEvolutionError):
        ev.remove_concept("nonexistent")


def test_ontology_merge_concepts() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("cat"))
    ev.add_concept(_concept("dog"))
    merged = _concept("feline-canine", cid="merged-001")
    event = ev.merge_concepts(["cat", "dog"], merged)
    assert event.event_type == EvolutionEventType.MERGE
    assert ev.get_concept("merged-001").name == "feline-canine"
    with pytest.raises(OntologyEvolutionError):
        ev.get_concept("cat")


def test_ontology_merge_less_than_two_raises() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("solo"))
    with pytest.raises(OntologyEvolutionError):
        ev.merge_concepts(["solo"], _concept("new"))


def test_ontology_merge_missing_source_raises() -> None:
    ev = IncrementalOntologyEvolver()
    ev.add_concept(_concept("exists"))
    with pytest.raises(OntologyEvolutionError):
        ev.merge_concepts(["exists", "ghost"], _concept("merged"))


def test_ontology_evolve_adds_new_concepts() -> None:
    ev = IncrementalOntologyEvolver()
    events = ev.evolve(["gravity", "entropy"])
    assert len(events) == 2
    assert ev.get_concept(events[0].concept_ids[0]).confidence == 0.5


def test_ontology_evolve_skips_duplicates() -> None:
    ev = IncrementalOntologyEvolver()
    ev.evolve(["photon"])
    events = ev.evolve(["photon"])
    assert len(events) == 0


def test_ontology_protocol_satisfied() -> None:
    ev = IncrementalOntologyEvolver()
    assert isinstance(ev, OntologyEvolver)


# ===========================================================================
# DiscreteEventSimulator
# ===========================================================================


def _make_state(values: dict[str, float], step: int = 0, t: float = 0.0) -> SimulationState:
    return SimulationState(
        step=step,
        time=t,
        variables={k: SimulationVariable(name=k, value=v) for k, v in values.items()},
    )


def test_simulation_dt_zero_raises() -> None:
    with pytest.raises(TemporalSimulationError):
        DiscreteEventSimulator(dt=0.0)


def test_simulation_negative_dt_raises() -> None:
    with pytest.raises(TemporalSimulationError):
        DiscreteEventSimulator(dt=-1.0)


def test_simulation_step_increments_step() -> None:
    sim = DiscreteEventSimulator(dt=1.0)
    s0 = _make_state({"x": 0.0})
    s1 = sim.step(s0)
    assert s1.step == 1


def test_simulation_step_advances_time() -> None:
    sim = DiscreteEventSimulator(dt=0.5)
    s0 = _make_state({"x": 0.0})
    s1 = sim.step(s0)
    assert s1.time == pytest.approx(0.5)


def test_simulation_step_applies_dynamics() -> None:
    # dx/dt = 2.0 → after dt=1, x = 0 + 2*1 = 2
    sim = DiscreteEventSimulator(dt=1.0, dynamics=lambda s: {"x": 2.0})
    s0 = _make_state({"x": 0.0})
    s1 = sim.step(s0)
    assert s1.get("x") == pytest.approx(2.0)


def test_simulation_identity_dynamics() -> None:
    sim = DiscreteEventSimulator(dt=1.0)  # no dynamics → identity
    s0 = _make_state({"x": 5.0})
    s1 = sim.step(s0)
    assert s1.get("x") == pytest.approx(5.0)


def test_simulation_run_returns_result() -> None:
    from extensions import SimulationResult
    sim = DiscreteEventSimulator(dt=1.0)
    s0 = _make_state({"x": 0.0})
    result = sim.run(s0, n_steps=3)
    assert isinstance(result, SimulationResult)


def test_simulation_run_trajectory_length() -> None:
    sim = DiscreteEventSimulator(dt=1.0)
    s0 = _make_state({"x": 0.0})
    result = sim.run(s0, n_steps=5)
    assert len(result.states) == 6  # initial + 5 steps


def test_simulation_run_n_steps_zero_raises() -> None:
    sim = DiscreteEventSimulator(dt=1.0)
    s0 = _make_state({"x": 0.0})
    with pytest.raises(TemporalSimulationError):
        sim.run(s0, n_steps=0)


def test_simulation_run_metrics() -> None:
    sim = DiscreteEventSimulator(dt=1.0, dynamics=lambda s: {"x": 1.0})
    s0 = _make_state({"x": 0.0})
    result = sim.run(s0, n_steps=3)
    assert "n_steps" in result.metrics
    assert "x_final" in result.metrics
    assert result.metrics["x_final"] == pytest.approx(3.0)


def test_simulation_protocol_satisfied() -> None:
    sim = DiscreteEventSimulator(dt=1.0)
    assert isinstance(sim, TemporalSimulator)


# ===========================================================================
# CorrelationCausalEngine
# ===========================================================================


def test_causal_discover_empty() -> None:
    engine = CorrelationCausalEngine()
    graph = engine.discover({})
    assert graph.nodes == []
    assert graph.edges == []


def test_causal_discover_insufficient_observations_raises() -> None:
    engine = CorrelationCausalEngine()
    with pytest.raises(CausalInferenceError):
        engine.discover({"x": [1.0]})


def test_causal_discover_produces_edge_for_perfect_correlation() -> None:
    engine = CorrelationCausalEngine(correlation_threshold=0.9)
    obs = {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 6.0, 8.0, 10.0]}
    graph = engine.discover(obs)
    assert len(graph.edges) == 1
    assert graph.edges[0].confidence == pytest.approx(1.0)


def test_causal_discover_no_edge_for_uncorrelated() -> None:
    engine = CorrelationCausalEngine(correlation_threshold=0.9)
    obs = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [5.0, 1.0, 4.0, 2.0, 3.0],
    }
    graph = engine.discover(obs)
    assert len(graph.edges) == 0


def test_causal_discover_unequal_lengths_raises() -> None:
    engine = CorrelationCausalEngine()
    with pytest.raises(CausalInferenceError):
        engine.discover({"a": [1.0, 2.0], "b": [1.0]})


def test_causal_invalid_threshold_raises() -> None:
    with pytest.raises(CausalInferenceError):
        CorrelationCausalEngine(correlation_threshold=1.5)


def test_causal_infer_direct_edge() -> None:
    engine = CorrelationCausalEngine()
    graph = CausalGraph(
        nodes=["rain", "wet"],
        edges=[CausalEdge("rain", "wet", strength=0.9, confidence=0.95)],
    )
    result = engine.infer("rain", "wet", graph)
    assert isinstance(result, CausalInferenceResult)
    assert result.direct_effect == pytest.approx(0.9)
    assert result.confidence == pytest.approx(0.95)


def test_causal_infer_indirect_path() -> None:
    engine = CorrelationCausalEngine()
    graph = CausalGraph(
        nodes=["a", "b", "c"],
        edges=[
            CausalEdge("a", "b", strength=0.5, confidence=0.8),
            CausalEdge("b", "c", strength=0.4, confidence=0.9),
        ],
    )
    result = engine.infer("a", "c", graph)
    assert result.indirect_effect == pytest.approx(0.5 * 0.4)
    assert result.direct_effect == pytest.approx(0.0)


def test_causal_infer_no_path() -> None:
    engine = CorrelationCausalEngine()
    graph = CausalGraph(nodes=["x", "y"], edges=[])
    result = engine.infer("x", "y", graph)
    assert result.total_effect == pytest.approx(0.0)
    assert result.confidence == pytest.approx(0.0)


def test_causal_infer_unknown_cause_raises() -> None:
    engine = CorrelationCausalEngine()
    graph = CausalGraph(nodes=["y"], edges=[])
    with pytest.raises(CausalInferenceError):
        engine.infer("x", "y", graph)


def test_causal_infer_unknown_effect_raises() -> None:
    engine = CorrelationCausalEngine()
    graph = CausalGraph(nodes=["x"], edges=[])
    with pytest.raises(CausalInferenceError):
        engine.infer("x", "y", graph)


def test_causal_protocol_satisfied() -> None:
    engine = CorrelationCausalEngine()
    assert isinstance(engine, CausalInferenceEngine)


# ===========================================================================
# LocalDistributedGraphStore
# ===========================================================================


def _shard(sid: str, nodes: list[str] | None = None) -> GraphShard:
    return GraphShard(
        shard_id=sid,
        host="localhost",
        node_ids=nodes or [],
    )


def test_dist_add_shard_returns_id() -> None:
    store = LocalDistributedGraphStore()
    sid = store.add_shard(_shard("s1", ["n1", "n2"]))
    assert sid == "s1"


def test_dist_add_duplicate_raises() -> None:
    store = LocalDistributedGraphStore()
    store.add_shard(_shard("s1"))
    with pytest.raises(DistributedGraphError):
        store.add_shard(_shard("s1"))


def test_dist_get_shard_found() -> None:
    store = LocalDistributedGraphStore()
    store.add_shard(_shard("s2", ["n1"]))
    s = store.get_shard("s2")
    assert s.shard_id == "s2"


def test_dist_get_shard_missing_raises() -> None:
    store = LocalDistributedGraphStore()
    with pytest.raises(DistributedGraphError):
        store.get_shard("ghost")


def test_dist_remove_shard() -> None:
    store = LocalDistributedGraphStore()
    store.add_shard(_shard("s3"))
    store.remove_shard("s3")
    with pytest.raises(DistributedGraphError):
        store.get_shard("s3")


def test_dist_remove_missing_raises() -> None:
    store = LocalDistributedGraphStore()
    with pytest.raises(DistributedGraphError):
        store.remove_shard("ghost")


def test_dist_query_finds_nodes() -> None:
    store = LocalDistributedGraphStore()
    store.add_shard(_shard("s1", ["n1", "n2"]))
    store.add_shard(_shard("s2", ["n3", "n4"]))
    result = store.query(node_ids=["n1", "n3"])
    assert isinstance(result, DistributedQueryResult)
    assert result.total_hits == 2


def test_dist_query_skips_offline_shards() -> None:
    store = LocalDistributedGraphStore()
    s = _shard("s1", ["n1"])
    s.status = ShardStatus.OFFLINE
    store.add_shard(s)
    result = store.query(node_ids=["n1"])
    assert result.total_hits == 0
    assert "s1" not in result.shards_queried


def test_dist_query_has_latency_ms() -> None:
    store = LocalDistributedGraphStore()
    result = store.query()
    assert result.latency_ms >= 0.0


def test_dist_rebalance_redistributes() -> None:
    store = LocalDistributedGraphStore()
    store.add_shard(_shard("s1", ["n1", "n2", "n3", "n4"]))
    store.add_shard(_shard("s2", []))
    store.rebalance()
    s1 = store.get_shard("s1")
    s2 = store.get_shard("s2")
    total = len(s1.node_ids) + len(s2.node_ids)
    assert total == 4
    # After round-robin: s1 gets n1, n3; s2 gets n2, n4 — each has 2
    assert len(s1.node_ids) == 2
    assert len(s2.node_ids) == 2


def test_dist_rebalance_empty_store() -> None:
    store = LocalDistributedGraphStore()
    result = store.rebalance()
    assert result == []


def test_dist_protocol_satisfied() -> None:
    store = LocalDistributedGraphStore()
    assert isinstance(store, DistributedGraphStore)


# ===========================================================================
# RuleBasedResearchAgent
# ===========================================================================


def test_agent_plan_returns_tasks() -> None:
    agent = RuleBasedResearchAgent()
    tasks = agent.plan("What is gravity? How does it affect orbits?")
    assert isinstance(tasks, list)
    assert all(isinstance(t, ResearchTask) for t in tasks)
    assert len(tasks) >= 2


def test_agent_plan_empty_goal_raises() -> None:
    agent = RuleBasedResearchAgent()
    with pytest.raises(AgentError):
        agent.plan("")


def test_agent_plan_respects_max_tasks() -> None:
    agent = RuleBasedResearchAgent(max_tasks=2)
    tasks = agent.plan("A. B. C. D. E.")
    assert len(tasks) <= 2


def test_agent_max_tasks_zero_raises() -> None:
    with pytest.raises(AgentError):
        RuleBasedResearchAgent(max_tasks=0)


def test_agent_execute_returns_finding() -> None:
    agent = RuleBasedResearchAgent()
    task = ResearchTask(task_id="t-001", description="Investigate black holes")
    finding = agent.execute(task)
    assert isinstance(finding, ResearchFinding)
    assert finding.task_id == "t-001"


def test_agent_execute_sets_completed() -> None:
    agent = RuleBasedResearchAgent()
    task = ResearchTask(task_id="t-002", description="Study quasars")
    agent.execute(task)
    assert task.status == TaskStatus.COMPLETED


def test_agent_execute_empty_description_raises() -> None:
    agent = RuleBasedResearchAgent()
    task = ResearchTask(task_id="t-003", description="   ")
    with pytest.raises(AgentError):
        agent.execute(task)


def test_agent_report_returns_report() -> None:
    agent = RuleBasedResearchAgent()
    task = ResearchTask(task_id="t-004", description="Investigate dark matter")
    finding = agent.execute(task)
    report = agent.report("Investigate dark matter", [finding])
    assert isinstance(report, AgentReport)
    assert report.overall_confidence == pytest.approx(0.5)


def test_agent_report_empty_findings() -> None:
    agent = RuleBasedResearchAgent()
    report = agent.report("Goal with no findings", [])
    assert report.overall_confidence == pytest.approx(0.0)


def test_agent_all_findings_accumulates() -> None:
    agent = RuleBasedResearchAgent()
    t1 = ResearchTask(task_id="x1", description="Task one")
    t2 = ResearchTask(task_id="x2", description="Task two")
    agent.execute(t1)
    agent.execute(t2)
    assert len(agent.all_findings) == 2


def test_agent_protocol_satisfied() -> None:
    agent = RuleBasedResearchAgent()
    assert isinstance(agent, ResearchAgent)


# ===========================================================================
# Error hierarchy
# ===========================================================================


def test_hypothesis_error_is_exception() -> None:
    with pytest.raises(HypothesisGenerationError):
        raise HypothesisGenerationError("test")


def test_ontology_error_is_exception() -> None:
    with pytest.raises(OntologyEvolutionError):
        raise OntologyEvolutionError("test")


def test_simulation_error_is_exception() -> None:
    with pytest.raises(TemporalSimulationError):
        raise TemporalSimulationError("test")


def test_causal_error_is_exception() -> None:
    with pytest.raises(CausalInferenceError):
        raise CausalInferenceError("test")


def test_distributed_error_is_exception() -> None:
    with pytest.raises(DistributedGraphError):
        raise DistributedGraphError("test")


def test_agent_error_is_exception() -> None:
    with pytest.raises(AgentError):
        raise AgentError("test")
