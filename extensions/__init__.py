"""
Phase 15 — Future Extensions public surface.

Six extension domains are exposed:

  Hypothesis generation
  ─────────────────────
  GeneratedHypothesis, HypothesisGenerationError,
  HypothesisGenerator (Protocol), RuleBasedHypothesisGenerator

  Ontology evolution
  ──────────────────
  OntologyConcept, OntologyRelation, EvolutionEventType,
  OntologyEvolutionEvent, OntologyEvolutionError,
  OntologyEvolver (Protocol), IncrementalOntologyEvolver

  Temporal simulation
  ───────────────────
  SimulationVariable, SimulationState, SimulationResult,
  TemporalSimulationError, TemporalSimulator (Protocol),
  DiscreteEventSimulator

  Causal inference
  ────────────────
  CausalEdge, CausalGraph, CausalPath, CausalInferenceResult,
  CausalInferenceError, CausalInferenceEngine (Protocol),
  CorrelationCausalEngine

  Distributed graph storage
  ──────────────────────────
  GraphShard, ShardStatus, DistributedQueryResult,
  DistributedGraphError, DistributedGraphStore (Protocol),
  LocalDistributedGraphStore

  Autonomous research agents
  ──────────────────────────
  TaskStatus, ResearchTask, ResearchFinding, AgentReport,
  AgentError, ResearchAgent (Protocol), RuleBasedResearchAgent
"""

from __future__ import annotations

# Hypothesis generation
from extensions.hypothesis import (  # noqa: E402
    GeneratedHypothesis,
    HypothesisGenerationError,
    HypothesisGenerator,
    RuleBasedHypothesisGenerator,
)

# Ontology evolution
from extensions.ontology import (  # noqa: E402
    EvolutionEventType,
    IncrementalOntologyEvolver,
    OntologyConcept,
    OntologyEvolutionError,
    OntologyEvolutionEvent,
    OntologyEvolver,
    OntologyRelation,
)

# Temporal simulation
from extensions.simulation import (  # noqa: E402
    DiscreteEventSimulator,
    SimulationResult,
    SimulationState,
    SimulationVariable,
    TemporalSimulationError,
    TemporalSimulator,
)

# Causal inference
from extensions.causal import (  # noqa: E402
    CausalEdge,
    CausalGraph,
    CausalInferenceEngine,
    CausalInferenceError,
    CausalInferenceResult,
    CausalPath,
    CorrelationCausalEngine,
)

# Distributed graph storage
from extensions.distributed import (  # noqa: E402
    DistributedGraphError,
    DistributedGraphStore,
    DistributedQueryResult,
    GraphShard,
    LocalDistributedGraphStore,
    ShardStatus,
)

# Autonomous research agents
from extensions.agents import (  # noqa: E402
    AgentError,
    AgentReport,
    ResearchAgent,
    ResearchFinding,
    ResearchTask,
    RuleBasedResearchAgent,
    TaskStatus,
)

__all__ = [
    # Hypothesis
    "GeneratedHypothesis",
    "HypothesisGenerationError",
    "HypothesisGenerator",
    "RuleBasedHypothesisGenerator",
    # Ontology
    "OntologyConcept",
    "OntologyRelation",
    "EvolutionEventType",
    "OntologyEvolutionEvent",
    "OntologyEvolutionError",
    "OntologyEvolver",
    "IncrementalOntologyEvolver",
    # Simulation
    "SimulationVariable",
    "SimulationState",
    "SimulationResult",
    "TemporalSimulationError",
    "TemporalSimulator",
    "DiscreteEventSimulator",
    # Causal
    "CausalEdge",
    "CausalGraph",
    "CausalPath",
    "CausalInferenceResult",
    "CausalInferenceError",
    "CausalInferenceEngine",
    "CorrelationCausalEngine",
    # Distributed
    "GraphShard",
    "ShardStatus",
    "DistributedQueryResult",
    "DistributedGraphError",
    "DistributedGraphStore",
    "LocalDistributedGraphStore",
    # Agents
    "TaskStatus",
    "ResearchTask",
    "ResearchFinding",
    "AgentReport",
    "AgentError",
    "ResearchAgent",
    "RuleBasedResearchAgent",
]
