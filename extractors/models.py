"""
Data models for all Phase 4 extraction types.

Every extracted structure carries:
- a unique ID  (``<type>_<sha256[:12]>`` via :func:`extractors._utils.make_eid`)
- the originating ``document_id`` and ``chunk_id``
- a ``confidence`` score in [0.0, 1.0]

Extraction types
----------------
Entity                — named / technical entity
Relation              — typed binary relation between two entity texts
Claim                 — asserted proposition with hedging analysis
Hypothesis            — speculative or postulated statement
Event                 — discrete occurrence with optional temporal context
Process               — multi-step operation / workflow
AnalogicalStructure   — structural similarity between two descriptions
CausalChain           — ordered sequence of cause-effect links
FeedbackLoop          — cyclic causal structure
UncertaintyIndicator  — statement qualified by epistemic uncertainty
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

ENTITY_TYPES = frozenset({
    "concept",       # abstract idea, theory, principle
    "method",        # algorithm, technique, model, framework
    "dataset",       # corpus, benchmark, evaluation set
    "metric",        # accuracy, F1, BLEU, AUC, etc.
    "variable",      # mathematical symbol or statistical quantity
    "person",        # author, researcher
    "organization",  # institution, lab, company
    "acronym",       # ALL-CAPS abbreviation
    "unknown",       # fallback
})


@dataclass
class Entity:
    entity_id: str
    document_id: str
    chunk_id: str
    text: str                     # surface form as it appears in the text
    entity_type: str              # one of ENTITY_TYPES
    confidence: float             # 0.0 – 1.0
    span: tuple[int, int]         # [start, end) character offsets in chunk text
    aliases: list[str] = field(default_factory=list)  # alternate surface forms


# ---------------------------------------------------------------------------
# Relation
# ---------------------------------------------------------------------------

RELATION_TYPES = frozenset({
    "causal",          # X causes / leads to Y
    "correlative",     # X correlates with Y
    "definitional",    # X is defined as / refers to Y
    "comparative",     # X outperforms / is similar to Y
    "temporal",        # X precedes / follows Y
    "part_of",         # X is a component / part of Y
    "general",         # any other verb-mediated relation
})


@dataclass
class Relation:
    relation_id: str
    document_id: str
    chunk_id: str
    subject_text: str
    predicate: str     # the verb phrase / trigger that expresses the relation
    object_text: str
    relation_type: str  # one of RELATION_TYPES
    confidence: float
    span: tuple[int, int]  # span of the full relation clause


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------

CLAIM_TYPES = frozenset({
    "contribution",   # "we propose", "we introduce"
    "finding",        # "we show", "results indicate"
    "limitation",     # "fails to", "does not", "however"
    "general",        # declarative sentence
})


@dataclass
class Claim:
    claim_id: str
    document_id: str
    chunk_id: str
    text: str               # the full claim sentence
    claim_type: str         # one of CLAIM_TYPES
    confidence: float
    hedging_words: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hypothesis
# ---------------------------------------------------------------------------


@dataclass
class Hypothesis:
    hypothesis_id: str
    document_id: str
    chunk_id: str
    text: str               # the hypothetical statement
    trigger_phrase: str     # the phrase that flagged it as a hypothesis
    confidence: float       # confidence that it IS a hypothesis


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------

EVENT_TYPES = frozenset({
    "observation",    # something measured or observed
    "action",         # something done by an agent
    "state_change",   # transition from one state to another
    "result",         # outcome of an action / experiment
})


@dataclass
class Event:
    event_id: str
    document_id: str
    chunk_id: str
    text: str               # event description
    event_type: str         # one of EVENT_TYPES
    temporal_marker: str    # temporal context phrase, or "" if absent
    confidence: float


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------

PROCESS_TYPES = frozenset({
    "sequential",   # linear step sequence
    "iterative",    # repeated / looping steps
    "conditional",  # branching via if/when/unless
    "parallel",     # concurrent sub-processes
})


@dataclass
class Process:
    process_id: str
    document_id: str
    chunk_id: str
    text: str               # full process description
    steps: list[str]        # extracted ordered steps
    process_type: str       # one of PROCESS_TYPES
    confidence: float


# ---------------------------------------------------------------------------
# AnalogicalStructure
# ---------------------------------------------------------------------------


@dataclass
class AnalogicalStructure:
    analogy_id: str
    document_id: str
    chunk_id: str
    source_text: str        # source domain / concept
    target_text: str        # target domain / concept
    mapping_phrase: str     # "similar to", "analogous to", etc.
    confidence: float


# ---------------------------------------------------------------------------
# CausalChain
# ---------------------------------------------------------------------------

CHAIN_TYPES = frozenset({
    "direct",       # A directly causes B
    "mediated",     # A → B → C (intermediate step)
    "conditional",  # if A then B
})


@dataclass
class CausalChain:
    chain_id: str
    document_id: str
    chunk_id: str
    text: str               # full chain description
    links: list[str]        # ordered [cause, effect, ...] chain items
    chain_type: str         # one of CHAIN_TYPES
    confidence: float


# ---------------------------------------------------------------------------
# FeedbackLoop
# ---------------------------------------------------------------------------

LOOP_TYPES = frozenset({
    "positive",     # self-reinforcing / amplifying
    "negative",     # self-correcting / stabilising
    "unspecified",
})


@dataclass
class FeedbackLoop:
    loop_id: str
    document_id: str
    chunk_id: str
    text: str               # the passage describing the loop
    loop_type: str          # one of LOOP_TYPES
    components: list[str]   # named participants / variables in the loop
    confidence: float


# ---------------------------------------------------------------------------
# UncertaintyIndicator
# ---------------------------------------------------------------------------

UNCERTAINTY_TYPES = frozenset({
    "epistemic",    # knowledge limitation ("we believe", "it appears")
    "aleatory",     # inherent randomness ("stochastic", "random")
    "hedged",       # modal / hedge word qualifier
    "numeric",      # explicit numeric range ("±", "~", "between X and Y")
})


@dataclass
class UncertaintyIndicator:
    indicator_id: str
    document_id: str
    chunk_id: str
    text: str                   # the qualified statement
    indicator_type: str         # one of UNCERTAINTY_TYPES
    hedge_words: list[str]      # the specific words that signal uncertainty
    confidence_modifier: float  # subtract this from the base claim confidence
