"""
Ontology evolution extension.

Provides:
  OntologyConcept          — data model for a concept in the ontology
  OntologyRelation         — data model for a typed relation between concepts
  OntologyEvolutionEvent   — log entry for a single ontology change
  OntologyEvolutionError   — domain error
  OntologyEvolver          — Protocol (structural subtype)
  IncrementalOntologyEvolver — concrete in-memory stub implementation
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class OntologyConcept:
    """A single concept node in the ontology."""

    concept_id: str
    name: str
    parent_ids: list[str] = field(default_factory=list)
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0  # [0, 1]
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class OntologyRelation:
    """A directed typed relation between two concepts."""

    relation_id: str
    source_id: str
    target_id: str
    relation_type: str  # e.g. "is-a", "part-of", "causes"
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class EvolutionEventType(str, Enum):
    ADD = "add"
    REMOVE = "remove"
    MERGE = "merge"
    SPLIT = "split"
    UPDATE = "update"


@dataclass
class OntologyEvolutionEvent:
    """Record of a single structural change to the ontology."""

    event_id: str
    concept_ids: list[str]  # affected concept IDs
    event_type: EvolutionEventType
    rationale: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class OntologyEvolutionError(Exception):
    """Raised when ontology evolution fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class OntologyEvolver(Protocol):
    """Maintains and evolves an ontology in response to new observations."""

    def add_concept(self, concept: OntologyConcept) -> str:
        """
        Add a new concept to the ontology.

        Returns:
            The concept_id of the added concept.

        Raises:
            OntologyEvolutionError: If the concept already exists or is invalid.
        """
        ...

    def remove_concept(self, concept_id: str) -> OntologyEvolutionEvent:
        """
        Remove a concept by ID.

        Raises:
            OntologyEvolutionError: If the concept is not found.
        """
        ...

    def merge_concepts(
        self,
        source_ids: list[str],
        merged_concept: OntologyConcept,
    ) -> OntologyEvolutionEvent:
        """
        Merge multiple concepts into a single new concept.

        Raises:
            OntologyEvolutionError: If fewer than 2 source IDs are provided or
            any ID is not found.
        """
        ...

    def evolve(
        self,
        observations: list[str],
    ) -> list[OntologyEvolutionEvent]:
        """
        Propose and apply ontology changes based on new observations.

        Returns:
            List of applied evolution events (may be empty).
        """
        ...

    def get_concept(self, concept_id: str) -> OntologyConcept:
        """
        Retrieve a concept by ID.

        Raises:
            OntologyEvolutionError: If not found.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------


class IncrementalOntologyEvolver:
    """
    Stub ontology evolver backed by an in-memory dictionary.

    ``evolve`` is intentionally minimal: it does not perform any NLP
    or clustering.  Subclasses can override it with real logic.
    """

    metric = "ontology_evolution"

    def __init__(self) -> None:
        self._concepts: dict[str, OntologyConcept] = {}
        self._events: list[OntologyEvolutionEvent] = []

    # ------------------------------------------------------------------
    # OntologyEvolver implementation
    # ------------------------------------------------------------------

    def add_concept(self, concept: OntologyConcept) -> str:
        if concept.concept_id in self._concepts:
            raise OntologyEvolutionError(
                f"Concept '{concept.concept_id}' already exists."
            )
        if not concept.name.strip():
            raise OntologyEvolutionError("Concept name must not be empty.")
        if not (0.0 <= concept.confidence <= 1.0):
            raise OntologyEvolutionError(
                f"Concept confidence must be in [0, 1], got {concept.confidence}"
            )
        self._concepts[concept.concept_id] = concept
        event = OntologyEvolutionEvent(
            event_id=str(uuid.uuid4()),
            concept_ids=[concept.concept_id],
            event_type=EvolutionEventType.ADD,
            rationale="Explicit add_concept call",
        )
        self._events.append(event)
        return concept.concept_id

    def remove_concept(self, concept_id: str) -> OntologyEvolutionEvent:
        if concept_id not in self._concepts:
            raise OntologyEvolutionError(
                f"Concept '{concept_id}' not found."
            )
        del self._concepts[concept_id]
        event = OntologyEvolutionEvent(
            event_id=str(uuid.uuid4()),
            concept_ids=[concept_id],
            event_type=EvolutionEventType.REMOVE,
            rationale="Explicit remove_concept call",
        )
        self._events.append(event)
        return event

    def merge_concepts(
        self,
        source_ids: list[str],
        merged_concept: OntologyConcept,
    ) -> OntologyEvolutionEvent:
        if len(source_ids) < 2:
            raise OntologyEvolutionError(
                "merge_concepts requires at least 2 source IDs."
            )
        missing = [sid for sid in source_ids if sid not in self._concepts]
        if missing:
            raise OntologyEvolutionError(
                f"Concepts not found: {missing}"
            )
        for sid in source_ids:
            del self._concepts[sid]
        self._concepts[merged_concept.concept_id] = merged_concept
        event = OntologyEvolutionEvent(
            event_id=str(uuid.uuid4()),
            concept_ids=source_ids + [merged_concept.concept_id],
            event_type=EvolutionEventType.MERGE,
            rationale=f"Merged {source_ids} into {merged_concept.concept_id}",
        )
        self._events.append(event)
        return event

    def evolve(
        self,
        observations: list[str],
    ) -> list[OntologyEvolutionEvent]:
        """
        Stub: adds a new concept for each unique unseen observation token.
        Real implementations would use NLP clustering or LLM calls.
        """
        events: list[OntologyEvolutionEvent] = []
        for obs in observations:
            name = obs.strip()
            if not name:
                continue
            cid = f"auto-{uuid.uuid4().hex[:8]}"
            concept = OntologyConcept(
                concept_id=cid,
                name=name,
                confidence=0.5,
            )
            # Skip if a concept with this name already exists
            if any(c.name == name for c in self._concepts.values()):
                continue
            self.add_concept(concept)
            events.append(self._events[-1])
        return events

    def get_concept(self, concept_id: str) -> OntologyConcept:
        if concept_id not in self._concepts:
            raise OntologyEvolutionError(
                f"Concept '{concept_id}' not found."
            )
        return self._concepts[concept_id]

    # ------------------------------------------------------------------
    # Extras
    # ------------------------------------------------------------------

    @property
    def concepts(self) -> dict[str, OntologyConcept]:
        return dict(self._concepts)

    @property
    def events(self) -> list[OntologyEvolutionEvent]:
        return list(self._events)
