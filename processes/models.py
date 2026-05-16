"""
Data models for the Process Graph Layer (Phase 6).

All models are plain Python dataclasses with no external dependencies.

Process taxonomy
----------------
ProcessType enumerates the six recognised process archetypes:

  STATE_TRANSITION      — discrete state machine with explicit state nodes
  ACCUMULATION          — quantity accumulates until a threshold / steady state
  THRESHOLD_EVENT       — triggers only when an accumulator crosses a boundary
  FEEDBACK              — output is fed back as input (positive or negative)
  CASCADING_FAILURE     — failure in one component propagates to dependents
  STABILIZATION         — system returns to equilibrium after perturbation
  GENERIC               — catch-all for uncategorised processes

Core objects
------------
ProcessState    — a discrete state within a process
Transition      — a directed edge between two states with a trigger condition
ProcessNode     — the composite process object (states + transitions + metadata)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProcessType(str, Enum):
    """Enumeration of recognised process archetypes."""

    STATE_TRANSITION = "state_transition"
    ACCUMULATION = "accumulation"
    THRESHOLD_EVENT = "threshold_event"
    FEEDBACK = "feedback"
    CASCADING_FAILURE = "cascading_failure"
    STABILIZATION = "stabilization"
    GENERIC = "generic"


@dataclass
class ProcessState:
    """A discrete state within a process.

    Parameters
    ----------
    state_id:
        Unique identifier (scoped within the owning process).
    name:
        Human-readable state label.
    is_initial:
        Whether this is the process entry state.
    is_terminal:
        Whether this is a terminal (absorbing) state.
    properties:
        Arbitrary key-value metadata (e.g. ``{"value": 42}``).
    confidence:
        Probability that this state is correctly identified (0–1).
    """

    state_id: str
    name: str
    is_initial: bool = False
    is_terminal: bool = False
    properties: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0


@dataclass
class Transition:
    """A directed edge between two :class:`ProcessState` objects.

    Parameters
    ----------
    from_state_id:
        Source state ID.
    to_state_id:
        Target state ID.
    trigger:
        Label describing what causes the transition (e.g. ``"temperature > 100°C"``).
    condition:
        Optional guard condition expressed as a string.
    confidence:
        Probability that this transition is correctly modelled (0–1).
    properties:
        Arbitrary metadata.
    """

    from_state_id: str
    to_state_id: str
    trigger: str
    condition: str | None = None
    confidence: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessNode:
    """A composite process object.

    A ``ProcessNode`` embeds its own state machine (states + transitions) and
    supports hierarchical composition via ``parent_id`` / ``children_ids``,
    abstraction via ``abstract_of``, and inheritance / specialisation via
    ``specializes``.

    Parameters
    ----------
    process_id:
        Unique process identifier.
    name:
        Human-readable process name.
    process_type:
        One of the :class:`ProcessType` archetypes.
    description:
        Optional free-text description.
    states:
        Ordered list of :class:`ProcessState` objects.
    transitions:
        List of :class:`Transition` objects between states.
    confidence:
        Overall confidence in this process model (0–1).
    provenance:
        Source metadata (e.g. ``{"document_id": "…", "chunk_id": "…"}``).
    parent_id:
        ID of the parent process node (hierarchical composition).
    children_ids:
        IDs of direct child process nodes.
    abstract_of:
        IDs of lower-level processes that this node abstracts over.
    specializes:
        ID of the base process that this node specialises.
    properties:
        Arbitrary key-value metadata.
    """

    process_id: str
    name: str
    process_type: ProcessType = ProcessType.GENERIC
    description: str = ""
    states: list[ProcessState] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    confidence: float = 1.0
    provenance: dict[str, Any] = field(default_factory=dict)
    # Hierarchical composition
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    # Abstraction / inheritance
    abstract_of: list[str] = field(default_factory=list)
    specializes: str | None = None
    properties: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def get_state(self, state_id: str) -> ProcessState | None:
        """Return the :class:`ProcessState` with *state_id*, or ``None``."""
        for s in self.states:
            if s.state_id == state_id:
                return s
        return None

    def initial_states(self) -> list[ProcessState]:
        """Return all states flagged as initial."""
        return [s for s in self.states if s.is_initial]

    def terminal_states(self) -> list[ProcessState]:
        """Return all states flagged as terminal."""
        return [s for s in self.states if s.is_terminal]

    def transitions_from(self, state_id: str) -> list[Transition]:
        """Return all transitions leaving *state_id*."""
        return [t for t in self.transitions if t.from_state_id == state_id]

    def transitions_to(self, state_id: str) -> list[Transition]:
        """Return all transitions arriving at *state_id*."""
        return [t for t in self.transitions if t.to_state_id == state_id]
