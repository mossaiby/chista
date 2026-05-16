"""
Interactive Assistant Memory — Phase 13 data models.

Classes
-------
ConversationTurn   — a single utterance within a session
Interaction        — a complete query/response pair with optional turn detail
MemorySummary      — distilled summary of one or more interactions
MemoryPattern      — a recurring structural topic pattern across interactions
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationTurn:
    """A single turn (utterance) within a conversational session.

    Parameters
    ----------
    turn_id:
        Unique turn identifier.
    session_id:
        Session this turn belongs to.
    role:
        ``"user"`` or ``"assistant"``.
    text:
        Raw utterance text.
    timestamp:
        ISO 8601 timestamp.
    confidence:
        Confidence in this turn's content (default 1.0).
    provenance:
        Optional metadata about the turn origin.
    tags:
        Free-form labels for filtering.
    """

    turn_id: str
    session_id: str
    role: str
    text: str
    timestamp: str
    confidence: float = 1.0
    provenance: dict[str, object] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class Interaction:
    """A complete query/response interaction with optional turn breakdown.

    Parameters
    ----------
    interaction_id:
        Unique interaction identifier.
    session_id:
        Session this interaction belongs to.
    query:
        User query text.
    response:
        Assistant response text.
    timestamp:
        ISO 8601 timestamp of the interaction.
    confidence:
        Overall confidence score (default 1.0).
    turns:
        Ordered list of :class:`ConversationTurn` objects.
    tags:
        Free-form labels for filtering.
    facts_used:
        IDs of fact items cited in the response.
    analogies_used:
        IDs of analogy items cited in the response.
    metadata:
        Arbitrary key/value metadata.
    """

    interaction_id: str
    session_id: str
    query: str
    response: str
    timestamp: str
    confidence: float = 1.0
    turns: list[ConversationTurn] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    facts_used: list[str] = field(default_factory=list)
    analogies_used: list[str] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class MemorySummary:
    """A distilled summary of one or more related interactions.

    Parameters
    ----------
    summary_id:
        Unique summary identifier (typically a SHA-256 prefix).
    interaction_ids:
        IDs of the interactions this summary covers.
    summary_text:
        Human-readable prose summary.
    key_topics:
        Extracted high-frequency content words.
    confidence:
        Average confidence across covered interactions.
    created_at:
        ISO 8601 creation timestamp.
    updated_at:
        ISO 8601 last-update timestamp.
    metadata:
        Arbitrary key/value metadata.
    """

    summary_id: str
    interaction_ids: list[str]
    summary_text: str
    key_topics: list[str]
    confidence: float
    created_at: str
    updated_at: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class MemoryPattern:
    """A recurring structural topic pattern discovered across interactions.

    Parameters
    ----------
    pattern_id:
        Unique pattern identifier (SHA-256 prefix of the topic word).
    description:
        Human-readable description of the pattern.
    frequency:
        Number of distinct interactions where the topic appeared.
    example_ids:
        Interaction IDs that exemplify this pattern.
    confidence:
        ``frequency / total_interactions`` — prevalence score.
    tags:
        Free-form labels.
    """

    pattern_id: str
    description: str
    frequency: int
    example_ids: list[str]
    confidence: float
    tags: list[str] = field(default_factory=list)
