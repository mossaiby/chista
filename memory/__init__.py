"""
Memory package — Phase 13: Interactive Assistant Memory.

Public surface
--------------
Data models:
    ConversationTurn   — a single turn within a session
    Interaction        — a complete query/response pair with optional turns
    MemorySummary      — distilled summary of one or more interactions
    MemoryPattern      — a recurring structural topic pattern

Store:
    MemoryStore        — SQLite-backed persistence layer

Retrieval:
    retrieve_interactions — keyword-similarity retrieval over stored interactions
    retrieve_summaries    — keyword-similarity retrieval over stored summaries

Summarizer:
    summarize_interactions — distil interactions into a MemorySummary
    extract_topics         — frequency-based topic extraction

Consolidator:
    consolidate_summaries  — merge overlapping summaries
    find_patterns          — discover recurring interaction topic patterns

Engine:
    AssistantMemoryEngine  — orchestrates all of the above

Protocol:
    MemoryEngine           — structural protocol for memory implementations

Errors:
    MemoryStoreError       — raised on unrecoverable store failures
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .consolidator import consolidate_summaries, find_patterns
from .engine import AssistantMemoryEngine
from .models import ConversationTurn, Interaction, MemoryPattern, MemorySummary
from .retrieval import retrieve_interactions, retrieve_summaries
from .store import MemoryStore
from .summarizer import extract_topics, summarize_interactions


class MemoryStoreError(Exception):
    """Raised on unrecoverable memory store failures."""


@runtime_checkable
class MemoryEngine(Protocol):
    """Protocol for assistant memory implementations.

    Any class that implements :meth:`record`, :meth:`retrieve`,
    :meth:`summarize`, and :meth:`consolidate` with compatible signatures
    satisfies this protocol at runtime (``isinstance`` check).
    """

    def record(self, interaction: Interaction) -> None:
        """Persist *interaction*."""
        ...

    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> list[tuple[Interaction, float]]:
        """Return ranked prior interactions relevant to *query*."""
        ...

    def summarize(self, session_id: str | None = None) -> MemorySummary:
        """Summarize stored interactions, optionally filtered by *session_id*."""
        ...

    def consolidate(self, overlap_threshold: float = 0.3) -> list[MemorySummary]:
        """Merge overlapping summaries and persist the results."""
        ...


__all__ = [
    # models
    "ConversationTurn",
    "Interaction",
    "MemorySummary",
    "MemoryPattern",
    # store
    "MemoryStore",
    # retrieval
    "retrieve_interactions",
    "retrieve_summaries",
    # summarizer
    "summarize_interactions",
    "extract_topics",
    # consolidator
    "consolidate_summaries",
    "find_patterns",
    # engine
    "AssistantMemoryEngine",
    # protocol
    "MemoryEngine",
    # errors
    "MemoryStoreError",
]
