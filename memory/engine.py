"""
AssistantMemoryEngine — top-level orchestrator for Phase 13 conversational memory.

The engine integrates all sub-components:

* :mod:`memory.store`       — durable SQLite persistence
* :mod:`memory.retrieval`   — keyword-similarity retrieval of prior interactions
* :mod:`memory.summarizer`  — distillation of interactions into summaries
* :mod:`memory.consolidator`— merging of overlapping summaries and pattern discovery
"""

from __future__ import annotations

from .consolidator import consolidate_summaries, find_patterns
from .models import Interaction, MemoryPattern, MemorySummary
from .retrieval import retrieve_interactions, retrieve_summaries
from .store import MemoryStore
from .summarizer import summarize_interactions


class AssistantMemoryEngine:
    """Conversational memory engine for the Chista assistant.

    Provides persistent storage of interactions, relevance-ranked retrieval of
    prior interactions, on-demand summarization, summary consolidation, and
    discovery of recurring topic patterns.

    Parameters
    ----------
    store:
        Backing :class:`~memory.store.MemoryStore`.  Pass a ``":memory:"``
        store for ephemeral use or a file-backed store for persistence across
        sessions.
    top_k:
        Default number of results returned by :meth:`retrieve` and
        :meth:`retrieve_summaries` when no explicit *top_k* is given.
    """

    def __init__(self, store: MemoryStore, top_k: int = 5) -> None:
        self._store = store
        self._top_k = top_k

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def record(self, interaction: Interaction) -> None:
        """Persist *interaction* to the backing store."""
        self._store.add_interaction(interaction)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[Interaction, float]]:
        """Return the most relevant prior interactions for *query*.

        Parameters
        ----------
        query:
            Natural language query string.
        top_k:
            Override the engine-level default when given.
        """
        return retrieve_interactions(
            self._store,
            query,
            top_k=top_k if top_k is not None else self._top_k,
        )

    def context_for(self, query: str) -> list[Interaction]:
        """Return the relevant prior interactions for *query* (scores omitted)."""
        return [interaction for interaction, _ in self.retrieve(query)]

    # ------------------------------------------------------------------
    # Summarization
    # ------------------------------------------------------------------

    def summarize(self, session_id: str | None = None) -> MemorySummary:
        """Summarize stored interactions and persist the resulting summary.

        Parameters
        ----------
        session_id:
            When given, only interactions belonging to this session are
            summarised.  When ``None``, all stored interactions are used.

        Raises
        ------
        ValueError:
            If no interactions match the given *session_id* (or the store is
            empty when *session_id* is ``None``).
        """
        if session_id is not None:
            interactions = self._store.get_session_interactions(session_id)
        else:
            interactions = self._store.get_all_interactions()

        summary = summarize_interactions(interactions)
        self._store.add_summary(summary)
        return summary

    def retrieve_summaries(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[MemorySummary, float]]:
        """Return the most relevant stored summaries for *query*.

        Parameters
        ----------
        query:
            Natural language query string.
        top_k:
            Override the engine-level default when given.
        """
        return retrieve_summaries(
            self._store,
            query,
            top_k=top_k if top_k is not None else self._top_k,
        )

    # ------------------------------------------------------------------
    # Consolidation
    # ------------------------------------------------------------------

    def consolidate(self, overlap_threshold: float = 0.3) -> list[MemorySummary]:
        """Merge overlapping summaries and persist the consolidated results.

        After consolidation all resulting summaries are upserted into the
        store (replacing any that share an ID with a consolidated version).

        Parameters
        ----------
        overlap_threshold:
            Minimum Jaccard topic-overlap ratio to trigger merging (default 0.3).

        Returns
        -------
        list[MemorySummary]:
            The consolidated summary list (may equal the input list if nothing
            was merged).
        """
        existing = self._store.get_all_summaries()
        consolidated = consolidate_summaries(existing, overlap_threshold=overlap_threshold)
        for summary in consolidated:
            self._store.add_summary(summary)
        return consolidated

    # ------------------------------------------------------------------
    # Pattern discovery
    # ------------------------------------------------------------------

    def find_patterns(self, min_frequency: int = 2) -> list[MemoryPattern]:
        """Discover recurring topic patterns across stored interactions.

        Discovered patterns are persisted to the backing store and returned.

        Parameters
        ----------
        min_frequency:
            Minimum number of distinct queries a topic must appear in to
            qualify as a pattern (default 2).
        """
        interactions = self._store.get_all_interactions()
        patterns = find_patterns(interactions, min_frequency=min_frequency)
        for pattern in patterns:
            self._store.add_pattern(pattern)
        return patterns
