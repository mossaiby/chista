"""
MemoryStore — SQLite-backed persistent store for conversational memory.

Schema
------
``interactions``
    interaction_id (PK), session_id, query, response, timestamp, confidence,
    turns (JSON), tags (JSON), facts_used (JSON), analogies_used (JSON),
    metadata (JSON)

``summaries``
    summary_id (PK), interaction_ids (JSON), summary_text, key_topics (JSON),
    confidence, created_at, updated_at, metadata (JSON)

``patterns``
    pattern_id (PK), description, frequency, example_ids (JSON),
    confidence, tags (JSON)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import ConversationTurn, Interaction, MemoryPattern, MemorySummary

_DDL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id  TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    query           TEXT NOT NULL,
    response        TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 1.0,
    turns           TEXT NOT NULL DEFAULT '[]',
    tags            TEXT NOT NULL DEFAULT '[]',
    facts_used      TEXT NOT NULL DEFAULT '[]',
    analogies_used  TEXT NOT NULL DEFAULT '[]',
    metadata        TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS summaries (
    summary_id       TEXT PRIMARY KEY,
    interaction_ids  TEXT NOT NULL DEFAULT '[]',
    summary_text     TEXT NOT NULL,
    key_topics       TEXT NOT NULL DEFAULT '[]',
    confidence       REAL NOT NULL DEFAULT 1.0,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    metadata         TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS patterns (
    pattern_id   TEXT PRIMARY KEY,
    description  TEXT NOT NULL,
    frequency    INTEGER NOT NULL DEFAULT 1,
    example_ids  TEXT NOT NULL DEFAULT '[]',
    confidence   REAL NOT NULL DEFAULT 1.0,
    tags         TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_interactions_session ON interactions (session_id);
CREATE INDEX IF NOT EXISTS idx_interactions_time    ON interactions (timestamp);
CREATE INDEX IF NOT EXISTS idx_summaries_time       ON summaries (created_at);
"""


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def _dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _loads(s: str) -> object:
    return json.loads(s)


# ---------------------------------------------------------------------------
# Row ↔ dataclass conversion
# ---------------------------------------------------------------------------


def _interaction_to_row(interaction: Interaction) -> tuple:
    turns_json = _dumps(
        [
            {
                "turn_id": t.turn_id,
                "session_id": t.session_id,
                "role": t.role,
                "text": t.text,
                "timestamp": t.timestamp,
                "confidence": t.confidence,
                "provenance": t.provenance,
                "tags": t.tags,
            }
            for t in interaction.turns
        ]
    )
    return (
        interaction.interaction_id,
        interaction.session_id,
        interaction.query,
        interaction.response,
        interaction.timestamp,
        interaction.confidence,
        turns_json,
        _dumps(interaction.tags),
        _dumps(interaction.facts_used),
        _dumps(interaction.analogies_used),
        _dumps(interaction.metadata),
    )


def _row_to_interaction(row: sqlite3.Row) -> Interaction:
    d = dict(row)
    turns_raw = _loads(d["turns"])
    turns = [
        ConversationTurn(
            turn_id=t["turn_id"],
            session_id=t["session_id"],
            role=t["role"],
            text=t["text"],
            timestamp=t["timestamp"],
            confidence=t.get("confidence", 1.0),
            provenance=t.get("provenance", {}),
            tags=t.get("tags", []),
        )
        for t in turns_raw
    ]
    return Interaction(
        interaction_id=d["interaction_id"],
        session_id=d["session_id"],
        query=d["query"],
        response=d["response"],
        timestamp=d["timestamp"],
        confidence=d["confidence"],
        turns=turns,
        tags=_loads(d["tags"]),
        facts_used=_loads(d["facts_used"]),
        analogies_used=_loads(d["analogies_used"]),
        metadata=_loads(d["metadata"]),
    )


def _row_to_summary(row: sqlite3.Row) -> MemorySummary:
    d = dict(row)
    return MemorySummary(
        summary_id=d["summary_id"],
        interaction_ids=_loads(d["interaction_ids"]),
        summary_text=d["summary_text"],
        key_topics=_loads(d["key_topics"]),
        confidence=d["confidence"],
        created_at=d["created_at"],
        updated_at=d["updated_at"],
        metadata=_loads(d["metadata"]),
    )


def _row_to_pattern(row: sqlite3.Row) -> MemoryPattern:
    d = dict(row)
    return MemoryPattern(
        pattern_id=d["pattern_id"],
        description=d["description"],
        frequency=d["frequency"],
        example_ids=_loads(d["example_ids"]),
        confidence=d["confidence"],
        tags=_loads(d["tags"]),
    )


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


class MemoryStore:
    """SQLite-backed store for interactions, summaries, and patterns.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Pass ``":memory:"`` (default)
        for an in-process database that is discarded on close.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Interactions
    # ------------------------------------------------------------------

    def add_interaction(self, interaction: Interaction) -> None:
        """Persist *interaction* (upsert on ``interaction_id``)."""
        sql = """
        INSERT OR REPLACE INTO interactions
            (interaction_id, session_id, query, response, timestamp,
             confidence, turns, tags, facts_used, analogies_used, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        self._conn.execute(sql, _interaction_to_row(interaction))
        self._conn.commit()

    def get_interaction(self, interaction_id: str) -> Interaction | None:
        """Return the interaction with *interaction_id*, or ``None``."""
        row = self._conn.execute(
            "SELECT * FROM interactions WHERE interaction_id = ?",
            (interaction_id,),
        ).fetchone()
        return _row_to_interaction(row) if row else None

    def get_session_interactions(self, session_id: str) -> list[Interaction]:
        """Return all interactions for *session_id* in timestamp order."""
        rows = self._conn.execute(
            "SELECT * FROM interactions WHERE session_id = ? ORDER BY timestamp",
            (session_id,),
        ).fetchall()
        return [_row_to_interaction(r) for r in rows]

    def get_all_interactions(self) -> list[Interaction]:
        """Return all interactions in timestamp order."""
        rows = self._conn.execute(
            "SELECT * FROM interactions ORDER BY timestamp"
        ).fetchall()
        return [_row_to_interaction(r) for r in rows]

    def delete_interaction(self, interaction_id: str) -> bool:
        """Delete the interaction with *interaction_id*.  Returns ``True`` if found."""
        cur = self._conn.execute(
            "DELETE FROM interactions WHERE interaction_id = ?", (interaction_id,)
        )
        self._conn.commit()
        return cur.rowcount > 0

    @property
    def total_interactions(self) -> int:
        """Total number of stored interactions."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM interactions"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def add_summary(self, summary: MemorySummary) -> None:
        """Persist *summary* (upsert on ``summary_id``)."""
        sql = """
        INSERT OR REPLACE INTO summaries
            (summary_id, interaction_ids, summary_text, key_topics,
             confidence, created_at, updated_at, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        self._conn.execute(
            sql,
            (
                summary.summary_id,
                _dumps(summary.interaction_ids),
                summary.summary_text,
                _dumps(summary.key_topics),
                summary.confidence,
                summary.created_at,
                summary.updated_at,
                _dumps(summary.metadata),
            ),
        )
        self._conn.commit()

    def get_summary(self, summary_id: str) -> MemorySummary | None:
        """Return the summary with *summary_id*, or ``None``."""
        row = self._conn.execute(
            "SELECT * FROM summaries WHERE summary_id = ?", (summary_id,)
        ).fetchone()
        return _row_to_summary(row) if row else None

    def get_all_summaries(self) -> list[MemorySummary]:
        """Return all summaries in creation-time order."""
        rows = self._conn.execute(
            "SELECT * FROM summaries ORDER BY created_at"
        ).fetchall()
        return [_row_to_summary(r) for r in rows]

    def delete_summary(self, summary_id: str) -> bool:
        """Delete the summary with *summary_id*.  Returns ``True`` if found."""
        cur = self._conn.execute(
            "DELETE FROM summaries WHERE summary_id = ?", (summary_id,)
        )
        self._conn.commit()
        return cur.rowcount > 0

    @property
    def total_summaries(self) -> int:
        """Total number of stored summaries."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM summaries"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Patterns
    # ------------------------------------------------------------------

    def add_pattern(self, pattern: MemoryPattern) -> None:
        """Persist *pattern* (upsert on ``pattern_id``)."""
        sql = """
        INSERT OR REPLACE INTO patterns
            (pattern_id, description, frequency, example_ids, confidence, tags)
        VALUES (?, ?, ?, ?, ?, ?)
        """
        self._conn.execute(
            sql,
            (
                pattern.pattern_id,
                pattern.description,
                pattern.frequency,
                _dumps(pattern.example_ids),
                pattern.confidence,
                _dumps(pattern.tags),
            ),
        )
        self._conn.commit()

    def get_pattern(self, pattern_id: str) -> MemoryPattern | None:
        """Return the pattern with *pattern_id*, or ``None``."""
        row = self._conn.execute(
            "SELECT * FROM patterns WHERE pattern_id = ?", (pattern_id,)
        ).fetchone()
        return _row_to_pattern(row) if row else None

    def get_all_patterns(self) -> list[MemoryPattern]:
        """Return all patterns sorted by frequency descending."""
        rows = self._conn.execute(
            "SELECT * FROM patterns ORDER BY frequency DESC"
        ).fetchall()
        return [_row_to_pattern(r) for r in rows]

    @property
    def total_patterns(self) -> int:
        """Total number of stored patterns."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM patterns"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Flush and close the SQLite connection."""
        self._conn.commit()
        self._conn.close()
