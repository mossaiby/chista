"""
Archive store — persists :class:`~ingestion.models.ParsedDocument` objects
as JSON files under the ``archive/`` directory.

Layout::

    archive/
        <document_id>.json

Each file is the full JSON serialisation of a ``ParsedDocument`` (via
``dataclasses.asdict``).  The store also maintains a lightweight SQLite
index (``archive/index.db``) for quick provenance lookups.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from pathlib import Path

from .models import ParsedDocument

_ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "archive"
_INDEX_DB = _ARCHIVE_DIR / "index.db"


def _ensure_archive() -> None:
    _ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)


def _get_connection() -> sqlite3.Connection:
    _ensure_archive()
    conn = sqlite3.connect(str(_INDEX_DB))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id  TEXT PRIMARY KEY,
            source_path  TEXT NOT NULL,
            content_type TEXT NOT NULL,
            title        TEXT NOT NULL,
            section_count  INTEGER DEFAULT 0,
            chunk_count    INTEGER DEFAULT 0,
            citation_count INTEGER DEFAULT 0,
            ingested_at  TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    return conn


def save(doc: ParsedDocument) -> Path:
    """Serialise *doc* to ``archive/<document_id>.json`` and update the index.

    Returns the path to the saved JSON file.
    """
    _ensure_archive()
    json_path = _ARCHIVE_DIR / f"{doc.document_id}.json"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(doc), fh, ensure_ascii=False, indent=2)

    conn = _get_connection()
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO documents
                (document_id, source_path, content_type, title,
                 section_count, chunk_count, citation_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc.document_id,
                doc.source_path,
                doc.content_type,
                doc.title,
                len(doc.sections),
                len(doc.chunks),
                len(doc.citations),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return json_path


def load(document_id: str) -> ParsedDocument | None:
    """Load a previously saved document by its ID, or ``None`` if not found."""
    json_path = _ARCHIVE_DIR / f"{document_id}.json"
    if not json_path.exists():
        return None
    with json_path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return _dict_to_parsed_doc(data)


def list_documents() -> list[dict]:
    """Return a summary list of all indexed documents."""
    try:
        conn = _get_connection()
        rows = conn.execute(
            "SELECT document_id, source_path, content_type, title, "
            "section_count, chunk_count, citation_count, ingested_at "
            "FROM documents ORDER BY ingested_at DESC"
        ).fetchall()
        conn.close()
    except sqlite3.Error:
        return []

    keys = [
        "document_id", "source_path", "content_type", "title",
        "section_count", "chunk_count", "citation_count", "ingested_at",
    ]
    return [dict(zip(keys, row)) for row in rows]


# ---------------------------------------------------------------------------
# Deserialisation helper
# ---------------------------------------------------------------------------


def _dict_to_parsed_doc(data: dict) -> ParsedDocument:
    """Reconstruct a :class:`ParsedDocument` from its ``asdict`` representation."""
    from .models import Citation, FigureRef, Section, TableRef
    from extractors import Chunk

    sections = [Section(**s) for s in data.get("sections", [])]
    citations = [Citation(**c) for c in data.get("citations", [])]
    figure_refs = [FigureRef(**f) for f in data.get("figure_refs", [])]
    table_refs = [TableRef(**t) for t in data.get("table_refs", [])]
    chunks = [Chunk(**ch) for ch in data.get("chunks", [])]

    return ParsedDocument(
        document_id=data["document_id"],
        source_path=data["source_path"],
        content_type=data["content_type"],
        title=data["title"],
        sections=sections,
        citations=citations,
        figure_refs=figure_refs,
        table_refs=table_refs,
        chunks=chunks,
        metadata=data.get("metadata", {}),
    )


__all__ = ["save", "load", "list_documents"]
