"""
Ingestion module — ingest documents from PDF, Markdown, HTML, and plain text.

Public interface
----------------
Data models:
    Document          — raw byte-level document container
    ParsedDocument    — fully parsed document with sections, citations, chunks
    Section           — section hierarchy node with provenance
    Citation          — in-text or bibliography citation
    FigureRef         — figure reference with optional caption
    TableRef          — table reference with optional caption

Protocols / exceptions:
    DocumentIngester  — protocol all concrete ingesters implement
    IngestionError    — raised on ingestion failures

Entry point:
    IngestionDispatcher — routes a file to the correct ingester; optionally
                          persists to archive via ``save=True``

Submodules (not part of the public API):
    ingestion.pdf, .markdown, .html, .text  — concrete ingesters
    ingestion.chunker                        — semantic chunker
    ingestion.store                          — SQLite-backed archive store
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from .dispatcher import IngestionDispatcher
from .models import (
    Citation,
    Document,
    FigureRef,
    IngestionError,
    ParsedDocument,
    Section,
    TableRef,
)
from .semantic_chunker import SemanticChunker


@runtime_checkable
class DocumentIngester(Protocol):
    """Protocol implemented by every concrete ingester."""

    def ingest(self, path: Path) -> ParsedDocument:
        """Ingest *path* and return a :class:`ParsedDocument`."""
        ...

    def supports(self, path: Path) -> bool:
        """Return ``True`` if this ingester handles the file at *path*."""
        ...


__all__ = [
    # data models
    "Document",
    "ParsedDocument",
    "Section",
    "Citation",
    "FigureRef",
    "TableRef",
    # protocol / error
    "DocumentIngester",
    "IngestionError",
    # entry points
    "IngestionDispatcher",
    "SemanticChunker",
]
