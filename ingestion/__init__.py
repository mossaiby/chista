"""
Ingestion module — ingest documents from PDF, Markdown, HTML, and plain text sources.

Public interface:
    Document        — raw document container with provenance metadata
    DocumentIngester — protocol for all ingestion implementations
    IngestionError  — raised on ingestion failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class Document:
    """A raw ingested document with provenance metadata."""

    document_id: str
    source_path: str
    content_type: str  # "pdf" | "markdown" | "html" | "text"
    raw_content: bytes
    metadata: dict = field(default_factory=dict)


class IngestionError(Exception):
    """Raised when document ingestion fails."""


@runtime_checkable
class DocumentIngester(Protocol):
    """Protocol for document ingestion implementations."""

    def ingest(self, path: Path) -> Document:
        """Ingest a document from *path* and return a :class:`Document`."""
        ...

    def supports(self, path: Path) -> bool:
        """Return ``True`` if this ingester handles the given file type."""
        ...


__all__ = ["Document", "DocumentIngester", "IngestionError"]
