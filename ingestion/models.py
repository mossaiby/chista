"""
Data models for ingested and parsed documents.

These are the canonical data structures produced by all ingestion pipelines.
``IngestionError`` lives here so sub-modules can import it without touching
``ingestion/__init__.py`` (which would create a circular import).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from extractors import Chunk


@dataclass
class Document:
    """Raw ingested document — byte-level container with provenance metadata."""

    document_id: str
    source_path: str
    content_type: str  # "pdf" | "markdown" | "html" | "text"
    raw_content: bytes
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Section:
    """A node in the document's section hierarchy."""

    section_id: str
    document_id: str
    title: str
    level: int          # 1 = top-level heading, 2 = sub-heading, …
    text: str
    page_start: int | None = None
    page_end: int | None = None
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)


@dataclass
class Citation:
    """An in-text citation or bibliography entry."""

    citation_id: str
    document_id: str
    raw_text: str
    citation_type: str  # "inline_numeric" | "inline_author_year" | "bibliography"
    page: int | None = None
    section_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FigureRef:
    """A reference to a figure."""

    ref_id: str
    document_id: str
    label: str          # e.g. "Figure 1", "Fig. 2a"
    caption: str = ""
    page: int | None = None
    section_id: str | None = None


@dataclass
class TableRef:
    """A reference to a table."""

    ref_id: str
    document_id: str
    label: str          # e.g. "Table 3"
    caption: str = ""
    page: int | None = None
    section_id: str | None = None


@dataclass
class ParsedDocument:
    """Fully parsed document with section hierarchy, references, and chunks."""

    document_id: str
    source_path: str
    content_type: str
    title: str
    sections: list[Section] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    figure_refs: list[FigureRef] = field(default_factory=list)
    table_refs: list[TableRef] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionError(Exception):
    """Raised when document ingestion fails."""


__all__ = [
    "Document",
    "Section",
    "Citation",
    "FigureRef",
    "TableRef",
    "ParsedDocument",
    "IngestionError",
]
