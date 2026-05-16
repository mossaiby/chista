"""
Extractors module — extract structured knowledge from semantic chunks.

Public interface:
    Chunk            — semantic chunk with provenance
    ExtractionResult — typed output of an extraction pass
    Extractor        — protocol for all extractor implementations
    ExtractionError  — raised on extraction failures
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Chunk:
    """A semantic chunk produced during document processing.

    Matches the canonical chunk schema from Phase 3.
    """

    chunk_id: str
    document_id: str
    section_path: list[str]
    text: str
    semantic_tags: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """The output of a single extraction pass over one chunk."""

    chunk_id: str
    document_id: str
    extractor_id: str
    extraction_type: str  # "entity" | "relation" | "claim" | "event" | "process" | …
    items: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0


class ExtractionError(Exception):
    """Raised when extraction fails."""


@runtime_checkable
class Extractor(Protocol):
    """Protocol for all knowledge-extraction implementations."""

    extractor_id: str

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """Extract structured knowledge from *chunk*."""
        ...

    def extraction_type(self) -> str:
        """Return the category of knowledge this extractor produces."""
        ...


__all__ = ["Chunk", "ExtractionResult", "Extractor", "ExtractionError"]
