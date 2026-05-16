"""
Semantic chunker convenience wrapper — Phase 3.

:func:`chunk_sections` is the single entry-point used by all ingestion
pipelines.  It delegates to :class:`~ingestion.semantic_chunker.SemanticChunker`
which implements equation boundary protection, citation locality preservation,
and automatic semantic tagging.
"""

from __future__ import annotations

from extractors import Chunk

from .models import Section
from .semantic_chunker import (
    DEFAULT_MIN_CHARS,
    DEFAULT_MAX_CHARS,
    DEFAULT_SENTENCE_OVERLAP,
    SemanticChunker,
)

# Re-exported so callers that imported these names from ingestion.chunker
# continue to work without modification.
MIN_CHUNK_CHARS = DEFAULT_MIN_CHARS
MAX_CHUNK_CHARS = DEFAULT_MAX_CHARS
SENTENCE_OVERLAP = DEFAULT_SENTENCE_OVERLAP

_default_chunker = SemanticChunker()


def chunk_sections(sections: list[Section], doc_id: str) -> list[Chunk]:
    """Convert *sections* into semantically tagged :class:`~extractors.Chunk` objects.

    This is a convenience wrapper around
    :class:`~ingestion.semantic_chunker.SemanticChunker`.
    """
    return _default_chunker.chunk(sections, doc_id)

