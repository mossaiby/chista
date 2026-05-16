"""
Semantic chunker — converts a section list into :class:`~extractors.Chunk` objects.

Splitting strategy
------------------
1. Primary split: double-newline paragraph boundaries.
2. Fallback for long paragraphs (> 1 200 chars): sliding sentence windows
   with a 2-sentence overlap so citations are not isolated.
3. Chunks shorter than ``MIN_CHUNK_CHARS`` are discarded as noise.

Each chunk records the full section ancestry path for provenance.
"""

from __future__ import annotations

import re

from extractors import Chunk

from ._utils import build_section_path, make_id
from .models import Section

MIN_CHUNK_CHARS = 30
MAX_CHUNK_CHARS = 1_200
SENTENCE_WINDOW_SIZE = 800
SENTENCE_OVERLAP = 2  # sentences carried forward into the next window


def chunk_sections(sections: list[Section], doc_id: str) -> list[Chunk]:
    """Convert *sections* into a flat list of :class:`~extractors.Chunk` objects."""
    chunks: list[Chunk] = []
    counter = 0
    for section in sections:
        section_path = build_section_path(section, sections)
        for para in _split_section(section.text):
            if len(para) < MIN_CHUNK_CHARS:
                continue
            chunk_id = make_id("chunk", doc_id, section.section_id, str(counter))
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    section_path=section_path,
                    text=para,
                    semantic_tags=[],
                )
            )
            counter += 1
    return chunks


# ---------------------------------------------------------------------------
# Internal splitting helpers
# ---------------------------------------------------------------------------


def _split_section(text: str) -> list[str]:
    """Split section text into paragraph-sized chunks."""
    raw_paras = re.split(r"\n{2,}", text)
    result: list[str] = []
    for para in raw_paras:
        para = para.strip()
        if not para:
            continue
        if len(para) > MAX_CHUNK_CHARS:
            result.extend(_sentence_windows(para))
        else:
            result.append(para)
    return result


def _sentence_windows(text: str) -> list[str]:
    """Tile *text* into overlapping sentence windows."""
    # Split on sentence-ending punctuation followed by whitespace + capital
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\(])", text)
    windows: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > SENTENCE_WINDOW_SIZE and current:
            windows.append(" ".join(current))
            # carry last SENTENCE_OVERLAP sentences into next window
            current = current[-SENTENCE_OVERLAP:]
            current_len = sum(len(s) for s in current)
        current.append(sent)
        current_len += len(sent)

    if current:
        windows.append(" ".join(current))

    return windows
