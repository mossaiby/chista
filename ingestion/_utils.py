"""
Shared utilities for the ingestion module.

Provides:
- Deterministic ID generation
- Section hierarchy linking
- Regex-based citation / figure / table extraction
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import Citation, FigureRef, Section, TableRef

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_INLINE_NUMERIC_RE = re.compile(r"\[(\d+(?:[,;]\s*\d+)*)\]")
_INLINE_AUTHOR_YEAR_RE = re.compile(
    r"\(([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s+\d{4}[a-z]?"
    r"(?:;\s*[A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s+\d{4}[a-z]?)*)\)"
)
_FIGURE_RE = re.compile(r"\b(?:figure|fig\.?)\s+(\d+[a-zA-Z]?)", re.IGNORECASE)
_TABLE_RE = re.compile(r"\btable\s+(\d+[a-zA-Z]?)", re.IGNORECASE)
_CAPTION_RE = re.compile(
    r"(?:figure|fig\.?|table)\s+\d+[a-zA-Z]?\s*[:.]\s*(.{10,200}?)(?=\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------


def make_id(prefix: str, *parts: str) -> str:
    """Return a short, deterministic ID derived from *parts*."""
    digest = hashlib.sha256("||".join(parts).encode()).hexdigest()[:12]
    return f"{prefix}_{digest}"


def make_doc_id(path: Path) -> str:
    """Return a deterministic document ID from an absolute path."""
    return make_id("doc", str(path.resolve()))


# ---------------------------------------------------------------------------
# Section hierarchy
# ---------------------------------------------------------------------------


def link_section_hierarchy(sections: list[Section]) -> None:
    """Assign ``parent_id`` and ``child_ids`` in-place using heading levels."""
    stack: list[Section] = []
    for section in sections:
        while stack and stack[-1].level >= section.level:
            stack.pop()
        if stack:
            section.parent_id = stack[-1].section_id
            if section.section_id not in stack[-1].child_ids:
                stack[-1].child_ids.append(section.section_id)
        stack.append(section)


def build_section_path(section: Section, all_sections: list[Section]) -> list[str]:
    """Return the ancestry title path from root to *section*."""
    sec_map = {s.section_id: s for s in all_sections}
    path: list[str] = []
    current: Section | None = section
    while current is not None:
        path.insert(0, current.title)
        current = sec_map.get(current.parent_id) if current.parent_id else None
    return path


# ---------------------------------------------------------------------------
# Citation extraction
# ---------------------------------------------------------------------------


def extract_citations(text: str, doc_id: str) -> list[Citation]:
    """Extract inline numeric and author-year citations from *text*."""
    citations: list[Citation] = []
    seen: set[str] = set()

    for m in _INLINE_NUMERIC_RE.finditer(text):
        key = m.group()
        if key not in seen:
            seen.add(key)
            citations.append(
                Citation(
                    citation_id=make_id("cit", doc_id, key, str(m.start())),
                    document_id=doc_id,
                    raw_text=key,
                    citation_type="inline_numeric",
                )
            )

    for m in _INLINE_AUTHOR_YEAR_RE.finditer(text):
        key = m.group()
        if key not in seen:
            seen.add(key)
            citations.append(
                Citation(
                    citation_id=make_id("cit", doc_id, key, str(m.start())),
                    document_id=doc_id,
                    raw_text=key,
                    citation_type="inline_author_year",
                )
            )

    return citations


# ---------------------------------------------------------------------------
# Figure / table reference extraction
# ---------------------------------------------------------------------------


def _build_caption_map(text: str) -> dict[str, str]:
    """Build a {lowercased-label: caption} map from the text."""
    caption_map: dict[str, str] = {}
    for m in _CAPTION_RE.finditer(text):
        label_part = m.group(0).split(":")[0].split(".")[0].strip()
        caption = m.group(1).strip()
        caption_map[label_part.lower()] = caption
    return caption_map


def extract_figure_refs(text: str, doc_id: str) -> list[FigureRef]:
    """Extract figure references (with captions when present)."""
    caption_map = _build_caption_map(text)
    seen: set[str] = set()
    refs: list[FigureRef] = []
    for m in _FIGURE_RE.finditer(text):
        label = m.group(0)
        key = label.lower()
        if key not in seen:
            seen.add(key)
            refs.append(
                FigureRef(
                    ref_id=make_id("fig", doc_id, label),
                    document_id=doc_id,
                    label=label,
                    caption=caption_map.get(key, ""),
                )
            )
    return refs


def extract_table_refs(text: str, doc_id: str) -> list[TableRef]:
    """Extract table references (with captions when present)."""
    caption_map = _build_caption_map(text)
    seen: set[str] = set()
    refs: list[TableRef] = []
    for m in _TABLE_RE.finditer(text):
        label = m.group(0)
        key = label.lower()
        if key not in seen:
            seen.add(key)
            refs.append(
                TableRef(
                    ref_id=make_id("tbl", doc_id, label),
                    document_id=doc_id,
                    label=label,
                    caption=caption_map.get(key, ""),
                )
            )
    return refs
