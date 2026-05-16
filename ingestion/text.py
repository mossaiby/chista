"""
Plain-text ingester — handles ``.txt`` and any other unrecognised text file.

Section detection heuristics
-----------------------------
1. **Numbered headings** — lines matching ``1.``, ``1.1``, ``1.1.1`` etc.
2. **ALL-CAPS short lines** — lines that are all uppercase and ≤ 80 chars.
3. **Underlined headings** — a line followed immediately by a line of ``=``
   or ``-`` characters (rst-style).
4. Fallback: treat the whole document as one section named after the file.

Encoding detection uses UTF-8 with ``errors="replace"``; an optional
``chardet`` dependency is used when available to improve accuracy.
"""

from __future__ import annotations

import re
from pathlib import Path

from .chunker import chunk_sections
from .models import IngestionError, ParsedDocument, Section
from ._utils import (
    extract_citations,
    extract_figure_refs,
    extract_table_refs,
    link_section_hierarchy,
    make_doc_id,
    make_id,
)

try:
    import chardet  # optional, improves encoding detection

    _CHARDET_AVAILABLE = True
except ImportError:
    _CHARDET_AVAILABLE = False

_NUMBERED_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+){0,3})\.?\s{1,4}([A-Z][^\n]{3,80})$"
)
_ALLCAPS_HEADING_RE = re.compile(r"^([A-Z][A-Z0-9 ,\-:&]{3,78})$")
_UNDERLINE_CHARS = frozenset("=-~^")


class PlainTextIngester:
    """Ingest plain-text documents."""

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".txt", ".text", ""}

    def ingest(self, path: Path) -> ParsedDocument:
        try:
            return _parse_text(path)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(
                f"Plain-text ingestion failed for '{path}': {exc}"
            ) from exc


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if _CHARDET_AVAILABLE:
        detected = chardet.detect(raw)
        encoding = detected.get("encoding") or "utf-8"
    else:
        encoding = "utf-8"
    return raw.decode(encoding, errors="replace")


def _parse_text(path: Path) -> ParsedDocument:
    content = _read_text(path)
    doc_id = make_doc_id(path)

    lines = content.splitlines()
    sections = _extract_sections(lines, doc_id, path.stem)
    link_section_hierarchy(sections)

    citations = extract_citations(content, doc_id)
    figure_refs = extract_figure_refs(content, doc_id)
    table_refs = extract_table_refs(content, doc_id)
    chunks = chunk_sections(sections, doc_id)

    title = sections[0].title if sections else path.stem

    return ParsedDocument(
        document_id=doc_id,
        source_path=str(path),
        content_type="text",
        title=title,
        sections=sections,
        citations=citations,
        figure_refs=figure_refs,
        table_refs=table_refs,
        chunks=chunks,
        metadata={"line_count": len(lines), "char_count": len(content)},
    )


def _extract_sections(
    lines: list[str], doc_id: str, fallback_title: str
) -> list[Section]:
    # Detect heading lines and their levels
    heading_indices: list[tuple[int, int, str]] = []  # (line_idx, level, title)

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        # RST underline heading: next line is all underline chars
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if (
                len(next_line) >= 3
                and all(c in _UNDERLINE_CHARS for c in next_line)
                and len(next_line) >= len(stripped) // 2
            ):
                char = next_line[0]
                level = 1 if char == "=" else 2 if char == "-" else 3
                heading_indices.append((i, level, stripped))
                continue

        # Numbered heading
        m = _NUMBERED_HEADING_RE.match(stripped)
        if m:
            depth = m.group(1).count(".") + 1
            heading_indices.append((i, min(depth, 6), m.group(2).strip()))
            continue

        # ALL-CAPS heading (only if surrounded by blank lines or at start)
        if _ALLCAPS_HEADING_RE.match(stripped):
            prev_blank = i == 0 or not lines[i - 1].strip()
            next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
            if prev_blank and next_blank:
                heading_indices.append((i, 1, stripped.title()))
                continue

    if not heading_indices:
        return [
            Section(
                section_id=make_id("sec", doc_id, "root"),
                document_id=doc_id,
                title=fallback_title,
                level=1,
                text="\n".join(lines).strip(),
            )
        ]

    sections: list[Section] = []
    for j, (line_idx, level, title) in enumerate(heading_indices):
        next_idx = heading_indices[j + 1][0] if j + 1 < len(heading_indices) else len(lines)
        body_lines = lines[line_idx + 1 : next_idx]
        # Skip RST underline row
        body_text_lines = [
            ln
            for ln in body_lines
            if not (ln.strip() and all(c in _UNDERLINE_CHARS for c in ln.strip()))
        ]
        text = "\n".join(body_text_lines).strip()
        sections.append(
            Section(
                section_id=make_id("sec", doc_id, title, str(j)),
                document_id=doc_id,
                title=title,
                level=level,
                text=text,
            )
        )

    return sections
