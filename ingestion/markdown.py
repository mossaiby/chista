"""
Markdown ingester — parses ATX headings (``#`` through ``######``) to build a
section hierarchy, then extracts citations and figure/table references.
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

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+\s*)?$", re.MULTILINE)


class MarkdownIngester:
    """Ingest Markdown documents."""

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".md", ".markdown"}

    def ingest(self, path: Path) -> ParsedDocument:
        try:
            return _parse_markdown(path)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(
                f"Markdown ingestion failed for '{path}': {exc}"
            ) from exc


def _parse_markdown(path: Path) -> ParsedDocument:
    content = path.read_text(encoding="utf-8", errors="replace")
    doc_id = make_doc_id(path)

    sections = _extract_sections(content, doc_id)
    link_section_hierarchy(sections)

    citations = extract_citations(content, doc_id)
    figure_refs = extract_figure_refs(content, doc_id)
    table_refs = extract_table_refs(content, doc_id)
    chunks = chunk_sections(sections, doc_id)

    title = sections[0].title if sections else path.stem

    return ParsedDocument(
        document_id=doc_id,
        source_path=str(path),
        content_type="markdown",
        title=title,
        sections=sections,
        citations=citations,
        figure_refs=figure_refs,
        table_refs=table_refs,
        chunks=chunks,
        metadata={"char_count": len(content)},
    )


def _extract_sections(content: str, doc_id: str) -> list[Section]:
    headings = list(_ATX_HEADING_RE.finditer(content))

    if not headings:
        # No headings — treat entire document as one section
        return [
            Section(
                section_id=make_id("sec", doc_id, "root"),
                document_id=doc_id,
                title="Document",
                level=1,
                text=content.strip(),
            )
        ]

    sections: list[Section] = []
    for i, m in enumerate(headings):
        level = len(m.group(1))
        title = m.group(2).strip()
        body_start = m.end()
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
        text = content[body_start:body_end].strip()

        sections.append(
            Section(
                section_id=make_id("sec", doc_id, title, str(i)),
                document_id=doc_id,
                title=title,
                level=level,
                text=text,
            )
        )

    return sections
