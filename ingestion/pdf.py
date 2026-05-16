"""
PDF ingester — extracts text, section hierarchy, citations, and figure/table
references from research paper PDFs using PyMuPDF (fitz).

Section detection algorithm
---------------------------
1. Collect all text spans with their font sizes.
2. Determine body font size as the most frequent size among long spans.
3. Spans with size ≥ body × 1.08 OR bold+body-size are treated as headings.
4. Unique heading sizes are ranked (largest → H1) up to depth 6.
5. Run a linear scan to assign text to sections and link the hierarchy.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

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
    import fitz  # PyMuPDF

    _FITZ_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FITZ_AVAILABLE = False

_HEADING_SIZE_RATIO = 1.08   # span must be this much larger than body to be a heading
_MAX_HEADING_LEN = 250       # headings are short


class PDFIngester:
    """Ingest research paper PDFs."""

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def ingest(self, path: Path) -> ParsedDocument:
        if not _FITZ_AVAILABLE:
            raise IngestionError(
                "PyMuPDF is required for PDF ingestion. "
                "Install it with: pip install pymupdf"
            )
        try:
            return _parse_pdf(path)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(
                f"PDF ingestion failed for '{path}': {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Internal implementation
# ---------------------------------------------------------------------------


def _parse_pdf(path: Path) -> ParsedDocument:
    doc_id = make_doc_id(path)

    page_spans: list[dict[str, Any]] = []
    page_count = 0

    with fitz.open(str(path)) as pdf:
        page_count = pdf.page_count
        for page_num in range(page_count):
            page = pdf[page_num]
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span["text"].strip()
                        if text:
                            page_spans.append(
                                {
                                    "text": text,
                                    "size": span["size"],
                                    "flags": span["flags"],  # 16=bold, 2=italic
                                    "font": span.get("font", ""),
                                    "page": page_num,
                                    "bbox": span["bbox"],
                                }
                            )

    body_size = _detect_body_size(page_spans)
    sections = _build_sections(page_spans, body_size, doc_id)
    link_section_hierarchy(sections)

    full_text = " ".join(s["text"] for s in page_spans)
    citations = extract_citations(full_text, doc_id)
    figure_refs = extract_figure_refs(full_text, doc_id)
    table_refs = extract_table_refs(full_text, doc_id)
    chunks = chunk_sections(sections, doc_id)

    title = _detect_title(page_spans, body_size) or path.stem

    return ParsedDocument(
        document_id=doc_id,
        source_path=str(path),
        content_type="pdf",
        title=title,
        sections=sections,
        citations=citations,
        figure_refs=figure_refs,
        table_refs=table_refs,
        chunks=chunks,
        metadata={"page_count": page_count},
    )


def _detect_body_size(spans: list[dict[str, Any]]) -> float:
    """Return the most common font size among substantial text spans."""
    sizes = [round(s["size"], 1) for s in spans if len(s["text"]) > 15]
    if not sizes:
        return 10.0
    return Counter(sizes).most_common(1)[0][0]


def _detect_title(spans: list[dict[str, Any]], body_size: float) -> str | None:
    """Heuristic: first large-font span on page 0 is the title."""
    for s in spans:
        if s["page"] == 0 and s["size"] > body_size * 1.3:
            return s["text"].strip()
    return None


def _build_sections(
    spans: list[dict[str, Any]], body_size: float, doc_id: str
) -> list[Section]:
    heading_threshold = body_size * _HEADING_SIZE_RATIO

    # Collect candidate heading sizes
    heading_sizes = sorted(
        {
            round(s["size"], 1)
            for s in spans
            if s["size"] >= heading_threshold
            or (bool(s["flags"] & 16) and s["size"] >= body_size)
        },
        reverse=True,
    )
    size_to_level: dict[float, int] = {
        sz: i + 1 for i, sz in enumerate(heading_sizes[:6])
    }

    sections: list[Section] = []
    current: Section | None = None
    current_text: list[str] = []

    for idx, span in enumerate(spans):
        size = round(span["size"], 1)
        is_bold = bool(span["flags"] & 16)
        is_heading = (
            size in size_to_level
            and (size >= heading_threshold or is_bold)
            and len(span["text"]) <= _MAX_HEADING_LEN
        )

        if is_heading:
            if current is not None:
                current.text = " ".join(current_text).strip()
                sections.append(current)
            sec_id = make_id("sec", doc_id, span["text"], str(idx))
            current = Section(
                section_id=sec_id,
                document_id=doc_id,
                title=span["text"],
                level=size_to_level[size],
                text="",
                page_start=span["page"],
                page_end=span["page"],
            )
            current_text = []
        else:
            if current is not None:
                current_text.append(span["text"])
                current.page_end = span["page"]

    if current is not None:
        current.text = " ".join(current_text).strip()
        sections.append(current)

    # If no headings detected, wrap entire document as one section
    if not sections:
        full_text = " ".join(s["text"] for s in spans)
        page_end = spans[-1]["page"] if spans else 0
        sections.append(
            Section(
                section_id=make_id("sec", doc_id, "root"),
                document_id=doc_id,
                title="Document",
                level=1,
                text=full_text,
                page_start=0,
                page_end=page_end,
            )
        )

    return sections
