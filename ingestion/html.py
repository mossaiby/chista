"""
HTML ingester — uses BeautifulSoup + lxml to extract structured content from
HTML documents.  Falls back gracefully to Python's built-in ``html.parser``
if ``lxml`` is not available.
"""

from __future__ import annotations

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
    from bs4 import BeautifulSoup, NavigableString, Tag

    _BS4_AVAILABLE = True
except ImportError:  # pragma: no cover
    _BS4_AVAILABLE = False

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = {"p", "li", "blockquote", "td", "th", "figcaption", "dd", "dt"}


class HTMLIngester:
    """Ingest HTML documents."""

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".html", ".htm"}

    def ingest(self, path: Path) -> ParsedDocument:
        if not _BS4_AVAILABLE:
            raise IngestionError(
                "beautifulsoup4 is required for HTML ingestion. "
                "Install it with: pip install beautifulsoup4 lxml"
            )
        try:
            return _parse_html(path)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(
                f"HTML ingestion failed for '{path}': {exc}"
            ) from exc


def _parse_html(path: Path) -> ParsedDocument:
    content = path.read_text(encoding="utf-8", errors="replace")
    doc_id = make_doc_id(path)

    # Prefer lxml; fall back to html.parser (always available)
    try:
        soup = BeautifulSoup(content, "lxml")
    except Exception:
        soup = BeautifulSoup(content, "html.parser")

    # Document title
    title_tag = soup.find("title")
    doc_title: str = (
        title_tag.get_text(strip=True) if title_tag else path.stem
    )

    body = soup.find("body") or soup
    sections = _extract_sections(body, doc_id)
    link_section_hierarchy(sections)

    plain_text = body.get_text(separator=" ", strip=True)
    citations = extract_citations(plain_text, doc_id)
    figure_refs = extract_figure_refs(plain_text, doc_id)
    table_refs = extract_table_refs(plain_text, doc_id)
    chunks = chunk_sections(sections, doc_id)

    if sections and sections[0].level == 1:
        doc_title = sections[0].title

    return ParsedDocument(
        document_id=doc_id,
        source_path=str(path),
        content_type="html",
        title=doc_title,
        sections=sections,
        citations=citations,
        figure_refs=figure_refs,
        table_refs=table_refs,
        chunks=chunks,
        metadata={"char_count": len(content)},
    )


def _extract_sections(body: "Tag", doc_id: str) -> list[Section]:
    sections: list[Section] = []
    current: Section | None = None
    current_text: list[str] = []
    idx = 0

    for element in body.descendants:
        if not isinstance(element, Tag):
            continue

        tag = element.name.lower() if element.name else ""

        if tag in _HEADING_TAGS:
            if current is not None:
                current.text = "\n\n".join(current_text).strip()
                sections.append(current)
            level = int(tag[1])
            heading_text = element.get_text(strip=True)
            sec_id = make_id("sec", doc_id, heading_text, str(idx))
            current = Section(
                section_id=sec_id,
                document_id=doc_id,
                title=heading_text,
                level=level,
                text="",
            )
            current_text = []
            idx += 1

        elif tag in _BLOCK_TAGS and current is not None:
            # Avoid duplicating text from nested headings already captured
            for child in element.children:
                if isinstance(child, NavigableString):
                    txt = str(child).strip()
                    if txt:
                        current_text.append(txt)
                elif isinstance(child, Tag) and child.name.lower() not in _HEADING_TAGS:
                    txt = child.get_text(strip=True)
                    if txt:
                        current_text.append(txt)

    if current is not None:
        current.text = "\n\n".join(current_text).strip()
        sections.append(current)

    if not sections:
        full_text = body.get_text(separator="\n", strip=True)
        sections.append(
            Section(
                section_id=make_id("sec", doc_id, "root"),
                document_id=doc_id,
                title="Document",
                level=1,
                text=full_text,
            )
        )

    return sections
