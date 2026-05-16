"""
Phase 2 — ingestion pipeline tests.

Covers:
- Markdown ingestion (section hierarchy, citations, figure refs, chunks)
- Plain-text ingestion (numbered headings, RST underlines, ALL-CAPS)
- HTML ingestion (h1-h6 heading structure, block text extraction)
- Archive store round-trip (save / load / list)
- IngestionDispatcher routing and unsupported format error
- Chunker: paragraph split, sentence-window fallback
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from ingestion import IngestionDispatcher, IngestionError
from ingestion.chunker import chunk_sections, MIN_CHUNK_CHARS
from ingestion.markdown import MarkdownIngester
from ingestion.models import ParsedDocument, Section
from ingestion.text import PlainTextIngester
from ingestion._utils import (
    extract_citations,
    extract_figure_refs,
    extract_table_refs,
    link_section_hierarchy,
    make_id,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def sample_md(tmp_dir: Path) -> Path:
    md = tmp_dir / "paper.md"
    md.write_text(
        textwrap.dedent(
            """\
            # Introduction

            Neural networks have transformed AI research [1].
            See Figure 1 for an overview.

            ## Background

            Early work (LeCun et al., 1998) established CNNs.

            ## Methodology

            We propose a new architecture.
            Table 1 shows the results.
            """
        ),
        encoding="utf-8",
    )
    return md


@pytest.fixture()
def sample_txt(tmp_dir: Path) -> Path:
    txt = tmp_dir / "report.txt"
    txt.write_text(
        textwrap.dedent(
            """\
            1. INTRODUCTION

            This is the introduction paragraph.

            2. METHODS

            These are the methods.
            """
        ),
        encoding="utf-8",
    )
    return txt


@pytest.fixture()
def sample_html(tmp_dir: Path) -> Path:
    html = tmp_dir / "article.html"
    html.write_text(
        textwrap.dedent(
            """\
            <!DOCTYPE html>
            <html>
            <head><title>Test Article</title></head>
            <body>
            <h1>Abstract</h1>
            <p>This paper presents our findings [2].</p>
            <h2>Introduction</h2>
            <p>AI is advancing rapidly. See Figure 2.</p>
            <h2>Conclusion</h2>
            <p>We conclude that the method works.</p>
            </body>
            </html>
            """
        ),
        encoding="utf-8",
    )
    return html


# ---------------------------------------------------------------------------
# Utility extraction tests
# ---------------------------------------------------------------------------


def test_extract_inline_numeric_citations() -> None:
    text = "As shown in [1] and [3, 4] the result holds."
    cits = extract_citations(text, "doc_test")
    types = {c.citation_type for c in cits}
    assert "inline_numeric" in types
    assert len(cits) >= 2


def test_extract_author_year_citations() -> None:
    text = "This is supported by (Smith et al., 2020) and (Jones, 2019)."
    cits = extract_citations(text, "doc_test")
    assert any(c.citation_type == "inline_author_year" for c in cits)


def test_extract_figure_refs() -> None:
    text = "See Figure 1 and Fig. 3a for details."
    refs = extract_figure_refs(text, "doc_test")
    assert len(refs) == 2


def test_extract_table_refs() -> None:
    text = "Table 1 and Table 2 show the comparisons."
    refs = extract_table_refs(text, "doc_test")
    assert len(refs) == 2


def test_link_section_hierarchy() -> None:
    doc_id = "doc_hierarchy"
    s1 = Section(make_id("sec", doc_id, "A"), doc_id, "A", 1, "")
    s2 = Section(make_id("sec", doc_id, "B"), doc_id, "B", 2, "")
    s3 = Section(make_id("sec", doc_id, "C"), doc_id, "C", 2, "")
    s4 = Section(make_id("sec", doc_id, "D"), doc_id, "D", 3, "")
    link_section_hierarchy([s1, s2, s3, s4])
    assert s2.parent_id == s1.section_id
    assert s3.parent_id == s1.section_id
    assert s4.parent_id == s3.section_id
    assert s2.section_id in s1.child_ids
    assert s3.section_id in s1.child_ids


# ---------------------------------------------------------------------------
# Chunker tests
# ---------------------------------------------------------------------------


def test_chunker_produces_chunks() -> None:
    sections = [
        Section(
            "sec_1", "doc_1", "Intro", 1,
            "This is the first paragraph with enough content to pass the filter.\n\n"
            "This is the second paragraph, also long enough to be included.",
        )
    ]
    chunks = chunk_sections(sections, "doc_1")
    assert len(chunks) >= 1
    assert all(len(c.text) >= MIN_CHUNK_CHARS for c in chunks)


def test_chunker_section_path() -> None:
    s1 = Section("sec_1", "doc_1", "Results", 1, "This section contains some meaningful text for testing.")
    chunks = chunk_sections([s1], "doc_1")
    assert chunks[0].section_path == ["Results"]


def test_chunker_long_text_splits() -> None:
    long_text = "This is a sentence. " * 100  # ~2 000 chars, no double newlines
    sections = [Section("sec_1", "doc_1", "Long", 1, long_text)]
    chunks = chunk_sections(sections, "doc_1")
    assert len(chunks) > 1


# ---------------------------------------------------------------------------
# Markdown ingester tests
# ---------------------------------------------------------------------------


def test_markdown_ingester_supports(tmp_dir: Path) -> None:
    ing = MarkdownIngester()
    assert ing.supports(Path("paper.md"))
    assert not ing.supports(Path("paper.pdf"))


def test_markdown_ingestion_sections(sample_md: Path) -> None:
    doc: ParsedDocument = MarkdownIngester().ingest(sample_md)
    assert len(doc.sections) == 3
    titles = [s.title for s in doc.sections]
    assert "Introduction" in titles
    assert "Background" in titles


def test_markdown_ingestion_hierarchy(sample_md: Path) -> None:
    doc = MarkdownIngester().ingest(sample_md)
    h1 = next(s for s in doc.sections if s.level == 1)
    h2s = [s for s in doc.sections if s.level == 2]
    assert all(s.parent_id == h1.section_id for s in h2s)


def test_markdown_ingestion_citations(sample_md: Path) -> None:
    doc = MarkdownIngester().ingest(sample_md)
    assert len(doc.citations) >= 1
    types = {c.citation_type for c in doc.citations}
    assert "inline_numeric" in types or "inline_author_year" in types


def test_markdown_ingestion_figure_refs(sample_md: Path) -> None:
    doc = MarkdownIngester().ingest(sample_md)
    assert len(doc.figure_refs) >= 1


def test_markdown_ingestion_chunks(sample_md: Path) -> None:
    doc = MarkdownIngester().ingest(sample_md)
    assert len(doc.chunks) >= 3
    assert all(c.document_id == doc.document_id for c in doc.chunks)


def test_markdown_provenance_fields(sample_md: Path) -> None:
    doc = MarkdownIngester().ingest(sample_md)
    assert doc.content_type == "markdown"
    assert doc.source_path == str(sample_md)
    assert doc.document_id.startswith("doc_")


# ---------------------------------------------------------------------------
# Plain-text ingester tests
# ---------------------------------------------------------------------------


def test_text_ingester_supports() -> None:
    ing = PlainTextIngester()
    assert ing.supports(Path("notes.txt"))
    assert not ing.supports(Path("notes.md"))


def test_text_ingestion_numbered_headings(sample_txt: Path) -> None:
    doc = PlainTextIngester().ingest(sample_txt)
    assert len(doc.sections) >= 2
    titles = [s.title for s in doc.sections]
    assert any("INTRODUCTION" in t.upper() or "Introduction" in t for t in titles)


def test_text_ingestion_rst_underline(tmp_dir: Path) -> None:
    f = tmp_dir / "rst.txt"
    f.write_text(
        "Overview\n========\n\nSome content here.\n\nDetails\n-------\n\nMore details.\n",
        encoding="utf-8",
    )
    doc = PlainTextIngester().ingest(f)
    assert len(doc.sections) >= 2


# ---------------------------------------------------------------------------
# HTML ingester tests
# ---------------------------------------------------------------------------


def test_html_ingestion_sections(sample_html: Path) -> None:
    from ingestion.html import HTMLIngester

    doc = HTMLIngester().ingest(sample_html)
    assert len(doc.sections) >= 3
    titles = [s.title for s in doc.sections]
    assert "Abstract" in titles


def test_html_ingestion_hierarchy(sample_html: Path) -> None:
    from ingestion.html import HTMLIngester

    doc = HTMLIngester().ingest(sample_html)
    h1 = next((s for s in doc.sections if s.level == 1), None)
    assert h1 is not None


def test_html_ingestion_citations(sample_html: Path) -> None:
    from ingestion.html import HTMLIngester

    doc = HTMLIngester().ingest(sample_html)
    assert len(doc.citations) >= 1


# ---------------------------------------------------------------------------
# Archive store tests
# ---------------------------------------------------------------------------


def test_store_save_and_load(sample_md: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ingestion.store as store

    tmp_archive = sample_md.parent / "archive"
    tmp_archive.mkdir(exist_ok=True)
    monkeypatch.setattr(store, "_ARCHIVE_DIR", tmp_archive)
    monkeypatch.setattr(store, "_INDEX_DB", tmp_archive / "index.db")

    doc = MarkdownIngester().ingest(sample_md)
    saved_path = store.save(doc)
    assert saved_path.exists()

    loaded = store.load(doc.document_id)
    assert loaded is not None
    assert loaded.document_id == doc.document_id
    assert loaded.title == doc.title
    assert len(loaded.sections) == len(doc.sections)
    assert len(loaded.chunks) == len(doc.chunks)


def test_store_list_documents(sample_md: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ingestion.store as store

    tmp_archive = sample_md.parent / "archive2"
    tmp_archive.mkdir(exist_ok=True)
    monkeypatch.setattr(store, "_ARCHIVE_DIR", tmp_archive)
    monkeypatch.setattr(store, "_INDEX_DB", tmp_archive / "index.db")

    doc = MarkdownIngester().ingest(sample_md)
    store.save(doc)
    listing = store.list_documents()
    assert any(d["document_id"] == doc.document_id for d in listing)


# ---------------------------------------------------------------------------
# IngestionDispatcher tests
# ---------------------------------------------------------------------------


def test_dispatcher_routes_markdown(sample_md: Path) -> None:
    dispatcher = IngestionDispatcher()
    doc = dispatcher.ingest(sample_md)
    assert doc.content_type == "markdown"


def test_dispatcher_routes_text(sample_txt: Path) -> None:
    dispatcher = IngestionDispatcher()
    doc = dispatcher.ingest(sample_txt)
    assert doc.content_type == "text"


def test_dispatcher_routes_html(sample_html: Path) -> None:
    dispatcher = IngestionDispatcher()
    doc = dispatcher.ingest(sample_html)
    assert doc.content_type == "html"


def test_dispatcher_unsupported_format(tmp_dir: Path) -> None:
    f = tmp_dir / "data.xyz"
    f.write_text("content", encoding="utf-8")
    dispatcher = IngestionDispatcher()
    with pytest.raises(IngestionError, match="No ingester"):
        dispatcher.ingest(f)


def test_dispatcher_missing_file(tmp_dir: Path) -> None:
    dispatcher = IngestionDispatcher()
    with pytest.raises(IngestionError, match="File not found"):
        dispatcher.ingest(tmp_dir / "nonexistent.md")
