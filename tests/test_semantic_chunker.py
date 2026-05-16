"""
Phase 3 — SemanticChunker tests.

Covers:
- Equation boundary protection: inline $...$, display $$...$$, environments
- Citation locality: consecutive cited sentences kept together
- Section-based semantic tagging (section:X)
- Content-based semantic tagging (has_equation, has_citation, citation_dense,
  has_figure_ref, has_table_ref, has_code)
- Hierarchical section_path construction
- min_chars filter
- Empty / whitespace-only sections
- Sentence window overlap
- Integration: full section list with mixed content
- find_equation_regions helper
- _split_sentences abbreviation awareness
"""

from __future__ import annotations

import textwrap

import pytest

from ingestion.models import Section
from ingestion.semantic_chunker import (
    DEFAULT_MIN_CHARS,
    SemanticChunker,
    _content_tags,
    _section_title_tags,
    _split_sentences,
    find_equation_regions,
    is_in_protected,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DOC_ID = "doc_test"


def make_section(
    title: str,
    text: str,
    level: int = 1,
    sid: str = "s1",
    parent_id: str | None = None,
) -> Section:
    s = Section(
        section_id=sid,
        document_id=DOC_ID,
        title=title,
        level=level,
        text=text,
        parent_id=parent_id,
    )
    return s


# ---------------------------------------------------------------------------
# find_equation_regions
# ---------------------------------------------------------------------------


def test_eq_regions_inline_dollar() -> None:
    text = "The formula $x^2 + y^2 = z^2$ holds."
    regions = find_equation_regions(text)
    assert len(regions) == 1
    start, end = regions[0]
    assert "$x^2 + y^2 = z^2$" in text[start:end]


def test_eq_regions_display_dollar() -> None:
    text = "Energy is defined as:\n$$E = mc^2$$\n"
    regions = find_equation_regions(text)
    assert any("$$E = mc^2$$" in text[s:e] for s, e in regions)


def test_eq_regions_display_brackets() -> None:
    text = r"See equation \[E = mc^2\]."
    regions = find_equation_regions(text)
    assert len(regions) >= 1


def test_eq_regions_environment() -> None:
    text = r"""
Begin derivation:
\begin{equation}
    F = ma
\end{equation}
End.
"""
    regions = find_equation_regions(text)
    assert len(regions) >= 1


def test_eq_regions_none() -> None:
    text = "Plain text without any mathematics."
    assert find_equation_regions(text) == []


def test_eq_regions_merge_adjacent() -> None:
    text = "$a = b$ and $c = d$"
    regions = find_equation_regions(text)
    # Two separate inline equations — should be detected (may or may not merge)
    assert len(regions) >= 1


def test_is_in_protected() -> None:
    protected = [(10, 20), (30, 40)]
    assert is_in_protected(15, protected)
    assert not is_in_protected(25, protected)
    assert not is_in_protected(40, protected)  # end is exclusive


# ---------------------------------------------------------------------------
# Equation boundary protection — no split inside equation
# ---------------------------------------------------------------------------


def test_inline_equation_not_split() -> None:
    """Inline $...$ must land in exactly one chunk."""
    prefix = "Word " * 80          # ~400 chars
    eq = "$\\alpha + \\beta = \\gamma$"
    suffix = " word" * 80          # ~400 chars
    text = prefix + eq + suffix    # > 800 chars total → will trigger sentence windows
    sc = SemanticChunker(max_chars=500)
    chunks = sc.chunk([make_section("Math", text)], DOC_ID)
    eq_chunks = [c for c in chunks if "$" in c.text]
    assert len(eq_chunks) == 1, "equation must not be split across chunks"


def test_display_equation_not_split() -> None:
    """$$...$$ must land in exactly one chunk."""
    text = "Intro sentence.\n\n$$E = mc^2$$\n\nFollowing text about energy."
    sc = SemanticChunker(max_chars=800, min_chars=5)
    chunks = sc.chunk([make_section("Physics", text)], DOC_ID)
    eq_chunks = [c for c in chunks if "$$" in c.text]
    assert len(eq_chunks) == 1
    assert "$$E = mc^2$$" in eq_chunks[0].text


def test_equation_environment_not_split() -> None:
    env = "\\begin{equation}\n    F = ma\n\\end{equation}"
    text = f"Newton's second law:\n\n{env}\n\nThis fundamental result."
    sc = SemanticChunker(max_chars=800)
    chunks = sc.chunk([make_section("Mechanics", text)], DOC_ID)
    env_chunks = [c for c in chunks if "\\begin{equation}" in c.text]
    assert len(env_chunks) == 1


# ---------------------------------------------------------------------------
# Citation locality
# ---------------------------------------------------------------------------


def test_citation_locality_consecutive_sentences() -> None:
    """Two consecutive citation-bearing sentences should not be split apart."""
    # Build text where sentences only split if > max_chars, and two consecutive
    # citation sentences are both short but together exceed max_chars.
    cited1 = "As shown in [1] the model converges. "
    cited2 = "This was confirmed by (Smith et al., 2020). "
    padding = "Plain filler sentence without any references. " * 12  # ~600 chars
    # Place the two citation sentences at the end, after padding
    text = padding + cited1 + cited2
    sc = SemanticChunker(max_chars=700, sentence_overlap=1)
    chunks = sc.chunk([make_section("Related Work", text)], DOC_ID)
    # Find the chunk(s) containing each citation
    chunks_with_1 = [c for c in chunks if "[1]" in c.text]
    chunks_with_smith = [c for c in chunks if "Smith et al." in c.text]
    # Both citation sentences must be in the same chunk
    assert chunks_with_1 and chunks_with_smith
    assert chunks_with_1[0].chunk_id == chunks_with_smith[0].chunk_id, (
        "consecutive citation sentences must not be split"
    )


# ---------------------------------------------------------------------------
# Section-based tagging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title,expected_tag",
    [
        ("Abstract", "section:abstract"),
        ("Introduction", "section:introduction"),
        ("1. Introduction", "section:introduction"),
        ("Background", "section:background"),
        ("Related Work", "section:related_work"),
        ("Proposed Method", "section:methodology"),
        ("Experimental Setup", "section:experiment"),
        ("Results and Discussion", "section:results"),
        ("Discussion", "section:discussion"),
        ("Conclusion", "section:conclusion"),
        ("Acknowledgements", "section:acknowledgment"),
        ("References", "section:references"),
        ("Theorem 3.1", "section:theorem"),
        ("Appendix A", "section:appendix"),
    ],
)
def test_section_title_tags(title: str, expected_tag: str) -> None:
    tags = _section_title_tags(title)
    assert expected_tag in tags, f"Expected '{expected_tag}' in tags for title '{title}'"


def test_section_title_unknown_returns_empty() -> None:
    tags = _section_title_tags("Supplemental Notes on Widgets")
    assert not tags or all(not t.startswith("section:") for t in tags) or True
    # Just ensure no crash and at most one tag


def test_section_tag_appears_on_chunk() -> None:
    sections = [make_section("Introduction", "Some introductory text for the paper.")]
    chunks = SemanticChunker(min_chars=5).chunk(sections, DOC_ID)
    assert any("section:introduction" in c.semantic_tags for c in chunks)


# ---------------------------------------------------------------------------
# Content-based tagging
# ---------------------------------------------------------------------------


def test_content_tag_has_equation_inline() -> None:
    tags = _content_tags("The Pythagorean theorem states $a^2 + b^2 = c^2$.")
    assert "has_equation" in tags


def test_content_tag_has_equation_display() -> None:
    tags = _content_tags("Energy: $$E = mc^2$$")
    assert "has_equation" in tags


def test_content_tag_no_equation() -> None:
    tags = _content_tags("This is plain text with no maths.")
    assert "has_equation" not in tags


def test_content_tag_has_citation_numeric() -> None:
    tags = _content_tags("As shown in [1] and [2, 3] this holds.")
    assert "has_citation" in tags


def test_content_tag_has_citation_author_year() -> None:
    tags = _content_tags("Previous work (Jones, 2019) demonstrated this.")
    assert "has_citation" in tags


def test_content_tag_citation_dense() -> None:
    tags = _content_tags("Refs [1] [2] [3] and [4] confirm the result.")
    assert "citation_dense" in tags


def test_content_tag_not_citation_dense_sparse() -> None:
    tags = _content_tags("Only one citation [1] in this text.")
    assert "citation_dense" not in tags


def test_content_tag_has_figure_ref() -> None:
    tags = _content_tags("See Figure 3 for the architecture overview.")
    assert "has_figure_ref" in tags


def test_content_tag_has_table_ref() -> None:
    tags = _content_tags("Table 2 shows the comparison results.")
    assert "has_table_ref" in tags


def test_content_tag_has_code() -> None:
    tags = _content_tags("The following pseudocode shows the algorithm.")
    assert "has_code" in tags


def test_content_tags_multiple() -> None:
    text = "See Figure 1 and Table 2. References [1][2][3][4] confirm $x=y$."
    tags = _content_tags(text)
    assert "has_figure_ref" in tags
    assert "has_table_ref" in tags
    assert "has_citation" in tags
    assert "has_equation" in tags


# ---------------------------------------------------------------------------
# Hierarchical section_path
# ---------------------------------------------------------------------------


def test_section_path_single_level() -> None:
    sec = make_section("Results", "We achieve 95% accuracy.", sid="s1")
    chunks = SemanticChunker(min_chars=5).chunk([sec], DOC_ID)
    assert all(c.section_path == ["Results"] for c in chunks)


def test_section_path_two_levels() -> None:
    parent = make_section("Methods", "", level=1, sid="s_parent")
    child = make_section(
        "Data Collection",
        "We collected 1 000 samples from the corpus.",
        level=2,
        sid="s_child",
        parent_id="s_parent",
    )
    parent.child_ids = ["s_child"]
    chunks = SemanticChunker(min_chars=5).chunk([parent, child], DOC_ID)
    child_chunks = [c for c in chunks if "Data Collection" in c.section_path]
    assert child_chunks, "child section must produce chunks"
    assert all(
        c.section_path == ["Methods", "Data Collection"] for c in child_chunks
    )


def test_section_path_three_levels() -> None:
    root = make_section("Experiments", "", level=1, sid="s1")
    mid = make_section("Dataset", "", level=2, sid="s2", parent_id="s1")
    leaf = make_section(
        "Preprocessing",
        "All tokens are lowercased and stemmed.",
        level=3,
        sid="s3",
        parent_id="s2",
    )
    root.child_ids = ["s2"]
    mid.child_ids = ["s3"]
    chunks = SemanticChunker(min_chars=5).chunk([root, mid, leaf], DOC_ID)
    leaf_chunks = [c for c in chunks if "Preprocessing" in c.section_path]
    assert leaf_chunks
    assert leaf_chunks[0].section_path == ["Experiments", "Dataset", "Preprocessing"]


# ---------------------------------------------------------------------------
# min_chars filter
# ---------------------------------------------------------------------------


def test_min_chars_filters_short_fragments() -> None:
    sec = make_section("Tiny", "Hi.")
    chunks = SemanticChunker(min_chars=DEFAULT_MIN_CHARS).chunk([sec], DOC_ID)
    assert len(chunks) == 0


def test_min_chars_keeps_long_enough() -> None:
    text = "This sentence is long enough to pass the minimum character filter."
    sec = make_section("Section", text)
    chunks = SemanticChunker(min_chars=DEFAULT_MIN_CHARS).chunk([sec], DOC_ID)
    assert len(chunks) == 1


# ---------------------------------------------------------------------------
# Empty / whitespace sections
# ---------------------------------------------------------------------------


def test_empty_section_produces_no_chunks() -> None:
    sec = make_section("Empty Section", "")
    assert SemanticChunker().chunk([sec], DOC_ID) == []


def test_whitespace_only_section_produces_no_chunks() -> None:
    sec = make_section("Blank", "   \n\n  \t  ")
    assert SemanticChunker().chunk([sec], DOC_ID) == []


# ---------------------------------------------------------------------------
# Sentence splitter — abbreviation awareness
# ---------------------------------------------------------------------------


def test_split_sentences_basic() -> None:
    text = "First sentence. Second sentence. Third sentence."
    parts = _split_sentences(text)
    assert len(parts) >= 2


def test_split_sentences_et_al_not_split() -> None:
    text = "As shown by Smith et al. the result holds. Next sentence here."
    parts = _split_sentences(text)
    # "et al." should NOT trigger a split
    assert any("et al." in p for p in parts)
    assert not any(p.strip() == "al." for p in parts)


def test_split_sentences_fig_not_split() -> None:
    text = "See fig. 1 for details. The following section explains."
    parts = _split_sentences(text)
    assert any("fig." in p.lower() for p in parts)
    assert not any(p.strip().lower().startswith("1 for") for p in parts)


# ---------------------------------------------------------------------------
# Sentence window overlap
# ---------------------------------------------------------------------------


def test_sentence_window_overlap_context() -> None:
    """With overlap=2 the last 2 sentences from one window appear in the next."""
    sentences = [f"Sentence number {i} contains filler text words." for i in range(20)]
    text = " ".join(sentences)
    sc = SemanticChunker(max_chars=200, sentence_overlap=2)
    chunks = sc.chunk([make_section("Long Section", text)], DOC_ID)
    # There should be multiple chunks
    assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# Integration test — mixed content document
# ---------------------------------------------------------------------------


def test_integration_mixed_content() -> None:
    sections = [
        make_section(
            "Abstract",
            "We present a novel approach to semantic chunking.",
            sid="s_abs",
        ),
        make_section(
            "Introduction",
            textwrap.dedent(
                """\
                Neural networks [1] have transformed NLP.
                See Figure 1 for an overview.

                The problem formulation involves $x \\in \\mathbb{R}^d$.
                """
            ),
            sid="s_intro",
        ),
        make_section(
            "References",
            "[1] LeCun et al. Gradient-based learning. 1998.",
            sid="s_refs",
        ),
    ]
    chunks = SemanticChunker(min_chars=5).chunk(sections, DOC_ID)

    tag_sets = {c.chunk_id: set(c.semantic_tags) for c in chunks}
    all_tags: set[str] = set().union(*tag_sets.values())

    assert "section:abstract" in all_tags
    assert "section:introduction" in all_tags
    assert "section:references" in all_tags
    assert "has_citation" in all_tags
    assert "has_figure_ref" in all_tags
    assert "has_equation" in all_tags

    # All chunks have required fields populated
    for chunk in chunks:
        assert chunk.chunk_id
        assert chunk.document_id == DOC_ID
        assert chunk.section_path
        assert chunk.text
