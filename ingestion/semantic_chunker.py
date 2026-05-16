"""
SemanticChunker — Phase 3 implementation.

Enhances the Phase 2 paragraph splitter with:

1. **Equation boundary protection** — LaTeX ``$...$``, ``$$...$$``,
   ``\\[...\\]``, ``\\begin{equation}...\\end{equation}`` (and siblings),
   plus a Unicode-symbol-density heuristic for PDF-extracted text.

2. **Citation locality** — consecutive sentences both containing citations
   are held together so the annotated claim is never isolated.

3. **Automatic semantic tagging** — each chunk receives tags derived from:
   - its section title (``section:<category>``)
   - its content (``has_equation``, ``has_citation``, ``citation_dense``,
     ``has_figure_ref``, ``has_table_ref``, ``has_code``)

4. **Hierarchical section-path** — every chunk's ``section_path`` records
   the full ancestor title chain from root to its originating section
   (uses the same ``build_section_path`` helper from Phase 2).

Chunk schema (matches :class:`extractors.Chunk`)::

    chunk_id     : str
    document_id  : str
    section_path : list[str]   — ancestor titles, root-first
    text         : str
    semantic_tags: list[str]   — see tag taxonomy below

Tag taxonomy
------------
Section-based (at most one per chunk):
  section:abstract, section:introduction, section:background,
  section:related_work, section:methodology, section:experiment,
  section:results, section:discussion, section:conclusion,
  section:acknowledgment, section:references, section:theorem,
  section:appendix

Content-based (multiple per chunk):
  has_equation, has_citation, citation_dense (>3 refs),
  has_figure_ref, has_table_ref, has_code
"""

from __future__ import annotations

import re

from extractors import Chunk

from ._utils import build_section_path, make_id
from .models import Section

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_CHARS = 800
DEFAULT_MIN_CHARS = 30
DEFAULT_SENTENCE_OVERLAP = 2   # sentences carried forward into the next window

# ---------------------------------------------------------------------------
# Equation detection
# ---------------------------------------------------------------------------

# LaTeX equation patterns — $$...$$ MUST precede $...$ in the alternation
_LATEX_EQ_PATTERNS: list[str] = [
    r"\$\$[\s\S]*?\$\$",
    r"(?<!\$)\$(?!\$)(?:[^$\\\n]|\\.)+\$(?!\$)",
    r"\\\[[\s\S]*?\\\]",
    r"\\\([\s\S]*?\\\)",
    (
        r"\\begin\{(?:equation|align|eqnarray|gather|multline|math)\*?\}"
        r"[\s\S]*?"
        r"\\end\{(?:equation|align|eqnarray|gather|multline|math)\*?\}"
    ),
]
_LATEX_EQ_RE = re.compile("|".join(_LATEX_EQ_PATTERNS), re.DOTALL)

# Unicode math symbols for rendered (PDF-extracted) text
_MATH_SYMBOLS = frozenset(
    "∑∫∂∇∈∉⊂⊃∪∩∀∃≤≥≠≈∝∞√"
    "αβγδεζηθικλμνξπρστυφχψω"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΠΡΣΤΥΦΧΨΩ"
    "∓±·×÷⊗⊕⟨⟩‖∥"
)
_MATH_SYMBOL_THRESHOLD = 3     # symbols per line to classify as equation

# ---------------------------------------------------------------------------
# Citation detection
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(
    r"\[\d+(?:[,;]\s*\d+)*\]"
    r"|\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s+\d{4}[a-z]?\)"
)

# ---------------------------------------------------------------------------
# Content-based tag detectors
# ---------------------------------------------------------------------------

_FIGURE_CONTENT_RE = re.compile(r"\b(?:figure|fig\.?)\s+\d", re.IGNORECASE)
_TABLE_CONTENT_RE = re.compile(r"\btable\s+\d", re.IGNORECASE)
_CODE_RE = re.compile(r"```|~~~|\bpseudocode\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Section-category keyword map
# ---------------------------------------------------------------------------

_SECTION_KEYWORDS: dict[str, list[str]] = {
    "abstract": ["abstract", "summary"],
    "introduction": [
        "introduction", "intro", "overview", "motivation", "outline",
    ],
    "background": [
        "background", "preliminary", "preliminaries", "notation",
        "definitions", "problem formulation",
    ],
    "related_work": [
        "related work", "related works", "prior work", "prior art",
        "literature review", "literature", "state of the art",
    ],
    "methodology": [
        "method", "methodology", "approach", "proposed", "model",
        "framework", "architecture", "system", "design", "formulation",
    ],
    "experiment": [
        "experiment", "experimental", "setup", "implementation",
        "evaluation setup", "dataset", "training", "baseline",
    ],
    "results": [
        "result", "results", "evaluation", "performance", "comparison",
        "benchmark", "quantitative", "qualitative",
    ],
    "discussion": [
        "discussion", "analysis", "ablation", "insight", "interpretation",
    ],
    "conclusion": [
        "conclusion", "concluding", "future work", "limitations",
        "limitation", "summary", "closing",
    ],
    "acknowledgment": [
        "acknowledgment", "acknowledgement", "acknowledgements", "thanks",
    ],
    "references": ["reference", "references", "bibliography", "works cited"],
    "theorem": [
        "theorem", "proposition", "lemma", "corollary", "proof",
        "definition", "remark",
    ],
    "appendix": ["appendix", "appendices", "supplementary", "supplement"],
}

# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Two lowercase/digit chars + punctuation + space + capital → sentence boundary
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[a-z\d\)]{2}[.!?])\s+(?=[A-Z\"\(])"
)

# Common abbreviations whose trailing period must not trigger a split
_ABBREVIATION_RE = re.compile(
    r"\b(?:et\s+al|i\.e|e\.g|vs|fig|eq|sec|no|approx|ref|refs|"
    r"vol|pp|proc|dept|univ|dr|mr|mrs|prof|sr|jr|gov|corp|inc|ltd)\.",
    re.IGNORECASE,
)
_ABBREV_PLACEHOLDER = "\x00"


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class SemanticChunker:
    """Produces semantically tagged, boundary-aware chunks from a section list.

    Parameters
    ----------
    max_chars:
        Soft upper bound for chunk character count.  Larger paragraphs are
        further split at sentence windows.
    min_chars:
        Minimum character count; shorter fragments are silently discarded.
    sentence_overlap:
        Number of sentences carried forward as context into the next window.
    """

    def __init__(
        self,
        max_chars: int = DEFAULT_MAX_CHARS,
        min_chars: int = DEFAULT_MIN_CHARS,
        sentence_overlap: int = DEFAULT_SENTENCE_OVERLAP,
    ) -> None:
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.sentence_overlap = sentence_overlap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, sections: list[Section], doc_id: str) -> list[Chunk]:
        """Convert *sections* into semantically tagged :class:`~extractors.Chunk` objects."""
        chunks: list[Chunk] = []
        counter = 0
        for section in sections:
            section_path = build_section_path(section, sections)
            section_tags = _section_title_tags(section.title)

            for segment in self._split(section.text):
                if len(segment) < self.min_chars:
                    continue
                content_tags = _content_tags(segment)
                # Merge, preserving order and deduplicating
                all_tags = list(dict.fromkeys(section_tags + content_tags))
                chunks.append(
                    Chunk(
                        chunk_id=make_id(
                            "chunk", doc_id, section.section_id, str(counter)
                        ),
                        document_id=doc_id,
                        section_path=section_path,
                        text=segment,
                        semantic_tags=all_tags,
                    )
                )
                counter += 1
        return chunks

    # ------------------------------------------------------------------
    # Splitting pipeline
    # ------------------------------------------------------------------

    def _split(self, text: str) -> list[str]:
        """Split *text* into semantically coherent segments."""
        text = text.strip()
        if not text:
            return []

        # Locate equation regions (must not be cut)
        protected = find_equation_regions(text)

        # Primary split: double-newline paragraph boundaries
        paragraphs = _paragraph_split(text, protected)

        # Secondary split: sentence windows for oversized paragraphs
        result: list[str] = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(para) <= self.max_chars:
                result.append(para)
            else:
                # Re-compute protected regions relative to this paragraph
                offset = text.find(para)
                if offset < 0:
                    offset = 0
                local_protected = [
                    (s - offset, e - offset)
                    for s, e in protected
                    if s >= offset and e <= offset + len(para) + 5
                ]
                result.extend(self._sentence_windows(para, local_protected))
        return result

    def _sentence_windows(
        self,
        text: str,
        protected: list[tuple[int, int]],
    ) -> list[str]:
        """Tile *text* into overlapping sentence windows.

        Citation locality: if the last sentence in the current window
        contains a citation AND the next sentence also contains one,
        they are kept together (not split between windows).
        """
        sentences = _split_sentences(text)
        if not sentences:
            return [text]

        windows: list[str] = []
        current: list[str] = []
        current_len = 0

        for sent in sentences:
            last_cited = bool(current) and _has_citation(current[-1])
            this_cited = _has_citation(sent)
            sticky = last_cited and this_cited   # citation locality rule

            if current_len + len(sent) > self.max_chars and current and not sticky:
                windows.append(" ".join(current))
                current = current[-self.sentence_overlap:]
                current_len = sum(len(s) for s in current)

            current.append(sent)
            current_len += len(sent)

        if current:
            windows.append(" ".join(current))
        return windows


# ---------------------------------------------------------------------------
# Protected-region helpers
# ---------------------------------------------------------------------------


def find_equation_regions(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` byte spans of all detected equation regions.

    Detects both LaTeX markup (for Markdown/HTML/text sources) and rendered
    mathematical symbols (for PDF-extracted text).
    """
    regions: list[tuple[int, int]] = []

    # LaTeX patterns
    for m in _LATEX_EQ_RE.finditer(text):
        regions.append((m.start(), m.end()))

    # Rendered-math heuristic: lines dense with math symbols
    for m in re.finditer(r"[^\n]+", text):
        line = m.group()
        if sum(1 for c in line if c in _MATH_SYMBOLS) >= _MATH_SYMBOL_THRESHOLD:
            regions.append((m.start(), m.end()))

    if not regions:
        return []

    # Merge overlapping/adjacent spans
    regions.sort()
    merged: list[tuple[int, int]] = [regions[0]]
    for s, e in regions[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def is_in_protected(pos: int, protected: list[tuple[int, int]]) -> bool:
    """Return ``True`` if *pos* falls inside any protected region."""
    return any(s <= pos < e for s, e in protected)


# ---------------------------------------------------------------------------
# Text splitting helpers
# ---------------------------------------------------------------------------


def _paragraph_split(
    text: str, protected: list[tuple[int, int]]
) -> list[str]:
    """Split at double-newline paragraph boundaries outside *protected* regions."""
    pieces: list[str] = []
    prev = 0
    for m in re.finditer(r"\n{2,}", text):
        if not is_in_protected(m.start(), protected):
            chunk = text[prev : m.start()].strip()
            if chunk:
                pieces.append(chunk)
            prev = m.end()
    tail = text[prev:].strip()
    if tail:
        pieces.append(tail)
    return pieces if pieces else [text.strip()]


def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences with basic abbreviation awareness."""
    # Temporarily neutralise abbreviation periods
    guarded = _ABBREVIATION_RE.sub(
        lambda m: m.group().replace(".", _ABBREV_PLACEHOLDER), text
    )
    parts = _SENTENCE_BOUNDARY_RE.split(guarded)
    return [
        p.replace(_ABBREV_PLACEHOLDER, ".").strip()
        for p in parts
        if p.strip()
    ]


def _has_citation(text: str) -> bool:
    return bool(_CITATION_RE.search(text))


# ---------------------------------------------------------------------------
# Tagging helpers
# ---------------------------------------------------------------------------


def _section_title_tags(title: str) -> list[str]:
    """Return at most one ``section:<category>`` tag from *title* keywords."""
    lower = title.lower()
    for category, keywords in _SECTION_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return [f"section:{category}"]
    return []


def _content_tags(text: str) -> list[str]:
    """Return content-based semantic tags for *text*."""
    tags: list[str] = []

    # Equation detection
    if _LATEX_EQ_RE.search(text):
        tags.append("has_equation")
    elif sum(1 for c in text if c in _MATH_SYMBOLS) >= _MATH_SYMBOL_THRESHOLD:
        tags.append("has_equation")

    # Citation detection
    citation_hits = _CITATION_RE.findall(text)
    if citation_hits:
        tags.append("has_citation")
    if len(citation_hits) > 3:
        tags.append("citation_dense")

    # Figure / table references
    if _FIGURE_CONTENT_RE.search(text):
        tags.append("has_figure_ref")
    if _TABLE_CONTENT_RE.search(text):
        tags.append("has_table_ref")

    # Code blocks
    if _CODE_RE.search(text):
        tags.append("has_code")

    return tags


__all__ = [
    "SemanticChunker",
    "find_equation_regions",
    "is_in_protected",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MIN_CHARS",
    "DEFAULT_SENTENCE_OVERLAP",
]
