"""
ProcessExtractor — extract multi-step procedures and workflows.

A *process* is detected when a passage contains sequential or iterative
step markers (``first``, ``then``, ``finally``, ``step 1``, etc.) or
procedural language (``for each``, ``repeat``, ``while``, etc.).

The extractor segments the text into steps and classifies the process type.
"""

from __future__ import annotations

import re

from ._utils import make_eid
from .confidence import score_text
from .models import Process

# ---------------------------------------------------------------------------
# Sequential step markers
# ---------------------------------------------------------------------------

_SEQUENTIAL_MARKERS = [
    "first", "second", "third", "fourth", "fifth",
    "then", "next", "after that", "subsequently", "finally",
    "lastly", "in addition", "additionally", "furthermore",
    "step 1", "step 2", "step 3", "step one", "step two", "step three",
    "1.", "2.", "3.",
    "initially", "to begin", "to start",
    "in the first step", "in the second step", "in the final step",
]

_ITERATIVE_MARKERS = [
    "iteratively", "iterative", "repeatedly", "repetitively",
    "for each", "for every", "at each step", "at each iteration",
    "per epoch", "per step", "loop", "while", "until convergence",
    "until", "recursively", "cyclically",
]

_CONDITIONAL_MARKERS = [
    "if", "when", "unless", "provided that", "given that",
    "in the case of", "otherwise", "in the case where",
    "conditioned on",
]

_PARALLEL_MARKERS = [
    "simultaneously", "in parallel", "concurrently", "at the same time",
    "independently",
]

# Compile each group to a single OR-pattern
def _markers_re(markers: list[str]) -> re.Pattern[str]:
    pattern = "|".join(re.escape(m) for m in sorted(markers, key=len, reverse=True))
    return re.compile(r'\b(?:' + pattern + r')\b', re.IGNORECASE)


_SEQ_RE = _markers_re(_SEQUENTIAL_MARKERS)
_ITER_RE = _markers_re(_ITERATIVE_MARKERS)
_COND_RE = _markers_re(_CONDITIONAL_MARKERS)
_PAR_RE = _markers_re(_PARALLEL_MARKERS)

_STEP_SPLIT_RE = re.compile(
    r'\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|then|next|'
    r'subsequently|finally|lastly|step\s+\d+|in\s+addition)\b',
    re.IGNORECASE,
)

_MIN_PROCESS_CHARS = 60


def _classify_process(text: str) -> str:
    if _ITER_RE.search(text):
        return "iterative"
    if _PAR_RE.search(text):
        return "parallel"
    if _COND_RE.search(text):
        return "conditional"
    return "sequential"


def _extract_steps(text: str) -> list[str]:
    """Split text at step markers and return stripped non-empty fragments."""
    parts = _STEP_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


class ProcessExtractor:
    """Extract multi-step processes and workflows from chunk text."""

    extractor_id = "process_extractor_v1"

    def extraction_type(self) -> str:
        return "process"

    def extract(self, chunk_id: str, document_id: str, text: str) -> list[Process]:
        """Extract processes from *text*.

        A *text* is treated as a process candidate if it contains ≥ 2
        sequential step markers OR at least one iterative/conditional marker.
        """
        processes: list[Process] = []

        # Split text into paragraph segments and test each
        paragraphs = re.split(r'\n{2,}', text)

        for para in paragraphs:
            para = para.strip()
            if len(para) < _MIN_PROCESS_CHARS:
                continue

            seq_count = len(_SEQ_RE.findall(para))
            has_iter = bool(_ITER_RE.search(para))
            has_cond = bool(_COND_RE.search(para))

            if seq_count < 2 and not has_iter and not has_cond:
                continue

            process_type = _classify_process(para)
            steps = _extract_steps(para)
            if len(steps) < 2:
                steps = [para]   # keep as single-step fallback

            conf = score_text(para, base=0.75)
            pid = make_eid("proc", document_id, chunk_id, para[:40])
            processes.append(
                Process(
                    process_id=pid,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    text=para,
                    steps=steps,
                    process_type=process_type,
                    confidence=conf,
                )
            )

        return processes
