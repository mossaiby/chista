"""
Natural-language process description parser — Phase 11: Analogical Reasoning Engine.

``parse_description`` converts a short natural-language description of a
process into a :class:`~processes.ProcessNode` with heuristically extracted
states and transitions.

Algorithm
---------
1. Split the input text at *transition words* (then, next, followed by, …)
   using a compiled regex.
2. Each resulting segment becomes one :class:`~processes.ProcessState` whose
   name is the first four words of that segment, capitalised.
3. A linear chain of :class:`~processes.Transition` objects connects
   consecutive states with trigger ``"proceed"``.
4. The first state is marked ``is_initial=True``, the last ``is_terminal=True``.
5. If fewer than two segments are found (no transition words in the text),
   the parser falls back to a minimal two-state process:
   ``Onset ─→ Completion``.

The process ``name`` is the first sentence of the text (up to 80 characters).
"""

from __future__ import annotations

import hashlib
import re

from processes import ProcessNode, ProcessState, Transition

# ---------------------------------------------------------------------------
# Transition-word regex
# ---------------------------------------------------------------------------

_TRANSITION_RE = re.compile(
    r"\b(?:then|next|followed\s+by|after\s+that|subsequently|finally|"
    r"leads?\s+to|causes?\s+to|triggers?|results?\s+in|progresses?\s+to|"
    r"proceeds?\s+to|moves?\s+to|advances?\s+to)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_segments(text: str) -> list[str]:
    """Split *text* at transition words; return non-empty, stripped segments."""
    parts = _TRANSITION_RE.split(text)
    return [p.strip().strip(",;. ") for p in parts if p.strip().strip(",;. ")]


def _segment_to_name(segment: str, max_words: int = 4) -> str:
    """Return a concise state name from the first *max_words* of *segment*."""
    words = segment.split()[:max_words]
    name = " ".join(words).strip(".,;:()")
    return name.capitalize() if name else "State"


def _process_name(text: str) -> str:
    """Extract a process name from the first sentence (≤ 80 chars)."""
    first_sentence = re.split(r"[.!?]", text)[0].strip()
    return first_sentence[:80] if first_sentence else "Parsed Process"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_description(
    text: str,
    process_id: str | None = None,
) -> ProcessNode:
    """Parse a natural-language process description into a :class:`ProcessNode`.

    Parameters
    ----------
    text:
        Natural language description of a process.  May contain transition
        words (``then``, ``next``, ``finally``, ``leads to``, etc.) that
        delimit distinct stages.
    process_id:
        Optional explicit process ID.  If omitted, a deterministic ID is
        generated from a hash of *text*.

    Returns
    -------
    ProcessNode
        A process node with heuristically extracted states and a linear chain
        of transitions.  The node is *not* added to any graph.
    """
    if not text or not text.strip():
        text = "Unknown process"

    # Deterministic ID from text when none supplied
    if process_id is None:
        digest = hashlib.sha256(text.encode()).hexdigest()[:8]
        process_id = f"parsed_{digest}"

    segments = _extract_segments(text)

    if len(segments) < 2:
        # Fallback: minimal two-state process
        states = [
            ProcessState(
                state_id=f"{process_id}_s0",
                name="Onset",
                is_initial=True,
            ),
            ProcessState(
                state_id=f"{process_id}_s1",
                name="Completion",
                is_terminal=True,
            ),
        ]
        transitions = [
            Transition(
                from_state_id=f"{process_id}_s0",
                to_state_id=f"{process_id}_s1",
                trigger="proceed",
            )
        ]
    else:
        last = len(segments) - 1
        states = [
            ProcessState(
                state_id=f"{process_id}_s{i}",
                name=_segment_to_name(seg),
                is_initial=(i == 0),
                is_terminal=(i == last),
            )
            for i, seg in enumerate(segments)
        ]
        transitions = [
            Transition(
                from_state_id=f"{process_id}_s{i}",
                to_state_id=f"{process_id}_s{i + 1}",
                trigger="proceed",
            )
            for i in range(last)
        ]

    return ProcessNode(
        process_id=process_id,
        name=_process_name(text),
        states=states,
        transitions=transitions,
    )
