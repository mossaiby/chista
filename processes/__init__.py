"""
Processes package — Phase 6: Process Graph Layer.

Public surface
--------------
Data models:
    ProcessType           — enum of process archetypes
    ProcessState          — discrete state within a process
    Transition            — intra-process state transition
    ProcessNode           — composite process object

Graph:
    ProcessGraph          — process-centric graph backed by PropertyHypergraphStore
    REL_TRANSITION        — edge relation constant
    REL_CAUSES
    REL_TRIGGERS
    REL_PART_OF
    REL_SPECIALIZES
    REL_ABSTRACTS
    REL_FEEDBACK
    REL_STABILIZES

Composition:
    compose_process       — build composite parent from children
    abstract_over         — create abstraction spanning N concrete processes
    specialize_process    — derive specialised process from base
    inherit_transitions   — copy base transitions to a target process
    get_full_hierarchy    — flat BFS list of a process subtree
    flatten_transitions   — all transitions in a process hierarchy
"""

from __future__ import annotations

from .composition import (
    abstract_over,
    compose_process,
    flatten_transitions,
    get_full_hierarchy,
    inherit_transitions,
    specialize_process,
)
from .graph import (
    REL_ABSTRACTS,
    REL_CAUSES,
    REL_FEEDBACK,
    REL_PART_OF,
    REL_SPECIALIZES,
    REL_STABILIZES,
    REL_TRANSITION,
    REL_TRIGGERS,
    ProcessGraph,
)
from .models import ProcessNode, ProcessState, ProcessType, Transition

__all__ = [
    # Models
    "ProcessType",
    "ProcessState",
    "Transition",
    "ProcessNode",
    # Graph
    "ProcessGraph",
    "REL_TRANSITION",
    "REL_CAUSES",
    "REL_TRIGGERS",
    "REL_PART_OF",
    "REL_SPECIALIZES",
    "REL_ABSTRACTS",
    "REL_FEEDBACK",
    "REL_STABILIZES",
    # Composition
    "compose_process",
    "abstract_over",
    "specialize_process",
    "inherit_transitions",
    "get_full_hierarchy",
    "flatten_transitions",
]
