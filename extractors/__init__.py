"""
Extractors package — Phase 4: Probabilistic Semantic Extraction.

Public surface
--------------
Core types (Phase 1 carry-overs):
    Chunk            — semantic chunk with provenance
    ExtractionError  — raised on extraction failures
    Extractor        — Protocol for extractor implementations

Extraction models (Phase 4):
    Entity, Relation, Claim, Hypothesis, Event, Process,
    AnalogicalStructure, CausalChain, FeedbackLoop, UncertaintyIndicator

Pipeline:
    ExtractionResult  — typed output of one extractor pass
    ExtractionPipeline — orchestrates all extractors over a chunk list
    default_pipeline() — factory for the full 10-extractor pipeline

Individual extractors:
    EntityExtractor, RelationExtractor, ClaimExtractor,
    HypothesisExtractor, EventExtractor, ProcessExtractor,
    AnalogyExtractor, CausalExtractor, FeedbackExtractor,
    UncertaintyExtractor

Confidence utilities:
    score_text, hedge_words_in, certainty_words_in,
    confidence_modifier_for_hedges
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Core types (unchanged from Phase 1)
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A semantic chunk produced during document processing.

    Matches the canonical chunk schema from Phase 3.
    """

    chunk_id: str
    document_id: str
    section_path: list[str]
    text: str
    semantic_tags: list[str] = field(default_factory=list)


class ExtractionError(Exception):
    """Raised when extraction fails."""


@runtime_checkable
class Extractor(Protocol):
    """Protocol for all knowledge-extraction implementations."""

    extractor_id: str

    def extract(self, chunk: "Chunk") -> "ExtractionResult":  # type: ignore[name-defined]
        """Extract structured knowledge from *chunk*."""
        ...

    def extraction_type(self) -> str:
        """Return the category of knowledge this extractor produces."""
        ...


# ---------------------------------------------------------------------------
# Phase 4 extraction models
# ---------------------------------------------------------------------------

from .models import (  # noqa: E402
    AnalogicalStructure,
    CausalChain,
    Claim,
    Entity,
    Event,
    FeedbackLoop,
    Hypothesis,
    Process,
    Relation,
    UncertaintyIndicator,
)

# ---------------------------------------------------------------------------
# Pipeline + result type
# ---------------------------------------------------------------------------

from .pipeline import (  # noqa: E402
    ExtractionPipeline,
    ExtractionResult,
    default_pipeline,
)

# ---------------------------------------------------------------------------
# Individual extractors
# ---------------------------------------------------------------------------

from .analogy import AnalogyExtractor  # noqa: E402
from .causal import CausalExtractor  # noqa: E402
from .claim import ClaimExtractor  # noqa: E402
from .entity import EntityExtractor  # noqa: E402
from .event import EventExtractor  # noqa: E402
from .feedback import FeedbackExtractor  # noqa: E402
from .hypothesis import HypothesisExtractor  # noqa: E402
from .process import ProcessExtractor  # noqa: E402
from .relation import RelationExtractor  # noqa: E402
from .uncertainty import UncertaintyExtractor  # noqa: E402

# ---------------------------------------------------------------------------
# Confidence utilities
# ---------------------------------------------------------------------------

from .confidence import (  # noqa: E402
    certainty_words_in,
    confidence_modifier_for_hedges,
    hedge_words_in,
    score_text,
)

__all__ = [
    # Core
    "Chunk",
    "ExtractionError",
    "Extractor",
    # Models
    "Entity",
    "Relation",
    "Claim",
    "Hypothesis",
    "Event",
    "Process",
    "AnalogicalStructure",
    "CausalChain",
    "FeedbackLoop",
    "UncertaintyIndicator",
    # Pipeline
    "ExtractionResult",
    "ExtractionPipeline",
    "default_pipeline",
    # Individual extractors
    "EntityExtractor",
    "RelationExtractor",
    "ClaimExtractor",
    "HypothesisExtractor",
    "EventExtractor",
    "ProcessExtractor",
    "AnalogyExtractor",
    "CausalExtractor",
    "FeedbackExtractor",
    "UncertaintyExtractor",
    # Confidence
    "score_text",
    "hedge_words_in",
    "certainty_words_in",
    "confidence_modifier_for_hedges",
]


__all__ = ["Chunk", "ExtractionResult", "Extractor", "ExtractionError"]
