"""
ExtractionPipeline — orchestrates all rule-based extractors over a list of
:class:`~extractors.Chunk` objects.

Usage
-----
::

    from extractors.pipeline import default_pipeline

    pipeline = default_pipeline()
    results = pipeline.run(chunks)          # list[ExtractionResult]

    # Or run a single extractor type:
    entity_results = pipeline.run(chunks, extraction_types=["entity"])

Each :class:`ExtractionResult` contains:

- ``chunk_id`` / ``document_id`` — provenance
- ``extractor_id`` — which extractor produced the result
- ``extraction_type`` — one of the 10 Phase-4 types
- ``items`` — typed extraction objects (see :mod:`extractors.models`)
- ``confidence`` — mean confidence of all items (or 1.0 if no items)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from .analogy import AnalogyExtractor
from .causal import CausalExtractor
from .claim import ClaimExtractor
from .entity import EntityExtractor
from .event import EventExtractor
from .feedback import FeedbackExtractor
from .hypothesis import HypothesisExtractor
from .models import (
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
from .process import ProcessExtractor
from .relation import RelationExtractor
from .uncertainty import UncertaintyExtractor

# ---------------------------------------------------------------------------
# Unified extraction result
# ---------------------------------------------------------------------------

ExtractionItem = (
    Entity
    | Relation
    | Claim
    | Hypothesis
    | Event
    | Process
    | AnalogicalStructure
    | CausalChain
    | FeedbackLoop
    | UncertaintyIndicator
)


@dataclass
class ExtractionResult:
    """The typed output of a single extractor pass over one chunk."""

    chunk_id: str
    document_id: str
    extractor_id: str
    extraction_type: str
    items: list[ExtractionItem] = field(default_factory=list)
    confidence: float = 1.0


# ---------------------------------------------------------------------------
# Per-extractor runner helpers
# ---------------------------------------------------------------------------


def _run_entity(chunk_id: str, doc_id: str, text: str,
                ex: EntityExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "entity", items, conf)


def _run_relation(chunk_id: str, doc_id: str, text: str,
                  ex: RelationExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "relation", items, conf)


def _run_claim(chunk_id: str, doc_id: str, text: str,
               ex: ClaimExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "claim", items, conf)


def _run_hypothesis(chunk_id: str, doc_id: str, text: str,
                    ex: HypothesisExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "hypothesis", items, conf)


def _run_event(chunk_id: str, doc_id: str, text: str,
               ex: EventExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "event", items, conf)


def _run_process(chunk_id: str, doc_id: str, text: str,
                 ex: ProcessExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "process", items, conf)


def _run_analogy(chunk_id: str, doc_id: str, text: str,
                 ex: AnalogyExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "analogy", items, conf)


def _run_causal(chunk_id: str, doc_id: str, text: str,
                ex: CausalExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "causal_chain", items, conf)


def _run_feedback(chunk_id: str, doc_id: str, text: str,
                  ex: FeedbackExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "feedback_loop", items, conf)


def _run_uncertainty(chunk_id: str, doc_id: str, text: str,
                     ex: UncertaintyExtractor) -> ExtractionResult:
    items = ex.extract(chunk_id, doc_id, text)
    conf = mean(i.confidence for i in items) if items else 1.0
    return ExtractionResult(chunk_id, doc_id, ex.extractor_id, "uncertainty", items, conf)


# ---------------------------------------------------------------------------
# Chunk type (imported at runtime to avoid circular imports)
# ---------------------------------------------------------------------------

# We import Chunk lazily so this module can be loaded before extractors.__init__
# is fully evaluated.
from .models import Entity  # noqa: F811  (re-import for type checking only)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ExtractionPipeline:
    """Run multiple extractors over a list of chunks.

    Parameters
    ----------
    extractors:
        Ordered list of extractors to apply.  If *None*, the default set
        (all 10 rule-based extractors) is used.
    """

    def __init__(
        self,
        extractors: list[Any] | None = None,
    ) -> None:
        if extractors is None:
            extractors = _default_extractors()
        self._extractors = extractors
        self._runner_map: dict[str, Any] = {
            "entity": (_run_entity, EntityExtractor),
            "relation": (_run_relation, RelationExtractor),
            "claim": (_run_claim, ClaimExtractor),
            "hypothesis": (_run_hypothesis, HypothesisExtractor),
            "event": (_run_event, EventExtractor),
            "process": (_run_process, ProcessExtractor),
            "analogy": (_run_analogy, AnalogyExtractor),
            "causal_chain": (_run_causal, CausalExtractor),
            "feedback_loop": (_run_feedback, FeedbackExtractor),
            "uncertainty": (_run_uncertainty, UncertaintyExtractor),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        chunks: list[Any],           # list[Chunk]
        extraction_types: list[str] | None = None,
    ) -> list[ExtractionResult]:
        """Run all (or selected) extractors over every chunk.

        Parameters
        ----------
        chunks:
            Iterable of :class:`~extractors.Chunk` objects.
        extraction_types:
            If provided, only extractors whose
            :meth:`~extraction_type` matches one of these strings are
            run.  Pass ``None`` to run all registered extractors.

        Returns
        -------
        list[ExtractionResult]
            One result per (chunk × extractor) pair that produced at
            least one item.
        """
        results: list[ExtractionResult] = []
        for chunk in chunks:
            for extractor in self._extractors:
                etype = extractor.extraction_type()
                if extraction_types is not None and etype not in extraction_types:
                    continue
                runner_fn, _cls = self._runner_map[etype]
                result = runner_fn(chunk.chunk_id, chunk.document_id, chunk.text, extractor)
                if result.items:
                    results.append(result)
        return results


# ---------------------------------------------------------------------------
# Default pipeline factory
# ---------------------------------------------------------------------------


def _default_extractors() -> list[Any]:
    return [
        EntityExtractor(),
        RelationExtractor(),
        ClaimExtractor(),
        HypothesisExtractor(),
        EventExtractor(),
        ProcessExtractor(),
        AnalogyExtractor(),
        CausalExtractor(),
        FeedbackExtractor(),
        UncertaintyExtractor(),
    ]


def default_pipeline() -> ExtractionPipeline:
    """Create and return an :class:`ExtractionPipeline` with all 10 extractors."""
    return ExtractionPipeline()
