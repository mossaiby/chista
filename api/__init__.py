"""
API package — Phase 12: LLM Synthesis + FastAPI service.

Synthesis public surface
------------------------
Data models (input):
    FactItem              — one retrieved factual claim with confidence
    AnalogyItem           — one structural analogy (explicitly NOT a fact)
    EvidenceCitation      — a cited evidence item (for/against)
    HypothesisItem        — a hypothesis with status and confidence
    SynthesisRequest      — full bundle passed to the synthesizer

Data models (output):
    SynthesisResponse     — generated text response with structured sections

Synthesizer:
    EvidenceGroundedSynthesizer  — stateless synthesizer
    confidence_label      — float → "certain|probable|uncertain|speculative"
    confidence_qualifier  — float → calibrated sentence opener
    SynthesisError        — raised on synthesis failures
    SynthesisEngine       — structural protocol for synthesizer implementations

Response builder (high-level):
    build_request            — convert upstream phase outputs → SynthesisRequest
    facts_from_retrieval     — RetrievalResult list → list[FactItem]
    citations_from_evidence  — Evidence list → list[EvidenceCitation]
    items_from_hypotheses    — Hypothesis list → list[HypothesisItem]
    analogies_from_explanation — AnalogicalExplanation → list[AnalogyItem]

FastAPI application:
    app                   — FastAPI instance
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from fastapi import FastAPI

from .response_builder import (
    analogies_from_explanation,
    build_request,
    citations_from_evidence,
    facts_from_retrieval,
    items_from_hypotheses,
)
from .synthesis_models import (
    AnalogyItem,
    EvidenceCitation,
    FactItem,
    HypothesisItem,
    SynthesisRequest,
    SynthesisResponse,
)
from .synthesizer import (
    EvidenceGroundedSynthesizer,
    SynthesisError,
    confidence_label,
    confidence_qualifier,
)

app = FastAPI(
    title="Chista",
    description="Probabilistic Structural Memory Architecture",
    version="0.1.0",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok", "version": "0.1.0"}


@runtime_checkable
class SynthesisEngine(Protocol):
    """Protocol for evidence-grounded synthesis implementations."""

    def synthesize(self, request: SynthesisRequest) -> SynthesisResponse:
        """Generate a response from *request*."""
        ...


__all__ = [
    # models — input
    "FactItem",
    "AnalogyItem",
    "EvidenceCitation",
    "HypothesisItem",
    "SynthesisRequest",
    # models — output
    "SynthesisResponse",
    # synthesizer
    "EvidenceGroundedSynthesizer",
    "confidence_label",
    "confidence_qualifier",
    "SynthesisError",
    "SynthesisEngine",
    # builder
    "build_request",
    "facts_from_retrieval",
    "citations_from_evidence",
    "items_from_hypotheses",
    "analogies_from_explanation",
    # FastAPI
    "app",
]
