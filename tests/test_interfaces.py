"""
Smoke tests — verify that every module is importable and its public
interface symbols are present.
"""

from __future__ import annotations

import importlib


PUBLIC_SYMBOLS = {
    "ingestion": ["Document", "DocumentIngester", "IngestionError"],
    "extractors": ["Chunk", "ExtractionResult", "Extractor", "ExtractionError"],
    "graphs": ["Node", "Edge", "GraphStore", "GraphError"],
    "patterns": ["Motif", "PatternMatch", "PatternEngine", "PatternError"],
    "reasoning": ["Evidence", "Hypothesis", "ReasoningEngine", "ReasoningError"],
    "retrieval": ["Query", "RetrievalResult", "RetrievalEngine", "RetrievalError"],
    "embeddings": ["EmbeddingRecord", "EmbeddingModel", "VectorIndex", "EmbeddingError"],
    "api": ["app"],
    "evaluation": [
        "EvaluationMetric",
        "EvaluationResult",
        "Evaluator",
        "EvaluationError",
    ],
}


def test_modules_importable() -> None:
    for module_name in PUBLIC_SYMBOLS:
        mod = importlib.import_module(module_name)
        assert mod is not None, f"Could not import '{module_name}'"


def test_public_symbols_present() -> None:
    for module_name, symbols in PUBLIC_SYMBOLS.items():
        mod = importlib.import_module(module_name)
        for sym in symbols:
            assert hasattr(mod, sym), (
                f"'{module_name}' is missing public symbol '{sym}'"
            )
