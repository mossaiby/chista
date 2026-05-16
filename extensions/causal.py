"""
Causal inference extension.

Provides:
  CausalEdge            — directed causal link with strength and confidence
  CausalGraph           — collection of causal edges forming a DAG
  CausalPath            — sequence of edges from cause to effect
  CausalInferenceResult — output of a single causal query
  CausalInferenceError  — domain error
  CausalInferenceEngine — Protocol (structural subtype)
  CorrelationCausalEngine — concrete Pearson-correlation stub
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class CausalEdge:
    """A directed causal link from *cause* to *effect*."""

    cause: str
    effect: str
    strength: float  # signed effect size, e.g. in [-1, 1]
    confidence: float  # [0, 1]
    mechanism: str = ""  # free-text description of the mechanism
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalGraph:
    """A directed (possibly cyclic for feedback) causal graph."""

    nodes: list[str]
    edges: list[CausalEdge]
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_parents(self, node: str) -> list[CausalEdge]:
        """Return all edges whose effect is *node*."""
        return [e for e in self.edges if e.effect == node]

    def get_children(self, node: str) -> list[CausalEdge]:
        """Return all edges whose cause is *node*."""
        return [e for e in self.edges if e.cause == node]


@dataclass
class CausalPath:
    """An ordered sequence of causal edges from a root cause to a final effect."""

    edges: list[CausalEdge]
    total_strength: float  # product of individual strengths
    total_confidence: float  # product of individual confidences


@dataclass
class CausalInferenceResult:
    """Result of asking whether/how *cause* causally influences *effect*."""

    cause: str
    effect: str
    direct_effect: float   # strength of the direct edge (0.0 if none)
    indirect_effect: float  # sum of strengths via intermediate paths
    total_effect: float    # direct + indirect
    confidence: float      # [0, 1]
    paths: list[CausalPath] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class CausalInferenceError(Exception):
    """Raised when causal inference fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class CausalInferenceEngine(Protocol):
    """Discovers and queries causal relationships among variables."""

    def infer(
        self,
        cause: str,
        effect: str,
        graph: CausalGraph,
    ) -> CausalInferenceResult:
        """
        Estimate the causal effect of *cause* on *effect* given *graph*.

        Args:
            cause: Name of the cause variable.
            effect: Name of the effect variable.
            graph: The causal graph to reason over.

        Returns:
            CausalInferenceResult summarising direct, indirect, and total effects.

        Raises:
            CausalInferenceError: If cause or effect are not in the graph.
        """
        ...

    def discover(
        self,
        observations: dict[str, list[float]],
    ) -> CausalGraph:
        """
        Discover a causal graph from observational data.

        Args:
            observations: Mapping variable_name -> list of scalar observations
                          (all lists must have the same length).

        Returns:
            A CausalGraph inferred from the data.

        Raises:
            CausalInferenceError: If observations are invalid or insufficient.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------


def _pearson(a: list[float], b: list[float]) -> float:
    """Return Pearson correlation coefficient; returns 0.0 for degenerate input."""
    n = len(a)
    if n < 2:
        return 0.0
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    std_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    std_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
    denom = std_a * std_b
    return cov / denom if denom > 0 else 0.0


class CorrelationCausalEngine:
    """
    Stub causal inference engine based on Pearson correlation.

    ``discover`` treats strong correlations (|r| > threshold) as causal
    edges.  This is a naive baseline — real implementations would use
    PC-algorithm, GES, or LiNGAM.
    """

    metric = "causal_inference"

    def __init__(self, correlation_threshold: float = 0.5) -> None:
        if not 0.0 <= correlation_threshold <= 1.0:
            raise CausalInferenceError(
                f"correlation_threshold must be in [0, 1], "
                f"got {correlation_threshold}"
            )
        self._threshold = correlation_threshold

    # ------------------------------------------------------------------
    # CausalInferenceEngine implementation
    # ------------------------------------------------------------------

    def infer(
        self,
        cause: str,
        effect: str,
        graph: CausalGraph,
    ) -> CausalInferenceResult:
        if cause not in graph.nodes:
            raise CausalInferenceError(f"Cause node '{cause}' not in graph.")
        if effect not in graph.nodes:
            raise CausalInferenceError(f"Effect node '{effect}' not in graph.")

        # Find direct edge
        direct_edges = [
            e for e in graph.edges if e.cause == cause and e.effect == effect
        ]
        direct_strength = direct_edges[0].strength if direct_edges else 0.0
        direct_conf = direct_edges[0].confidence if direct_edges else 0.0

        # Find single-hop indirect paths (cause → X → effect)
        paths: list[CausalPath] = []
        for mid_edge in graph.get_children(cause):
            mid_node = mid_edge.effect
            if mid_node == effect:
                continue
            for final_edge in graph.get_children(mid_node):
                if final_edge.effect == effect:
                    path_strength = mid_edge.strength * final_edge.strength
                    path_conf = mid_edge.confidence * final_edge.confidence
                    paths.append(
                        CausalPath(
                            edges=[mid_edge, final_edge],
                            total_strength=path_strength,
                            total_confidence=path_conf,
                        )
                    )

        indirect_strength = sum(p.total_strength for p in paths)
        total_strength = direct_strength + indirect_strength

        all_confs = ([direct_conf] if direct_edges else []) + [
            p.total_confidence for p in paths
        ]
        overall_conf = (
            sum(all_confs) / len(all_confs) if all_confs else 0.0
        )

        return CausalInferenceResult(
            cause=cause,
            effect=effect,
            direct_effect=direct_strength,
            indirect_effect=indirect_strength,
            total_effect=total_strength,
            confidence=overall_conf,
            paths=paths,
        )

    def discover(
        self,
        observations: dict[str, list[float]],
    ) -> CausalGraph:
        """
        Build a causal graph by treating strong Pearson correlations as edges.

        All variable pairs with |r| >= threshold produce a directed edge
        (lower-index → higher-index variable in sorted name order) with
        strength = r and confidence = |r|.
        """
        if not observations:
            return CausalGraph(nodes=[], edges=[])
        lengths = {len(v) for v in observations.values()}
        if len(lengths) > 1:
            raise CausalInferenceError(
                "All observation sequences must have the same length."
            )
        n = next(iter(lengths))
        if n < 2:
            raise CausalInferenceError(
                "Need at least 2 observations to discover causal structure."
            )

        variables = sorted(observations.keys())
        edges: list[CausalEdge] = []
        for i, var_a in enumerate(variables):
            for var_b in variables[i + 1 :]:
                r = _pearson(observations[var_a], observations[var_b])
                if abs(r) >= self._threshold:
                    # Arbitrarily direct the edge cause → effect
                    cause, effect = (
                        (var_a, var_b) if r >= 0 else (var_b, var_a)
                    )
                    edges.append(
                        CausalEdge(
                            cause=cause,
                            effect=effect,
                            strength=r,
                            confidence=abs(r),
                            mechanism="correlation-based discovery",
                        )
                    )
        return CausalGraph(nodes=variables, edges=edges)
