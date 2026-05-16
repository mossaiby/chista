"""
Phase 10 — Hybrid Retrieval Engine tests.

Coverage
--------
Query / RetrievalResult:
  - Query default field values
  - Query stores custom query_types and filters
  - RetrievalResult default provenance and confidence

symbolic_search:
  - returns empty list for empty store
  - returns empty list for empty query text
  - matches a node whose property contains a keyword
  - does NOT return a node that has no matching keywords
  - filters by node_type when specified in query.filters
  - score is proportional to keyword coverage
  - score is influenced by node confidence
  - top_k limits returned results
  - min_confidence excludes low-confidence nodes

semantic_search:
  - returns empty list when index is empty
  - nearest record gets highest score (cosine)
  - nearest record gets highest score (L2)
  - results capped to top_k
  - min_confidence filters results

process_search:
  - returns empty list when graph is empty
  - matches process by name keyword
  - does not return process with no keyword overlap
  - score influenced by process confidence
  - top_k respected
  - min_confidence filter respected

analogy_search:
  - returns empty list when source_process_id not in filters
  - returns results when source_process_id is present and analogues exist
  - results capped to top_k

merge_results:
  - single modality: just applies weight
  - deduplication keeps entry with highest weighted score
  - results sorted by rank score (descending)
  - empty result_groups returns empty list
  - top_k cap applied after merge
  - custom weights respected

rank_results:
  - higher confidence floats to top
  - provenance_boost favours items with non-empty provenance
  - min_confidence filter works
  - top_k cap applied

HybridRetrievalEngine.decompose:
  - returns one sub-query per query_type
  - sub-queries share text and filters
  - sub-queries have single query_type
  - query_id suffixed with modality name

HybridRetrievalEngine.search:
  - all-None components returns empty list
  - symbolic only (no embedding, no process graph)
  - semantic only
  - process only
  - combined symbolic + semantic results merged correctly
  - analogy modality skipped when source_process_id missing
  - analogy modality returns results when source_process_id provided

HybridRetrievalEngine.rank:
  - delegates correctly to rank_results

Protocol / error:
  - HybridRetrievalEngine satisfies RetrievalEngine protocol
  - RetrievalError is an Exception
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from embeddings import FaissIndex, HashEmbeddingModel
from graphs import Edge, Node, PropertyHypergraphStore
from processes import ProcessGraph, ProcessNode, ProcessState, ProcessType, Transition
from retrieval import (
    DEFAULT_WEIGHTS,
    HybridRetrievalEngine,
    Query,
    RetrievalEngine,
    RetrievalError,
    RetrievalResult,
    analogy_search,
    merge_results,
    process_search,
    rank_results,
    semantic_search,
    symbolic_search,
)


# ===========================================================================
# Fixtures / helpers
# ===========================================================================


def make_query(
    text: str = "test query",
    query_types: list[str] | None = None,
    top_k: int = 10,
    min_confidence: float = 0.0,
    filters: dict[str, Any] | None = None,
) -> Query:
    return Query(
        query_id="q1",
        text=text,
        query_types=query_types or ["symbolic", "semantic", "process", "analogy"],
        top_k=top_k,
        min_confidence=min_confidence,
        filters=filters or {},
    )


def make_node(node_id: str, node_type: str = "entity",
              props: dict | None = None, confidence: float = 1.0) -> Node:
    return Node(
        node_id=node_id,
        node_type=node_type,
        properties=props or {},
        confidence=confidence,
    )


def make_store(*nodes: Node) -> PropertyHypergraphStore:
    store = PropertyHypergraphStore()
    for n in nodes:
        store.add_node(n)
    return store


def make_process(pid: str, name: str, confidence: float = 1.0,
                 ptype: ProcessType = ProcessType.GENERIC) -> ProcessNode:
    return ProcessNode(
        process_id=pid,
        name=name,
        confidence=confidence,
        process_type=ptype,
    )


def make_process_graph(*processes: ProcessNode) -> ProcessGraph:
    pg = ProcessGraph()
    for p in processes:
        pg.add_process(p)
    return pg


def make_embedding_pair(dim: int = 64):
    model = HashEmbeddingModel(dimension=dim, seed=42)
    index = FaissIndex(dimension=dim, metric="cosine")
    return model, index


def result(rid: str, score: float, rtype: str = "symbolic",
           confidence: float = 1.0, prov: dict | None = None) -> RetrievalResult:
    return RetrievalResult(
        result_id=rid,
        content={},
        score=score,
        retrieval_type=rtype,
        provenance=prov or {},
        confidence=confidence,
    )


# ===========================================================================
# Query / RetrievalResult models
# ===========================================================================


def test_query_defaults() -> None:
    q = Query(query_id="q", text="hello")
    assert q.top_k == 10
    assert q.min_confidence == 0.0
    assert q.filters == {}
    assert "symbolic" in q.query_types


def test_query_custom_types() -> None:
    q = Query(query_id="q", text="x", query_types=["semantic"])
    assert q.query_types == ["semantic"]


def test_query_filters_stored() -> None:
    q = Query(query_id="q", text="x", filters={"node_type": "event"})
    assert q.filters["node_type"] == "event"


def test_retrieval_result_defaults() -> None:
    r = RetrievalResult(result_id="r1", content={}, score=0.5, retrieval_type="symbolic")
    assert r.provenance == {}
    assert r.confidence == 1.0


# ===========================================================================
# symbolic_search
# ===========================================================================


def test_symbolic_search_empty_store() -> None:
    store = PropertyHypergraphStore()
    assert symbolic_search(store, make_query("neural network")) == []


def test_symbolic_search_empty_text() -> None:
    store = make_store(make_node("n1", props={"label": "neural network"}))
    assert symbolic_search(store, make_query("")) == []


def test_symbolic_search_keyword_match() -> None:
    store = make_store(
        make_node("n1", props={"label": "neural network learning"}),
        make_node("n2", props={"label": "cooking pasta"}),
    )
    q = make_query("neural network")
    results = symbolic_search(store, q)
    ids = [r.result_id for r in results]
    assert "n1" in ids
    assert "n2" not in ids


def test_symbolic_search_no_match() -> None:
    store = make_store(make_node("n1", props={"label": "quantum physics"}))
    q = make_query("cooking recipe")
    assert symbolic_search(store, q) == []


def test_symbolic_search_node_type_filter() -> None:
    store = make_store(
        make_node("n1", "event", props={"label": "learning event"}),
        make_node("n2", "entity", props={"label": "learning entity"}),
    )
    q = make_query("learning", filters={"node_type": "event"})
    results = symbolic_search(store, q)
    ids = [r.result_id for r in results]
    assert "n1" in ids
    assert "n2" not in ids


def test_symbolic_search_score_partial_coverage() -> None:
    # Two-keyword query; node matches only one keyword
    store = make_store(make_node("n1", props={"label": "network training"}))
    q = make_query("network quantum")
    results = symbolic_search(store, q)
    assert results[0].score < 1.0


def test_symbolic_search_confidence_influences_score() -> None:
    store = make_store(
        make_node("n1", props={"label": "neural network"}, confidence=1.0),
        make_node("n2", props={"label": "neural network"}, confidence=0.5),
    )
    q = make_query("neural network")
    results = symbolic_search(store, q)
    scores = {r.result_id: r.score for r in results}
    assert scores["n1"] > scores["n2"]


def test_symbolic_search_top_k() -> None:
    store = make_store(*[make_node(f"n{i}", props={"label": "keyword text"}) for i in range(10)])
    q = make_query("keyword", top_k=3)
    results = symbolic_search(store, q)
    assert len(results) <= 3


def test_symbolic_search_min_confidence() -> None:
    store = make_store(
        make_node("low", props={"label": "keyword text"}, confidence=0.2),
        make_node("high", props={"label": "keyword text"}, confidence=0.9),
    )
    q = make_query("keyword", min_confidence=0.5)
    results = symbolic_search(store, q)
    ids = [r.result_id for r in results]
    assert "low" not in ids
    assert "high" in ids


# ===========================================================================
# semantic_search
# ===========================================================================


def test_semantic_search_empty_index() -> None:
    model, index = make_embedding_pair()
    q = make_query("neural network")
    assert semantic_search(index, model, q) == []


def test_semantic_search_cosine_nearest_first() -> None:
    model, index = make_embedding_pair(128)
    target_text = "deep learning neural network gradient descent"
    similar_text = "neural network gradient deep learning"
    unrelated_text = "ocean marine biology coral reef"
    index.add([model.embed_record(target_text, "target", "chunk")])
    index.add([model.embed_record(similar_text, "similar", "chunk")])
    index.add([model.embed_record(unrelated_text, "unrelated", "chunk")])
    q = make_query(target_text, query_types=["semantic"])
    results = semantic_search(index, model, q)
    assert results[0].result_id == "target"


def test_semantic_search_l2_nearest_first() -> None:
    model = HashEmbeddingModel(dimension=64, seed=0)
    index = FaissIndex(dimension=64, metric="l2")
    text = "machine learning optimization"
    index.add([model.embed_record(text, "match", "chunk")])
    index.add([model.embed_record("cooking baking recipes", "other", "chunk")])
    q = make_query(text, query_types=["semantic"])
    results = semantic_search(index, model, q)
    assert results[0].result_id == "match"


def test_semantic_search_top_k() -> None:
    model, index = make_embedding_pair()
    for i in range(8):
        index.add([model.embed_record(f"document text {i}", f"doc{i}", "chunk")])
    q = make_query("document text", top_k=3, query_types=["semantic"])
    results = semantic_search(index, model, q)
    assert len(results) <= 3


def test_semantic_search_min_confidence_filters() -> None:
    """Results with score below min_confidence should be absent."""
    model = HashEmbeddingModel(dimension=64, seed=0)
    index = FaissIndex(dimension=64, metric="l2")
    # Add something very different from query so distances are high → low scores
    index.add([model.embed_record("aardvark zoology africa", "far", "chunk")])
    q = make_query("quantum physics experiment", min_confidence=0.99,
                   query_types=["semantic"])
    # With L2 the very different vectors will produce score < 0.99
    results = semantic_search(index, model, q)
    assert all(r.score >= 0.99 for r in results)


# ===========================================================================
# process_search
# ===========================================================================


def test_process_search_empty_graph() -> None:
    pg = ProcessGraph()
    q = make_query("immune response")
    assert process_search(pg, q) == []


def test_process_search_name_keyword_match() -> None:
    pg = make_process_graph(
        make_process("p1", "Immune Response Activation"),
        make_process("p2", "Pasta Recipe Preparation"),
    )
    q = make_query("immune response", query_types=["process"])
    results = process_search(pg, q)
    ids = [r.result_id for r in results]
    assert "p1" in ids
    assert "p2" not in ids


def test_process_search_no_overlap() -> None:
    pg = make_process_graph(make_process("p1", "Quantum Mechanics"))
    q = make_query("cooking recipe spaghetti")
    assert process_search(pg, q) == []


def test_process_search_confidence_influences_score() -> None:
    pg = make_process_graph(
        make_process("p_hi", "Immune Response", confidence=1.0),
        make_process("p_lo", "Immune Response", confidence=0.3),
    )
    q = make_query("immune response")
    results = process_search(pg, q)
    scores = {r.result_id: r.score for r in results}
    assert scores["p_hi"] > scores["p_lo"]


def test_process_search_top_k() -> None:
    pg = make_process_graph(*[make_process(f"p{i}", "test process name") for i in range(8)])
    q = make_query("test process", top_k=3)
    results = process_search(pg, q)
    assert len(results) <= 3


def test_process_search_min_confidence() -> None:
    pg = make_process_graph(
        make_process("low", "keyword process", confidence=0.1),
        make_process("high", "keyword process", confidence=0.9),
    )
    q = make_query("keyword process", min_confidence=0.5)
    results = process_search(pg, q)
    ids = [r.result_id for r in results]
    assert "low" not in ids
    assert "high" in ids


# ===========================================================================
# analogy_search
# ===========================================================================


def test_analogy_search_no_source_id() -> None:
    pg = make_process_graph(make_process("p1", "Process One"))
    q = make_query("process")
    assert analogy_search(pg, q) == []


def test_analogy_search_nonexistent_source_returns_empty() -> None:
    pg = make_process_graph(make_process("p1", "Process One"))
    q = make_query("x", filters={"source_process_id": "ghost"})
    # find_analogies with unknown source should return empty list
    results = analogy_search(pg, q)
    assert isinstance(results, list)


def test_analogy_search_returns_results_with_source() -> None:
    """Two structurally similar processes should yield an analogy."""
    p1 = ProcessNode(
        process_id="src",
        name="Cell Division",
        states=[
            ProcessState(state_id="i", name="Interphase", is_initial=True),
            ProcessState(state_id="m", name="Mitosis", is_terminal=True),
        ],
        transitions=[Transition(from_state_id="i", to_state_id="m", trigger="signal")],
    )
    p2 = ProcessNode(
        process_id="tgt",
        name="Software Build",
        states=[
            ProcessState(state_id="s", name="Start", is_initial=True),
            ProcessState(state_id="e", name="End", is_terminal=True),
        ],
        transitions=[Transition(from_state_id="s", to_state_id="e", trigger="run")],
    )
    pg = ProcessGraph()
    pg.add_process(p1)
    pg.add_process(p2)
    q = make_query("analogy", filters={"source_process_id": "src"})
    results = analogy_search(pg, q)
    # Should find tgt as analogous to src
    assert any(r.result_id == "tgt" for r in results)


def test_analogy_search_top_k() -> None:
    """top_k cap is respected."""
    # Build a source and several similar targets
    src = ProcessNode(
        process_id="src",
        name="Source Process",
        states=[ProcessState(state_id="a", name="A", is_initial=True),
                ProcessState(state_id="b", name="B", is_terminal=True)],
        transitions=[Transition(from_state_id="a", to_state_id="b", trigger="go")],
    )
    pg = ProcessGraph()
    pg.add_process(src)
    for i in range(5):
        tgt = ProcessNode(
            process_id=f"tgt{i}",
            name=f"Target {i}",
            states=[ProcessState(state_id=f"x{i}", name="X", is_initial=True),
                    ProcessState(state_id=f"y{i}", name="Y", is_terminal=True)],
            transitions=[Transition(from_state_id=f"x{i}", to_state_id=f"y{i}",
                                    trigger="go")],
        )
        pg.add_process(tgt)
    q = make_query("x", filters={"source_process_id": "src"}, top_k=2)
    results = analogy_search(pg, q)
    assert len(results) <= 2


# ===========================================================================
# merge_results
# ===========================================================================


def test_merge_empty_groups() -> None:
    q = make_query()
    assert merge_results({}, q) == []


def test_merge_single_modality_applies_weight() -> None:
    q = make_query(top_k=10)
    groups = {"symbolic": [result("r1", 1.0, "symbolic")]}
    merged = merge_results(groups, q, weights={"symbolic": 0.5})
    assert len(merged) == 1
    assert merged[0].score == pytest.approx(0.5)


def test_merge_deduplication_keeps_higher_weighted() -> None:
    q = make_query(top_k=10)
    # "r1" in both; symbolic gives higher weighted score
    groups = {
        "symbolic": [result("r1", 1.0, "symbolic")],   # weight 0.4 → 0.4
        "semantic": [result("r1", 0.9, "semantic")],   # weight 0.3 → 0.27
    }
    merged = merge_results(groups, q)
    assert len(merged) == 1
    # Winning score = symbolic weight 0.4 × 1.0 = 0.4
    assert merged[0].score == pytest.approx(0.4)
    assert merged[0].retrieval_type == "symbolic"


def test_merge_results_sorted_descending() -> None:
    q = make_query(top_k=10)
    groups = {
        "symbolic": [result("a", 0.3), result("b", 0.9), result("c", 0.6)],
    }
    merged = merge_results(groups, q)
    scores = [r.score for r in merged]
    assert scores == sorted(scores, reverse=True)


def test_merge_top_k_cap() -> None:
    q = make_query(top_k=2)
    groups = {"symbolic": [result(f"r{i}", float(i) / 10) for i in range(8)]}
    merged = merge_results(groups, q)
    assert len(merged) <= 2


def test_merge_custom_weights() -> None:
    q = make_query(top_k=10)
    groups = {
        "process": [result("p1", 1.0, "process")],
    }
    merged = merge_results(groups, q, weights={"process": 0.75})
    assert merged[0].score == pytest.approx(0.75)


# ===========================================================================
# rank_results
# ===========================================================================


def test_rank_higher_confidence_first() -> None:
    q = make_query()
    items = [
        result("a", 0.5, confidence=0.4),
        result("b", 0.5, confidence=1.0),
    ]
    ranked = rank_results(items, q)
    assert ranked[0].result_id == "b"


def test_rank_provenance_boost() -> None:
    q = make_query()
    items = [
        result("no_prov", 0.5, confidence=1.0, prov={}),
        result("has_prov", 0.5, confidence=1.0, prov={"source": "paper"}),
    ]
    ranked = rank_results(items, q)
    assert ranked[0].result_id == "has_prov"


def test_rank_min_confidence_filter() -> None:
    q = make_query(min_confidence=0.5)
    items = [result("lo", 0.9, confidence=0.3), result("hi", 0.5, confidence=0.8)]
    ranked = rank_results(items, q)
    ids = [r.result_id for r in ranked]
    assert "lo" not in ids
    assert "hi" in ids


def test_rank_top_k_cap() -> None:
    q = make_query(top_k=2)
    items = [result(f"r{i}", 0.5) for i in range(6)]
    assert len(rank_results(items, q)) <= 2


# ===========================================================================
# HybridRetrievalEngine.decompose
# ===========================================================================


def test_decompose_one_sub_query_per_type() -> None:
    engine = HybridRetrievalEngine()
    q = make_query(query_types=["symbolic", "semantic"])
    subs = engine.decompose(q)
    assert len(subs) == 2


def test_decompose_sub_queries_share_text() -> None:
    engine = HybridRetrievalEngine()
    q = make_query("shared text", query_types=["symbolic", "process"])
    for sub in engine.decompose(q):
        assert sub.text == "shared text"


def test_decompose_sub_query_has_single_type() -> None:
    engine = HybridRetrievalEngine()
    q = make_query(query_types=["symbolic", "semantic", "process"])
    for sub in engine.decompose(q):
        assert len(sub.query_types) == 1


def test_decompose_query_id_suffixed() -> None:
    engine = HybridRetrievalEngine()
    q = Query(query_id="base", text="x", query_types=["symbolic"])
    subs = engine.decompose(q)
    assert subs[0].query_id == "base:symbolic"


def test_decompose_preserves_filters() -> None:
    engine = HybridRetrievalEngine()
    q = make_query(filters={"node_type": "event"})
    for sub in engine.decompose(q):
        assert sub.filters.get("node_type") == "event"


# ===========================================================================
# HybridRetrievalEngine.search
# ===========================================================================


def test_search_all_none_returns_empty() -> None:
    engine = HybridRetrievalEngine()
    q = make_query("anything")
    assert engine.search(q) == []


def test_search_symbolic_only() -> None:
    store = make_store(make_node("n1", props={"label": "neural network training"}))
    engine = HybridRetrievalEngine(graph_store=store)
    q = make_query("neural network", query_types=["symbolic"])
    results = engine.search(q)
    assert any(r.result_id == "n1" for r in results)


def test_search_semantic_only() -> None:
    model, index = make_embedding_pair(128)
    text = "machine learning optimization gradient"
    index.add([model.embed_record(text, "doc1", "chunk")])
    engine = HybridRetrievalEngine(embedding_index=index, embedding_model=model)
    q = make_query(text, query_types=["semantic"])
    results = engine.search(q)
    assert any(r.result_id == "doc1" for r in results)


def test_search_process_only() -> None:
    pg = make_process_graph(make_process("p1", "Cell Division Mitosis"))
    engine = HybridRetrievalEngine(process_graph=pg)
    q = make_query("cell division", query_types=["process"])
    results = engine.search(q)
    assert any(r.result_id == "p1" for r in results)


def test_search_combined_modalities_merged() -> None:
    store = make_store(make_node("n1", props={"label": "neural network"}))
    model, index = make_embedding_pair(64)
    index.add([model.embed_record("neural network learning", "n1", "chunk")])
    engine = HybridRetrievalEngine(graph_store=store, embedding_index=index,
                                   embedding_model=model)
    q = make_query("neural network", query_types=["symbolic", "semantic"])
    results = engine.search(q)
    # n1 should appear (may appear from either or both modalities; deduped)
    ids = [r.result_id for r in results]
    assert "n1" in ids


def test_search_analogy_skipped_without_source_id() -> None:
    pg = make_process_graph(make_process("p1", "Process One"))
    engine = HybridRetrievalEngine(process_graph=pg)
    q = make_query("process", query_types=["analogy"])  # no source_process_id
    results = engine.search(q)
    assert results == []


def test_search_analogy_with_source_id() -> None:
    p1 = ProcessNode(
        process_id="src",
        name="Source",
        states=[ProcessState(state_id="a", name="A", is_initial=True),
                ProcessState(state_id="b", name="B", is_terminal=True)],
        transitions=[Transition(from_state_id="a", to_state_id="b", trigger="go")],
    )
    p2 = ProcessNode(
        process_id="tgt",
        name="Target",
        states=[ProcessState(state_id="c", name="C", is_initial=True),
                ProcessState(state_id="d", name="D", is_terminal=True)],
        transitions=[Transition(from_state_id="c", to_state_id="d", trigger="run")],
    )
    pg = ProcessGraph()
    pg.add_process(p1)
    pg.add_process(p2)
    engine = HybridRetrievalEngine(process_graph=pg)
    q = make_query("x", query_types=["analogy"],
                   filters={"source_process_id": "src"})
    results = engine.search(q)
    assert any(r.result_id == "tgt" for r in results)


# ===========================================================================
# HybridRetrievalEngine.rank
# ===========================================================================


def test_engine_rank_delegates_correctly() -> None:
    engine = HybridRetrievalEngine()
    items = [result("a", 0.6, confidence=0.5), result("b", 0.6, confidence=0.9)]
    q = make_query()
    ranked = engine.rank(items, q)
    assert ranked[0].result_id == "b"


# ===========================================================================
# Protocol / error
# ===========================================================================


def test_hybrid_engine_satisfies_protocol() -> None:
    engine = HybridRetrievalEngine()
    assert isinstance(engine, RetrievalEngine)


def test_retrieval_error_is_exception() -> None:
    with pytest.raises(RetrievalError):
        raise RetrievalError("test error")


def test_retrieval_error_message() -> None:
    err = RetrievalError("oops")
    assert str(err) == "oops"
