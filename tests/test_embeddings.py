"""
Phase 9 — Embedding Layer tests.

Coverage
--------
EmbeddingRecord:
  - default metadata
  - source_type stored correctly
  - vector shape and dtype

HashEmbeddingModel:
  - embed returns correct shape and dtype
  - embed empty string returns zero vector
  - embed is deterministic (same text → same vector)
  - L2 norm ≈ 1.0 for non-empty text
  - similar texts have higher cosine similarity than dissimilar ones
  - embed_batch shape matches number of texts
  - embed_batch empty list returns shape (0, dim)
  - embed_record wraps correctly

FaissIndex (L2):
  - add then search returns results
  - search empty index returns []
  - search top_k limits results
  - nearest result is the identical vector
  - remove eliminates source_id from results
  - remove non-existent id is no-op
  - total reflects add/remove
  - save and load round-trip (tmp files)
  - duplicate source_id: both entries added; remove removes all

FaissIndex (cosine):
  - identical normalised vectors give high inner-product score
  - search returns correct ordering

EmbeddingModel protocol:
  - HashEmbeddingModel satisfies EmbeddingModel protocol

VectorIndex protocol:
  - FaissIndex satisfies VectorIndex protocol

EmbeddingError:
  - is raised / caught correctly

Encoders:
  - encode_chunk: text present, section_path joined
  - encode_chunk: missing optional fields handled
  - encode_process: name + states + transitions included
  - encode_process: empty process encodes without error
  - encode_pattern: name + roles + relations included
  - encode_neighborhood: root type included; relation names included
  - encode_neighborhood: missing node returns ""

Integration — end-to-end embedding pipeline:
  - Embed several process descriptions, build FaissIndex,
    query with process text and verify most-similar result.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from embeddings import (
    EmbeddingError,
    EmbeddingModel,
    EmbeddingRecord,
    FaissIndex,
    HashEmbeddingModel,
    VectorIndex,
    encode_chunk,
    encode_neighborhood,
    encode_pattern,
    encode_process,
)
from graphs import Edge, Node, PropertyHypergraphStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_model(dim: int = 64) -> HashEmbeddingModel:
    return HashEmbeddingModel(dimension=dim, seed=42)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def make_record(model: HashEmbeddingModel, text: str, sid: str,
                stype: str = "chunk") -> EmbeddingRecord:
    return model.embed_record(text, source_id=sid, source_type=stype)


# ===========================================================================
# EmbeddingRecord
# ===========================================================================


def test_embedding_record_metadata_default() -> None:
    vec = np.zeros(8, dtype=np.float32)
    rec = EmbeddingRecord(source_id="s1", source_type="chunk", vector=vec, model_id="m")
    assert rec.metadata == {}


def test_embedding_record_source_type_stored() -> None:
    vec = np.zeros(8, dtype=np.float32)
    rec = EmbeddingRecord(source_id="s1", source_type="process", vector=vec, model_id="m")
    assert rec.source_type == "process"


def test_embedding_record_vector_shape() -> None:
    vec = np.ones(32, dtype=np.float32)
    rec = EmbeddingRecord(source_id="s1", source_type="neighborhood", vector=vec, model_id="m")
    assert rec.vector.shape == (32,)


# ===========================================================================
# HashEmbeddingModel
# ===========================================================================


def test_hash_embed_shape() -> None:
    m = make_model(64)
    v = m.embed("hello world")
    assert v.shape == (64,)
    assert v.dtype == np.float32


def test_hash_embed_empty_returns_zeros() -> None:
    m = make_model(64)
    v = m.embed("")
    assert np.allclose(v, np.zeros(64))


def test_hash_embed_deterministic() -> None:
    m = make_model(64)
    assert np.allclose(m.embed("test sentence"), m.embed("test sentence"))


def test_hash_embed_unit_norm() -> None:
    m = make_model(128)
    v = m.embed("some meaningful text about science")
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5


def test_hash_embed_similar_texts_closer() -> None:
    m = make_model(128)
    v1 = m.embed("machine learning model training")
    v2 = m.embed("machine learning model training optimization")
    v3 = m.embed("cooking recipes pasta sauce ingredients")
    sim12 = cosine_sim(v1, v2)
    sim13 = cosine_sim(v1, v3)
    assert sim12 > sim13


def test_hash_embed_batch_shape() -> None:
    m = make_model(64)
    texts = ["alpha", "beta", "gamma"]
    result = m.embed_batch(texts)
    assert result.shape == (3, 64)
    assert result.dtype == np.float32


def test_hash_embed_batch_empty() -> None:
    m = make_model(64)
    result = m.embed_batch([])
    assert result.shape == (0, 64)


def test_hash_embed_batch_consistent_with_embed() -> None:
    m = make_model(64)
    texts = ["hello", "world"]
    batch = m.embed_batch(texts)
    for i, t in enumerate(texts):
        assert np.allclose(batch[i], m.embed(t))


def test_hash_embed_record_fields() -> None:
    m = make_model(64)
    rec = m.embed_record("some text", source_id="doc1", source_type="chunk",
                          metadata={"page": 3})
    assert rec.source_id == "doc1"
    assert rec.source_type == "chunk"
    assert rec.model_id == m.model_id
    assert rec.vector.shape == (64,)
    assert rec.metadata == {"page": 3}


def test_hash_different_seeds_give_different_vectors() -> None:
    m1 = HashEmbeddingModel(dimension=64, seed=1)
    m2 = HashEmbeddingModel(dimension=64, seed=2)
    v1 = m1.embed("same text")
    v2 = m2.embed("same text")
    assert not np.allclose(v1, v2)


# ===========================================================================
# FaissIndex — L2
# ===========================================================================


def test_faiss_add_then_search_returns_results() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64, metric="l2")
    idx.add([make_record(m, "neuroscience brain cortex", "doc1")])
    results = idx.search(m.embed("neuroscience brain cortex"), top_k=1)
    assert len(results) == 1
    assert results[0][0] == "doc1"


def test_faiss_search_empty_returns_empty() -> None:
    idx = FaissIndex(dimension=64, metric="l2")
    m = make_model(64)
    results = idx.search(m.embed("query"), top_k=5)
    assert results == []


def test_faiss_search_top_k_limits() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    for i in range(10):
        idx.add([make_record(m, f"document number {i}", f"doc{i}")])
    results = idx.search(m.embed("document"), top_k=3)
    assert len(results) <= 3


def test_faiss_nearest_is_identical_vector() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    texts = ["apple fruit red", "quantum mechanics physics", "cooking pasta recipe"]
    for i, t in enumerate(texts):
        idx.add([make_record(m, t, f"doc{i}")])
    query = m.embed("apple fruit red")
    results = idx.search(query, top_k=3)
    assert results[0][0] == "doc0"


def test_faiss_total_reflects_adds() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    assert idx.total == 0
    idx.add([make_record(m, "a", "a1"), make_record(m, "b", "b1")])
    assert idx.total == 2


def test_faiss_remove_eliminates_source() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    idx.add([make_record(m, "to keep", "keep"), make_record(m, "to remove", "gone")])
    idx.remove(["gone"])
    results = idx.search(m.embed("to remove"), top_k=5)
    source_ids = [r[0] for r in results]
    assert "gone" not in source_ids


def test_faiss_remove_nonexistent_no_error() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    idx.add([make_record(m, "text", "doc1")])
    idx.remove(["ghost"])  # should not raise
    assert idx.total == 1


def test_faiss_remove_empty_list_no_op() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    idx.add([make_record(m, "text", "doc1")])
    idx.remove([])
    assert idx.total == 1


def test_faiss_save_load_round_trip(tmp_path) -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64)
    idx.add([make_record(m, "hello world", "s1"),
             make_record(m, "foo bar", "s2")])
    base = str(tmp_path / "test_idx")
    idx.save(base)
    assert os.path.exists(f"{base}.faiss")
    assert os.path.exists(f"{base}.meta")

    idx2 = FaissIndex(dimension=64)
    idx2.load(base)
    assert idx2.total == 2
    results = idx2.search(m.embed("hello world"), top_k=1)
    assert results[0][0] == "s1"


def test_faiss_load_missing_file_raises(tmp_path) -> None:
    idx = FaissIndex(dimension=64)
    with pytest.raises(FileNotFoundError):
        idx.load(str(tmp_path / "nonexistent"))


def test_faiss_dimension_mismatch_raises() -> None:
    from embeddings import EmbeddingError
    m = make_model(64)
    idx = FaissIndex(dimension=32)   # wrong dim
    rec = make_record(m, "text", "s1")
    with pytest.raises(EmbeddingError):
        idx.add([rec])


# ===========================================================================
# FaissIndex — cosine
# ===========================================================================


def test_faiss_cosine_identical_vectors_top_score() -> None:
    m = make_model(64)
    idx = FaissIndex(dimension=64, metric="cosine")
    idx.add([make_record(m, "neural network deep learning", "nn"),
             make_record(m, "cooking recipes ingredients", "cook")])
    results = idx.search(m.embed("neural network deep learning"), top_k=2)
    assert results[0][0] == "nn"


def test_faiss_cosine_search_result_ordering() -> None:
    m = make_model(128)
    idx = FaissIndex(dimension=128, metric="cosine")
    target = "optimization gradient descent"
    similar = "gradient descent optimization learning rate"
    unrelated = "marine biology coral reef"
    idx.add([make_record(m, similar, "sim"),
             make_record(m, unrelated, "unrel")])
    results = idx.search(m.embed(target), top_k=2)
    assert results[0][0] == "sim"


# ===========================================================================
# Protocol satisfaction
# ===========================================================================


def test_hash_model_satisfies_embedding_model_protocol() -> None:
    m = HashEmbeddingModel(dimension=32)
    assert isinstance(m, EmbeddingModel)


def test_faiss_index_satisfies_vector_index_protocol() -> None:
    idx = FaissIndex(dimension=32)
    assert isinstance(idx, VectorIndex)


def test_embedding_error_is_exception() -> None:
    with pytest.raises(EmbeddingError):
        raise EmbeddingError("test")


# ===========================================================================
# Encoders
# ===========================================================================


def test_encode_chunk_includes_text() -> None:
    chunk = SimpleNamespace(text="This is the chunk text.", section_path=None,
                             semantic_tags=None)
    result = encode_chunk(chunk)
    assert "This is the chunk text." in result


def test_encode_chunk_section_path_joined() -> None:
    chunk = SimpleNamespace(text="body", section_path=["Introduction", "Background"],
                             semantic_tags=None)
    result = encode_chunk(chunk)
    assert "Introduction > Background" in result


def test_encode_chunk_semantic_tags_included() -> None:
    chunk = SimpleNamespace(text="text", section_path=None,
                             semantic_tags=["causal", "temporal"])
    result = encode_chunk(chunk)
    assert "causal" in result


def test_encode_chunk_missing_optional_fields() -> None:
    chunk = SimpleNamespace(text="minimal chunk")
    result = encode_chunk(chunk)
    assert "minimal chunk" in result


def test_encode_process_includes_name() -> None:
    from processes import ProcessNode
    p = ProcessNode(process_id="p1", name="Cell Division")
    assert "Cell Division" in encode_process(p)


def test_encode_process_includes_state_names() -> None:
    from processes import ProcessNode, ProcessState
    p = ProcessNode(
        process_id="p1", name="Lifecycle",
        states=[ProcessState(state_id="a", name="Dormant"),
                ProcessState(state_id="b", name="Active")]
    )
    result = encode_process(p)
    assert "Dormant" in result
    assert "Active" in result


def test_encode_process_includes_triggers() -> None:
    from processes import ProcessNode, ProcessState, Transition
    p = ProcessNode(
        process_id="p1", name="Machine",
        states=[ProcessState(state_id="a", name="Off", is_initial=True),
                ProcessState(state_id="b", name="On", is_terminal=True)],
        transitions=[Transition(from_state_id="a", to_state_id="b", trigger="power_on")]
    )
    result = encode_process(p)
    assert "power_on" in result


def test_encode_process_empty_no_error() -> None:
    from processes import ProcessNode
    p = ProcessNode(process_id="empty", name="")
    result = encode_process(p)
    assert isinstance(result, str)


def test_encode_pattern_includes_name() -> None:
    from patterns import Motif
    m = Motif(motif_id="m1", name="StarPattern")
    result = encode_pattern(m)
    assert "StarPattern" in result


def test_encode_pattern_includes_roles() -> None:
    from patterns import Motif
    m = Motif(motif_id="m1", name="X", node_roles={"center": "entity"})
    result = encode_pattern(m)
    assert "entity" in result


def test_encode_pattern_includes_relations() -> None:
    from patterns import Motif
    m = Motif(motif_id="m1", name="X",
              edge_patterns=[("center", "causes", "leaf")])
    result = encode_pattern(m)
    assert "causes" in result


def test_encode_neighborhood_includes_root_type() -> None:
    store = PropertyHypergraphStore()
    store.add_node(Node(node_id="root", node_type="entity"))
    result = encode_neighborhood(store, "root", k=1)
    assert "entity" in result


def test_encode_neighborhood_includes_relation() -> None:
    store = PropertyHypergraphStore()
    store.add_node(Node(node_id="a", node_type="entity"))
    store.add_node(Node(node_id="b", node_type="concept"))
    store.add_edge(Edge(edge_id="e1", relation="causes", source_ids=["a"], target_ids=["b"]))
    result = encode_neighborhood(store, "a", k=1)
    assert "causes" in result


def test_encode_neighborhood_includes_neighbor_type() -> None:
    store = PropertyHypergraphStore()
    store.add_node(Node(node_id="a", node_type="entity"))
    store.add_node(Node(node_id="b", node_type="event"))
    store.add_edge(Edge(edge_id="e1", relation="triggers", source_ids=["a"], target_ids=["b"]))
    result = encode_neighborhood(store, "a", k=1)
    assert "event" in result


def test_encode_neighborhood_missing_node_returns_empty() -> None:
    store = PropertyHypergraphStore()
    result = encode_neighborhood(store, "ghost", k=2)
    assert result == ""


# ===========================================================================
# Integration — end-to-end embedding pipeline
# ===========================================================================


def test_integration_embed_and_retrieve() -> None:
    """
    Embed process descriptions, build a FAISS index, and verify that the
    most semantically similar process is returned as the top result.
    """
    from processes import ProcessNode, ProcessState, ProcessType, Transition

    m = HashEmbeddingModel(dimension=128)
    idx = FaissIndex(dimension=128, metric="cosine")

    descriptions = {
        "immune": "immune response antigen T-cell activation clonal expansion memory",
        "deploy": "software deployment staging testing approval production release",
        "cook": "cooking recipe ingredients boil simmer taste serve",
        "epidemic": "epidemic infection susceptible infected recovered transmission",
    }

    for sid, text in descriptions.items():
        rec = m.embed_record(text, source_id=sid, source_type="process")
        idx.add([rec])

    # Query with text close to "immune"
    query_vec = m.embed("immune system T-cell antigen activation memory response")
    results = idx.search(query_vec, top_k=4)

    # "immune" and "epidemic" share immune/biological vocabulary
    top_ids = [r[0] for r in results[:2]]
    assert "immune" in top_ids


def test_integration_remove_and_requery() -> None:
    """After removing a record the index no longer returns it."""
    m = HashEmbeddingModel(dimension=64)
    idx = FaissIndex(dimension=64)

    idx.add([
        m.embed_record("neural networks deep learning", "nn", "chunk"),
        m.embed_record("cooking pasta sauce", "cook", "chunk"),
    ])
    idx.remove(["nn"])

    results = idx.search(m.embed("neural networks deep learning"), top_k=5)
    assert all(r[0] != "nn" for r in results)
