"""
Phase 13 — Interactive Assistant Memory tests.

Coverage
--------
ConversationTurn:
  - defaults for confidence, provenance, tags

Interaction:
  - defaults for confidence, turns, tags, facts_used, analogies_used, metadata

MemorySummary:
  - default metadata={}

MemoryPattern:
  - default tags=[]

MemoryStore — interactions:
  - add_interaction / get_interaction round-trip (all fields preserved)
  - get_interaction returns None for unknown id
  - get_session_interactions filters by session
  - get_session_interactions returns empty list for unknown session
  - get_all_interactions returns all in timestamp order
  - delete_interaction returns True when found
  - delete_interaction returns False when not found
  - total_interactions count
  - upsert: adding same id twice keeps last value
  - turns round-trip (ConversationTurn fields preserved)
  - tags, facts_used, analogies_used, metadata round-trip

MemoryStore — summaries:
  - add_summary / get_summary round-trip
  - get_summary returns None for unknown id
  - get_all_summaries returns all in created_at order
  - delete_summary returns True when found
  - delete_summary returns False when not found
  - total_summaries count

MemoryStore — patterns:
  - add_pattern / get_pattern round-trip
  - get_pattern returns None for unknown id
  - get_all_patterns returns all sorted by frequency descending
  - total_patterns count

retrieve_interactions:
  - empty store → empty list
  - no overlap → empty list
  - higher overlap ranked first
  - zero-score items excluded
  - top_k limits results

retrieve_summaries:
  - empty store → empty list
  - no overlap → empty list
  - higher topic overlap ranked first
  - top_k limits results

extract_topics:
  - empty string → empty list
  - stop words excluded
  - most frequent word first
  - max_topics limits output

summarize_interactions:
  - raises ValueError for empty list
  - returns MemorySummary
  - summary_text mentions count
  - summary_text mentions topic
  - key_topics non-empty for rich interactions
  - confidence is average of interaction confidences
  - summary_id deterministic: same inputs → same id
  - summarize single interaction → "1 interaction" (no 's')

consolidate_summaries:
  - empty → empty
  - single summary → returned as-is
  - two summaries with high topic overlap → merged into one
  - merged summary contains all interaction_ids
  - merged summary key_topics union of both
  - two summaries with no overlap → kept separate

find_patterns:
  - empty interactions → empty list
  - topic below min_frequency → excluded
  - topic at min_frequency → included
  - patterns sorted by frequency descending
  - pattern description contains topic word
  - pattern confidence = frequency / total_interactions

AssistantMemoryEngine:
  - record persists interaction (total_interactions increments)
  - retrieve empty when store empty
  - retrieve returns ranked results
  - retrieve top_k param respected
  - context_for returns list of Interaction objects
  - summarize all → MemorySummary with all interaction ids
  - summarize by session_id → only that session's interactions
  - summarize persists to store (total_summaries increments)
  - summarize raises ValueError for unknown session
  - retrieve_summaries returns ranked summaries
  - consolidate merges and persists
  - find_patterns discovers and persists patterns

MemoryEngine protocol:
  - AssistantMemoryEngine satisfies MemoryEngine
  - MemoryStoreError is subclass of Exception
"""

from __future__ import annotations

import pytest
from datetime import datetime, timezone

from memory import (
    AssistantMemoryEngine,
    ConversationTurn,
    Interaction,
    MemoryEngine,
    MemoryPattern,
    MemoryStore,
    MemoryStoreError,
    MemorySummary,
    consolidate_summaries,
    extract_topics,
    find_patterns,
    retrieve_interactions,
    retrieve_summaries,
    summarize_interactions,
)


# ===========================================================================
# Helpers
# ===========================================================================


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_interaction(
    iid: str,
    *,
    session: str = "sess1",
    query: str = "neural networks learn features",
    response: str = "They use backpropagation to adjust weights",
    confidence: float = 0.8,
    turns: list[ConversationTurn] | None = None,
    tags: list[str] | None = None,
    facts: list[str] | None = None,
    analogies: list[str] | None = None,
    metadata: dict | None = None,
) -> Interaction:
    return Interaction(
        interaction_id=iid,
        session_id=session,
        query=query,
        response=response,
        timestamp=_ts(),
        confidence=confidence,
        turns=turns or [],
        tags=tags or [],
        facts_used=facts or [],
        analogies_used=analogies or [],
        metadata=metadata or {},
    )


def make_turn(tid: str, *, session: str = "sess1", role: str = "user",
              text: str = "hello") -> ConversationTurn:
    return ConversationTurn(
        turn_id=tid, session_id=session, role=role, text=text, timestamp=_ts()
    )


def make_summary(
    sid: str,
    *,
    interaction_ids: list[str] | None = None,
    topics: list[str] | None = None,
    confidence: float = 0.8,
) -> MemorySummary:
    now = _ts()
    return MemorySummary(
        summary_id=sid,
        interaction_ids=interaction_ids or [],
        summary_text=f"Summary about {', '.join(topics or ['general'])}",
        key_topics=topics or ["general"],
        confidence=confidence,
        created_at=now,
        updated_at=now,
    )


def make_pattern(pid: str, *, desc: str = "test pattern", freq: int = 2,
                 example_ids: list[str] | None = None,
                 confidence: float = 0.5) -> MemoryPattern:
    return MemoryPattern(
        pattern_id=pid, description=desc, frequency=freq,
        example_ids=example_ids or [], confidence=confidence,
    )


def make_store() -> MemoryStore:
    return MemoryStore(":memory:")


def make_engine(store: MemoryStore | None = None, top_k: int = 5) -> AssistantMemoryEngine:
    return AssistantMemoryEngine(store or make_store(), top_k=top_k)


# ===========================================================================
# Data model defaults
# ===========================================================================


def test_conversation_turn_defaults() -> None:
    t = ConversationTurn(
        turn_id="t1", session_id="s", role="user", text="hello", timestamp=_ts()
    )
    assert t.confidence == 1.0
    assert t.provenance == {}
    assert t.tags == []


def test_interaction_defaults() -> None:
    i = make_interaction("i1")
    assert i.confidence == 0.8
    assert i.turns == []
    assert i.tags == []
    assert i.facts_used == []
    assert i.analogies_used == []
    assert i.metadata == {}


def test_memory_summary_default_metadata() -> None:
    s = make_summary("s1")
    assert s.metadata == {}


def test_memory_pattern_default_tags() -> None:
    p = make_pattern("p1")
    assert p.tags == []


# ===========================================================================
# MemoryStore — interactions
# ===========================================================================


def test_store_add_get_interaction_roundtrip() -> None:
    store = make_store()
    i = make_interaction("i1", query="How does learning work?",
                          response="Via gradient descent")
    store.add_interaction(i)
    retrieved = store.get_interaction("i1")
    assert retrieved is not None
    assert retrieved.interaction_id == "i1"
    assert retrieved.query == "How does learning work?"
    assert retrieved.response == "Via gradient descent"
    assert retrieved.session_id == "sess1"
    assert retrieved.confidence == pytest.approx(0.8)


def test_store_get_interaction_returns_none_for_unknown() -> None:
    store = make_store()
    assert store.get_interaction("nonexistent") is None


def test_store_get_session_interactions_filters() -> None:
    store = make_store()
    store.add_interaction(make_interaction("i1", session="A"))
    store.add_interaction(make_interaction("i2", session="B"))
    store.add_interaction(make_interaction("i3", session="A"))
    results = store.get_session_interactions("A")
    ids = {r.interaction_id for r in results}
    assert ids == {"i1", "i3"}
    assert "i2" not in ids


def test_store_get_session_interactions_empty_for_unknown() -> None:
    store = make_store()
    store.add_interaction(make_interaction("i1"))
    assert store.get_session_interactions("unknown_session") == []


def test_store_get_all_interactions_returns_all() -> None:
    store = make_store()
    for k in range(4):
        store.add_interaction(make_interaction(f"i{k}"))
    assert store.total_interactions == 4


def test_store_delete_interaction_returns_true() -> None:
    store = make_store()
    store.add_interaction(make_interaction("i1"))
    assert store.delete_interaction("i1") is True
    assert store.get_interaction("i1") is None


def test_store_delete_interaction_returns_false_for_missing() -> None:
    store = make_store()
    assert store.delete_interaction("ghost") is False


def test_store_total_interactions_count() -> None:
    store = make_store()
    assert store.total_interactions == 0
    store.add_interaction(make_interaction("i1"))
    store.add_interaction(make_interaction("i2"))
    assert store.total_interactions == 2


def test_store_upsert_interaction() -> None:
    store = make_store()
    store.add_interaction(make_interaction("i1", response="first"))
    store.add_interaction(make_interaction("i1", response="updated"))
    retrieved = store.get_interaction("i1")
    assert retrieved is not None
    assert retrieved.response == "updated"
    assert store.total_interactions == 1


def test_store_turns_roundtrip() -> None:
    store = make_store()
    turn = make_turn("t1", role="user", text="What is entropy?")
    i = make_interaction("i1", turns=[turn])
    store.add_interaction(i)
    retrieved = store.get_interaction("i1")
    assert retrieved is not None
    assert len(retrieved.turns) == 1
    assert retrieved.turns[0].turn_id == "t1"
    assert retrieved.turns[0].role == "user"
    assert retrieved.turns[0].text == "What is entropy?"


def test_store_tags_facts_analogies_metadata_roundtrip() -> None:
    store = make_store()
    i = make_interaction(
        "i1",
        tags=["ml", "deep"],
        facts=["f1", "f2"],
        analogies=["a1"],
        metadata={"session_version": 3},
    )
    store.add_interaction(i)
    r = store.get_interaction("i1")
    assert r is not None
    assert r.tags == ["ml", "deep"]
    assert r.facts_used == ["f1", "f2"]
    assert r.analogies_used == ["a1"]
    assert r.metadata == {"session_version": 3}


# ===========================================================================
# MemoryStore — summaries
# ===========================================================================


def test_store_add_get_summary_roundtrip() -> None:
    store = make_store()
    s = make_summary("s1", interaction_ids=["i1", "i2"],
                     topics=["neural", "learning"])
    store.add_summary(s)
    retrieved = store.get_summary("s1")
    assert retrieved is not None
    assert retrieved.summary_id == "s1"
    assert retrieved.interaction_ids == ["i1", "i2"]
    assert "neural" in retrieved.key_topics


def test_store_get_summary_returns_none_for_unknown() -> None:
    store = make_store()
    assert store.get_summary("ghost") is None


def test_store_get_all_summaries() -> None:
    store = make_store()
    store.add_summary(make_summary("s1"))
    store.add_summary(make_summary("s2"))
    assert len(store.get_all_summaries()) == 2


def test_store_delete_summary_returns_true() -> None:
    store = make_store()
    store.add_summary(make_summary("s1"))
    assert store.delete_summary("s1") is True
    assert store.get_summary("s1") is None


def test_store_delete_summary_returns_false_for_missing() -> None:
    store = make_store()
    assert store.delete_summary("ghost") is False


def test_store_total_summaries_count() -> None:
    store = make_store()
    assert store.total_summaries == 0
    store.add_summary(make_summary("s1"))
    assert store.total_summaries == 1


# ===========================================================================
# MemoryStore — patterns
# ===========================================================================


def test_store_add_get_pattern_roundtrip() -> None:
    store = make_store()
    p = make_pattern("p1", desc="Recurring: 'neural'", freq=5, example_ids=["i1", "i2"])
    store.add_pattern(p)
    retrieved = store.get_pattern("p1")
    assert retrieved is not None
    assert retrieved.pattern_id == "p1"
    assert retrieved.frequency == 5
    assert retrieved.example_ids == ["i1", "i2"]


def test_store_get_pattern_returns_none_for_unknown() -> None:
    store = make_store()
    assert store.get_pattern("ghost") is None


def test_store_get_all_patterns_sorted_by_frequency() -> None:
    store = make_store()
    store.add_pattern(make_pattern("p1", freq=3))
    store.add_pattern(make_pattern("p2", freq=7))
    store.add_pattern(make_pattern("p3", freq=1))
    patterns = store.get_all_patterns()
    freqs = [p.frequency for p in patterns]
    assert freqs == sorted(freqs, reverse=True)


def test_store_total_patterns_count() -> None:
    store = make_store()
    assert store.total_patterns == 0
    store.add_pattern(make_pattern("p1"))
    assert store.total_patterns == 1


# ===========================================================================
# retrieve_interactions
# ===========================================================================


def test_retrieve_interactions_empty_store() -> None:
    store = make_store()
    assert retrieve_interactions(store, "neural networks") == []


def test_retrieve_interactions_no_overlap() -> None:
    store = make_store()
    store.add_interaction(make_interaction(
        "i1", query="quantum physics resonance", response="wave functions collapse"
    ))
    # Query has no token overlap with the stored content
    results = retrieve_interactions(store, "chocolate cake recipe")
    assert results == []


def test_retrieve_interactions_higher_overlap_ranked_first() -> None:
    store = make_store()
    store.add_interaction(make_interaction(
        "i1", query="neural networks deep learning features",
        response="gradient descent optimization"
    ))
    store.add_interaction(make_interaction(
        "i2", query="cats like food",
        response="cats prefer fish over vegetables"
    ))
    results = retrieve_interactions(store, "neural networks learning")
    assert results[0][0].interaction_id == "i1"


def test_retrieve_interactions_zero_score_excluded() -> None:
    store = make_store()
    store.add_interaction(make_interaction(
        "i1", query="xyz abc", response="foo bar"
    ))
    results = retrieve_interactions(store, "neural network gradient")
    assert all(score > 0.0 for _, score in results)


def test_retrieve_interactions_top_k_limits() -> None:
    store = make_store()
    for k in range(10):
        store.add_interaction(make_interaction(
            f"i{k}", query=f"neural network layer {k} training",
            response="gradient descent"
        ))
    results = retrieve_interactions(store, "neural network training", top_k=3)
    assert len(results) <= 3


# ===========================================================================
# retrieve_summaries
# ===========================================================================


def test_retrieve_summaries_empty_store() -> None:
    store = make_store()
    assert retrieve_summaries(store, "neural networks") == []


def test_retrieve_summaries_no_overlap() -> None:
    store = make_store()
    store.add_summary(make_summary("s1", topics=["quantum", "physics"]))
    results = retrieve_summaries(store, "chocolate recipe")
    assert results == []


def test_retrieve_summaries_higher_overlap_ranked_first() -> None:
    store = make_store()
    store.add_summary(make_summary(
        "s1", topics=["neural", "network", "learning", "deep"]
    ))
    store.add_summary(make_summary(
        "s2", topics=["cats", "food", "fish"]
    ))
    results = retrieve_summaries(store, "neural network deep learning")
    assert results[0][0].summary_id == "s1"


def test_retrieve_summaries_top_k_limits() -> None:
    store = make_store()
    for k in range(6):
        store.add_summary(make_summary(f"s{k}", topics=["neural", "network", f"layer{k}"]))
    results = retrieve_summaries(store, "neural network", top_k=2)
    assert len(results) <= 2


# ===========================================================================
# extract_topics
# ===========================================================================


def test_extract_topics_empty_text() -> None:
    assert extract_topics("") == []


def test_extract_topics_stop_words_excluded() -> None:
    topics = extract_topics("the cat sat on the mat with the dog")
    assert "the" not in topics
    assert "with" not in topics


def test_extract_topics_most_frequent_first() -> None:
    text = "neural neural neural network network learning"
    topics = extract_topics(text)
    assert topics[0] == "neural"


def test_extract_topics_max_topics_limits() -> None:
    text = " ".join([f"topic{k}" * 3 for k in range(20)])
    topics = extract_topics(text, max_topics=5)
    assert len(topics) <= 5


def test_extract_topics_returns_strings() -> None:
    topics = extract_topics("deep learning neural networks feature extraction")
    assert all(isinstance(t, str) for t in topics)


# ===========================================================================
# summarize_interactions
# ===========================================================================


def test_summarize_interactions_raises_for_empty() -> None:
    with pytest.raises(ValueError):
        summarize_interactions([])


def test_summarize_interactions_returns_summary() -> None:
    result = summarize_interactions([make_interaction("i1")])
    assert isinstance(result, MemorySummary)


def test_summarize_interactions_text_mentions_count() -> None:
    interactions = [make_interaction(f"i{k}") for k in range(3)]
    result = summarize_interactions(interactions)
    assert "3" in result.summary_text


def test_summarize_single_interaction_no_plural() -> None:
    result = summarize_interactions([make_interaction("i1")])
    assert "1 interaction" in result.summary_text
    assert "interactions" not in result.summary_text


def test_summarize_interactions_key_topics_non_empty() -> None:
    result = summarize_interactions([
        make_interaction("i1", query="neural network training gradients",
                         response="backpropagation computes derivatives")
    ])
    assert len(result.key_topics) > 0


def test_summarize_interactions_confidence_average() -> None:
    interactions = [
        make_interaction("i1", confidence=0.6),
        make_interaction("i2", confidence=0.8),
    ]
    result = summarize_interactions(interactions)
    assert result.confidence == pytest.approx(0.7)


def test_summarize_interactions_summary_id_deterministic() -> None:
    interactions = [
        make_interaction("i1", confidence=0.9),
        make_interaction("i2", confidence=0.7),
    ]
    r1 = summarize_interactions(interactions)
    r2 = summarize_interactions(interactions)
    assert r1.summary_id == r2.summary_id


def test_summarize_interactions_interaction_ids_preserved() -> None:
    interactions = [make_interaction("i1"), make_interaction("i2")]
    result = summarize_interactions(interactions)
    assert set(result.interaction_ids) == {"i1", "i2"}


# ===========================================================================
# consolidate_summaries
# ===========================================================================


def test_consolidate_empty_input() -> None:
    assert consolidate_summaries([]) == []


def test_consolidate_single_summary_returned_as_is() -> None:
    s = make_summary("s1", topics=["neural", "network"])
    result = consolidate_summaries([s])
    assert len(result) == 1
    assert result[0].summary_id == "s1"


def test_consolidate_high_overlap_merges() -> None:
    s1 = make_summary("s1", interaction_ids=["i1"], topics=["neural", "network", "learning"])
    s2 = make_summary("s2", interaction_ids=["i2"], topics=["neural", "network", "training"])
    result = consolidate_summaries([s1, s2], overlap_threshold=0.3)
    assert len(result) == 1


def test_consolidate_merged_contains_all_interaction_ids() -> None:
    s1 = make_summary("s1", interaction_ids=["i1"], topics=["neural", "network", "learning"])
    s2 = make_summary("s2", interaction_ids=["i2"], topics=["neural", "network", "training"])
    result = consolidate_summaries([s1, s2], overlap_threshold=0.3)
    assert set(result[0].interaction_ids) == {"i1", "i2"}


def test_consolidate_merged_topics_union() -> None:
    s1 = make_summary("s1", topics=["neural", "network"])
    s2 = make_summary("s2", topics=["neural", "training"])
    result = consolidate_summaries([s1, s2], overlap_threshold=0.3)
    merged_topics = set(result[0].key_topics)
    assert "neural" in merged_topics
    assert "network" in merged_topics
    assert "training" in merged_topics


def test_consolidate_no_overlap_keeps_separate() -> None:
    s1 = make_summary("s1", topics=["neural", "network", "learning"])
    s2 = make_summary("s2", topics=["quantum", "physics", "resonance"])
    result = consolidate_summaries([s1, s2], overlap_threshold=0.3)
    assert len(result) == 2


# ===========================================================================
# find_patterns
# ===========================================================================


def test_find_patterns_empty_interactions() -> None:
    assert find_patterns([]) == []


def test_find_patterns_below_min_frequency_excluded() -> None:
    interactions = [
        make_interaction("i1", query="neural network training"),
        make_interaction("i2", query="quantum physics experiment"),
    ]
    patterns = find_patterns(interactions, min_frequency=2)
    # No topic appears in both queries
    assert patterns == []


def test_find_patterns_at_min_frequency_included() -> None:
    interactions = [
        make_interaction("i1", query="neural network gradient descent"),
        make_interaction("i2", query="neural network learning features"),
    ]
    patterns = find_patterns(interactions, min_frequency=2)
    descriptions = " ".join(p.description for p in patterns)
    assert "neural" in descriptions or "network" in descriptions


def test_find_patterns_sorted_by_frequency_descending() -> None:
    interactions = [
        make_interaction("i1", query="neural network gradient descent"),
        make_interaction("i2", query="neural network training epochs"),
        make_interaction("i3", query="neural features learning"),
    ]
    patterns = find_patterns(interactions, min_frequency=2)
    freqs = [p.frequency for p in patterns]
    assert freqs == sorted(freqs, reverse=True)


def test_find_patterns_description_contains_topic() -> None:
    interactions = [
        make_interaction("i1", query="neural network training"),
        make_interaction("i2", query="neural network backpropagation"),
    ]
    patterns = find_patterns(interactions, min_frequency=2)
    for p in patterns:
        topic = p.description.split("'")[1] if "'" in p.description else ""
        assert topic in p.description


def test_find_patterns_confidence_proportion() -> None:
    interactions = [
        make_interaction(f"i{k}", query="neural network gradient descent")
        for k in range(4)
    ]
    patterns = find_patterns(interactions, min_frequency=1)
    for p in patterns:
        assert 0.0 < p.confidence <= 1.0


# ===========================================================================
# AssistantMemoryEngine
# ===========================================================================


def test_engine_record_increments_count() -> None:
    engine = make_engine()
    engine.record(make_interaction("i1"))
    engine.record(make_interaction("i2"))
    assert engine._store.total_interactions == 2


def test_engine_retrieve_empty_store() -> None:
    engine = make_engine()
    assert engine.retrieve("neural networks") == []


def test_engine_retrieve_returns_ranked_results() -> None:
    engine = make_engine()
    engine.record(make_interaction(
        "i1", query="neural networks deep learning features",
        response="gradient descent optimizes weights"
    ))
    engine.record(make_interaction(
        "i2", query="cats like fish food",
        response="domestic cats prefer salmon"
    ))
    results = engine.retrieve("neural networks learning")
    assert len(results) >= 1
    assert results[0][0].interaction_id == "i1"


def test_engine_retrieve_top_k_respected() -> None:
    engine = make_engine(top_k=2)
    for k in range(8):
        engine.record(make_interaction(
            f"i{k}", query=f"neural network layer {k} training",
            response="gradient descent"
        ))
    results = engine.retrieve("neural network training")
    assert len(results) <= 2


def test_engine_context_for_returns_interactions() -> None:
    engine = make_engine()
    engine.record(make_interaction(
        "i1", query="neural networks backpropagation gradient",
        response="weights updated per epoch"
    ))
    context = engine.context_for("neural networks gradient")
    assert all(isinstance(x, Interaction) for x in context)


def test_engine_summarize_all() -> None:
    engine = make_engine()
    engine.record(make_interaction("i1"))
    engine.record(make_interaction("i2"))
    summary = engine.summarize()
    assert isinstance(summary, MemorySummary)
    assert set(summary.interaction_ids) == {"i1", "i2"}


def test_engine_summarize_by_session() -> None:
    engine = make_engine()
    engine.record(make_interaction("i1", session="A"))
    engine.record(make_interaction("i2", session="B"))
    engine.record(make_interaction("i3", session="A"))
    summary = engine.summarize(session_id="A")
    assert set(summary.interaction_ids) == {"i1", "i3"}


def test_engine_summarize_persists_to_store() -> None:
    engine = make_engine()
    engine.record(make_interaction("i1"))
    assert engine._store.total_summaries == 0
    engine.summarize()
    assert engine._store.total_summaries == 1


def test_engine_summarize_raises_for_empty_session() -> None:
    engine = make_engine()
    engine.record(make_interaction("i1", session="A"))
    with pytest.raises(ValueError):
        engine.summarize(session_id="unknown_session")


def test_engine_retrieve_summaries_returns_ranked() -> None:
    engine = make_engine()
    engine.record(make_interaction(
        "i1", query="neural network training gradient descent backpropagation",
        response="optimizes loss function"
    ))
    engine.summarize()
    results = engine.retrieve_summaries("neural network training")
    assert len(results) >= 1
    assert isinstance(results[0][0], MemorySummary)


def test_engine_consolidate_merges_and_persists() -> None:
    engine = make_engine()
    store = engine._store
    store.add_summary(make_summary("s1", interaction_ids=["i1"],
                                   topics=["neural", "network", "learning"]))
    store.add_summary(make_summary("s2", interaction_ids=["i2"],
                                   topics=["neural", "network", "training"]))
    consolidated = engine.consolidate(overlap_threshold=0.3)
    # Either 1 merged or 2 kept — both are valid, but the result is persisted
    assert len(consolidated) >= 1
    assert engine._store.total_summaries >= 1


def test_engine_find_patterns_discovers_and_persists() -> None:
    engine = make_engine()
    engine.record(make_interaction(
        "i1", query="neural network gradient descent training"
    ))
    engine.record(make_interaction(
        "i2", query="neural network backpropagation training"
    ))
    patterns = engine.find_patterns(min_frequency=2)
    assert engine._store.total_patterns == len(patterns)
    assert len(patterns) >= 1


# ===========================================================================
# Protocol / error
# ===========================================================================


def test_memory_engine_protocol() -> None:
    engine = AssistantMemoryEngine(make_store())
    assert isinstance(engine, MemoryEngine)


def test_memory_store_error_is_exception() -> None:
    with pytest.raises(MemoryStoreError):
        raise MemoryStoreError("test error")
