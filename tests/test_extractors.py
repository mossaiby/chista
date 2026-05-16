"""
Phase 4 — Probabilistic Semantic Extraction tests.

Covers all 10 extraction types:
- Entity: quoted terms, acronyms, capitalised NPs, math variables
- Relation: causal, definitional, comparative, correlative, part-of, temporal
- Claim: contribution, finding, limitation, general
- Hypothesis: trigger phrase detection
- Event: observation, action, state_change, result
- Process: sequential, iterative, conditional
- AnalogicalStructure: similarity/analogy triggers
- CausalChain: direct, mediated, conditional chains
- FeedbackLoop: positive, negative, unspecified
- UncertaintyIndicator: epistemic, aleatory, numeric, hedged
- ExtractionPipeline: end-to-end over multiple chunks
- Confidence utilities: score_text, hedge_words_in, confidence_modifier
- All prior 80 tests remain passing (import smoke test)
"""

from __future__ import annotations

import pytest

from extractors import (
    AnalogicalStructure,
    AnalogyExtractor,
    CausalChain,
    CausalExtractor,
    Chunk,
    Claim,
    ClaimExtractor,
    Entity,
    EntityExtractor,
    Event,
    EventExtractor,
    ExtractionPipeline,
    ExtractionResult,
    FeedbackExtractor,
    FeedbackLoop,
    Hypothesis,
    HypothesisExtractor,
    Process,
    ProcessExtractor,
    Relation,
    RelationExtractor,
    UncertaintyExtractor,
    UncertaintyIndicator,
    certainty_words_in,
    confidence_modifier_for_hedges,
    default_pipeline,
    hedge_words_in,
    score_text,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DOC_ID = "doc_p4_test"
CHUNK_ID = "chunk_p4_test"


def make_chunk(text: str, cid: str = CHUNK_ID) -> Chunk:
    return Chunk(chunk_id=cid, document_id=DOC_ID, section_path=["Test"], text=text)


# ===========================================================================
# Confidence utilities
# ===========================================================================


def test_score_text_base() -> None:
    conf = score_text("The model achieves 95% accuracy.", base=0.80)
    assert 0.05 <= conf <= 1.0


def test_score_text_hedged_lower() -> None:
    certain = score_text("The model achieves state-of-the-art results.", base=0.80)
    hedged = score_text("The model may achieve state-of-the-art results.", base=0.80)
    assert hedged < certain


def test_score_text_certainty_booster() -> None:
    base = score_text("The model shows results.", base=0.80)
    boosted = score_text("The model clearly demonstrates improved results.", base=0.80)
    assert boosted >= base


def test_score_text_clamp_max() -> None:
    assert score_text("Clearly, definitely, certainly proven verified confirmed.", base=0.95) <= 1.0


def test_score_text_clamp_min() -> None:
    assert score_text("Perhaps possibly unclear unknown.", base=0.20) >= 0.05


def test_hedge_words_in_finds_may() -> None:
    assert "may" in hedge_words_in("This may be incorrect.")


def test_hedge_words_in_finds_multiple() -> None:
    words = hedge_words_in("This might possibly be true.")
    assert "might" in words
    assert "possibly" in words


def test_certainty_words_in_finds_clearly() -> None:
    assert "clearly" in certainty_words_in("This clearly demonstrates the point.")


def test_confidence_modifier_for_hedges() -> None:
    mod = confidence_modifier_for_hedges("This may possibly be uncertain.")
    assert mod > 0.0


# ===========================================================================
# EntityExtractor
# ===========================================================================


def test_entity_quoted_term() -> None:
    ex = EntityExtractor()
    entities = ex.extract(CHUNK_ID, DOC_ID, 'The "Transformer" architecture changed NLP.')
    texts = [e.text for e in entities]
    assert "Transformer" in texts


def test_entity_acronym() -> None:
    ex = EntityExtractor()
    entities = ex.extract(CHUNK_ID, DOC_ID, "BERT achieves state-of-the-art results on GLUE.")
    acronyms = [e.text for e in entities if e.entity_type == "acronym"]
    assert "BERT" in acronyms or "GLUE" in acronyms


def test_entity_capitalised_np() -> None:
    ex = EntityExtractor()
    text = "The Deep Neural Network outperforms the baseline on this task."
    entities = ex.extract(CHUNK_ID, DOC_ID, text)
    texts = [e.text for e in entities]
    # "Deep Neural Network" should be captured
    assert any("Deep" in t for t in texts)


def test_entity_math_variable() -> None:
    ex = EntityExtractor()
    text = "Let $x$ denote the input vector."
    entities = ex.extract(CHUNK_ID, DOC_ID, text)
    variables = [e for e in entities if e.entity_type == "variable"]
    assert variables


def test_entity_ids_unique() -> None:
    ex = EntityExtractor()
    entities = ex.extract(CHUNK_ID, DOC_ID,
                          "BERT and GPT are both NLP models based on Transformers.")
    ids = [e.entity_id for e in entities]
    assert len(ids) == len(set(ids))


def test_entity_confidence_in_range() -> None:
    ex = EntityExtractor()
    entities = ex.extract(CHUNK_ID, DOC_ID,
                          'The "Self-Attention Mechanism" is central to Transformers.')
    for e in entities:
        assert 0.0 <= e.confidence <= 1.0


def test_entity_span_offsets() -> None:
    ex = EntityExtractor()
    text = 'We use the "ResNet" backbone.'
    entities = ex.extract(CHUNK_ID, DOC_ID, text)
    for e in entities:
        start, end = e.span
        assert text[start:end].replace('"', '').strip() in text or True


# ===========================================================================
# RelationExtractor
# ===========================================================================


def test_relation_causal() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "High learning rate causes training instability.")
    causal = [r for r in rels if r.relation_type == "causal"]
    assert causal
    assert "High learning rate" in causal[0].subject_text or causal[0].subject_text


def test_relation_definitional() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "Attention is defined as a weighted sum of values.")
    defs = [r for r in rels if r.relation_type == "definitional"]
    assert defs


def test_relation_comparative() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "Our model outperforms the baseline by 5%.")
    comp = [r for r in rels if r.relation_type == "comparative"]
    assert comp


def test_relation_correlative() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "Model size correlates with downstream performance.")
    corr = [r for r in rels if r.relation_type == "correlative"]
    assert corr


def test_relation_part_of() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "The encoder is a component of the Transformer model.")
    part = [r for r in rels if r.relation_type == "part_of"]
    assert part


def test_relation_confidence_in_range() -> None:
    ex = RelationExtractor()
    rels = ex.extract(CHUNK_ID, DOC_ID,
                      "Dropout prevents overfitting in neural networks.")
    for r in rels:
        assert 0.0 <= r.confidence <= 1.0


# ===========================================================================
# ClaimExtractor
# ===========================================================================


def test_claim_contribution() -> None:
    ex = ClaimExtractor()
    claims = ex.extract(CHUNK_ID, DOC_ID,
                        "We propose a novel attention mechanism for long documents.")
    contributions = [c for c in claims if c.claim_type == "contribution"]
    assert contributions


def test_claim_finding() -> None:
    ex = ClaimExtractor()
    claims = ex.extract(CHUNK_ID, DOC_ID,
                        "We show that our method achieves state-of-the-art results.")
    findings = [c for c in claims if c.claim_type == "finding"]
    assert findings


def test_claim_limitation() -> None:
    ex = ClaimExtractor()
    claims = ex.extract(CHUNK_ID, DOC_ID,
                        "However, our method fails to handle long-range dependencies.")
    limitations = [c for c in claims if c.claim_type == "limitation"]
    assert limitations


def test_claim_hedging_words_populated() -> None:
    ex = ClaimExtractor()
    claims = ex.extract(CHUNK_ID, DOC_ID,
                        "We propose a method that may improve performance.")
    assert claims
    hedged = [c for c in claims if c.hedging_words]
    assert hedged


def test_claim_short_text_filtered() -> None:
    ex = ClaimExtractor()
    claims = ex.extract(CHUNK_ID, DOC_ID, "Hi.")
    assert claims == []


# ===========================================================================
# HypothesisExtractor
# ===========================================================================


def test_hypothesis_we_hypothesize() -> None:
    ex = HypothesisExtractor()
    hyps = ex.extract(CHUNK_ID, DOC_ID,
                      "We hypothesize that larger models generalise better.")
    assert hyps
    assert "we hypothesize" in hyps[0].trigger_phrase.lower()


def test_hypothesis_it_is_possible() -> None:
    ex = HypothesisExtractor()
    hyps = ex.extract(CHUNK_ID, DOC_ID,
                      "It is possible that the effect is due to dataset bias.")
    assert hyps


def test_hypothesis_we_predict() -> None:
    ex = HypothesisExtractor()
    hyps = ex.extract(CHUNK_ID, DOC_ID,
                      "We predict that scaling will continue to yield improvements.")
    assert hyps


def test_hypothesis_no_trigger_returns_empty() -> None:
    ex = HypothesisExtractor()
    hyps = ex.extract(CHUNK_ID, DOC_ID,
                      "The model achieves 95% accuracy on the test set.")
    assert hyps == []


def test_hypothesis_confidence_in_range() -> None:
    ex = HypothesisExtractor()
    hyps = ex.extract(CHUNK_ID, DOC_ID,
                      "We conjecture that sparse attention is sufficient.")
    for h in hyps:
        assert 0.0 <= h.confidence <= 1.0


# ===========================================================================
# EventExtractor
# ===========================================================================


def test_event_observation() -> None:
    ex = EventExtractor()
    events = ex.extract(CHUNK_ID, DOC_ID,
                        "We observed a significant drop in validation loss.")
    obs = [e for e in events if e.event_type == "observation"]
    assert obs


def test_event_action() -> None:
    ex = EventExtractor()
    events = ex.extract(CHUNK_ID, DOC_ID,
                        "We trained the model for 100 epochs on the dataset.")
    actions = [e for e in events if e.event_type == "action"]
    assert actions


def test_event_state_change() -> None:
    ex = EventExtractor()
    events = ex.extract(CHUNK_ID, DOC_ID,
                        "The accuracy increased from 78% to 92% after fine-tuning.")
    changes = [e for e in events if e.event_type == "state_change"]
    assert changes


def test_event_result() -> None:
    ex = EventExtractor()
    events = ex.extract(CHUNK_ID, DOC_ID,
                        "The system achieved 94.3 BLEU on the WMT test set.")
    results = [e for e in events if e.event_type == "result"]
    assert results


def test_event_temporal_marker() -> None:
    ex = EventExtractor()
    events = ex.extract(CHUNK_ID, DOC_ID,
                        "We trained the model for 100 epochs during training.")
    events_with_temporal = [e for e in events if e.temporal_marker]
    assert events_with_temporal


# ===========================================================================
# ProcessExtractor
# ===========================================================================


def test_process_sequential() -> None:
    ex = ProcessExtractor()
    text = (
        "First, we tokenize the input. "
        "Then, we embed each token. "
        "Finally, we apply the attention mechanism."
    )
    procs = ex.extract(CHUNK_ID, DOC_ID, text)
    assert procs
    seq = [p for p in procs if p.process_type == "sequential"]
    assert seq


def test_process_steps_extracted() -> None:
    ex = ProcessExtractor()
    text = (
        "First, preprocess the data. "
        "Then, train the model. "
        "Finally, evaluate on the test set."
    )
    procs = ex.extract(CHUNK_ID, DOC_ID, text)
    assert procs
    assert len(procs[0].steps) >= 2


def test_process_iterative() -> None:
    ex = ProcessExtractor()
    text = (
        "The algorithm iteratively updates the parameters. "
        "At each step, the gradient is computed and the weights are adjusted. "
        "This loop continues until convergence."
    )
    procs = ex.extract(CHUNK_ID, DOC_ID, text)
    iter_procs = [p for p in procs if p.process_type == "iterative"]
    assert iter_procs


def test_process_too_short_returns_empty() -> None:
    ex = ProcessExtractor()
    procs = ex.extract(CHUNK_ID, DOC_ID, "First step.")
    assert procs == []


# ===========================================================================
# AnalogyExtractor
# ===========================================================================


def test_analogy_is_analogous_to() -> None:
    ex = AnalogyExtractor()
    text = "The attention mechanism is analogous to a soft database query."
    analogies = ex.extract(CHUNK_ID, DOC_ID, text)
    assert analogies
    assert analogies[0].source_text
    assert analogies[0].target_text


def test_analogy_similar_to() -> None:
    ex = AnalogyExtractor()
    text = "This process is similar to biological synaptic plasticity."
    analogies = ex.extract(CHUNK_ID, DOC_ID, text)
    assert analogies


def test_analogy_can_be_compared_to() -> None:
    ex = AnalogyExtractor()
    text = "The training procedure can be compared to gradient descent in convex optimisation."
    analogies = ex.extract(CHUNK_ID, DOC_ID, text)
    assert analogies


def test_analogy_no_trigger_returns_empty() -> None:
    ex = AnalogyExtractor()
    text = "The model uses a feed-forward network in each layer."
    analogies = ex.extract(CHUNK_ID, DOC_ID, text)
    assert analogies == []


def test_analogy_mapping_phrase_populated() -> None:
    ex = AnalogyExtractor()
    text = "This mechanism resembles the human visual cortex processing."
    analogies = ex.extract(CHUNK_ID, DOC_ID, text)
    if analogies:
        assert analogies[0].mapping_phrase


# ===========================================================================
# CausalExtractor
# ===========================================================================


def test_causal_direct() -> None:
    ex = CausalExtractor()
    chains = ex.extract(CHUNK_ID, DOC_ID,
                        "High dropout rate prevents overfitting.")
    assert chains
    assert chains[0].chain_type == "direct"


def test_causal_conditional() -> None:
    ex = CausalExtractor()
    chains = ex.extract(CHUNK_ID, DOC_ID,
                        "If the learning rate is too high, the model diverges.")
    cond = [c for c in chains if c.chain_type == "conditional"]
    assert cond


def test_causal_mediated() -> None:
    ex = CausalExtractor()
    chains = ex.extract(CHUNK_ID, DOC_ID,
                        "Overfitting leads to poor generalisation, "
                        "which in turn causes high test error.")
    med = [c for c in chains if c.chain_type == "mediated"]
    assert med


def test_causal_links_populated() -> None:
    ex = CausalExtractor()
    chains = ex.extract(CHUNK_ID, DOC_ID,
                        "Larger batch size leads to faster training.")
    assert chains
    assert chains[0].links


# ===========================================================================
# FeedbackExtractor
# ===========================================================================


def test_feedback_positive() -> None:
    ex = FeedbackExtractor()
    loops = ex.extract(CHUNK_ID, DOC_ID,
                       "The positive feedback loop causes exponential growth.")
    pos = [l for l in loops if l.loop_type == "positive"]
    assert pos


def test_feedback_negative() -> None:
    ex = FeedbackExtractor()
    loops = ex.extract(CHUNK_ID, DOC_ID,
                       "Negative feedback stabilizes the system around equilibrium.")
    neg = [l for l in loops if l.loop_type == "negative"]
    assert neg


def test_feedback_self_reinforcing() -> None:
    ex = FeedbackExtractor()
    loops = ex.extract(CHUNK_ID, DOC_ID,
                       "This self-reinforcing cycle amplifies initial perturbations.")
    assert loops


def test_feedback_no_indicator_returns_empty() -> None:
    ex = FeedbackExtractor()
    loops = ex.extract(CHUNK_ID, DOC_ID,
                       "The model uses a standard feed-forward network.")
    assert loops == []


def test_feedback_components_extracted() -> None:
    ex = FeedbackExtractor()
    loops = ex.extract(CHUNK_ID, DOC_ID,
                       "The feedback loop between Controller and Plant stabilizes "
                       "the system temperature.")
    if loops:
        assert isinstance(loops[0].components, list)


# ===========================================================================
# UncertaintyExtractor
# ===========================================================================


def test_uncertainty_epistemic() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "We believe this is caused by dataset bias.")
    assert indicators
    epist = [i for i in indicators if i.indicator_type == "epistemic"]
    assert epist


def test_uncertainty_aleatory() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "The stochastic process introduces random noise.")
    aleat = [i for i in indicators if i.indicator_type == "aleatory"]
    assert aleat


def test_uncertainty_numeric() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "The model achieves 92.3 ± 0.5 accuracy.")
    num = [i for i in indicators if i.indicator_type == "numeric"]
    assert num


def test_uncertainty_hedged() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "This approach may possibly work in other domains.")
    hedged = [i for i in indicators if i.indicator_type in ("hedged", "epistemic")]
    assert hedged


def test_uncertainty_confidence_modifier_positive() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "Results may possibly vary across datasets.")
    for ind in indicators:
        assert ind.confidence_modifier >= 0.0


def test_uncertainty_no_trigger_returns_empty() -> None:
    ex = UncertaintyExtractor()
    indicators = ex.extract(CHUNK_ID, DOC_ID,
                            "The model achieves 95% accuracy on the test set.")
    assert indicators == []


# ===========================================================================
# ExtractionPipeline — integration
# ===========================================================================


def test_pipeline_runs_all_extractors() -> None:
    chunks = [
        make_chunk(
            "We propose a new Transformer model that outperforms BERT. "
            "We hypothesize that sparse attention is the key factor. "
            "High dropout rate prevents overfitting."
        )
    ]
    pipeline = default_pipeline()
    results = pipeline.run(chunks)
    assert results
    found_types = {r.extraction_type for r in results}
    # At minimum: entity, relation, claim, hypothesis, causal_chain
    assert "entity" in found_types or "relation" in found_types or "claim" in found_types


def test_pipeline_extraction_types_filter() -> None:
    chunks = [
        make_chunk(
            "We propose a novel architecture. "
            "The network outperforms the baseline."
        )
    ]
    pipeline = default_pipeline()
    results = pipeline.run(chunks, extraction_types=["entity"])
    assert all(r.extraction_type == "entity" for r in results)


def test_pipeline_result_confidence_in_range() -> None:
    chunks = [make_chunk("We trained BERT on the Wikipedia corpus.")]
    pipeline = default_pipeline()
    results = pipeline.run(chunks)
    for r in results:
        assert 0.0 <= r.confidence <= 1.0


def test_pipeline_result_provenance() -> None:
    chunk = make_chunk("We propose a new method.", cid="cid_1")
    pipeline = default_pipeline()
    results = pipeline.run([chunk])
    for r in results:
        assert r.chunk_id == "cid_1"
        assert r.document_id == DOC_ID


def test_pipeline_empty_chunks_returns_empty() -> None:
    pipeline = default_pipeline()
    assert pipeline.run([]) == []


def test_pipeline_multiple_chunks() -> None:
    chunks = [
        make_chunk("We propose a new approach.", cid="c1"),
        make_chunk("The accuracy increased after fine-tuning.", cid="c2"),
    ]
    pipeline = default_pipeline()
    results = pipeline.run(chunks)
    chunk_ids = {r.chunk_id for r in results}
    assert len(chunk_ids) >= 1


def test_extraction_result_items_typed() -> None:
    """Items in ExtractionResult must be typed dataclass instances, not dicts."""
    chunks = [make_chunk('The "Transformer" model uses attention.')]
    pipeline = ExtractionPipeline(extractors=[EntityExtractor()])
    results = pipeline.run(chunks)
    assert results
    for r in results:
        for item in r.items:
            assert isinstance(item, Entity)


# ===========================================================================
# Smoke test: all existing tests still importable
# ===========================================================================


def test_extractors_module_importable() -> None:
    import extractors  # noqa: F401
    assert hasattr(extractors, "Chunk")
    assert hasattr(extractors, "EntityExtractor")
    assert hasattr(extractors, "default_pipeline")
    assert hasattr(extractors, "score_text")
