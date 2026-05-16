"""
Phase 8 — Probabilistic Reasoning Layer tests.

Coverage
--------
Models:
  - Evidence defaults (polarity, source_reliability)
  - Claim defaults
  - Hypothesis defaults (status, confidence)
  - Contradiction defaults
  - ProbabilisticAnalogy defaults

Confidence (reasoning/confidence.py):
  - effective_confidence: full reliability, zero reliability, half reliability
  - weight_by_reliability: empty list, single item, weighted average
  - combine_independent: empty list, single, two items (noisy-OR formula)
  - decay_with_distance: zero hops, several hops, clamp to 0
  - propagate_confidence: empty → 0.5; only for; only against; both; unreliable source

Aggregation (reasoning/aggregation.py):
  - aggregate_evidence: empty raises ValueError; single item; weighted; polarity majority; provenance recorded
  - bayesian_update: strong likelihood → high posterior; equal likelihoods → no change; zero denominator
  - dempster_combine: combining with vacuous mass; identical beliefs; total conflict → uniform
  - murphy_average: single mass function; two identical; raises on empty

Contradiction (reasoning/contradiction.py):
  - detect_contradiction: identical hypotheses → None; strongly opposing → Contradiction;
    low gap → None; shared evidence conflict; severity clamped
  - track_contradictions: empty list; no contradictions; multiple detected; sorted by severity
  - resolve_contradiction: confidence strategy; evidence_count strategy; reliability strategy;
    missing hypothesis → None; unknown strategy raises

Hypotheses (reasoning/hypotheses.py):
  - update_hypothesis: add for-evidence increases confidence; add against-evidence decreases;
    status → "supported" when conf ≥ 0.70; status → "refuted" when conf ≤ 0.30;
    contested when both sides; original not mutated
  - rank_hypotheses: descending order; empty list
  - select_best_hypothesis: returns max confidence; empty list → None
  - merge_hypotheses: accumulates evidence; confidence recomputed; explanation in properties
  - make_probabilistic_analogy: confidence = similarity × ev_confidence; no evidence fallback;
    analogy_id deterministic

Integration:
  - Full pipeline: evidence → contradiction tracking → resolution
  - Probabilistic analogy with evidence support
"""

from __future__ import annotations

import pytest

from reasoning import (
    Claim,
    Contradiction,
    Evidence,
    Hypothesis,
    ProbabilisticAnalogy,
    ReasoningEngine,
    ReasoningError,
    aggregate_evidence,
    bayesian_update,
    combine_independent,
    decay_with_distance,
    dempster_combine,
    detect_contradiction,
    effective_confidence,
    make_probabilistic_analogy,
    merge_hypotheses,
    murphy_average,
    propagate_confidence,
    rank_hypotheses,
    resolve_contradiction,
    select_best_hypothesis,
    track_contradictions,
    update_hypothesis,
    weight_by_reliability,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ev(
    eid: str,
    confidence: float,
    polarity: str = "for",
    reliability: float = 1.0,
    claim: str = "the sky is blue",
    source: str = "src1",
) -> Evidence:
    return Evidence(
        evidence_id=eid,
        source_id=source,
        claim=claim,
        confidence=confidence,
        source_reliability=reliability,
        polarity=polarity,
    )


def hyp(
    hid: str,
    statement: str = "H",
    confidence: float = 0.5,
    for_evs: list[Evidence] | None = None,
    against_evs: list[Evidence] | None = None,
) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hid,
        statement=statement,
        confidence=confidence,
        evidence_for=for_evs or [],
        evidence_against=against_evs or [],
    )


# ===========================================================================
# Data model defaults
# ===========================================================================


def test_evidence_defaults() -> None:
    e = Evidence(evidence_id="e1", source_id="s1", claim="C", confidence=0.8)
    assert e.polarity == "for"
    assert e.source_reliability == 1.0
    assert e.provenance == {}
    assert e.properties == {}


def test_claim_defaults() -> None:
    c = Claim(claim_id="c1", text="Something")
    assert c.confidence == 0.5
    assert c.source_id == ""
    assert c.provenance == {}


def test_hypothesis_defaults() -> None:
    h = Hypothesis(hypothesis_id="h1", statement="S")
    assert h.confidence == 0.5
    assert h.status == "open"
    assert h.evidence_for == []
    assert h.evidence_against == []


def test_contradiction_defaults() -> None:
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="a", hypothesis_id_b="b")
    assert c.conflict_type == "direct"
    assert c.severity == 1.0
    assert c.explanation == ""


def test_probabilistic_analogy_defaults() -> None:
    a = ProbabilisticAnalogy(analogy_id="a1", source_id="s", target_id="t")
    assert a.structural_similarity == 0.0
    assert a.confidence == 0.0
    assert a.evidence == []
    assert a.explanation == ""


# ===========================================================================
# effective_confidence
# ===========================================================================


def test_effective_confidence_full_reliability() -> None:
    e = ev("e1", 0.8, reliability=1.0)
    assert effective_confidence(e) == pytest.approx(0.8)


def test_effective_confidence_zero_reliability() -> None:
    e = ev("e1", 0.9, reliability=0.0)
    assert effective_confidence(e) == pytest.approx(0.5)


def test_effective_confidence_half_reliability() -> None:
    e = ev("e1", 1.0, reliability=0.5)
    # 0.5 + (1.0 - 0.5) * 0.5 = 0.75
    assert effective_confidence(e) == pytest.approx(0.75)


def test_effective_confidence_clamps_inputs() -> None:
    e = ev("e1", 1.5, reliability=2.0)
    result = effective_confidence(e)
    assert 0.0 <= result <= 1.0


# ===========================================================================
# weight_by_reliability
# ===========================================================================


def test_weight_by_reliability_empty() -> None:
    assert weight_by_reliability([]) == pytest.approx(0.5)


def test_weight_by_reliability_single_full() -> None:
    assert weight_by_reliability([ev("e1", 0.7)]) == pytest.approx(0.7)


def test_weight_by_reliability_weighted_average() -> None:
    # Two sources: conf=0.8 w=1.0, conf=0.2 w=0.5 → (0.8+0.1)/1.5 = 0.6
    result = weight_by_reliability([ev("e1", 0.8, reliability=1.0),
                                     ev("e2", 0.2, reliability=0.5)])
    assert result == pytest.approx(0.6)


def test_weight_by_reliability_zero_weights() -> None:
    result = weight_by_reliability([ev("e1", 0.9, reliability=0.0)])
    assert result == pytest.approx(0.5)


# ===========================================================================
# combine_independent
# ===========================================================================


def test_combine_independent_empty() -> None:
    assert combine_independent([]) == pytest.approx(0.0)


def test_combine_independent_single() -> None:
    assert combine_independent([0.7]) == pytest.approx(0.7)


def test_combine_independent_two() -> None:
    # 1 - (1-0.5)*(1-0.5) = 1 - 0.25 = 0.75
    assert combine_independent([0.5, 0.5]) == pytest.approx(0.75)


def test_combine_independent_certainty() -> None:
    assert combine_independent([1.0, 0.5]) == pytest.approx(1.0)


def test_combine_independent_clamps() -> None:
    result = combine_independent([1.5, 0.5])
    assert 0.0 <= result <= 1.0


# ===========================================================================
# decay_with_distance
# ===========================================================================


def test_decay_zero_hops() -> None:
    assert decay_with_distance(0.9, 0) == pytest.approx(0.9)


def test_decay_one_hop() -> None:
    assert decay_with_distance(1.0, 1, decay=0.9) == pytest.approx(0.9)


def test_decay_multiple_hops() -> None:
    assert decay_with_distance(1.0, 3, decay=0.5) == pytest.approx(0.125)


def test_decay_clamps_to_zero() -> None:
    result = decay_with_distance(0.001, 100, decay=0.5)
    assert result == pytest.approx(0.0)


def test_decay_negative_hops_treated_as_zero() -> None:
    assert decay_with_distance(0.8, -5) == pytest.approx(0.8)


# ===========================================================================
# propagate_confidence
# ===========================================================================


def test_propagate_empty_returns_half() -> None:
    assert propagate_confidence([]) == pytest.approx(0.5)


def test_propagate_only_for() -> None:
    result = propagate_confidence([ev("e1", 0.8)])
    assert result > 0.5


def test_propagate_only_against() -> None:
    result = propagate_confidence([ev("e1", 0.9, polarity="against")])
    assert result < 0.5


def test_propagate_for_and_against_reduces_confidence() -> None:
    only_for = propagate_confidence([ev("e1", 0.8)])
    both = propagate_confidence([ev("e1", 0.8), ev("e2", 0.7, polarity="against")])
    assert both < only_for


def test_propagate_unreliable_source() -> None:
    reliable = propagate_confidence([ev("e1", 0.9, reliability=1.0)])
    unreliable = propagate_confidence([ev("e1", 0.9, reliability=0.1)])
    assert reliable > unreliable


def test_propagate_multiple_for_increases_confidence() -> None:
    single = propagate_confidence([ev("e1", 0.6)])
    multiple = propagate_confidence([ev("e1", 0.6), ev("e2", 0.6)])
    assert multiple > single


# ===========================================================================
# aggregate_evidence
# ===========================================================================


def test_aggregate_empty_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_evidence([])


def test_aggregate_single_item() -> None:
    e = ev("e1", 0.8)
    result = aggregate_evidence([e])
    assert result.confidence == pytest.approx(0.8)
    assert result.polarity == "for"


def test_aggregate_weighted_average() -> None:
    e1 = ev("e1", 1.0, reliability=1.0)
    e2 = ev("e2", 0.0, reliability=1.0)
    result = aggregate_evidence([e1, e2])
    assert result.confidence == pytest.approx(0.5)


def test_aggregate_explicit_weights() -> None:
    e1 = ev("e1", 0.8)
    e2 = ev("e2", 0.2)
    # weights: 3 and 1 → (0.8*3 + 0.2*1) / 4 = 0.65
    result = aggregate_evidence([e1, e2], weights=[3.0, 1.0])
    assert result.confidence == pytest.approx(0.65)


def test_aggregate_polarity_majority() -> None:
    evs = [ev(f"e{i}", 0.7, polarity="against") for i in range(3)] + [ev("e4", 0.7)]
    result = aggregate_evidence(evs)
    assert result.polarity == "against"


def test_aggregate_provenance_recorded() -> None:
    e1 = ev("alpha", 0.6)
    e2 = ev("beta", 0.4)
    result = aggregate_evidence([e1, e2])
    assert "alpha" in result.provenance["aggregated_from"]
    assert "beta" in result.provenance["aggregated_from"]


# ===========================================================================
# bayesian_update
# ===========================================================================


def test_bayesian_strong_evidence_raises_posterior() -> None:
    posterior = bayesian_update(prior=0.5, likelihood_given_true=0.9, likelihood_given_false=0.1)
    assert posterior > 0.5


def test_bayesian_equal_likelihoods_no_change() -> None:
    posterior = bayesian_update(prior=0.3, likelihood_given_true=0.5, likelihood_given_false=0.5)
    assert posterior == pytest.approx(0.3)


def test_bayesian_zero_denominator() -> None:
    # prior=0, lh_true=0 → denominator=0 → returns prior
    result = bayesian_update(prior=0.0, likelihood_given_true=0.0, likelihood_given_false=0.0)
    assert result == pytest.approx(0.0)


def test_bayesian_certain_evidence() -> None:
    posterior = bayesian_update(prior=0.5, likelihood_given_true=1.0, likelihood_given_false=0.0)
    assert posterior == pytest.approx(1.0)


# ===========================================================================
# dempster_combine
# ===========================================================================


def test_dempster_combine_with_vacuous() -> None:
    """Combining any belief with the vacuous mass leaves it unchanged."""
    m = {"T": 0.7, "F": 0.2, "Theta": 0.1}
    vacuous = {"Theta": 1.0}
    result = dempster_combine(m, vacuous)
    assert result["T"] == pytest.approx(0.7)
    assert result["F"] == pytest.approx(0.2)


def test_dempster_combine_identical_beliefs() -> None:
    m = {"T": 0.8, "F": 0.0, "Theta": 0.2}
    result = dempster_combine(m, m)
    assert result["T"] > 0.8  # reinforcement


def test_dempster_total_conflict_returns_uniform() -> None:
    m1 = {"T": 1.0}
    m2 = {"F": 1.0}
    result = dempster_combine(m1, m2)
    assert result["T"] == pytest.approx(1 / 3)
    assert result["F"] == pytest.approx(1 / 3)
    assert result["Theta"] == pytest.approx(1 / 3)


def test_dempster_result_sums_to_one() -> None:
    m1 = {"T": 0.6, "Theta": 0.4}
    m2 = {"F": 0.3, "Theta": 0.7}
    result = dempster_combine(m1, m2)
    assert sum(result.values()) == pytest.approx(1.0)


# ===========================================================================
# murphy_average
# ===========================================================================


def test_murphy_average_empty_raises() -> None:
    with pytest.raises(ValueError):
        murphy_average([])


def test_murphy_average_single() -> None:
    m = {"T": 0.7, "F": 0.1, "Theta": 0.2}
    result = murphy_average([m])
    assert result["T"] == pytest.approx(0.7, abs=1e-6)


def test_murphy_average_two_identical() -> None:
    m = {"T": 0.8, "F": 0.0, "Theta": 0.2}
    result = murphy_average([m, m])
    assert result["T"] > 0.8  # reinforcement through combination


# ===========================================================================
# detect_contradiction
# ===========================================================================


def test_detect_contradiction_identical() -> None:
    h = hyp("h1", confidence=0.7)
    assert detect_contradiction(h, h) is None


def test_detect_contradiction_opposing_confidence() -> None:
    h1 = hyp("h1", "Rain tomorrow", confidence=0.9)
    h2 = hyp("h2", "No rain tomorrow", confidence=0.1)
    c = detect_contradiction(h1, h2)
    assert c is not None
    assert c.conflict_type == "direct"


def test_detect_contradiction_small_gap_no_conflict() -> None:
    h1 = hyp("h1", confidence=0.6)
    h2 = hyp("h2", confidence=0.55)
    assert detect_contradiction(h1, h2) is None


def test_detect_contradiction_shared_evidence() -> None:
    shared_ev = ev("shared", 0.8)
    h1 = hyp("h1", for_evs=[shared_ev])
    h2 = hyp("h2", against_evs=[shared_ev])
    c = detect_contradiction(h1, h2)
    assert c is not None
    assert c.conflict_type == "partial"


def test_detect_contradiction_severity_clamped() -> None:
    h1 = hyp("h1", confidence=1.0)
    h2 = hyp("h2", confidence=0.0)
    c = detect_contradiction(h1, h2)
    assert c is not None
    assert 0.0 <= c.severity <= 1.0


def test_detect_contradiction_explanation_contains_statements() -> None:
    h1 = hyp("h1", "Hot day", confidence=0.9)
    h2 = hyp("h2", "Cold day", confidence=0.1)
    c = detect_contradiction(h1, h2)
    assert c is not None
    assert "Hot day" in c.explanation
    assert "Cold day" in c.explanation


# ===========================================================================
# track_contradictions
# ===========================================================================


def test_track_empty_list() -> None:
    assert track_contradictions([]) == []


def test_track_no_contradictions() -> None:
    hs = [hyp(f"h{i}", confidence=0.5) for i in range(3)]
    assert track_contradictions(hs) == []


def test_track_detects_multiple() -> None:
    h1 = hyp("h1", confidence=0.9)
    h2 = hyp("h2", confidence=0.05)
    h3 = hyp("h3", confidence=0.85)
    h4 = hyp("h4", confidence=0.05)
    results = track_contradictions([h1, h2, h3, h4])
    assert len(results) >= 2


def test_track_sorted_by_severity() -> None:
    h1 = hyp("h1", confidence=1.0)
    h2 = hyp("h2", confidence=0.0)
    h3 = hyp("h3", confidence=0.75)
    h4 = hyp("h4", confidence=0.1)
    results = track_contradictions([h1, h2, h3, h4])
    if len(results) >= 2:
        assert results[0].severity >= results[1].severity


# ===========================================================================
# resolve_contradiction
# ===========================================================================


def test_resolve_confidence_strategy() -> None:
    h1 = hyp("h1", confidence=0.9)
    h2 = hyp("h2", confidence=0.1)
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="h1", hypothesis_id_b="h2")
    result = resolve_contradiction(c, {"h1": h1, "h2": h2}, strategy="confidence")
    assert result is not None
    assert result.hypothesis_id == "h1"


def test_resolve_evidence_count_strategy() -> None:
    h1 = hyp("h1", for_evs=[ev("e1", 0.8), ev("e2", 0.7)])
    h2 = hyp("h2", for_evs=[ev("e3", 0.8)])
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="h1", hypothesis_id_b="h2")
    result = resolve_contradiction(c, {"h1": h1, "h2": h2}, strategy="evidence_count")
    assert result is not None
    assert result.hypothesis_id == "h1"


def test_resolve_reliability_strategy() -> None:
    h1 = hyp("h1", for_evs=[ev("e1", 0.8, reliability=0.9)])
    h2 = hyp("h2", for_evs=[ev("e2", 0.8, reliability=0.3)])
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="h1", hypothesis_id_b="h2")
    result = resolve_contradiction(c, {"h1": h1, "h2": h2}, strategy="reliability")
    assert result is not None
    assert result.hypothesis_id == "h1"


def test_resolve_missing_hypothesis_returns_none() -> None:
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="ghost", hypothesis_id_b="h2")
    result = resolve_contradiction(c, {})
    assert result is None


def test_resolve_unknown_strategy_raises() -> None:
    h1 = hyp("h1")
    h2 = hyp("h2")
    c = Contradiction(contradiction_id="c1", hypothesis_id_a="h1", hypothesis_id_b="h2")
    with pytest.raises(ValueError):
        resolve_contradiction(c, {"h1": h1, "h2": h2}, strategy="magic")


# ===========================================================================
# update_hypothesis
# ===========================================================================


def test_update_hypothesis_for_increases_confidence() -> None:
    h = hyp("h1", confidence=0.5)
    updated = update_hypothesis(h, ev("e_new", 0.9))
    assert updated.confidence > 0.5


def test_update_hypothesis_against_decreases_confidence() -> None:
    h = hyp("h1", confidence=0.5)
    updated = update_hypothesis(h, ev("e_new", 0.9, polarity="against"))
    assert updated.confidence < 0.5


def test_update_hypothesis_supported_status() -> None:
    h = hyp("h1", confidence=0.5)
    updated = update_hypothesis(h, ev("e_strong", 0.99))
    assert updated.status == "supported"


def test_update_hypothesis_refuted_status() -> None:
    h = hyp("h1", confidence=0.5, for_evs=[])
    updated = update_hypothesis(h, ev("e_strong", 0.99, polarity="against"))
    assert updated.status == "refuted"


def test_update_hypothesis_contested_when_both_sides() -> None:
    h = hyp("h1", for_evs=[ev("e1", 0.7)])
    updated = update_hypothesis(h, ev("e2", 0.6, polarity="against"))
    assert updated.status == "contested"


def test_update_hypothesis_does_not_mutate_original() -> None:
    h = hyp("h1", confidence=0.5)
    _ = update_hypothesis(h, ev("e1", 0.9))
    assert h.confidence == 0.5
    assert h.evidence_for == []


def test_update_hypothesis_evidence_appended() -> None:
    h = hyp("h1")
    updated = update_hypothesis(h, ev("e_new", 0.8))
    assert any(e.evidence_id == "e_new" for e in updated.evidence_for)


# ===========================================================================
# rank_hypotheses / select_best_hypothesis
# ===========================================================================


def test_rank_hypotheses_descending_order() -> None:
    hs = [hyp("h1", confidence=0.4), hyp("h2", confidence=0.9), hyp("h3", confidence=0.6)]
    ranked = rank_hypotheses(hs)
    assert ranked[0].confidence >= ranked[1].confidence >= ranked[2].confidence


def test_rank_empty_list() -> None:
    assert rank_hypotheses([]) == []


def test_select_best_returns_max() -> None:
    hs = [hyp("h1", confidence=0.3), hyp("h2", confidence=0.8), hyp("h3", confidence=0.5)]
    best = select_best_hypothesis(hs)
    assert best is not None
    assert best.hypothesis_id == "h2"


def test_select_best_empty_returns_none() -> None:
    assert select_best_hypothesis([]) is None


# ===========================================================================
# merge_hypotheses
# ===========================================================================


def test_merge_accumulates_evidence() -> None:
    h1 = hyp("h1", for_evs=[ev("e1", 0.8)])
    h2 = hyp("h2", for_evs=[ev("e2", 0.7)])
    merged = merge_hypotheses(h1, h2)
    assert len(merged.evidence_for) == 2


def test_merge_confidence_recomputed() -> None:
    h1 = hyp("h1", for_evs=[ev("e1", 0.8)])
    h2 = hyp("h2", for_evs=[ev("e2", 0.8)])
    merged = merge_hypotheses(h1, h2)
    solo = update_hypothesis(hyp("base"), ev("e1", 0.8))
    assert merged.confidence >= solo.confidence


def test_merge_explanation_in_properties() -> None:
    h1 = hyp("h1")
    h2 = hyp("h2")
    merged = merge_hypotheses(h1, h2, explanation="compatible domains")
    assert merged.properties.get("merge_explanation") == "compatible domains"


def test_merge_inherits_base_statement() -> None:
    h1 = hyp("h1", statement="Life exists on Mars")
    h2 = hyp("h2", statement="Something else")
    merged = merge_hypotheses(h1, h2)
    assert merged.statement == "Life exists on Mars"


def test_merge_does_not_mutate_inputs() -> None:
    h1 = hyp("h1")
    h2 = hyp("h2")
    _ = merge_hypotheses(h1, h2)
    assert h1.evidence_for == []
    assert h2.evidence_for == []


# ===========================================================================
# make_probabilistic_analogy
# ===========================================================================


def test_make_analogy_confidence_product() -> None:
    evidence = [ev("e1", 0.9)]
    analogy = make_probabilistic_analogy("src", "tgt", 0.8, evidence)
    # confidence = 0.8 * propagate_confidence([ev(0.9)])
    assert analogy.confidence > 0.0
    assert analogy.confidence <= 0.8


def test_make_analogy_no_evidence_falls_back_to_similarity() -> None:
    analogy = make_probabilistic_analogy("s", "t", 0.6, [])
    # confidence = similarity * similarity (ev_confidence defaults to similarity)
    assert analogy.confidence == pytest.approx(0.6 * 0.6)


def test_make_analogy_deterministic_id() -> None:
    a1 = make_probabilistic_analogy("s", "t", 0.5, [])
    a2 = make_probabilistic_analogy("s", "t", 0.5, [])
    assert a1.analogy_id == a2.analogy_id


def test_make_analogy_stores_evidence() -> None:
    e = ev("e1", 0.7)
    analogy = make_probabilistic_analogy("s", "t", 0.5, [e])
    assert len(analogy.evidence) == 1
    assert analogy.evidence[0].evidence_id == "e1"


def test_make_analogy_clamps_similarity() -> None:
    analogy = make_probabilistic_analogy("s", "t", 1.5, [])
    assert analogy.structural_similarity == pytest.approx(1.0)


# ===========================================================================
# ReasoningEngine protocol
# ===========================================================================


def test_reasoning_engine_protocol_is_runtime_checkable() -> None:
    # Any class that structurally matches is accepted by isinstance
    class FakeEngine:
        def propagate_confidence(self, evidence):
            return 0.5

        def resolve_conflicts(self, hypotheses):
            return hypotheses[0]

        def aggregate_evidence(self, evidence, weights=None):
            return evidence[0]

        def track_contradiction(self, h1, h2):
            return {}

    assert isinstance(FakeEngine(), ReasoningEngine)


def test_reasoning_error_is_exception() -> None:
    with pytest.raises(ReasoningError):
        raise ReasoningError("test error")


# ===========================================================================
# Integration — full evidence → contradiction → resolution pipeline
# ===========================================================================


def test_integration_evidence_to_resolution() -> None:
    """
    Scenario: two scientists hold competing hypotheses about a drug's efficacy.
    Three pieces of evidence support Hypothesis A; one weak piece supports B.
    After propagation, A wins.
    """
    ev_a1 = ev("a1", 0.85, polarity="for", claim="drug is effective", source="trial1")
    ev_a2 = ev("a2", 0.78, polarity="for", claim="drug is effective", source="trial2")
    ev_a3 = ev("a3", 0.72, polarity="for", claim="drug is effective", source="trial3")

    ev_b1 = ev("b1", 0.20, polarity="for", claim="drug is ineffective", source="trial4")

    # Build hypotheses with pre-set confidence for contradiction detection
    conf_a = propagate_confidence([ev_a1, ev_a2, ev_a3])
    conf_b = propagate_confidence([ev_b1])

    h_a = Hypothesis(
        hypothesis_id="ha",
        statement="Drug is effective",
        evidence_for=[ev_a1, ev_a2, ev_a3],
        confidence=conf_a,
        status="supported" if conf_a >= 0.7 else "open",
    )
    h_b = Hypothesis(
        hypothesis_id="hb",
        statement="Drug is ineffective",
        evidence_for=[ev_b1],
        confidence=conf_b,
        status="open",
    )

    contradictions = track_contradictions([h_a, h_b])
    assert len(contradictions) >= 1

    winner = resolve_contradiction(
        contradictions[0], {"ha": h_a, "hb": h_b}, strategy="confidence"
    )
    assert winner is not None
    assert winner.hypothesis_id == "ha"


def test_integration_probabilistic_analogy_pipeline() -> None:
    """
    Scenario: analogy between epidemiology and network failure propagation.
    Structural similarity is high; evidence further supports it.
    """
    ev1 = ev("anev1", 0.8, polarity="for", claim="epidemic ↔ network cascade")
    ev2 = ev("anev2", 0.75, polarity="for", claim="epidemic ↔ network cascade")

    analogy = make_probabilistic_analogy(
        source_id="epidemic_model",
        target_id="network_failure_model",
        structural_similarity=0.85,
        evidence=[ev1, ev2],
        explanation="Both exhibit exponential spread from initial seed nodes.",
    )

    assert analogy.confidence > 0.5
    assert analogy.structural_similarity == pytest.approx(0.85)
    assert "exponential" in analogy.explanation
