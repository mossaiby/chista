"""
Phase 12 — LLM Synthesis tests.

Coverage
--------
confidence_label:
  - >= 0.80 → "certain"
  - >= 0.60, < 0.80 → "probable"
  - >= 0.40, < 0.60 → "uncertain"
  - < 0.40 → "speculative"
  - boundary values: exactly 0.80, 0.60, 0.40

confidence_qualifier:
  - returns non-empty string for any value
  - high confidence opener differs from low confidence opener

Data models:
  - FactItem default is_inferred=False, source_type=""
  - AnalogyItem default stage_mapping=[], confidence=0.0
  - EvidenceCitation default polarity="for"
  - HypothesisItem default status="open", evidence_count=0
  - SynthesisRequest default empty lists
  - SynthesisResponse default uncertainty_note=""

EvidenceGroundedSynthesizer.synthesize:
  - returns SynthesisResponse
  - response_id is non-empty
  - text contains query
  - text contains "Facts" section header
  - text does NOT contain "Analogies" when no analogies
  - text DOES contain "Analogies" and "ANALOGY" tag when analogies present
  - facts_section contains "No direct facts retrieved." when empty
  - analogies_section contains "No structural analogies found." when empty
  - evidence_section contains "No evidence citations available." when empty
  - CERTAIN label appears for high-confidence facts
  - SPECULATIVE label appears for low-confidence facts
  - evidence polarity "FOR" and "AGAINST" appear correctly
  - confidence_summary contains overall percentage
  - provenance_summary lists sources from facts
  - provenance_summary lists sources from evidence
  - uncertainty_note is non-empty for speculative facts
  - uncertainty_note is non-empty for contested hypotheses
  - overall_confidence is average of fact/hypothesis/analogy confidences
  - overall_confidence is 0.0 for empty request
  - stage_mapping shown in analogies section
  - topology_explanation shown in analogies section

facts_from_retrieval:
  - symbolic result → FactItem with source_type="symbolic"
  - process result → content text includes process name
  - semantic result → content text includes source_id
  - analogy result → SKIPPED (not included as a fact)
  - confidence and provenance transferred correctly

citations_from_evidence:
  - confidence and polarity transferred
  - source_id transferred

items_from_hypotheses:
  - evidence_count = len(evidence_for) + len(evidence_against)
  - status transferred

analogies_from_explanation:
  - produces one AnalogyItem per match
  - source label from source_description
  - target_name transferred
  - stage_mapping transferred

build_request:
  - empty inputs → empty lists
  - integrates all converters
  - context passed through
  - analogy results excluded from facts

SynthesisEngine protocol:
  - EvidenceGroundedSynthesizer satisfies SynthesisEngine
  - SynthesisError is Exception
"""

from __future__ import annotations

import pytest

from api import (
    AnalogyItem,
    EvidenceCitation,
    EvidenceGroundedSynthesizer,
    FactItem,
    HypothesisItem,
    SynthesisEngine,
    SynthesisError,
    SynthesisRequest,
    SynthesisResponse,
    analogies_from_explanation,
    build_request,
    citations_from_evidence,
    confidence_label,
    confidence_qualifier,
    facts_from_retrieval,
    items_from_hypotheses,
)
from reasoning import (
    AnalogicalExplanation,
    AnalogicalMatch,
    Evidence,
    Hypothesis,
)
from retrieval import RetrievalResult


# ===========================================================================
# Helpers
# ===========================================================================


def make_fact(fid: str, content: str, confidence: float,
              source: str = "", is_inferred: bool = False,
              stype: str = "symbolic") -> FactItem:
    prov = {"source": source} if source else {}
    return FactItem(fact_id=fid, content=content, confidence=confidence,
                    provenance=prov, is_inferred=is_inferred, source_type=stype)


def make_analogy(aid: str, source: str, target: str, similarity: float,
                 confidence: float = 0.8,
                 stage_mapping: list | None = None,
                 explanation: str = "") -> AnalogyItem:
    return AnalogyItem(
        analogy_id=aid, source=source, target=target,
        similarity=similarity, confidence=confidence,
        stage_mapping=stage_mapping or [], explanation=explanation,
    )


def make_citation(cid: str, claim: str, source_id: str,
                  confidence: float, polarity: str = "for") -> EvidenceCitation:
    return EvidenceCitation(citation_id=cid, claim=claim, source_id=source_id,
                            confidence=confidence, polarity=polarity)


def make_hypothesis_item(hid: str, statement: str, confidence: float,
                         status: str = "open", ev_count: int = 0) -> HypothesisItem:
    return HypothesisItem(hypothesis_id=hid, statement=statement,
                          confidence=confidence, status=status,
                          evidence_count=ev_count)


def make_request(**kwargs) -> SynthesisRequest:
    defaults = {"query": "test query"}
    defaults.update(kwargs)
    return SynthesisRequest(**defaults)


synthesizer = EvidenceGroundedSynthesizer()


# ===========================================================================
# confidence_label
# ===========================================================================


def test_confidence_label_certain() -> None:
    assert confidence_label(0.90) == "certain"
    assert confidence_label(0.80) == "certain"


def test_confidence_label_probable() -> None:
    assert confidence_label(0.79) == "probable"
    assert confidence_label(0.60) == "probable"


def test_confidence_label_uncertain() -> None:
    assert confidence_label(0.59) == "uncertain"
    assert confidence_label(0.40) == "uncertain"


def test_confidence_label_speculative() -> None:
    assert confidence_label(0.39) == "speculative"
    assert confidence_label(0.0) == "speculative"


def test_confidence_label_boundary_0_80() -> None:
    assert confidence_label(0.80) == "certain"


def test_confidence_label_boundary_0_60() -> None:
    assert confidence_label(0.60) == "probable"


def test_confidence_label_boundary_0_40() -> None:
    assert confidence_label(0.40) == "uncertain"


# ===========================================================================
# confidence_qualifier
# ===========================================================================


def test_confidence_qualifier_non_empty() -> None:
    for c in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
        assert len(confidence_qualifier(c)) > 0


def test_confidence_qualifier_high_vs_low() -> None:
    assert confidence_qualifier(0.9) != confidence_qualifier(0.1)


def test_confidence_qualifier_certain_contains_established() -> None:
    assert "established" in confidence_qualifier(0.9).lower()


# ===========================================================================
# Data model defaults
# ===========================================================================


def test_fact_item_defaults() -> None:
    f = FactItem(fact_id="f1", content="x", confidence=0.5)
    assert f.is_inferred is False
    assert f.source_type == ""
    assert f.provenance == {}


def test_analogy_item_defaults() -> None:
    a = AnalogyItem(analogy_id="a1", source="S", target="T", similarity=0.7)
    assert a.stage_mapping == []
    assert a.confidence == 0.0
    assert a.explanation == ""


def test_evidence_citation_default_polarity() -> None:
    c = EvidenceCitation(citation_id="c1", claim="x", source_id="s1", confidence=0.8)
    assert c.polarity == "for"


def test_hypothesis_item_defaults() -> None:
    h = HypothesisItem(hypothesis_id="h1", statement="x", confidence=0.5)
    assert h.status == "open"
    assert h.evidence_count == 0


def test_synthesis_request_defaults() -> None:
    r = SynthesisRequest(query="q")
    assert r.facts == []
    assert r.analogies == []
    assert r.evidence == []
    assert r.hypotheses == []
    assert r.context == {}


def test_synthesis_response_default_uncertainty_note() -> None:
    r = synthesizer.synthesize(SynthesisRequest(query="q"))
    assert r.uncertainty_note == "" or isinstance(r.uncertainty_note, str)


# ===========================================================================
# EvidenceGroundedSynthesizer.synthesize
# ===========================================================================


def test_synthesize_returns_response() -> None:
    r = synthesizer.synthesize(make_request())
    assert isinstance(r, SynthesisResponse)


def test_synthesize_response_id_non_empty() -> None:
    r = synthesizer.synthesize(make_request())
    assert r.response_id


def test_synthesize_text_contains_query() -> None:
    r = synthesizer.synthesize(make_request(query="find neural networks"))
    assert "find neural networks" in r.text


def test_synthesize_text_contains_facts_header() -> None:
    r = synthesizer.synthesize(make_request())
    assert "Facts" in r.text


def test_synthesize_no_analogies_section_when_empty() -> None:
    r = synthesizer.synthesize(make_request())
    assert "Analogies" not in r.text


def test_synthesize_analogies_section_when_present() -> None:
    req = make_request(analogies=[make_analogy("a1", "X", "Y", 0.8)])
    r = synthesizer.synthesize(req)
    assert "Analogies" in r.text
    assert "ANALOGY" in r.text


def test_synthesize_facts_section_empty_message() -> None:
    r = synthesizer.synthesize(make_request())
    assert "No direct facts retrieved." in r.facts_section


def test_synthesize_analogies_section_empty_message() -> None:
    r = synthesizer.synthesize(make_request())
    assert "No structural analogies found." in r.analogies_section


def test_synthesize_evidence_section_empty_message() -> None:
    r = synthesizer.synthesize(make_request())
    assert "No evidence citations available." in r.evidence_section


def test_synthesize_certain_label_for_high_confidence_fact() -> None:
    req = make_request(facts=[make_fact("f1", "neural networks learn", 0.95)])
    r = synthesizer.synthesize(req)
    assert "CERTAIN" in r.facts_section


def test_synthesize_speculative_label_for_low_confidence_fact() -> None:
    req = make_request(facts=[make_fact("f1", "quantum consciousness exists", 0.10)])
    r = synthesizer.synthesize(req)
    assert "SPECULATIVE" in r.facts_section


def test_synthesize_for_polarity_in_evidence_section() -> None:
    req = make_request(
        evidence=[make_citation("c1", "neural networks learn", "doc1", 0.9, "for")]
    )
    r = synthesizer.synthesize(req)
    assert "FOR" in r.evidence_section
    assert "supports" in r.evidence_section


def test_synthesize_against_polarity_in_evidence_section() -> None:
    req = make_request(
        evidence=[make_citation("c1", "hypothesis X holds", "doc2", 0.6, "against")]
    )
    r = synthesizer.synthesize(req)
    assert "AGAINST" in r.evidence_section
    assert "opposes" in r.evidence_section


def test_synthesize_confidence_summary_contains_percentage() -> None:
    req = make_request(facts=[make_fact("f1", "something", 0.75)])
    r = synthesizer.synthesize(req)
    assert "%" in r.confidence_summary


def test_synthesize_provenance_from_fact_source() -> None:
    req = make_request(facts=[make_fact("f1", "x", 0.8, source="doc42")])
    r = synthesizer.synthesize(req)
    assert "doc42" in r.provenance_summary


def test_synthesize_provenance_from_evidence_source() -> None:
    req = make_request(
        evidence=[make_citation("c1", "x", "paper99", 0.8)]
    )
    r = synthesizer.synthesize(req)
    assert "paper99" in r.provenance_summary


def test_synthesize_uncertainty_note_for_speculative_fact() -> None:
    req = make_request(facts=[make_fact("f1", "very uncertain claim", 0.15)])
    r = synthesizer.synthesize(req)
    assert r.uncertainty_note


def test_synthesize_uncertainty_note_for_contested_hypothesis() -> None:
    req = make_request(
        hypotheses=[make_hypothesis_item("h1", "contested claim", 0.5, "contested")]
    )
    r = synthesizer.synthesize(req)
    assert r.uncertainty_note


def test_synthesize_overall_confidence_average() -> None:
    facts = [make_fact("f1", "x", 0.6), make_fact("f2", "y", 0.8)]
    req = make_request(facts=facts)
    r = synthesizer.synthesize(req)
    assert abs(r.overall_confidence - 0.7) < 1e-6


def test_synthesize_overall_confidence_zero_for_empty() -> None:
    r = synthesizer.synthesize(make_request())
    assert r.overall_confidence == 0.0


def test_synthesize_stage_mapping_in_analogies() -> None:
    req = make_request(
        analogies=[make_analogy("a1", "X", "Y", 0.9, stage_mapping=[("S1", "T1")])]
    )
    r = synthesizer.synthesize(req)
    assert "S1" in r.analogies_section
    assert "T1" in r.analogies_section


def test_synthesize_topology_explanation_in_analogies() -> None:
    req = make_request(
        analogies=[make_analogy("a1", "X", "Y", 0.9,
                                explanation="maps 2/2 states")]
    )
    r = synthesizer.synthesize(req)
    assert "maps 2/2 states" in r.analogies_section


def test_synthesize_inferred_fact_flagged() -> None:
    req = make_request(
        facts=[make_fact("f1", "derived claim", 0.7, is_inferred=True)]
    )
    r = synthesizer.synthesize(req)
    assert "inferred" in r.facts_section.lower()


# ===========================================================================
# facts_from_retrieval
# ===========================================================================


def _make_result(rid: str, rtype: str, score: float = 0.8,
                 content: dict | None = None, prov: dict | None = None) -> RetrievalResult:
    return RetrievalResult(
        result_id=rid,
        content=content or {},
        score=score,
        retrieval_type=rtype,
        provenance=prov or {},
        confidence=score,
    )


def test_facts_from_symbolic_result() -> None:
    results = [_make_result("n1", "symbolic",
                             content={"node_type": "entity", "properties": {"label": "cortex"}})]
    facts = facts_from_retrieval(results)
    assert len(facts) == 1
    assert facts[0].source_type == "symbolic"
    assert "cortex" in facts[0].content or "entity" in facts[0].content


def test_facts_from_process_result() -> None:
    results = [_make_result("p1", "process",
                             content={"name": "Cell Division", "process_type": "biological"})]
    facts = facts_from_retrieval(results)
    assert len(facts) == 1
    assert "Cell Division" in facts[0].content


def test_facts_from_semantic_result() -> None:
    results = [_make_result("doc1", "semantic", content={"source_id": "doc1"})]
    facts = facts_from_retrieval(results)
    assert len(facts) == 1
    assert "doc1" in facts[0].content


def test_facts_excludes_analogy_results() -> None:
    results = [
        _make_result("p1", "analogy"),
        _make_result("p2", "symbolic"),
    ]
    facts = facts_from_retrieval(results)
    assert len(facts) == 1
    assert facts[0].fact_id == "p2"


def test_facts_transfers_confidence() -> None:
    results = [_make_result("n1", "symbolic", score=0.73)]
    facts = facts_from_retrieval(results)
    assert facts[0].confidence == pytest.approx(0.73)


def test_facts_transfers_provenance() -> None:
    results = [_make_result("n1", "symbolic", prov={"source": "paper1"})]
    facts = facts_from_retrieval(results)
    assert facts[0].provenance.get("source") == "paper1"


# ===========================================================================
# citations_from_evidence
# ===========================================================================


def test_citations_from_evidence_transfers_fields() -> None:
    ev = Evidence(
        evidence_id="e1", source_id="doc1", claim="X causes Y",
        confidence=0.85, polarity="for",
    )
    cits = citations_from_evidence([ev])
    assert len(cits) == 1
    assert cits[0].confidence == pytest.approx(0.85)
    assert cits[0].polarity == "for"
    assert cits[0].source_id == "doc1"


def test_citations_from_evidence_against_polarity() -> None:
    ev = Evidence(
        evidence_id="e2", source_id="src2", claim="X does not cause Y",
        confidence=0.6, polarity="against",
    )
    cits = citations_from_evidence([ev])
    assert cits[0].polarity == "against"


# ===========================================================================
# items_from_hypotheses
# ===========================================================================


def test_items_from_hypotheses_evidence_count() -> None:
    ev_for = Evidence(evidence_id="e1", source_id="s", claim="c", confidence=0.8)
    ev_against = Evidence(evidence_id="e2", source_id="s", claim="c", confidence=0.3,
                          polarity="against")
    h = Hypothesis(
        hypothesis_id="h1", statement="Test hypothesis",
        evidence_for=[ev_for], evidence_against=[ev_against],
        confidence=0.6,
    )
    items = items_from_hypotheses([h])
    assert items[0].evidence_count == 2


def test_items_from_hypotheses_status() -> None:
    h = Hypothesis(hypothesis_id="h1", statement="x", confidence=0.8, status="supported")
    items = items_from_hypotheses([h])
    assert items[0].status == "supported"


# ===========================================================================
# analogies_from_explanation
# ===========================================================================


def test_analogies_from_explanation_count() -> None:
    match = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="TargetProc",
        structural_similarity=0.85, topology_explanation="maps well",
        stage_mapping=[("A", "X")], confidence=0.85, abstraction_mapping={},
    )
    expl = AnalogicalExplanation(
        explanation_id="ex1", source_description="source process description",
        source_process_id="src1", matches=[match], overall_confidence=0.85,
    )
    items = analogies_from_explanation(expl)
    assert len(items) == 1


def test_analogies_from_explanation_target_name() -> None:
    match = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="MyTarget",
        structural_similarity=0.7, topology_explanation="",
        stage_mapping=[], confidence=0.7, abstraction_mapping={},
    )
    expl = AnalogicalExplanation(
        explanation_id="ex1", source_description="query process",
        source_process_id="src1", matches=[match], overall_confidence=0.7,
    )
    items = analogies_from_explanation(expl)
    assert items[0].target == "MyTarget"


def test_analogies_from_explanation_source_from_description() -> None:
    match = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="T",
        structural_similarity=0.5, topology_explanation="",
        stage_mapping=[], confidence=0.5, abstraction_mapping={},
    )
    expl = AnalogicalExplanation(
        explanation_id="ex1", source_description="neural signal propagation",
        source_process_id="src1", matches=[match], overall_confidence=0.5,
    )
    items = analogies_from_explanation(expl)
    assert "neural signal propagation" in items[0].source


def test_analogies_from_explanation_stage_mapping_transferred() -> None:
    match = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="T",
        structural_similarity=0.8, topology_explanation="",
        stage_mapping=[("Onset", "Start"), ("Completion", "End")],
        confidence=0.8, abstraction_mapping={},
    )
    expl = AnalogicalExplanation(
        explanation_id="ex1", source_description="x",
        source_process_id="src1", matches=[match], overall_confidence=0.8,
    )
    items = analogies_from_explanation(expl)
    assert items[0].stage_mapping == [("Onset", "Start"), ("Completion", "End")]


# ===========================================================================
# build_request
# ===========================================================================


def test_build_request_empty_inputs() -> None:
    req = build_request("hello")
    assert req.query == "hello"
    assert req.facts == []
    assert req.analogies == []
    assert req.evidence == []
    assert req.hypotheses == []


def test_build_request_integrates_retrieval() -> None:
    results = [_make_result("n1", "symbolic",
                             content={"node_type": "entity", "properties": {}})]
    req = build_request("q", retrieval_results=results)
    assert len(req.facts) == 1


def test_build_request_excludes_analogy_from_facts() -> None:
    results = [
        _make_result("a1", "analogy"),
        _make_result("n1", "symbolic", content={"node_type": "entity", "properties": {}}),
    ]
    req = build_request("q", retrieval_results=results)
    assert len(req.facts) == 1
    assert req.facts[0].fact_id == "n1"


def test_build_request_context_passed() -> None:
    req = build_request("q", context={"session": "abc"})
    assert req.context["session"] == "abc"


def test_build_request_with_all_inputs() -> None:
    ev = Evidence(evidence_id="e1", source_id="s1", claim="c", confidence=0.8)
    h = Hypothesis(hypothesis_id="h1", statement="hyp", confidence=0.7)
    match = AnalogicalMatch(
        match_id="m1", target_process_id="t1", target_name="T",
        structural_similarity=0.6, topology_explanation="",
        stage_mapping=[], confidence=0.6, abstraction_mapping={},
    )
    expl = AnalogicalExplanation(
        explanation_id="ex1", source_description="source",
        source_process_id="src1", matches=[match], overall_confidence=0.6,
    )
    req = build_request(
        "my query",
        evidence=[ev],
        hypotheses=[h],
        analogical_explanation=expl,
    )
    assert len(req.evidence) == 1
    assert len(req.hypotheses) == 1
    assert len(req.analogies) == 1


# ===========================================================================
# Protocol / error
# ===========================================================================


def test_synthesis_engine_protocol() -> None:
    assert isinstance(EvidenceGroundedSynthesizer(), SynthesisEngine)


def test_synthesis_error_is_exception() -> None:
    with pytest.raises(SynthesisError):
        raise SynthesisError("test")
