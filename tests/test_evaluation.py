"""
Phase 14 — Evaluation Framework tests.

Coverage
--------
Metric functions:
  precision_at_k:
    - perfect retrieval → 1.0
    - no relevant in top-K → 0.0
    - partial → correct fraction
    - k=0 → 0.0
    - empty retrieved → 0.0

  recall_at_k:
    - all relevant retrieved → 1.0
    - none retrieved → 0.0
    - partial → correct fraction
    - empty relevant → 0.0

  ndcg_at_k:
    - perfect ranking → 1.0
    - no relevant → 0.0
    - empty relevant set → 0.0
    - partial → value in (0, 1)

  reciprocal_rank:
    - first result relevant → 1.0
    - second result relevant → 0.5
    - no relevant → 0.0

  average_ndcg:
    - empty predictions → 0.0
    - single perfect query → 1.0
    - two queries averaged

  mean_reciprocal_rank:
    - empty → 0.0
    - correct averaging

  precision_at_threshold:
    - all above threshold are correct → 1.0
    - none above threshold → 0.0
    - mixed → correct fraction

  average_precision_score:
    - all correct → 1.0
    - no correct → 0.0
    - perfect ranking → 1.0
    - reversed ranking (worst first) → lower than perfect

  expected_calibration_error:
    - perfectly calibrated → 0.0
    - overconfident → > 0.0
    - empty → 0.0
    - returns value in [0, 1]

  mean_absolute_error:
    - identical → 0.0
    - constant offset → that offset
    - empty → 0.0

  pearson_correlation:
    - perfect linear → 1.0
    - perfect inverse → -1.0
    - constant sequence → 0.0
    - empty → 0.0

RetrievalRelevanceEvaluator:
  - evaluate returns EvaluationResult
  - score = 1.0 for perfect ranked retrieval
  - score = 0.0 for empty predictions
  - details contain ndcg_at_k, precision_at_k, recall_at_k, mrr, k
  - raises EvaluationError for mismatched lengths
  - k=0 raises EvaluationError
  - report aggregates multiple results

AnalogyQualityEvaluator:
  - evaluate returns EvaluationResult
  - all correct high-similarity → high AP score
  - all incorrect → AP = 0.0
  - empty → score = 0.0
  - details contain average_precision, precision_at_threshold, mean_similarity_correct
  - raises EvaluationError for mismatched lengths
  - invalid threshold raises EvaluationError
  - report aggregates results

ConfidenceCalibrationEvaluator:
  - evaluate returns EvaluationResult
  - perfectly calibrated → score near 1.0
  - overconfident (high conf, always wrong) → low score
  - empty → score = 1.0
  - details contain ece, mean_confidence, mean_accuracy, calibration_gap
  - raises EvaluationError for mismatched lengths
  - invalid n_bins raises EvaluationError
  - report includes mean_ece

HallucinationRateEvaluator:
  - evaluate returns EvaluationResult
  - all asserted claims grounded → score = 1.0
  - all asserted claims hallucinated → score = 0.0
  - mixed → correct score
  - none asserted → no hallucinations → score = 1.0
  - empty → score = 1.0
  - details contain hallucination_rate, total_asserted, n_hallucinations
  - raises EvaluationError for mismatched lengths
  - report includes mean_hallucination_rate

StructuralMatchQualityEvaluator:
  - evaluate returns EvaluationResult
  - perfect predictions → score = 1.0
  - constant offset 0.5 → score = 0.5
  - empty → score = 1.0
  - details contain mae, pearson_r, mean_predicted, mean_true
  - raises EvaluationError for mismatched lengths
  - pearson_r = 1.0 for linearly correlated predictions
  - report includes mean_mae, mean_pearson_r

BenchmarkRunner:
  - run returns BenchmarkReport
  - report summary contains all metric names
  - overall_score is mean of individual scores
  - run_one delegates to correct evaluator
  - full_report contains 'metrics' and 'overall_score' keys
  - duplicate evaluator in constructor raises EvaluationError
  - evaluator missing metric attribute raises EvaluationError
  - unknown metric in run_one raises EvaluationError

Protocol:
  - all 5 evaluators satisfy Evaluator protocol
  - EvaluationError is subclass of Exception
  - EvaluationMetric values are correct strings
"""

from __future__ import annotations

import math
import pytest

from evaluation import (
    AnalogyQualityEvaluator,
    BenchmarkReport,
    BenchmarkRunner,
    ConfidenceCalibrationEvaluator,
    EvaluationError,
    EvaluationMetric,
    EvaluationResult,
    Evaluator,
    HallucinationRateEvaluator,
    RetrievalRelevanceEvaluator,
    StructuralMatchQualityEvaluator,
    average_ndcg,
    average_precision_score,
    expected_calibration_error,
    mean_absolute_error,
    mean_reciprocal_rank,
    ndcg_at_k,
    pearson_correlation,
    precision_at_k,
    precision_at_threshold,
    recall_at_k,
    reciprocal_rank,
)


# ===========================================================================
# Metric functions — precision_at_k
# ===========================================================================


def test_precision_at_k_perfect() -> None:
    assert precision_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == pytest.approx(1.0)


def test_precision_at_k_none_relevant() -> None:
    assert precision_at_k(["a", "b", "c"], {"x", "y"}, k=3) == pytest.approx(0.0)


def test_precision_at_k_partial() -> None:
    # 2 of 4 top-4 are relevant
    assert precision_at_k(["a", "b", "c", "d"], {"a", "d"}, k=4) == pytest.approx(0.5)


def test_precision_at_k_k_zero() -> None:
    assert precision_at_k(["a", "b"], {"a"}, k=0) == pytest.approx(0.0)


def test_precision_at_k_empty_retrieved() -> None:
    assert precision_at_k([], {"a"}, k=5) == pytest.approx(0.0)


def test_precision_at_k_top2_of_3() -> None:
    # only top-2 considered, 1 relevant in top-2
    assert precision_at_k(["a", "x", "b"], {"a", "b"}, k=2) == pytest.approx(0.5)


# ===========================================================================
# Metric functions — recall_at_k
# ===========================================================================


def test_recall_at_k_all_retrieved() -> None:
    assert recall_at_k(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)


def test_recall_at_k_none_retrieved() -> None:
    assert recall_at_k(["x", "y"], {"a", "b"}, k=2) == pytest.approx(0.0)


def test_recall_at_k_partial() -> None:
    # 1 of 3 relevant retrieved in top-2
    assert recall_at_k(["a", "x", "y"], {"a", "b", "c"}, k=2) == pytest.approx(1 / 3)


def test_recall_at_k_empty_relevant() -> None:
    assert recall_at_k(["a", "b"], set(), k=2) == pytest.approx(0.0)


# ===========================================================================
# Metric functions — ndcg_at_k
# ===========================================================================


def test_ndcg_at_k_perfect() -> None:
    assert ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == pytest.approx(1.0)


def test_ndcg_at_k_none_relevant() -> None:
    assert ndcg_at_k(["a", "b", "c"], {"x"}, k=3) == pytest.approx(0.0)


def test_ndcg_at_k_empty_relevant() -> None:
    assert ndcg_at_k(["a", "b"], set(), k=2) == pytest.approx(0.0)


def test_ndcg_at_k_k_zero() -> None:
    assert ndcg_at_k(["a", "b"], {"a"}, k=0) == pytest.approx(0.0)


def test_ndcg_at_k_partial_between_0_and_1() -> None:
    # relevant at rank 2, not ideal (rank 1)
    score = ndcg_at_k(["x", "a"], {"a"}, k=2)
    assert 0.0 < score < 1.0


def test_ndcg_at_k_relevant_at_rank1_better_than_rank2() -> None:
    score_r1 = ndcg_at_k(["a", "x"], {"a"}, k=2)
    score_r2 = ndcg_at_k(["x", "a"], {"a"}, k=2)
    assert score_r1 > score_r2


# ===========================================================================
# Metric functions — reciprocal_rank
# ===========================================================================


def test_reciprocal_rank_first_relevant() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == pytest.approx(1.0)


def test_reciprocal_rank_second_relevant() -> None:
    assert reciprocal_rank(["x", "a", "c"], {"a"}) == pytest.approx(0.5)


def test_reciprocal_rank_no_relevant() -> None:
    assert reciprocal_rank(["x", "y", "z"], {"a"}) == pytest.approx(0.0)


# ===========================================================================
# Metric functions — average_ndcg / mean_reciprocal_rank
# ===========================================================================


def test_average_ndcg_empty() -> None:
    assert average_ndcg([], []) == pytest.approx(0.0)


def test_average_ndcg_single_perfect() -> None:
    assert average_ndcg([["a", "b"]], [["a", "b"]], k=2) == pytest.approx(1.0)


def test_average_ndcg_two_queries() -> None:
    score = average_ndcg(
        [["a", "b"], ["x", "y"]],
        [["a", "b"], ["x", "y"]],
        k=2,
    )
    assert score == pytest.approx(1.0)


def test_mean_reciprocal_rank_empty() -> None:
    assert mean_reciprocal_rank([], []) == pytest.approx(0.0)


def test_mean_reciprocal_rank_two_queries() -> None:
    mrr = mean_reciprocal_rank(
        [["a", "b"], ["x", "a"]],
        [["a"], ["a"]],
    )
    # First query: RR=1.0, second: RR=0.5 → MRR=0.75
    assert mrr == pytest.approx(0.75)


# ===========================================================================
# Metric functions — precision_at_threshold
# ===========================================================================


def test_precision_at_threshold_all_correct() -> None:
    scores = [0.8, 0.9, 0.7]
    labels = [1, 1, 1]
    assert precision_at_threshold(scores, labels, threshold=0.5) == pytest.approx(1.0)


def test_precision_at_threshold_none_above() -> None:
    scores = [0.3, 0.2]
    labels = [1, 1]
    assert precision_at_threshold(scores, labels, threshold=0.5) == pytest.approx(0.0)


def test_precision_at_threshold_mixed() -> None:
    scores = [0.8, 0.9, 0.6]
    labels = [1, 0, 1]
    # All above 0.5; 2/3 correct
    assert precision_at_threshold(scores, labels, threshold=0.5) == pytest.approx(2 / 3)


# ===========================================================================
# Metric functions — average_precision_score
# ===========================================================================


def test_average_precision_score_all_correct() -> None:
    # All positives, perfect score
    assert average_precision_score([0.9, 0.8, 0.7], [1, 1, 1]) == pytest.approx(1.0)


def test_average_precision_score_no_correct() -> None:
    assert average_precision_score([0.9, 0.8], [0, 0]) == pytest.approx(0.0)


def test_average_precision_score_perfect_ranking() -> None:
    # All positives ranked before negatives
    scores = [0.9, 0.8, 0.3, 0.2]
    labels = [1, 1, 0, 0]
    ap = average_precision_score(scores, labels)
    assert ap == pytest.approx(1.0)


def test_average_precision_score_worst_ranking_lower() -> None:
    # Positives ranked last
    good = average_precision_score([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0])
    bad = average_precision_score([0.9, 0.8, 0.3, 0.2], [0, 0, 1, 1])
    assert good > bad


# ===========================================================================
# Metric functions — expected_calibration_error
# ===========================================================================


def test_ece_perfectly_calibrated() -> None:
    # confidence 0.8 → correct 80% of the time (8/10 correct)
    confs = [0.8] * 10
    labels = [1.0] * 8 + [0.0] * 2
    ece = expected_calibration_error(confs, labels, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_ece_overconfident() -> None:
    confs = [0.9] * 10
    labels = [0.0] * 10  # always wrong but high confidence
    ece = expected_calibration_error(confs, labels)
    assert ece > 0.0


def test_ece_empty() -> None:
    assert expected_calibration_error([], []) == pytest.approx(0.0)


def test_ece_in_0_1_range() -> None:
    import random
    rng = random.Random(42)
    confs = [rng.random() for _ in range(100)]
    labels = [float(rng.random() > 0.5) for _ in range(100)]
    ece = expected_calibration_error(confs, labels)
    assert 0.0 <= ece <= 1.0


# ===========================================================================
# Metric functions — mean_absolute_error
# ===========================================================================


def test_mae_identical() -> None:
    assert mean_absolute_error([0.5, 0.7, 0.3], [0.5, 0.7, 0.3]) == pytest.approx(0.0)


def test_mae_constant_offset() -> None:
    preds = [0.5, 0.5, 0.5]
    targets = [1.0, 1.0, 1.0]
    assert mean_absolute_error(preds, targets) == pytest.approx(0.5)


def test_mae_empty() -> None:
    assert mean_absolute_error([], []) == pytest.approx(0.0)


# ===========================================================================
# Metric functions — pearson_correlation
# ===========================================================================


def test_pearson_perfect_positive() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert pearson_correlation(a, b) == pytest.approx(1.0)


def test_pearson_perfect_negative() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    b = [4.0, 3.0, 2.0, 1.0]
    assert pearson_correlation(a, b) == pytest.approx(-1.0)


def test_pearson_constant_sequence() -> None:
    assert pearson_correlation([0.5, 0.5, 0.5], [0.3, 0.6, 0.9]) == pytest.approx(0.0)


def test_pearson_empty() -> None:
    assert pearson_correlation([], []) == pytest.approx(0.0)


# ===========================================================================
# RetrievalRelevanceEvaluator
# ===========================================================================


def test_retrieval_evaluator_returns_result() -> None:
    ev = RetrievalRelevanceEvaluator(k=2)
    result = ev.evaluate([["a", "b"]], [["a", "b"]])
    assert isinstance(result, EvaluationResult)
    assert result.metric == EvaluationMetric.RETRIEVAL_RELEVANCE


def test_retrieval_evaluator_perfect_score() -> None:
    ev = RetrievalRelevanceEvaluator(k=3)
    result = ev.evaluate([["a", "b", "c"]], [["a", "b", "c"]])
    assert result.score == pytest.approx(1.0)


def test_retrieval_evaluator_empty_predictions() -> None:
    ev = RetrievalRelevanceEvaluator(k=5)
    result = ev.evaluate([], [])
    assert result.score == pytest.approx(0.0)


def test_retrieval_evaluator_details_keys() -> None:
    ev = RetrievalRelevanceEvaluator(k=3)
    result = ev.evaluate([["a", "b", "c"]], [["a"]])
    for key in ("ndcg_at_k", "precision_at_k", "recall_at_k", "mrr", "k"):
        assert key in result.details


def test_retrieval_evaluator_mismatched_lengths_raises() -> None:
    ev = RetrievalRelevanceEvaluator()
    with pytest.raises(EvaluationError):
        ev.evaluate([["a"]], [["a"], ["b"]])


def test_retrieval_evaluator_k_zero_raises() -> None:
    with pytest.raises(EvaluationError):
        RetrievalRelevanceEvaluator(k=0)


def test_retrieval_evaluator_report_aggregates() -> None:
    ev = RetrievalRelevanceEvaluator(k=3)
    r1 = ev.evaluate([["a", "b", "c"]], [["a", "b", "c"]])
    r2 = ev.evaluate([["x", "y", "z"]], [["a"]])
    report = ev.report([r1, r2])
    assert "mean_score" in report
    assert "n_results" in report
    assert report["n_results"] == 2


def test_retrieval_evaluator_report_empty() -> None:
    ev = RetrievalRelevanceEvaluator()
    report = ev.report([])
    assert report["n_results"] == 0


# ===========================================================================
# AnalogyQualityEvaluator
# ===========================================================================


def test_analogy_evaluator_returns_result() -> None:
    ev = AnalogyQualityEvaluator()
    result = ev.evaluate([0.9, 0.8, 0.3], [1, 1, 0])
    assert isinstance(result, EvaluationResult)
    assert result.metric == EvaluationMetric.ANALOGY_QUALITY


def test_analogy_evaluator_perfect_ranking_high_score() -> None:
    ev = AnalogyQualityEvaluator()
    # Correct analogies ranked above incorrect
    result = ev.evaluate([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert result.score == pytest.approx(1.0)


def test_analogy_evaluator_all_incorrect_ap_zero() -> None:
    ev = AnalogyQualityEvaluator()
    result = ev.evaluate([0.9, 0.8], [0, 0])
    assert result.score == pytest.approx(0.0)


def test_analogy_evaluator_empty() -> None:
    ev = AnalogyQualityEvaluator()
    result = ev.evaluate([], [])
    assert result.score == pytest.approx(0.0)


def test_analogy_evaluator_details_keys() -> None:
    ev = AnalogyQualityEvaluator()
    result = ev.evaluate([0.8, 0.3], [1, 0])
    for key in ("average_precision", "precision_at_threshold",
                "mean_similarity_correct", "mean_similarity_incorrect"):
        assert key in result.details


def test_analogy_evaluator_mismatched_lengths_raises() -> None:
    ev = AnalogyQualityEvaluator()
    with pytest.raises(EvaluationError):
        ev.evaluate([0.8], [1, 0])


def test_analogy_evaluator_invalid_threshold_raises() -> None:
    with pytest.raises(EvaluationError):
        AnalogyQualityEvaluator(threshold=1.5)


def test_analogy_evaluator_report_aggregates() -> None:
    ev = AnalogyQualityEvaluator()
    r1 = ev.evaluate([0.9, 0.8], [1, 1])
    r2 = ev.evaluate([0.2, 0.1], [0, 0])
    report = ev.report([r1, r2])
    assert report["n_results"] == 2
    assert "mean_score" in report


# ===========================================================================
# ConfidenceCalibrationEvaluator
# ===========================================================================


def test_calibration_evaluator_returns_result() -> None:
    ev = ConfidenceCalibrationEvaluator()
    result = ev.evaluate([0.8, 0.8, 0.8, 0.8, 0.8], [1.0, 1.0, 1.0, 1.0, 0.0])
    assert isinstance(result, EvaluationResult)
    assert result.metric == EvaluationMetric.CONFIDENCE_CALIBRATION


def test_calibration_evaluator_perfect_calibration() -> None:
    ev = ConfidenceCalibrationEvaluator(n_bins=10)
    confs = [0.8] * 10
    labels = [1.0] * 8 + [0.0] * 2
    result = ev.evaluate(confs, labels)
    assert result.score == pytest.approx(1.0, abs=1e-6)


def test_calibration_evaluator_overconfident_low_score() -> None:
    ev = ConfidenceCalibrationEvaluator()
    confs = [0.95] * 10
    labels = [0.0] * 10
    result = ev.evaluate(confs, labels)
    assert result.score < 0.5


def test_calibration_evaluator_empty() -> None:
    ev = ConfidenceCalibrationEvaluator()
    result = ev.evaluate([], [])
    assert result.score == pytest.approx(1.0)


def test_calibration_evaluator_details_keys() -> None:
    ev = ConfidenceCalibrationEvaluator()
    result = ev.evaluate([0.8, 0.6], [1.0, 0.0])
    for key in ("ece", "mean_confidence", "mean_accuracy", "calibration_gap"):
        assert key in result.details


def test_calibration_evaluator_mismatched_lengths_raises() -> None:
    ev = ConfidenceCalibrationEvaluator()
    with pytest.raises(EvaluationError):
        ev.evaluate([0.8], [1.0, 0.0])


def test_calibration_evaluator_invalid_n_bins_raises() -> None:
    with pytest.raises(EvaluationError):
        ConfidenceCalibrationEvaluator(n_bins=0)


def test_calibration_evaluator_report_includes_ece() -> None:
    ev = ConfidenceCalibrationEvaluator()
    r = ev.evaluate([0.8] * 10, [1.0] * 8 + [0.0] * 2)
    report = ev.report([r])
    assert "mean_ece" in report


# ===========================================================================
# HallucinationRateEvaluator
# ===========================================================================


def test_hallucination_evaluator_returns_result() -> None:
    ev = HallucinationRateEvaluator()
    result = ev.evaluate([0.8, 0.9, 0.7], [1, 1, 0])
    assert isinstance(result, EvaluationResult)
    assert result.metric == EvaluationMetric.HALLUCINATION_RATE


def test_hallucination_evaluator_all_grounded() -> None:
    ev = HallucinationRateEvaluator(threshold=0.5)
    result = ev.evaluate([0.8, 0.9, 0.7], [1, 1, 1])
    assert result.score == pytest.approx(1.0)


def test_hallucination_evaluator_all_hallucinated() -> None:
    ev = HallucinationRateEvaluator(threshold=0.5)
    result = ev.evaluate([0.8, 0.9, 0.7], [0, 0, 0])
    assert result.score == pytest.approx(0.0)


def test_hallucination_evaluator_mixed() -> None:
    ev = HallucinationRateEvaluator(threshold=0.5)
    # 2 asserted (>=0.5), 1 hallucinated → rate = 0.5
    result = ev.evaluate([0.8, 0.9, 0.3], [1, 0, 0])
    assert result.score == pytest.approx(0.5)


def test_hallucination_evaluator_none_asserted() -> None:
    ev = HallucinationRateEvaluator(threshold=0.8)
    result = ev.evaluate([0.3, 0.2, 0.1], [0, 0, 0])
    # Nothing asserted → hallucination_rate = 0 → score = 1.0
    assert result.score == pytest.approx(1.0)


def test_hallucination_evaluator_empty() -> None:
    ev = HallucinationRateEvaluator()
    result = ev.evaluate([], [])
    assert result.score == pytest.approx(1.0)


def test_hallucination_evaluator_details_keys() -> None:
    ev = HallucinationRateEvaluator()
    result = ev.evaluate([0.9, 0.6], [1, 0])
    for key in ("hallucination_rate", "total_asserted", "n_hallucinations"):
        assert key in result.details


def test_hallucination_evaluator_mismatched_lengths_raises() -> None:
    ev = HallucinationRateEvaluator()
    with pytest.raises(EvaluationError):
        ev.evaluate([0.8], [1, 0])


def test_hallucination_evaluator_report_includes_rate() -> None:
    ev = HallucinationRateEvaluator()
    r = ev.evaluate([0.9, 0.8], [1, 0])
    report = ev.report([r])
    assert "mean_hallucination_rate" in report


# ===========================================================================
# StructuralMatchQualityEvaluator
# ===========================================================================


def test_structural_evaluator_returns_result() -> None:
    ev = StructuralMatchQualityEvaluator()
    result = ev.evaluate([0.8, 0.6], [0.8, 0.6])
    assert isinstance(result, EvaluationResult)
    assert result.metric == EvaluationMetric.STRUCTURAL_MATCH_QUALITY


def test_structural_evaluator_perfect_predictions() -> None:
    ev = StructuralMatchQualityEvaluator()
    result = ev.evaluate([0.5, 0.7, 0.9], [0.5, 0.7, 0.9])
    assert result.score == pytest.approx(1.0)


def test_structural_evaluator_constant_offset() -> None:
    ev = StructuralMatchQualityEvaluator()
    preds = [0.5, 0.5, 0.5]
    targets = [1.0, 1.0, 1.0]
    result = ev.evaluate(preds, targets)
    assert result.score == pytest.approx(0.5)


def test_structural_evaluator_empty() -> None:
    ev = StructuralMatchQualityEvaluator()
    result = ev.evaluate([], [])
    assert result.score == pytest.approx(1.0)


def test_structural_evaluator_details_keys() -> None:
    ev = StructuralMatchQualityEvaluator()
    result = ev.evaluate([0.6, 0.7], [0.5, 0.8])
    for key in ("mae", "pearson_r", "mean_predicted", "mean_true"):
        assert key in result.details


def test_structural_evaluator_mismatched_lengths_raises() -> None:
    ev = StructuralMatchQualityEvaluator()
    with pytest.raises(EvaluationError):
        ev.evaluate([0.8], [0.8, 0.5])


def test_structural_evaluator_perfect_correlation() -> None:
    ev = StructuralMatchQualityEvaluator()
    preds = [0.2, 0.4, 0.6, 0.8]
    targets = [0.1, 0.2, 0.3, 0.4]
    result = ev.evaluate(preds, targets)
    assert result.details["pearson_r"] == pytest.approx(1.0)


def test_structural_evaluator_report_includes_mae() -> None:
    ev = StructuralMatchQualityEvaluator()
    r = ev.evaluate([0.8, 0.6], [0.7, 0.5])
    report = ev.report([r])
    assert "mean_mae" in report
    assert "mean_pearson_r" in report


# ===========================================================================
# BenchmarkRunner
# ===========================================================================


def test_benchmark_runner_returns_report() -> None:
    runner = BenchmarkRunner()
    report = runner.run([
        (EvaluationMetric.RETRIEVAL_RELEVANCE, [["a", "b"]], [["a", "b"]]),
        (EvaluationMetric.HALLUCINATION_RATE, [0.9, 0.8], [1, 1]),
    ])
    assert isinstance(report, BenchmarkReport)


def test_benchmark_runner_summary_contains_metric_names() -> None:
    runner = BenchmarkRunner()
    report = runner.run([
        (EvaluationMetric.RETRIEVAL_RELEVANCE, [["a"]], [["a"]]),
        (EvaluationMetric.ANALOGY_QUALITY, [0.9], [1]),
    ])
    assert "retrieval_relevance" in report.summary
    assert "analogy_quality" in report.summary


def test_benchmark_runner_overall_score_is_mean() -> None:
    runner = BenchmarkRunner([
        RetrievalRelevanceEvaluator(k=1),
        HallucinationRateEvaluator(threshold=0.5),
    ])
    report = runner.run([
        (EvaluationMetric.RETRIEVAL_RELEVANCE, [["a"]], [["a"]]),
        (EvaluationMetric.HALLUCINATION_RATE, [0.9], [1]),
    ])
    expected = sum(report.summary.values()) / len(report.summary)
    assert report.overall_score == pytest.approx(expected)


def test_benchmark_runner_run_one() -> None:
    runner = BenchmarkRunner()
    result = runner.run_one(
        EvaluationMetric.STRUCTURAL_MATCH_QUALITY,
        [0.8, 0.6],
        [0.8, 0.6],
    )
    assert isinstance(result, EvaluationResult)
    assert result.score == pytest.approx(1.0)


def test_benchmark_runner_full_report_keys() -> None:
    runner = BenchmarkRunner()
    report = runner.run([
        (EvaluationMetric.CONFIDENCE_CALIBRATION, [0.8] * 5, [1.0] * 4 + [0.0]),
    ])
    full = runner.full_report(report)
    assert "overall_score" in full
    assert "summary" in full
    assert "metrics" in full


def test_benchmark_runner_duplicate_evaluator_raises() -> None:
    with pytest.raises(EvaluationError):
        BenchmarkRunner([
            RetrievalRelevanceEvaluator(k=5),
            RetrievalRelevanceEvaluator(k=10),
        ])


def test_benchmark_runner_unknown_metric_raises() -> None:
    class BadEvaluator:
        pass

    with pytest.raises(EvaluationError):
        BenchmarkRunner([BadEvaluator()])


def test_benchmark_runner_empty_runs() -> None:
    runner = BenchmarkRunner()
    report = runner.run([])
    assert report.overall_score == pytest.approx(0.0)
    assert report.results == []


# ===========================================================================
# Protocol / errors
# ===========================================================================


def test_all_evaluators_satisfy_protocol() -> None:
    evaluators = [
        RetrievalRelevanceEvaluator(),
        AnalogyQualityEvaluator(),
        ConfidenceCalibrationEvaluator(),
        HallucinationRateEvaluator(),
        StructuralMatchQualityEvaluator(),
    ]
    for ev in evaluators:
        assert isinstance(ev, Evaluator), f"{type(ev).__name__} does not satisfy Evaluator"


def test_evaluation_error_is_exception() -> None:
    with pytest.raises(EvaluationError):
        raise EvaluationError("test")


def test_evaluation_metric_values() -> None:
    assert EvaluationMetric.RETRIEVAL_RELEVANCE.value == "retrieval_relevance"
    assert EvaluationMetric.ANALOGY_QUALITY.value == "analogy_quality"
    assert EvaluationMetric.CONFIDENCE_CALIBRATION.value == "confidence_calibration"
    assert EvaluationMetric.HALLUCINATION_RATE.value == "hallucination_rate"
    assert EvaluationMetric.STRUCTURAL_MATCH_QUALITY.value == "structural_match_quality"
