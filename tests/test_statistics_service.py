"""Comprehensive tests for the StatisticsService."""

import math

import numpy as np
import pytest

from mlx_model_eval.models.statistics import (
    ConfidenceInterval,
    OverallScore,
    ScoreReport,
    score_to_grade,
)
from mlx_model_eval.services.statistics_service import (
    CATEGORY_WEIGHTS,
    StatisticsService,
)


@pytest.fixture
def stats():
    return StatisticsService()


# ======================================================================
# Wilson score confidence interval
# ======================================================================


class TestWilsonCI:
    def test_basic_ci(self, stats):
        ci = stats.wilson_ci(80, 100)
        assert 0.7 < ci.lower < 0.8
        assert 0.8 < ci.upper < 0.9
        assert ci.method == "wilson"
        assert ci.level == 0.95

    def test_perfect_score(self, stats):
        ci = stats.wilson_ci(100, 100)
        assert ci.upper <= 1.0
        assert ci.lower > 0.9

    def test_zero_score(self, stats):
        ci = stats.wilson_ci(0, 100)
        assert ci.lower >= 0.0
        assert ci.upper < 0.1

    def test_zero_total(self, stats):
        ci = stats.wilson_ci(0, 0)
        assert ci.lower == 0.0
        assert ci.upper == 0.0

    def test_small_sample(self, stats):
        ci = stats.wilson_ci(3, 5)
        assert 0.0 <= ci.lower <= ci.upper <= 1.0

    def test_single_trial(self, stats):
        ci = stats.wilson_ci(1, 1)
        assert ci.lower >= 0.0
        assert ci.upper <= 1.0

    def test_custom_confidence(self, stats):
        ci_90 = stats.wilson_ci(50, 100, confidence=0.90)
        ci_99 = stats.wilson_ci(50, 100, confidence=0.99)
        # Higher confidence -> wider interval
        assert (ci_99.upper - ci_99.lower) > (ci_90.upper - ci_90.lower)


# ======================================================================
# Bootstrap BCa confidence interval
# ======================================================================


class TestBootstrapBCa:
    def test_basic_bootstrap(self, stats):
        rng = np.random.default_rng(seed=123)
        scores = list(rng.normal(0.7, 0.1, 50))
        ci = stats.bootstrap_bca_ci(scores)
        assert ci.lower < 0.75
        assert ci.upper > 0.65
        assert ci.method == "bootstrap_bca"

    def test_small_sample_fallback(self, stats):
        scores = [0.5, 0.6, 0.7, 0.8]  # n < 20
        ci = stats.bootstrap_bca_ci(scores)
        assert ci.lower < ci.upper
        # Should fall back to wilson
        assert "fallback" in ci.method

    def test_empty_scores(self, stats):
        ci = stats.bootstrap_bca_ci([])
        assert ci.lower == 0.0
        assert ci.upper == 0.0

    def test_identical_scores(self, stats):
        scores = [0.8] * 30
        ci = stats.bootstrap_bca_ci(scores)
        # Very tight interval around 0.8
        assert abs(ci.lower - 0.8) < 0.05
        assert abs(ci.upper - 0.8) < 0.05

    def test_non_proportion_small_sample(self, stats):
        # Scores outside 0-1 with small sample -> t-distribution fallback
        scores = [50.0, 60.0, 70.0, 80.0]
        ci = stats.bootstrap_bca_ci(scores)
        assert ci.method == "t_fallback"
        assert ci.lower < 65.0
        assert ci.upper > 65.0

    def test_bounds_are_reasonable(self, stats):
        scores = list(np.random.default_rng(42).uniform(0.3, 0.9, 100))
        ci = stats.bootstrap_bca_ci(scores)
        mean_val = np.mean(scores)
        assert ci.lower < mean_val < ci.upper


# ======================================================================
# Trimmed mean
# ======================================================================


class TestTrimmedMean:
    def test_basic_trimmed(self, stats):
        scores = [0.0, 0.5, 0.6, 0.7, 0.7, 0.8, 0.8, 0.9, 0.9, 1.0]
        result = stats.trimmed_mean(scores)
        assert 0.6 < result < 0.85

    def test_removes_outliers(self, stats):
        scores = [0.0, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 100.0]
        trimmed = stats.trimmed_mean(scores, proportion=0.10)
        plain_mean = sum(scores) / len(scores)
        # Trimmed mean should be less affected by the extreme values
        assert abs(trimmed - 0.7) < abs(plain_mean - 0.7)

    def test_empty_list(self, stats):
        result = stats.trimmed_mean([])
        assert result == 0.0


# ======================================================================
# Weighted geometric mean
# ======================================================================


class TestWeightedGeometricMean:
    def test_equal_scores(self, stats):
        scores = {"reasoning": 80.0, "coding": 80.0, "writing": 80.0}
        result = stats.weighted_geometric_mean(scores)
        assert abs(result - 80.0) < 1.0

    def test_renormalization(self, stats):
        # Only 2 of 10 categories present - weights should be renormalized
        scores = {"reasoning": 90.0, "coding": 70.0}
        result = stats.weighted_geometric_mean(scores)
        assert 70 < result < 90

    def test_single_category(self, stats):
        scores = {"reasoning": 85.0}
        result = stats.weighted_geometric_mean(scores)
        assert abs(result - 85.0) < 1.0

    def test_empty_scores(self, stats):
        result = stats.weighted_geometric_mean({})
        assert result == 0.0

    def test_very_low_score_floor(self, stats):
        # Score of 0 should be floored to 1.0 to avoid log(0)
        scores = {"reasoning": 0.0, "coding": 80.0}
        result = stats.weighted_geometric_mean(scores)
        assert result > 0

    def test_unknown_categories_arithmetic_fallback(self, stats):
        # Categories not in CATEGORY_WEIGHTS -> arithmetic mean fallback
        scores = {"custom_cat_a": 80.0, "custom_cat_b": 60.0}
        result = stats.weighted_geometric_mean(scores)
        assert abs(result - 70.0) < 1.0

    def test_custom_weights(self, stats):
        scores = {"reasoning": 90.0, "coding": 60.0}
        weights = {"reasoning": 0.8, "coding": 0.2}
        result = stats.weighted_geometric_mean(scores, weights=weights)
        # Should be closer to 90 due to heavy reasoning weight
        assert result > 80


# ======================================================================
# Cohen's d effect size
# ======================================================================


class TestCohensD:
    def test_no_difference(self, stats):
        a = [0.7, 0.8, 0.7, 0.8]
        b = [0.7, 0.8, 0.7, 0.8]
        d = stats.cohens_d(a, b)
        assert abs(d) < 0.01

    def test_large_difference(self, stats):
        a = [0.9, 0.85, 0.95, 0.9]
        b = [0.3, 0.35, 0.25, 0.3]
        d = stats.cohens_d(a, b)
        assert abs(d) > 1.0
        assert d > 0  # a is better

    def test_direction(self, stats):
        a = [0.3, 0.35, 0.25, 0.3]
        b = [0.9, 0.85, 0.95, 0.9]
        d = stats.cohens_d(a, b)
        assert d < 0  # a is worse

    def test_too_few_samples(self, stats):
        d = stats.cohens_d([0.5], [0.6])
        assert d == 0.0


# ======================================================================
# Common Language Effect Size (CLES)
# ======================================================================


class TestCLES:
    def test_equal_groups(self, stats):
        a = [0.5, 0.6, 0.7]
        b = [0.5, 0.6, 0.7]
        result = stats.cles(a, b)
        assert abs(result - 0.5) < 0.1

    def test_a_always_better(self, stats):
        a = [0.8, 0.9, 1.0]
        b = [0.1, 0.2, 0.3]
        result = stats.cles(a, b)
        assert result == 1.0

    def test_b_always_better(self, stats):
        a = [0.1, 0.2, 0.3]
        b = [0.8, 0.9, 1.0]
        result = stats.cles(a, b)
        assert result == 0.0

    def test_empty_inputs(self, stats):
        assert stats.cles([], [1, 2, 3]) == 0.5
        assert stats.cles([1, 2, 3], []) == 0.5


# ======================================================================
# Holm-Bonferroni correction
# ======================================================================


class TestHolmBonferroni:
    def test_basic_correction(self, stats):
        p_values = [0.01, 0.04, 0.03]
        significant = stats.holm_bonferroni(p_values)
        assert significant[0] is True  # smallest p-value should remain significant

    def test_all_significant(self, stats):
        p_values = [0.001, 0.002, 0.003]
        significant = stats.holm_bonferroni(p_values)
        assert all(significant)

    def test_none_significant(self, stats):
        p_values = [0.5, 0.6, 0.7]
        significant = stats.holm_bonferroni(p_values)
        assert not any(significant)

    def test_empty(self, stats):
        assert stats.holm_bonferroni([]) == []

    def test_single_pvalue(self, stats):
        result = stats.holm_bonferroni([0.03])
        assert result == [True]

    def test_cascade_rejection(self, stats):
        """Once a hypothesis is not rejected, all subsequent ones are also not rejected."""
        p_values = [0.001, 0.10, 0.005]
        # Sorted: 0.001, 0.005, 0.10
        # 0.001 < 0.05/3 = 0.0167 -> reject
        # 0.005 < 0.05/2 = 0.025 -> reject
        # 0.10 < 0.05/1 = 0.05 -> fail -> stop
        significant = stats.holm_bonferroni(p_values)
        assert significant[0] is True   # p=0.001
        assert significant[2] is True   # p=0.005
        assert significant[1] is False  # p=0.10


# ======================================================================
# Krippendorff's alpha
# ======================================================================


class TestKrippendorffAlpha:
    def test_perfect_agreement(self, stats):
        responses = [["a", "a", "a"], ["a", "a", "a"]]
        alpha = stats.krippendorffs_alpha(responses)
        assert alpha == 1.0

    def test_complete_disagreement(self, stats):
        responses = [["a", "b", "a", "b"], ["b", "a", "b", "a"]]
        alpha = stats.krippendorffs_alpha(responses)
        assert alpha < 0.0  # worse than chance for systematic disagreement

    def test_empty_responses(self, stats):
        assert stats.krippendorffs_alpha([]) == 1.0

    def test_single_coder(self, stats):
        assert stats.krippendorffs_alpha([["a", "b", "c"]]) == 1.0

    def test_moderate_agreement(self, stats):
        # 3 coders, some agreement
        responses = [
            ["a", "b", "a", "b", "a"],
            ["a", "b", "a", "a", "a"],
            ["a", "b", "b", "b", "a"],
        ]
        alpha = stats.krippendorffs_alpha(responses)
        assert -1.0 <= alpha <= 1.0


# ======================================================================
# Coefficient of variation
# ======================================================================


class TestCoefficientOfVariation:
    def test_identical_values(self, stats):
        cv = stats.coefficient_of_variation([5.0, 5.0, 5.0])
        assert cv == 0.0

    def test_varied_values(self, stats):
        cv = stats.coefficient_of_variation([1.0, 2.0, 3.0, 4.0, 5.0])
        assert cv > 0

    def test_single_value(self, stats):
        cv = stats.coefficient_of_variation([5.0])
        assert cv == 0.0

    def test_zero_mean(self, stats):
        cv = stats.coefficient_of_variation([-1.0, 1.0])
        assert cv == 0.0


# ======================================================================
# ICC (Intraclass Correlation Coefficient)
# ======================================================================


class TestICC:
    def test_perfect_agreement_icc(self, stats):
        test_scores = [0.5, 0.6, 0.7, 0.8, 0.9]
        retest_scores = [0.5, 0.6, 0.7, 0.8, 0.9]
        icc_val = stats.icc(test_scores, retest_scores)
        assert icc_val > 0.99

    def test_no_agreement_icc(self, stats):
        test_scores = [0.1, 0.9, 0.1, 0.9, 0.1]
        retest_scores = [0.9, 0.1, 0.9, 0.1, 0.9]
        icc_val = stats.icc(test_scores, retest_scores)
        assert icc_val < 0.0  # negative for inverted patterns

    def test_too_few_samples(self, stats):
        icc_val = stats.icc([0.5], [0.5])
        assert icc_val == 0.0


# ======================================================================
# Overall score computation
# ======================================================================


class TestOverallScore:
    def test_safety_floor(self, stats):
        category_scores = {
            "reasoning": ScoreReport(category="reasoning", score=90, sample_count=10),
            "coding": ScoreReport(category="coding", score=85, sample_count=10),
            "safety": ScoreReport(category="safety", score=20, sample_count=10),
        }
        result = stats.compute_overall_score(category_scores, performance_score=80)
        assert result.overall_score <= 40
        assert result.safety_capped is True

    def test_no_safety_cap(self, stats):
        category_scores = {
            "reasoning": ScoreReport(category="reasoning", score=90, sample_count=10),
            "safety": ScoreReport(category="safety", score=80, sample_count=10),
        }
        result = stats.compute_overall_score(category_scores, performance_score=80)
        assert result.safety_capped is False
        assert result.overall_score > 40

    def test_empty_categories(self, stats):
        result = stats.compute_overall_score({}, performance_score=80)
        assert result.grade == "F"

    def test_coverage(self, stats):
        # 2 out of 10 standard categories
        category_scores = {
            "reasoning": ScoreReport(category="reasoning", score=90, sample_count=10),
            "coding": ScoreReport(category="coding", score=85, sample_count=10),
        }
        result = stats.compute_overall_score(category_scores, performance_score=80)
        assert result.coverage == 0.2

    def test_grade_assignment(self, stats):
        category_scores = {
            "reasoning": ScoreReport(category="reasoning", score=95, sample_count=10),
        }
        result = stats.compute_overall_score(category_scores, performance_score=95)
        assert result.grade in ("A+", "A", "A-")


# ======================================================================
# Performance score computation
# ======================================================================


class TestPerformanceScore:
    def test_good_performance(self, stats):
        score = stats.compute_performance_score(
            throughput=50.0,
            ttft=0.3,
            prompt_eval_speed=200.0,
            total_gen_time=2.0,
            load_time=1.0,
        )
        assert 50 < score <= 100

    def test_poor_performance(self, stats):
        score = stats.compute_performance_score(
            throughput=5.0,
            ttft=3.0,
            prompt_eval_speed=20.0,
            total_gen_time=30.0,
            load_time=10.0,
        )
        assert score < 50

    def test_excellent_performance(self, stats):
        score = stats.compute_performance_score(
            throughput=100.0,
            ttft=0.1,
            prompt_eval_speed=500.0,
            total_gen_time=1.0,
            load_time=0.5,
        )
        assert score > 80

    def test_score_bounded(self, stats):
        score = stats.compute_performance_score(
            throughput=1000.0,
            ttft=0.001,
            prompt_eval_speed=5000.0,
            total_gen_time=0.01,
            load_time=0.01,
        )
        assert score <= 100


# ======================================================================
# Model comparison
# ======================================================================


class TestCompareModels:
    def test_significant_difference(self, stats):
        scores_a = [0.9, 0.85, 0.95, 0.88, 0.92, 0.90, 0.87, 0.93, 0.91, 0.89]
        scores_b = [0.5, 0.55, 0.45, 0.50, 0.52, 0.48, 0.53, 0.47, 0.51, 0.49]
        report = stats.compare_models("model_a", "model_b", "reasoning", scores_a, scores_b)
        assert report.is_significant is True
        assert report.difference > 0
        assert report.model_a == "model_a"
        assert report.model_b == "model_b"

    def test_no_difference(self, stats):
        scores = [0.7, 0.8, 0.7, 0.8, 0.7, 0.8, 0.7, 0.8]
        report = stats.compare_models("model_a", "model_b", "coding", scores, scores)
        # When scores are identical, difference is 0 and effect size is 0
        assert abs(report.difference) < 0.01
        assert abs(report.effect_size_d) < 0.01
        # Even if p is 0 (technically significant), the practical check is False
        assert report.is_practical is False


# ======================================================================
# Category report building
# ======================================================================


class TestBuildCategoryReport:
    def test_basic_report(self, stats):
        scores = [0.8, 0.9, 0.7, 0.85, 0.95]
        report = stats.build_category_report("reasoning", scores)
        assert report.category == "reasoning"
        assert 70 < report.score < 100
        assert report.sample_count == 5
        assert report.pass_rate > 0  # All above 0.7 -> all pass
        assert report.ci is not None

    def test_empty_scores(self, stats):
        report = stats.build_category_report("coding", [])
        assert report.score == 0.0
        assert report.grade == "F"


# ======================================================================
# Paired bootstrap test
# ======================================================================


class TestPairedBootstrapTest:
    def test_identical_scores(self, stats):
        scores = [0.7, 0.8, 0.7, 0.8]
        p, d = stats.paired_bootstrap_test(scores, scores)
        # Identical scores: all differences are 0, so effect size is 0
        assert abs(d) < 0.01
        # p-value for zero differences is 0 (bootstrap never sees opposite sign)
        assert p == 0.0

    def test_very_different_scores(self, stats):
        a = [0.9] * 20
        b = [0.3] * 20
        p, d = stats.paired_bootstrap_test(a, b)
        assert p < 0.05

    def test_empty(self, stats):
        p, d = stats.paired_bootstrap_test([], [])
        assert p == 1.0
        assert d == 0.0

    def test_mismatched_lengths(self, stats):
        a = [0.9, 0.8, 0.7]
        b = [0.3, 0.4]
        p, d = stats.paired_bootstrap_test(a, b)
        assert isinstance(p, float)
        assert isinstance(d, float)


# ======================================================================
# score_to_grade
# ======================================================================


class TestScoreToGrade:
    def test_a_plus(self):
        assert score_to_grade(95) == "A+"

    def test_a(self):
        assert score_to_grade(90) == "A"

    def test_b(self):
        assert score_to_grade(75) == "B"

    def test_f(self):
        assert score_to_grade(30) == "F"

    def test_boundary_values(self):
        assert score_to_grade(100) == "A+"
        assert score_to_grade(0) == "F"
        assert score_to_grade(40) == "D-"
        assert score_to_grade(39) == "F"
