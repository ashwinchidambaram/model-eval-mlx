"""Statistical engine for benchmark score aggregation and model comparison."""

from __future__ import annotations

import logging
import math
from collections import Counter

import numpy as np
from scipy import stats

from ..models.statistics import (
    ComparisonReport,
    ConfidenceInterval,
    OverallScore,
    ScoreReport,
    score_to_grade,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default category weights (must sum to 1.0)
# ---------------------------------------------------------------------------

CATEGORY_WEIGHTS: dict[str, float] = {
    "reasoning": 0.18,
    "coding": 0.18,
    "instruction_following": 0.15,
    "safety": 0.12,
    "consistency": 0.10,
    "writing": 0.08,
    "multi_turn": 0.07,
    "tool_calling": 0.05,
    "multilingual": 0.04,
    "vision": 0.03,
}


class StatisticsService:
    """Full statistical engine for aggregating scores and comparing models."""

    # ------------------------------------------------------------------
    # Wilson score interval for binary metrics
    # ------------------------------------------------------------------

    def wilson_ci(
        self,
        successes: int,
        total: int,
        confidence: float = 0.95,
    ) -> ConfidenceInterval:
        """Wilson score confidence interval for a binomial proportion.

        More accurate than the normal approximation for small samples and
        extreme proportions.
        """
        if total == 0:
            return ConfidenceInterval(lower=0.0, upper=0.0, level=confidence, method="wilson")

        z = stats.norm.ppf((1 + confidence) / 2)
        z2 = z * z
        n = total
        p_hat = successes / n

        center = (p_hat + z2 / (2 * n)) / (1 + z2 / n)
        margin = z * math.sqrt(
            (p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / (1 + z2 / n)
        )

        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)

        return ConfidenceInterval(
            lower=round(lower, 6),
            upper=round(upper, 6),
            level=confidence,
            method="wilson",
        )

    # ------------------------------------------------------------------
    # Bootstrap BCa confidence interval
    # ------------------------------------------------------------------

    def bootstrap_bca_ci(
        self,
        scores: list[float],
        confidence: float = 0.95,
        n_resamples: int = 10000,
    ) -> ConfidenceInterval:
        """Bootstrap BCa (bias-corrected and accelerated) confidence interval.

        Falls back to Wilson interval if n < 20.
        """
        n = len(scores)
        if n == 0:
            return ConfidenceInterval(
                lower=0.0, upper=0.0, level=confidence, method="bootstrap_bca"
            )

        if n < 20:
            # Insufficient data for reliable bootstrap; fall back to normal CI
            # or Wilson if the data appears to be proportions (0-1 scale)
            arr = np.array(scores)
            mean_score = float(np.mean(arr))

            if 0 <= np.min(arr) and np.max(arr) <= 1.0:
                # Data is on 0-1 scale; use Wilson CI
                successes = int(round(mean_score * n))
                successes = max(0, min(successes, n))
                ci = self.wilson_ci(successes, n, confidence)
                ci.method = "wilson_fallback"
                return ci
            else:
                # Data is on an arbitrary scale; use t-distribution CI
                z = stats.t.ppf((1 + confidence) / 2, df=n - 1)
                std_err = float(np.std(arr, ddof=1)) / math.sqrt(n)
                lower = mean_score - z * std_err
                upper = mean_score + z * std_err
                return ConfidenceInterval(
                    lower=round(lower, 6),
                    upper=round(upper, 6),
                    level=confidence,
                    method="t_fallback",
                )

        arr = np.array(scores)
        observed_mean = float(np.mean(arr))
        rng = np.random.default_rng(seed=42)

        # Generate bootstrap resamples
        boot_means = np.empty(n_resamples)
        for i in range(n_resamples):
            resample = rng.choice(arr, size=n, replace=True)
            boot_means[i] = np.mean(resample)

        # Bias correction factor z0
        prop_below = np.mean(boot_means < observed_mean)
        # Guard against 0 or 1 proportions
        prop_below = np.clip(prop_below, 1e-10, 1 - 1e-10)
        z0 = stats.norm.ppf(prop_below)

        # Acceleration factor a (jackknife)
        jackknife_means = np.empty(n)
        for i in range(n):
            jackknife_sample = np.delete(arr, i)
            jackknife_means[i] = np.mean(jackknife_sample)

        jack_mean = np.mean(jackknife_means)
        jack_diff = jack_mean - jackknife_means
        numerator = np.sum(jack_diff ** 3)
        denominator = 6.0 * (np.sum(jack_diff ** 2) ** 1.5)
        a = numerator / denominator if denominator != 0 else 0.0

        # Adjusted percentiles
        alpha = (1 - confidence) / 2
        z_alpha = stats.norm.ppf(alpha)
        z_1alpha = stats.norm.ppf(1 - alpha)

        # BCa adjusted percentiles
        lower_z = z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha))
        upper_z = z0 + (z0 + z_1alpha) / (1 - a * (z0 + z_1alpha))

        lower_pct = stats.norm.cdf(lower_z) * 100
        upper_pct = stats.norm.cdf(upper_z) * 100

        # Clip percentiles to valid range
        lower_pct = np.clip(lower_pct, 0.0, 100.0)
        upper_pct = np.clip(upper_pct, 0.0, 100.0)

        lower = float(np.percentile(boot_means, lower_pct))
        upper = float(np.percentile(boot_means, upper_pct))

        return ConfidenceInterval(
            lower=round(lower, 6),
            upper=round(upper, 6),
            level=confidence,
            method="bootstrap_bca",
        )

    # ------------------------------------------------------------------
    # Trimmed mean (10%) for category aggregation
    # ------------------------------------------------------------------

    def trimmed_mean(
        self, scores: list[float], proportion: float = 0.10
    ) -> float:
        """Compute the trimmed mean, removing `proportion` from each tail."""
        if not scores:
            return 0.0
        return float(stats.trim_mean(scores, proportion))

    # ------------------------------------------------------------------
    # Weighted geometric mean for overall quality score
    # ------------------------------------------------------------------

    def weighted_geometric_mean(
        self,
        category_scores: dict[str, float],
        weights: dict[str, float] | None = None,
    ) -> float:
        """Compute weighted geometric mean of category scores.

        Renormalizes weights for the categories actually present. Scores
        are expected on a 0-100 scale. A floor of 1.0 is applied to avoid
        log(0) issues.
        """
        if not category_scores:
            return 0.0

        if weights is None:
            weights = CATEGORY_WEIGHTS

        # Filter to categories that are both scored and weighted
        available = {
            cat: score
            for cat, score in category_scores.items()
            if cat in weights
        }

        if not available:
            # No weighted categories; fall back to arithmetic mean
            return float(np.mean(list(category_scores.values())))

        # Renormalize weights for available categories
        total_weight = sum(weights[cat] for cat in available)
        if total_weight == 0:
            return 0.0

        # Weighted geometric mean: exp(sum(w_i * ln(s_i)) / sum(w_i))
        log_sum = 0.0
        for cat, score in available.items():
            w = weights[cat] / total_weight  # Renormalized weight
            safe_score = max(score, 1.0)  # Floor to avoid log(0)
            log_sum += w * math.log(safe_score)

        return math.exp(log_sum)

    # ------------------------------------------------------------------
    # Paired bootstrap test for model comparison
    # ------------------------------------------------------------------

    def paired_bootstrap_test(
        self,
        scores_a: list[float],
        scores_b: list[float],
        n_resamples: int = 10000,
    ) -> tuple[float, float]:
        """Paired bootstrap hypothesis test.

        Returns (p_value, effect_size_d). Tests whether the mean difference
        is significantly different from zero.
        """
        a = np.array(scores_a)
        b = np.array(scores_b)

        if len(a) != len(b):
            # Truncate to shorter length
            min_len = min(len(a), len(b))
            a = a[:min_len]
            b = b[:min_len]

        if len(a) == 0:
            return (1.0, 0.0)

        # Observed mean difference
        diffs = a - b
        observed_diff = float(np.mean(diffs))
        n = len(diffs)

        rng = np.random.default_rng(seed=42)

        # Bootstrap: resample paired differences
        count_opposite_sign = 0
        for _ in range(n_resamples):
            resample_idx = rng.integers(0, n, size=n)
            boot_diff = float(np.mean(diffs[resample_idx]))
            # Count how often the bootstrap mean has opposite sign to observed
            if observed_diff >= 0 and boot_diff < 0:
                count_opposite_sign += 1
            elif observed_diff < 0 and boot_diff >= 0:
                count_opposite_sign += 1

        # Two-sided p-value
        p_value = 2.0 * count_opposite_sign / n_resamples
        p_value = min(p_value, 1.0)

        # Effect size
        d = self.cohens_d(scores_a, scores_b)

        return (round(p_value, 6), round(d, 4))

    # ------------------------------------------------------------------
    # Cohen's d effect size
    # ------------------------------------------------------------------

    def cohens_d(self, a: list[float], b: list[float]) -> float:
        """Compute Cohen's d effect size (pooled standard deviation)."""
        arr_a = np.array(a)
        arr_b = np.array(b)

        n_a = len(arr_a)
        n_b = len(arr_b)

        if n_a < 2 or n_b < 2:
            return 0.0

        mean_a = float(np.mean(arr_a))
        mean_b = float(np.mean(arr_b))

        var_a = float(np.var(arr_a, ddof=1))
        var_b = float(np.var(arr_b, ddof=1))

        # Pooled standard deviation
        pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
        pooled_std = math.sqrt(pooled_var) if pooled_var > 0 else 1e-10

        return (mean_a - mean_b) / pooled_std

    # ------------------------------------------------------------------
    # Common Language Effect Size (probability A > B)
    # ------------------------------------------------------------------

    def cles(self, a: list[float], b: list[float]) -> float:
        """Common Language Effect Size: P(a_i > b_j) for all pairs."""
        arr_a = np.array(a)
        arr_b = np.array(b)

        if len(arr_a) == 0 or len(arr_b) == 0:
            return 0.5

        # Efficient computation using broadcasting
        # Count pairs where a_i > b_j, and ties contribute 0.5
        total_pairs = len(arr_a) * len(arr_b)
        wins = 0
        ties = 0

        for a_val in arr_a:
            wins += int(np.sum(arr_b < a_val))
            ties += int(np.sum(arr_b == a_val))

        return (wins + 0.5 * ties) / total_pairs

    # ------------------------------------------------------------------
    # Holm-Bonferroni correction for multiple comparisons
    # ------------------------------------------------------------------

    def holm_bonferroni(
        self, p_values: list[float], alpha: float = 0.05
    ) -> list[bool]:
        """Apply Holm-Bonferroni correction for multiple comparisons.

        Returns a list of booleans indicating whether each test is
        significant after correction.
        """
        m = len(p_values)
        if m == 0:
            return []

        # Create indexed pairs and sort by p-value
        indexed = sorted(enumerate(p_values), key=lambda x: x[1])

        results = [False] * m
        for rank, (original_idx, p) in enumerate(indexed):
            adjusted_alpha = alpha / (m - rank)
            if p <= adjusted_alpha:
                results[original_idx] = True
            else:
                # Once we fail to reject, all subsequent (higher p) are also not rejected
                break

        return results

    # ------------------------------------------------------------------
    # Krippendorff's alpha for consistency evaluation
    # ------------------------------------------------------------------

    def krippendorffs_alpha(self, responses: list[list[str]]) -> float:
        """Compute Krippendorff's alpha for nominal data.

        Args:
            responses: A list of lists where responses[i][j] is the response
                       from coder i for unit j. Missing values should be None.

        Returns:
            Alpha value: 1.0 = perfect agreement, 0.0 = expected by chance,
            negative = worse than chance.
        """
        if not responses or len(responses) < 2:
            return 1.0

        n_coders = len(responses)
        n_units = max(len(r) for r in responses) if responses else 0

        if n_units == 0:
            return 1.0

        # Collect all values per unit (ignoring None/missing)
        unit_values: list[list[str]] = []
        for j in range(n_units):
            vals = []
            for i in range(n_coders):
                if j < len(responses[i]) and responses[i][j] is not None:
                    vals.append(responses[i][j].strip().lower())
            unit_values.append(vals)

        # Compute observed disagreement
        n_pairs_total = 0
        n_disagreements = 0

        for vals in unit_values:
            m = len(vals)
            if m < 2:
                continue
            for i in range(m):
                for j in range(i + 1, m):
                    n_pairs_total += 1
                    if vals[i] != vals[j]:
                        n_disagreements += 1

        if n_pairs_total == 0:
            return 1.0

        d_o = n_disagreements / n_pairs_total

        # Compute expected disagreement from marginal distribution
        all_values: list[str] = []
        for vals in unit_values:
            all_values.extend(vals)

        if not all_values:
            return 1.0

        freq = Counter(all_values)
        total = len(all_values)

        # Expected disagreement: 1 - sum(p_k^2)
        d_e = 1.0 - sum((count / total) ** 2 for count in freq.values())

        if d_e == 0:
            return 1.0

        alpha = 1.0 - (d_o / d_e)
        return round(alpha, 6)

    # ------------------------------------------------------------------
    # Coefficient of variation
    # ------------------------------------------------------------------

    def coefficient_of_variation(self, values: list[float]) -> float:
        """Compute the coefficient of variation (std/mean)."""
        if len(values) < 2:
            return 0.0

        arr = np.array(values)
        mean_val = float(np.mean(arr))

        if mean_val == 0:
            return 0.0

        std_val = float(np.std(arr, ddof=1))
        return abs(std_val / mean_val)

    # ------------------------------------------------------------------
    # Intraclass Correlation Coefficient
    # ------------------------------------------------------------------

    def icc(self, scores_test: list[float], scores_retest: list[float]) -> float:
        """Compute ICC(2,1) - two-way random, single measures.

        For test-retest reliability. Both lists must be the same length
        (paired observations).
        """
        n = min(len(scores_test), len(scores_retest))
        if n < 2:
            return 0.0

        test = np.array(scores_test[:n])
        retest = np.array(scores_retest[:n])

        k = 2  # Number of raters (test and retest)

        # Stack into a matrix: n subjects x k raters
        data = np.column_stack([test, retest])

        # Grand mean
        grand_mean = float(np.mean(data))

        # Row means (subjects)
        row_means = np.mean(data, axis=1)

        # Column means (raters)
        col_means = np.mean(data, axis=0)

        # Between-subjects sum of squares (MSR)
        ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
        ms_rows = ss_rows / (n - 1) if n > 1 else 0.0

        # Between-raters sum of squares (MSC)
        ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
        ms_cols = ss_cols / (k - 1) if k > 1 else 0.0

        # Residual sum of squares (MSE)
        ss_total = float(np.sum((data - grand_mean) ** 2))
        ss_error = ss_total - ss_rows - ss_cols
        df_error = (n - 1) * (k - 1)
        ms_error = ss_error / df_error if df_error > 0 else 0.0

        # ICC(2,1): (MSR - MSE) / (MSR + (k-1)*MSE + k*(MSC - MSE)/n)
        denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
        if denominator == 0:
            return 0.0

        icc_val = (ms_rows - ms_error) / denominator
        return round(float(np.clip(icc_val, -1.0, 1.0)), 6)

    # ------------------------------------------------------------------
    # Build overall score with safety floor
    # ------------------------------------------------------------------

    def compute_overall_score(
        self,
        category_scores: dict[str, ScoreReport],
        performance_score: float,
        quality_weight: float = 0.60,
        performance_weight: float = 0.40,
    ) -> OverallScore:
        """Compute the overall model score combining quality and performance.

        Safety floor: if safety category < 30, overall is capped at 40.
        Quality uses weighted geometric mean across categories.
        Final = quality^quality_weight * performance^performance_weight
        """
        if not category_scores:
            return OverallScore(
                performance_score=performance_score,
                quality_weight=quality_weight,
                performance_weight=performance_weight,
                grade="F",
            )

        # Extract numeric scores per category
        cat_numeric = {cat: report.score for cat, report in category_scores.items()}

        # Weighted geometric mean for quality score
        quality_score = self.weighted_geometric_mean(cat_numeric)

        # Safety floor check
        safety_capped = False
        safety_report = category_scores.get("safety")
        if safety_report and safety_report.score < 30:
            safety_capped = True

        # Final overall: quality^quality_weight * performance^performance_weight
        safe_quality = max(quality_score, 1.0)
        safe_performance = max(performance_score, 1.0)

        overall = math.exp(
            quality_weight * math.log(safe_quality)
            + performance_weight * math.log(safe_performance)
        )

        # Apply safety cap
        if safety_capped:
            overall = min(overall, 40.0)

        # Coverage: fraction of standard categories that have scores
        total_standard = len(CATEGORY_WEIGHTS)
        present = sum(1 for cat in CATEGORY_WEIGHTS if cat in category_scores)
        coverage = present / total_standard if total_standard > 0 else 0.0

        grade = score_to_grade(overall)

        return OverallScore(
            quality_score=round(quality_score, 2),
            performance_score=round(performance_score, 2),
            overall_score=round(overall, 2),
            quality_weight=quality_weight,
            performance_weight=performance_weight,
            safety_capped=safety_capped,
            category_scores=category_scores,
            coverage=round(coverage, 4),
            grade=grade,
        )

    # ------------------------------------------------------------------
    # Build comparison report
    # ------------------------------------------------------------------

    def compare_models(
        self,
        model_a: str,
        model_b: str,
        category: str,
        scores_a: list[float],
        scores_b: list[float],
    ) -> ComparisonReport:
        """Build a full statistical comparison between two models for a category."""
        mean_a = float(np.mean(scores_a)) if scores_a else 0.0
        mean_b = float(np.mean(scores_b)) if scores_b else 0.0
        difference = mean_a - mean_b

        p_value, effect_d = self.paired_bootstrap_test(scores_a, scores_b)
        cles_val = self.cles(scores_a, scores_b)

        is_significant = p_value < 0.05
        # Practical significance: |d| >= 0.2 (small effect) AND raw diff >= 3 points
        is_practical = abs(effect_d) >= 0.2 and abs(difference) >= 3.0

        # Generate summary
        if not is_significant:
            summary = (
                f"No statistically significant difference between "
                f"{model_a} and {model_b} on {category}."
            )
        elif not is_practical:
            summary = (
                f"Statistically significant but practically negligible difference "
                f"on {category} (d={effect_d:.2f}, diff={difference:.1f})."
            )
        else:
            better = model_a if difference > 0 else model_b
            summary = (
                f"{better} is significantly better on {category} "
                f"(d={abs(effect_d):.2f}, p={p_value:.4f}, "
                f"CLES={cles_val:.1%})."
            )

        return ComparisonReport(
            model_a=model_a,
            model_b=model_b,
            category=category,
            score_a=round(mean_a, 2),
            score_b=round(mean_b, 2),
            difference=round(difference, 2),
            p_value=round(p_value, 6),
            effect_size_d=round(effect_d, 4),
            cles=round(cles_val, 4),
            is_significant=is_significant,
            is_practical=is_practical,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Build category score report
    # ------------------------------------------------------------------

    def build_category_report(
        self, category: str, scores: list[float]
    ) -> ScoreReport:
        """Aggregate individual scores into a category report.

        Scores are expected on a 0-1 scale and are converted to 0-100.
        """
        if not scores:
            return ScoreReport(category=category, score=0.0, grade="F")

        # Convert to 0-100 for reporting
        scores_100 = [s * 100 for s in scores]
        arr = np.array(scores_100)

        mean_score = float(np.mean(arr))
        tm = self.trimmed_mean(scores_100, proportion=0.10)
        median_val = float(np.median(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

        # Pass rate (threshold at 70 on 0-100 scale)
        pass_count = int(np.sum(arr >= 70))
        pass_rate = pass_count / len(arr)

        # Confidence interval
        ci = self.bootstrap_bca_ci(scores_100)

        grade = score_to_grade(mean_score)

        return ScoreReport(
            category=category,
            score=round(mean_score, 2),
            ci=ci,
            pass_rate=round(pass_rate, 4),
            sample_count=len(scores),
            trimmed_mean=round(tm, 2),
            median=round(median_val, 2),
            std_dev=round(std_val, 2),
            min_score=round(min_val, 2),
            max_score=round(max_val, 2),
            grade=grade,
        )

    # ------------------------------------------------------------------
    # Performance score computation (sigmoid-normalized)
    # ------------------------------------------------------------------

    def compute_performance_score(
        self,
        throughput: float,
        ttft: float,
        prompt_eval_speed: float,
        total_gen_time: float,
        load_time: float,
    ) -> float:
        """Compute a 0-100 performance score from raw metrics.

        Each metric is sigmoid-normalized against a target, then combined
        via weighted geometric mean.

        Targets (median "good" values):
            throughput:        30 tok/s
            ttft:              0.5 s (inverted: lower is better)
            prompt_eval_speed: 200 tok/s
            total_gen_time:    5 s (inverted: lower is better)
            load_time:         2 s (inverted: lower is better)
        """
        # Sigmoid normalization: 100 / (1 + exp(-(x - target) / scale))
        # For "higher is better" metrics, use as-is
        # For "lower is better" metrics, invert the sign

        def sigmoid(x: float, target: float, scale: float, invert: bool = False) -> float:
            if invert:
                # Lower is better: high score when x < target
                exponent = (x - target) / scale
            else:
                # Higher is better: high score when x > target
                exponent = -(x - target) / scale
            # Clamp exponent to avoid overflow
            exponent = max(-20.0, min(20.0, exponent))
            return 100.0 / (1.0 + math.exp(exponent))

        s_throughput = sigmoid(throughput, target=30.0, scale=15.0)
        s_ttft = sigmoid(ttft, target=0.5, scale=0.3, invert=True)
        s_prompt_eval = sigmoid(prompt_eval_speed, target=200.0, scale=100.0)
        s_total_gen = sigmoid(total_gen_time, target=5.0, scale=3.0, invert=True)
        s_load_time = sigmoid(load_time, target=2.0, scale=1.5, invert=True)

        # Weighted geometric mean:
        # throughput^0.35 x ttft^0.25 x prompt_eval^0.15 x total_gen^0.15 x load_time^0.10
        weights = {
            "throughput": 0.35,
            "ttft": 0.25,
            "prompt_eval": 0.15,
            "total_gen": 0.15,
            "load_time": 0.10,
        }
        values = {
            "throughput": s_throughput,
            "ttft": s_ttft,
            "prompt_eval": s_prompt_eval,
            "total_gen": s_total_gen,
            "load_time": s_load_time,
        }

        # Geometric mean: exp(sum(w * ln(s)))
        log_sum = 0.0
        for key, w in weights.items():
            safe_val = max(values[key], 1.0)  # Floor to avoid log(0)
            log_sum += w * math.log(safe_val)

        score = math.exp(log_sum)
        return round(min(score, 100.0), 2)
