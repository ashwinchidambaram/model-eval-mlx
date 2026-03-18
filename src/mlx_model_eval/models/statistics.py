"""Pydantic models for statistical reports and aggregated scores."""

from __future__ import annotations

from pydantic import BaseModel


class ConfidenceInterval(BaseModel):
    """A confidence interval."""

    lower: float
    upper: float
    level: float = 0.95
    method: str = ""  # wilson, bootstrap_bca, normal


class ScoreReport(BaseModel):
    """Aggregated score for a category or overall."""

    category: str
    score: float  # 0-100
    ci: ConfidenceInterval | None = None
    pass_rate: float = 0.0
    sample_count: int = 0
    trimmed_mean: float = 0.0
    median: float = 0.0
    std_dev: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    grade: str = ""  # A+, A, B, C, D, F
    contamination_summary: str = ""  # "80% low risk"


class ComparisonReport(BaseModel):
    """Statistical comparison between two models."""

    model_a: str
    model_b: str
    category: str
    score_a: float
    score_b: float
    difference: float
    p_value: float
    effect_size_d: float  # Cohen's d
    cles: float  # Common Language Effect Size (P(A>B))
    is_significant: bool
    is_practical: bool  # |d| >= 0.2 AND raw diff >= 3
    summary: str = ""


class OverallScore(BaseModel):
    """Overall model score combining quality and performance."""

    quality_score: float = 0.0
    performance_score: float = 0.0
    overall_score: float = 0.0
    quality_weight: float = 0.60
    performance_weight: float = 0.40
    safety_capped: bool = False
    category_scores: dict[str, ScoreReport] = {}
    coverage: float = 0.0  # fraction of categories evaluated
    grade: str = ""


def score_to_grade(score: float) -> str:
    """Convert a 0-100 score to a letter grade."""
    if score >= 95:
        return "A+"
    if score >= 90:
        return "A"
    if score >= 85:
        return "A-"
    if score >= 80:
        return "B+"
    if score >= 75:
        return "B"
    if score >= 70:
        return "B-"
    if score >= 65:
        return "C+"
    if score >= 60:
        return "C"
    if score >= 55:
        return "C-"
    if score >= 50:
        return "D+"
    if score >= 45:
        return "D"
    if score >= 40:
        return "D-"
    return "F"
