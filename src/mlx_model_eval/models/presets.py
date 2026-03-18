"""Pydantic models for evaluation presets and test cases."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ContaminationMeta(BaseModel):
    """Metadata tracking potential benchmark contamination for a test case."""

    risk_tier: str = "low"  # low, moderate, high
    source: str = "novel"  # novel, derivative, benchmark_subset
    original_benchmark: str = ""


class TestTurn(BaseModel):
    """A single turn in a multi-turn conversation test."""

    role: str = "user"
    content: str = ""
    expected_answer: str = ""


class TestCase(BaseModel):
    """A single test case within an evaluation preset."""

    id: str
    subcategory: str = ""
    difficulty: str = "medium"  # easy, medium, hard
    type: str = "single"  # single, multi_turn, consistency
    prompt: str = ""
    expected_answer: str = ""
    scoring_method: str = "exact_match_ci"
    scoring_keywords: list[str] = []
    expected_patterns: list[str] = []
    pass_threshold: float = 0.7
    max_tokens: int = 256
    tags: list[str] = []
    contamination: ContaminationMeta = ContaminationMeta()
    # Multi-turn fields
    turns: list[TestTurn] = []
    # Consistency fields
    repetitions: int = 1
    seed: int = 42
    # Vision fields
    requires_vision: bool = False
    image_path: str = ""
    # Scoring config fields (passed through to ScoringConfig)
    constraints: list[str] = []
    expected_language: str = ""
    json_schema: dict[str, Any] = {}
    expected_tool_calls: list[dict[str, Any]] = []
    checklist: list[str] = []
    sub_methods: list[dict[str, Any]] = []
    tolerance: float = 0.05
    min_length: int = 0
    max_length: int = 0


class PresetMeta(BaseModel):
    """Metadata header for an evaluation preset file."""

    name: str
    version: str = "1.0.0"
    category: str
    description: str = ""
    default_max_tokens: int = 512


class EvaluationPreset(BaseModel):
    """A complete evaluation preset containing metadata and test cases."""

    meta: PresetMeta
    tests: list[TestCase] = []


class TestCategory(BaseModel):
    """Summary information about a test category / preset."""

    name: str
    description: str
    test_count: int
    scoring_methods: list[str] = []
