"""Pydantic models for scoring configuration and results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ScoreResult(BaseModel):
    """Result from a single scoring method."""

    method: str
    score: float  # 0.0 to 1.0
    passed: bool = False
    details: dict[str, Any] = {}
    expected: str = ""
    actual: str = ""


class ScoringConfig(BaseModel):
    """Configuration for how to score a test."""

    method: str  # exact_match_ci, numeric_tolerance, pattern_match, etc.
    keywords: list[str] = []
    expected_patterns: list[str] = []
    pass_threshold: float = 0.7
    tolerance: float = 0.05  # for numeric_tolerance
    max_length: int = 0
    min_length: int = 0
    required_format: str = ""  # json, markdown, etc.
    checklist: list[str] = []  # for fact_checklist
    json_schema: dict[str, Any] = {}  # for json_schema validation
    expected_tool_calls: list[dict[str, Any]] = []  # for tool_call_match
    expected_language: str = ""  # for language_detection
    constraints: list[str] = []  # for constraint_checking
    # For composite scoring
    sub_methods: list[dict[str, Any]] = []  # [{method, weight, config, expected}]


class JudgeConfig(BaseModel):
    """Configuration for LLM judge scoring."""

    api_key: str = ""
    api_url: str = ""
    model: str = ""
    max_concurrent: int = 3
    timeout: int = 60
    system_prompt: str = (
        "You are an expert evaluator. Score the following response "
        "on a scale of 0 to 10."
    )
    rubric: str = ""
