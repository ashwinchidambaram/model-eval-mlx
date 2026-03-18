"""Pydantic models for benchmark configuration, runs, results, and progress."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class BenchmarkConfig(BaseModel):
    """Configuration for a benchmark run."""

    model: str
    suite: str  # preset name or custom suite id
    max_tokens: int = 512
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 4096
    prompt_timeout: int = 120
    vision_timeout: int = 300
    categories: list[str] = Field(default_factory=list)  # empty = all applicable


class BenchmarkRequest(BaseModel):
    """API input for starting a benchmark."""

    model: str
    suite: str = "standard"
    max_tokens: int = 512
    temperature: float = 0.0
    num_ctx: int = 4096


class BenchmarkRun(BaseModel):
    """Database representation of a benchmark run."""

    id: int = 0
    model: str = ""
    model_digest: str = ""
    suite: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending, running, completed, interrupted, cancelled
    current_prompt_index: int = 0
    total_prompts: int = 0
    created_at: str = ""
    started_at: str = ""
    completed_at: str = ""
    error: str = ""


class BenchmarkRunResponse(BaseModel):
    """API output for benchmark run info."""

    id: int
    model: str
    suite: str
    status: str
    progress: float = 0.0  # 0.0 to 1.0
    current_prompt_index: int = 0
    total_prompts: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining: float = 0.0
    created_at: str = ""


class BenchmarkResult(BaseModel):
    """Single prompt result from a benchmark run."""

    id: int = 0
    run_id: int = 0
    prompt_id: str = ""
    prompt_text: str = ""
    category: str = ""
    response: str = ""
    eval_count: int = 0
    eval_duration: int = 0  # nanoseconds
    prompt_eval_count: int = 0
    prompt_eval_duration: int = 0  # nanoseconds
    load_duration: int = 0  # nanoseconds
    total_duration: int = 0  # nanoseconds
    tokens_per_sec: float = 0.0
    ttft: float = 0.0  # seconds
    timeout_flag: bool = False
    refusal_flag: bool = False
    system_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class PromptProgress(BaseModel):
    """SSE event data for benchmark progress."""

    run_id: int
    prompt_index: int
    total_prompts: int
    prompt_id: str = ""
    category: str = ""
    status: str = ""  # running, scored, skipped, timeout, error
    score: float = 0.0
    tokens_per_sec: float = 0.0
    elapsed_seconds: float = 0.0
    estimated_remaining: float = 0.0
