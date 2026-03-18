"""Data models for ollama-model-eval."""

from mlx_model_eval.models.benchmark import (
    BenchmarkConfig,
    BenchmarkRequest,
    BenchmarkResult,
    BenchmarkRun,
    BenchmarkRunResponse,
    PromptProgress,
)
from mlx_model_eval.models.ollama import (
    ModelCompatibility,
    ModelInfo,
    OllamaModel,
    PullProgress,
    parse_parameter_size,
)
from mlx_model_eval.models.presets import (
    ContaminationMeta,
    EvaluationPreset,
    PresetMeta,
    TestCase,
    TestCategory,
    TestTurn,
)
from mlx_model_eval.models.scoring import (
    JudgeConfig,
    ScoreResult,
    ScoringConfig,
)
from mlx_model_eval.models.statistics import (
    ComparisonReport,
    ConfidenceInterval,
    OverallScore,
    ScoreReport,
    score_to_grade,
)
from mlx_model_eval.models.system import (
    CompatibilityResult,
    GpuInfo,
    HardwareProfile,
    SystemSnapshot,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkRequest",
    "BenchmarkResult",
    "BenchmarkRun",
    "BenchmarkRunResponse",
    "ComparisonReport",
    "CompatibilityResult",
    "ConfidenceInterval",
    "ContaminationMeta",
    "EvaluationPreset",
    "GpuInfo",
    "HardwareProfile",
    "JudgeConfig",
    "ModelCompatibility",
    "ModelInfo",
    "OllamaModel",
    "OverallScore",
    "PresetMeta",
    "PromptProgress",
    "PullProgress",
    "ScoreReport",
    "ScoreResult",
    "ScoringConfig",
    "SystemSnapshot",
    "TestCase",
    "TestCategory",
    "TestTurn",
    "parse_parameter_size",
    "score_to_grade",
]
