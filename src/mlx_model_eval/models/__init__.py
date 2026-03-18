"""Data models for mlx-model-eval."""

from mlx_model_eval.models.benchmark import (
    BenchmarkConfig,
    BenchmarkRequest,
    BenchmarkResult,
    BenchmarkRun,
    BenchmarkRunResponse,
    PromptProgress,
)
from mlx_model_eval.models.mlx import (
    DownloadProgress,
    MLXModel,
    ModelCompatibility,
    ModelInfo,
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
    "DownloadProgress",
    "EvaluationPreset",
    "GpuInfo",
    "HardwareProfile",
    "JudgeConfig",
    "MLXModel",
    "ModelCompatibility",
    "ModelInfo",
    "OverallScore",
    "PresetMeta",
    "PromptProgress",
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
