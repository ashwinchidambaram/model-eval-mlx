"""Business logic services for ollama-model-eval."""

from mlx_model_eval.services.benchmark_service import BenchmarkService
from mlx_model_eval.services.contamination_service import ContaminationService
from mlx_model_eval.services.hardware_service import (
    detect_hardware,
    estimate_model_memory,
    get_compatibility_tier,
)
from mlx_model_eval.services.model_defaults import get_model_defaults
from mlx_model_eval.services.monitor_service import MonitorService
from mlx_model_eval.services.ollama_service import OllamaService
from mlx_model_eval.services.results_service import ResultsService
from mlx_model_eval.services.scoring_service import ScoringService
from mlx_model_eval.services.statistics_service import StatisticsService

__all__ = [
    "BenchmarkService",
    "ContaminationService",
    "detect_hardware",
    "estimate_model_memory",
    "get_compatibility_tier",
    "get_model_defaults",
    "MonitorService",
    "OllamaService",
    "ResultsService",
    "ScoringService",
    "StatisticsService",
]
