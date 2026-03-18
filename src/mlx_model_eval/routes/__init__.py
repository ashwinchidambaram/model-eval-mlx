"""API routes for ollama-model-eval."""

from mlx_model_eval.routes.benchmarks import router as benchmarks_router
from mlx_model_eval.routes.hardware import router as hardware_router
from mlx_model_eval.routes.models import router as models_router
from mlx_model_eval.routes.pages import router as pages_router
from mlx_model_eval.routes.results import router as results_router
from mlx_model_eval.routes.settings import router as settings_router
from mlx_model_eval.routes.suites import router as suites_router
from mlx_model_eval.routes.system import router as system_router

__all__ = [
    "benchmarks_router",
    "hardware_router",
    "models_router",
    "pages_router",
    "results_router",
    "settings_router",
    "suites_router",
    "system_router",
]
