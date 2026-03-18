"""FastAPI dependency providers.

Each function extracts a shared resource from ``app.state`` so that route
handlers can declare them as normal FastAPI dependencies.
"""

from __future__ import annotations

import aiosqlite
from fastapi import Request

from mlx_model_eval.config import Settings
from mlx_model_eval.services.benchmark_service import BenchmarkService
from mlx_model_eval.services.monitor_service import MonitorService
from mlx_model_eval.services.ollama_service import OllamaService
from mlx_model_eval.services.results_service import ResultsService
from mlx_model_eval.services.scoring_service import ScoringService


def get_db(request: Request) -> aiosqlite.Connection:
    """Return the shared SQLite write connection stored on ``app.state``."""
    return request.app.state.db


def get_ollama(request: Request) -> OllamaService:
    """Return the shared :class:`OllamaService` instance."""
    return request.app.state.ollama


def get_settings(request: Request) -> Settings:
    """Return the application :class:`Settings`."""
    return request.app.state.settings


def get_monitor(request: Request) -> MonitorService:
    """Return the shared :class:`MonitorService` instance."""
    return request.app.state.monitor


def get_results_service(request: Request) -> ResultsService:
    """Return the shared :class:`ResultsService` instance."""
    return request.app.state.results_service


def get_scoring_service(request: Request) -> ScoringService:
    """Return the shared :class:`ScoringService` instance."""
    return request.app.state.scoring_service


def get_benchmark_service(request: Request) -> BenchmarkService:
    """Return the shared :class:`BenchmarkService` instance."""
    return request.app.state.benchmark_service
