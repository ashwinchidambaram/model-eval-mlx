"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from mlx_model_eval import __version__
from mlx_model_eval.config import Settings
from mlx_model_eval.database import open_db, run_migrations
from mlx_model_eval.models.scoring import JudgeConfig
from mlx_model_eval.services.benchmark_service import BenchmarkService
from mlx_model_eval.services.mlx_service import MLXService
from mlx_model_eval.services.monitor_service import MonitorService
from mlx_model_eval.services.results_service import ResultsService
from mlx_model_eval.services.scoring_service import ScoringService

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

class VersionHeaderMiddleware(BaseHTTPMiddleware):
    """Inject ``X-App-Version`` into every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["X-App-Version"] = __version__
        return response


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown lifecycle for shared resources."""
    settings: Settings = app.state.settings

    # Database
    logger.info("Opening database at %s", settings.db_path)
    async with open_db(settings.db_path) as db:
        await run_migrations(db)
        app.state.db = db

        # MLX service
        mlx_svc = MLXService(model_cache_dir=settings.mlx_model_cache_dir)
        app.state.mlx = mlx_svc

        healthy = await mlx_svc.health_check()
        if healthy:
            logger.info("MLX Metal backend is available")
        else:
            logger.warning("MLX Metal backend is NOT available")

        # Results service
        results_svc = ResultsService(db_path=str(settings.db_path))
        app.state.results_service = results_svc

        # Scoring service
        judge_config = None
        if settings.judge_api_key:
            judge_config = JudgeConfig(
                api_key=settings.judge_api_key,
                api_url=settings.judge_api_url,
                model=settings.judge_model,
                max_concurrent=settings.judge_concurrency,
            )
        scoring_svc = ScoringService(judge_config=judge_config)
        app.state.scoring_service = scoring_svc

        # System resource monitor
        monitor = MonitorService(interval=0.5)
        monitor.start(asyncio.get_running_loop())
        app.state.monitor = monitor

        # Benchmark service
        benchmark_svc = BenchmarkService(
            settings=settings,
            results_service=results_svc,
            scoring_service=scoring_svc,
            monitor_service=monitor,
            mlx_service=mlx_svc,
        )
        app.state.benchmark_service = benchmark_svc

        yield  # application is running

        # Shutdown
        monitor.stop()
        await mlx_svc.unload_model()

    logger.info("Database connection closed")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and return the configured :class:`FastAPI` application."""
    if settings is None:
        settings = Settings()

    app = FastAPI(
        title="MLX Model Eval",
        version=__version__,
        lifespan=_lifespan,
    )

    # Store settings early so the lifespan can access them
    app.state.settings = settings

    # Middleware
    app.add_middleware(VersionHeaderMiddleware)

    # Templates
    templates = Jinja2Templates(
        directory=str(_PKG_DIR / "templates"),
        autoescape=True,
    )
    app.state.templates = templates

    # Static files
    app.mount("/static", StaticFiles(directory=str(_PKG_DIR / "static")), name="static")

    # --- Routers ---
    from mlx_model_eval.routes.benchmarks import router as benchmarks_router
    from mlx_model_eval.routes.hardware import router as hardware_router
    from mlx_model_eval.routes.models import router as models_router
    from mlx_model_eval.routes.pages import router as pages_router
    from mlx_model_eval.routes.results import router as results_router
    from mlx_model_eval.routes.settings import router as settings_router
    from mlx_model_eval.routes.suites import router as suites_router
    from mlx_model_eval.routes.system import router as system_router

    app.include_router(pages_router)
    app.include_router(hardware_router)
    app.include_router(models_router)
    app.include_router(settings_router)
    app.include_router(system_router)
    app.include_router(benchmarks_router)
    app.include_router(suites_router)
    app.include_router(results_router)

    # Health endpoint (lightweight, no dependencies)
    @app.get("/api/health", tags=["system"])
    async def health(request: Request) -> dict:
        mlx_svc: MLXService = request.app.state.mlx
        mlx_ready = await mlx_svc.health_check()
        return {"status": "ok", "mlx_ready": mlx_ready, "version": __version__}

    return app
