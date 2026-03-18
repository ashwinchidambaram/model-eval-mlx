"""FastAPI routes for benchmark management.

Provides endpoints for:
- Rendering the benchmark configuration page
- Starting, cancelling, and resuming benchmark runs
- Streaming real-time progress via Server-Sent Events (SSE)
- Querying run status and time estimates
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from mlx_model_eval.config import Settings
from mlx_model_eval.deps import get_settings
from mlx_model_eval.models.benchmark import (
    BenchmarkConfig,
    BenchmarkRequest,
    BenchmarkRunResponse,
)
from mlx_model_eval.models.presets import EvaluationPreset
from mlx_model_eval.routes.suites import load_all_presets

logger = logging.getLogger(__name__)

router = APIRouter(tags=["benchmarks"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_benchmark_service(request: Request) -> Any:
    """Retrieve the BenchmarkService from app state."""
    svc = getattr(request.app.state, "benchmark_service", None)
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Benchmark service is not initialised",
        )
    return svc


def _get_results_service(request: Request) -> Any:
    """Retrieve the ResultsService from app state."""
    svc = getattr(request.app.state, "results_service", None)
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Results service is not initialised",
        )
    return svc


def _load_preset(suite: str) -> EvaluationPreset:
    """Load an evaluation preset by name from TOML files."""
    presets = load_all_presets()
    if suite in presets:
        return presets[suite]

    # Case-insensitive fallback
    for key, preset in presets.items():
        if key.lower() == suite.lower():
            return preset

    raise HTTPException(
        status_code=404, detail=f"Suite '{suite}' not found"
    )


# ---------------------------------------------------------------------------
# HTML page route
# ---------------------------------------------------------------------------


@router.get("/benchmark", response_class=HTMLResponse)
async def benchmark_page(request: Request) -> HTMLResponse:
    """Render the benchmark configuration and progress page."""
    templates = request.app.state.templates
    return templates.TemplateResponse(
        "benchmark.html",
        {"request": request},
    )


# ---------------------------------------------------------------------------
# JSON API routes
# ---------------------------------------------------------------------------


@router.post("/api/benchmarks/start")
async def api_start_benchmark(
    body: BenchmarkRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Start a benchmark run.

    Returns ``{"run_id": <int>, "total_prompts": <int>}`` on success.
    Returns 409 if a benchmark is already running.
    """
    bench_svc = _get_benchmark_service(request)

    if bench_svc.is_running:
        raise HTTPException(
            status_code=409,
            detail="A benchmark is already running. Cancel or wait for it to finish.",
        )

    # Validate model exists
    from ollama import AsyncClient

    client = AsyncClient(host=settings.ollama_host)
    try:
        await client.show(body.model)
    except Exception:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{body.model}' not found in Ollama",
        )

    # Load the preset
    preset = _load_preset(body.suite)

    config = BenchmarkConfig(
        model=body.model,
        suite=body.suite,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        num_ctx=body.num_ctx,
        prompt_timeout=settings.prompt_timeout,
        vision_timeout=settings.vision_timeout,
    )

    try:
        run_id = await bench_svc.start_benchmark(config, preset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    # Estimate total prompts from the service's filter
    total = len(preset.tests)

    return {"run_id": run_id, "total_prompts": total, "suite": body.suite}


@router.get("/api/benchmarks/{run_id}/status")
async def api_benchmark_status(
    run_id: int,
    request: Request,
) -> dict[str, Any]:
    """Return the current status of a benchmark run."""
    results_svc = _get_results_service(request)
    run = await results_svc.get_run(run_id)

    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    # Calculate progress
    current = run.get("current_prompt_index", 0)
    # Count total results saved for this run as total_prompts proxy
    results = await results_svc.get_results_for_run(run_id)
    total_prompts = len(results) if results else current

    # Get total from config if available
    config = run.get("config", {})
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except (json.JSONDecodeError, TypeError):
            config = {}

    progress = 0.0
    if total_prompts > 0 and current > 0:
        progress = min(current / max(total_prompts, 1), 1.0)
    if run["status"] == "completed":
        progress = 1.0

    # Calculate elapsed
    elapsed = 0.0
    if run.get("started_at"):
        try:
            from datetime import datetime, timezone

            started = datetime.fromisoformat(run["started_at"])
            if run.get("completed_at"):
                ended = datetime.fromisoformat(run["completed_at"])
            else:
                ended = datetime.now(timezone.utc)
            elapsed = (ended - started).total_seconds()
        except (ValueError, TypeError):
            pass

    # Estimate remaining
    estimated_remaining = 0.0
    if progress > 0 and progress < 1.0 and elapsed > 0:
        estimated_remaining = elapsed * (1.0 - progress) / progress

    return BenchmarkRunResponse(
        id=run["id"],
        model=run["model"],
        suite=run.get("suite", ""),
        status=run["status"],
        progress=round(progress, 3),
        current_prompt_index=current,
        total_prompts=total_prompts,
        elapsed_seconds=round(elapsed, 1),
        estimated_remaining=round(estimated_remaining, 1),
        created_at=run.get("created_at", ""),
    ).model_dump()


@router.get("/api/benchmarks/{run_id}/progress")
async def api_benchmark_progress(
    run_id: int,
    request: Request,
    last_event_id: int = 0,
) -> StreamingResponse:
    """Stream benchmark progress as Server-Sent Events.

    Supports reconnection via:
    - ``Last-Event-ID`` header (SSE spec)
    - ``?last_event_id=<N>`` query parameter (fallback)

    Sends a keepalive comment every ~15 seconds.
    """
    bench_svc = _get_benchmark_service(request)

    # Check Last-Event-ID header (SSE spec)
    header_id = request.headers.get("Last-Event-ID", "")
    if header_id:
        try:
            last_event_id = max(last_event_id, int(header_id))
        except (ValueError, TypeError):
            pass

    async def _event_generator():
        event_counter = 0

        async for progress in bench_svc.get_progress():
            if progress is None:
                # Heartbeat keepalive comment
                yield ": heartbeat\n\n"
                continue

            # Only emit events for the requested run
            if progress.run_id != run_id:
                continue

            event_counter += 1

            # Skip events the client already has
            if event_counter <= last_event_id:
                continue

            data = progress.model_dump_json()
            yield f"id: {event_counter}\nevent: progress\ndata: {data}\n\n"

            # If the benchmark is done, send a final event
            if progress.status in ("completed", "cancelled", "interrupted"):
                yield f"event: done\ndata: {data}\n\n"

        # Final done event if we exited the loop without sending one
        yield 'event: done\ndata: {"status": "stream_ended"}\n\n'

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/benchmarks/{run_id}/cancel")
async def api_cancel_benchmark(
    run_id: int,
    request: Request,
) -> dict[str, Any]:
    """Cancel a running benchmark."""
    bench_svc = _get_benchmark_service(request)

    if not bench_svc.is_running:
        raise HTTPException(
            status_code=400,
            detail="No benchmark is currently running",
        )

    if bench_svc.current_run_id != run_id:
        raise HTTPException(
            status_code=400,
            detail=f"Run {run_id} is not the active benchmark",
        )

    await bench_svc.cancel()
    return {"status": "cancelling", "run_id": run_id}


@router.post("/api/benchmarks/{run_id}/resume")
async def api_resume_benchmark(
    run_id: int,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Resume an interrupted benchmark run."""
    bench_svc = _get_benchmark_service(request)
    results_svc = _get_results_service(request)

    if bench_svc.is_running:
        raise HTTPException(
            status_code=409,
            detail="A benchmark is already running",
        )

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    if run["status"] != "interrupted":
        raise HTTPException(
            status_code=400,
            detail=f"Run {run_id} has status '{run['status']}'; only interrupted runs can be resumed",
        )

    # Reconstruct config and preset
    run_config = run.get("config", {})
    if isinstance(run_config, str):
        try:
            run_config = json.loads(run_config)
        except (json.JSONDecodeError, TypeError):
            run_config = {}

    suite = run_config.get("suite", run.get("suite", "standard"))
    preset = _load_preset(suite)

    config = BenchmarkConfig(
        model=run["model"],
        suite=suite,
        max_tokens=run_config.get("max_tokens", settings.default_max_tokens),
        temperature=run_config.get("temperature", settings.default_temperature),
        num_ctx=run_config.get("num_ctx", settings.default_num_ctx),
        prompt_timeout=run_config.get("prompt_timeout", settings.prompt_timeout),
        vision_timeout=run_config.get("vision_timeout", settings.vision_timeout),
    )

    try:
        resumed_id = await bench_svc.resume(run_id, config, preset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return {"status": "resumed", "run_id": resumed_id}


@router.get("/api/benchmarks/estimate")
async def api_benchmark_estimate(
    model: str,
    suite: str = "standard",
    request: Request = None,
) -> dict[str, Any]:
    """Return a rough time estimate for a benchmark configuration."""
    preset = _load_preset(suite)
    num_tests = len(preset.tests)

    bench_svc = None
    try:
        bench_svc = _get_benchmark_service(request)
    except HTTPException:
        pass

    if bench_svc:
        seconds = bench_svc.estimate_time(num_tests)
    else:
        seconds = num_tests * 15.0

    return {
        "model": model,
        "suite": suite,
        "num_tests": num_tests,
        "estimated_seconds": round(seconds, 0),
        "estimated_display": _format_duration(seconds),
    }


@router.get("/api/benchmarks/runs")
async def api_list_runs(
    request: Request,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Return recent benchmark runs."""
    results_svc = _get_results_service(request)
    runs = await results_svc.get_runs(limit=limit, offset=offset)
    return {"runs": runs, "count": len(runs)}


@router.get("/api/benchmarks/{run_id}/results")
async def api_run_results(
    run_id: int,
    request: Request,
) -> dict[str, Any]:
    """Return all results for a benchmark run."""
    results_svc = _get_results_service(request)
    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    scores = await results_svc.get_scores_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)

    return {
        "run": run,
        "results": results,
        "quality_scores": scores,
        "run_scores": run_scores,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _format_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes}m"
