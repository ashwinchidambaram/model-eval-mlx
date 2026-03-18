"""Page (HTML) routes served via Jinja2 templates."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.responses import Response

from mlx_model_eval.services.ollama_service import OllamaService

router = APIRouter(tags=["pages"])


@router.get("/", response_class=HTMLResponse, response_model=None)
async def dashboard(request: Request) -> Response:
    """Render the main dashboard.

    If Ollama is unreachable and there are no prior benchmark runs, redirect
    to the setup wizard. Otherwise show the dashboard with an error banner
    so users can still view existing results and retry the connection.
    """
    ollama_svc: OllamaService = request.app.state.ollama
    healthy = await ollama_svc.health_check()

    # Only redirect to setup if Ollama is down AND we have no results yet
    if not healthy:
        results_svc = getattr(request.app.state, "results_service", None)
        has_runs = False
        if results_svc:
            try:
                runs = await results_svc.get_runs(limit=1)
                has_runs = len(runs) > 0
            except Exception:
                pass
        if not has_runs:
            return RedirectResponse(url="/setup", status_code=302)

    templates = request.app.state.templates
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "ollama_ok": healthy},
    )


@router.get("/setup", response_class=HTMLResponse)
async def setup(request: Request) -> HTMLResponse:
    """Render the first-run setup wizard."""
    templates = request.app.state.templates
    ollama_svc: OllamaService = request.app.state.ollama
    healthy = await ollama_svc.health_check()
    return templates.TemplateResponse(
        "setup.html",
        {"request": request, "ollama_ok": healthy},
    )


@router.get("/hardware", response_class=HTMLResponse)
async def hardware_page(request: Request) -> HTMLResponse:
    """Render the hardware information page."""
    templates = request.app.state.templates
    return templates.TemplateResponse(
        "hardware.html",
        {"request": request},
    )


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request) -> HTMLResponse:
    """Render the settings page."""
    templates = request.app.state.templates
    return templates.TemplateResponse(
        "settings.html",
        {"request": request},
    )


@router.get("/compare", response_class=HTMLResponse)
async def compare_page(request: Request) -> HTMLResponse:
    """Render the model comparison page.

    Accepts optional query param ``?runs=1,2,3`` to pre-load a comparison.
    """
    templates = request.app.state.templates
    # Extract run IDs from query string if provided
    runs_param = request.query_params.get("runs", "")
    run_ids = ""
    if runs_param:
        # Validate that values are numeric
        parts = [p.strip() for p in runs_param.split(",") if p.strip().isdigit()]
        run_ids = ",".join(parts)

    return templates.TemplateResponse(
        "comparison.html",
        {"request": request, "run_ids": run_ids},
    )
