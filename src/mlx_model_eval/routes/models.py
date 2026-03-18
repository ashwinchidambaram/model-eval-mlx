"""FastAPI router for model management.

Provides endpoints for listing local models, fetching model details,
checking hardware compatibility, pulling new models (with SSE progress),
and suggesting models based on available hardware.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from ollama import AsyncClient
from pydantic import BaseModel

from mlx_model_eval.config import Settings
from mlx_model_eval.deps import get_settings
from mlx_model_eval.models.ollama import (
    ModelCompatibility,
    ModelInfo,
    OllamaModel,
    PullProgress,
    parse_parameter_size,
)
from mlx_model_eval.services.model_defaults import get_model_defaults
logger = logging.getLogger(__name__)

router = APIRouter(tags=["models"])

# ---------------------------------------------------------------------------
# Curated model suggestions by use-case
# ---------------------------------------------------------------------------

MODEL_SUGGESTIONS: dict[str, list[dict[str, Any]]] = {
    "general": [
        {
            "name": "llama3.2:3b",
            "description": "Fast general-purpose, good for testing",
            "min_memory_gb": 4,
        },
        {
            "name": "llama3.1:8b",
            "description": "Strong all-rounder",
            "min_memory_gb": 8,
        },
        {
            "name": "qwen2.5:7b",
            "description": "Excellent multilingual support",
            "min_memory_gb": 8,
        },
        {
            "name": "gemma2:9b",
            "description": "Google's efficient model",
            "min_memory_gb": 8,
        },
    ],
    "coding": [
        {
            "name": "qwen2.5-coder:1.5b",
            "description": "Ultra-fast code completion",
            "min_memory_gb": 3,
        },
        {
            "name": "qwen2.5-coder:7b",
            "description": "Strong coding model",
            "min_memory_gb": 8,
        },
        {
            "name": "codellama:7b",
            "description": "Meta's code model",
            "min_memory_gb": 8,
        },
        {
            "name": "deepseek-coder-v2:16b",
            "description": "Top-tier coding",
            "min_memory_gb": 16,
        },
    ],
    "vision": [
        {
            "name": "llava:7b",
            "description": "Vision-language model",
            "min_memory_gb": 8,
        },
        {
            "name": "llama3.2-vision:11b",
            "description": "Meta's vision model",
            "min_memory_gb": 12,
        },
    ],
    "small": [
        {
            "name": "tinyllama:1.1b",
            "description": "Minimal resources",
            "min_memory_gb": 2,
        },
        {
            "name": "phi3:mini",
            "description": "Microsoft's efficient model",
            "min_memory_gb": 4,
        },
        {
            "name": "gemma2:2b",
            "description": "Google's smallest",
            "min_memory_gb": 3,
        },
    ],
}

# ---------------------------------------------------------------------------
# Request / response helpers
# ---------------------------------------------------------------------------


class PullRequest(BaseModel):
    """Body for the POST /api/models/pull endpoint."""

    name: str


def _format_size(size_bytes: int) -> str:
    """Format byte count to human-readable string (e.g., 4.2 GB)."""
    if size_bytes <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    idx = 0
    size = float(size_bytes)
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024
        idx += 1
    return f"{size:.1f} {units[idx]}"


async def _list_local_models(settings: Settings) -> list[OllamaModel]:
    """Fetch the list of locally-available Ollama models."""
    client = AsyncClient(host=settings.ollama_host)
    try:
        response = await client.list()
    except Exception as exc:
        logger.error("Failed to list Ollama models: %s", exc)
        return []

    # The ollama SDK may return a ListResponse object or a dict
    if isinstance(response, dict):
        raw_models = response.get("models", [])
    elif hasattr(response, "models"):
        raw_models = response.models or []
    else:
        raw_models = []

    def _getattr_or_get(obj, key, default=""):
        """Get attribute from Pydantic model or dict key."""
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    models: list[OllamaModel] = []
    for m in raw_models:
        # The SDK uses 'model' attr, not 'name'
        name = str(_getattr_or_get(m, "name", "") or _getattr_or_get(m, "model", ""))
        digest = str(_getattr_or_get(m, "digest", ""))[:12]
        size = _getattr_or_get(m, "size", 0) or 0
        modified_at = _getattr_or_get(m, "modified_at", "")
        # modified_at may be a datetime object — convert to string
        if hasattr(modified_at, "isoformat"):
            modified_at = modified_at.isoformat()
        modified_at = str(modified_at)

        details = _getattr_or_get(m, "details", {})
        if details and not isinstance(details, dict):
            details = details.model_dump() if hasattr(details, "model_dump") else {}
        param_size = details.get("parameter_size", "") if isinstance(details, dict) else ""
        quantization = details.get("quantization_level", "") if isinstance(details, dict) else ""
        family = details.get("family", "") if isinstance(details, dict) else ""

        models.append(
            OllamaModel(
                name=name,
                digest=digest,
                size=size,
                parameter_size=param_size,
                parameter_size_b=parse_parameter_size(param_size),
                quantization=quantization,
                family=family,
                modified_at=modified_at,
            )
        )
    return models


async def _show_model(name: str, settings: Settings) -> ModelInfo:
    """Fetch detailed info for a single model via ollama.show()."""
    client = AsyncClient(host=settings.ollama_host)
    try:
        response = await client.show(name)
    except Exception as exc:
        logger.error("Failed to show model %s: %s", name, exc)
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found") from exc

    details = response.get("details", {})
    model_info = response.get("model_info", {})
    template = response.get("template", "")
    system = response.get("system", "")

    # Determine capabilities from template and model_info
    capabilities: list[str] = ["completion"]  # all models support completion
    has_vision = False
    has_tools = False

    # Check for vision support
    families = details.get("families", []) or []
    if any("clip" in f.lower() for f in families):
        has_vision = True
        capabilities.append("vision")

    # Check projector architecture keys (common in vision models)
    for key in model_info:
        if "clip" in key.lower() or "vision" in key.lower() or "projector" in key.lower():
            if not has_vision:
                has_vision = True
                capabilities.append("vision")
            break

    # Check for tool/function calling support in template
    if template and any(
        marker in template.lower()
        for marker in ["<tool_call>", "<|tool", "functions", "tools"]
    ):
        has_tools = True
        capabilities.append("tools")

    # Extract num_ctx from model_info
    num_ctx = 4096
    for key, value in model_info.items():
        if "context_length" in key:
            try:
                num_ctx = int(value)
            except (ValueError, TypeError):
                pass
            break

    return ModelInfo(
        name=name,
        capabilities=capabilities,
        num_ctx=num_ctx,
        parameter_size=details.get("parameter_size", ""),
        family=details.get("family", ""),
        format=details.get("format", ""),
        template=template,
        system=system,
        has_vision=has_vision,
        has_tools=has_tools,
    )


def _estimate_required_memory(model: OllamaModel) -> int:
    """Estimate the memory required to run a model.

    Uses a rough heuristic: the GGUF file size is a reasonable lower-bound for
    required VRAM/RAM since quantised weights must be loaded plus KV-cache
    overhead. We add ~20 % overhead for the runtime context.
    """
    if model.size > 0:
        return int(model.size * 1.2)
    # Fallback: estimate from parameter count (assuming Q4 quantisation ~ 0.5 B/param)
    if model.parameter_size_b > 0:
        bytes_per_param = 0.5  # rough Q4 estimate
        return int(model.parameter_size_b * 1e9 * bytes_per_param * 1.2)
    return 0


def _compute_compatibility(
    model: OllamaModel,
    available_memory: int,
) -> ModelCompatibility:
    """Compute a compatibility result for *model* against available memory."""
    required = _estimate_required_memory(model)
    notes: list[str] = []

    if required == 0:
        return ModelCompatibility(
            model=model,
            required_memory=required,
            available_memory=available_memory,
            tier="unknown",
            can_run=True,
            notes=["Cannot estimate memory requirements"],
        )

    if available_memory <= 0:
        return ModelCompatibility(
            model=model,
            required_memory=required,
            available_memory=0,
            tier="unknown",
            can_run=True,
            notes=["Cannot determine available memory"],
        )

    ratio = available_memory / required if required > 0 else 0

    if ratio >= 3.0:
        tier = "excellent"
        notes.append("Plenty of headroom for large context windows")
    elif ratio >= 2.0:
        tier = "good"
        notes.append("Comfortable fit with room for context")
    elif ratio >= 1.3:
        tier = "marginal"
        notes.append("May work but limited context window")
    elif ratio >= 1.0:
        tier = "poor"
        notes.append("Tight fit; expect slow performance or OOM with large contexts")
    else:
        tier = "incompatible"
        notes.append(
            f"Model needs ~{_format_size(required)} but only "
            f"{_format_size(available_memory)} available"
        )

    can_run = tier != "incompatible"

    return ModelCompatibility(
        model=model,
        required_memory=required,
        available_memory=available_memory,
        tier=tier,
        can_run=can_run,
        notes=notes,
    )


async def _get_available_memory(settings: Settings) -> int:
    """Return the total available memory (RAM, or unified memory on Apple Silicon).

    Uses psutil to gather system memory information.
    """
    try:
        import psutil

        mem = psutil.virtual_memory()
        return mem.available
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# HTML page route
# ---------------------------------------------------------------------------


@router.get("/models", response_class=HTMLResponse)
async def models_page(request: Request, settings: Settings = Depends(get_settings)):
    """Render the Models management page."""
    local_models = await _list_local_models(settings)
    available_memory = await _get_available_memory(settings)

    compatibility_list = [
        _compute_compatibility(m, available_memory) for m in local_models
    ]

    templates = request.app.state.templates
    return templates.TemplateResponse(
        "models.html",
        {
            "request": request,
            "models": compatibility_list,
            "suggestions": MODEL_SUGGESTIONS,
            "available_memory": available_memory,
            "available_memory_display": _format_size(available_memory),
            "format_size": _format_size,
        },
    )


# ---------------------------------------------------------------------------
# JSON API routes
# ---------------------------------------------------------------------------


@router.get("/api/models")
async def api_list_models(settings: Settings = Depends(get_settings)):
    """Return JSON list of local models with parsed info."""
    models = await _list_local_models(settings)
    return {
        "models": [m.model_dump() for m in models],
        "count": len(models),
    }


@router.get("/api/models/suggestions")
async def api_model_suggestions(settings: Settings = Depends(get_settings)):
    """Return model suggestions filtered by available hardware memory.

    Models whose ``min_memory_gb`` exceeds the available memory are marked
    as ``available: false`` so the UI can grey them out.
    """
    available = await _get_available_memory(settings)
    available_gb = available / (1024**3) if available > 0 else 0

    result: dict[str, list[dict[str, Any]]] = {}
    for category, suggestions in MODEL_SUGGESTIONS.items():
        enriched: list[dict[str, Any]] = []
        for s in suggestions:
            entry = dict(s)
            entry["available"] = available_gb >= s["min_memory_gb"]
            enriched.append(entry)
        result[category] = enriched

    return {
        "suggestions": result,
        "available_memory_gb": round(available_gb, 1),
    }


@router.get("/api/models/{name:path}/info")
async def api_model_info(name: str, settings: Settings = Depends(get_settings)):
    """Return detailed model info from ollama.show()."""
    info = await _show_model(name, settings)
    return info.model_dump()


@router.get("/api/models/{name:path}/defaults")
async def api_model_defaults(name: str, settings: Settings = Depends(get_settings)):
    """Return recommended benchmark defaults for a model.

    Looks up the model family in the known defaults database, falling back
    to parameter-size heuristics when the model is not recognised.
    """
    # Try to determine parameter size from locally available model info
    param_size_b = 0.0
    models = await _list_local_models(settings)
    for m in models:
        if m.name == name:
            param_size_b = m.parameter_size_b
            break

    defaults = get_model_defaults(name, param_size_b=param_size_b)
    return defaults


@router.get("/api/models/{name:path}/compatibility")
async def api_model_compatibility(name: str, settings: Settings = Depends(get_settings)):
    """Check hardware compatibility for a specific model."""
    models = await _list_local_models(settings)
    target = None
    for m in models:
        if m.name == name:
            target = m
            break

    if target is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found locally")

    available_memory = await _get_available_memory(settings)
    compat = _compute_compatibility(target, available_memory)

    return {
        "model": compat.model.model_dump(),
        "required_memory": compat.required_memory,
        "required_memory_display": _format_size(compat.required_memory),
        "available_memory": compat.available_memory,
        "available_memory_display": _format_size(compat.available_memory),
        "tier": compat.tier,
        "can_run": compat.can_run,
        "notes": compat.notes,
    }


@router.post("/api/models/pull")
async def api_pull_model(body: PullRequest, settings: Settings = Depends(get_settings)):
    """Stream model pull progress as Server-Sent Events (SSE).

    The client connects and receives ``data: {...}`` messages with
    :class:`PullProgress` JSON payloads.  A final event with
    ``status: "success"`` is sent on completion.
    """
    model_name = body.name.strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="Model name is required")

    async def _event_generator():
        client = AsyncClient(host=settings.ollama_host)
        try:
            async for chunk in await client.pull(model_name, stream=True):
                status = chunk.get("status", "")
                total = chunk.get("total", 0)
                completed = chunk.get("completed", 0)
                digest = chunk.get("digest", "")

                percent = 0.0
                if total and total > 0:
                    percent = round((completed / total) * 100, 1)

                progress = PullProgress(
                    status=status,
                    digest=digest,
                    total=total,
                    completed=completed,
                    percent=percent,
                )
                yield f"data: {progress.model_dump_json()}\n\n"

            # Final success event
            final = PullProgress(status="success", percent=100.0)
            yield f"data: {final.model_dump_json()}\n\n"

        except Exception as exc:
            logger.error("Pull failed for %s: %s", model_name, exc)
            error_payload = json.dumps({"status": "error", "message": str(exc)})
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
