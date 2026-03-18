"""FastAPI router for model management.

Provides endpoints for listing local models, fetching model details,
checking hardware compatibility, downloading new models (with SSE progress),
and suggesting models based on available hardware.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from mlx_model_eval.config import Settings
from mlx_model_eval.deps import get_settings
from mlx_model_eval.models.mlx import (
    DownloadProgress,
    MLXModel,
    ModelCompatibility,
    ModelInfo,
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
            "name": "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "description": "Fast general-purpose, good for testing",
            "min_memory_gb": 4,
        },
        {
            "name": "mlx-community/Llama-3.1-8B-Instruct-4bit",
            "description": "Strong all-rounder",
            "min_memory_gb": 8,
        },
        {
            "name": "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "description": "Excellent multilingual support",
            "min_memory_gb": 8,
        },
        {
            "name": "mlx-community/gemma-2-9b-it-4bit",
            "description": "Google's efficient model",
            "min_memory_gb": 8,
        },
    ],
    "coding": [
        {
            "name": "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
            "description": "Ultra-fast code completion",
            "min_memory_gb": 3,
        },
        {
            "name": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            "description": "Strong coding model",
            "min_memory_gb": 8,
        },
        {
            "name": "mlx-community/CodeLlama-7b-Instruct-hf-4bit",
            "description": "Meta's code model",
            "min_memory_gb": 8,
        },
        {
            "name": "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit",
            "description": "Top-tier coding",
            "min_memory_gb": 16,
        },
    ],
    "vision": [
        {
            "name": "mlx-community/llava-v1.6-mistral-7b-4bit",
            "description": "Vision-language model",
            "min_memory_gb": 8,
        },
        {
            "name": "mlx-community/Llama-3.2-11B-Vision-Instruct-4bit",
            "description": "Meta's vision model",
            "min_memory_gb": 12,
        },
    ],
    "small": [
        {
            "name": "mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit",
            "description": "Minimal resources",
            "min_memory_gb": 2,
        },
        {
            "name": "mlx-community/Phi-3-mini-4k-instruct-4bit",
            "description": "Microsoft's efficient model",
            "min_memory_gb": 4,
        },
        {
            "name": "mlx-community/gemma-2-2b-it-4bit",
            "description": "Google's smallest",
            "min_memory_gb": 3,
        },
    ],
}

# ---------------------------------------------------------------------------
# Request / response helpers
# ---------------------------------------------------------------------------


class DownloadRequest(BaseModel):
    """Body for the POST /api/models/download endpoint."""

    repo_id: str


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


async def _list_local_models(request: Request) -> list[MLXModel]:
    """Fetch the list of locally-available MLX models."""
    mlx_svc = request.app.state.mlx
    try:
        raw_models = await mlx_svc.list_models()
    except Exception as exc:
        logger.error("Failed to list MLX models: %s", exc)
        return []

    models: list[MLXModel] = []
    for m in raw_models:
        name = str(m.get("name", "") or m.get("model", ""))
        size = int(m.get("size", 0) or 0)
        param_size = str(m.get("parameter_size", ""))
        quantization = str(m.get("quantization", ""))
        repo_id = str(m.get("repo_id", name))
        local_path = str(m.get("local_path", ""))

        models.append(
            MLXModel(
                name=name,
                size=size,
                parameter_size=param_size,
                parameter_size_b=parse_parameter_size(param_size),
                quantization=quantization,
                repo_id=repo_id,
                local_path=local_path,
            )
        )
    return models


async def _show_model(name: str, request: Request) -> ModelInfo:
    """Fetch detailed info for a single model via MLXService.show_model()."""
    mlx_svc = request.app.state.mlx
    try:
        response = await mlx_svc.show_model(name)
    except Exception as exc:
        logger.error("Failed to show model %s: %s", name, exc)
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found") from exc

    config = response.get("config", {})
    chat_template = response.get("chat_template", "")
    architectures = [a.lower() for a in response.get("architectures", [])]
    model_type = config.get("model_type", "").lower()
    num_ctx = int(response.get("max_position_embeddings", 4096))

    # Determine capabilities
    capabilities: list[str] = ["completion"]
    has_vision = False
    has_tools = False

    # Check for vision support
    vision_markers = ["clip", "vision", "llava", "visual", "pixtral", "vlm"]
    if any(marker in arch for arch in architectures for marker in vision_markers):
        has_vision = True
        capabilities.append("vision")
    if not has_vision and any(marker in model_type for marker in vision_markers):
        has_vision = True
        capabilities.append("vision")
    if not has_vision and any(marker in name.lower() for marker in ["vision", "llava", "vlm"]):
        has_vision = True
        capabilities.append("vision")

    # Check for tool/function calling support in chat template
    if isinstance(chat_template, str) and any(
        marker in chat_template.lower()
        for marker in ["tool_call", "<|tool", "functions", "tools"]
    ):
        has_tools = True
        capabilities.append("tools")

    # Extract parameter size info from model name
    from mlx_model_eval.models.mlx import extract_model_info_from_name
    name_info = extract_model_info_from_name(name)

    return ModelInfo(
        name=name,
        capabilities=capabilities,
        num_ctx=num_ctx,
        parameter_size=name_info.get("parameter_size", ""),
        family=response.get("model_type", ""),
        tokenizer_type=response.get("tokenizer_config", {}).get("tokenizer_class", ""),
        template=chat_template if isinstance(chat_template, str) else "",
        system="",
        has_vision=has_vision,
        has_tools=has_tools,
    )


def _estimate_required_memory(model: MLXModel) -> int:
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
    model: MLXModel,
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
    local_models = await _list_local_models(request)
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
async def api_list_models(request: Request, settings: Settings = Depends(get_settings)):
    """Return JSON list of local models with parsed info."""
    models = await _list_local_models(request)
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
async def api_model_info(name: str, request: Request, settings: Settings = Depends(get_settings)):
    """Return detailed model info from MLXService.show_model()."""
    info = await _show_model(name, request)
    return info.model_dump()


@router.get("/api/models/{name:path}/defaults")
async def api_model_defaults(name: str, request: Request, settings: Settings = Depends(get_settings)):
    """Return recommended benchmark defaults for a model.

    Looks up the model family in the known defaults database, falling back
    to parameter-size heuristics when the model is not recognised.
    """
    # Try to determine parameter size from locally available model info
    param_size_b = 0.0
    models = await _list_local_models(request)
    for m in models:
        if m.name == name:
            param_size_b = m.parameter_size_b
            break

    defaults = get_model_defaults(name, param_size_b=param_size_b)
    return defaults


@router.get("/api/models/{name:path}/compatibility")
async def api_model_compatibility(name: str, request: Request, settings: Settings = Depends(get_settings)):
    """Check hardware compatibility for a specific model."""
    models = await _list_local_models(request)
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


@router.post("/api/models/download")
async def api_download_model(body: DownloadRequest, request: Request):
    """Stream model download progress as Server-Sent Events (SSE).

    The client connects and receives ``data: {...}`` messages with
    :class:`DownloadProgress` JSON payloads.  A final event with
    ``status: "success"`` is sent on completion.
    """
    repo_id = body.repo_id.strip()
    if not repo_id:
        raise HTTPException(status_code=400, detail="repo_id is required")

    mlx_svc = request.app.state.mlx

    async def _event_generator():
        try:
            progress = DownloadProgress(status="starting", repo_id=repo_id, percent=0.0)
            yield f"data: {progress.model_dump_json()}\n\n"

            await mlx_svc.download_model(repo_id)

            final = DownloadProgress(status="success", repo_id=repo_id, percent=100.0)
            yield f"data: {final.model_dump_json()}\n\n"

        except Exception as exc:
            logger.error("Download failed for %s: %s", repo_id, exc)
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
