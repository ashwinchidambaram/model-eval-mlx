"""Settings API routes – read, update, and test connection."""

from __future__ import annotations

import json
from typing import Any

import aiosqlite
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from mlx_model_eval.deps import get_db, get_settings
from mlx_model_eval.config import Settings
from mlx_model_eval.services.ollama_service import OllamaService

router = APIRouter(prefix="/api/settings", tags=["settings"])


# ---------------------------------------------------------------------------
# Response / request schemas
# ---------------------------------------------------------------------------

class SettingsResponse(BaseModel):
    ollama_host: str
    quality_weight: float
    performance_weight: float
    default_max_tokens: int
    default_temperature: float
    default_seed: int
    default_num_ctx: int
    prompt_timeout: int
    vision_timeout: int
    judge_api_key: str
    judge_api_url: str
    judge_model: str
    judge_concurrency: int


class SettingsUpdate(BaseModel):
    ollama_host: str | None = None
    quality_weight: float | None = None
    performance_weight: float | None = None
    default_max_tokens: int | None = None
    default_temperature: float | None = None
    default_seed: int | None = None
    default_num_ctx: int | None = None
    prompt_timeout: int | None = None
    vision_timeout: int | None = None
    judge_api_key: str | None = None
    judge_api_url: str | None = None
    judge_model: str | None = None
    judge_concurrency: int | None = None


class ConnectionTestResult(BaseModel):
    success: bool
    message: str
    version: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _settings_to_response(s: Settings) -> SettingsResponse:
    return SettingsResponse(
        ollama_host=s.ollama_host,
        quality_weight=s.quality_weight,
        performance_weight=s.performance_weight,
        default_max_tokens=s.default_max_tokens,
        default_temperature=s.default_temperature,
        default_seed=s.default_seed,
        default_num_ctx=s.default_num_ctx,
        prompt_timeout=s.prompt_timeout,
        vision_timeout=s.vision_timeout,
        judge_api_key=s.judge_api_key,
        judge_api_url=s.judge_api_url,
        judge_model=s.judge_model,
        judge_concurrency=s.judge_concurrency,
    )


async def _persist_settings(db: aiosqlite.Connection, updates: dict[str, Any]) -> None:
    """Write each changed key into the ``settings`` table."""
    for key, value in updates.items():
        serialized = json.dumps(value) if not isinstance(value, str) else value
        await db.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, serialized),
        )
    await db.commit()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("", response_model=SettingsResponse)
async def get_current_settings(
    settings: Settings = Depends(get_settings),
) -> SettingsResponse:
    """Return the current application settings."""
    return _settings_to_response(settings)


@router.put("", response_model=SettingsResponse)
async def update_settings(
    body: SettingsUpdate,
    request: Request,
    db: aiosqlite.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SettingsResponse:
    """Update one or more settings.

    Changed values are applied to the in-memory ``Settings`` object *and*
    persisted to the ``settings`` table so they survive restarts.
    """
    updates = body.model_dump(exclude_none=True)
    if not updates:
        return _settings_to_response(settings)

    # Apply to the live Settings instance
    for key, value in updates.items():
        if hasattr(settings, key):
            object.__setattr__(settings, key, value)

    # If the Ollama host changed, recreate the service
    if "ollama_host" in updates:
        request.app.state.ollama = OllamaService(host=settings.ollama_host)

    await _persist_settings(db, updates)
    return _settings_to_response(settings)


@router.post("/test-connection", response_model=ConnectionTestResult)
async def test_connection(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ConnectionTestResult:
    """Test connectivity to the configured Ollama instance."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5.0) as http:
            resp = await http.get(f"{settings.ollama_host.rstrip('/')}/api/version")
            if resp.status_code == 200:
                data = resp.json()
                version = data.get("version", "unknown")
                return ConnectionTestResult(
                    success=True,
                    message=f"Connected to Ollama v{version}",
                    version=version,
                )
            return ConnectionTestResult(
                success=False,
                message=f"Ollama returned HTTP {resp.status_code}",
            )
    except httpx.ConnectError:
        return ConnectionTestResult(
            success=False,
            message=f"Cannot connect to {settings.ollama_host}. Is Ollama running?",
        )
    except Exception as exc:
        return ConnectionTestResult(
            success=False,
            message=f"Connection failed: {exc}",
        )
