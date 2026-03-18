"""Hardware API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from mlx_model_eval.models.system import CompatibilityResult, SystemSnapshot
from mlx_model_eval.services.hardware_service import (
    check_compatibility,
    detect_hardware,
)
from mlx_model_eval.services.ollama_service import OllamaService

router = APIRouter(prefix="/api/hardware", tags=["hardware"])


@router.get("", response_model=SystemSnapshot)
async def hardware_snapshot() -> SystemSnapshot:
    """Return a point-in-time hardware snapshot."""
    return detect_hardware()


def _fmt_bytes(n: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


@router.get("/html")
async def hardware_html() -> HTMLResponse:
    """Return hardware info as an HTML fragment for dashboard embedding."""
    hw = detect_hardware()
    gpu_html = ""
    if hw.gpu:
        mem = f" ({_fmt_bytes(hw.gpu.memory_total)})"
        label = "Unified" if hw.gpu.is_unified else hw.gpu.vendor.upper()
        gpu_html = f'<dt>GPU</dt><dd>{hw.gpu.name} · {label}{mem}</dd>'
    else:
        gpu_html = '<dt>GPU</dt><dd>Not detected</dd>'

    html = f"""<dl id="hw-summary">
      <dt>CPU</dt><dd>{hw.cpu_name} · {hw.cpu_cores} cores</dd>
      <dt>RAM</dt><dd>{_fmt_bytes(hw.ram_total)} total · {_fmt_bytes(hw.ram_available)} available</dd>
      <dt>Disk</dt><dd>{_fmt_bytes(hw.disk_total)} total · {_fmt_bytes(hw.disk_free)} free</dd>
      {gpu_html}
    </dl>"""
    return HTMLResponse(content=html)


@router.get("/compatibility/{model_name:path}", response_model=CompatibilityResult)
async def compatibility_check(model_name: str, request: Request) -> CompatibilityResult:
    """Check whether *model_name* can comfortably run on this machine."""
    ollama_svc: OllamaService = request.app.state.ollama

    # We need the model size; pull it from Ollama's model list
    models = await ollama_svc.list_models()
    model_size: int | None = None
    name_lower = model_name.lower()
    for m in models:
        m_name = str(m.get("name", "") or m.get("model", "")).lower()
        if m_name == name_lower or m_name.startswith(name_lower + ":"):
            model_size = int(m.get("size", 0))
            break

    if model_size is None or model_size == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found locally or has unknown size.",
        )

    settings = request.app.state.settings
    return check_compatibility(
        model_name=model_name,
        model_size_bytes=model_size,
        num_ctx=settings.default_num_ctx,
    )
