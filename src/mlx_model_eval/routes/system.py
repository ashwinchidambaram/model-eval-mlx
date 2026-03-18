"""System monitoring API routes.

Provides REST and Server-Sent Events (SSE) endpoints for real-time system
resource data produced by :class:`MonitorService`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import StreamingResponse

from ..models.system import GpuInfo, SystemSnapshot
from ..services.monitor_service import MonitorService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/system", tags=["system"])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEARTBEAT_INTERVAL = 15.0  # seconds


def _get_monitor(request: Request) -> MonitorService:
    """Extract the :class:`MonitorService` from ``app.state``.

    Raises :class:`HTTPException` (503) if the service is not available.
    """
    monitor: MonitorService | None = getattr(request.app.state, "monitor", None)
    if monitor is None or not monitor.is_running:
        raise HTTPException(
            status_code=503,
            detail="System monitor is not running.",
        )
    return monitor


# ---------------------------------------------------------------------------
# GET /api/system/snapshot
# ---------------------------------------------------------------------------

@router.get("/snapshot", response_model=SystemSnapshot)
async def system_snapshot(request: Request) -> SystemSnapshot:
    """Return the latest system resource snapshot.

    If the monitoring queue is empty a fresh snapshot is taken synchronously
    (via the service's internal method) so the caller always receives data.
    """
    monitor = _get_monitor(request)
    snapshot = await monitor.get_snapshot()
    if snapshot is None:
        # Queue was empty – take a one-off reading so we still return data.
        snapshot = monitor._take_snapshot()
    return snapshot


# ---------------------------------------------------------------------------
# GET /api/system/stream  (SSE)
# ---------------------------------------------------------------------------

@router.get("/stream")
async def system_stream(request: Request) -> StreamingResponse:
    """Stream system snapshots as Server-Sent Events.

    The response is an SSE stream (``text/event-stream``) that emits a
    ``data:`` frame each time a new snapshot is available.  A heartbeat
    comment (``: keepalive``) is sent every 15 seconds if no data has been
    produced, keeping the connection alive through proxies that would
    otherwise time it out.
    """
    monitor = _get_monitor(request)

    async def _event_generator() -> AsyncIterator[str]:
        last_send = time.monotonic()

        while monitor.is_running:
            # Check whether the client has disconnected.
            if await request.is_disconnected():
                logger.debug("SSE client disconnected")
                break

            try:
                snapshot = await asyncio.wait_for(
                    monitor._queue.get(), timeout=1.0
                )
                payload = snapshot.model_dump_json()
                yield f"data: {payload}\n\n"
                last_send = time.monotonic()
            except asyncio.TimeoutError:
                # No data within the polling window.  Send a keepalive if
                # enough time has elapsed since the last transmission.
                if time.monotonic() - last_send >= _HEARTBEAT_INTERVAL:
                    yield ": keepalive\n\n"
                    last_send = time.monotonic()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


# ---------------------------------------------------------------------------
# GET /api/system/gpu
# ---------------------------------------------------------------------------

@router.get("/gpu")
async def system_gpu(request: Request) -> dict:
    """Return GPU-specific information.

    Returns a JSON object with the GPU details.  If no GPU is detected the
    response body includes ``"gpu": null`` with a descriptive message.
    """
    monitor = _get_monitor(request)
    snapshot = await monitor.get_snapshot()
    if snapshot is None:
        snapshot = monitor._take_snapshot()

    if snapshot.gpu is None:
        return {
            "gpu": None,
            "message": "No GPU detected on this system.",
        }

    return {
        "gpu": snapshot.gpu.model_dump(),
        "message": _gpu_summary(snapshot.gpu),
    }


def _gpu_summary(gpu: GpuInfo) -> str:
    """Build a short human-readable GPU summary string."""
    parts = [gpu.name]
    if gpu.memory_total > 0:
        total_gib = gpu.memory_total / (1024**3)
        parts.append(f"{total_gib:.1f} GiB total")
    if gpu.is_unified:
        parts.append("unified memory")
    if gpu.utilization > 0:
        parts.append(f"{gpu.utilization:.0f}% utilization")
    return " | ".join(parts)
