"""System resource monitoring service.

Runs a background thread that periodically samples CPU, RAM, disk, and GPU
metrics via :mod:`psutil`, then pushes :class:`SystemSnapshot` objects into
an :class:`asyncio.Queue` so that async consumers (SSE streams, REST
endpoints) can read them without blocking.
"""

from __future__ import annotations

import asyncio
import logging
import platform
import subprocess
import threading
import time
from datetime import datetime, timezone
from typing import AsyncIterator, Optional

import psutil

from ..models.system import GpuInfo, SystemSnapshot

logger = logging.getLogger(__name__)


class MonitorService:
    """Monitors system resources in a background thread, pushes snapshots to an asyncio Queue."""

    def __init__(self, interval: float = 0.5, maxsize: int = 1000) -> None:
        self.interval = interval
        self._queue: asyncio.Queue[SystemSnapshot] = asyncio.Queue(maxsize=maxsize)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False
        # Cache the CPU name – it never changes at runtime.
        self._cpu_name: str = self._resolve_cpu_name()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start the monitoring thread.

        Parameters
        ----------
        loop:
            The running asyncio event loop.  Used by
            :pymethod:`call_soon_threadsafe` to enqueue snapshots from the
            background thread.
        """
        if self._running:
            logger.warning("MonitorService is already running")
            return

        self._loop = loop
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="monitor-service",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "MonitorService started (interval=%.2fs, maxsize=%d)",
            self.interval,
            self._queue.maxsize,
        )

    def stop(self) -> None:
        """Stop the monitoring thread and wait for it to finish."""
        if not self._running:
            return
        self._stop_event.set()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                logger.warning("MonitorService thread did not stop within timeout")
            self._thread = None
        logger.info("MonitorService stopped")

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _monitor_loop(self) -> None:
        """Background thread loop that samples system metrics."""
        # Prime psutil's per-CPU counters so the first real sample is valid.
        psutil.cpu_percent(interval=None)

        while not self._stop_event.is_set():
            try:
                snapshot = self._take_snapshot()
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(self._enqueue, snapshot)
            except Exception:
                logger.debug("MonitorService snapshot failed", exc_info=True)
            # Sleep until the next tick or until told to stop.
            self._stop_event.wait(self.interval)

    def _enqueue(self, snapshot: SystemSnapshot) -> None:
        """Thread-safe enqueue invoked via ``call_soon_threadsafe``."""
        try:
            self._queue.put_nowait(snapshot)
        except asyncio.QueueFull:
            # Drop the oldest item, then try again.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(snapshot)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------

    def _take_snapshot(self) -> SystemSnapshot:
        """Collect a point-in-time system resource snapshot using psutil."""
        # CPU
        cpu_percent = psutil.cpu_percent(interval=None)
        cpu_freq = psutil.cpu_freq()
        cpu_count = psutil.cpu_count(logical=True)

        # RAM
        mem = psutil.virtual_memory()

        # Disk
        disk = psutil.disk_usage("/")

        # GPU (best-effort)
        gpu = self._detect_gpu()

        return SystemSnapshot(
            cpu_name=self._cpu_name,
            cpu_cores=cpu_count or 0,
            cpu_freq_mhz=cpu_freq.current if cpu_freq else 0.0,
            cpu_percent=cpu_percent,
            ram_total=mem.total,
            ram_available=mem.available,
            ram_used=mem.used,
            ram_percent=mem.percent,
            disk_total=disk.total,
            disk_free=disk.free,
            gpu=gpu,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    # ------------------------------------------------------------------
    # GPU detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_gpu() -> Optional[GpuInfo]:
        """Try to detect GPU information.

        Attempts, in order:
        1. NVIDIA via ``pynvml``
        2. Apple Silicon (unified memory) via ``sysctl``
        3. Returns ``None`` if nothing is detected.
        """
        # --- NVIDIA ---
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            gpu = GpuInfo(
                name=name,
                vendor="nvidia",
                memory_total=mem_info.total,
                memory_used=mem_info.used,
                memory_free=mem_info.free,
                utilization=float(util.gpu),
            )
            pynvml.nvmlShutdown()
            return gpu
        except Exception:
            pass

        # --- Apple Silicon ---
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            try:
                result = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                chip_name = (
                    result.stdout.strip() if result.returncode == 0 else "Apple Silicon"
                )
            except Exception:
                chip_name = "Apple Silicon"

            mem = psutil.virtual_memory()
            return GpuInfo(
                name=chip_name,
                vendor="apple",
                memory_total=mem.total,
                memory_used=mem.used,
                memory_free=mem.available,
                utilization=0.0,
                is_unified=True,
            )

        return None

    # ------------------------------------------------------------------
    # CPU name helper
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_cpu_name() -> str:
        """Best-effort CPU brand string (cached at init time)."""
        if platform.system() == "Darwin":
            try:
                return subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    text=True,
                    timeout=5,
                ).strip()
            except Exception:
                pass
        # Linux
        try:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass

        return platform.processor() or "Unknown CPU"

    # ------------------------------------------------------------------
    # Async consumer API
    # ------------------------------------------------------------------

    async def get_snapshot(self) -> Optional[SystemSnapshot]:
        """Return the most recent snapshot in the queue, discarding older ones.

        Returns ``None`` when the queue is empty.
        """
        latest: Optional[SystemSnapshot] = None
        try:
            while not self._queue.empty():
                latest = self._queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        return latest

    async def stream_snapshots(self) -> AsyncIterator[SystemSnapshot]:
        """Async generator that yields snapshots as they arrive.

        Blocks (with a 2-second timeout) waiting for the next item.  Stops
        when the service is no longer running.
        """
        while self._running:
            try:
                snapshot = await asyncio.wait_for(self._queue.get(), timeout=2.0)
                yield snapshot
            except asyncio.TimeoutError:
                continue

    @property
    def is_running(self) -> bool:  # noqa: D401
        """Whether the background monitoring thread is active."""
        return self._running
