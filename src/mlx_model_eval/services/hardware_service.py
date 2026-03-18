"""Hardware detection with pluggable GPU strategies."""

from __future__ import annotations

import logging
import platform
import subprocess
from abc import ABC, abstractmethod
from datetime import datetime, timezone

import psutil

from mlx_model_eval.models.system import CompatibilityResult, GpuInfo, SystemSnapshot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU detection strategies
# ---------------------------------------------------------------------------

class GpuDetector(ABC):
    """Base class for GPU detection backends."""

    @abstractmethod
    def available(self) -> bool:
        """Return ``True`` when this detector's prerequisites are met."""

    @abstractmethod
    def detect(self) -> GpuInfo | None:
        """Attempt detection and return info, or ``None`` on failure."""


class NvidiaDetector(GpuDetector):
    """Detect NVIDIA GPUs via ``pynvml``."""

    def available(self) -> bool:
        try:
            import pynvml  # noqa: F401
            return True
        except ImportError:
            return False

    def detect(self) -> GpuInfo | None:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            info = GpuInfo(
                name=name,
                vendor="nvidia",
                memory_total=mem.total,
                memory_used=mem.used,
                memory_free=mem.free,
                utilization=float(util.gpu),
            )
            pynvml.nvmlShutdown()
            return info
        except Exception:
            logger.debug("NVIDIA detection failed", exc_info=True)
            return None


class AppleSiliconDetector(GpuDetector):
    """Detect Apple Silicon unified memory via ``sysctl``."""

    def available(self) -> bool:
        return platform.system() == "Darwin" and platform.machine() == "arm64"

    def detect(self) -> GpuInfo | None:
        try:
            # Total physical memory (unified for CPU + GPU)
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"], text=True
                ).strip()
            )

            # Chip name (e.g. "Apple M2 Pro")
            chip_name = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()

            # Available memory approximation via psutil
            vm = psutil.virtual_memory()

            return GpuInfo(
                name=chip_name,
                vendor="apple",
                memory_total=mem_bytes,
                memory_used=vm.used,
                memory_free=vm.available,
                utilization=0.0,  # GPU utilization not separately measurable
                is_unified=True,
            )
        except Exception:
            logger.debug("Apple Silicon detection failed", exc_info=True)
            return None


class AmdDetector(GpuDetector):
    """Detect AMD GPUs via ``rocm-smi`` (Linux only)."""

    def available(self) -> bool:
        if platform.system() != "Linux":
            return False
        try:
            subprocess.check_output(["rocm-smi", "--showid"], stderr=subprocess.DEVNULL)
            return True
        except (FileNotFoundError, subprocess.CalledProcessError):
            return False

    def detect(self) -> GpuInfo | None:
        try:
            output = subprocess.check_output(
                ["rocm-smi", "--showmeminfo", "vram", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            import json
            data = json.loads(output)
            # rocm-smi JSON structure varies; attempt common keys
            card_key = next(iter(data), None)
            if card_key is None:
                return None
            card = data[card_key]
            total = int(card.get("VRAM Total Memory (B)", 0))
            used = int(card.get("VRAM Total Used Memory (B)", 0))
            name_out = subprocess.check_output(
                ["rocm-smi", "--showproductname"], text=True, stderr=subprocess.DEVNULL
            )
            name = "AMD GPU"
            for line in name_out.splitlines():
                if "Card" in line or "GPU" in line:
                    parts = line.split(":")
                    if len(parts) >= 2:
                        name = parts[-1].strip()
                        break
            return GpuInfo(
                name=name,
                vendor="amd",
                memory_total=total,
                memory_used=used,
                memory_free=max(total - used, 0),
            )
        except Exception:
            logger.debug("AMD detection failed", exc_info=True)
            return None


class FallbackDetector(GpuDetector):
    """Always "available" – returns an unknown-vendor placeholder."""

    def available(self) -> bool:
        return True

    def detect(self) -> GpuInfo | None:
        return GpuInfo(name="No dedicated GPU detected", vendor="unknown")


# ---------------------------------------------------------------------------
# Ordered detector chain
# ---------------------------------------------------------------------------

_DETECTORS: list[GpuDetector] = [
    NvidiaDetector(),
    AppleSiliconDetector(),
    AmdDetector(),
    FallbackDetector(),
]


def _detect_gpu() -> GpuInfo | None:
    for detector in _DETECTORS:
        if detector.available():
            result = detector.detect()
            if result is not None:
                return result
    return None


# ---------------------------------------------------------------------------
# CPU name helper
# ---------------------------------------------------------------------------

def _cpu_name() -> str:
    """Best-effort CPU brand string."""
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
    # Linux / fallback
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_hardware() -> SystemSnapshot:
    """Collect a full point-in-time hardware snapshot."""
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    freq = psutil.cpu_freq()

    return SystemSnapshot(
        cpu_name=_cpu_name(),
        cpu_cores=psutil.cpu_count(logical=True) or 0,
        cpu_freq_mhz=freq.current if freq else 0.0,
        cpu_percent=psutil.cpu_percent(interval=0.1),
        ram_total=vm.total,
        ram_available=vm.available,
        ram_used=vm.used,
        ram_percent=vm.percent,
        disk_total=disk.total,
        disk_free=disk.free,
        gpu=_detect_gpu(),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def estimate_model_memory(model_size_bytes: int, num_ctx: int = 4096) -> int:
    """Rough estimate of memory required to run a model (bytes).

    Heuristic:
      * The model weights themselves (``model_size_bytes``).
      * KV-cache overhead: ~2 bytes per token per layer.  We approximate
        layers as ``model_size_bytes / (500 * 1024**2)`` (one "layer" per
        ~500 MB of weights) and assume 2 bytes per token per layer.
      * A fixed 512 MiB runtime overhead for the Ollama process.
    """
    estimated_layers = max(model_size_bytes // (500 * 1024**2), 1)
    kv_cache = num_ctx * estimated_layers * 2  # bytes
    runtime_overhead = 512 * 1024**2  # 512 MiB
    return model_size_bytes + kv_cache + runtime_overhead


def get_compatibility_tier(required_memory: int, available_memory: int) -> str:
    """Classify model/hardware fit into a named tier.

    Returns one of: ``excellent``, ``good``, ``marginal``, ``poor``,
    ``incompatible``.
    """
    if available_memory <= 0 or required_memory <= 0:
        return "incompatible"

    ratio = available_memory / required_memory

    if ratio >= 2.0:
        return "excellent"
    if ratio >= 1.5:
        return "good"
    if ratio >= 1.1:
        return "marginal"
    if ratio >= 0.8:
        return "poor"
    return "incompatible"


def check_compatibility(
    model_name: str,
    model_size_bytes: int,
    num_ctx: int = 4096,
    snapshot: SystemSnapshot | None = None,
) -> CompatibilityResult:
    """Convenience wrapper: estimate memory, detect hardware, return result."""
    if snapshot is None:
        snapshot = detect_hardware()

    required = estimate_model_memory(model_size_bytes, num_ctx)

    # Use GPU memory when available and dedicated; otherwise RAM
    if snapshot.gpu and not snapshot.gpu.is_unified and snapshot.gpu.memory_free > 0:
        available = snapshot.gpu.memory_free
    else:
        available = snapshot.ram_available

    tier = get_compatibility_tier(required, available)
    can_run = tier not in ("incompatible",)

    notes: list[str] = []
    if snapshot.gpu and snapshot.gpu.is_unified:
        notes.append(
            "Apple Silicon: unified memory is shared between CPU and GPU. "
            "GPU utilization is not separately measurable."
        )
    if tier == "marginal":
        notes.append("Model may run but could be slow due to limited headroom.")
    if tier == "poor":
        notes.append("Model may fail to load or swap heavily. Consider a smaller variant.")
    if tier == "incompatible":
        notes.append("Insufficient memory to load this model.")

    return CompatibilityResult(
        model_name=model_name,
        required_memory=required,
        available_memory=available,
        tier=tier,
        can_run=can_run,
        notes=notes,
    )
