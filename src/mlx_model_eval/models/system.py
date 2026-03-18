"""Pydantic models for hardware / system information."""

from __future__ import annotations

from pydantic import BaseModel


class GpuInfo(BaseModel):
    """GPU descriptor.  For Apple Silicon ``is_unified`` is ``True``."""

    name: str = ""
    vendor: str = ""  # nvidia, apple, amd, unknown
    memory_total: int = 0  # bytes
    memory_used: int = 0
    memory_free: int = 0
    utilization: float = 0.0
    is_unified: bool = False


class SystemSnapshot(BaseModel):
    """Point-in-time hardware snapshot."""

    cpu_name: str = ""
    cpu_cores: int = 0
    cpu_freq_mhz: float = 0.0
    cpu_percent: float = 0.0
    ram_total: int = 0
    ram_available: int = 0
    ram_used: int = 0
    ram_percent: float = 0.0
    disk_total: int = 0
    disk_free: int = 0
    gpu: GpuInfo | None = None
    timestamp: str = ""


class HardwareProfile(BaseModel):
    """Persisted hardware profile row."""

    id: int = 0
    snapshot: SystemSnapshot
    detected_at: str = ""


class CompatibilityResult(BaseModel):
    """Result of checking whether a model can run on the current hardware."""

    model_name: str
    required_memory: int
    available_memory: int
    tier: str  # excellent, good, marginal, poor, incompatible
    can_run: bool
    notes: list[str] = []
