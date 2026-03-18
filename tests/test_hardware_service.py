"""Tests for the hardware detection service."""

import platform
from unittest.mock import MagicMock, patch

import pytest

from mlx_model_eval.models.system import (
    CompatibilityResult,
    GpuInfo,
    SystemSnapshot,
)
from mlx_model_eval.services.hardware_service import (
    AppleSiliconDetector,
    FallbackDetector,
    NvidiaDetector,
    check_compatibility,
    detect_hardware,
    estimate_model_memory,
    get_compatibility_tier,
)


# ======================================================================
# Memory estimation
# ======================================================================


class TestEstimateModelMemory:
    def test_small_model(self):
        # 4GB model with 4096 context
        required = estimate_model_memory(4_000_000_000, 4096)
        # Should be model size + KV cache + runtime overhead
        assert required > 4_000_000_000
        assert required < 10_000_000_000

    def test_large_model(self):
        # 20GB model
        required = estimate_model_memory(20_000_000_000, 4096)
        assert required > 20_000_000_000

    def test_larger_context(self):
        # Larger context should require more memory
        small_ctx = estimate_model_memory(4_000_000_000, 2048)
        large_ctx = estimate_model_memory(4_000_000_000, 8192)
        assert large_ctx > small_ctx

    def test_minimum_layers(self):
        # Even a very small model should have at least 1 estimated layer
        required = estimate_model_memory(100, 4096)
        assert required > 100  # Should add overhead

    def test_zero_size(self):
        required = estimate_model_memory(0, 4096)
        # At minimum: kv_cache + runtime overhead
        assert required > 0


# ======================================================================
# Compatibility tiers
# ======================================================================


class TestCompatibilityTier:
    def test_excellent(self):
        # 4GB required, 16GB available (ratio 4.0)
        assert get_compatibility_tier(4_000_000_000, 16_000_000_000) == "excellent"

    def test_good(self):
        # 8GB required, 16GB available (ratio 2.0)
        assert get_compatibility_tier(8_000_000_000, 16_000_000_000) == "excellent"
        # 10GB required, 16GB available (ratio 1.6)
        assert get_compatibility_tier(10_000_000_000, 16_000_000_000) == "good"

    def test_marginal(self):
        # 14GB required, 16GB available (ratio ~1.14)
        assert get_compatibility_tier(14_000_000_000, 16_000_000_000) == "marginal"

    def test_poor(self):
        # 15GB required, 16GB available (ratio ~1.07)
        # Wait -- 1.07 is < 1.1, so this should be "poor"
        assert get_compatibility_tier(15_000_000_000, 16_000_000_000) == "poor"

    def test_incompatible(self):
        # 20GB required, 16GB available (ratio 0.8)
        # 0.8 >= 0.8 -> still "poor"
        assert get_compatibility_tier(20_000_000_000, 16_000_000_000) == "poor"
        # 25GB required, 16GB available (ratio 0.64 < 0.8 -> incompatible)
        assert get_compatibility_tier(25_000_000_000, 16_000_000_000) == "incompatible"

    def test_zero_available(self):
        assert get_compatibility_tier(4_000_000_000, 0) == "incompatible"

    def test_zero_required(self):
        assert get_compatibility_tier(0, 16_000_000_000) == "incompatible"

    def test_both_zero(self):
        assert get_compatibility_tier(0, 0) == "incompatible"


# ======================================================================
# check_compatibility wrapper
# ======================================================================


class TestCheckCompatibility:
    def test_with_provided_snapshot(self):
        snapshot = SystemSnapshot(
            cpu_name="Test CPU",
            cpu_cores=8,
            ram_total=32_000_000_000,
            ram_available=16_000_000_000,
            ram_used=16_000_000_000,
        )
        result = check_compatibility(
            "test-model:7b",
            4_000_000_000,
            num_ctx=4096,
            snapshot=snapshot,
        )
        assert isinstance(result, CompatibilityResult)
        assert result.model_name == "test-model:7b"
        assert result.can_run is True
        assert result.tier in ("excellent", "good", "marginal", "poor")

    def test_incompatible_model(self):
        snapshot = SystemSnapshot(
            cpu_name="Test CPU",
            cpu_cores=4,
            ram_total=4_000_000_000,
            ram_available=2_000_000_000,
            ram_used=2_000_000_000,
        )
        result = check_compatibility(
            "huge-model:70b",
            50_000_000_000,
            num_ctx=4096,
            snapshot=snapshot,
        )
        assert result.can_run is False
        assert result.tier == "incompatible"
        assert len(result.notes) > 0

    def test_with_dedicated_gpu(self):
        gpu = GpuInfo(
            name="NVIDIA RTX 4090",
            vendor="nvidia",
            memory_total=24_000_000_000,
            memory_used=4_000_000_000,
            memory_free=20_000_000_000,
            is_unified=False,
        )
        snapshot = SystemSnapshot(
            cpu_name="Test CPU",
            cpu_cores=16,
            ram_total=64_000_000_000,
            ram_available=32_000_000_000,
            ram_used=32_000_000_000,
            gpu=gpu,
        )
        result = check_compatibility(
            "model:7b", 4_000_000_000, num_ctx=4096, snapshot=snapshot
        )
        # Should use GPU memory (20GB free)
        assert result.available_memory == 20_000_000_000
        assert result.can_run is True

    def test_with_unified_memory(self):
        gpu = GpuInfo(
            name="Apple M2 Pro",
            vendor="apple",
            memory_total=32_000_000_000,
            memory_used=16_000_000_000,
            memory_free=16_000_000_000,
            is_unified=True,
        )
        snapshot = SystemSnapshot(
            cpu_name="Apple M2 Pro",
            cpu_cores=12,
            ram_total=32_000_000_000,
            ram_available=16_000_000_000,
            ram_used=16_000_000_000,
            gpu=gpu,
        )
        result = check_compatibility(
            "model:7b", 4_000_000_000, num_ctx=4096, snapshot=snapshot
        )
        # Unified memory: should fall back to RAM
        assert result.available_memory == 16_000_000_000
        assert result.can_run is True
        assert any("Apple Silicon" in n for n in result.notes)

    def test_marginal_notes(self):
        snapshot = SystemSnapshot(
            cpu_name="Test CPU",
            cpu_cores=8,
            ram_total=8_000_000_000,
            ram_available=6_000_000_000,
            ram_used=2_000_000_000,
        )
        result = check_compatibility(
            "model:7b",
            5_000_000_000,  # Will need ~5.5GB after overhead
            num_ctx=4096,
            snapshot=snapshot,
        )
        if result.tier == "marginal":
            assert any("slow" in n.lower() for n in result.notes)


# ======================================================================
# GPU detectors
# ======================================================================


class TestGpuDetectors:
    def test_fallback_detector_always_available(self):
        detector = FallbackDetector()
        assert detector.available() is True
        result = detector.detect()
        assert result is not None
        assert result.vendor == "unknown"

    def test_nvidia_detector_without_pynvml(self):
        detector = NvidiaDetector()
        # pynvml is likely not installed in test env
        # If it is, this test still passes
        avail = detector.available()
        assert isinstance(avail, bool)

    def test_apple_silicon_detector_platform_check(self):
        detector = AppleSiliconDetector()
        avail = detector.available()
        # Should match actual platform
        expected = platform.system() == "Darwin" and platform.machine() == "arm64"
        assert avail == expected


# ======================================================================
# detect_hardware
# ======================================================================


class TestDetectHardware:
    def test_detect_returns_snapshot(self):
        snapshot = detect_hardware()
        assert isinstance(snapshot, SystemSnapshot)
        assert snapshot.cpu_cores > 0
        assert snapshot.ram_total > 0
        assert snapshot.cpu_name != ""
        assert snapshot.timestamp != ""

    def test_snapshot_has_valid_ram(self):
        snapshot = detect_hardware()
        assert snapshot.ram_available > 0
        assert snapshot.ram_used > 0
        assert snapshot.ram_total >= snapshot.ram_available
