"""Tests for energy measurement and benchmarking."""

import time
import pytest
from unittest.mock import MagicMock, patch


# ---- Energy meter tests ----

def _nvml_available() -> bool:
    try:
        import pynvml
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        pynvml.nvmlShutdown()
        return count > 0
    except Exception:
        return False


@pytest.mark.skipif(not _nvml_available(), reason="NVML not available")
def test_energy_meter_real_gpu():
    """Test real GPU energy measurement on H100."""
    from ecostral.evaluation.energy import EnergyMeter

    with EnergyMeter() as meter:
        time.sleep(1.0)

    assert meter.result is not None
    assert meter.energy_kwh > 0
    assert meter.result.duration_seconds >= 0.9
    assert meter.result.num_samples >= 5
    assert meter.result.avg_power_watts > 0
    assert meter.result.peak_power_watts >= meter.result.avg_power_watts


def test_energy_meter_insufficient_samples():
    """With 0 or 1 samples, returns zero energy gracefully."""
    from ecostral.evaluation.energy import EnergyMeter, EnergyResult

    meter = EnergyMeter.__new__(EnergyMeter)
    meter._gpu_indices = [0]
    meter._timestamps = [1.0]
    meter._power_samples = [200.0]
    meter.result = None

    result = meter._compute_result()
    assert result.energy_kwh == 0.0
    assert result.num_samples == 1


def test_energy_meter_trapezoidal_integration():
    """Verify trapezoidal energy integration is correct."""
    from ecostral.evaluation.energy import EnergyMeter

    meter = EnergyMeter.__new__(EnergyMeter)
    meter._gpu_indices = [0]
    # 2 samples: 200W for 1 second → 200 watt-seconds = 200/3600000 kWh
    meter._timestamps = [0.0, 1.0]
    meter._power_samples = [200.0, 200.0]

    result = meter._compute_result()
    expected_kwh = 200.0 / (1000.0 * 3600.0)
    assert abs(result.energy_kwh - expected_kwh) < 1e-10
    assert result.avg_power_watts == pytest.approx(200.0, rel=0.01)


# ---- Benchmark result tests (mocked) ----

def test_benchmark_result_structure():
    """BenchmarkResult fields exist and have correct types."""
    from ecostral.evaluation.benchmark import BenchmarkResult
    result = BenchmarkResult(
        latency_p50_ms=12.5,
        latency_p95_ms=18.0,
        latency_p99_ms=22.0,
        throughput_tok_s=1024.0,
        memory_usage_gb=8.0,
        n_runs=50,
    )
    assert result.latency_p50_ms == 12.5
    assert result.throughput_tok_s == 1024.0
    assert result.n_runs == 50
