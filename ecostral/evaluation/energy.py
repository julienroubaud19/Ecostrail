"""NVML-based real energy measurement via power sampling thread."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    import pynvml
    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False


@dataclass
class EnergyResult:
    energy_kwh: float
    duration_seconds: float
    num_samples: int
    avg_power_watts: float
    peak_power_watts: float
    gpu_indices: list[int]


class EnergyMeter:
    """
    Context manager that measures GPU energy consumption via NVML power sampling.

    Uses a background thread polling nvmlDeviceGetPowerUsage() at `poll_interval_ms`
    and integrates via the trapezoidal rule.

    Energy_kWh = ∫ P(t) dt / (1000 × 3600)

    Usage:
        with EnergyMeter() as meter:
            run_inference(model, inputs)
        print(meter.result.energy_kwh)
    """

    def __init__(
        self,
        gpu_indices: Optional[list[int]] = None,
        poll_interval_ms: float = 100.0,
    ):
        if not _NVML_AVAILABLE:
            raise RuntimeError("pynvml is not installed. Run: pip install pynvml")

        self.poll_interval_s = poll_interval_ms / 1000.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.result: Optional[EnergyResult] = None

        pynvml.nvmlInit()
        if gpu_indices is None:
            num_gpus = pynvml.nvmlDeviceGetCount()
            gpu_indices = list(range(num_gpus))
        self._gpu_indices = gpu_indices
        self._handles = [
            pynvml.nvmlDeviceGetHandleByIndex(i) for i in gpu_indices
        ]
        self._timestamps: list[float] = []
        self._power_samples: list[float] = []  # watts, summed across GPUs

    def _sample_loop(self):
        while not self._stop_event.is_set():
            t = time.perf_counter()
            total_power = 0.0
            for handle in self._handles:
                try:
                    total_power += pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                except Exception:
                    pass
            self._timestamps.append(t)
            self._power_samples.append(total_power)
            time.sleep(self.poll_interval_s)

    def __enter__(self) -> "EnergyMeter":
        self._timestamps.clear()
        self._power_samples.clear()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

        self.result = self._compute_result()
        pynvml.nvmlShutdown()

    def _compute_result(self) -> EnergyResult:
        n = len(self._timestamps)
        if n < 2:
            # Insufficient samples — return zero energy
            return EnergyResult(
                energy_kwh=0.0,
                duration_seconds=0.0,
                num_samples=n,
                avg_power_watts=0.0,
                peak_power_watts=0.0,
                gpu_indices=self._gpu_indices,
            )

        # Trapezoidal integration: ∫ P dt in watt-seconds
        energy_ws = 0.0
        for i in range(1, n):
            dt = self._timestamps[i] - self._timestamps[i - 1]
            energy_ws += 0.5 * (self._power_samples[i] + self._power_samples[i - 1]) * dt

        duration = self._timestamps[-1] - self._timestamps[0]
        energy_kwh = energy_ws / (1000.0 * 3600.0)
        avg_power = energy_ws / duration if duration > 0 else 0.0
        peak_power = max(self._power_samples)

        return EnergyResult(
            energy_kwh=energy_kwh,
            duration_seconds=duration,
            num_samples=n,
            avg_power_watts=avg_power,
            peak_power_watts=peak_power,
            gpu_indices=self._gpu_indices,
        )

    @property
    def energy_kwh(self) -> float:
        """Shortcut to the measured energy in kWh (available after __exit__)."""
        if self.result is None:
            raise RuntimeError("EnergyMeter must be used as a context manager first.")
        return self.result.energy_kwh
