"""NVML-based hardware profiler for Ecostral."""

import platform
import subprocess
from dataclasses import dataclass, field

try:
    import pynvml
    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


@dataclass
class GPUSpec:
    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float
    used_memory_gb: float
    max_power_watts: float
    current_power_watts: float
    compute_capability: str      # e.g. "9.0" for H100
    num_sm: int                  # streaming multiprocessors
    supports_fp8: bool           # compute_capability major >= 9
    supports_bf16: bool          # compute_capability major >= 8
    temperature_c: float
    utilization_pct: float


@dataclass
class HardwareSpec:
    gpus: list[GPUSpec]
    num_gpus: int
    cpu_arch: str                # "x86_64" or "aarch64"
    cpu_count: int
    cpu_count_logical: int
    system_ram_gb: float
    has_cuda: bool
    driver_version: str
    cuda_version: str

    def to_dict(self) -> dict:
        return {
            "num_gpus": self.num_gpus,
            "cpu_arch": self.cpu_arch,
            "cpu_count": self.cpu_count,
            "system_ram_gb": round(self.system_ram_gb, 1),
            "has_cuda": self.has_cuda,
            "driver_version": self.driver_version,
            "cuda_version": self.cuda_version,
            "gpus": [
                {
                    "index": g.index,
                    "name": g.name,
                    "total_memory_gb": round(g.total_memory_gb, 1),
                    "free_memory_gb": round(g.free_memory_gb, 1),
                    "compute_capability": g.compute_capability,
                    "max_power_watts": g.max_power_watts,
                    "supports_fp8": g.supports_fp8,
                    "supports_bf16": g.supports_bf16,
                }
                for g in self.gpus
            ],
        }


class HardwareProfiler:
    """Collects hardware specifications using NVML and system inspection."""

    def __init__(self):
        if not _NVML_AVAILABLE:
            raise RuntimeError(
                "pynvml is not installed. Run: pip install pynvml"
            )
        pynvml.nvmlInit()
        self._initialized = True

    def collect(self) -> HardwareSpec:
        """Query NVML for all GPU devices and system info."""
        num_gpus = pynvml.nvmlDeviceGetCount()
        gpus = [self._gpu_spec(i) for i in range(num_gpus)]

        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()

        try:
            cuda_ver = pynvml.nvmlSystemGetCudaDriverVersion()
            major = cuda_ver // 1000
            minor = (cuda_ver % 1000) // 10
            cuda_version = f"{major}.{minor}"
        except Exception:
            cuda_version = "unknown"

        cpu_arch = platform.machine()
        cpu_count = self._cpu_count_physical()
        cpu_count_logical = self._cpu_count_logical()
        ram_gb = self._system_ram_gb()

        return HardwareSpec(
            gpus=gpus,
            num_gpus=num_gpus,
            cpu_arch=cpu_arch,
            cpu_count=cpu_count,
            cpu_count_logical=cpu_count_logical,
            system_ram_gb=ram_gb,
            has_cuda=(num_gpus > 0),
            driver_version=driver,
            cuda_version=cuda_version,
        )

    def _gpu_spec(self, index: int) -> GPUSpec:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)

        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()

        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

        try:
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
        except pynvml.NVMLError:
            power_limit = 0.0

        try:
            current_power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except pynvml.NVMLError:
            current_power = 0.0

        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        cc = f"{major}.{minor}"

        try:
            num_sm = pynvml.nvmlDeviceGetNumGpuCores(handle)
        except (pynvml.NVMLError, AttributeError):
            num_sm = 0

        try:
            temp = pynvml.nvmlDeviceGetTemperature(
                handle, pynvml.NVML_TEMPERATURE_GPU
            )
        except pynvml.NVMLError:
            temp = 0

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            util_pct = util.gpu
        except pynvml.NVMLError:
            util_pct = 0

        return GPUSpec(
            index=index,
            name=name,
            total_memory_gb=mem.total / (1024**3),
            free_memory_gb=mem.free / (1024**3),
            used_memory_gb=mem.used / (1024**3),
            max_power_watts=power_limit,
            current_power_watts=current_power,
            compute_capability=cc,
            num_sm=num_sm,
            supports_fp8=(major >= 9),
            supports_bf16=(major >= 8),
            temperature_c=float(temp),
            utilization_pct=float(util_pct),
        )

    def _cpu_count_physical(self) -> int:
        if _PSUTIL_AVAILABLE:
            return psutil.cpu_count(logical=False) or 1
        try:
            result = subprocess.run(
                ["nproc", "--all"], capture_output=True, text=True
            )
            return int(result.stdout.strip())
        except Exception:
            return 1

    def _cpu_count_logical(self) -> int:
        if _PSUTIL_AVAILABLE:
            return psutil.cpu_count(logical=True) or 1
        import os
        return os.cpu_count() or 1

    def _system_ram_gb(self) -> float:
        if _PSUTIL_AVAILABLE:
            return psutil.virtual_memory().total / (1024**3)
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        kb = int(line.split()[1])
                        return kb / (1024**2)
        except Exception:
            pass
        return 0.0

    def close(self):
        if self._initialized:
            pynvml.nvmlShutdown()
            self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
