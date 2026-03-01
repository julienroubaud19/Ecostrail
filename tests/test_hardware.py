"""Tests for hardware profiler and deployment target constraints."""

import pytest

from ecostral.hardware.targets import DeploymentTarget, TARGET_PROFILES


def _nvml_available() -> bool:
    try:
        import pynvml
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        pynvml.nvmlShutdown()
        return count > 0
    except Exception:
        return False


# ---- Deployment target tests (no GPU needed) ----

def test_all_deployment_targets_defined():
    for target in DeploymentTarget:
        assert target in TARGET_PROFILES, f"Missing profile for {target}"


def test_datacenter_allows_fp8():
    profile = TARGET_PROFILES[DeploymentTarget.DATACENTER_GPU]
    assert "fp8" in profile.allowed_precisions
    assert "fp8" in profile.allowed_techniques
    assert "tensorrt" in profile.allowed_techniques


def test_datacenter_supports_multi_gpu():
    profile = TARGET_PROFILES[DeploymentTarget.DATACENTER_GPU]
    assert profile.supports_multi_gpu is True
    assert profile.max_batch_size is None


def test_smartphone_no_fp8():
    profile = TARGET_PROFILES[DeploymentTarget.SMARTPHONE]
    assert "fp8" not in profile.allowed_precisions
    assert "fp8" in profile.forbidden_techniques
    assert "tensorrt" in profile.forbidden_techniques


def test_smartphone_max_batch_size_1():
    profile = TARGET_PROFILES[DeploymentTarget.SMARTPHONE]
    assert profile.max_batch_size == 1
    assert profile.supports_multi_gpu is False


def test_smartphone_memory_limit():
    profile = TARGET_PROFILES[DeploymentTarget.SMARTPHONE]
    assert profile.max_memory_gb is not None
    assert profile.max_memory_gb <= 6.0


def test_laptop_no_fp8():
    profile = TARGET_PROFILES[DeploymentTarget.LAPTOP_GPU]
    assert "fp8" not in profile.allowed_precisions
    assert "fp8" in profile.forbidden_techniques


def test_cpu_only_no_gpu_techniques():
    profile = TARGET_PROFILES[DeploymentTarget.CPU_ONLY]
    assert "tensorrt" in profile.forbidden_techniques
    assert "fp8" in profile.forbidden_techniques
    assert "onnx" in profile.allowed_techniques


def test_jetson_allows_tensorrt():
    profile = TARGET_PROFILES[DeploymentTarget.JETSON_ORIN]
    assert "tensorrt" in profile.allowed_techniques
    assert "fp8" in profile.forbidden_techniques  # Jetson Orin is Ampere (8.7), not Hopper


def test_embedded_arm_strict_limits():
    profile = TARGET_PROFILES[DeploymentTarget.EMBEDDED_ARM]
    assert profile.max_memory_gb is not None
    assert profile.max_memory_gb <= 4.0
    assert profile.max_batch_size == 1


def test_target_enum_values():
    assert DeploymentTarget.DATACENTER_GPU.value == "datacenter_gpu"
    assert DeploymentTarget.SMARTPHONE.value == "smartphone"


# ---- Hardware profiler tests (require GPU) ----

@pytest.mark.skipif(not _nvml_available(), reason="NVML not available or no GPU")
def test_hardware_profiler_real_gpu():
    from ecostral.hardware.profiler import HardwareProfiler
    with HardwareProfiler() as profiler:
        spec = profiler.collect()
        assert spec.num_gpus >= 1
        assert spec.has_cuda is True
        assert spec.gpus[0].total_memory_gb > 0


@pytest.mark.skipif(not _nvml_available(), reason="NVML not available or no GPU")
def test_hardware_profiler_h100_properties():
    """Verify H100 specifics on brev instance."""
    from ecostral.hardware.profiler import HardwareProfiler
    with HardwareProfiler() as profiler:
        spec = profiler.collect()
        assert spec.num_gpus == 2
        for gpu in spec.gpus:
            assert gpu.supports_fp8 is True       # H100: compute cap 9.0
            assert gpu.supports_bf16 is True
            assert gpu.total_memory_gb > 90        # H100 NVL ~93 GiB
            assert "H100" in gpu.name
