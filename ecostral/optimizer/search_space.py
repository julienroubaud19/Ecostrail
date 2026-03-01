"""Search space derivation: hardware × deployment target → feasible techniques."""

from __future__ import annotations

from ecostral.hardware.profiler import HardwareSpec
from ecostral.hardware.targets import DeploymentTarget, TARGET_PROFILES


def derive_search_space(
    hardware: HardwareSpec,
    target: DeploymentTarget,
) -> list[str]:
    """
    Compute the active search space as the intersection of:
    - What the deployment target allows
    - What the available hardware supports

    Returns a ranked list of feasible optimization techniques,
    most impactful first (heuristic ranking).

    SearchSpace = f(Hardware, DeploymentTarget)  [from spec §5.2]
    """
    profile = TARGET_PROFILES[target]

    # Start with target-allowed techniques
    candidate_techniques = set(profile.allowed_techniques)

    # Remove forbidden techniques
    candidate_techniques -= set(profile.forbidden_techniques)

    # Hardware-based filtering
    hw_filtered: set[str] = set()
    for technique in candidate_techniques:
        if _is_hardware_feasible(technique, hardware, profile):
            hw_filtered.add(technique)

    # Apply priority ordering (most impactful/preferred first)
    return _rank_techniques(hw_filtered, profile.preferred_export)


def _is_hardware_feasible(
    technique: str,
    hardware: HardwareSpec,
    profile,
) -> bool:
    """Return True if the hardware can support this technique."""
    # FP8 requires Hopper (compute cap >= 9.0) — H100, H200
    if technique == "fp8":
        return any(g.supports_fp8 for g in hardware.gpus)

    # TensorRT / torch.compile require CUDA
    if technique in ("tensorrt", "torch_compile"):
        return hardware.has_cuda

    # Multi-GPU techniques require multiple GPUs
    if technique in ("tensor_parallel", "pipeline_parallel"):
        return hardware.num_gpus > 1 and profile.supports_multi_gpu

    # BF16 requires Ampere+ (compute cap >= 8.0)
    if technique in ("bf16",):
        return any(g.supports_bf16 for g in hardware.gpus)

    # Everything else is allowed if hardware constraint doesn't block
    return True


# Priority order: more impactful / hardware-native techniques rank first
_TECHNIQUE_PRIORITY = [
    "fp8",
    "tensorrt",
    "bf16",
    "fp16",
    "smoothquant",
    "awq",
    "gptq",
    "int8",
    "int4",
    "weight_only_quant",
    "torch_compile",
    "kv_cache_compression",
    "tensor_parallel",
    "pipeline_parallel",
    "speculative_decoding",
    "structured_sparsity",
    "pruning",
    "onnx",
    "static_shapes",
    "dynamic_shapes",
    "large_batch",
    "moderate_batch",
]


def _rank_techniques(techniques: set[str], preferred_export: str) -> list[str]:
    """Sort techniques by priority, boosting the preferred export format."""
    def sort_key(t: str) -> int:
        if t == preferred_export:
            return -1  # highest priority
        try:
            return _TECHNIQUE_PRIORITY.index(t)
        except ValueError:
            return len(_TECHNIQUE_PRIORITY)

    return sorted(techniques, key=sort_key)
