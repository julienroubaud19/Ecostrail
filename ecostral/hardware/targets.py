"""Deployment target definitions and hardware-based constraint tables."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DeploymentTarget(str, Enum):
    DATACENTER_GPU = "datacenter_gpu"
    LAPTOP_GPU = "laptop_gpu"
    CPU_ONLY = "cpu_only"
    SMARTPHONE = "smartphone"
    EMBEDDED_ARM = "embedded_arm"
    JETSON_ORIN = "jetson_orin"


@dataclass
class TargetConstraints:
    allowed_precisions: list[str]
    allowed_techniques: list[str]
    forbidden_techniques: list[str]
    max_memory_gb: Optional[float]           # None = no constraint
    supports_multi_gpu: bool
    max_batch_size: Optional[int]            # None = no constraint
    preferred_export: str                    # "native", "tensorrt", "onnx"
    description: str = ""


TARGET_PROFILES: dict[DeploymentTarget, TargetConstraints] = {
    DeploymentTarget.DATACENTER_GPU: TargetConstraints(
        allowed_precisions=["fp32", "fp16", "bf16", "fp8", "int8", "int4"],
        allowed_techniques=[
            "fp8", "fp16", "bf16", "int8", "int4",
            "tensorrt", "torch_compile",
            "tensor_parallel", "pipeline_parallel",
            "speculative_decoding",
            "large_batch", "dynamic_shapes",
            "kv_cache_compression",
            "smoothquant", "gptq", "awq",
            "structured_sparsity", "pruning",
        ],
        forbidden_techniques=["onnx_mobile", "static_shapes_only"],
        max_memory_gb=None,
        supports_multi_gpu=True,
        max_batch_size=None,
        preferred_export="tensorrt",
        description="Full-capability datacenter GPU (H100, A100, etc.)",
    ),
    DeploymentTarget.LAPTOP_GPU: TargetConstraints(
        allowed_precisions=["fp32", "fp16", "bf16", "int8", "int4"],
        allowed_techniques=[
            "fp16", "bf16", "int8", "int4",
            "tensorrt", "torch_compile",
            "moderate_batch", "dynamic_shapes",
            "kv_cache_compression",
            "gptq", "awq",
        ],
        forbidden_techniques=["fp8", "tensor_parallel", "large_batch", "pipeline_parallel"],
        max_memory_gb=16.0,
        supports_multi_gpu=False,
        max_batch_size=8,
        preferred_export="tensorrt",
        description="Consumer laptop GPU (RTX 3070/4070 class, 8–16 GiB VRAM)",
    ),
    DeploymentTarget.CPU_ONLY: TargetConstraints(
        allowed_precisions=["fp32", "int8", "int4"],
        allowed_techniques=[
            "int8", "int4",
            "weight_only_quant",
            "onnx", "static_shapes",
            "pruning",
        ],
        forbidden_techniques=[
            "fp8", "fp16", "bf16", "tensorrt",
            "tensor_parallel", "large_batch", "speculative_decoding",
        ],
        max_memory_gb=None,
        supports_multi_gpu=False,
        max_batch_size=4,
        preferred_export="onnx",
        description="CPU-only inference (x86_64 or ARM server)",
    ),
    DeploymentTarget.SMARTPHONE: TargetConstraints(
        allowed_precisions=["int8", "int4"],
        allowed_techniques=[
            "int8", "int4",
            "weight_only_quant",
            "onnx", "static_shapes",
            "pruning", "structured_sparsity",
        ],
        forbidden_techniques=[
            "fp8", "fp16", "bf16", "fp32",
            "tensorrt", "torch_compile",
            "tensor_parallel", "pipeline_parallel",
            "large_batch", "speculative_decoding",
            "dynamic_shapes",
        ],
        max_memory_gb=6.0,
        supports_multi_gpu=False,
        max_batch_size=1,
        preferred_export="onnx",
        description="Mobile smartphone (ARM NPU / CPU, 4–6 GiB RAM)",
    ),
    DeploymentTarget.EMBEDDED_ARM: TargetConstraints(
        allowed_precisions=["int8", "int4"],
        allowed_techniques=[
            "int8", "int4",
            "weight_only_quant",
            "onnx", "static_shapes",
            "pruning", "structured_sparsity",
        ],
        forbidden_techniques=[
            "fp8", "fp16", "bf16", "fp32",
            "tensorrt", "torch_compile",
            "tensor_parallel", "pipeline_parallel",
            "large_batch", "speculative_decoding",
        ],
        max_memory_gb=4.0,
        supports_multi_gpu=False,
        max_batch_size=1,
        preferred_export="onnx",
        description="Embedded ARM device (Raspberry Pi, Cortex-A class)",
    ),
    DeploymentTarget.JETSON_ORIN: TargetConstraints(
        allowed_precisions=["fp16", "int8", "int4"],
        allowed_techniques=[
            "fp16", "int8", "int4",
            "weight_only_quant",
            "tensorrt", "torch_compile",
            "static_shapes", "dynamic_shapes",
            "kv_cache_compression",
            "gptq", "awq",
        ],
        forbidden_techniques=[
            "fp8", "tensor_parallel", "pipeline_parallel",
            "large_batch", "speculative_decoding",
        ],
        max_memory_gb=64.0,
        supports_multi_gpu=False,
        max_batch_size=4,
        preferred_export="tensorrt",
        description="NVIDIA Jetson Orin (Ampere GPU, up to 64 GiB unified memory)",
    ),
}
