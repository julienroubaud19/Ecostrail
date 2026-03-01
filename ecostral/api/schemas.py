"""Pydantic request/response schemas for the Ecostral API."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class OptimizeRequest(BaseModel):
    model_id: str = Field(..., description="HuggingFace model ID or local path")
    deployment_target: str = Field(
        ...,
        description="One of: datacenter_gpu, laptop_gpu, cpu_only, smartphone, embedded_arm, jetson_orin"
    )
    baseline_accuracy: float = Field(
        default=1.0,
        ge=0.0, le=10.0,
        description="Baseline perplexity-derived accuracy score (or 1.0 for normalized)"
    )
    max_iterations: int = Field(default=10, ge=1, le=50)
    param_count: str = Field(default="unknown")
    architecture: str = Field(default="transformer")
    context_length: int = Field(default=2048, ge=1)


class FrugalConfigSchema(BaseModel):
    precision: str
    technique: str
    batch_size: int
    use_tensorrt: bool
    use_onnx: bool
    additional_techniques: list[str]
    rationale: str


class CostBreakdownSchema(BaseModel):
    energy_kwh: float
    co2_kg: float
    electricity_cost_eur: float
    gpu_cost_eur: float
    carbon_cost_eur: float
    total_cost_eur: float
    runtime_hours: float


class OptimizeResponse(BaseModel):
    status: str
    n_iterations: int
    converged: bool
    best_config: FrugalConfigSchema
    best_accuracy: float
    best_latency_ms: float
    best_costs: CostBreakdownSchema
    pareto_size: int
    message: str = ""


class RunSummary(BaseModel):
    run_id: Optional[str] = None
    run_name: Optional[str] = None
    precision: Optional[str] = None
    deployment_target: Optional[str] = None
    accuracy: Optional[float] = None
    latency_ms: Optional[float] = None
    energy_kwh: Optional[float] = None
    co2_kg: Optional[float] = None
    total_cost_eur: Optional[float] = None
    memory_usage_gb: Optional[float] = None


class ParetoResponse(BaseModel):
    deployment_target: str
    pareto_size: int
    runs: list[RunSummary]


class HardwareResponse(BaseModel):
    num_gpus: int
    cpu_arch: str
    cpu_count: int
    system_ram_gb: float
    has_cuda: bool
    driver_version: str
    cuda_version: str
    gpus: list[dict]


class HealthResponse(BaseModel):
    status: str
    version: str
