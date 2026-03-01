"""Ecostral FastAPI Application.

Endpoints:
    POST /optimize         — Run the optimization loop
    GET  /runs             — Fetch recent W&B runs
    GET  /pareto           — Fetch Pareto-optimal runs
    GET  /hardware         — Current hardware spec
    GET  /health           — Liveness probe
    GET  /docs             — Swagger UI (built-in)
"""

from __future__ import annotations

import json
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from ecostral import __version__
from ecostral.api.schemas import (
    OptimizeRequest, OptimizeResponse, FrugalConfigSchema, CostBreakdownSchema,
    ParetoResponse, RunSummary, HardwareResponse, HealthResponse,
)
from ecostral.hardware.targets import DeploymentTarget

app = FastAPI(
    title="Ecostral Frugal AI Optimizer",
    description=(
        "Hardware-aware, deployment-aware frugal AI optimizer that autonomously "
        "selects the lowest-energy, lowest-carbon, lowest-cost model configuration "
        "satisfying accuracy constraints across heterogeneous devices."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Liveness probe."""
    return HealthResponse(status="ok", version=__version__)


@app.get("/hardware", response_model=HardwareResponse, tags=["System"])
def get_hardware():
    """Return current hardware specification (GPU, CPU, RAM)."""
    try:
        from ecostral.hardware.profiler import HardwareProfiler
        with HardwareProfiler() as profiler:
            spec = profiler.collect()
        return HardwareResponse(**spec.to_dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hardware profiling failed: {e}")


@app.get("/runs", response_model=list[RunSummary], tags=["Experiments"])
def get_runs(
    deployment_target: Optional[str] = Query(None, description="Filter by deployment target"),
    n: int = Query(20, ge=1, le=200, description="Number of runs to return"),
):
    """Fetch recent W&B experiment runs."""
    try:
        from ecostral.memory.wandb_mcp import WandBMemory
        memory = WandBMemory()
        df = memory.get_recent_runs(deployment_target=deployment_target, n=n)
        if df.empty:
            return []
        records = df.where(df.notna(), None).to_dict(orient="records")
        return [RunSummary(**{k: v for k, v in r.items() if k in RunSummary.model_fields})
                for r in records]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"W&B fetch failed: {e}")


@app.get("/pareto", response_model=ParetoResponse, tags=["Experiments"])
def get_pareto(
    deployment_target: str = Query("datacenter_gpu", description="Deployment target"),
):
    """Return Pareto-optimal runs from W&B for the given deployment target."""
    try:
        from ecostral.memory.wandb_mcp import WandBMemory
        memory = WandBMemory()
        df = memory.get_pareto_runs(deployment_target=deployment_target)
        if df.empty:
            return ParetoResponse(deployment_target=deployment_target, pareto_size=0, runs=[])
        records = df.where(df.notna(), None).to_dict(orient="records")
        runs = [RunSummary(**{k: v for k, v in r.items() if k in RunSummary.model_fields})
                for r in records]
        return ParetoResponse(
            deployment_target=deployment_target,
            pareto_size=len(runs),
            runs=runs,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pareto fetch failed: {e}")


@app.post("/optimize", response_model=OptimizeResponse, tags=["Optimization"])
def optimize(request: OptimizeRequest):
    """
    Run the Ecostral frugal optimization loop.

    This endpoint performs multiple optimization iterations, each consisting of:
    1. Hardware profiling
    2. W&B memory retrieval
    3. Mistral reasoning engine configuration proposal
    4. (Stub) Model evaluation — plug in your own evaluator
    5. Cost computation and W&B logging
    6. Pareto frontier selection

    Returns the best frugal configuration found.
    """
    try:
        target = DeploymentTarget(request.deployment_target)
    except ValueError:
        valid = [t.value for t in DeploymentTarget]
        raise HTTPException(
            status_code=422,
            detail=f"Invalid deployment_target '{request.deployment_target}'. Valid values: {valid}"
        )

    try:
        from ecostral.loop import OptimizationLoop, ModelInfo

        model_info = ModelInfo(
            model_id=request.model_id,
            param_count=request.param_count,
            architecture=request.architecture,
            context_length=request.context_length,
            baseline_accuracy=request.baseline_accuracy,
        )

        loop = OptimizationLoop(max_iterations=request.max_iterations)

        # Stub evaluator: in production, replace with actual model loading + benchmarking
        def stub_evaluator(config, hardware):
            """
            Stub evaluation function.
            Replace with real model loading + benchmarking for production use.
            Returns: (accuracy, latency_ms, energy_kwh, memory_gb)
            """
            import random
            precision_factor = {"fp32": 1.0, "fp16": 0.98, "bf16": 0.97,
                                 "fp8": 0.95, "int8": 0.93, "int4": 0.88}.get(config.precision, 0.9)
            accuracy = request.baseline_accuracy * precision_factor * random.uniform(0.98, 1.02)
            latency_ms = {"fp32": 100, "fp16": 55, "bf16": 58, "fp8": 30,
                          "int8": 25, "int4": 18}.get(config.precision, 50) * random.uniform(0.9, 1.1)
            energy_kwh = latency_ms * 0.001 * 400 / (3600 * 1000)  # ~400W GPU
            memory_gb = {"fp32": 8.0, "fp16": 4.0, "bf16": 4.0,
                         "fp8": 2.0, "int8": 2.0, "int4": 1.0}.get(config.precision, 4.0)
            return accuracy, latency_ms, energy_kwh, memory_gb

        result = loop.run(
            model_info=model_info,
            deployment_target=target,
            apply_and_evaluate_fn=stub_evaluator,
            baseline_accuracy=request.baseline_accuracy,
        )

        best = result.best_metrics
        return OptimizeResponse(
            status="success",
            n_iterations=result.n_iterations,
            converged=result.converged,
            best_config=FrugalConfigSchema(**result.best_config.to_dict()),
            best_accuracy=best.accuracy if best else 0.0,
            best_latency_ms=best.latency_ms if best else 0.0,
            best_costs=CostBreakdownSchema(**best.costs.to_dict()) if best else CostBreakdownSchema(
                energy_kwh=0, co2_kg=0, electricity_cost_eur=0, gpu_cost_eur=0,
                carbon_cost_eur=0, total_cost_eur=0, runtime_hours=0
            ),
            pareto_size=len(result.pareto_df),
            message=f"Optimization complete. Best: {result.best_config.precision} / {result.best_config.technique}",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {e}")
