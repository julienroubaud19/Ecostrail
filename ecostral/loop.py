"""Main optimization loop — orchestrates all Ecostral components.

while not converged:
    hardware = get_hardware_spec()
    memory = get_recent_runs()
    profile = get_deployment_profile()
    active_search = derive_search_space(hardware, profile)
    proposal = reasoning_engine(active_search, memory)
    results = apply_optimizer(proposal)
    metrics = measure_and_compute(results)
    wandb.log(metrics)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from ecostral.hardware.profiler import HardwareProfiler, HardwareSpec
from ecostral.hardware.targets import DeploymentTarget
from ecostral.memory.wandb_mcp import WandBMemory
from ecostral.optimizer.search_space import derive_search_space
from ecostral.reasoning.mistral_engine import FrugalConfig, ReasoningEngine
from ecostral.cost.calculator import CostCalculator, CostBreakdown
from ecostral.pareto.selector import pareto_filter, select_best
from ecostral.logging.wandb_logger import EcostralLogger


@dataclass
class ModelInfo:
    model_id: str
    param_count: str = "unknown"
    architecture: str = "transformer"
    context_length: int = 2048
    baseline_accuracy: float = 1.0


@dataclass
class IterationResult:
    iteration: int
    config: FrugalConfig
    accuracy: float
    latency_ms: float
    energy_kwh: float
    costs: CostBreakdown
    memory_usage_gb: float


@dataclass
class OptimizationResult:
    best_config: FrugalConfig
    best_metrics: IterationResult
    all_iterations: list[IterationResult]
    pareto_df: pd.DataFrame
    converged: bool
    n_iterations: int


class OptimizationLoop:
    """
    End-to-end Ecostral optimization loop.

    Combines hardware profiling, W&B memory, reasoning engine, optimization
    pipeline, evaluation, cost computation, and Pareto selection.
    """

    def __init__(
        self,
        max_iterations: int = 20,
        patience: int = 3,
        accuracy_threshold: float = 0.9,
    ):
        self.max_iterations = max_iterations
        self.patience = patience           # convergence: no Pareto improvement
        self.accuracy_threshold = accuracy_threshold

    def run(
        self,
        model_info: ModelInfo,
        deployment_target: DeploymentTarget,
        apply_and_evaluate_fn,
        baseline_accuracy: Optional[float] = None,
    ) -> OptimizationResult:
        """
        Run the optimization loop.

        Args:
            model_info: Model metadata and baseline accuracy.
            deployment_target: Target deployment environment.
            apply_and_evaluate_fn: Callable(config, hardware) → (accuracy, latency_ms, energy_kwh, memory_gb)
                This function applies the config and returns measured metrics.
                It is provided externally so the loop stays framework-agnostic.
            baseline_accuracy: Override for baseline accuracy (defaults to model_info.baseline_accuracy).

        Returns:
            OptimizationResult with the best configuration and all iteration data.
        """
        baseline_accuracy = baseline_accuracy or model_info.baseline_accuracy

        print(f"\n{'='*60}")
        print(f"  Ecostral Optimization Loop")
        print(f"  Model:  {model_info.model_id}")
        print(f"  Target: {deployment_target.value}")
        print(f"  Max iterations: {self.max_iterations}")
        print(f"{'='*60}\n")

        # Initialize components
        profiler = HardwareProfiler()
        memory = WandBMemory()
        engine = ReasoningEngine()
        calculator = CostCalculator()

        iterations: list[IterationResult] = []
        run_records: list[dict] = []
        no_improvement_count = 0
        prev_pareto_size = 0

        for i in range(1, self.max_iterations + 1):
            print(f"\n--- Iteration {i}/{self.max_iterations} ---")

            # 1. Hardware spec
            hardware = profiler.collect()

            # 2. W&B memory: past experiments
            past_df = memory.get_recent_runs(deployment_target.value, n=20)
            past_text = memory.format_for_prompt(past_df)

            # 3. Active search space
            search_space = derive_search_space(hardware, deployment_target)
            print(f"  Search space ({len(search_space)} techniques): {search_space[:5]}...")

            # 4. Reasoning engine proposes config
            config = engine.propose(
                hardware=hardware,
                past_runs_text=past_text,
                search_space=search_space,
                model_info={
                    "model_id": model_info.model_id,
                    "param_count": model_info.param_count,
                    "architecture": model_info.architecture,
                    "context_length": model_info.context_length,
                },
                baseline_accuracy=baseline_accuracy,
            )
            print(f"  Proposed: precision={config.precision}, technique={config.technique}")
            print(f"  Rationale: {config.rationale[:120]}")

            # 5. Apply config and evaluate (user-provided function)
            t_start = time.perf_counter()
            try:
                accuracy, latency_ms, energy_kwh, memory_gb = apply_and_evaluate_fn(
                    config, hardware
                )
            except Exception as e:
                print(f"  [WARNING] Evaluation failed: {e}. Skipping iteration.")
                continue
            runtime_hours = (time.perf_counter() - t_start) / 3600.0

            # 6. Cost computation
            costs = calculator.compute(energy_kwh=energy_kwh, runtime_hours=runtime_hours)

            print(f"  Accuracy: {accuracy:.4f} (min: {baseline_accuracy * self.accuracy_threshold:.4f})")
            print(f"  Latency: {latency_ms:.1f}ms | Energy: {energy_kwh:.6f}kWh | CO2: {costs.co2_kg:.6f}kg")
            print(f"  Cost: {costs.total_cost_eur:.6f}EUR | Memory: {memory_gb:.2f}GiB")

            # 7. Log to W&B
            run_name = f"iter-{i:03d}-{config.precision}-{config.technique}"
            with EcostralLogger(run_name=run_name, config=config.to_dict()) as logger:
                logger.log(
                    accuracy=accuracy,
                    latency_ms=latency_ms,
                    energy_kwh=energy_kwh,
                    co2_kg=costs.co2_kg,
                    electricity_cost_eur=costs.electricity_cost_eur,
                    gpu_cost_eur=costs.gpu_cost_eur,
                    carbon_cost_eur=costs.carbon_cost_eur,
                    total_cost_eur=costs.total_cost_eur,
                    precision=config.precision,
                    deployment_target=deployment_target.value,
                    memory_usage_gb=memory_gb,
                )

            iter_result = IterationResult(
                iteration=i,
                config=config,
                accuracy=accuracy,
                latency_ms=latency_ms,
                energy_kwh=energy_kwh,
                costs=costs,
                memory_usage_gb=memory_gb,
            )
            iterations.append(iter_result)

            run_records.append({
                "precision": config.precision,
                "deployment_target": deployment_target.value,
                "accuracy": accuracy,
                "latency_ms": latency_ms,
                "energy_kwh": energy_kwh,
                "co2_kg": costs.co2_kg,
                "total_cost_eur": costs.total_cost_eur,
                "memory_usage_gb": memory_gb,
            })

            # 8. Check Pareto convergence
            current_df = pd.DataFrame(run_records)
            pareto_df = pareto_filter(
                current_df,
                baseline_accuracy=baseline_accuracy,
                accuracy_threshold=self.accuracy_threshold,
            )
            current_pareto_size = len(pareto_df)

            if current_pareto_size <= prev_pareto_size and i > 1:
                no_improvement_count += 1
                print(f"  No Pareto improvement ({no_improvement_count}/{self.patience})")
            else:
                no_improvement_count = 0
                prev_pareto_size = current_pareto_size

            if no_improvement_count >= self.patience:
                print(f"\n  Converged after {i} iterations (no Pareto improvement for {self.patience} iters).")
                break

        profiler.close()

        # Final Pareto selection
        all_df = pd.DataFrame(run_records)
        final_pareto = pareto_filter(
            all_df,
            baseline_accuracy=baseline_accuracy,
            accuracy_threshold=self.accuracy_threshold,
        )
        best_row = select_best(final_pareto)

        if best_row is not None:
            best_idx = int(best_row.name) if hasattr(best_row, 'name') else 0
            best_iter = iterations[min(best_idx, len(iterations) - 1)]
        else:
            best_iter = iterations[-1] if iterations else None

        return OptimizationResult(
            best_config=best_iter.config if best_iter else FrugalConfig("fp16", "fp16"),
            best_metrics=best_iter,
            all_iterations=iterations,
            pareto_df=final_pareto,
            converged=no_improvement_count >= self.patience,
            n_iterations=len(iterations),
        )
