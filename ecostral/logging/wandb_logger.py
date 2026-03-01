"""EcostralLogger — structured W&B run lifecycle management."""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from ecostral.config import SECRETS, WANDB_PROJECT, WANDB_ENTITY


class EcostralLogger:
    """
    Manages a single W&B run for one Ecostral optimization trial.
    Logs all 11 canonical metrics defined in the spec.
    """

    def __init__(self, run_name: str, config: dict):
        import wandb
        wandb.login(key=SECRETS.wandb_api_key, relogin=False)
        self.run = wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=run_name,
            config=config,
            tags=[
                "ecostral",
                config.get("deployment_target", "unknown"),
                config.get("precision", "unknown"),
            ],
            reinit=True,
        )

    def log(
        self,
        accuracy: float,
        latency_ms: float,
        energy_kwh: float,
        co2_kg: float,
        electricity_cost_eur: float,
        gpu_cost_eur: float,
        carbon_cost_eur: float,
        total_cost_eur: float,
        precision: str,
        deployment_target: str,
        memory_usage_gb: float,
    ):
        """Log all 11 canonical Ecostral metrics to W&B."""
        import wandb
        wandb.log({
            "accuracy": accuracy,
            "latency_ms": latency_ms,
            "energy_kwh": energy_kwh,
            "co2_kg": co2_kg,
            "electricity_cost_eur": electricity_cost_eur,
            "gpu_cost_eur": gpu_cost_eur,
            "carbon_cost_eur": carbon_cost_eur,
            "total_cost_eur": total_cost_eur,
            "precision": precision,
            "deployment_target": deployment_target,
            "memory_usage_gb": memory_usage_gb,
        })

    def finish(self):
        import wandb
        wandb.finish()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.finish()
