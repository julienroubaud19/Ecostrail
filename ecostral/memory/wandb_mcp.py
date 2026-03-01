"""W&B Memory Context Provider — fetches and formats past experiment runs."""

from __future__ import annotations

import warnings
from typing import Optional

import pandas as pd

from ecostral.config import SECRETS, WANDB_PROJECT, WANDB_ENTITY

# Canonical metrics logged by every Ecostral run
CANONICAL_METRICS = [
    "precision",
    "deployment_target",
    "accuracy",
    "latency_ms",
    "energy_kwh",
    "co2_kg",
    "electricity_cost_eur",
    "gpu_cost_eur",
    "carbon_cost_eur",
    "total_cost_eur",
    "memory_usage_gb",
]


class WandBMemory:
    """
    Fetches past experiment runs from W&B to provide memory context
    for the Reasoning Engine.  Results are returned as DataFrames
    and can be formatted as concise text for LLM prompts.
    """

    def __init__(self):
        import wandb
        wandb.login(key=SECRETS.wandb_api_key, relogin=False)
        self._api = wandb.Api()
        self._project = WANDB_PROJECT
        self._entity = WANDB_ENTITY

    @property
    def _project_path(self) -> str:
        return f"{self._entity}/{self._project}" if self._entity else self._project

    def get_recent_runs(
        self,
        deployment_target: Optional[str] = None,
        n: int = 20,
    ) -> pd.DataFrame:
        """
        Fetch the N most recent finished runs for a given deployment target.
        Returns a DataFrame with all logged metrics and config.
        """
        filters: dict = {"state": "finished"}
        if deployment_target:
            filters["config.deployment_target"] = deployment_target

        try:
            runs = self._api.runs(
                self._project_path,
                filters=filters,
                order="-created_at",
                per_page=n,
            )
            records = []
            for run in runs:
                summary = {k: v for k, v in run.summary._json_dict.items()
                           if not k.startswith("_")}
                cfg = dict(run.config)
                records.append({
                    **cfg,
                    **summary,
                    "run_id": run.id,
                    "run_name": run.name,
                    "created_at": str(run.created_at),
                })
            return pd.DataFrame(records) if records else pd.DataFrame(columns=CANONICAL_METRICS)
        except Exception as e:
            warnings.warn(f"WandBMemory.get_recent_runs failed: {e}")
            return pd.DataFrame(columns=CANONICAL_METRICS)

    def get_pareto_runs(self, deployment_target: Optional[str] = None) -> pd.DataFrame:
        """Return only Pareto-dominant runs from past experiments."""
        df = self.get_recent_runs(deployment_target, n=200)
        if df.empty:
            return df
        from ecostral.pareto.selector import pareto_filter
        return pareto_filter(df)

    def format_for_prompt(
        self,
        df: pd.DataFrame,
        max_rows: int = 10,
    ) -> str:
        """Format past runs as concise text for the reasoning engine prompt."""
        if df.empty:
            return "No past experiments found for this deployment target."

        available = [c for c in CANONICAL_METRICS if c in df.columns]
        if not available:
            return "Past experiments found but no canonical metrics present."

        subset = df[available].head(max_rows)

        # Round floats for readability
        for col in subset.select_dtypes(include="float").columns:
            subset = subset.copy()
            subset[col] = subset[col].round(4)

        lines = [
            f"Past experiments ({len(subset)} shown, ordered newest first):",
            subset.to_string(index=False),
        ]
        return "\n".join(lines)
