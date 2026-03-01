"""Pareto frontier selection for frugal AI optimization.

Objectives (all minimized):
    - co2_kg
    - total_cost_eur
    - latency_ms
    - memory_usage_gb

Primary constraint:
    accuracy >= 0.9 * baseline_accuracy  (from CLAUDE.md §7)

Configuration A dominates B if:
    - Lower or equal on ALL objectives
    - Strictly lower on AT LEAST ONE objective
    - Both satisfy the accuracy constraint
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


PARETO_OBJECTIVES = ["co2_kg", "total_cost_eur", "latency_ms", "memory_usage_gb"]


def pareto_filter(
    df: pd.DataFrame,
    objectives: Optional[list[str]] = None,
    baseline_accuracy: Optional[float] = None,
    accuracy_col: str = "accuracy",
    accuracy_threshold: float = 0.9,
) -> pd.DataFrame:
    """
    Filter a DataFrame to only the Pareto-dominant rows.

    Args:
        df: DataFrame of experiment runs (rows = configs, cols = metrics).
        objectives: Columns to minimize. Defaults to PARETO_OBJECTIVES.
        baseline_accuracy: If provided, enforces accuracy >= threshold × baseline.
        accuracy_col: Column name for accuracy.
        accuracy_threshold: Minimum fraction of baseline accuracy (default 0.9).

    Returns:
        DataFrame containing only non-dominated rows.
    """
    if df.empty:
        return df.copy()

    objectives = objectives or PARETO_OBJECTIVES

    # Filter to available objective columns
    available_obj = [c for c in objectives if c in df.columns]
    if not available_obj:
        return df.copy()

    working = df.copy().reset_index(drop=True)

    # Apply accuracy constraint
    if baseline_accuracy is not None and accuracy_col in working.columns:
        min_accuracy = accuracy_threshold * baseline_accuracy
        working = working[working[accuracy_col] >= min_accuracy]
        if working.empty:
            return working

    # Extract objective matrix (minimize all)
    obj_matrix = working[available_obj].to_numpy(dtype=float)

    # Mark non-dominated rows
    is_pareto = _compute_pareto_mask(obj_matrix)
    return working[is_pareto].reset_index(drop=True)


def _compute_pareto_mask(costs: np.ndarray) -> np.ndarray:
    """
    Returns a boolean mask where True = non-dominated (Pareto-optimal).

    A point is dominated if there exists another point that is:
    - <= on all objectives
    - <  on at least one objective
    """
    n = len(costs)
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_pareto[i]:
            continue
        # Check if i is dominated by any j
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # j dominates i if j <= i on all objectives and j < i on at least one
            if np.all(costs[j] <= costs[i]) and np.any(costs[j] < costs[i]):
                is_pareto[i] = False
                break

    return is_pareto


def select_best(
    df: pd.DataFrame,
    weights: Optional[dict[str, float]] = None,
    objectives: Optional[list[str]] = None,
) -> Optional[pd.Series]:
    """
    Select the single best configuration from a Pareto-optimal set
    using weighted sum scalarization.

    Args:
        df: Pareto-optimal runs DataFrame.
        weights: Dict mapping objective → weight (higher weight = more important).
                 Defaults to equal weights.
        objectives: Objective columns to consider.

    Returns:
        The row (pd.Series) with the lowest weighted score, or None if df is empty.
    """
    if df.empty:
        return None

    objectives = objectives or PARETO_OBJECTIVES
    available_obj = [c for c in objectives if c in df.columns]
    if not available_obj:
        return df.iloc[0]

    weights = weights or {obj: 1.0 for obj in available_obj}

    obj_matrix = df[available_obj].to_numpy(dtype=float)

    # Min-max normalize each objective to [0, 1]
    col_min = obj_matrix.min(axis=0)
    col_max = obj_matrix.max(axis=0)
    col_range = col_max - col_min
    col_range[col_range == 0] = 1.0  # avoid division by zero
    normalized = (obj_matrix - col_min) / col_range

    # Weighted sum
    weight_vec = np.array([weights.get(obj, 1.0) for obj in available_obj])
    scores = normalized @ weight_vec

    best_idx = int(np.argmin(scores))
    return df.iloc[best_idx]
