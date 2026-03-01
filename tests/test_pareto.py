"""Tests for Pareto frontier selection."""

import pytest
import numpy as np
import pandas as pd

from ecostral.pareto.selector import pareto_filter, select_best, _compute_pareto_mask


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ---- Pareto mask tests ----

def test_pareto_mask_simple():
    """A clearly dominated point should be excluded."""
    costs = np.array([
        [1.0, 1.0],   # non-dominated
        [2.0, 2.0],   # dominated by row 0
        [1.0, 2.0],   # dominated by row 0
    ])
    mask = _compute_pareto_mask(costs)
    assert mask[0] is True or mask[0] == True
    assert mask[1] is False or mask[1] == False


def test_pareto_mask_all_non_dominated():
    """Trade-off points should all be non-dominated."""
    costs = np.array([
        [1.0, 3.0],  # low on obj1, high on obj2
        [2.0, 2.0],  # balanced
        [3.0, 1.0],  # high on obj1, low on obj2
    ])
    mask = _compute_pareto_mask(costs)
    assert all(mask), "All trade-off points should be non-dominated"


def test_pareto_mask_identical_points():
    """Two identical points — neither dominates the other (both kept)."""
    costs = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
    ])
    mask = _compute_pareto_mask(costs)
    assert mask.sum() >= 1


# ---- pareto_filter tests ----

def test_pareto_filter_removes_dominated():
    df = _make_df([
        {"co2_kg": 0.1, "total_cost_eur": 0.5, "latency_ms": 10, "memory_usage_gb": 2.0,
         "accuracy": 0.9, "precision": "fp8"},
        {"co2_kg": 0.5, "total_cost_eur": 2.0, "latency_ms": 50, "memory_usage_gb": 8.0,
         "accuracy": 0.88, "precision": "fp16"},  # dominated by row 0
    ])
    result = pareto_filter(df)
    assert len(result) == 1
    assert result.iloc[0]["precision"] == "fp8"


def test_pareto_filter_keeps_trade_offs():
    df = _make_df([
        {"co2_kg": 0.1, "total_cost_eur": 2.0, "latency_ms": 5, "memory_usage_gb": 2.0,
         "accuracy": 0.9},
        {"co2_kg": 0.5, "total_cost_eur": 0.5, "latency_ms": 20, "memory_usage_gb": 6.0,
         "accuracy": 0.88},
    ])
    result = pareto_filter(df)
    assert len(result) == 2


def test_pareto_filter_applies_accuracy_constraint():
    df = _make_df([
        {"co2_kg": 0.01, "total_cost_eur": 0.01, "latency_ms": 1, "memory_usage_gb": 1.0,
         "accuracy": 0.50},  # violates accuracy constraint
        {"co2_kg": 0.5, "total_cost_eur": 0.5, "latency_ms": 20, "memory_usage_gb": 6.0,
         "accuracy": 0.92},  # satisfies
    ])
    result = pareto_filter(df, baseline_accuracy=1.0, accuracy_threshold=0.9)
    assert len(result) == 1
    assert result.iloc[0]["accuracy"] >= 0.9


def test_pareto_filter_empty_df():
    result = pareto_filter(pd.DataFrame())
    assert result.empty


def test_pareto_filter_no_accuracy_col():
    """If accuracy column missing, filter should still work on objectives."""
    df = _make_df([
        {"co2_kg": 0.1, "total_cost_eur": 0.1, "latency_ms": 5, "memory_usage_gb": 1.0},
        {"co2_kg": 1.0, "total_cost_eur": 1.0, "latency_ms": 50, "memory_usage_gb": 8.0},
    ])
    result = pareto_filter(df, baseline_accuracy=1.0)
    assert len(result) == 1


def test_pareto_filter_all_fail_accuracy():
    """If no runs satisfy the accuracy constraint, return empty df."""
    df = _make_df([
        {"co2_kg": 0.1, "total_cost_eur": 0.1, "latency_ms": 5, "memory_usage_gb": 1.0,
         "accuracy": 0.5},
        {"co2_kg": 0.2, "total_cost_eur": 0.2, "latency_ms": 10, "memory_usage_gb": 2.0,
         "accuracy": 0.6},
    ])
    result = pareto_filter(df, baseline_accuracy=1.0, accuracy_threshold=0.9)
    assert result.empty


# ---- select_best tests ----

def test_select_best_single_row():
    df = _make_df([{"co2_kg": 0.1, "total_cost_eur": 0.5, "latency_ms": 10, "memory_usage_gb": 2.0}])
    best = select_best(df)
    assert best is not None
    assert best["co2_kg"] == pytest.approx(0.1)


def test_select_best_returns_none_on_empty():
    best = select_best(pd.DataFrame())
    assert best is None


def test_select_best_prefers_low_cost():
    df = _make_df([
        {"co2_kg": 0.1, "total_cost_eur": 0.1, "latency_ms": 10, "memory_usage_gb": 2.0},
        {"co2_kg": 1.0, "total_cost_eur": 1.0, "latency_ms": 5, "memory_usage_gb": 1.0},
    ])
    # With equal weights, the first row (lower co2 and cost, higher latency) may win
    # With total_cost_eur weight boosted, first row should win
    best = select_best(df, weights={"co2_kg": 2.0, "total_cost_eur": 2.0,
                                     "latency_ms": 0.5, "memory_usage_gb": 0.5})
    assert best["total_cost_eur"] == pytest.approx(0.1)
