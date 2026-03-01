"""Tests for W&B memory layer — uses mocked W&B API."""

import pytest
import pandas as pd
from unittest.mock import MagicMock, patch, PropertyMock

from ecostral.memory.wandb_mcp import WandBMemory, CANONICAL_METRICS


def _make_mock_run(precision="fp16", deployment_target="datacenter_gpu",
                   accuracy=0.85, latency_ms=12.5, energy_kwh=0.001,
                   co2_kg=0.0002, total_cost_eur=0.005, memory_usage_gb=8.0):
    run = MagicMock()
    summary_data = {
        "accuracy": accuracy,
        "latency_ms": latency_ms,
        "energy_kwh": energy_kwh,
        "co2_kg": co2_kg,
        "electricity_cost_eur": energy_kwh * 0.12,
        "gpu_cost_eur": 0.003,
        "carbon_cost_eur": co2_kg * 0.05,
        "total_cost_eur": total_cost_eur,
        "memory_usage_gb": memory_usage_gb,
    }
    run.summary._json_dict = summary_data
    run.config = {
        "precision": precision,
        "deployment_target": deployment_target,
    }
    run.id = "abc123"
    run.name = f"ecostral-{precision}"
    run.created_at = "2025-01-01T00:00:00"
    return run


@pytest.fixture
def mock_wandb(monkeypatch):
    """Patch wandb.login and wandb.Api for all memory tests."""
    with patch("ecostral.memory.wandb_mcp.SECRETS") as mock_secrets, \
         patch("wandb.login"), \
         patch("wandb.Api") as mock_api_class:
        mock_secrets.wandb_api_key = "fake-key"
        mock_api = MagicMock()
        mock_api_class.return_value = mock_api
        yield mock_api


def test_get_recent_runs_returns_dataframe(mock_wandb):
    mock_run = _make_mock_run()
    mock_wandb.runs.return_value = [mock_run]

    mem = WandBMemory()
    df = mem.get_recent_runs("datacenter_gpu", n=5)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert "accuracy" in df.columns
    assert "precision" in df.columns


def test_get_recent_runs_empty_on_api_failure(mock_wandb):
    mock_wandb.runs.side_effect = Exception("API error")

    mem = WandBMemory()
    df = mem.get_recent_runs("datacenter_gpu", n=5)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_get_recent_runs_multiple_runs(mock_wandb):
    runs = [
        _make_mock_run(precision="fp16"),
        _make_mock_run(precision="int8", latency_ms=8.0),
        _make_mock_run(precision="int4", latency_ms=5.0, memory_usage_gb=4.0),
    ]
    mock_wandb.runs.return_value = runs

    mem = WandBMemory()
    df = mem.get_recent_runs("datacenter_gpu", n=10)

    assert len(df) == 3
    assert set(df["precision"].tolist()) == {"fp16", "int8", "int4"}


def test_format_for_prompt_empty_df():
    mem = WandBMemory.__new__(WandBMemory)
    mem._api = MagicMock()
    mem._project = "test"
    mem._entity = None

    result = mem.format_for_prompt(pd.DataFrame())
    assert "No past experiments" in result


def test_format_for_prompt_with_data(mock_wandb):
    runs = [_make_mock_run(precision=p) for p in ["fp16", "int8"]]
    mock_wandb.runs.return_value = runs

    mem = WandBMemory()
    df = mem.get_recent_runs("datacenter_gpu")
    text = mem.format_for_prompt(df)

    assert "Past experiments" in text
    assert "precision" in text.lower() or "accuracy" in text.lower()


def test_format_for_prompt_has_canonical_metrics(mock_wandb):
    mock_wandb.runs.return_value = [_make_mock_run()]

    mem = WandBMemory()
    df = mem.get_recent_runs("datacenter_gpu")
    text = mem.format_for_prompt(df)

    # At least some canonical metrics should appear
    found = sum(1 for m in CANONICAL_METRICS if m in text)
    assert found >= 3


def test_canonical_metrics_count():
    assert len(CANONICAL_METRICS) == 11
