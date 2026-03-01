"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from ecostral.api.main import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_hardware_endpoint_returns_h100():
    r = client.get("/hardware")
    assert r.status_code == 200
    data = r.json()
    assert data["num_gpus"] == 2
    assert data["has_cuda"] is True
    assert len(data["gpus"]) == 2
    for gpu in data["gpus"]:
        assert "H100" in gpu["name"]
        assert gpu["supports_fp8"] is True


def test_runs_endpoint_no_target():
    """GET /runs should return 200 even with empty W&B history."""
    with patch("ecostral.memory.wandb_mcp.WandBMemory.get_recent_runs") as mock_runs:
        import pandas as pd
        mock_runs.return_value = pd.DataFrame()
        r = client.get("/runs")
        assert r.status_code == 200
        assert r.json() == []


def test_pareto_endpoint():
    with patch("ecostral.memory.wandb_mcp.WandBMemory.get_pareto_runs") as mock_pareto:
        import pandas as pd
        mock_pareto.return_value = pd.DataFrame()
        r = client.get("/pareto?deployment_target=datacenter_gpu")
        assert r.status_code == 200
        data = r.json()
        assert data["deployment_target"] == "datacenter_gpu"
        assert data["pareto_size"] == 0


def test_optimize_invalid_target():
    r = client.post("/optimize", json={
        "model_id": "facebook/opt-125m",
        "deployment_target": "invalid_target",
    })
    assert r.status_code == 422


def test_optimize_stub_datacenter(monkeypatch):
    """Test the /optimize endpoint with mocked reasoning engine."""
    from ecostral.reasoning.mistral_engine import FrugalConfig
    import json

    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps({
        "precision": "fp8",
        "technique": "tensorrt",
        "batch_size": 8,
        "use_tensorrt": True,
        "use_onnx": False,
        "additional_techniques": [],
        "rationale": "FP8 TensorRT is optimal for H100.",
    })

    with patch("mistralai.Mistral") as mock_mistral_cls:
        mock_client = MagicMock()
        mock_client.chat.complete.return_value = mock_response
        mock_mistral_cls.return_value = mock_client

        with patch("wandb.login"), patch("wandb.init"), patch("wandb.log"), patch("wandb.finish"):
            with patch("wandb.Api") as mock_api_cls:
                mock_api = MagicMock()
                mock_api.runs.return_value = []
                mock_api_cls.return_value = mock_api

                r = client.post("/optimize", json={
                    "model_id": "facebook/opt-125m",
                    "deployment_target": "datacenter_gpu",
                    "baseline_accuracy": 0.85,
                    "max_iterations": 2,
                })

    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["n_iterations"] >= 1
    assert "best_config" in data
    assert data["best_config"]["precision"] in [
        "fp8", "fp16", "bf16", "int8", "int4", "fp32"
    ]
