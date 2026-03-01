"""Tests for search space derivation and Mistral reasoning engine."""

import json
import pytest
from unittest.mock import MagicMock, patch

from ecostral.hardware.targets import DeploymentTarget, TARGET_PROFILES
from ecostral.optimizer.search_space import derive_search_space
from ecostral.reasoning.mistral_engine import FrugalConfig, ReasoningEngine


# ---- Fixtures ----

def _make_hw_spec(num_gpus=2, supports_fp8=True, supports_bf16=True,
                  total_memory_gb=93.6, has_cuda=True):
    """Build a minimal HardwareSpec-like object for testing."""
    gpu = MagicMock()
    gpu.supports_fp8 = supports_fp8
    gpu.supports_bf16 = supports_bf16
    gpu.total_memory_gb = total_memory_gb

    spec = MagicMock()
    spec.gpus = [gpu] * num_gpus
    spec.num_gpus = num_gpus
    spec.has_cuda = has_cuda
    spec.to_dict.return_value = {
        "num_gpus": num_gpus,
        "gpus": [{"name": "NVIDIA H100 NVL", "supports_fp8": supports_fp8}],
    }
    return spec


# ---- Search space tests ----

def test_datacenter_includes_fp8():
    hw = _make_hw_spec(supports_fp8=True)
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert "fp8" in space


def test_datacenter_includes_tensorrt():
    hw = _make_hw_spec(supports_fp8=True, has_cuda=True)
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert "tensorrt" in space


def test_datacenter_includes_tensor_parallel():
    hw = _make_hw_spec(num_gpus=2)
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert "tensor_parallel" in space


def test_smartphone_excludes_fp8():
    hw = _make_hw_spec()
    space = derive_search_space(hw, DeploymentTarget.SMARTPHONE)
    assert "fp8" not in space


def test_smartphone_excludes_tensorrt():
    hw = _make_hw_spec()
    space = derive_search_space(hw, DeploymentTarget.SMARTPHONE)
    assert "tensorrt" not in space


def test_smartphone_includes_int8():
    hw = _make_hw_spec()
    space = derive_search_space(hw, DeploymentTarget.SMARTPHONE)
    assert "int8" in space


def test_no_fp8_without_hopper():
    hw = _make_hw_spec(supports_fp8=False)
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert "fp8" not in space


def test_no_tensor_parallel_single_gpu():
    hw = _make_hw_spec(num_gpus=1)
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert "tensor_parallel" not in space


def test_search_space_returns_list():
    hw = _make_hw_spec()
    space = derive_search_space(hw, DeploymentTarget.DATACENTER_GPU)
    assert isinstance(space, list)
    assert len(space) > 0


def test_cpu_only_no_cuda_techniques():
    hw = _make_hw_spec(has_cuda=False, num_gpus=0)
    hw.has_cuda = False
    space = derive_search_space(hw, DeploymentTarget.CPU_ONLY)
    assert "tensorrt" not in space
    assert "fp8" not in space


# ---- Reasoning engine tests (mocked Mistral) ----

def _mock_mistral_response(json_payload: dict):
    """Build a mock Mistral chat response."""
    choice = MagicMock()
    choice.message.content = json.dumps(json_payload)
    response = MagicMock()
    response.choices = [choice]
    return response


@pytest.fixture
def mock_mistral():
    with patch("ecostral.reasoning.mistral_engine.SECRETS") as mock_secrets, \
         patch("mistralai.Mistral") as mock_mistral_class:
        mock_secrets.mistral_api_key = "fake-key"
        mock_client = MagicMock()
        mock_mistral_class.return_value = mock_client
        yield mock_client


def test_reasoning_engine_returns_frugal_config(mock_mistral):
    mock_mistral.chat.complete.return_value = _mock_mistral_response({
        "precision": "fp8",
        "technique": "tensorrt",
        "batch_size": 32,
        "use_tensorrt": True,
        "use_onnx": False,
        "additional_techniques": ["kv_cache_compression"],
        "rationale": "FP8 with TensorRT is optimal for H100 datacenter inference.",
    })

    hw = _make_hw_spec()
    engine = ReasoningEngine()
    config = engine.propose(
        hardware=hw,
        past_runs_text="No past experiments found.",
        search_space=["fp8", "tensorrt", "kv_cache_compression"],
        model_info={"model_id": "facebook/opt-125m", "param_count": "125M"},
        baseline_accuracy=0.85,
    )

    assert isinstance(config, FrugalConfig)
    assert config.precision == "fp8"
    assert config.technique == "tensorrt"
    assert config.batch_size == 32
    assert config.use_tensorrt is True
    assert len(config.rationale) > 0


def test_reasoning_engine_fallback_on_bad_json(mock_mistral):
    choice = MagicMock()
    choice.message.content = "This is not JSON at all!"
    response = MagicMock()
    response.choices = [choice]
    mock_mistral.chat.complete.return_value = response

    hw = _make_hw_spec()
    engine = ReasoningEngine()
    config = engine.propose(
        hardware=hw,
        past_runs_text="",
        search_space=["fp16", "int8"],
        model_info={"model_id": "test"},
    )

    assert isinstance(config, FrugalConfig)
    assert config.precision in ("fp16", "int8", "fp32", "bf16", "fp8", "int4")


def test_reasoning_engine_sanitizes_invalid_technique(mock_mistral):
    mock_mistral.chat.complete.return_value = _mock_mistral_response({
        "precision": "fp16",
        "technique": "super_secret_technique_that_doesnt_exist",
        "batch_size": 1,
        "use_tensorrt": False,
        "use_onnx": False,
        "additional_techniques": [],
        "rationale": "Test.",
    })

    hw = _make_hw_spec()
    engine = ReasoningEngine()
    config = engine.propose(
        hardware=hw,
        past_runs_text="",
        search_space=["fp16", "int8"],
        model_info={"model_id": "test"},
    )

    # Invalid technique should be replaced with first in search space
    assert config.technique in ["fp16", "int8"]


def test_frugal_config_to_dict():
    cfg = FrugalConfig(
        precision="int8",
        technique="awq",
        batch_size=4,
        use_tensorrt=False,
        use_onnx=True,
        additional_techniques=["pruning"],
        rationale="INT8 AWQ is efficient.",
    )
    d = cfg.to_dict()
    assert d["precision"] == "int8"
    assert d["technique"] == "awq"
    assert d["use_onnx"] is True
    assert "pruning" in d["additional_techniques"]
