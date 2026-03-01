"""Tests for the NVIDIA optimization pipeline."""

import os
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ecostral.reasoning.mistral_engine import FrugalConfig
from ecostral.optimizer.nemo_runner import NeMoRunner


def _torch_available() -> bool:
    try:
        import torch
        return True
    except ImportError:
        return False


# ---- NeMoRunner tests ----

def test_nemo_runner_is_available_false_when_docker_missing():
    """If docker is not found, is_available() returns False."""
    runner = NeMoRunner()
    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = FileNotFoundError("docker not found")
        assert runner.is_available() is False


def test_nemo_runner_is_available_false_on_nonzero_exit():
    runner = NeMoRunner()
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=1)
        assert runner.is_available() is False


def test_nemo_runner_is_available_true_when_image_exists():
    runner = NeMoRunner()
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        assert runner.is_available() is True


def test_nemo_runner_raises_on_nonzero_exit(tmp_path):
    runner = NeMoRunner()
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=1)
        with pytest.raises(RuntimeError, match="NeMo container exited"):
            runner.run(str(tmp_path / "fake_script.py"))


# ---- FrugalConfig dispatch tests ----

def test_quantization_dispatch_fp16(tmp_path):
    """FP16 quantization should call transformers and save model."""
    config = FrugalConfig(precision="fp16", technique="fp16")

    with patch("ecostral.optimizer.quantization._apply_fp16") as mock_fp16:
        mock_fp16.return_value = str(tmp_path / "fp16_model")
        from ecostral.optimizer.quantization import apply_quantization
        result = apply_quantization(str(tmp_path), config, output_dir=str(tmp_path / "out"))
        mock_fp16.assert_called_once()


def test_quantization_dispatch_awq(tmp_path):
    config = FrugalConfig(precision="int4", technique="awq")

    with patch("ecostral.optimizer.quantization._apply_awq") as mock_awq:
        mock_awq.return_value = str(tmp_path / "awq_model")
        from ecostral.optimizer.quantization import apply_quantization
        result = apply_quantization(str(tmp_path), config, output_dir=str(tmp_path / "out"))
        mock_awq.assert_called_once()


def test_quantization_dispatch_fp8_requires_nemo(tmp_path):
    """FP8 dispatch should call NeMoRunner."""
    config = FrugalConfig(precision="fp8", technique="fp8")

    with patch("ecostral.optimizer.quantization._apply_fp8_nemo") as mock_fp8:
        mock_fp8.return_value = str(tmp_path / "fp8_model")
        from ecostral.optimizer.quantization import apply_quantization
        result = apply_quantization(str(tmp_path), config, output_dir=str(tmp_path / "out"))
        mock_fp8.assert_called_once()


# ---- ONNX export tests ----

def test_validate_onnx_returns_false_for_nonexistent():
    from ecostral.optimizer.onnx_export import validate_onnx
    result = validate_onnx("/tmp/does_not_exist.onnx")
    assert result is False


# ---- compile_tools tests ----

@pytest.mark.skipif(
    not _torch_available(),
    reason="torch not installed"
)
def test_tune_batch_size_returns_int():
    """tune_batch_size should return a positive integer."""
    from ecostral.optimizer.compile_tools import tune_batch_size
    import torch

    mock_model = MagicMock()
    mock_model.eval.return_value = None
    mock_model.return_value = MagicMock()

    mock_hw = MagicMock()
    mock_hw.gpus = [MagicMock(total_memory_gb=93.0)]

    with patch("torch.randint") as mock_rand, \
         patch("torch.no_grad") as mock_ng, \
         patch("torch.cuda.synchronize"), \
         patch("time.perf_counter", side_effect=[0.0, 0.05, 0.0, 0.05, 0.0, 0.2]):
        mock_rand.return_value = MagicMock()
        result = tune_batch_size(
            model=mock_model,
            tokenizer=None,
            hardware=mock_hw,
            max_batch_size=4,
            device="cpu",
        )
        assert isinstance(result, int)
        assert result >= 1


def test_apply_kv_cache_compression_sliding_window():
    """KV cache compression should set sliding_window if available."""
    from ecostral.optimizer.compile_tools import apply_kv_cache_compression

    mock_model = MagicMock()
    mock_model.config.sliding_window = 1024

    result = apply_kv_cache_compression(mock_model, window_size=512)
    assert mock_model.config.sliding_window == 512
