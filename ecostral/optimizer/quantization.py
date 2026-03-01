"""Quantization wrappers: FP16, INT8, INT4, FP8, GPTQ, AWQ, SmoothQuant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from ecostral.reasoning.mistral_engine import FrugalConfig


def apply_quantization(
    model_path: str,
    config: FrugalConfig,
    output_dir: Optional[str] = None,
    device: str = "cuda",
) -> str:
    """
    Apply the quantization technique specified in config to the model at model_path.

    Returns the path to the quantized model.
    """
    model_path = str(model_path)
    output_dir = output_dir or f"{model_path}-{config.precision}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    precision = config.precision.lower()
    technique = config.technique.lower()

    if precision == "fp16" or technique == "fp16":
        return _apply_fp16(model_path, output_dir, device)

    elif precision == "bf16" or technique == "bf16":
        return _apply_bf16(model_path, output_dir, device)

    elif technique in ("awq", "int4") and precision == "int4":
        return _apply_awq(model_path, output_dir)

    elif technique in ("gptq",) or (precision == "int4" and technique != "awq"):
        return _apply_gptq(model_path, output_dir)

    elif precision == "int8" or technique in ("int8", "smoothquant"):
        return _apply_int8(model_path, output_dir, device)

    elif precision == "fp8":
        return _apply_fp8_nemo(model_path, output_dir, config)

    else:
        # Default: FP16
        return _apply_fp16(model_path, output_dir, device)


def _apply_fp16(model_path: str, output_dir: str, device: str = "cuda") -> str:
    """Convert model to FP16 and save."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    print(f"[Quantization] Applying FP16 to {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map=device
    )
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[Quantization] FP16 model saved to {output_dir}")
    return output_dir


def _apply_bf16(model_path: str, output_dir: str, device: str = "cuda") -> str:
    """Convert model to BF16 and save."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    print(f"[Quantization] Applying BF16 to {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=device
    )
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _apply_int8(model_path: str, output_dir: str, device: str = "cuda") -> str:
    """Apply INT8 quantization using bitsandbytes via transformers."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import torch

    print(f"[Quantization] Applying INT8 (bitsandbytes) to {model_path}")
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map=device,
    )
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _apply_awq(model_path: str, output_dir: str) -> str:
    """Apply INT4 AWQ quantization."""
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("autoawq is required: pip install autoawq")

    print(f"[Quantization] Applying AWQ INT4 to {model_path}")
    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }
    model = AutoAWQForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.quantize(tokenizer, quant_config=quant_config)
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _apply_gptq(model_path: str, output_dir: str) -> str:
    """Apply INT4 GPTQ quantization."""
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("auto-gptq is required: pip install auto-gptq")

    print(f"[Quantization] Applying GPTQ INT4 to {model_path}")
    quantize_config = BaseQuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config)
    # Use a small calibration dataset
    examples = [tokenizer("The frugal AI system minimizes energy consumption.", return_tensors="pt")]
    model.quantize(examples)
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _apply_fp8_nemo(model_path: str, output_dir: str, config: FrugalConfig) -> str:
    """Apply FP8 quantization via NeMo TensorRT-LLM (runs inside Docker container)."""
    from ecostral.optimizer.nemo_runner import NeMoRunner
    from ecostral.config import PROJECT_ROOT

    runner = NeMoRunner()
    if not runner.is_available():
        raise RuntimeError(
            "NeMo Docker image not available. Run: bash scripts/pull_nemo_docker.sh"
        )

    script = str(PROJECT_ROOT / "ecostral" / "optimizer" / "tensorrt_export.py")
    runner.run(
        script_path=script,
        args=[
            "--model", model_path,
            "--precision", "fp8",
            "--output", output_dir,
        ],
    )
    return output_dir
