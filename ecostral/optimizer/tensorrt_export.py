"""TensorRT-LLM export — designed to run inside the NeMo Framework Docker container."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def export_to_tensorrt(
    model_path: str,
    precision: str,
    output_path: str,
    max_input_len: int = 2048,
    max_output_len: int = 512,
    max_batch_size: int = 8,
    tp_size: int = 1,
    pp_size: int = 1,
) -> str:
    """
    Export a HuggingFace model to TensorRT-LLM engine.

    This function is intended to run inside the NeMo Docker container where
    tensorrt_llm is available. On the host, it is dispatched via NeMoRunner.

    Args:
        model_path: Path to the HuggingFace model directory.
        precision: One of "fp16", "bf16", "int8", "fp8", "int4".
        output_path: Directory to write the TensorRT engine.
        tp_size: Tensor parallel size.
        pp_size: Pipeline parallel size.

    Returns:
        Path to the exported engine directory.
    """
    try:
        import tensorrt_llm
        from tensorrt_llm.builder import BuildConfig
    except ImportError:
        raise ImportError(
            "tensorrt_llm not found. This function must run inside the NeMo Docker container.\n"
            "Use NeMoRunner to invoke it: ecostral.optimizer.nemo_runner.NeMoRunner"
        )

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path)
    arch = config.model_type

    print(f"[TensorRT Export] Model arch: {arch}")
    print(f"[TensorRT Export] Precision: {precision}")
    print(f"[TensorRT Export] Output: {output_path}")
    print(f"[TensorRT Export] TP={tp_size}, PP={pp_size}")

    Path(output_path).mkdir(parents=True, exist_ok=True)

    # Precision mapping
    dtype_map = {
        "fp16": "float16",
        "bf16": "bfloat16",
        "fp8": "float8",
        "int8": "int8",
        "int4": "int4",
    }
    dtype = dtype_map.get(precision, "float16")

    # Build config
    build_config = BuildConfig(
        max_input_len=max_input_len,
        max_seq_len=max_input_len + max_output_len,
        max_batch_size=max_batch_size,
    )

    # Use TRTLLM's LLM API for end-to-end conversion
    from tensorrt_llm import LLM
    llm = LLM(
        model=model_path,
        dtype=dtype,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        build_config=build_config,
    )
    llm.save(output_path)

    print(f"[TensorRT Export] Engine saved to {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TensorRT-LLM Export Script")
    parser.add_argument("--model", required=True, help="HuggingFace model path or ID")
    parser.add_argument("--precision", default="fp16",
                        choices=["fp32", "fp16", "bf16", "fp8", "int8", "int4"])
    parser.add_argument("--output", required=True, help="Output directory for TRT engine")
    parser.add_argument("--max-input-len", type=int, default=2048)
    parser.add_argument("--max-output-len", type=int, default=512)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--pp-size", type=int, default=1)
    args = parser.parse_args()

    result = export_to_tensorrt(
        model_path=args.model,
        precision=args.precision,
        output_path=args.output,
        max_input_len=args.max_input_len,
        max_output_len=args.max_output_len,
        max_batch_size=args.max_batch_size,
        tp_size=args.tp_size,
        pp_size=args.pp_size,
    )
    print(f"Export complete: {result}")
