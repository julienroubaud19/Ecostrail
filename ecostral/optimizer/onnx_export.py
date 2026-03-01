"""ONNX export for mobile/CPU deployment targets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def export_to_onnx(
    model_path: str,
    output_path: str,
    opset_version: int = 17,
    dynamic_axes: bool = True,
    max_length: int = 512,
    device: str = "cpu",
) -> str:
    """
    Export a HuggingFace CausalLM model to ONNX format.

    Args:
        model_path: HuggingFace model path or ID.
        output_path: Path for the output .onnx file.
        opset_version: ONNX opset version.
        dynamic_axes: Whether to use dynamic batch/sequence axes.
        max_length: Max sequence length for static shape export.
        device: "cpu" or "cuda"

    Returns:
        Path to the exported .onnx file.
    """
    try:
        from optimum.exporters.onnx import main_export
    except ImportError:
        return _export_onnx_torch(model_path, output_path, opset_version,
                                  dynamic_axes, max_length, device)

    output_dir = str(Path(output_path).parent)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"[ONNX Export] Exporting {model_path} → {output_path}")
    main_export(
        model_name_or_path=model_path,
        output=output_dir,
        task="text-generation",
        opset=opset_version,
        device=device,
    )
    # optimum writes model.onnx into output_dir
    onnx_file = Path(output_dir) / "model.onnx"
    if onnx_file.exists() and str(onnx_file) != output_path:
        onnx_file.rename(output_path)

    print(f"[ONNX Export] Saved to {output_path}")
    return output_path


def _export_onnx_torch(
    model_path: str,
    output_path: str,
    opset_version: int,
    dynamic_axes: bool,
    max_length: int,
    device: str,
) -> str:
    """Fallback: torch.onnx.export directly."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[ONNX Export] Using torch.onnx.export (fallback)")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.eval()

    dummy_input = torch.ones(1, max_length, dtype=torch.long)
    if device == "cuda":
        model = model.cuda()
        dummy_input = dummy_input.cuda()

    axes = None
    if dynamic_axes:
        axes = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input,),
            output_path,
            opset_version=opset_version,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes=axes,
        )

    print(f"[ONNX Export] Saved to {output_path}")
    return output_path


def validate_onnx(onnx_path: str) -> bool:
    """Validate the exported ONNX model."""
    try:
        import onnx
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print(f"[ONNX Validate] {onnx_path} is valid.")
        return True
    except Exception as e:
        print(f"[ONNX Validate] Validation failed: {e}")
        return False
