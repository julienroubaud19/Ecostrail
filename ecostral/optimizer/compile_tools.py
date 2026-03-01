"""torch.compile, batch size tuning, and KV-cache compression utilities."""

from __future__ import annotations

from typing import Optional


def apply_torch_compile(model, backend: str = "inductor", mode: str = "reduce-overhead"):
    """
    Apply torch.compile to the model for faster inference.

    Args:
        model: A PyTorch model.
        backend: Compilation backend ("inductor", "cudagraphs", "aot_eager").
        mode: Compilation mode ("default", "reduce-overhead", "max-autotune").

    Returns:
        Compiled model.
    """
    import torch
    print(f"[torch.compile] backend={backend}, mode={mode}")
    return torch.compile(model, backend=backend, mode=mode)


def tune_batch_size(
    model,
    tokenizer,
    hardware,
    target_latency_ms: float = 100.0,
    max_batch_size: int = 64,
    sequence_length: int = 512,
    device: str = "cuda",
) -> int:
    """
    Binary search for the largest batch size that fits in GPU memory
    and meets the target latency.

    Args:
        model: A PyTorch model (already on device).
        tokenizer: Associated tokenizer.
        hardware: HardwareSpec (used for memory limits).
        target_latency_ms: Maximum acceptable latency per batch.
        max_batch_size: Upper bound for the search.
        sequence_length: Fixed sequence length for profiling.
        device: "cuda" or "cpu"

    Returns:
        Recommended batch size.
    """
    import torch
    import time

    model.eval()
    best_batch_size = 1

    lo, hi = 1, max_batch_size
    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            dummy = torch.randint(0, 1000, (mid, sequence_length), device=device)
            with torch.no_grad():
                # Warmup
                _ = model(input_ids=dummy)
                torch.cuda.synchronize()
                # Timed run
                t0 = time.perf_counter()
                _ = model(input_ids=dummy)
                torch.cuda.synchronize()
                latency = (time.perf_counter() - t0) * 1000.0

            if latency <= target_latency_ms:
                best_batch_size = mid
                lo = mid + 1
            else:
                hi = mid - 1

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            hi = mid - 1
        except Exception:
            hi = mid - 1

    print(f"[BatchTuner] Recommended batch size: {best_batch_size}")
    return best_batch_size


def apply_kv_cache_compression(model, window_size: int = 512):
    """
    Apply sliding-window KV cache to limit memory usage on long sequences.

    This is a lightweight approximation: sets attention sliding window
    if the model config supports it.
    """
    if hasattr(model, "config"):
        cfg = model.config
        if hasattr(cfg, "sliding_window"):
            cfg.sliding_window = window_size
            print(f"[KV-Cache] Set sliding_window={window_size}")
        elif hasattr(cfg, "max_position_embeddings"):
            print(f"[KV-Cache] Model does not support sliding window natively. "
                  f"Consider using a TRTLLM or vLLM backend for KV compression.")
    return model
