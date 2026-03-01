"""Latency benchmarker for model inference."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class BenchmarkResult:
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_tok_s: float
    memory_usage_gb: float
    n_runs: int


def run_benchmark(
    model,
    tokenizer,
    prompt: str = "The frugal AI deployment system",
    max_new_tokens: int = 128,
    n_warmup: int = 5,
    n_runs: int = 50,
    device: str = "cuda",
) -> BenchmarkResult:
    """
    Benchmark model inference latency and throughput.

    Args:
        model: A HuggingFace CausalLM (already on device).
        tokenizer: Associated tokenizer.
        prompt: Input text for benchmarking.
        max_new_tokens: Number of tokens to generate per run.
        n_warmup: Number of warmup runs (not measured).
        n_runs: Number of timed runs.
        device: "cuda" or "cpu"

    Returns:
        BenchmarkResult with latency percentiles and throughput.
    """
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    latencies_ms = []

    model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            if device == "cuda":
                torch.cuda.synchronize()

        # Timed runs
        for _ in range(n_runs):
            t0 = time.perf_counter()
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(0.95 * len(latencies_ms))]
    p99 = latencies_ms[int(0.99 * len(latencies_ms))]

    # Tokens per second: max_new_tokens per p50 latency
    throughput = max_new_tokens / (p50 / 1000.0) if p50 > 0 else 0.0

    memory_gb = _get_memory_usage_gb(model, device)

    return BenchmarkResult(
        latency_p50_ms=round(p50, 2),
        latency_p95_ms=round(p95, 2),
        latency_p99_ms=round(p99, 2),
        throughput_tok_s=round(throughput, 1),
        memory_usage_gb=round(memory_gb, 3),
        n_runs=n_runs,
    )


def _get_memory_usage_gb(model, device: str) -> float:
    """Return model GPU memory footprint in GiB."""
    try:
        import torch
        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
    except Exception:
        pass
    # Fallback: estimate from parameter count
    try:
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        return param_bytes / (1024**3)
    except Exception:
        return 0.0
