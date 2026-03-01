"""Accuracy measurement using perplexity on WikiText-2."""

from __future__ import annotations

import math
from typing import Optional


def measure_perplexity(
    model,
    tokenizer,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_length: int = 1024,
    stride: int = 512,
    device: str = "cuda",
    num_samples: Optional[int] = None,
) -> float:
    """
    Measure perplexity on WikiText-2 (lower = better).

    Perplexity is used as a proxy for accuracy across all model types.
    The accuracy metric in logs is stored as 1/perplexity for maximization.

    Returns:
        Perplexity (float). Lower is better.
    """
    import torch
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(dataset["text"])

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    seq_len = input_ids.size(1)
    if num_samples:
        seq_len = min(seq_len, num_samples * max_length)
        input_ids = input_ids[:, :seq_len]

    nlls = []
    prev_end_loc = 0

    model.eval()
    with torch.no_grad():
        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            input_chunk = input_ids[:, begin_loc:end_loc]
            target_ids = input_chunk.clone()
            target_ids[:, :-trg_len] = -100

            outputs = model(input_chunk, labels=target_ids)
            nlls.append(outputs.loss * trg_len)

            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

    ppl = math.exp(torch.stack(nlls).sum() / seq_len)
    return float(ppl)


def perplexity_to_accuracy(perplexity: float, baseline_perplexity: float) -> float:
    """
    Convert perplexity ratio to a 0–1 accuracy-like metric.

    accuracy = baseline_perplexity / perplexity
    (1.0 = same as baseline; >1 = better; <1 = worse)
    """
    return baseline_perplexity / perplexity
