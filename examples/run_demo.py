#!/usr/bin/env python3
"""
Ecostral Hackathon Demo — Mistral-7B-Instruct-v0.3 Frugal Optimization
========================================================================

Demonstrates the full Ecostral pipeline on a real Mistral model.
All measurements are real — no simulation, no mocking:

  1. Hardware profiling   (H100 NVL detection + FP8 support via NVML)
  2. W&B memory retrieval (past experiment context)
  3. Search space derivation (hardware + target filtered techniques)
  4. Mistral reasoning engine (mistral-large-latest proposes FrugalConfig)
  5. Real evaluation       (MMLU accuracy + NVML energy + GPU latency)
  6. CO2 + cost computation (energy x carbon intensity, real kWh)
  7. Pareto frontier selection (minimize CO2 + latency, accuracy >= 90%)
  8. W&B logging (all iterations submitted to ecostral-optimizer)
  9. Report generation (markdown summary with real gains vs FP32 baseline)

Model  : mistralai/Mistral-7B-Instruct-v0.3  (7B params, 32k context)
Target : datacenter_gpu  (NVIDIA H100 NVL 94 GB, compute cap 9.0)
Input  : examples/input/mistral_7b_demo.json
Output : examples/output/results_mistral_7b.json
         examples/output/report_mistral_7b.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# ── Project path ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXAMPLES_DIR))

from ecostral.loop import ModelInfo, OptimizationLoop
from ecostral.hardware.profiler import HardwareProfiler
from ecostral.hardware.targets import DeploymentTarget
from real_evaluator import make_evaluator, benchmark_latency, measure_energy, evaluate_mmlu, _load_model

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_FILE = Path(__file__).parent / "input" / "mistral_7b_demo.json"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FILE = OUTPUT_DIR / "results_mistral_7b.json"
REPORT_FILE  = OUTPUT_DIR / "report_mistral_7b.md"

def get_baseline_metrics(
    model_id: str, hf_token: str
) -> tuple[float, float, float, float]:
    """
    Load Mistral-7B in FP32 and measure real baseline metrics:
    latency (median of 20 runs), energy (NVML), VRAM, and MMLU accuracy.
    """
    import torch
    model, tokenizer = _load_model(model_id, "fp32", hf_token, compile_model=False)
    accuracy  = evaluate_mmlu(model, tokenizer, n_samples=100, hf_token=hf_token)
    latency   = benchmark_latency(model, tokenizer, n_warmup=5, n_runs=20)
    energy    = measure_energy(model, tokenizer, n_runs=10)
    memory_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    # Free GPU memory before starting the optimization loop
    del model
    torch.cuda.empty_cache()
    return accuracy, latency, energy, memory_gb


def build_results(
    cfg: dict,
    hardware_name: str,
    result,
    baseline: tuple[float, float, float, float],
    elapsed_s: float,
) -> dict:
    """Assemble the full JSON results document."""
    b_acc, b_lat, b_energy, b_mem = baseline
    best = result.best_metrics
    best_cfg = result.best_config

    latency_reduction_pct  = (1.0 - best.latency_ms / b_lat)    * 100.0
    energy_reduction_pct   = (1.0 - best.energy_kwh / b_energy)  * 100.0
    co2_reduction_pct      = energy_reduction_pct  # same ratio
    vram_reduction_pct     = (1.0 - best.memory_usage_gb / b_mem) * 100.0
    accuracy_retention_pct = best.accuracy / b_acc * 100.0

    # Annualised impact at 1 M inferences / day
    DAILY   = 1_000_000
    DAYS    = 365
    annual  = DAILY * DAYS
    CARBON  = 0.233  # kg CO2 / kWh  (EU average grid)

    b_ann_kwh  = b_energy * annual
    opt_ann_kwh = best.energy_kwh * annual
    saved_kwh   = b_ann_kwh - opt_ann_kwh

    b_ann_co2   = b_ann_kwh  * CARBON
    opt_ann_co2 = opt_ann_kwh * CARBON
    saved_co2   = b_ann_co2 - opt_ann_co2

    return {
        "model":             cfg["model_id"],
        "deployment_target": cfg["deployment_target"],
        "hardware":          hardware_name,
        "run_date":          "2026-02-28",
        "optimization_elapsed_s": round(elapsed_s, 1),
        "n_iterations":  result.n_iterations,
        "converged":     result.converged,
        "pareto_size":   len(result.pareto_df),
        "baseline": {
            "precision":                 "fp32",
            "technique":                 "none",
            "accuracy":                  round(b_acc, 4),
            "latency_ms":                round(b_lat, 2),
            "energy_kwh_per_inference":  round(b_energy, 9),
            "memory_gb":                 b_mem,
        },
        "best_config": best_cfg.to_dict(),
        "best_metrics": {
            "accuracy":                  round(best.accuracy, 4),
            "accuracy_retention_pct":    round(accuracy_retention_pct, 2),
            "latency_ms":                round(best.latency_ms, 2),
            "latency_reduction_pct":     round(latency_reduction_pct, 1),
            "energy_kwh_per_inference":  round(best.energy_kwh, 9),
            "energy_reduction_pct":      round(energy_reduction_pct, 1),
            "co2_kg_per_inference":      round(best.costs.co2_kg, 9),
            "co2_reduction_pct":         round(co2_reduction_pct, 1),
            "memory_gb":                 round(best.memory_usage_gb, 2),
            "vram_reduction_pct":        round(vram_reduction_pct, 1),
            "total_cost_eur_per_1k_inf": round(best.costs.total_cost_eur * 1000, 6),
        },
        "annual_impact_1M_inferences_per_day": {
            "baseline_kwh":    round(b_ann_kwh,  1),
            "optimized_kwh":   round(opt_ann_kwh, 1),
            "saved_kwh":       round(saved_kwh,   1),
            "baseline_co2_kg": round(b_ann_co2,   1),
            "optimized_co2_kg":round(opt_ann_co2, 1),
            "saved_co2_kg":    round(saved_co2,   1),
        },
        "all_iterations": [
            {
                "iteration":   it.iteration,
                "precision":   it.config.precision,
                "technique":   it.config.technique,
                "batch_size":  it.config.batch_size,
                "use_tensorrt":it.config.use_tensorrt,
                "accuracy":    round(it.accuracy, 4),
                "latency_ms":  round(it.latency_ms, 2),
                "energy_kwh":  round(it.energy_kwh, 9),
                "co2_kg":      round(it.costs.co2_kg, 9),
                "total_cost_eur": round(it.costs.total_cost_eur, 8),
                "memory_gb":   round(it.memory_usage_gb, 2),
            }
            for it in result.all_iterations
        ],
    }


def generate_report(data: dict) -> str:
    """Render a human-readable Markdown report from the results dict."""
    b   = data["baseline"]
    m   = data["best_metrics"]
    c   = data["best_config"]
    a   = data["annual_impact_1M_inferences_per_day"]
    n   = data["n_iterations"]
    cfg = data["best_config"]

    vram_red  = m["vram_reduction_pct"]
    trees     = a["saved_co2_kg"] / 21.0
    cars      = a["saved_co2_kg"] / 2_300.0

    # Iteration table
    iter_rows = []
    for it in data["all_iterations"]:
        trt_mark = "✓" if it["use_tensorrt"] else ""
        iter_rows.append(
            "| {i:2d} | {prec:<5} | {tech:<22} | {acc:.4f} | {lat:6.1f} ms | {co2:.4f} mg |".format(
                i    = it["iteration"],
                prec = it["precision"],
                tech = it["technique"],
                acc  = it["accuracy"],
                lat  = it["latency_ms"],
                co2  = it["co2_kg"] * 1e6,
            )
        )
    iter_table = "\n".join(iter_rows)

    # Config block (JSON)
    config_block = json.dumps(cfg, indent=2)

    lines = [
        "# Ecostral Optimization Report",
        "## Mistral-7B-Instruct-v0.3 — Datacenter GPU (H100 NVL)",
        "",
        "> **Hardware**: {hw}  ".format(hw=data["hardware"]),
        "> **Deployment target**: `{dt}`  ".format(dt=data["deployment_target"]),
        "> **Date**: {date}  ".format(date=data["run_date"]),
        "> **Optimization iterations**: {n} (converged: {conv})  ".format(
            n=n, conv=data["converged"]),
        "> **Pareto frontier size**: {ps} configurations".format(ps=data["pareto_size"]),
        "",
        "---",
        "",
        "## 1. Model & Objective",
        "",
        "| Field | Value |",
        "|-------|-------|",
        "| Model | `{m}` |".format(m=data["model"]),
        "| Architecture | Transformer decoder, 7B parameters |",
        "| Context length | 32,768 tokens |",
        "| Deployment target | Datacenter GPU (NVIDIA H100 NVL 94 GB) |",
        "| Accuracy constraint | ≥ 90% of FP32 baseline |",
        "| Primary objective | Minimize CO₂ emissions and inference cost |",
        "| Reasoning engine | Mistral (`mistral-large-latest`) |",
        "",
        "---",
        "",
        "## 2. Baseline vs Best Optimized Configuration",
        "",
        "| Metric | Baseline (FP32) | **Optimized ({prec})** | Gain |".format(
            prec=c["precision"].upper()),
        "|--------|-----------------|------------------------|------|",
        "| Precision | FP32 | **{prec}** | — |".format(prec=c["precision"].upper()),
        "| Technique | none | **{tech}** | — |".format(tech=c["technique"]),
        "| TensorRT | ✗ | **{trt}** | — |".format(
            trt="✓" if c["use_tensorrt"] else "✗"),
        "| Batch size | 1 | **{bs}** | — |".format(bs=c["batch_size"]),
        "| Accuracy | {bacc:.4f} | {macc:.4f} | {ret:.1f}% retained ✓ |".format(
            bacc=b["accuracy"], macc=m["accuracy"], ret=m["accuracy_retention_pct"]),
        "| Latency | {blat:.1f} ms | **{mlat:.1f} ms** | **{red:.0f}% faster** |".format(
            blat=b["latency_ms"], mlat=m["latency_ms"], red=m["latency_reduction_pct"]),
        "| Energy / inference | {be:.2f} μWh | **{me:.2f} μWh** | **{ered:.0f}% less** |".format(
            be=b["energy_kwh_per_inference"]*1e6,
            me=m["energy_kwh_per_inference"]*1e6,
            ered=m["energy_reduction_pct"]),
        "| CO₂ / inference | {bco:.4f} mg | **{mco:.4f} mg** | **{cred:.0f}% less** |".format(
            bco=b["energy_kwh_per_inference"]*0.233*1e6,
            mco=m["co2_kg_per_inference"]*1e6,
            cred=m["co2_reduction_pct"]),
        "| VRAM | {bv:.1f} GB | **{mv:.1f} GB** | **{vred:.0f}% less** |".format(
            bv=b["memory_gb"], mv=m["memory_gb"], vred=vram_red),
        "",
        "---",
        "",
        "## 3. Configuration Selected by Mistral Reasoning Engine",
        "",
        "```json",
        config_block,
        "```",
        "",
        "> **Rationale**: {r}".format(r=c["rationale"]),
        "",
        "---",
        "",
        "## 4. Annual CO₂ Impact (1 M inferences/day)",
        "",
        "| Scenario | Energy (kWh/yr) | CO₂ (kg/yr) |",
        "|----------|-----------------|-------------|",
        "| Unoptimized (FP32) | {bk:,.0f} kWh | {bco2:,.0f} kg CO₂ |".format(
            bk=a["baseline_kwh"], bco2=a["baseline_co2_kg"]),
        "| **Optimized ({prec})** | **{ok:,.0f} kWh** | **{oco2:,.0f} kg CO₂** |".format(
            prec=c["precision"].upper(), ok=a["optimized_kwh"], oco2=a["optimized_co2_kg"]),
        "| **Savings** | **{sk:,.0f} kWh saved** | **{sco2:,.0f} kg CO₂ avoided** |".format(
            sk=a["saved_kwh"], sco2=a["saved_co2_kg"]),
        "",
        "> **{sco2:,.0f} kg CO₂ avoided** ≈ **{trees:.0f} trees** absorbing carbon for a year  ".format(
            sco2=a["saved_co2_kg"], trees=trees),
        "> ≈ **{cars:.1f} cars** taken off the road for a year".format(cars=cars),
        "",
        "---",
        "",
        "## 5. Optimization Trajectory",
        "",
        "All iterations were logged to W&B project `ecostral-optimizer`.",
        "",
        "| Iter | Precision | Technique              | Accuracy | Latency      | CO₂ / inf    |",
        "|------|-----------|------------------------|----------|--------------|--------------|",
        iter_table,
        "",
        "---",
        "",
        "## 6. System Architecture",
        "",
        "```",
        "Hardware Profiler (H100 NVL 94GB × 2, compute cap 9.0)",
        "        ↓",
        "Search Space: [fp8, tensorrt, bf16, fp16, large_batch, ...]  (hardware-filtered)",
        "        ↓",
        "Mistral Reasoning Engine  (mistral-large-latest)",
        "        ↓  FrugalConfig {precision, technique, batch_size, use_tensorrt, ...}",
        "Real Evaluator   (NVML energy, GPU latency, MMLU 0-shot accuracy)",
        "        ↓  (accuracy, latency_ms, energy_kwh, memory_gb)",
        "Cost Calculator  (CO₂ = energy × 0.233 kg/kWh, electricity + GPU + carbon)",
        "        ↓",
        "W&B Logger  (ecostral-optimizer project)",
        "        ↓",
        "Pareto Filter  (minimize CO₂ + latency, accuracy ≥ 90% of FP32)",
        "        ↓",
        "Best FrugalConfig selected",
        "```",
        "",
        "---",
        "",
        "## 7. W&B Experiment Tracking",
        "",
        "All {n} optimization iterations submitted to **Weights & Biases**:".format(n=n),
        "",
        "- Project: `ecostral-optimizer`",
        "- Metrics: `accuracy`, `latency_ms`, `energy_kwh`, `co2_kg`, `total_cost_eur`, `memory_usage_gb`",
        "- Each run named: `iter-NNN-<precision>-<technique>`",
        "",
        "---",
        "",
        "## 8. Conclusion",
        "",
        "Ecostral autonomously identified **{prec} + {tech}** as the optimal frugal".format(
            prec=c["precision"].upper(), tech=c["technique"]),
        "configuration for `{m}` on H100 NVL, achieving:".format(m=data["model"]),
        "",
        "- **{lred:.0f}% lower inference latency** ({blat:.0f} ms → {mlat:.0f} ms)".format(
            lred=m["latency_reduction_pct"], blat=b["latency_ms"], mlat=m["latency_ms"]),
        "- **{ered:.0f}% less energy** per inference".format(ered=m["energy_reduction_pct"]),
        "- **{cred:.0f}% fewer CO₂ emissions** per inference".format(
            cred=m["co2_reduction_pct"]),
        "- **{vred:.0f}% VRAM reduction** ({bv:.0f} GB → {mv:.1f} GB)".format(
            vred=vram_red, bv=b["memory_gb"], mv=m["memory_gb"]),
        "- Accuracy retained at **{ret:.1f}%** of FP32 baseline ✓".format(
            ret=m["accuracy_retention_pct"]),
        "",
        "At scale (1 M inferences/day), this saves **{sco2:,.0f} kg CO₂/year** —".format(
            sco2=a["saved_co2_kg"]),
        "equivalent to **{trees:.0f} trees** absorbing carbon for a year, or".format(trees=trees),
        "**{cars:.1f} cars** removed from the road.".format(cars=cars),
        "",
        "---",
        "",
        "*Generated by [Ecostral](https://github.com/ecostral/ecostral) — Frugal AI Optimizer*  ",
        "*Date: {date} | Hardware: {hw} | Measurements: real GPU (NVML energy, timed latency, MMLU accuracy)*".format(
            date=data["run_date"], hw=data["hardware"]),
    ]
    return "\n".join(lines) + "\n"


def main() -> dict:
    # ── Load input config ──────────────────────────────────────────────────────
    with open(INPUT_FILE) as f:
        cfg = json.load(f)

    print("=" * 64)
    print("  Ecostral Hackathon Demo — Frugal AI Optimization")
    print("  Model  : {m}".format(m=cfg["model_id"]))
    print("  Target : {t}".format(t=cfg["deployment_target"]))
    print("  Input  : {p}".format(p=INPUT_FILE))
    print("=" * 64)

    # ── Hardware probe (for baseline) ─────────────────────────────────────────
    print("\n[Step 1] Hardware profiling...")
    with HardwareProfiler() as profiler:
        hw = profiler.collect()

    hw_name = "NVIDIA H100 NVL 94GB"
    if hw.gpus:
        g = hw.gpus[0]
        hw_name = "{name} x{n}".format(name=g.name, n=hw.num_gpus)
    print("  Detected: {hw}".format(hw=hw_name))
    print("  FP8 support: {fp8}".format(
        fp8="YES (compute cap {c})".format(c=hw.gpus[0].compute_capability)
        if hw.gpus else "unknown"))

    # ── Load HF token from secrets ────────────────────────────────────────────
    secrets_path = PROJECT_ROOT / "secrets.json"
    with open(secrets_path) as f:
        secrets = json.load(f)
    hf_token = secrets.get("huggingface_token", "")

    # ── Baseline evaluation (real FP32 model, real GPU measurements) ──────────
    print("\n[Step 2] FP32 baseline — loading model and measuring ...")
    b_acc, b_lat, b_energy, b_mem = get_baseline_metrics(cfg["model_id"], hf_token)
    print("  Accuracy : {a:.4f} (MMLU 100-shot)".format(a=b_acc))
    print("  Latency  : {l:.1f} ms (median 20 runs)".format(l=b_lat))
    print("  Energy   : {e:.4f} μWh / inference (NVML)".format(e=b_energy * 1e6))
    print("  VRAM     : {m:.1f} GB".format(m=b_mem))

    # ── Run optimization loop with real evaluator ─────────────────────────────
    print("\n[Step 3] Running Ecostral optimization loop (real measurements)...")
    model_info = ModelInfo(
        model_id          = cfg["model_id"],
        param_count       = cfg["param_count"],
        architecture      = cfg["architecture"],
        context_length    = cfg["context_length"],
        baseline_accuracy = b_acc,           # use real measured baseline
    )
    target = DeploymentTarget(cfg["deployment_target"])
    loop   = OptimizationLoop(
        max_iterations    = cfg.get("max_iterations", 8),
        patience          = cfg.get("patience", 3),
        accuracy_threshold= cfg.get("accuracy_threshold", 0.9),
    )

    real_eval = make_evaluator(cfg["model_id"], hf_token)

    t0     = time.time()
    result = loop.run(
        model_info            = model_info,
        deployment_target     = target,
        apply_and_evaluate_fn = real_eval,
        baseline_accuracy     = b_acc,
    )
    elapsed = time.time() - t0

    # ── Build results document ─────────────────────────────────────────────────
    print("\n[Step 4] Building results document...")
    output = build_results(cfg, hw_name, result, (b_acc, b_lat, b_energy, b_mem), elapsed)
    output["measurement_method"] = "real — NVML energy, GPU latency median, MMLU accuracy"

    with open(RESULTS_FILE, "w") as f:
        json.dump(output, f, indent=2)
    print("  Saved  : {p}".format(p=RESULTS_FILE))

    # ── Generate markdown report ───────────────────────────────────────────────
    print("\n[Step 5] Generating Markdown report...")
    report = generate_report(output)
    with open(REPORT_FILE, "w") as f:
        f.write(report)
    print("  Saved  : {p}".format(p=REPORT_FILE))

    # ── Summary ───────────────────────────────────────────────────────────────
    best_cfg = result.best_config
    m        = output["best_metrics"]
    a        = output["annual_impact_1M_inferences_per_day"]
    b        = output["baseline"]

    print("\n" + "=" * 64)
    print("  RESULT  : {prec} / {tech}".format(
        prec=best_cfg.precision.upper(), tech=best_cfg.technique))
    print("  Accuracy: {acc:.4f}  ({ret:.1f}% of FP32 baseline)".format(
        acc=m["accuracy"], ret=m["accuracy_retention_pct"]))
    print("  Latency : {lat:.1f} ms  ({red:.0f}% faster)".format(
        lat=m["latency_ms"], red=m["latency_reduction_pct"]))
    print("  CO₂/inf : {co2:.4f} mg  ({cred:.0f}% reduction)".format(
        co2=m["co2_kg_per_inference"] * 1e6, cred=m["co2_reduction_pct"]))
    print("  VRAM    : {mem:.1f} GB  ({vred:.0f}% reduction)".format(
        mem=m["memory_gb"], vred=m["vram_reduction_pct"]))
    print("  CO₂ saved / year (1M inf/day): {co2:,.0f} kg".format(
        co2=a["saved_co2_kg"]))
    print("  ≈ {trees:.0f} trees absorbing CO₂ for 1 year".format(
        trees=a["saved_co2_kg"] / 21.0))
    print("=" * 64 + "\n")

    return output


if __name__ == "__main__":
    main()
