#!/usr/bin/env python3
"""Workload benchmark: long-context inference and concurrency scaling.

Measures baseline vs ExpertScaler-hooked throughput/latency under:
  Experiment 1: varying input context lengths (Table 6 in paper.tex)
  Experiment 2: varying batch concurrency  (Table 7 in paper.tex)

Requires real Mixtral-8x7B model on 8xH100 GPUs.

Output: results/measurements/workload_results.json
Launch: python single_node/bench_workload.py [--num-gpus 8]
"""

import sys
import os
import time
import json
import gc
import argparse

import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base.profiler import ExpertProfiler

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "measurements")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"
NUM_EXPERTS = 8
TOP_K = 2
NUM_LAYERS = 32

LONG_PROMPTS = {
    "short_128": (
        "Explain distributed computing in detail including key challenges "
        "and solutions."
    ),
    "medium_512": " ".join(
        ["Write a comprehensive technical report on GPU cluster architecture "
         "covering hardware communication parallelism memory management and "
         "fault tolerance."] * 4
    ),
    "long_1k": " ".join(
        ["You are a senior systems architect writing a design document for a "
         "next-generation inference serving system optimized for "
         "Mixture-of-Experts models handling thousands of concurrent "
         "requests."] * 8
    ),
    "very_long_2k": " ".join(
        ["The field of large language model serving has evolved rapidly from "
         "continuous batching by Orca to PagedAttention in vLLM and "
         "speculative decoding and disaggregated serving architectures."] * 16
    ),
}


def load_model(num_gpus):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[workload] Loading {MODEL_ID} across {num_gpus} GPUs...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
    if num_gpus == 1:
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {i: "75GiB" for i in range(num_gpus)}

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    load_time = time.time() - t0
    print(f"[workload] Model loaded in {load_time:.1f}s")
    return model, tokenizer, load_time


def attach_expert_hooks(model, profiler_map, num_gpus):
    """Attach forward hooks to all MoE gating modules."""
    hooks = []
    routing_log = {
        "expert_counts": torch.zeros(NUM_EXPERTS),
        "total_calls": 0,
    }

    def _make_hook(layer_idx):
        def hook_fn(module, inp, output):
            router_logits = output[1] if isinstance(output, tuple) else output
            if hasattr(router_logits, "shape") and router_logits.dim() == 2:
                _, indices = torch.topk(router_logits, TOP_K, dim=-1)
                profiler_map[layer_idx].update(indices.cpu())
                for e in range(NUM_EXPERTS):
                    routing_log["expert_counts"][e] += (
                        (indices == e).sum().item())
                routing_log["total_calls"] += 1
        return hook_fn

    for name, module in model.named_modules():
        if "block_sparse_moe.gate" in name and hasattr(module, "weight"):
            parts = name.split(".")
            layer_idx = None
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    layer_idx = int(parts[i + 1])
                    break
            if layer_idx is not None and layer_idx < NUM_LAYERS:
                h = module.register_forward_hook(_make_hook(layer_idx))
                hooks.append(h)

    return hooks, routing_log


def run_workload_benchmark(num_gpus=8):
    model, tokenizer, load_time = load_model(num_gpus)

    profiler_map = {
        l: ExpertProfiler(NUM_EXPERTS, TOP_K, alpha=0.3)
        for l in range(NUM_LAYERS)
    }

    all_results = {
        "system_info": {
            "num_gpus": num_gpus,
            "gpu_name": (torch.cuda.get_device_name(0)
                         if torch.cuda.is_available() else "N/A"),
            "pytorch_version": torch.__version__,
        },
        "load_time_s": load_time,
        "long_context": [],
        "concurrency": [],
    }

    # ---- Experiment 1: Long-Context Inference (Table 6) ----
    print("\nExperiment 1: Long-Context Inference")
    for prompt_name, prompt_text in LONG_PROMPTS.items():
        print(f"  --- {prompt_name} ---")
        inputs = tokenizer(
            [prompt_text], return_tensors="pt",
            padding=True, truncation=True, max_length=4096)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        # Baseline
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gen = out.shape[1] - input_len
        bl_tps = gen / (t1 - t0)

        # ExpertScaler-hooked
        for p in profiler_map.values():
            p.reset()
        hooks, rlog = attach_expert_hooks(model, profiler_map, num_gpus)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ef_tps = gen / (t1 - t0)

        for h in hooks:
            h.remove()

        expert_counts = rlog["expert_counts"].numpy()
        total_routed = expert_counts.sum()
        freq = (expert_counts / total_routed
                if total_routed > 0 else expert_counts)
        cov = (float(np.std(freq) / np.mean(freq))
               if np.mean(freq) > 0 else 0.0)

        entry = {
            "prompt": prompt_name,
            "input_tokens": int(input_len),
            "generated_tokens": int(gen),
            "baseline_tps": round(float(bl_tps), 2),
            "baseline_ms_per_tok": round(1000.0 / bl_tps, 2) if bl_tps else 0,
            "ef_tps": round(float(ef_tps), 2),
            "ef_ms_per_tok": round(1000.0 / ef_tps, 2) if ef_tps else 0,
            "ef_overhead_pct": (
                round((1 - ef_tps / bl_tps) * 100, 2) if bl_tps else 0),
            "ef_gate_calls": rlog["total_calls"],
            "ef_load_balance_cov": round(cov, 4),
        }
        all_results["long_context"].append(entry)
        print(f"    input={input_len}, BL={bl_tps:.1f} tok/s, "
              f"EF={ef_tps:.1f} tok/s, CoV={cov:.4f}")
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Experiment 2: Concurrency Scaling (Table 7) ----
    print("\nExperiment 2: Concurrency Scaling")
    base_prompt = (
        "Explain quantum computing and its applications in cryptography.")
    for batch_size in [1, 4, 8, 16, 32]:
        print(f"  --- Batch size: {batch_size} ---")
        prompts = [base_prompt + f" Variation {i}."
                   for i in range(batch_size)]
        inputs = tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out1 = model.generate(
                **inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gen = out1.shape[1] - input_len
        total_gen = gen * batch_size
        bl_tps = total_gen / (t1 - t0)

        for p in profiler_map.values():
            p.reset()
        hooks, rlog = attach_expert_hooks(model, profiler_map, num_gpus)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=128, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ef_tps = total_gen / (t1 - t0)

        for h in hooks:
            h.remove()

        expert_counts = rlog["expert_counts"].numpy()
        total_routed = expert_counts.sum()
        freq = (expert_counts / total_routed
                if total_routed > 0 else expert_counts)
        cov = (float(np.std(freq) / np.mean(freq))
               if np.mean(freq) > 0 else 0.0)

        entry = {
            "batch_size": batch_size,
            "input_tokens": int(input_len),
            "total_generated": int(total_gen),
            "baseline_tps": round(float(bl_tps), 2),
            "ef_tps": round(float(ef_tps), 2),
            "ef_overhead_pct": (
                round((1 - ef_tps / bl_tps) * 100, 2) if bl_tps else 0),
            "ef_gate_calls": rlog["total_calls"],
            "ef_load_balance_cov": round(cov, 4),
        }
        all_results["concurrency"].append(entry)
        print(f"    BL: {bl_tps:.1f} tok/s | EF: {ef_tps:.1f} tok/s | "
              f"OH: {entry['ef_overhead_pct']:.1f}% | CoV: {cov:.4f}")
        gc.collect()
        torch.cuda.empty_cache()

    outfile = os.path.join(RESULTS_DIR, "workload_results.json")
    with open(outfile, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[workload] Results saved to {outfile}")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Workload benchmark (Tables 6 & 7)")
    p.add_argument("--num-gpus", type=int, default=8)
    args = p.parse_args()
    run_workload_benchmark(args.num_gpus)
