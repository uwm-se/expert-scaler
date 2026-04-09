#!/usr/bin/env python3
"""Real hardware throughput/latency benchmark: Batch x MaxTok sweep.

Measures baseline and ExpertScaler-hooked performance across a grid of
(batch_size, max_new_tokens) configurations on real Mixtral-8x7B.

Produces Table 8 (tab:real_hw) in paper.tex:
  Batch | MaxTok | BL tok/s | EF tok/s | OH% | CoV

Output: results/measurements/real_hw_eval.json
Launch: python single_node/bench_real_hw.py [--num-gpus 8]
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

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "results", "measurements")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"
NUM_EXPERTS = 8
TOP_K = 2
NUM_LAYERS = 32

CONFIGS = [
    {"batch": 4, "max_tok": 64},
    {"batch": 8, "max_tok": 128},
    {"batch": 16, "max_tok": 128},
    {"batch": 8, "max_tok": 256},
    {"batch": 4, "max_tok": 512},
]

BASE_PROMPTS = [
    "Explain the architecture of GPU clusters used for large language model "
    "inference, covering interconnect topologies and parallelism strategies.",
    "Describe the key differences between dense transformers and "
    "Mixture-of-Experts models in terms of compute and communication costs.",
    "How does the KV cache work in autoregressive transformer decoding, "
    "and what are the memory management challenges at scale?",
    "What are the main techniques for reducing all-to-all communication "
    "overhead in expert-parallel MoE serving systems?",
    "Explain how dynamic expert replication can improve inference latency "
    "in skewed workload scenarios for MoE models.",
    "Compare NVLink and GPUDirect RDMA for inter-GPU communication "
    "in modern multi-GPU server configurations.",
    "Describe the trade-offs between tensor parallelism and expert "
    "parallelism when serving large MoE models.",
    "What are the benefits of EWMA-based profiling for tracking expert "
    "activation patterns in production serving systems?",
    "How do contention-aware dispatch strategies balance load across "
    "GPU workers with replicated experts?",
    "Discuss the memory trade-off between expert weight replication and "
    "KV cache allocation in GPU HBM.",
    "What is the role of co-activation analysis in optimizing expert "
    "placement across multiple GPUs?",
    "Explain how the Gini coefficient is used to quantify expert "
    "activation skew in MoE routing decisions.",
    "Describe the concept of expert parallelism and how all-to-all "
    "communication enables it on multi-GPU nodes.",
    "What latency improvements can be achieved by converting remote "
    "expert dispatches to local memory accesses?",
    "How do production MoE serving systems like vLLM and SGLang "
    "handle expert placement and routing today?",
    "Explain the significance of Jensen-Shannon Divergence for "
    "detecting workload phase shifts in MoE profiling.",
]


def load_model(num_gpus):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[real_hw] Loading {MODEL_ID} across {num_gpus} GPUs...")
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
    print(f"[real_hw] Model loaded in {load_time:.1f}s")
    return model, tokenizer, load_time


def attach_expert_hooks(model, profiler_map):
    hooks = []
    routing_log = {
        "expert_counts": torch.zeros(NUM_EXPERTS),
        "total_calls": 0,
    }

    def _make_hook(layer_idx):
        def hook_fn(module, inp, output):
            router_logits = (output[1] if isinstance(output, tuple)
                             else output)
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


def run_real_hw_benchmark(num_gpus=8):
    model, tokenizer, load_time = load_model(num_gpus)

    all_results = {
        "system_info": {
            "num_gpus": num_gpus,
            "gpu_name": (torch.cuda.get_device_name(0)
                         if torch.cuda.is_available() else "N/A"),
            "pytorch_version": torch.__version__,
        },
        "load_time_s": load_time,
        "configurations": [],
    }

    for cfg in CONFIGS:
        batch = cfg["batch"]
        max_tok = cfg["max_tok"]
        print(f"\n--- Batch={batch}, MaxTok={max_tok} ---")

        prompts = [BASE_PROMPTS[i % len(BASE_PROMPTS)]
                   for i in range(batch)]
        inputs = tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Warmup
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=min(max_tok, 16),
                           do_sample=False)

        # Baseline
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_bl = model.generate(
                **inputs, max_new_tokens=max_tok, do_sample=False)
        torch.cuda.synchronize()
        bl_time = time.perf_counter() - t0
        gen = out_bl.shape[1] - inputs["input_ids"].shape[1]
        total_gen = gen * batch
        bl_tps = total_gen / bl_time

        # ExpertScaler-hooked
        profiler_map = {
            l: ExpertProfiler(NUM_EXPERTS, TOP_K, alpha=0.3)
            for l in range(NUM_LAYERS)
        }
        hooks, rlog = attach_expert_hooks(model, profiler_map)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        torch.cuda.synchronize()
        ef_time = time.perf_counter() - t0
        ef_tps = total_gen / ef_time

        for h in hooks:
            h.remove()

        expert_counts = rlog["expert_counts"].numpy()
        total_routed = expert_counts.sum()
        freq = (expert_counts / total_routed
                if total_routed > 0 else expert_counts)
        cov = (float(np.std(freq) / np.mean(freq))
               if np.mean(freq) > 0 else 0.0)
        overhead = (1 - ef_tps / bl_tps) * 100 if bl_tps > 0 else 0.0

        entry = {
            "batch_size": batch,
            "max_new_tokens": max_tok,
            "baseline_tps": round(float(bl_tps), 2),
            "ef_tps": round(float(ef_tps), 2),
            "ef_overhead_pct": round(overhead, 2),
            "ef_load_balance_cov": round(cov, 4),
            "generated_per_sequence": int(gen),
        }
        all_results["configurations"].append(entry)
        print(f"  BL: {bl_tps:.1f} tok/s | EF: {ef_tps:.1f} tok/s | "
              f"OH: {overhead:.1f}% | CoV: {cov:.4f}")
        gc.collect()
        torch.cuda.empty_cache()

    outfile = os.path.join(RESULTS_DIR, "real_hw_eval.json")
    with open(outfile, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[real_hw] Results saved to {outfile}")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Real HW benchmark (Table 8)")
    p.add_argument("--num-gpus", type=int, default=8)
    args = p.parse_args()
    run_real_hw_benchmark(args.num_gpus)
