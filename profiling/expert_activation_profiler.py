"""
ExpertFlow - Expert Activation Profiler
========================================
Instruments MoE model router/gating layers to capture per-token, per-layer
expert routing decisions. Supports Mixtral and DeepSeek-V2-Lite architectures.

Outputs structured routing data for downstream analysis.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk, load_dataset


def load_sharegpt_prompts(data_path, num_prompts=2000, max_length=512):
    """Extract user prompts from ShareGPT conversations."""
    if os.path.exists(data_path):
        ds = load_from_disk(data_path)
    else:
        ds = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered", split="train")

    prompts = []
    for item in ds:
        convos = item.get("conversations", [])
        for turn in convos:
            if turn.get("from") == "human" and len(turn.get("value", "")) > 20:
                text = turn["value"][:max_length * 4]  # rough char limit
                prompts.append(text)
                if len(prompts) >= num_prompts:
                    return prompts
    return prompts


def load_synthetic_domain_prompts():
    """Generate domain-specific prompts for phase detection analysis."""
    coding_prompts = [
        "Write a Python function that implements binary search on a sorted array.",
        "Debug this C++ code that has a segmentation fault in the linked list implementation.",
        "Implement a REST API endpoint in FastAPI that handles file uploads with validation.",
        "Write a SQL query to find the top 10 customers by revenue with window functions.",
        "Create a React component that implements infinite scroll with virtualization.",
        "Write a Rust function for concurrent hash map with lock-free reads.",
        "Implement a B-tree in Java with insert, delete, and range query operations.",
        "Write a shell script that monitors system resources and sends alerts.",
        "Create a WebSocket server in Go that handles real-time chat messages.",
        "Implement a custom memory allocator in C with buddy allocation strategy.",
    ] * 20

    chat_prompts = [
        "What are some good restaurants in San Francisco for a date night?",
        "Can you explain the history of the Roman Empire in simple terms?",
        "What's the best way to train for a marathon as a beginner?",
        "Tell me about the differences between various types of coffee brewing methods.",
        "What are some tips for improving sleep quality?",
        "Explain the plot of Inception to someone who hasn't seen it.",
        "What are the pros and cons of electric vehicles?",
        "How do I start learning photography as a hobby?",
        "What's the difference between stoicism and epicureanism?",
        "Recommend some books similar to Dune.",
    ] * 20

    math_prompts = [
        "Prove that the square root of 2 is irrational.",
        "Solve the differential equation dy/dx = 3x^2 + 2x - 1.",
        "Find the eigenvalues and eigenvectors of the matrix [[2,1],[1,2]].",
        "Prove the Cauchy-Schwarz inequality using the inner product definition.",
        "Calculate the volume of a solid of revolution for y=sin(x) from 0 to pi.",
        "Prove that every bounded monotone sequence converges.",
        "Find the Fourier series expansion of f(x) = x^2 on [-pi, pi].",
        "Solve the system of linear equations using Gaussian elimination.",
        "Prove the fundamental theorem of calculus from first principles.",
        "Calculate the probability of getting exactly 3 heads in 10 coin flips.",
    ] * 20

    return {
        "coding": coding_prompts,
        "chat": chat_prompts,
        "math": math_prompts,
    }


class ExpertActivationProfiler:
    """Profiles expert routing decisions in MoE models."""

    def __init__(self, model, tokenizer, model_name="unknown"):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name

        self.routing_data = []
        self.hooks = []
        self.current_request_id = 0
        self.current_token_offset = 0

        self._identify_moe_layers()
        self._register_hooks()

    def _identify_moe_layers(self):
        """Find all MoE routing/gating layers in the model."""
        self.moe_layers = {}
        self.num_experts = None
        self.top_k = None

        for name, module in self.model.named_modules():
            cls_name = module.__class__.__name__
            if "SparseMoe" in cls_name or "MoEGate" in cls_name or "MoeBlock" in cls_name:
                self.moe_layers[name] = module
                if hasattr(module, "num_experts"):
                    self.num_experts = module.num_experts
                elif hasattr(module, "num_local_experts"):
                    self.num_experts = module.num_local_experts
                if hasattr(module, "top_k"):
                    self.top_k = module.top_k
                elif hasattr(module, "num_experts_per_tok"):
                    self.top_k = module.num_experts_per_tok

        if not self.moe_layers:
            # Try to find gate modules directly
            for name, module in self.model.named_modules():
                if "gate" in name.lower() and isinstance(module, torch.nn.Linear):
                    parent_name = ".".join(name.split(".")[:-1])
                    parent = dict(self.model.named_modules())[parent_name]
                    if hasattr(parent, "experts") or hasattr(parent, "num_experts"):
                        self.moe_layers[parent_name] = parent

        print(f"Found {len(self.moe_layers)} MoE layers")
        print(f"  num_experts={self.num_experts}, top_k={self.top_k}")
        for name in list(self.moe_layers.keys())[:3]:
            print(f"  Layer: {name}")
        if len(self.moe_layers) > 3:
            print(f"  ... and {len(self.moe_layers) - 3} more")

    def _register_hooks(self):
        """Register forward hooks to capture routing decisions."""
        for layer_idx, (name, module) in enumerate(self.moe_layers.items()):
            gate = None
            if hasattr(module, "gate"):
                gate = module.gate
            elif hasattr(module, "router"):
                gate = module.router

            if gate is not None:
                hook = gate.register_forward_hook(
                    self._make_gate_hook(layer_idx, name)
                )
                self.hooks.append(hook)
            else:
                hook = module.register_forward_hook(
                    self._make_moe_block_hook(layer_idx, name)
                )
                self.hooks.append(hook)

    def _make_gate_hook(self, layer_idx, layer_name):
        """Create a hook that captures gate output (router logits)."""
        def hook_fn(module, input, output):
            with torch.no_grad():
                if isinstance(output, tuple):
                    router_logits = output[0]
                else:
                    router_logits = output

                router_logits_2d = router_logits.view(-1, router_logits.shape[-1])
                probs = torch.softmax(router_logits_2d.float(), dim=-1)
                k = self.top_k or 2
                top_weights, top_indices = torch.topk(probs, k, dim=-1)

                self.routing_data.append({
                    "request_id": self.current_request_id,
                    "layer_idx": layer_idx,
                    "num_tokens": router_logits_2d.shape[0],
                    "top_indices": top_indices.cpu().numpy(),
                    "top_weights": top_weights.cpu().numpy(),
                    "all_probs": probs.cpu().numpy(),
                })
        return hook_fn

    def _make_moe_block_hook(self, layer_idx, layer_name):
        """Fallback hook for the entire MoE block."""
        def hook_fn(module, input, output):
            with torch.no_grad():
                if isinstance(output, tuple) and len(output) >= 2:
                    router_logits = output[1]
                    if router_logits is not None:
                        router_logits_2d = router_logits.view(-1, router_logits.shape[-1])
                        probs = torch.softmax(router_logits_2d.float(), dim=-1)
                        k = self.top_k or 2
                        top_weights, top_indices = torch.topk(probs, k, dim=-1)

                        self.routing_data.append({
                            "request_id": self.current_request_id,
                            "layer_idx": layer_idx,
                            "num_tokens": router_logits_2d.shape[0],
                            "top_indices": top_indices.cpu().numpy(),
                            "top_weights": top_weights.cpu().numpy(),
                            "all_probs": probs.cpu().numpy(),
                        })
        return hook_fn

    def profile_prompts(self, prompts, batch_size=1, max_new_tokens=128,
                        max_input_length=512, domain_labels=None):
        """Run inference on prompts and collect routing data."""
        self.model.eval()
        results = []

        total = len(prompts)
        start_time = time.time()

        for i in range(0, total, batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_domains = None
            if domain_labels:
                batch_domains = domain_labels[i:i + batch_size]

            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            ).to(self.model.device)

            self.current_request_id = i
            self.routing_data = []

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                )

            request_result = {
                "request_id": i,
                "prompt_length": inputs["input_ids"].shape[1],
                "output_length": outputs.shape[1] - inputs["input_ids"].shape[1],
                "routing_data": [],
                "domain": batch_domains[0] if batch_domains else None,
            }

            for rd in self.routing_data:
                request_result["routing_data"].append({
                    "layer_idx": rd["layer_idx"],
                    "num_tokens": rd["num_tokens"],
                    "top_indices": rd["top_indices"].tolist(),
                    "top_weights": rd["top_weights"].tolist(),
                })

            results.append(request_result)

            if (i // batch_size) % 50 == 0:
                elapsed = time.time() - start_time
                rate = (i + batch_size) / elapsed if elapsed > 0 else 0
                print(f"  [{i+batch_size}/{total}] {rate:.1f} prompts/sec, "
                      f"elapsed {elapsed:.0f}s")

            torch.cuda.empty_cache()

        return results

    def cleanup(self):
        """Remove hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def run_profiling(args):
    """Main profiling pipeline."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"ExpertFlow - Expert Activation Profiler")
    print(f"{'='*60}")
    print(f"Model: {args.model_path}")
    print(f"Num prompts: {args.num_prompts}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    print("\n[1/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[2/4] Loading model across GPUs...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"  Model loaded: {model.__class__.__name__}")
    print(f"  Device map: {len(set(str(v) for v in model.hf_device_map.values()))} GPUs used")

    print("[3/4] Loading prompts...")
    sharegpt_prompts = load_sharegpt_prompts(
        args.data_path, num_prompts=args.num_prompts, max_length=args.max_input_length
    )
    print(f"  Loaded {len(sharegpt_prompts)} ShareGPT prompts")

    domain_prompts = load_synthetic_domain_prompts()
    print(f"  Generated domain prompts: {', '.join(f'{k}={len(v)}' for k,v in domain_prompts.items())}")

    print("[4/4] Running profiling...")

    profiler = ExpertActivationProfiler(model, tokenizer, model_name=args.model_name)

    # --- ShareGPT profiling ---
    print(f"\n--- ShareGPT Profiling ({len(sharegpt_prompts)} prompts) ---")
    sharegpt_results = profiler.profile_prompts(
        sharegpt_prompts,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_input_length=args.max_input_length,
    )
    save_path = output_dir / f"{args.model_name}_sharegpt_routing.json"
    with open(save_path, "w") as f:
        json.dump({
            "model": args.model_name,
            "dataset": "sharegpt",
            "num_experts": profiler.num_experts,
            "top_k": profiler.top_k,
            "num_layers": len(profiler.moe_layers),
            "results": sharegpt_results,
        }, f)
    print(f"  Saved to {save_path}")

    # --- Domain-specific profiling ---
    for domain, dprompts in domain_prompts.items():
        subset = dprompts[:args.num_domain_prompts]
        print(f"\n--- {domain.capitalize()} Domain ({len(subset)} prompts) ---")
        domain_results = profiler.profile_prompts(
            subset,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_input_length=args.max_input_length,
            domain_labels=[domain] * len(subset),
        )
        save_path = output_dir / f"{args.model_name}_{domain}_routing.json"
        with open(save_path, "w") as f:
            json.dump({
                "model": args.model_name,
                "dataset": domain,
                "num_experts": profiler.num_experts,
                "top_k": profiler.top_k,
                "num_layers": len(profiler.moe_layers),
                "results": domain_results,
            }, f)
        print(f"  Saved to {save_path}")

    profiler.cleanup()

    print(f"\n{'='*60}")
    print("Profiling complete!")
    print(f"Results saved to {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ExpertFlow Expert Activation Profiler")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="mixtral-8x7b")
    parser.add_argument("--data-path", type=str,
                        default="/home/jovyan/papers/expertflow/data/sharegpt")
    parser.add_argument("--output-dir", type=str,
                        default="/home/jovyan/papers/expertflow/results/profiling")
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--num-domain-prompts", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    run_profiling(args)
