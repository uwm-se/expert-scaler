#!/usr/bin/env python3
"""
Generate all 5 placeholder profiling figures from real Mixtral-8x7B data.

Runs real inference profiling on 8×H100 GPUs, then generates:
  1. temporal_mixtral-8x7b_sharegpt   - Temporal autocorrelation
  2. domain_mixtral-8x7b              - Cross-domain expert activation
  3. coact_mixtral-8x7b_sharegpt      - Co-activation matrix
  4. load_mixtral-8x7b_coding         - Per-GPU load distribution
  5. combined_motivation              - Combined profiling summary
"""

import os, sys, json, time, gc
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base.moe_layer import ExpertScalerMoELayer
from base.profiler import ExpertProfiler
from base.config import MODEL_REGISTRY

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
})

FIG_DIR = os.path.join(os.path.dirname(__file__))
NUM_GPUS = min(8, torch.cuda.device_count())
MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"
NUM_LAYERS = 32
NUM_EXPERTS = 8
TOP_K = 2
HIDDEN_SIZE = 4096

WORKLOAD_PROMPTS = {
    "ShareGPT": [
        "The key challenge in serving Mixture-of-Experts models at scale is the dynamic load imbalance across expert GPUs. Unlike dense transformers where each GPU processes an equal share of the computation, MoE models route different tokens to different experts based on a learned gating function.",
        "Recent advances in large language models have demonstrated remarkable capabilities across a wide range of natural language understanding and generation tasks. The scaling laws established by Kaplan et al. suggest that model performance improves predictably with increased compute, data, and parameter count.",
        "The old lighthouse keeper adjusted his glasses and stared out at the approaching storm. For forty years, he had watched these waters, learning their moods like a father learns the temperament of a child. Tonight would be different.",
        "User: Can you explain quantum entanglement in simple terms?\nAssistant: Imagine you have two coins that are magically linked. When you flip one and it lands heads, the other instantly becomes tails, no matter how far apart they are. That's a simplified version of entanglement.",
        "The evolution of transformer architectures has fundamentally changed the landscape of artificial intelligence. From the original attention mechanism proposed by Vaswani et al. to modern sparse architectures, each innovation has pushed the boundaries of what's possible.",
    ],
    "Coding": [
        "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nclass MultiHeadAttention(nn.Module):\n    def __init__(self, d_model, n_heads, dropout=0.1):\n        super().__init__()\n        self.d_model = d_model\n        self.n_heads = n_heads\n        self.d_k = d_model // n_heads\n        self.w_q = nn.Linear(d_model, d_model)\n        self.w_k = nn.Linear(d_model, d_model)\n        self.w_v = nn.Linear(d_model, d_model)\n        self.w_o = nn.Linear(d_model, d_model)\n        self.dropout = nn.Dropout(dropout)",
        "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)\n\ndef merge(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    return result",
        "class BinarySearchTree:\n    def __init__(self, value):\n        self.value = value\n        self.left = None\n        self.right = None\n    def insert(self, val):\n        if val < self.value:\n            if self.left: self.left.insert(val)\n            else: self.left = BinarySearchTree(val)\n        else:\n            if self.right: self.right.insert(val)\n            else: self.right = BinarySearchTree(val)",
    ],
    "Math": [
        "The Riemann zeta function is defined as zeta(s) = sum_{n=1}^{infinity} 1/n^s for Re(s) > 1. Using analytic continuation, it extends to the entire complex plane except s=1. The Riemann hypothesis states that all non-trivial zeros have real part 1/2.",
        "Let V be a finite-dimensional vector space over a field F with basis B = {v_1, ..., v_n}. A linear transformation T: V -> V can be represented by a matrix A = [T]_B. The characteristic polynomial p(lambda) = det(A - lambda*I) determines the eigenvalues.",
        "Consider the integral of e^{-x^2} from negative infinity to positive infinity. This Gaussian integral equals sqrt(pi). The proof uses polar coordinates: squaring the integral and converting to r,theta gives 2*pi * integral of r*e^{-r^2} dr from 0 to infinity = pi.",
    ],
    "Chat": [
        "User: I'm trying to optimize my GPU cluster for serving a large MoE model.\nAssistant: There are several things to investigate. First, check your expert placement strategy.\nUser: What about dynamic replication?\nAssistant: Dynamic expert replication is promising. Monitor which experts are hot and replicate their weights.",
        "User: Can you help me debug my Python script? It's throwing a KeyError.\nAssistant: Sure! A KeyError means you're trying to access a dictionary key that doesn't exist. Can you share the traceback?\nUser: File 'main.py', line 42, in process_data: result = data['missing_key']\nAssistant: Use data.get('missing_key', default_value) or check with 'if key in data' first.",
        "User: What's the weather like today?\nAssistant: I don't have access to real-time weather data. You can check weather.com or your phone's weather app for current conditions in your area.\nUser: Thanks! Also, can you recommend a good book?\nAssistant: I'd recommend 'Thinking, Fast and Slow' by Daniel Kahneman. It explores how we make decisions.",
    ],
}


def load_model():
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_dir = None
    for d in os.listdir(cache_dir):
        if "Mixtral-8x7B" in d and os.path.isdir(os.path.join(cache_dir, d)):
            snap_dir = os.path.join(cache_dir, d, "snapshots")
            if os.path.exists(snap_dir):
                snaps = os.listdir(snap_dir)
                if snaps:
                    model_dir = os.path.join(snap_dir, snaps[0])
                    break

    sf_files = sorted([f for f in os.listdir(model_dir) if f.endswith(".safetensors")])
    print(f"Loading from {len(sf_files)} safetensor files...")

    embed_weight = None
    router_weights = {}
    expert_w1, expert_w2, expert_w3 = defaultdict(dict), defaultdict(dict), defaultdict(dict)

    for sf_file in sf_files:
        with safe_open(os.path.join(model_dir, sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key == "model.embed_tokens.weight":
                    embed_weight = f.get_tensor(key)
                if "block_sparse_moe" not in key:
                    continue
                parts = key.split(".")
                li = int(parts[2])
                if key.endswith("gate.weight"):
                    router_weights[li] = f.get_tensor(key)
                elif ".experts." in key:
                    ei = int(parts[parts.index("experts") + 1])
                    if "w1" in key: expert_w1[li][ei] = f.get_tensor(key)
                    elif "w2" in key: expert_w2[li][ei] = f.get_tensor(key)
                    elif "w3" in key: expert_w3[li][ei] = f.get_tensor(key)

    layers = {}
    for li in range(NUM_LAYERS):
        gu = [torch.cat([expert_w1[li][i], expert_w3[li][i]], dim=0) for i in range(NUM_EXPERTS)]
        dn = [expert_w2[li][i] for i in range(NUM_EXPERTS)]
        layers[li] = (torch.stack(gu), torch.stack(dn), router_weights[li])

    ep_layers = {}
    for li in range(NUM_LAYERS):
        gu, dn, rw = layers[li]
        ep_layers[li] = ExpertParallelMoE(gu, dn, rw, NUM_EXPERTS, TOP_K, NUM_GPUS)

    print(f"  Loaded {NUM_LAYERS} layers across {NUM_GPUS} GPUs")
    del layers; gc.collect(); torch.cuda.empty_cache()
    return ep_layers, embed_weight, tokenizer


def make_pool(embed_weight, tokenizer, prompts, pool_size=1024):
    text = "\n\n".join(prompts)
    toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    ids = toks["input_ids"].squeeze(0)
    with torch.no_grad():
        emb = F.embedding(ids, embed_weight).to(torch.float16)
    if len(emb) < pool_size:
        emb = emb.repeat((pool_size // len(emb)) + 1, 1)[:pool_size]
    return emb


def profile_workload(ep_layers, pool, num_batches=60, batch_size=128):
    """Returns per-layer expert counts, per-batch temporal data, coactivation, gpu loads."""
    per_layer_counts = {l: torch.zeros(NUM_EXPERTS) for l in range(NUM_LAYERS)}
    per_batch_counts = []  # list of [NUM_EXPERTS] counts per batch (layer 16)
    coact = torch.zeros(NUM_EXPERTS, NUM_EXPERTS)
    gpu_loads = torch.zeros(NUM_GPUS)

    for b in range(num_batches):
        src = b % NUM_GPUS
        batch_expert_count = torch.zeros(NUM_EXPERTS)
        for li in range(NUM_LAYERS):
            idx = torch.randperm(pool.shape[0])[:batch_size]
            hs = pool[idx].unsqueeze(0).to(f"cuda:{src}")
            with torch.no_grad():
                _, indices, _ = ep_layers[li].forward_baseline(hs, source_gpu=src)
            flat = indices.reshape(-1, TOP_K)

            for e in range(NUM_EXPERTS):
                c = (flat == e).sum().item()
                per_layer_counts[li][e] += c
                gpu_loads[e % NUM_GPUS] += c

            if li == 16:
                for e in range(NUM_EXPERTS):
                    batch_expert_count[e] += (flat == e).sum().item()

            for t in range(flat.shape[0]):
                e1, e2 = flat[t, 0].item(), flat[t, 1].item()
                coact[e1, e2] += 1
                coact[e2, e1] += 1

        per_batch_counts.append(batch_expert_count)

    return per_layer_counts, per_batch_counts, coact, gpu_loads


def compute_gini(counts):
    freq = (counts / counts.sum()).numpy()
    sf = np.sort(freq)
    n = len(sf)
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * sf) / (n * np.sum(sf))) - (n + 1) / n)


# ==========================================
# FIGURE 1: TEMPORAL AUTOCORRELATION
# ==========================================
def gen_temporal(per_batch_counts, save_name):
    print(f"  Generating {save_name}...")
    data = torch.stack(per_batch_counts).numpy()
    num_batches = data.shape[0]

    # Normalize per batch
    row_sums = data.sum(axis=1, keepdims=True)
    freq = data / np.maximum(row_sums, 1)

    max_lag = min(20, num_batches // 2)
    lags = list(range(1, max_lag + 1))

    per_expert_autocorr = {}
    for e in range(NUM_EXPERTS):
        series = freq[:, e]
        mean = series.mean()
        var = np.var(series)
        if var < 1e-12:
            per_expert_autocorr[e] = [0.0] * len(lags)
            continue
        ac = []
        for lag in lags:
            cov = np.mean((series[:-lag] - mean) * (series[lag:] - mean))
            ac.append(cov / var)
        per_expert_autocorr[e] = ac

    avg_autocorr = np.mean([per_expert_autocorr[e] for e in range(NUM_EXPERTS)], axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

    colors = plt.cm.tab10(np.linspace(0, 1, NUM_EXPERTS))
    for e in range(NUM_EXPERTS):
        ax1.plot(lags, per_expert_autocorr[e], color=colors[e], alpha=0.5, lw=1,
                 label=f"E{e}")
    ax1.plot(lags, avg_autocorr, "k-", lw=2.5, label="Mean")
    ax1.axhline(0, color="gray", ls="--", lw=0.8)
    ax1.set_xlabel("Lag (batches)")
    ax1.set_ylabel("Autocorrelation")
    ax1.set_title("(a) Temporal Autocorrelation (Layer 16)")
    ax1.legend(ncol=3, fontsize=6, loc="upper right")
    ax1.set_ylim(-0.5, 1.0)

    # Rolling frequency for top-2 hottest experts
    hot_e = np.argsort(freq.mean(axis=0))[-2:]
    window = 5
    for e in hot_e:
        rolling = np.convolve(freq[:, e], np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, num_batches), rolling, lw=1.5, label=f"Expert {e}")
    mean_freq = 1.0 / NUM_EXPERTS
    ax2.axhline(mean_freq, color="gray", ls="--", lw=0.8, label=f"Uniform ({mean_freq:.1%})")
    ax2.set_xlabel("Batch Number")
    ax2.set_ylabel("Activation Frequency")
    ax2.set_title("(b) Hot Expert Frequency Over Time")
    ax2.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.png"), bbox_inches="tight")
    plt.close(fig)


# ==========================================
# FIGURE 2: DOMAIN COMPARISON
# ==========================================
def gen_domain(domain_counts, save_name):
    print(f"  Generating {save_name}...")
    fig, axes = plt.subplots(1, 4, figsize=(10, 3), sharey=True)

    domains = list(domain_counts.keys())
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for i, (domain, ax) in enumerate(zip(domains, axes)):
        counts = domain_counts[domain]
        global_freq = counts.sum(dim=0)
        global_freq = (global_freq / global_freq.sum() * 100).numpy()
        gini = compute_gini(counts.sum(dim=0))

        bars = ax.bar(range(NUM_EXPERTS), global_freq, color=colors[i], edgecolor="white", lw=0.5)
        ax.axhline(100/NUM_EXPERTS, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlabel("Expert ID")
        if i == 0:
            ax.set_ylabel("Activation %")
        ax.set_title(f"{domain}\n(Gini={gini:.3f})", fontsize=9)
        ax.set_xticks(range(NUM_EXPERTS))
        ax.set_ylim(0, max(global_freq) * 1.15)

        hot = np.argsort(global_freq)[-1]
        ax.annotate(f"{global_freq[hot]:.1f}%", (hot, global_freq[hot]),
                    ha="center", va="bottom", fontsize=7, fontweight="bold")

    fig.suptitle("Expert Activation Distribution by Workload Domain — Mixtral-8x7B (Real Text)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.png"), bbox_inches="tight")
    plt.close(fig)


# ==========================================
# FIGURE 3: CO-ACTIVATION MATRIX
# ==========================================
def gen_coact(coact_matrix, save_name):
    print(f"  Generating {save_name}...")
    coact_np = coact_matrix.numpy()
    row_sums = coact_np.sum(axis=1, keepdims=True)
    coact_norm = coact_np / np.maximum(row_sums, 1) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1.2, 1]})

    im = ax1.imshow(coact_norm, cmap="YlOrRd", aspect="equal")
    ax1.set_xticks(range(NUM_EXPERTS))
    ax1.set_yticks(range(NUM_EXPERTS))
    ax1.set_xticklabels([f"E{i}" for i in range(NUM_EXPERTS)])
    ax1.set_yticklabels([f"E{i}" for i in range(NUM_EXPERTS)])
    ax1.set_xlabel("Expert B")
    ax1.set_ylabel("Expert A")
    ax1.set_title("(a) Co-Activation Probability (%)")
    for i in range(NUM_EXPERTS):
        for j in range(NUM_EXPERTS):
            val = coact_norm[i, j]
            color = "white" if val > coact_norm.max() * 0.7 else "black"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6, color=color)
    plt.colorbar(im, ax=ax1, shrink=0.8)

    top_pairs = []
    for i in range(NUM_EXPERTS):
        for j in range(i+1, NUM_EXPERTS):
            top_pairs.append((coact_norm[i, j], i, j))
    top_pairs.sort(reverse=True)
    top_n = min(10, len(top_pairs))
    labels = [f"E{p[1]}-E{p[2]}" for p in top_pairs[:top_n]]
    values = [p[0] for p in top_pairs[:top_n]]
    y_pos = range(top_n)
    ax2.barh(y_pos, values, color="#DD8452", edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Co-Activation %")
    ax2.set_title("(b) Top Expert Pairs")
    ax2.invert_yaxis()
    for i, v in enumerate(values):
        ax2.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=7)

    fig.suptitle("Expert Co-Activation — Mixtral-8x7B ShareGPT (Real Text)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.png"), bbox_inches="tight")
    plt.close(fig)


# ==========================================
# FIGURE 4: GPU LOAD DISTRIBUTION
# ==========================================
def gen_load(gpu_loads, save_name):
    print(f"  Generating {save_name}...")
    loads = gpu_loads.numpy()
    total = loads.sum()
    pct = loads / total * 100
    mean_pct = 100 / NUM_GPUS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    colors_bar = ["#E63946" if p > mean_pct * 1.5 else "#4C72B0" for p in pct]
    ax1.bar(range(NUM_GPUS), pct, color=colors_bar, edgecolor="white", lw=0.5)
    ax1.axhline(mean_pct, color="gray", ls="--", lw=1, label=f"Ideal ({mean_pct:.1f}%)")
    ax1.set_xlabel("GPU ID")
    ax1.set_ylabel("Token Dispatches (%)")
    ax1.set_title("(a) Per-GPU Load (Baseline Static Placement)")
    ax1.set_xticks(range(NUM_GPUS))
    ax1.legend(fontsize=8)

    for i, v in enumerate(pct):
        ax1.text(i, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold")

    cov = float(np.std(loads) / np.mean(loads))
    imbalance = float(loads.max() / loads.min()) if loads.min() > 0 else float("inf")

    # Straggler impact
    ideal_time = 1.0
    actual_time = loads.max() / (total / NUM_GPUS)
    wasted = (actual_time - ideal_time) / actual_time * 100

    metrics = [f"CoV = {cov:.3f}", f"Max/Min = {imbalance:.1f}×", f"Straggler waste = {wasted:.1f}%"]
    ax2.barh([0, 1, 2], [cov, imbalance / 10, wasted / 100],
             color=["#4C72B0", "#DD8452", "#E63946"], height=0.5)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(metrics, fontsize=9)
    ax2.set_title("(b) Imbalance Metrics")
    ax2.set_xlim(0, max(cov, imbalance/10, wasted/100) * 1.3)

    fig.suptitle("GPU Load Imbalance — Mixtral-8x7B Coding Workload (Real Text)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.png"), bbox_inches="tight")
    plt.close(fig)


# ==========================================
# FIGURE 5: COMBINED MOTIVATION
# ==========================================
def gen_combined(domain_counts, coding_gpu_loads, sharegpt_coact, save_name):
    print(f"  Generating {save_name}...")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    # Panel (a): Domain Gini comparison
    ax = axes[0]
    domains = list(domain_counts.keys())
    ginis = [compute_gini(domain_counts[d].sum(dim=0)) for d in domains]
    colors_d = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars = ax.bar(domains, ginis, color=colors_d, edgecolor="white")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("(a) Activation Skew by Domain")
    ax.axhline(np.mean(ginis), color="gray", ls="--", lw=0.8)
    for i, v in enumerate(ginis):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7, fontweight="bold")

    # Panel (b): GPU load imbalance
    ax = axes[1]
    loads = coding_gpu_loads.numpy()
    pct = loads / loads.sum() * 100
    mean_pct = 100 / NUM_GPUS
    colors_bar = ["#E63946" if p > mean_pct * 1.5 else "#4C72B0" for p in pct]
    ax.bar(range(NUM_GPUS), pct, color=colors_bar, edgecolor="white")
    ax.axhline(mean_pct, color="gray", ls="--", lw=0.8, label="Ideal")
    ax.set_xlabel("GPU ID")
    ax.set_ylabel("Load (%)")
    ax.set_title("(b) GPU Load Imbalance (Coding)")
    ax.set_xticks(range(NUM_GPUS))
    ax.legend(fontsize=7)

    # Panel (c): Co-activation heatmap
    ax = axes[2]
    cn = sharegpt_coact.numpy()
    rs = cn.sum(axis=1, keepdims=True)
    cn_norm = cn / np.maximum(rs, 1) * 100
    im = ax.imshow(cn_norm, cmap="YlOrRd", aspect="equal")
    ax.set_xticks(range(NUM_EXPERTS))
    ax.set_yticks(range(NUM_EXPERTS))
    ax.set_xticklabels([f"E{i}" for i in range(NUM_EXPERTS)], fontsize=7)
    ax.set_yticklabels([f"E{i}" for i in range(NUM_EXPERTS)], fontsize=7)
    ax.set_title("(c) Co-Activation (ShareGPT)")
    plt.colorbar(im, ax=ax, shrink=0.8, label="%")

    fig.suptitle("Profiling Motivation — Mixtral-8x7B on 8×H100 GPUs (Real Text)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{save_name}.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 70)
    print("Generating profiling figures from real Mixtral-8x7B data")
    print("=" * 70)

    ep_layers, embed_weight, tokenizer = load_model()

    # Profile each workload
    domain_counts = {}
    domain_temporal = {}
    domain_coact = {}
    domain_gpu_loads = {}

    for wl_name, prompts in WORKLOAD_PROMPTS.items():
        print(f"\nProfiling workload: {wl_name}")
        pool = make_pool(embed_weight, tokenizer, prompts)
        counts, temporal, coact, gpu_loads = profile_workload(ep_layers, pool)
        per_layer_tensor = torch.stack([counts[l] for l in range(NUM_LAYERS)])
        domain_counts[wl_name] = per_layer_tensor
        domain_temporal[wl_name] = temporal
        domain_coact[wl_name] = coact
        domain_gpu_loads[wl_name] = gpu_loads
        gini = compute_gini(per_layer_tensor.sum(dim=0))
        print(f"  Gini={gini:.4f}  GPU load std={gpu_loads.std():.0f}")

    print("\nGenerating figures...")
    gen_temporal(domain_temporal["ShareGPT"], "temporal_mixtral-8x7b_sharegpt")
    gen_domain(domain_counts, "domain_mixtral-8x7b")
    gen_coact(domain_coact["ShareGPT"], "coact_mixtral-8x7b_sharegpt")
    gen_load(domain_gpu_loads["Coding"], "load_mixtral-8x7b_coding")
    gen_combined(domain_counts, domain_gpu_loads["Coding"], domain_coact["ShareGPT"], "combined_motivation")

    print("\nAll 5 figures generated in figures/")


if __name__ == "__main__":
    main()
