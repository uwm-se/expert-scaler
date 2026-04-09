#!/usr/bin/env python3
"""
Master figure generation script for ExpertScaler paper.

Generates ALL data-driven figures from results/measurements/ JSON files.
Also generates conceptual diagram figures.

Figures produced:
  Section 3 (Profiling Study) — requires GPU profiling run:
    - heatmap_mixtral-8x7b_sharegpt   (from real_text_comparison.json)
    - gini_mixtral-8x7b_sharegpt      (from real_text_comparison.json)
    - domain_mixtral-8x7b             (requires generate_profiling_figures.py on GPUs)
    - temporal_mixtral-8x7b_sharegpt  (requires generate_profiling_figures.py on GPUs)
    - coact_mixtral-8x7b_sharegpt     (requires generate_profiling_figures.py on GPUs)
    - load_mixtral-8x7b_coding        (from real_hardware_eval.json)
    - combined_motivation             (requires generate_profiling_figures.py on GPUs)

  Section 5 (Evaluation) — from benchmark JSON files:
    - mixtral_replication_results     (from real_text_comparison.json)
    - deepseek_replication_scaling    (from deepseek_v2lite_benchmark.json)
    - interconnect_comparison         (from multinode_*.json)
    - expert_scaling_comparison       (from multinode_*.json)
    - gptoss_replication_scaling      (from multinode_gptoss*.json)
    - p2p_bandwidth                   (from p2p_latency*.json)

  Section 5 (Evaluation Tables) — renders LaTeX-compatible table data:
    - eval_ablation                   (from real_hardware_eval.json)
    - eval_ewma_sensitivity           (from real_hardware_eval.json)
    - eval_workload_comparison        (from real_hardware_eval.json)

  Conceptual diagrams:
    - moe_overview, expert_overwhelm  (pure matplotlib, no data)

Usage:
    python figures/generate_all_figures.py           # all data figures
    python figures/generate_all_figures.py --diagrams # also generate conceptual diagrams
"""
import json
import os
import sys
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "..", "results", "measurements")
FIG_DIR = SCRIPT_DIR

os.makedirs(FIG_DIR, exist_ok=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    raise SystemExit("matplotlib required: pip install matplotlib")

plt.rcParams.update({
    "figure.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "font.family": "serif",
    "figure.figsize": (6.5, 3.5),
})

BL_COLOR = "#4C72B0"
ES_COLOR = "#DD8452"
GREEN = "#55A868"
RED = "#C44E52"
PURPLE = "#9C27B0"


def load(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        print(f"  WARNING: {filename} not found, skipping dependent figures")
        return None
    with open(path) as f:
        return json.load(f)


def savefig(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  {name} done")


# ==============================================================
# SECTION 3: Heatmap + Gini from real_text_comparison.json
# ==============================================================
def fig_heatmap(rtc):
    freq = rtc["real_text"]["profiling"]["freq_data"]
    layers = sorted(freq.keys(), key=int)
    heatmap = np.array([freq[l] for l in layers])

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", vmin=5, vmax=25)
    ax.set_xlabel("Expert ID")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(heatmap.shape[1]))
    ax.set_yticks(range(0, len(layers), 4))
    ax.set_yticklabels([layers[i] for i in range(0, len(layers), 4)])
    fig.colorbar(im, ax=ax, label="Activation %")
    ax.set_title("Expert Activation Frequency — Mixtral-8x7B (Real Text)")
    fig.tight_layout()
    savefig(fig, "heatmap_mixtral-8x7b_sharegpt")


def fig_gini(rtc):
    gini = rtc["real_text"]["profiling"]["gini"]
    layers_g = sorted(gini.keys(), key=int)
    vals = [gini[l] for l in layers_g]
    mean_g = np.mean(vals)

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(range(len(vals)), vals, color=BL_COLOR, alpha=0.85)
    ax.axhline(mean_g, color="red", ls="--", lw=1.2, label=f"Mean = {mean_g:.3f}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("Per-Layer Gini — Mixtral-8x7B (Real Text)")
    ax.legend()
    ax.set_xlim(-0.5, len(vals) - 0.5)
    fig.tight_layout()
    savefig(fig, "gini_mixtral-8x7b_sharegpt")


# ==============================================================
# SECTION 3: GPU Load figure from real_hardware_eval.json
# ==============================================================
def fig_gpu_load(rhe):
    coding = rhe["workload_comparison"]["workloads"]["coding"]
    bl_load = coding["baseline"]["per_gpu_load_mean"]
    es_load = coding["expertscaler"]["per_gpu_load_mean"]
    n = len(bl_load)
    total_bl = sum(bl_load)
    pct_bl = [l / total_bl * 100 for l in bl_load]
    mean_pct = 100 / n

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
    colors_bar = [RED if p > mean_pct * 1.5 else BL_COLOR for p in pct_bl]
    ax1.bar(range(n), pct_bl, color=colors_bar, edgecolor="white", lw=0.5)
    ax1.axhline(mean_pct, color="gray", ls="--", lw=1, label=f"Ideal ({mean_pct:.1f}%)")
    ax1.set_xlabel("GPU ID")
    ax1.set_ylabel("Token Dispatches (%)")
    ax1.set_title("(a) Baseline Static Placement")
    ax1.set_xticks(range(n))
    ax1.legend(fontsize=8)
    for i, v in enumerate(pct_bl):
        ax1.text(i, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold")

    total_es = sum(es_load)
    pct_es = [l / total_es * 100 for l in es_load]
    ax2.bar(range(n), pct_es, color=ES_COLOR, edgecolor="white", lw=0.5)
    ax2.axhline(mean_pct, color="gray", ls="--", lw=1, label=f"Ideal ({mean_pct:.1f}%)")
    ax2.set_xlabel("GPU ID")
    ax2.set_ylabel("Token Dispatches (%)")
    ax2.set_title("(b) ExpertScaler")
    ax2.set_xticks(range(n))
    ax2.legend(fontsize=8)

    cov_bl = float(np.std(bl_load) / np.mean(bl_load))
    cov_es = float(np.std(es_load) / np.mean(es_load))
    fig.suptitle(f"GPU Load — Mixtral-8x7B Coding (CoV: {cov_bl:.3f} → {cov_es:.3f})", fontsize=11)
    fig.tight_layout()
    savefig(fig, "load_mixtral-8x7b_coding")


# ==============================================================
# SECTION 5: Mixtral single-node replication results
# ==============================================================
def fig_mixtral_replication(rtc):
    bs_list = ["64", "128", "256"]
    bl_lat = [rtc["real_text"]["baseline"][b]["aggregate"]["latency_mean_ms"] for b in bs_list]
    ef_lat = [rtc["real_text"]["expertflow"][b]["aggregate"]["latency_mean_ms"] for b in bs_list]
    speedups = [rtc["real_text"]["summary"][b]["speedup_nvswitch"] for b in bs_list]
    bl_hits = [0.125] * 3
    ef_hits = [rtc["real_text"]["summary"][b]["ef_hit"] for b in bs_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3))
    x = np.arange(len(bs_list))
    w = 0.35
    ax1.bar(x - w / 2, bl_lat, w, label="Baseline", color=BL_COLOR)
    ax1.bar(x + w / 2, ef_lat, w, label="ExpertScaler", color=ES_COLOR)
    for i, s in enumerate(speedups):
        ax1.annotate(f"{s:.3f}×", (x[i] + w / 2, ef_lat[i]),
                     ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"BS={b}" for b in bs_list])
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("End-to-End Latency")
    ax1.legend()

    ax2.bar(x - w / 2, [h * 100 for h in bl_hits], w, label="Baseline", color=BL_COLOR)
    ax2.bar(x + w / 2, [h * 100 for h in ef_hits], w, label="ExpertScaler", color=ES_COLOR)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"BS={b}" for b in bs_list])
    ax2.set_ylabel("Local Hit Rate (%)")
    ax2.set_title("Local Hit Rate Improvement")
    ax2.legend()
    fig.suptitle("Mixtral-8x7B Expert Replication — 8×H100 NVSwitch", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "mixtral_replication_results")


# ==============================================================
# SECTION 5: DeepSeek replication scaling
# ==============================================================
def fig_deepseek_scaling(ds):
    repl_counts = [6, 12, 16, 24]
    sp64, sp256, xfer, hit = [], [], [], []
    for rc in repl_counts:
        s = ds["replication_sweep"][str(rc)]["summary"]
        sp64.append(s["64"]["speedup_nvswitch"])
        sp256.append(s["256"]["speedup_nvswitch"])
        xfer.append(s["256"]["xfer_reduction"] * 100)
        hit.append(s["256"]["ef_hit"] * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3))
    ax1.plot(repl_counts, sp64, "o-", label="BS=64", color=BL_COLOR)
    ax1.plot(repl_counts, sp256, "s-", label="BS=256", color=ES_COLOR)
    ax1.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax1.set_xlabel("Replicated Experts (of 64)")
    ax1.set_ylabel("Speedup (×)")
    ax1.set_title("NVSwitch Speedup")
    ax1.legend()

    ax2.plot(repl_counts, xfer, "o-", label="Xfer Reduction", color=GREEN)
    ax2.plot(repl_counts, hit, "s-", label="Local Hit Rate", color=RED)
    ax2.axhline(12.5, color="gray", ls=":", lw=0.8, label="Baseline hit (12.5%)")
    ax2.set_xlabel("Replicated Experts (of 64)")
    ax2.set_ylabel("%")
    ax2.set_title("Transfer Reduction & Hit Rate")
    ax2.legend(fontsize=7)
    fig.suptitle("DeepSeek-V2-Lite Replication Scaling — 8×H100 NVSwitch", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "deepseek_replication_scaling")


# ==============================================================
# SECTION 5: Multi-node interconnect comparison (all 3 models)
# ==============================================================
def fig_interconnect_comparison(mn_mx_tcpxo, mn_mx_eth, mn_ds_tcpxo, mn_ds_eth,
                                mn_go_tcpxo, mn_go_eth):
    tcpxo_best = {}
    eth_best = {}
    models = ['Mixtral-8x7B\n(8 exp)', 'DeepSeek-V2-Lite\n(64 exp)', 'GPT-OSS-120B\n(128 exp)']

    def best_speedup(data, bs="256"):
        best = 0
        for key, val in data.get("replication_sweep", {}).items():
            s = val.get("summary", {}).get(bs, {}).get("speedup", 0)
            if s > best:
                best = s
        return best

    tcpxo_vals = [best_speedup(mn_mx_tcpxo), best_speedup(mn_ds_tcpxo), best_speedup(mn_go_tcpxo)]
    eth_vals = [best_speedup(mn_mx_eth), best_speedup(mn_ds_eth), best_speedup(mn_go_eth)]

    x = np.arange(len(models))
    w = 0.32
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w / 2, tcpxo_vals, w, label="GPUDirect-TCPXO (200 GB/s agg.)",
                color="#2196F3", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, eth_vals, w, label="Ethernet (2.9 GB/s)",
                color="#FF9800", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Measured Speedup (×)")
    ax.set_title("Multi-Node ExpertScaler Speedup (BS=256, Best Replication)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc="upper left")
    ax.set_ylim(0.98, 1.20)
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(axis="y", alpha=0.3)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{bar.get_height():.3f}×", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{bar.get_height():.3f}×", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.tight_layout()
    savefig(fig, "interconnect_comparison")


# ==============================================================
# SECTION 5: GPT-OSS replication scaling
# ==============================================================
def fig_gptoss_scaling(go_tcpxo, go_eth):
    repls = ["8", "16", "32", "48"]
    labels = ["8/128", "16/128", "32/128", "48/128"]
    bl_hit = go_eth["baseline"]["256"]["local_hit_rate"] * 100

    tcpxo_sp, eth_sp, xfer, hit = [], [], [], []
    for r in repls:
        ts = go_tcpxo["replication_sweep"][r]["summary"]["256"]
        es = go_eth["replication_sweep"][r]["summary"]["256"]
        tcpxo_sp.append(ts["speedup"])
        eth_sp.append(es["speedup"])
        xfer.append(es["xfer_reduction"] * 100)
        hit.append(es["ef_hit"] * 100)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax1, ax2, ax3 = axes

    ax1.bar(range(len(labels)), xfer, color=GREEN, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Cross-Node Transfer Reduction (%)")
    ax1.set_xlabel("Replication Budget")
    ax1.set_title("Transfer Reduction")
    for i, v in enumerate(xfer):
        ax1.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(range(len(labels)), hit, color=PURPLE, edgecolor="black", linewidth=0.5)
    ax2.axhline(y=bl_hit, color="red", linestyle="--", linewidth=1.2, label=f"Baseline ({bl_hit:.1f}%)")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Local Hit Rate (%)")
    ax2.set_xlabel("Replication Budget")
    ax2.set_title("Local Hit Rate")
    ax2.legend()
    for i, v in enumerate(hit):
        ax2.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    x = np.arange(len(labels))
    w = 0.35
    ax3.bar(x - w / 2, tcpxo_sp, w, label="TCPXO", color="#2196F3", edgecolor="black", linewidth=0.5)
    ax3.bar(x + w / 2, eth_sp, w, label="Ethernet", color="#FF9800", edgecolor="black", linewidth=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("Measured Speedup (×)")
    ax3.set_xlabel("Replication Budget")
    ax3.set_title("End-to-End Speedup")
    ax3.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8)
    ax3.legend()
    ax3.set_ylim(0.98, 1.20)
    ax3.grid(axis="y", alpha=0.3)

    plt.suptitle("GPT-OSS-120B (128 experts, top-4) Multi-Node on 2×8 H100 GPUs",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    savefig(fig, "gptoss_replication_scaling")


# ==============================================================
# SECTION 5: Expert scaling (8 → 64 → 128)
# ==============================================================
def fig_expert_scaling(mn_mx_eth, mn_ds_eth, mn_go_eth):
    expert_counts = [8, 64, 128]
    model_labels = ["Mixtral-8x7B", "DeepSeek-V2-Lite", "GPT-OSS-120B"]

    def get_gini(data):
        return data.get("profiling", {}).get("mean_gini", 0)

    gini_vals = [get_gini(mn_mx_eth), get_gini(mn_ds_eth), get_gini(mn_go_eth)]

    def best_sp_and_xfer(data, bs="256"):
        best_sp_tcpxo, best_sp_eth, best_xfer = 0, 0, 0
        for key, val in data.get("replication_sweep", {}).items():
            s = val.get("summary", {}).get(bs, {})
            if s.get("speedup", 0) > best_sp_eth:
                best_sp_eth = s["speedup"]
            xr = s.get("xfer_reduction", 0)
            if xr > best_xfer:
                best_xfer = xr
        return best_sp_eth, best_xfer * 100

    # Use Ethernet for best speedups
    eth_data = [mn_mx_eth, mn_ds_eth, mn_go_eth]
    best_eth, best_xfer = zip(*[best_sp_and_xfer(d) for d in eth_data])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    ax1 = axes[0]
    ax1.plot(expert_counts, best_eth, "o-", color="#FF9800", markersize=10, linewidth=2, label="Ethernet")
    for i, (ec, e) in enumerate(zip(expert_counts, best_eth)):
        ax1.annotate(f"{e:.3f}×", (ec, e), textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=9, color="#E65100")
    ax1.set_xlabel("Number of Experts")
    ax1.set_ylabel("Best Measured Speedup (×)")
    ax1.set_title("Speedup vs Expert Count")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(expert_counts)
    ax1.set_xticklabels(expert_counts)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_ylim(1.0, 1.20)

    ax2 = axes[1]
    bars = ax2.bar(range(3), gini_vals, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([f"{m}\n({e} exp)" for m, e in zip(model_labels, expert_counts)], fontsize=9)
    ax2.set_ylabel("Mean Gini Coefficient")
    ax2.set_title("Routing Skew")
    for i, v in enumerate(gini_vals):
        ax2.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    ax3 = axes[2]
    bars = ax3.bar(range(3), best_xfer, color=colors, edgecolor="black", linewidth=0.5)
    ax3.set_xticks(range(3))
    ax3.set_xticklabels([f"{m}\n({e} exp)" for m, e in zip(model_labels, expert_counts)], fontsize=9)
    ax3.set_ylabel("Best Cross-Node Transfer Reduction (%)")
    ax3.set_title("Transfer Reduction")
    for i, v in enumerate(best_xfer):
        ax3.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    ax3.grid(axis="y", alpha=0.3)

    plt.suptitle("ExpertScaler Scaling: 8 → 64 → 128 Experts (Multi-Node, BS=256)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    savefig(fig, "expert_scaling_comparison")


# ==============================================================
# SECTION 5: P2P bandwidth comparison
# ==============================================================
def fig_p2p_bandwidth(p2p_tcpxo, p2p_eth):
    sizes_t = [r["size_bytes"] for r in p2p_tcpxo["measurements"]]
    bw_t = [r["bandwidth_GBps"] for r in p2p_tcpxo["measurements"]]
    sizes_e = [r["size_bytes"] for r in p2p_eth["measurements"]]
    bw_e = [r["bandwidth_GBps"] for r in p2p_eth["measurements"]]

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot([s / 1e6 for s in sizes_t], bw_t, "o-", label="GPUDirect-TCPXO", color=BL_COLOR, markersize=4)
    ax.plot([s / 1e6 for s in sizes_e], bw_e, "s-", label="Ethernet", color=ES_COLOR, markersize=4)
    ax.set_xscale("log")
    ax.set_xlabel("Message Size (MB)")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_title("Cross-Node AllReduce Bandwidth — 2×8 H100 GPUs")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    savefig(fig, "p2p_bandwidth")


# ==============================================================
# SECTION 5: Ablation study bar chart
# ==============================================================
def fig_ablation(rhe):
    abl = rhe["ablation"]["configs"]
    configs = ["baseline", "profiler_only", "profiler_plus_replication", "full_expertscaler"]
    labels = ["Baseline\n(static)", "+ EWMA\nProfiler", "+ Profiler\n+ Replication",
              "ExpertScaler\n(full)"]
    cross_gpu = [abl[c]["avg_cross_gpu"] for c in configs]
    hit_rate = [abl[c]["local_hit_rate"] * 100 for c in configs]
    cov = [abl[c]["dispatch_cov"] for c in configs]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.5))
    colors = [BL_COLOR, BL_COLOR, ES_COLOR, GREEN]

    ax1.bar(range(4), cross_gpu, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel("Cross-GPU Transfers")
    ax1.set_title("Cross-GPU Communication")
    for i, v in enumerate(cross_gpu):
        ax1.text(i, v + 50, f"{v:.0f}", ha="center", fontsize=8)

    ax2.bar(range(4), hit_rate, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel("Local Hit Rate (%)")
    ax2.set_title("Local Hit Rate")
    for i, v in enumerate(hit_rate):
        ax2.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)

    ax3.bar(range(4), cov, color=colors, edgecolor="black", linewidth=0.5)
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(labels, fontsize=7)
    ax3.set_ylabel("Dispatch CoV")
    ax3.set_title("Load Balance (CoV)")
    for i, v in enumerate(cov):
        ax3.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    fig.suptitle("Component Ablation — Mixtral-8x7B Coding (BS=128, 8×H100)", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "eval_ablation")


# ==============================================================
# SECTION 5: EWMA sensitivity
# ==============================================================
def fig_ewma_sensitivity(rhe):
    sweep = rhe["ewma_sensitivity"]["alpha_sweep"]
    alphas = sorted(sweep.keys(), key=float)
    cross_gpu = [sweep[a]["benchmark"]["avg_cross_gpu"] for a in alphas]
    hit = [sweep[a]["benchmark"]["local_hit_rate"] * 100 for a in alphas]
    cov = [sweep[a]["benchmark"]["dispatch_cov"] for a in alphas]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.5))
    alpha_labels = [f"α={a}" for a in alphas]

    ax1.plot([float(a) for a in alphas], cross_gpu, "o-", color=BL_COLOR, markersize=8)
    ax1.set_xlabel("EWMA α")
    ax1.set_ylabel("Cross-GPU Transfers")
    ax1.set_title("Cross-GPU Communication")
    ax1.grid(alpha=0.3)

    ax2.plot([float(a) for a in alphas], hit, "s-", color=GREEN, markersize=8)
    ax2.set_xlabel("EWMA α")
    ax2.set_ylabel("Local Hit Rate (%)")
    ax2.set_title("Local Hit Rate")
    ax2.grid(alpha=0.3)

    ax3.plot([float(a) for a in alphas], cov, "^-", color=RED, markersize=8)
    ax3.set_xlabel("EWMA α")
    ax3.set_ylabel("Dispatch CoV")
    ax3.set_title("Load Balance")
    ax3.grid(alpha=0.3)

    fig.suptitle("EWMA α Sensitivity — Mixtral-8x7B (BS=128, 8×H100)", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "eval_ewma_sensitivity")


# ==============================================================
# SECTION 5: Workload comparison
# ==============================================================
def fig_workload_comparison(rhe):
    wl = rhe["workload_comparison"]["workloads"]
    names = ["coding", "math", "chat", "shareGPT"]
    bl_lat = [wl[n]["baseline"]["latency_mean_ms"] for n in names]
    es_lat = [wl[n]["expertscaler"]["latency_mean_ms"] for n in names]
    xfer_red = [wl[n]["xfer_reduction"] * 100 for n in names]
    hit_imp = [wl[n]["hit_rate_improvement"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w / 2, bl_lat, w, label="Baseline", color=BL_COLOR)
    ax1.bar(x + w / 2, es_lat, w, label="ExpertScaler", color=ES_COLOR)
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.capitalize() for n in names])
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("MoE-Layer Latency by Workload")
    ax1.legend()

    ax2.bar(x - w / 2, xfer_red, w, label="Xfer Reduction %", color=GREEN)
    ax2_twin = ax2.twinx()
    ax2_twin.bar(x + w / 2, hit_imp, w, label="Hit Improvement ×", color=PURPLE, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.capitalize() for n in names])
    ax2.set_ylabel("Transfer Reduction (%)")
    ax2_twin.set_ylabel("Hit Rate Improvement (×)")
    ax2.set_title("Cross-GPU Savings by Workload")
    ax2.legend(loc="upper left", fontsize=7)
    ax2_twin.legend(loc="upper right", fontsize=7)

    fig.suptitle("ExpertScaler Across Workloads — Mixtral-8x7B (BS=128, 8×H100)", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "eval_workload_comparison")


# ==============================================================
# Main
# ==============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagrams", action="store_true", help="Also generate conceptual diagrams")
    args = parser.parse_args()

    print("=" * 60)
    print("ExpertScaler Paper Figure Generation")
    print(f"Results dir: {RESULTS_DIR}")
    print(f"Output dir:  {FIG_DIR}")
    print("=" * 60)

    rtc = load("real_text_comparison.json")
    rhe = load("real_hardware_eval.json")
    ds = load("deepseek_v2lite_benchmark.json")
    mn_mx_tcpxo = load("multinode_mixtral.json")
    mn_mx_eth = load("multinode_mixtral_ethernet.json")
    mn_ds_tcpxo = load("multinode_deepseek.json")
    mn_ds_eth = load("multinode_deepseek_ethernet.json")
    mn_go_tcpxo = load("multinode_gptoss.json")
    mn_go_eth = load("multinode_gptoss_ethernet.json")
    p2p_tcpxo = load("p2p_latency.json")
    p2p_eth = load("p2p_latency_ethernet.json")

    print("\n--- Section 3: Profiling Figures ---")
    if rtc:
        fig_heatmap(rtc)
        fig_gini(rtc)
        fig_mixtral_replication(rtc)
    if rhe and "workload_comparison" in rhe:
        fig_gpu_load(rhe)

    print("\n--- Section 5: Evaluation Figures ---")
    if ds:
        fig_deepseek_scaling(ds)
    if all([mn_mx_tcpxo, mn_mx_eth, mn_ds_tcpxo, mn_ds_eth, mn_go_tcpxo, mn_go_eth]):
        fig_interconnect_comparison(mn_mx_tcpxo, mn_mx_eth, mn_ds_tcpxo, mn_ds_eth,
                                    mn_go_tcpxo, mn_go_eth)
    if mn_go_tcpxo and mn_go_eth:
        fig_gptoss_scaling(mn_go_tcpxo, mn_go_eth)
    if all([mn_mx_eth, mn_ds_eth, mn_go_eth]):
        fig_expert_scaling(mn_mx_eth, mn_ds_eth, mn_go_eth)
    if p2p_tcpxo and p2p_eth:
        fig_p2p_bandwidth(p2p_tcpxo, p2p_eth)

    print("\n--- Section 5: Evaluation Table Figures ---")
    if rhe:
        if "ablation" in rhe:
            fig_ablation(rhe)
        if "ewma_sensitivity" in rhe:
            fig_ewma_sensitivity(rhe)
        if "workload_comparison" in rhe:
            fig_workload_comparison(rhe)

    if args.diagrams:
        print("\n--- Conceptual Diagrams ---")
        print("  Run: python figures/generate_diagrams.py")

    print("\nDone! Figures saved in figures/")


if __name__ == "__main__":
    main()
