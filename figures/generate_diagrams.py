#!/usr/bin/env python3
"""Generate four new paper figures."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

SAVE = os.path.join(os.path.dirname(__file__))

# ─────────────────────────────────────────────────
# Figure 1: How Mixture-of-Experts Works (General)
# ─────────────────────────────────────────────────
def fig_moe_overview():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 6.5)
    ax.axis("off")

    # Token input
    token_box = FancyBboxPatch((0.3, 2.5), 1.4, 1.2, boxstyle="round,pad=0.1",
                                facecolor="#E3F2FD", edgecolor="#1565C0", linewidth=2)
    ax.add_patch(token_box)
    ax.text(1.0, 3.1, "Token\n$x$", ha="center", va="center", fontsize=11, fontweight="bold", color="#1565C0")

    # Router / Gating Network
    router_box = FancyBboxPatch((2.5, 2.3), 2.0, 1.6, boxstyle="round,pad=0.15",
                                 facecolor="#FFF3E0", edgecolor="#E65100", linewidth=2)
    ax.add_patch(router_box)
    ax.text(3.5, 3.5, "Router\n(Gating)", ha="center", va="center", fontsize=11, fontweight="bold", color="#E65100")
    ax.text(3.5, 2.7, "$G(x) = \\mathrm{TopK}(\\mathrm{softmax}(W_g x))$",
            ha="center", va="center", fontsize=7, color="#BF360C", style="italic")

    # Arrow: token -> router
    ax.annotate("", xy=(2.5, 3.1), xytext=(1.7, 3.1),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2))

    # Expert boxes
    n_experts = 5
    expert_colors = ["#C8E6C9", "#C8E6C9", "#FFCDD2", "#C8E6C9", "#C8E6C9"]
    expert_edge = ["#2E7D32", "#2E7D32", "#C62828", "#2E7D32", "#2E7D32"]
    expert_labels = ["Expert 0", "Expert 1", "Expert 2", "Expert 3", "Expert $N$"]
    y_positions = [5.5, 4.3, 3.1, 1.9, 0.7]

    for i, (y, col, edge, label) in enumerate(zip(y_positions, expert_colors, expert_edge, expert_labels)):
        eb = FancyBboxPatch((5.8, y - 0.4), 1.8, 0.8, boxstyle="round,pad=0.08",
                             facecolor=col, edgecolor=edge, linewidth=1.5)
        ax.add_patch(eb)
        ax.text(6.7, y, label, ha="center", va="center", fontsize=9, fontweight="bold",
                color=edge)

    # Dots between Expert 3 and Expert N
    ax.text(6.7, 1.3, "⋮", ha="center", va="center", fontsize=16, color="#666")

    # Arrows from router to selected experts (top-2: Expert 1 and Expert 2)
    selected = [1, 2]
    for idx in selected:
        y = y_positions[idx]
        ax.annotate("", xy=(5.8, y), xytext=(4.5, 3.1),
                    arrowprops=dict(arrowstyle="-|>", color="#E65100", lw=2, connectionstyle="arc3,rad=0.1"))

    # Dashed lines for non-selected
    for idx in [0, 3, 4]:
        y = y_positions[idx]
        ax.annotate("", xy=(5.8, y), xytext=(4.5, 3.1),
                    arrowprops=dict(arrowstyle="-|>", color="#BDBDBD", lw=1, ls="--",
                                    connectionstyle="arc3,rad=0.15"))

    # Gate weights labels
    ax.text(5.2, 4.7, "$g_1 = 0.6$", fontsize=8, color="#E65100", fontweight="bold", rotation=20)
    ax.text(5.2, 3.3, "$g_2 = 0.4$", fontsize=8, color="#E65100", fontweight="bold", rotation=-5)

    # Output combination
    out_box = FancyBboxPatch((8.5, 2.5), 1.8, 1.2, boxstyle="round,pad=0.1",
                              facecolor="#E8EAF6", edgecolor="#283593", linewidth=2)
    ax.add_patch(out_box)
    ax.text(9.4, 3.4, "Output", ha="center", va="center", fontsize=11, fontweight="bold", color="#283593")
    ax.text(9.4, 2.9, "$y = \\sum g_i E_i(x)$", ha="center", va="center", fontsize=8, color="#1A237E")

    # Arrows from selected experts to output
    for idx in selected:
        y = y_positions[idx]
        ax.annotate("", xy=(8.5, 3.1), xytext=(7.6, y),
                    arrowprops=dict(arrowstyle="-|>", color="#283593", lw=2, connectionstyle="arc3,rad=-0.1"))

    ax.text(5.25, 6.2, "Mixture-of-Experts Layer (Top-2 Routing)", ha="center", fontsize=13,
            fontweight="bold", color="#333")

    # Legend
    sel_patch = mpatches.Patch(facecolor="#FFCDD2", edgecolor="#C62828", label="Selected (active)")
    idle_patch = mpatches.Patch(facecolor="#C8E6C9", edgecolor="#2E7D32", label="Idle (not routed)")
    ax.legend(handles=[sel_patch, idle_patch], loc="lower right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(f"{SAVE}/moe_overview.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{SAVE}/moe_overview.pdf", bbox_inches="tight")
    plt.close()
    print("Saved moe_overview")


# ─────────────────────────────────────────────────
# Figure 2: Mixtral-8x7B Expert Placement (1-node vs 2-node)
# ─────────────────────────────────────────────────
def fig_mixtral_placement():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    gpu_colors = plt.cm.Set3(np.linspace(0, 1, 8))

    # --- 1-node ---
    ax = axes[0]
    ax.set_xlim(-1.0, 9.5)
    ax.set_ylim(-1.0, 4.0)
    ax.axis("off")
    ax.set_title("Single Node (8×H100, NVSwitch)", fontsize=11, fontweight="bold", pad=10)

    node_bg = FancyBboxPatch((-0.3, -0.3), 8.6, 3.6, boxstyle="round,pad=0.15",
                              facecolor="#F5F5F5", edgecolor="#616161", linewidth=2, linestyle="-")
    ax.add_patch(node_bg)
    ax.text(4.0, 3.0, "Node 0", fontsize=10, fontweight="bold", ha="center", color="#424242")

    for i in range(8):
        col = gpu_colors[i]
        gpu_box = FancyBboxPatch((i * 1.0, 0.3), 0.85, 2.0, boxstyle="round,pad=0.05",
                                  facecolor=col, edgecolor="#424242", linewidth=1.2)
        ax.add_patch(gpu_box)
        ax.text(i * 1.0 + 0.425, 1.9, f"GPU {i}", ha="center", va="center", fontsize=7, fontweight="bold")
        ax.text(i * 1.0 + 0.425, 1.2, f"E{i}", ha="center", va="center", fontsize=12, fontweight="bold",
                color="#1B5E20")
        ax.text(i * 1.0 + 0.425, 0.6, "1 expert\nper GPU", ha="center", va="center", fontsize=5.5, color="#555")

    # NVSwitch bar
    ax.add_patch(FancyBboxPatch((-0.1, -0.5), 8.2, 0.3, boxstyle="round,pad=0.03",
                                 facecolor="#BBDEFB", edgecolor="#1565C0", linewidth=1.5))
    ax.text(4.0, -0.35, "NVSwitch (900 GB/s per GPU)", ha="center", fontsize=7, fontweight="bold", color="#0D47A1")

    # --- 2-node ---
    ax = axes[1]
    ax.set_xlim(-1.0, 9.5)
    ax.set_ylim(-2.2, 4.0)
    ax.axis("off")
    ax.set_title("Two Nodes (2×8×H100, GPUDirect-TCPXO)", fontsize=11, fontweight="bold", pad=10)

    for node_idx, (y_off, label) in enumerate([(1.5, "Node 0"), (-1.2, "Node 1")]):
        node_bg = FancyBboxPatch((-0.3, y_off - 0.3), 8.6, 2.0, boxstyle="round,pad=0.12",
                                  facecolor="#F5F5F5" if node_idx == 0 else "#FFF8E1",
                                  edgecolor="#616161", linewidth=1.5)
        ax.add_patch(node_bg)
        ax.text(4.0, y_off + 1.4, label, fontsize=9, fontweight="bold", ha="center", color="#424242")

        for i in range(4):
            eid = node_idx * 4 + i
            col = gpu_colors[eid]
            gpu_box = FancyBboxPatch((i * 2.0, y_off), 1.7, 1.1, boxstyle="round,pad=0.04",
                                      facecolor=col, edgecolor="#424242", linewidth=1)
            ax.add_patch(gpu_box)
            ax.text(i * 2.0 + 0.85, y_off + 0.75, f"GPU {i}", ha="center", fontsize=6.5, fontweight="bold")
            ax.text(i * 2.0 + 0.85, y_off + 0.35, f"E{eid}", ha="center", fontsize=11, fontweight="bold",
                    color="#1B5E20")

    # Interconnect arrow between nodes
    ax.annotate("", xy=(4.0, 0.3), xytext=(4.0, 1.2),
                arrowprops=dict(arrowstyle="<->", color="#D32F2F", lw=2.5))
    ax.text(5.8, 0.75, "GPUDirect-TCPXO\n(200 GB/s agg.)", ha="center", va="center",
            fontsize=7, fontweight="bold", color="#B71C1C",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFEBEE", edgecolor="#EF9A9A"))

    plt.tight_layout(pad=1.5)
    fig.savefig(f"{SAVE}/mixtral_expert_placement.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(f"{SAVE}/mixtral_expert_placement.pdf", bbox_inches="tight", pad_inches=0.3)
    plt.close()
    print("Saved mixtral_expert_placement")


# ─────────────────────────────────────────────────
# Figure 3: DeepSeek Expert Placement (1-node vs 2-node)
# ─────────────────────────────────────────────────
def fig_deepseek_placement():
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5))

    gpu_colors = plt.cm.Pastel1(np.linspace(0, 1, 8))

    # --- 1-node (8 GPUs, 64 experts => 8 per GPU) ---
    ax = axes[0]
    ax.set_xlim(-1.0, 17.5)
    ax.set_ylim(-1.0, 3.5)
    ax.axis("off")
    ax.set_title("DeepSeek-V2-Lite: Single Node (8×H100) — 64 Experts, 8 per GPU", fontsize=11, fontweight="bold")

    node_bg = FancyBboxPatch((-0.3, -0.3), 16.8, 3.0, boxstyle="round,pad=0.12",
                              facecolor="#F5F5F5", edgecolor="#616161", linewidth=2)
    ax.add_patch(node_bg)

    for i in range(8):
        x = i * 2.0
        col = gpu_colors[i]
        gpu_box = FancyBboxPatch((x, 0.2), 1.8, 2.0, boxstyle="round,pad=0.04",
                                  facecolor=col, edgecolor="#424242", linewidth=1.2)
        ax.add_patch(gpu_box)
        ax.text(x + 0.9, 1.95, f"GPU {i}", ha="center", fontsize=7.5, fontweight="bold")
        start_e = i * 8
        end_e = start_e + 7
        ax.text(x + 0.9, 1.2, f"E{start_e}–E{end_e}", ha="center", fontsize=9, fontweight="bold", color="#1B5E20")
        ax.text(x + 0.9, 0.6, "8 experts", ha="center", fontsize=7, color="#555")

    ax.add_patch(FancyBboxPatch((-0.1, -0.5), 16.2, 0.25, boxstyle="round,pad=0.02",
                                 facecolor="#BBDEFB", edgecolor="#1565C0", linewidth=1))
    ax.text(8.0, -0.38, "NVSwitch (900 GB/s)", ha="center", fontsize=7, fontweight="bold", color="#0D47A1")

    # --- 2-node (2×8 GPUs, 64 experts => 32 per node, 4 per GPU) ---
    ax = axes[1]
    ax.set_xlim(-1.0, 17.5)
    ax.set_ylim(-2.5, 4.0)
    ax.axis("off")
    ax.set_title("DeepSeek-V2-Lite: Two Nodes (2×8×H100) — 64 Experts, 4 per GPU (round-robin)",
                 fontsize=11, fontweight="bold")

    for node_idx, (y_off, label, bg_col) in enumerate([
        (1.5, "Node 0 (even experts: E0, E2, E4, ...)", "#F5F5F5"),
        (-1.5, "Node 1 (odd experts: E1, E3, E5, ...)", "#FFF8E1"),
    ]):
        node_bg = FancyBboxPatch((-0.3, y_off - 0.3), 16.8, 2.0, boxstyle="round,pad=0.1",
                                  facecolor=bg_col, edgecolor="#616161", linewidth=1.5)
        ax.add_patch(node_bg)
        ax.text(8.0, y_off + 1.45, label, fontsize=8.5, fontweight="bold", ha="center", color="#424242")

        for i in range(8):
            x = i * 2.0
            col = gpu_colors[i]
            gpu_box = FancyBboxPatch((x, y_off - 0.1), 1.8, 1.2, boxstyle="round,pad=0.03",
                                      facecolor=col, edgecolor="#424242", linewidth=1)
            ax.add_patch(gpu_box)
            ax.text(x + 0.9, y_off + 0.85, f"GPU {i}", ha="center", fontsize=6.5, fontweight="bold")
            start_e = node_idx + i * 4 * 2
            experts = [node_idx + j * 2 for j in range(i * 4, i * 4 + 4)]
            expert_str = ",".join(str(e) for e in experts[:2]) + ",\n" + ",".join(str(e) for e in experts[2:])
            ax.text(x + 0.9, y_off + 0.3, f"E{expert_str}", ha="center", fontsize=5.5,
                    fontweight="bold", color="#1B5E20")

    # Interconnect
    ax.annotate("", xy=(8.0, -0.3), xytext=(8.0, 1.2),
                arrowprops=dict(arrowstyle="<->", color="#D32F2F", lw=2.5))
    ax.text(10.5, 0.45, "GPUDirect-TCPXO (200 GB/s agg.)\nor Ethernet (2.9 GB/s)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#B71C1C",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFEBEE", edgecolor="#EF9A9A"))

    plt.tight_layout(pad=1.5)
    fig.savefig(f"{SAVE}/deepseek_expert_placement.png", dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(f"{SAVE}/deepseek_expert_placement.pdf", bbox_inches="tight", pad_inches=0.3)
    plt.close()
    print("Saved deepseek_expert_placement")


# ─────────────────────────────────────────────────
# Figure 4: Expert Overwhelm / Hot Expert Problem
# ─────────────────────────────────────────────────
def fig_expert_overwhelm():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # --- Left: Before (Static placement, hot expert overwhelmed) ---
    ax = axes[0]
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-1.0, 7.0)
    ax.axis("off")
    ax.set_title("(a) Static Placement: Hot Expert Bottleneck", fontsize=10, fontweight="bold")

    # Incoming requests at top
    request_types = [
        ("Code\nreq", "#E3F2FD", "#1565C0"),
        ("Code\nreq", "#E3F2FD", "#1565C0"),
        ("Code\nreq", "#E3F2FD", "#1565C0"),
        ("Math\nreq", "#F3E5F5", "#6A1B9A"),
        ("Chat\nreq", "#E8F5E9", "#2E7D32"),
        ("Code\nreq", "#E3F2FD", "#1565C0"),
    ]
    for i, (label, fc, ec) in enumerate(request_types):
        x = 0.5 + i * 1.35
        rb = FancyBboxPatch((x, 5.8), 1.0, 0.9, boxstyle="round,pad=0.05",
                             facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(rb)
        ax.text(x + 0.5, 6.25, label, ha="center", va="center", fontsize=6.5, fontweight="bold", color=ec)

    ax.text(4.0, 6.95, "Incoming Token Stream", ha="center", fontsize=9, fontweight="bold", color="#333")

    # Router
    router = FancyBboxPatch((1.5, 4.5), 5.0, 0.8, boxstyle="round,pad=0.1",
                             facecolor="#FFF3E0", edgecolor="#E65100", linewidth=2)
    ax.add_patch(router)
    ax.text(4.0, 4.9, "Router (Gating Network)", ha="center", fontsize=9, fontweight="bold", color="#E65100")

    # Arrows from requests to router (touch box boundaries, spread across router)
    req_bottom = 5.8 - 0.05      # request box visible bottom (pad=0.05)
    router_vis_top = 4.5 + 0.8 + 0.1  # router visible top (pad=0.1)
    router_left, router_right = 2.0, 6.0
    for i in range(6):
        x_src = 1.0 + i * 1.35
        x_dst = router_left + i * (router_right - router_left) / 5
        ax.annotate("", xy=(x_dst, router_vis_top), xytext=(x_src, req_bottom),
                    arrowprops=dict(arrowstyle="-|>", color="#999", lw=0.8))

    # Expert GPUs
    expert_loads = [5, 1, 0, 1, 0, 0, 1, 0]  # Expert 0 gets most
    max_load = max(expert_loads)
    for i in range(8):
        x = i * 1.0
        load = expert_loads[i]
        intensity = load / max_load if max_load > 0 else 0

        if i == 0:
            fc = "#FFCDD2"
            ec = "#C62828"
            lw = 2.5
        else:
            fc = "#E8F5E9" if load == 0 else "#FFF9C4"
            ec = "#757575"
            lw = 1.2

        gb = FancyBboxPatch((x, 1.0), 0.85, 2.8, boxstyle="round,pad=0.04",
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(gb)
        ax.text(x + 0.425, 3.4, f"GPU {i}", ha="center", fontsize=6, fontweight="bold")
        ax.text(x + 0.425, 2.8, f"E{i}", ha="center", fontsize=10, fontweight="bold",
                color="#C62828" if i == 0 else "#2E7D32")

        # Load bar
        bar_h = 1.2 * intensity
        if bar_h > 0:
            bar_col = "#EF5350" if i == 0 else "#A5D6A7"
            ax.add_patch(plt.Rectangle((x + 0.15, 1.2), 0.55, bar_h,
                                        facecolor=bar_col, edgecolor="none", alpha=0.8))
        ax.text(x + 0.425, 1.15, f"{load}", ha="center", fontsize=7, color="#555")

    # Angled arrows from spread points on router bottom to each active GPU top
    router_vis_bot = 4.5 - 0.1
    gpu_vis_top = 1.0 + 2.8 + 0.04
    active_gpus = [i for i in range(8) if expert_loads[i] > 0]  # GPUs 0,1,3,6
    r_left, r_right = 2.0, 6.0
    n = len(active_gpus)
    for j, gpu_i in enumerate(active_gpus):
        gpu_cx = gpu_i * 1.0 + 0.425
        x_src = r_left + j * (r_right - r_left) / max(n - 1, 1)
        col = "#C62828" if gpu_i == 0 else "#999"
        lw = 2.0 if gpu_i == 0 else 1.0
        ax.annotate("", xy=(gpu_cx, gpu_vis_top), xytext=(x_src, router_vis_bot),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw))

    # "OVERLOADED" label
    ax.text(0.425, 0.5, "OVERLOADED!", ha="center", fontsize=8, fontweight="bold", color="#C62828",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFCDD2", edgecolor="#C62828"))
    ax.text(5.0, 0.5, "IDLE", ha="center", fontsize=8, fontweight="bold", color="#757575",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#E0E0E0", edgecolor="#9E9E9E"))

    # Straggler annotation
    ax.text(4.0, -0.5, "Latency = slowest GPU (straggler)", ha="center", fontsize=8,
            fontstyle="italic", color="#B71C1C")

    # --- Right: After (ExpertScaler replication) ---
    ax = axes[1]
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-1.0, 7.0)
    ax.axis("off")
    ax.set_title("(b) ExpertScaler: Hot Expert Replicated", fontsize=10, fontweight="bold")

    # Same requests
    for i, (label, fc, ec) in enumerate(request_types):
        x = 0.5 + i * 1.35
        rb = FancyBboxPatch((x, 5.8), 1.0, 0.9, boxstyle="round,pad=0.05",
                             facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(rb)
        ax.text(x + 0.5, 6.25, label, ha="center", va="center", fontsize=6.5, fontweight="bold", color=ec)

    ax.text(4.0, 6.95, "Same Token Stream", ha="center", fontsize=9, fontweight="bold", color="#333")

    # Smart router
    router = FancyBboxPatch((1.5, 4.5), 5.0, 0.8, boxstyle="round,pad=0.1",
                             facecolor="#E8F5E9", edgecolor="#2E7D32", linewidth=2)
    ax.add_patch(router)
    ax.text(4.0, 4.9, "Contention-Aware Dispatch", ha="center", fontsize=9, fontweight="bold", color="#2E7D32")

    req_bottom = 5.8 - 0.05
    router_vis_top = 4.5 + 0.8 + 0.1
    router_left, router_right = 2.0, 6.0
    for i in range(6):
        x_src = 1.0 + i * 1.35
        x_dst = router_left + i * (router_right - router_left) / 5
        ax.annotate("", xy=(x_dst, router_vis_top), xytext=(x_src, req_bottom),
                    arrowprops=dict(arrowstyle="-|>", color="#999", lw=0.8))

    # Expert GPUs with replicas
    expert_loads_after = [2, 1, 2, 1, 0, 0, 1, 1]
    expert_labels_after = ["E0", "E1", "E0*", "E3", "E4", "E5", "E6", "E0*"]

    for i in range(8):
        x = i * 1.0
        load = expert_loads_after[i]
        is_replica = "*" in expert_labels_after[i]

        if is_replica:
            fc = "#E1F5FE"
            ec = "#0277BD"
            lw = 2
        else:
            fc = "#E8F5E9"
            ec = "#757575"
            lw = 1.2

        gb = FancyBboxPatch((x, 1.0), 0.85, 2.8, boxstyle="round,pad=0.04",
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(gb)
        ax.text(x + 0.425, 3.4, f"GPU {i}", ha="center", fontsize=6, fontweight="bold")
        ax.text(x + 0.425, 2.8, expert_labels_after[i], ha="center", fontsize=10, fontweight="bold",
                color="#0277BD" if is_replica else "#2E7D32")

        # Load bar
        intensity = load / max(expert_loads_after) if max(expert_loads_after) > 0 else 0
        bar_h = 1.2 * intensity
        if bar_h > 0:
            ax.add_patch(plt.Rectangle((x + 0.15, 1.2), 0.55, bar_h,
                                        facecolor="#81C784", edgecolor="none", alpha=0.8))
        ax.text(x + 0.425, 1.15, f"{load}", ha="center", fontsize=7, color="#555")

    # Angled arrows from spread points on dispatch bottom to each active GPU top
    router_vis_bot = 4.5 - 0.1
    gpu_vis_top = 1.0 + 2.8 + 0.04
    active_gpus_b = [i for i in range(8) if expert_loads_after[i] > 0]
    r_left, r_right = 2.0, 6.0
    n = len(active_gpus_b)
    for j, gpu_i in enumerate(active_gpus_b):
        gpu_cx = gpu_i * 1.0 + 0.425
        x_src = r_left + j * (r_right - r_left) / max(n - 1, 1)
        col = "#0277BD" if "*" in expert_labels_after[gpu_i] else "#2E7D32"
        ax.annotate("", xy=(gpu_cx, gpu_vis_top), xytext=(x_src, router_vis_bot),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))

    ax.text(4.0, 0.5, "BALANCED", ha="center", fontsize=8, fontweight="bold", color="#2E7D32",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#C8E6C9", edgecolor="#2E7D32"))

    # Replica legend
    replica_patch = mpatches.Patch(facecolor="#E1F5FE", edgecolor="#0277BD", label="Replicated hot expert (E0*)")
    ax.legend(handles=[replica_patch], loc="lower right", fontsize=7.5, framealpha=0.9)

    ax.text(4.0, -0.5, "Latency reduced -- load spread across replicas", ha="center", fontsize=8,
            fontstyle="italic", color="#1B5E20")

    plt.tight_layout()
    fig.savefig(f"{SAVE}/expert_overwhelm.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{SAVE}/expert_overwhelm.pdf", bbox_inches="tight")
    plt.close()
    print("Saved expert_overwhelm")


if __name__ == "__main__":
    fig_moe_overview()
    fig_mixtral_placement()
    fig_deepseek_placement()
    fig_expert_overwhelm()
    print("All figures generated!")
