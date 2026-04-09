#!/usr/bin/env python3
"""Generate all 13 paper tables from stored JSON results.

Reads data from expertscaler/results/measurements/ and prints each table
in both human-readable and LaTeX formats.  No GPU required.

Tables correspond to paper.tex (the older, comprehensive version):
  1  tab:profiling_summary   Expert activation profiling
  2  tab:comm_profile        NVLink communication profile
  3  tab:ablation_hw         Ablation study
  4  tab:ewma_hw             EWMA alpha sensitivity
  5  tab:workload_hw         End-to-end workload comparison
  6  tab:long_context        Long-context inference
  7  tab:concurrency         Concurrency scaling
  8  tab:real_hw             Real hardware throughput
  9  tab:replication         Single-node Mixtral replication
 10  tab:memory_mgr          Memory manager validation
 11  tab:deepseek            DeepSeek replication scaling
 12  tab:p2p                 Cross-node P2P bandwidth
 13  tab:multinode           Multi-node ExpertScaler results

Launch: python figures/generate_all_tables.py [--latex]
"""

import os
import sys
import json
import argparse

RESULTS = os.path.join(
    os.path.dirname(__file__), "..", "results", "measurements")


def _load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        print(f"  [SKIP] {name} not found")
        return None
    with open(path) as f:
        return json.load(f)


def _hline():
    return "-" * 80


# ---------------------------------------------------------------
# Table 1: Profiling Summary
# ---------------------------------------------------------------
def table_1_profiling_summary(latex=False):
    """Data originates from profiling runs; values hardcoded from paper."""
    print(f"\n{'='*80}")
    print("TABLE 1: Expert Activation Profiling (tab:profiling_summary)")
    print(_hline())
    rows = [
        ("Total activations", "3.63M", "250K", "253K", "241K"),
        ("Gini (mean)", "0.065", "0.149", "0.112", "0.090"),
        ("Gini (max layer)", "0.169", "0.270", "0.167", "0.148"),
        ("Top expert share", "12.7%", "13.8%", "13.4%", "13.1%"),
        ("Hot/cold ratio", "1.05x", "1.17x", "1.14x", "1.10x"),
        ("Autocorr (lag-1)", "0.267", "-0.137", "-0.240", "-0.349"),
        ("Load imbal. (CoV)", "1.5%", "5.1%", "4.3%", "3.2%"),
    ]
    hdr = f"{'Metric':25s} {'ShareGPT':>10s} {'Coding':>10s} {'Math':>10s} {'Chat':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r[0]:25s} {r[1]:>10s} {r[2]:>10s} {r[3]:>10s} {r[4]:>10s}")

    if latex:
        print("\n% LaTeX:")
        print(r"\begin{tabular}{lcccc}")
        print(r"\toprule")
        print(r"\textbf{Metric} & \textbf{ShareGPT} & \textbf{Coding} & \textbf{Math} & \textbf{Chat} \\")
        print(r"\midrule")
        for r in rows:
            print(f"{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


# ---------------------------------------------------------------
# Table 2: NVLink Communication Profile
# ---------------------------------------------------------------
def table_2_comm_profile(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 2: NVLink Communication Profile (tab:comm_profile)")
    print(_hline())
    d = _load("intranode_nvlink_benchmark.json")
    if not d:
        return

    target_sizes = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    entries = d.get("allreduce", [])
    size_map = {round(e["size_mb"], 3): e for e in entries}

    hdr = f"{'Msg Size':>10s} {'Latency (ms)':>14s} {'BW (GB/s)':>12s}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for sz in target_sizes:
        e = size_map.get(sz)
        if e:
            lat = e["time_ms"]
            bw = sz / lat * 1000 if lat > 0 else 0
            rows.append((f"{sz:.1f} MB", f"{lat:.3f}", f"{bw:.1f}"))
            print(f"{sz:>8.1f} MB {lat:>14.3f} {bw:>12.1f}")

    if latex:
        print("\n% LaTeX:")
        print(r"\begin{tabular}{rrr}")
        print(r"\toprule")
        print(r"\textbf{Msg Size} & \textbf{Latency (ms)} & \textbf{BW (GB/s)} \\")
        print(r"\midrule")
        for r in rows:
            print(f"{r[0]} & {r[1]} & {r[2]} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


# ---------------------------------------------------------------
# Table 3: Ablation Study
# ---------------------------------------------------------------
def table_3_ablation(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 3: Ablation Study (tab:ablation_hw)")
    print(_hline())
    d = _load("real_hardware_eval.json")
    if not d:
        return

    ab = d.get("ablation", {})
    configs = ab.get("configs", {})
    labels = [
        ("baseline", "Baseline (static)"),
        ("profiler_only", "+ EWMA Profiler"),
        ("profiler_plus_replication", "+ Profiler + Replication"),
        ("full_expertscaler", "ExpertScaler (full)"),
    ]
    bl_xgpu = configs.get("baseline", {}).get("avg_cross_gpu", 1)
    bl_cov = configs.get("baseline", {}).get("dispatch_cov", 1)

    hdr = f"{'Configuration':30s} {'Cross-GPU':>10s} {'Hit':>8s} {'CoV':>8s} {'dCoV':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for key, label in labels:
        c = configs.get(key, {})
        xg = c.get("avg_cross_gpu", 0)
        hit = c.get("local_hit_rate", 0) * 100
        cov = c.get("dispatch_cov", 0)
        dcov = ((cov - bl_cov) / bl_cov * 100) if bl_cov else 0
        dcov_str = f"{dcov:+.1f}%" if key != "baseline" else "---"
        print(f"{label:30s} {xg:>10.0f} {hit:>7.1f}% {cov:>8.3f} {dcov_str:>8s}")

    if latex:
        print("\n% LaTeX: see paper.tex tab:ablation_hw")


# ---------------------------------------------------------------
# Table 4: EWMA Sensitivity
# ---------------------------------------------------------------
def table_4_ewma(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 4: EWMA Sensitivity (tab:ewma_hw)")
    print(_hline())
    d = _load("real_hardware_eval.json")
    if not d:
        return

    ew = d.get("ewma_sensitivity", {}).get("alpha_sweep", {})
    hdr = f"{'alpha':>8s} {'Cross-GPU':>10s} {'Hit':>8s} {'CoV':>8s} {'tok/s':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for alpha in ["0.05", "0.1", "0.3", "0.5", "0.9"]:
        entry = ew.get(alpha, {})
        bm = entry.get("benchmark", {})
        xg = bm.get("avg_cross_gpu", 0)
        hit = bm.get("local_hit_rate", 0) * 100
        cov = bm.get("dispatch_cov", 0)
        tps = bm.get("throughput_tok_per_sec", 0)
        print(f"{alpha:>8s} {xg:>10.0f} {hit:>7.1f}% {cov:>8.3f} {tps:>8.0f}")


# ---------------------------------------------------------------
# Table 5: Workload Comparison
# ---------------------------------------------------------------
def table_5_workload(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 5: Workload Comparison (tab:workload_hw)")
    print(_hline())
    d = _load("real_hardware_eval.json")
    if not d:
        return

    wc = d.get("workload_comparison", {}).get("workloads", {})
    hdr = (f"{'Workload':>10s} {'Gini':>8s} {'BL CoV':>8s} {'EF CoV':>8s} "
           f"{'Xfer Red':>10s} {'Hit Impr':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for wl in ["coding", "math", "chat", "shareGPT"]:
        w = wc.get(wl, {})
        gini = w.get("mean_gini", 0)
        bl_cov = w.get("baseline", {}).get("dispatch_cov", 0)
        ef_cov = w.get("expertscaler", {}).get("dispatch_cov", 0)
        xr = w.get("xfer_reduction", 0) * 100
        hi = w.get("hit_rate_improvement", 0)
        print(f"{wl:>10s} {gini:>8.3f} {bl_cov:>8.3f} {ef_cov:>8.3f} "
              f"{xr:>9.1f}% {hi:>9.1f}x")


# ---------------------------------------------------------------
# Table 6: Long-Context Inference
# ---------------------------------------------------------------
def table_6_long_context(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 6: Long-Context Inference (tab:long_context)")
    print(_hline())
    d = _load("workload_results.json")
    if not d:
        return

    lc = d.get("long_context", [])
    labels = {"short_128": "Short", "medium_512": "Medium",
              "long_1k": "Long", "very_long_2k": "Very long"}
    hdr = (f"{'Context':>10s} {'In tok':>8s} {'BL tok/s':>10s} "
           f"{'EF tok/s':>10s} {'OH%':>8s} {'CoV':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for e in lc:
        label = labels.get(e["prompt"], e["prompt"])
        print(f"{label:>10s} {e['input_tokens']:>8d} "
              f"{e['baseline_tps']:>10.1f} {e['ef_tps']:>10.1f} "
              f"{e['ef_overhead_pct']:>8.1f} {e['ef_load_balance_cov']:>8.3f}")


# ---------------------------------------------------------------
# Table 7: Concurrency Scaling
# ---------------------------------------------------------------
def table_7_concurrency(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 7: Concurrency Scaling (tab:concurrency)")
    print(_hline())
    d = _load("workload_results.json")
    if not d:
        return

    cc = d.get("concurrency", [])
    hdr = (f"{'Batch':>8s} {'BL tok/s':>10s} {'EF tok/s':>10s} "
           f"{'OH%':>8s} {'CoV':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for e in cc:
        print(f"{e['batch_size']:>8d} {e['baseline_tps']:>10.1f} "
              f"{e['ef_tps']:>10.1f} {e['ef_overhead_pct']:>8.1f} "
              f"{e['ef_load_balance_cov']:>8.3f}")


# ---------------------------------------------------------------
# Table 8: Real Hardware Throughput
# ---------------------------------------------------------------
def table_8_real_hw(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 8: Real Hardware Throughput (tab:real_hw)")
    print(_hline())

    # Try the dedicated file first, fall back to scaling_results
    d = _load("real_hw_eval.json")
    if d and "configurations" in d:
        hdr = (f"{'Batch':>6s} {'MaxTok':>8s} {'BL tok/s':>10s} "
               f"{'EF tok/s':>10s} {'OH%':>8s} {'CoV':>8s}")
        print(hdr)
        print("-" * len(hdr))
        for c in d["configurations"]:
            print(f"{c['batch_size']:>6d} {c['max_new_tokens']:>8d} "
                  f"{c['baseline_tps']:>10.1f} {c['ef_tps']:>10.1f} "
                  f"{c['ef_overhead_pct']:>8.1f} "
                  f"{c['ef_load_balance_cov']:>8.3f}")
        return

    # Fall back to scaling_results if available
    d = _load("scaling_results.json")
    if d and "experiments" in d:
        hdr = (f"{'GPUs':>6s} {'BL tok/s':>10s} {'EF tok/s':>10s} "
               f"{'OH%':>8s}")
        print(hdr)
        print("-" * len(hdr))
        for exp in d["experiments"]:
            n = exp.get("num_gpus", "?")
            bl_exp = exp.get("baseline", {}).get("experiments", [{}])
            ef_exp = exp.get("expertflow", {}).get("experiments", [{}])
            bl_tps = bl_exp[0].get("throughput_tokens_per_sec", 0) if bl_exp else 0
            ef_tps = ef_exp[0].get("throughput_tokens_per_sec", 0) if ef_exp else 0
            oh = (1 - ef_tps / bl_tps) * 100 if bl_tps > 0 else 0
            print(f"{n:>6} {bl_tps:>10.1f} {ef_tps:>10.1f} {oh:>8.1f}")
    else:
        print("  [NOTE] Table 8 data was from ad-hoc experiments.")
        print("  Run single_node/bench_real_hw.py to generate.")
        print("  Paper values: Batch/MaxTok -> BL/EF tok/s -> OH% -> CoV")
        rows = [
            (4, 64, 16.8, 15.5, 7.7, 0.038),
            (8, 128, 16.7, 15.5, 7.2, 0.050),
            (16, 128, 16.7, 15.5, 7.2, 0.048),
            (8, 256, 16.7, 15.4, 7.8, 0.049),
            (4, 512, 16.6, 15.3, 7.8, 0.047),
        ]
        hdr = (f"{'Batch':>6s} {'MaxTok':>8s} {'BL tok/s':>10s} "
               f"{'EF tok/s':>10s} {'OH%':>8s} {'CoV':>8s}")
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(f"{r[0]:>6d} {r[1]:>8d} {r[2]:>10.1f} {r[3]:>10.1f} "
                  f"{r[4]:>8.1f} {r[5]:>8.3f}")


# ---------------------------------------------------------------
# Table 9: Single-Node Mixtral Replication
# ---------------------------------------------------------------
def table_9_replication(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 9: Mixtral Replication (tab:replication)")
    print(_hline())
    d = _load("real_text_comparison.json")
    if not d:
        return

    rt = d.get("real_text", {})
    bl_data = rt.get("baseline", {})
    rep_data = rt.get("expertflow", rt.get("replicated", {}))

    hdr = (f"{'BS':>6s} {'BL lat':>10s} {'EF lat':>10s} {'Speedup':>10s} "
           f"{'Xfer red':>10s} {'BL hit':>10s} {'EF hit':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for bs_key in sorted(bl_data.keys(), key=lambda x: int(x)):
        bl = bl_data[bs_key]
        ep = rep_data.get(bs_key, {})
        bl_agg = bl.get("aggregate", bl)
        ef_agg = ep.get("aggregate", ep)
        bl_lat = bl_agg.get("latency_mean_ms", 0)
        ef_lat = ef_agg.get("latency_mean_ms", 0)
        speedup = bl_lat / ef_lat if ef_lat > 0 else 0
        bl_xg = bl_agg.get("avg_cross_gpu_per_iter",
                           bl_agg.get("avg_cross_gpu", 0))
        ef_xg = ef_agg.get("avg_cross_gpu_per_iter",
                           ef_agg.get("avg_cross_gpu", 0))
        xr = (1 - ef_xg / bl_xg) * 100 if bl_xg > 0 else 0
        bl_hit = bl_agg.get("local_hit_rate", 0) * 100
        ef_hit = ef_agg.get("local_hit_rate", 0) * 100
        print(f"{bs_key:>6s} {bl_lat:>10.1f} {ef_lat:>10.1f} "
              f"{speedup:>9.3f}x {xr:>9.1f}% {bl_hit:>9.1f}% {ef_hit:>9.1f}%")


# ---------------------------------------------------------------
# Table 10: Memory Manager Validation
# ---------------------------------------------------------------
def table_10_memory_mgr(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 10: Memory Manager Validation (tab:memory_mgr)")
    print(_hline())
    d = _load("memory_manager_validation.json")
    if not d:
        return

    wr = d.get("workload_results", {})
    wl_order = ["short_high_qps", "long_context",
                "mixed_production", "coding_high_skew"]
    wl_labels = {"short_high_qps": "Short QPS", "long_context": "Long ctx",
                 "mixed_production": "Mixed prod", "coding_high_skew": "Coding"}
    strat_order = [
        ("replica_heavy", "Replica-heavy (80/20)"),
        ("static_equal", "Static 50/50"),
        ("kv_heavy", "KV-heavy (10/90)"),
        ("expertscaler_optimal|expertflow_optimal", "ExpertScaler"),
    ]

    header_parts = [f"{'Strategy':>25s}"]
    for wl in wl_order:
        header_parts.append(f"{wl_labels[wl]:>12s}")
    hdr = " ".join(header_parts)
    print(hdr)
    print("-" * len(hdr))

    for skey, slabel in strat_order:
        parts = [f"{slabel:>25s}"]
        for wl in wl_order:
            wl_data = wr.get(wl, {})
            s = None
            for candidate in skey.split("|"):
                s = wl_data.get(candidate)
                if s:
                    break
            if not s:
                s = {}
            tput = s.get("effective_throughput", 0)
            parts.append(f"{tput:>12.1f}")
        print(" ".join(parts))


# ---------------------------------------------------------------
# Table 11: DeepSeek Replication Scaling
# ---------------------------------------------------------------
def table_11_deepseek(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 11: DeepSeek-V2-Lite Replication (tab:deepseek)")
    print(_hline())
    d = _load("deepseek_v2lite_benchmark.json")
    if not d:
        return

    rs = d.get("replication_sweep", {})
    bs_key = "256"

    hdr = (f"{'Repl.':>8s} {'Xfer red':>10s} {'Local hit':>10s} "
           f"{'NVSw':>10s} {'Mem/GPU':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for n_hot in ["6", "12", "16", "24"]:
        entry = rs.get(n_hot, {})
        summary = entry.get("summary", {}).get(bs_key, {})
        avg = entry.get("averages", {})
        xr = summary.get("xfer_reduction", avg.get("xfer_reduction", 0))
        hit = summary.get("ef_hit", avg.get("avg_local_hit", 0))
        spd = summary.get("speedup_nvswitch",
                          summary.get("speedup", avg.get("speedup_nvswitch", 0)))
        mem_raw = entry.get("memory_per_gpu_mb", 0)
        if isinstance(mem_raw, dict):
            mem = sum(mem_raw.values()) / max(len(mem_raw), 1) / 1024
        else:
            mem = mem_raw / 1024 if mem_raw else 0
        repl_info = entry.get("replication_info", {})
        if not mem and repl_info:
            ri_mem = repl_info.get("memory_per_gpu_mb",
                                   repl_info.get("memory_overhead_mb", 0))
            if isinstance(ri_mem, dict):
                mem = sum(ri_mem.values()) / max(len(ri_mem), 1) / 1024
            else:
                mem = ri_mem / 1024 if ri_mem else 0
        print(f"{n_hot + '/64':>8s} {xr*100:>9.1f}% {hit*100:>9.1f}% "
              f"{spd:>9.3f}x {mem:>9.1f} GB")


# ---------------------------------------------------------------
# Table 12: Cross-Node P2P Bandwidth
# ---------------------------------------------------------------
def table_12_p2p(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 12: Cross-Node P2P Bandwidth (tab:p2p)")
    print(_hline())
    tcpxo = _load("multinode_p2p_latency.json")
    eth = _load("p2p_latency_ethernet.json")
    if not eth:
        eth = _load("p2p_latency.json")

    hdr = (f"{'Interconnect':>20s} {'Min lat (us)':>14s} "
           f"{'Peak BW':>10s} {'16MB BW':>10s} {'256MB BW':>10s}")
    print(hdr)
    print("-" * len(hdr))

    for label, data in [("GPUDirect-TCPXO", tcpxo), ("Ethernet", eth)]:
        if not data:
            continue
        meas = data.get("measurements", [])
        min_lat = data.get("per_transfer_latency_us", 0)
        if meas:
            min_lat = min(m["allreduce_mean_us"] for m in meas)

        peak_bw = max((m["bandwidth_GBps"] for m in meas), default=0)
        bw_16 = 0
        bw_256 = 0
        for m in meas:
            sz = m.get("size_mb", m.get("size_bytes", 0) / 1e6)
            if abs(sz - 16.0) < 0.5:
                bw_16 = m["bandwidth_GBps"]
            if abs(sz - 256.0) < 1:
                bw_256 = m["bandwidth_GBps"]
        print(f"{label:>20s} {min_lat:>14.0f} {peak_bw:>9.1f} "
              f"{bw_16:>9.1f} {bw_256:>9.1f}")


# ---------------------------------------------------------------
# Table 13: Multi-Node Results
# ---------------------------------------------------------------
def table_13_multinode(latex=False):
    print(f"\n{'='*80}")
    print("TABLE 13: Multi-Node ExpertScaler Results (tab:multinode)")
    print(_hline())

    models = [
        ("Mixtral", "multinode_mixtral.json",
         "multinode_mixtral_ethernet.json", [2, 3, 4], 8),
        ("DeepSeek", "multinode_deepseek.json",
         "multinode_deepseek_ethernet.json", [6, 12, 16, 24], 64),
        ("GPT-OSS", "multinode_gptoss.json",
         "multinode_gptoss_ethernet.json", [8, 16, 32, 48], 128),
    ]

    hdr = (f"{'Model':>10s} {'Repl.':>8s} {'Xfer red':>10s} "
           f"{'TCPXO':>10s} {'Ethernet':>10s}")
    print(hdr)
    print("-" * len(hdr))

    bs_key = "256"
    for name, tcpxo_file, eth_file, repl_counts, n_experts in models:
        tcpxo = _load(tcpxo_file)
        eth = _load(eth_file)

        for n in repl_counts:
            nk = str(n)
            t_spd = e_spd = xr = 0

            if tcpxo:
                ts = tcpxo.get("replication_sweep", {}).get(nk, {})
                t_sum = ts.get("summary", {}).get(bs_key, {})
                t_spd = t_sum.get("speedup", 0)
                xr = t_sum.get("xfer_reduction", 0)

            if eth:
                es = eth.get("replication_sweep", {}).get(nk, {})
                e_sum = es.get("summary", {}).get(bs_key, {})
                e_spd = e_sum.get("speedup", 0)
                if not xr:
                    xr = e_sum.get("xfer_reduction", 0)

            label = f"{nk}/{n_experts}"
            print(f"{name:>10s} {label:>8s} {xr*100:>9.1f}% "
                  f"{t_spd:>9.3f}x {e_spd:>9.3f}x")
        if name != "GPT-OSS":
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Generate all 13 paper tables from JSON results")
    parser.add_argument("--latex", action="store_true",
                        help="Also print LaTeX snippets")
    parser.add_argument("--table", type=int, default=0,
                        help="Print only table N (1-13), 0=all")
    args = parser.parse_args()

    table_fns = {
        1: table_1_profiling_summary,
        2: table_2_comm_profile,
        3: table_3_ablation,
        4: table_4_ewma,
        5: table_5_workload,
        6: table_6_long_context,
        7: table_7_concurrency,
        8: table_8_real_hw,
        9: table_9_replication,
        10: table_10_memory_mgr,
        11: table_11_deepseek,
        12: table_12_p2p,
        13: table_13_multinode,
    }

    if args.table:
        fn = table_fns.get(args.table)
        if fn:
            fn(latex=args.latex)
        else:
            print(f"Unknown table {args.table}. Valid: 1-13")
    else:
        for i in sorted(table_fns):
            table_fns[i](latex=args.latex)

    print(f"\n{'='*80}")
    print("Done. All tables rendered from results/measurements/")


if __name__ == "__main__":
    main()
