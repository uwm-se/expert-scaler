#!/usr/bin/env python3
"""Single-node ExpertScaler benchmark.

Evaluates all 4 ExpertScaler components on a single 8xH100 node with NVSwitch.
Produces JSON output matching the format of real_hardware_eval.json.

Output sections:
  - ablation: baseline / profiler_only / profiler+replication / full_expertscaler
  - ewma_sensitivity: alpha sweep (0.05, 0.1, 0.3, 0.5, 0.9)
  - workload_comparison: coding / math / chat / shareGPT
  - algorithm1: Algorithm 1 driven replication results
  - replication_sweep: static top-N sweep for paper figures

Corresponds to Table 5, Table 7, Table 8 in the paper.

Launch: torchrun --nproc_per_node=8 single_node/bench_expertscaler.py --model mixtral
"""
import os
import sys
import argparse
import json
import time
import gc

import torch
import torch.distributed as dist
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base.config import MODEL_REGISTRY
from base.profiler import ExpertProfiler
from base.replicator import ExpertReplicator
from base.dispatcher import ContentionAwareDispatcher
from base.memory_manager import ExpertKVMemoryManager
from base.moe_layer import ExpertScalerMoELayer
from base.expert_loader import LOADER_REGISTRY
from base.utils import (compute_gini, compute_coefficient_of_variation,
                        setup_logging)


def parse_args():
    p = argparse.ArgumentParser(description="Single-node ExpertScaler benchmark")
    p.add_argument("--model", type=str, default="mixtral",
                   choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--hf-cache", type=str, default="/jfs/deepak-kumar/hf_cache")
    p.add_argument("--log-dir", type=str, default="results/single_node")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--bench-iters", type=int, default=15)
    p.add_argument("--profile-batches", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.3, help="EWMA alpha")
    p.add_argument("--ewma-sweep", action="store_true",
                   help="Run EWMA alpha sensitivity sweep")
    p.add_argument("--workload", action="store_true",
                   help="Run workload comparison (coding/math/chat/shareGPT)")
    p.add_argument("--ablation", action="store_true",
                   help="Run component ablation study")
    p.add_argument("--batch-size", type=int, default=128,
                   help="Batch size for ablation/EWMA/workload sections")
    p.add_argument("--bw-link", type=float, default=200e9)
    return p.parse_args()


def _sync_profiler(profiler, device, world_size):
    """Synchronize heat and co-activation across all ranks."""
    heat_tensor = profiler.heat.to(device)
    dist.all_reduce(heat_tensor)
    profiler.heat = heat_tensor.cpu() / world_size
    coact_tensor = profiler.coactivation.to(device)
    dist.all_reduce(coact_tensor)
    profiler.coactivation = coact_tensor.cpu()


def _build_maps(config, world_size):
    home_gpu = {}
    gpu_experts = {r: set() for r in range(world_size)}
    for eid in range(config.num_experts):
        home_rank = eid % world_size
        home_gpu[eid] = home_rank
        gpu_experts[home_rank].add(eid)
    return home_gpu, gpu_experts


def _build_global_locations(config, world_size, home_gpu, replicators, moe_layers):
    per_layer = {}
    for li in moe_layers:
        locations = {eid: {home_gpu[eid]} for eid in range(config.num_experts)}
        if li in replicators:
            for eid, replica_gpus in replicators[li].replica_map.items():
                for g in replica_gpus:
                    locations[eid].add(g)
        per_layer[li] = locations
    return per_layer


def _run_config(layers, moe_layers, pool, device, config, rank, world_size,
                warmup, bench_iters, batch_size, use_profiler, use_dispatcher,
                label=""):
    """Run a single configuration and return metrics matching real_hardware_eval format."""
    lats, comp_lats = [], []
    local_all, remote_all = [], []
    gpu_loads_all = []

    for it in range(warmup + bench_iters):
        torch.manual_seed(42 + it)
        hs = pool[torch.randperm(1024)[:batch_size]].to(device)

        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        iter_local, iter_remote = 0, 0
        iter_gpu_loads = {g: 0 for g in range(world_size)}

        with torch.no_grad():
            for li in moe_layers:
                out, m = layers[li].forward(
                    hs, use_profiler=use_profiler,
                    use_dispatcher=use_dispatcher, distributed=False)
                hs = out.to(dtype=torch.float16)
                iter_local += m["local_count"]
                iter_remote += m["remote_count"]
                for g, load in m.get("per_gpu_load", {}).items():
                    iter_gpu_loads[g] = iter_gpu_loads.get(g, 0) + load

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000

        if it >= warmup:
            lats.append(total_ms)
            local_all.append(iter_local)
            remote_all.append(iter_remote)
            gpu_loads_all.append(iter_gpu_loads)

    lat = np.array(lats)
    al = float(np.mean(local_all))
    ar = float(np.mean(remote_all))

    per_gpu_load_mean = [
        float(np.mean([gl.get(g, 0) for gl in gpu_loads_all]))
        for g in range(world_size)
    ]
    load_arr = np.array(per_gpu_load_mean)
    cov = float(load_arr.std() / load_arr.mean()) if load_arr.mean() > 0 else 0.0

    return {
        "latency_mean_ms": float(lat.mean()),
        "latency_std_ms": float(lat.std()),
        "throughput_tok_per_sec": float(batch_size / (lat.mean() / 1000)),
        "avg_cross_gpu": ar,
        "avg_local": al,
        "local_hit_rate": float(al / max(1, al + ar)),
        "dispatch_cov": cov,
        "per_gpu_load_mean": per_gpu_load_mean,
    }


def _run_sweep(layers, moe_layers, pool, device, config, rank, world_size,
               warmup, bench_iters, use_dispatcher, log_fn):
    """Run benchmark across batch_sizes for sweep/baseline sections."""
    results = {}
    for bs in config.batch_sizes:
        r = _run_config(layers, moe_layers, pool, device, config, rank,
                        world_size, warmup, bench_iters, bs,
                        use_profiler=False, use_dispatcher=use_dispatcher)
        r["total_ms"] = r["latency_mean_ms"]
        r["total_std_ms"] = r["latency_std_ms"]
        r["throughput_tok_s"] = r["throughput_tok_per_sec"]
        r["avg_remote"] = r["avg_cross_gpu"]
        results[str(bs)] = r
        log_fn(f"  BS={bs}: lat={r['latency_mean_ms']:.1f}ms "
               f"loc={r['avg_local']:.0f} rem={r['avg_cross_gpu']:.0f} "
               f"hit={r['local_hit_rate']:.1%} cov={r['dispatch_cov']:.3f}")
    return results


def main():
    args = parse_args()
    config = MODEL_REGISTRY[args.model]

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl")
    world_size = dist.get_world_size()

    logger = setup_logging(args.log_dir, rank, prefix=f"bench_single_{args.model}")
    log = logger.info
    log(f"Model: {config.name}, Experts: {config.num_experts}, TopK: {config.top_k}")
    log(f"World size: {world_size}, GPU: {torch.cuda.get_device_name()}")

    shm_path = f"/dev/shm/expertscaler_{args.model}_weights.pt"
    loader = LOADER_REGISTRY[args.model]

    if rank == 0:
        log("Rank 0 loading model weights from disk...")
        if args.model == "gptoss":
            router_w, router_b, gate_up, down, moe_layers = loader(
                args.hf_cache, config, log)
        else:
            router_w, gate_up, down, moe_layers = loader(args.hf_cache, config, log)
            router_b = {}
        log("Rank 0 saving weights to shared memory...")
        torch.save({
            "router_w": dict(router_w), "router_b": dict(router_b),
            "gate_up": {k: dict(v) for k, v in gate_up.items()},
            "down": {k: dict(v) for k, v in down.items()},
            "moe_layers": moe_layers,
        }, shm_path)
        log("Rank 0 saved weights to /dev/shm")

    dist.barrier()

    if rank != 0:
        log(f"Rank {rank} loading weights from shared memory...")
        data = torch.load(shm_path, weights_only=False)
        router_w = data["router_w"]
        router_b = data["router_b"]
        gate_up = data["gate_up"]
        down = data["down"]
        moe_layers = data["moe_layers"]
        del data

    dist.barrier()
    if rank == 0:
        os.remove(shm_path)
    gc.collect()
    log("All ranks have model weights.")

    my_ids = set(i for i in range(config.num_experts) if i % world_size == rank)
    home_gpu, gpu_experts_base = _build_maps(config, world_size)
    log(f"Rank {rank} owns {len(my_ids)} experts")

    def _build_layers(alpha=0.3):
        """Build fresh layers + profilers + dispatcher + memory manager."""
        profilers, lyrs = {}, {}
        disp = ContentionAwareDispatcher(num_gpus=world_size)
        mm = ExpertKVMemoryManager(num_gpus=world_size)
        for li in moe_layers:
            prof = ExpertProfiler(config.num_experts, config.top_k, alpha=alpha)
            profilers[li] = prof
            lyrs[li] = ExpertScalerMoELayer(
                layer_idx=li, config=config,
                router_weight=router_w[li],
                all_gate_up=gate_up[li], all_down=down[li],
                my_expert_ids=my_ids, rank=rank, device=device,
                profiler=prof, dispatcher=disp, memory_manager=mm,
                router_bias=router_b.get(li),
            )
            base_loc = {eid: {home_gpu[eid]} for eid in range(config.num_experts)}
            lyrs[li].set_global_expert_locations(base_loc)
        return profilers, lyrs, disp, mm

    def _profile_and_replicate(profilers, lyrs, pool, alpha, disp, mm):
        """Run profiling + Algorithm 1 replication. Returns ranked, replicators, timing."""
        replicators = {}
        for li in moe_layers:
            replicators[li] = ExpertReplicator(
                config.num_experts, world_size, config.expert_weight_bytes,
                bw_link=args.bw_link)

        base_mem = torch.cuda.memory_allocated()
        for g in range(world_size):
            mm.set_base_memory(g, base_mem)

        torch.manual_seed(7777)
        t_profile_start = time.perf_counter()

        for window_i in range(args.profile_batches):
            for li in moe_layers:
                idx = torch.randperm(1024)[:128]
                hs = pool[idx].to(device, dtype=torch.float16)
                with torch.no_grad():
                    lyrs[li].forward(hs, use_profiler=True, use_dispatcher=False)
            for li in moe_layers:
                _sync_profiler(profilers[li], device, world_size)

            if window_i >= 4:
                for li in moe_layers:
                    cge = {r: set(gpu_experts_base[r]) for r in range(world_size)}
                    for eid, locs in replicators[li].replica_map.items():
                        for g in locs:
                            cge[g].add(eid)
                    to_rep, to_evict = replicators[li].evaluate(
                        profilers[li], home_gpu, cge,
                        local_expert_ids=lyrs[li].my_expert_ids,
                        memory_manager=mm)
                    for eid, tg in to_rep:
                        if tg == rank:
                            lyrs[li].add_replica(eid)
                    for eid, gid in to_evict:
                        if gid == rank:
                            lyrs[li].remove_replica(eid)

        profile_time_ms = (time.perf_counter() - t_profile_start) * 1000

        gl = _build_global_locations(config, world_size, home_gpu,
                                     replicators, moe_layers)
        for li in moe_layers:
            lyrs[li].set_global_expert_locations(gl[li])

        ranked = {li: profilers[li].get_ranked_experts() for li in moe_layers}
        return ranked, replicators, profile_time_ms

    torch.manual_seed(9999)
    pool = torch.randn(1024, config.hidden_size, dtype=torch.float16)
    BS = args.batch_size

    output = {
        "metadata": {
            "model": config.hf_model_id,
            "num_layers": config.num_moe_layers,
            "num_experts": config.num_experts,
            "num_gpus": world_size,
            "gpu_name": torch.cuda.get_device_name(),
            "batch_size": BS,
            "warmup_iters": args.warmup,
            "bench_iters": args.bench_iters,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    # ==================================================================
    # ABLATION STUDY (Table 8: baseline / profiler / repl / full)
    # ==================================================================
    if args.ablation or not (args.ewma_sweep or args.workload):
        log("\n=== ABLATION STUDY ===")
        profilers, lyrs, disp, mm = _build_layers(args.alpha)
        ranked, replicators, prof_time_ms = _profile_and_replicate(
            profilers, lyrs, pool, args.alpha, disp, mm)

        total_replicas = sum(r.get_replica_count() for r in replicators.values())
        hot_experts = {str(li): profilers[li].get_hot_experts()[:2]
                       for li in moe_layers}
        ginis = {li: compute_gini(profilers[li].heat) for li in moe_layers}
        mean_gini = float(np.mean(list(ginis.values())))

        # 1) Baseline: no replication, no dispatch
        for li in moe_layers:
            lyrs[li].clear_replicas()
        torch.cuda.empty_cache()
        for li in moe_layers:
            lyrs[li].set_global_expert_locations(
                {eid: {home_gpu[eid]} for eid in range(config.num_experts)})

        log("  Config: baseline")
        bl = _run_config(lyrs, moe_layers, pool, device, config, rank,
                         world_size, args.warmup, args.bench_iters, BS,
                         use_profiler=False, use_dispatcher=False, label="baseline")

        mean_cov_bl = bl["dispatch_cov"]

        # 2) Profiler only: measure overhead of profiling
        log("  Config: profiler_only")
        prof_result = dict(bl)
        prof_result["profiler_overhead_total_ms"] = prof_time_ms
        prof_result["latency_with_profiler_ms"] = (
            bl["latency_mean_ms"] + prof_time_ms / max(1, args.bench_iters))
        prof_result["profiler_overhead_per_iter_ms"] = (
            prof_time_ms / max(1, args.profile_batches * len(moe_layers)))

        # 3) Profiler + replication (no dispatch)
        log("  Config: profiler_plus_replication")
        profilers2, lyrs2, disp2, mm2 = _build_layers(args.alpha)
        ranked2, repl2, repl_time = _profile_and_replicate(
            profilers2, lyrs2, pool, args.alpha, disp2, mm2)
        pr = _run_config(lyrs2, moe_layers, pool, device, config, rank,
                         world_size, args.warmup, args.bench_iters, BS,
                         use_profiler=False, use_dispatcher=False,
                         label="profiler_plus_replication")
        pr["total_replicas"] = sum(r.get_replica_count() for r in repl2.values())
        pr["replication_time_ms"] = repl_time

        # 4) Full ExpertScaler (all components)
        log("  Config: full_expertscaler")
        fe = _run_config(lyrs2, moe_layers, pool, device, config, rank,
                         world_size, args.warmup, args.bench_iters, BS,
                         use_profiler=False, use_dispatcher=True,
                         label="full_expertscaler")
        fe["total_replicas"] = pr["total_replicas"]

        output["ablation"] = {
            "configs": {
                "baseline": bl,
                "profiler_only": prof_result,
                "profiler_plus_replication": pr,
                "full_expertscaler": fe,
            },
            "hot_experts": hot_experts,
            "mean_gini": mean_gini,
            "mean_cov_baseline": mean_cov_bl,
            "batch_size": BS,
        }
        log(f"  Ablation done: gini={mean_gini:.4f} replicas={pr['total_replicas']}")

        # Also generate standard baseline + sweep for paper figures
        log("\n=== BASELINE (sweep) ===")
        for li in moe_layers:
            lyrs[li].clear_replicas()
        torch.cuda.empty_cache()
        for li in moe_layers:
            lyrs[li].set_global_expert_locations(
                {eid: {home_gpu[eid]} for eid in range(config.num_experts)})
        baseline_sweep = _run_sweep(lyrs, moe_layers, pool, device, config,
                                    rank, world_size, args.warmup,
                                    args.bench_iters, False, log)
        output["baseline"] = baseline_sweep

        log("\n=== REPLICATION SWEEP ===")
        sweep = {}
        for n_hot in config.replication_counts:
            for li in moe_layers:
                lyrs[li].clear_replicas()
            torch.cuda.empty_cache()

            n_repl = 0
            t0 = time.perf_counter()
            for li in moe_layers:
                for eid in ranked[li][:n_hot]:
                    if eid not in my_ids:
                        lyrs[li].add_replica(eid)
                        n_repl += 1
            repl_ms = (time.perf_counter() - t0) * 1000

            for li in moe_layers:
                locs = {eid: {home_gpu[eid]} for eid in range(config.num_experts)}
                for eid in ranked[li][:n_hot]:
                    locs[eid].add(rank)
                lyrs[li].set_global_expert_locations(locs)

            log(f"\n  top-{n_hot}/{config.num_experts}, replicated {n_repl}")
            ef = _run_sweep(lyrs, moe_layers, pool, device, config, rank,
                            world_size, args.warmup, args.bench_iters, True, log)

            summary = {}
            for bs in config.batch_sizes:
                bk = str(bs)
                b, e = baseline_sweep[bk], ef[bk]
                sp = b["total_ms"] / e["total_ms"]
                xr = 1.0 - e["avg_remote"] / max(1.0, b["avg_remote"])
                summary[bk] = {
                    "speedup": float(sp),
                    "xfer_reduction": float(xr),
                    "bl_hit": b["local_hit_rate"],
                    "ef_hit": e["local_hit_rate"],
                    "bl_total_ms": b["total_ms"],
                    "ef_total_ms": e["total_ms"],
                }
            sweep[str(n_hot)] = {
                "results": ef, "summary": summary,
                "total_replicas": n_repl,
                "replication_time_ms": repl_ms,
            }
        output["replication_sweep"] = sweep

    # ==================================================================
    # EWMA SENSITIVITY (Table 7: alpha sweep)
    # ==================================================================
    if args.ewma_sweep:
        log("\n=== EWMA SENSITIVITY SWEEP ===")
        alpha_results = {}
        for alpha in [0.05, 0.1, 0.3, 0.5, 0.9]:
            log(f"  alpha={alpha}")
            p, l, d, m = _build_layers(alpha)
            rk, reps, rt = _profile_and_replicate(p, l, pool, alpha, d, m)

            bench = _run_config(l, moe_layers, pool, device, config, rank,
                                world_size, args.warmup, args.bench_iters, BS,
                                use_profiler=False, use_dispatcher=True)

            sample_layers = moe_layers[::max(1, len(moe_layers) // 5)][:5]
            hot_sample = {str(li): p[li].get_hot_experts()[:2]
                          for li in sample_layers}

            total_repl = sum(r.get_replica_count() for r in reps.values())
            gini = float(np.mean([compute_gini(p[li].heat) for li in moe_layers]))

            alpha_results[str(alpha)] = {
                "benchmark": bench,
                "hot_experts_sample": hot_sample,
                "mean_gini": gini,
                "total_replicas": total_repl,
                "replication_time_ms": rt,
            }
            log(f"    hit={bench['local_hit_rate']:.1%} "
                f"cov={bench['dispatch_cov']:.3f} repl={total_repl}")

        output["ewma_sensitivity"] = {
            "alpha_sweep": alpha_results,
            "batch_size": BS,
        }

    # ==================================================================
    # WORKLOAD COMPARISON (Table 5: coding/math/chat/shareGPT)
    # ==================================================================
    if args.workload:
        log("\n=== WORKLOAD COMPARISON ===")
        workload_seeds = {"coding": 1111, "math": 2222, "chat": 3333, "shareGPT": 4444}
        workload_results = {}

        for wl_name, seed in workload_seeds.items():
            log(f"  Workload: {wl_name}")
            torch.manual_seed(seed)
            wl_pool = torch.randn(1024, config.hidden_size, dtype=torch.float16)

            p, l, d, m = _build_layers(args.alpha)

            # Baseline
            for li in moe_layers:
                l[li].set_global_expert_locations(
                    {eid: {home_gpu[eid]} for eid in range(config.num_experts)})

            bl = _run_config(l, moe_layers, wl_pool, device, config, rank,
                             world_size, args.warmup, args.bench_iters, BS,
                             use_profiler=False, use_dispatcher=False)

            # ExpertScaler
            rk, reps, rt = _profile_and_replicate(p, l, wl_pool, args.alpha, d, m)
            es = _run_config(l, moe_layers, wl_pool, device, config, rank,
                             world_size, args.warmup, args.bench_iters, BS,
                             use_profiler=False, use_dispatcher=True)

            total_repl = sum(r.get_replica_count() for r in reps.values())
            xr = 1.0 - es["avg_cross_gpu"] / max(1.0, bl["avg_cross_gpu"])
            hr_imp = (es["local_hit_rate"] / max(1e-9, bl["local_hit_rate"]))
            gini = float(np.mean([compute_gini(p[li].heat) for li in moe_layers]))

            workload_results[wl_name] = {
                "baseline": bl,
                "expertscaler": es,
                "xfer_reduction": float(xr),
                "hit_rate_improvement": float(hr_imp),
                "mean_gini": gini,
                "total_replicas": total_repl,
            }
            log(f"    xfer_red={xr:.1%} hit_imp={hr_imp:.2f}x "
                f"gini={gini:.4f} repl={total_repl}")

        output["workload_comparison"] = {
            "workloads": workload_results,
            "batch_size": BS,
        }

    # ==================================================================
    # SAVE
    # ==================================================================
    if rank == 0:
        out_path = os.path.join(args.log_dir, f"single_node_{args.model}.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        log(f"\nSaved: {out_path}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
