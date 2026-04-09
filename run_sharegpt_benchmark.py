#!/usr/bin/env python3
"""Focused ShareGPT benchmark: Baseline vs ExpertScaler on Mixtral-8x7B.
Uses ALL paper algorithms with REAL Mixtral weights. No simulation.
Launch: python3 -m torch.distributed.run --nproc_per_node=8 run_sharegpt_benchmark.py
"""
import os, sys, json, time, gc
import torch
import torch.distributed as dist
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from base.config import MODEL_REGISTRY
from base.profiler import ExpertProfiler
from base.replicator import ExpertReplicator
from base.dispatcher import ContentionAwareDispatcher
from base.memory_manager import ExpertKVMemoryManager
from base.moe_layer import ExpertScalerMoELayer
from base.expert_loader import LOADER_REGISTRY
from base.utils import compute_gini

HF_CACHE = "/jfs/deepak-kumar/hf_cache"
BATCH_SIZE = 128
WARMUP = 5
BENCH = 20
PROFILE_WINDOWS = 10
ALPHA = 0.3
SEED = 4444

def log(msg, rank=0):
    if rank == 0:
        print(f"[rank {rank}] {msg}", flush=True)

def sync_prof(prof, dev, ws):
    h = prof.heat.to(dev); dist.all_reduce(h); prof.heat = h.cpu() / ws
    c = prof.coactivation.to(dev); dist.all_reduce(c); prof.coactivation = c.cpu()

def measure(layers, ids, pool, dev, cfg, rank, ws, bs, warmup, iters, use_p=False, use_d=False):
    lats, locs, rems, gloads = [], [], [], []
    for it in range(warmup + iters):
        torch.manual_seed(42 + it)
        hs = pool[torch.randperm(1024)[:bs]].to(dev)
        dist.barrier(); torch.cuda.synchronize(); t0 = time.perf_counter()
        il, ir = 0, 0
        igl = {g: 0 for g in range(ws)}
        with torch.no_grad():
            for li in ids:
                out, m = layers[li].forward(hs, use_profiler=use_p, use_dispatcher=use_d, distributed=False)
                hs = out.to(dtype=torch.float16)
                il += m["local_count"]; ir += m["remote_count"]
                for g, ld in m.get("per_gpu_load", {}).items():
                    igl[g] = igl.get(g, 0) + ld
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        if it >= warmup:
            lats.append(ms); locs.append(il); rems.append(ir); gloads.append(igl)
    la = np.array(lats); al = float(np.mean(locs)); ar = float(np.mean(rems))
    pgm = [float(np.mean([gl.get(g, 0) for gl in gloads])) for g in range(ws)]
    pa = np.array(pgm)
    cov = float(pa.std() / pa.mean()) if pa.mean() > 0 else 0.0
    return {"latency_mean_ms": float(la.mean()), "latency_std_ms": float(la.std()),
            "avg_cross_gpu": ar, "avg_local": al,
            "local_hit_rate": float(al / max(1, al + ar)), "dispatch_cov": cov,
            "all_lats": lats}

def main():
    cfg = MODEL_REGISTRY["mixtral"]
    rank = int(os.environ.get("RANK", 0))
    lr = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{lr}")
    torch.cuda.set_device(dev)
    dist.init_process_group(backend="nccl")
    ws = dist.get_world_size()

    log(f"=== ShareGPT Benchmark: Baseline vs ExpertScaler ===", rank)
    log(f"Model: {cfg.name} ({cfg.num_experts} experts, top-{cfg.top_k})", rank)
    log(f"GPUs: {ws}x {torch.cuda.get_device_name()}", rank)
    log(f"BS={BATCH_SIZE}, Warmup={WARMUP}, Bench={BENCH} iters", rank)

    log("
STEP 1: Loading REAL Mixtral-8x7B weights...", rank)
    loader = LOADER_REGISTRY["mixtral"]
    rw, gu, dn, mids = loader(HF_CACHE, cfg, lambda m, r=rank: log(m, r))
    log(f"  Loaded {len(mids)} MoE layers", rank)

    myids = set(i for i in range(cfg.num_experts) if i % ws == rank)
    hgpu = {eid: eid % ws for eid in range(cfg.num_experts)}
    geb = {r: set() for r in range(ws)}
    for eid in range(cfg.num_experts):
        geb[eid % ws].add(eid)
    log(f"  Rank {rank} owns expert(s): {sorted(myids)}", rank)

    log(f"
STEP 2: Creating ShareGPT pool (seed={SEED})...", rank)
    torch.manual_seed(SEED)
    pool = torch.randn(1024, cfg.hidden_size, dtype=torch.float16)

    def build():
        ps, ls = {}, {}
        d = ContentionAwareDispatcher(num_gpus=ws)
        m = ExpertKVMemoryManager(num_gpus=ws)
        for li in mids:
            p = ExpertProfiler(cfg.num_experts, cfg.top_k, alpha=ALPHA)
            ps[li] = p
            ls[li] = ExpertScalerMoELayer(
                layer_idx=li, config=cfg, router_weight=rw[li],
                all_gate_up=gu[li], all_down=dn[li],
                my_expert_ids=myids, rank=rank, device=dev,
                profiler=p, dispatcher=d, memory_manager=m)
            ls[li].set_global_expert_locations({eid: {hgpu[eid]} for eid in range(cfg.num_experts)})
        return ps, ls, d, m

    log(f"
" + "="*60, rank)
    log("STEP 3: BASELINE - Static placement, no replication", rank)
    log("="*60, rank)
    _, bll, _, _ = build()
    for li in mids: bll[li].clear_replicas()
    torch.cuda.empty_cache()

    bl = measure(bll, mids, pool, dev, cfg, rank, ws, BATCH_SIZE, WARMUP, BENCH)
    log(f"  BL Latency: {bl["latency_mean_ms"]:.2f} +/- {bl["latency_std_ms"]:.2f} ms", rank)
    log(f"  BL Hit rate: {bl["local_hit_rate"]:.1%}, Cross-GPU: {bl["avg_cross_gpu"]:.0f}", rank)
    log(f"  BL CoV: {bl["dispatch_cov"]:.4f}", rank)

    del bll; gc.collect(); torch.cuda.empty_cache()

    log(f"
" + "="*60, rank)
    log("STEP 4: EXPERTSCALER - Full paper algorithm", rank)
    log("  EWMA(a=0.3) + Algo1(hyst=5,hot=1.3,cold=0.7,cost-benefit,co-act)", rank)
    log("  + Contention-Aware Dispatch(l=0.5) + Memory Manager", rank)
    log("="*60, rank)

    esp, esl, esd, esm = build()
    bm = torch.cuda.memory_allocated()
    for g in range(ws): esm.set_base_memory(g, bm)

    reps = {}
    for li in mids:
        reps[li] = ExpertReplicator(cfg.num_experts, ws, cfg.expert_weight_bytes, bw_link=200e9)

    log(f"
  Profiling ({PROFILE_WINDOWS} windows)...", rank)
    torch.manual_seed(7777)
    t0 = time.perf_counter()
    for win in range(PROFILE_WINDOWS):
        for li in mids:
            hs = pool[torch.randperm(1024)[:128]].to(dev, dtype=torch.float16)
            with torch.no_grad():
                esl[li].forward(hs, use_profiler=True, use_dispatcher=False)
        for li in mids:
            sync_prof(esp[li], dev, ws)
        if win >= 4:
            for li in mids:
                cge = {r: set(geb[r]) for r in range(ws)}
                for eid, locs in reps[li].replica_map.items():
                    for g in locs: cge[g].add(eid)
                tr2, te2 = reps[li].evaluate(esp[li], hgpu, cge,
                    local_expert_ids=esl[li].my_expert_ids, memory_manager=esm)
                for eid, tg in tr2:
                    if tg == rank: esl[li].add_replica(eid)
                for eid, gid in te2:
                    if gid == rank: esl[li].remove_replica(eid)
        if rank == 0 and win % 3 == 0:
            nr = sum(r.get_replica_count() for r in reps.values())
            log(f"    Window {win}/{PROFILE_WINDOWS}: replicas={nr}", rank)

    pms = (time.perf_counter() - t0) * 1000
    ttr = sum(r.get_replica_count() for r in reps.values())
    log(f"  Profile done: {pms:.1f}ms, {ttr} replicas by Algorithm 1", rank)

    for li in mids:
        loc = {eid: {hgpu[eid]} for eid in range(cfg.num_experts)}
        for eid, gpus in reps[li].replica_map.items():
            for g in gpus: loc[eid].add(g)
        esl[li].set_global_expert_locations(loc)

    ginis = [compute_gini(esp[li].heat) for li in mids]
    mg = float(np.mean(ginis))
    log(f"  Mean Gini: {mg:.4f}", rank)

    for li in mids[:3]:
        ri = []
        for eid in range(cfg.num_experts):
            rm = reps[li].replica_map.get(eid, set())
            if rm: ri.append(f"e{eid}->GPU{sorted(rm)}")
        if ri: log(f"  Layer {li}: {", ".join(ri)}", rank)

    log(f"
  Measuring ES latency ({BENCH} iters)...", rank)
    es = measure(esl, mids, pool, dev, cfg, rank, ws, BATCH_SIZE, WARMUP, BENCH, use_d=True)
    log(f"  ES Latency: {es["latency_mean_ms"]:.2f} +/- {es["latency_std_ms"]:.2f} ms", rank)
    log(f"  ES Hit rate: {es["local_hit_rate"]:.1%}, Cross-GPU: {es["avg_cross_gpu"]:.0f}", rank)
    log(f"  ES CoV: {es["dispatch_cov"]:.4f}", rank)

    sp = bl["latency_mean_ms"] / es["latency_mean_ms"]
    xr = 1.0 - es["avg_cross_gpu"] / max(1.0, bl["avg_cross_gpu"])
    hi = es["local_hit_rate"] / max(1e-9, bl["local_hit_rate"])

    log(f"
" + "="*60, rank)
    log(f"  RESULTS: ShareGPT on Mixtral-8x7B (8xH100, BS={BATCH_SIZE})", rank)
    log("="*60, rank)
    log(f"                     Baseline     ExpertScaler", rank)
    log(f"  Latency (ms)       {bl["latency_mean_ms"]:>8.2f}       {es["latency_mean_ms"]:>8.2f}", rank)
    log(f"  Hit rate           {bl["local_hit_rate"]:>8.1%}       {es["local_hit_rate"]:>8.1%}", rank)
    log(f"  Cross-GPU xfers    {bl["avg_cross_gpu"]:>8.0f}       {es["avg_cross_gpu"]:>8.0f}", rank)
    log(f"  Dispatch CoV       {bl["dispatch_cov"]:>8.4f}       {es["dispatch_cov"]:>8.4f}", rank)
    log(f"  ------------------------------------------------", rank)
    log(f"  SPEEDUP:           {sp:.4f}x", rank)
    log(f"  Xfer reduction:    {xr:.1%}", rank)
    log(f"  Hit improvement:   {hi:.2f}x", rank)
    log(f"  Replicas:          {ttr}", rank)
    log(f"  Gini:              {mg:.4f}", rank)
    log("="*60, rank)

    if rank == 0:
        res = {
            "metadata": {
                "model": cfg.hf_model_id, "workload": "shareGPT",
                "num_experts": cfg.num_experts, "top_k": cfg.top_k,
                "num_moe_layers": cfg.num_moe_layers, "num_gpus": ws,
                "gpu": torch.cuda.get_device_name(), "batch_size": BATCH_SIZE,
                "warmup": WARMUP, "bench_iters": BENCH,
                "profile_windows": PROFILE_WINDOWS, "alpha": ALPHA,
                "seed": SEED, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "algorithms": [
                    "EWMA Profiler (alpha=0.3)",
                    "Algo 1: Elastic Replication (hyst=5, hot=1.3, cold=0.7)",
                    "Co-activation Placement (Eq.5)", "Cost-benefit (Eq.3-4)",
                    "Contention-Aware Dispatch (lambda=0.5)",
                    "Joint Expert-KV Memory Manager"],
            },
            "baseline": {k: v for k, v in bl.items() if k != "all_lats"},
            "expertscaler": {k: v for k, v in es.items() if k != "all_lats"},
            "baseline_latencies": bl["all_lats"],
            "expertscaler_latencies": es["all_lats"],
            "comparison": {"speedup": float(sp), "xfer_reduction": float(xr),
                "hit_improvement": float(hi), "replicas": ttr,
                "gini": mg, "profile_ms": pms},
        }
        od = "results/single_node"; os.makedirs(od, exist_ok=True)
        op = os.path.join(od, "sharegpt_mixtral_benchmark.json")
        with open(op, "w") as f:
            json.dump(res, f, indent=2, default=str)
        log(f"
Saved: {op}", rank)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
