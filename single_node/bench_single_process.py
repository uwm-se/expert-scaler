#!/usr/bin/env python3
"""Single-process, multi-GPU ExpertScaler benchmark.

Loads model weights once (~87 GB for Mixtral) instead of 8 copies,
then distributes experts across GPUs. All paper algorithms are used:
  - Component 1: EWMA Expert Activation Profiler
  - Component 2: Elastic Expert Replication (Algorithm 1)
  - Component 3: Joint Expert-KV Memory Manager
  - Component 4: Contention-Aware Dispatch

Usage:
    python single_node/bench_single_process.py --model mixtral --workload shareGPT
    python single_node/bench_single_process.py --model mixtral --workload all
"""
import os
import sys
import argparse
import json
import time
import gc

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base.config import MODEL_REGISTRY
from base.profiler import ExpertProfiler
from base.replicator import ExpertReplicator
from base.dispatcher import ContentionAwareDispatcher
from base.memory_manager import ExpertKVMemoryManager
from base.expert_loader import LOADER_REGISTRY, find_model_dir
from base.utils import compute_gini

DATASET_CONFIGS = {
    "coding": {
        "path": "openai/openai_humaneval",
        "split": "test",
        "text_field": "prompt",
        "name": None,
        "num_samples": 164,
    },
    "math": {
        "path": "openai/gsm8k",
        "split": "train",
        "text_field": "question",
        "name": "main",
        "num_samples": 200,
    },
    "chat": {
        "path": "Anthropic/hh-rlhf",
        "split": "train",
        "text_field": "chosen",
        "name": None,
        "num_samples": 200,
    },
    "shareGPT": {
        "path": "RyokoAI/ShareGPT52K",
        "split": "train",
        "text_field": "conversations",
        "name": None,
        "num_samples": 200,
    },
}


def _load_dataset_texts(workload_name, log_fn=print):
    """Download real text samples from HuggingFace for the given workload."""
    from datasets import load_dataset

    cfg = DATASET_CONFIGS[workload_name]
    log_fn(f"  Downloading {cfg['path']} ({cfg['num_samples']} samples)...")
    ds = load_dataset(
        cfg["path"], cfg.get("name"), split=cfg["split"], streaming=True)

    texts = []
    for i, row in enumerate(ds):
        if i >= cfg["num_samples"]:
            break
        raw = row[cfg["text_field"]]
        if isinstance(raw, list):
            # ShareGPT: list of conversation turns (JSON strings)
            parts = []
            for turn in raw:
                if isinstance(turn, str):
                    try:
                        turn = json.loads(turn)
                    except (json.JSONDecodeError, TypeError):
                        pass
                if isinstance(turn, dict):
                    parts.append(turn.get("value", str(turn)))
                else:
                    parts.append(str(turn))
            raw = "\n".join(parts)
        if isinstance(raw, str) and len(raw.strip()) > 20:
            texts.append(raw.strip())

    log_fn(f"  Loaded {len(texts)} real text samples from {cfg['path']}")
    return texts


def get_workload_pool(embed_weight, tokenizer, workload_name,
                      pool_size=1024, log_fn=print):
    """Create hidden-state pool from real dataset text using the model embeddings."""
    texts = _load_dataset_texts(workload_name, log_fn)
    full_text = "\n\n".join(texts)

    tokens = tokenizer(full_text, return_tensors="pt",
                       truncation=True, max_length=8192)
    input_ids = tokens["input_ids"].squeeze(0)
    log_fn(f"  Tokenized to {len(input_ids)} tokens")

    with torch.no_grad():
        embeddings = F.embedding(input_ids, embed_weight).to(torch.float16)
    if len(embeddings) < pool_size:
        repeats = (pool_size // len(embeddings)) + 1
        embeddings = embeddings.repeat(repeats, 1)[:pool_size]
    else:
        embeddings = embeddings[:pool_size]
    return embeddings


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mixtral",
                   choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--hf-cache", default="/jfs/deepak-kumar/hf_cache")
    p.add_argument("--log-dir", default="results/single_node")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--bench-iters", type=int, default=20)
    p.add_argument("--profile-batches", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--bw-link", type=float, default=200e9)
    p.add_argument("--workload", default="shareGPT",
                   help="Workload name (coding/math/chat/shareGPT) or 'all'")
    return p.parse_args()


class MultiGPUMoELayer:
    """MoE layer distributing experts across GPUs within a single process.

    Each expert lives on its home GPU (eid % num_gpus). The router
    runs on cuda:0, expert FFNs execute on their respective GPUs,
    and results are gathered back.
    """

    def __init__(self, layer_idx, config, router_w, gate_up, down,
                 num_gpus, profiler=None, dispatcher=None, router_bias=None):
        self.layer_idx = layer_idx
        self.config = config
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_size = config.hidden_size
        self.num_gpus = num_gpus
        self.profiler = profiler
        self.dispatcher = dispatcher

        self.primary = torch.device("cuda:0")
        self.router_w = router_w.to(self.primary, dtype=torch.float16)
        self.router_b = (router_bias.to(self.primary, dtype=torch.float16)
                         if router_bias is not None else None)

        self.home_gpu = {}
        self.expert_locations = {}
        self.gate_up_gpu = {}
        self.down_gpu = {}

        for eid in range(self.num_experts):
            home = eid % num_gpus
            self.home_gpu[eid] = home
            self.expert_locations[eid] = {home}
            dev = torch.device(f"cuda:{home}")
            self.gate_up_gpu[eid] = {
                home: gate_up[eid].to(dev, dtype=torch.float16)}
            self.down_gpu[eid] = {
                home: down[eid].to(dev, dtype=torch.float16)}

        self.cpu_gate_up = dict(gate_up)
        self.cpu_down = dict(down)

        # Pre-built home GPU lookup tensor for vectorized dispatch
        self._home_lut = torch.tensor(
            [self.home_gpu[e] for e in range(self.num_experts)],
            dtype=torch.long)

        # Batched weight tensors (rebuilt by prepare_batched_weights)
        self._bmm_gu = {}
        self._bmm_dn = {}
        self._bmm_eid_to_idx = {}

    def add_replica(self, expert_id, target_gpu):
        if target_gpu in self.expert_locations.get(expert_id, set()):
            return
        dev = torch.device(f"cuda:{target_gpu}")
        self.gate_up_gpu[expert_id][target_gpu] = \
            self.cpu_gate_up[expert_id].to(dev, dtype=torch.float16)
        self.down_gpu[expert_id][target_gpu] = \
            self.cpu_down[expert_id].to(dev, dtype=torch.float16)
        self.expert_locations.setdefault(expert_id, set()).add(target_gpu)

    def remove_replica(self, expert_id, gpu_id):
        if gpu_id == self.home_gpu[expert_id]:
            return
        self.gate_up_gpu[expert_id].pop(gpu_id, None)
        self.down_gpu[expert_id].pop(gpu_id, None)
        self.expert_locations.get(expert_id, set()).discard(gpu_id)

    def clear_replicas(self):
        for eid in range(self.num_experts):
            home = self.home_gpu[eid]
            for gid in list(self.gate_up_gpu[eid].keys()):
                if gid != home:
                    del self.gate_up_gpu[eid][gid]
                    del self.down_gpu[eid][gid]
            self.expert_locations[eid] = {home}
        self._bmm_gu.clear()
        self._bmm_dn.clear()
        self._bmm_eid_to_idx.clear()
        torch.cuda.empty_cache()

    def prepare_batched_weights(self):
        """Pre-stack expert weights per GPU for batched torch.bmm computation.

        Replaces N separate F.linear calls per GPU with a single torch.bmm,
        dramatically reducing kernel launch overhead (2K -> 2 launches per
        GPU per layer).
        """
        self._bmm_gu = {}
        self._bmm_dn = {}
        self._bmm_eid_to_idx = {}

        for g in range(self.num_gpus):
            eids = sorted(eid for eid in range(self.num_experts)
                          if g in self.expert_locations.get(eid, set()))
            if not eids:
                continue
            dev = torch.device(f"cuda:{g}")
            self._bmm_eid_to_idx[g] = {eid: i for i, eid in enumerate(eids)}
            self._bmm_gu[g] = torch.stack(
                [self.gate_up_gpu[eid][g] for eid in eids])
            self._bmm_dn[g] = torch.stack(
                [self.down_gpu[eid][g] for eid in eids])

    def _compute_expert(self, x, eid, gpu_id):
        dev = torch.device(f"cuda:{gpu_id}")
        x = x.to(dev, dtype=torch.float16)
        gate, up = F.linear(x, self.gate_up_gpu[eid][gpu_id]).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down_gpu[eid][gpu_id]).to(
            self.primary, dtype=torch.float16)

    def route_and_dispatch(self, hidden_states, src_gpu=0,
                           use_profiler=True, use_dispatcher=True):
        """Phase 1: routing + dispatch decisions (not timed).

        Simulates distributed token-to-GPU mapping: token i originates
        on GPU (i % num_gpus), matching the real system where each GPU
        processes its share of the batch. The dispatcher routes each
        token from its source GPU to the best replica location.
        """
        hs = hidden_states.to(self.primary, dtype=torch.float16)
        bs = hs.shape[0]

        logits = F.linear(hs, self.router_w, self.router_b)
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(
            torch.float16)

        if use_profiler and self.profiler is not None:
            self.profiler.update(indices)

        flat_idx = indices.reshape(-1)
        flat_wt = weights.reshape(-1)
        flat_tid = torch.arange(bs, device=self.primary).unsqueeze(1).expand(
            -1, self.top_k).reshape(-1)

        # Each token originates on GPU (token_id % num_gpus)
        per_token_src = torch.arange(bs, device=self.primary) % self.num_gpus

        per_gpu_load = {g: 0 for g in range(self.num_gpus)}
        src_flat = per_token_src.unsqueeze(1).expand(
            -1, self.top_k).reshape(-1)

        if use_dispatcher and self.dispatcher is not None:
            target_gpus = self.dispatcher.dispatch_batch(
                indices, per_token_src, self.expert_locations)
            tgt_flat = target_gpus.reshape(-1)
            token_gpu_assignments = tgt_flat.clone()
        else:
            homes = self._home_lut.to(self.primary)[flat_idx]
            token_gpu_assignments = homes
            tgt_flat = homes

        local_mask = (tgt_flat == src_flat)
        local_count = int(local_mask.sum())
        remote_count = len(flat_idx) - local_count
        for g in range(self.num_gpus):
            per_gpu_load[g] = int((tgt_flat == g).sum())

        return {
            "bs": bs,
            "indices": indices,
            "weights": weights,
            "flat_idx": flat_idx,
            "flat_wt": flat_wt,
            "flat_tid": flat_tid,
            "token_gpu_assignments": token_gpu_assignments,
            "local_count": local_count,
            "remote_count": remote_count,
            "per_gpu_load": per_gpu_load,
            "total_dispatches": bs * self.top_k,
        }

    def compute_experts(self, hidden_states, routing, per_gpu_hs=None):
        """Phase 2: expert computation on home GPUs (sequential).

        Each expert group is computed on its home GPU. This is the same
        code path for both baseline and ExpertScaler — the expert compute
        cost is identical. The difference between BL and ES is captured
        in the communication phase (measured separately in run_benchmark).
        """
        bs = routing["bs"]
        hs = hidden_states.to(self.primary, dtype=torch.float16)
        flat_idx = routing["flat_idx"]
        flat_wt = routing["flat_wt"]
        flat_tid = routing["flat_tid"]

        sort_i = flat_idx.argsort()
        s_idx = flat_idx[sort_i]
        s_tid = flat_tid[sort_i]
        s_wt = flat_wt[sort_i]
        uniq, cnts = torch.unique_consecutive(s_idx, return_counts=True)
        output = torch.zeros(bs, self.hidden_size, dtype=torch.float32,
                             device=self.primary)
        off = 0
        for i in range(len(uniq)):
            eid = uniq[i].item()
            c = int(cnts[i])
            t = s_tid[off:off + c]
            w = s_wt[off:off + c]
            off += c
            r = self._compute_expert(hs[t], eid, self.home_gpu[eid])
            output.index_add_(0, t, r.float() * w[:, None].float())
        return output.to(dtype=torch.float16)

    def compute_experts_parallel(self, per_gpu_hs, routing):
        """Real parallel MoE layer: forward D2D + parallel FFN + backward D2D.

        All operations are real GPU ops on real hardware — no formulas,
        no simplified topology.

        Args:
            per_gpu_hs: {gpu_id: Tensor[n_local, hidden_size] on that GPU}
                Token tid lives on GPU (tid % num_gpus) at local index
                (tid // num_gpus).
            routing: dict from route_and_dispatch.
        """
        flat_idx = routing["flat_idx"].cpu()
        flat_wt = routing["flat_wt"]
        flat_tid = routing["flat_tid"].cpu()
        tga = routing["token_gpu_assignments"].cpu()

        # Group dispatches by (compute_gpu, expert_id)
        per_cg = {g: {} for g in range(self.num_gpus)}
        for j in range(len(flat_idx)):
            cg = int(tga[j])
            eid = int(flat_idx[j])
            if cg < 0:
                cg = self.home_gpu[eid]
            per_cg[cg].setdefault(eid, []).append(j)

        # Forward D2D: gather tokens from source GPUs to compute GPUs.
        # Batched by (src_gpu -> compute_gpu) to minimize D2D call count.
        cg_inputs = {}
        for cg in range(self.num_gpus):
            dev = torch.device(f"cuda:{cg}")
            for eid, jlist in per_cg[cg].items():
                n = len(jlist)
                jt = torch.tensor(jlist, dtype=torch.long)
                tids = flat_tid[jt]
                src_gpus = tids % self.num_gpus

                hs_buf = torch.empty(
                    n, self.hidden_size, dtype=torch.float16, device=dev)
                for sg in range(self.num_gpus):
                    mask = (src_gpus == sg)
                    if not mask.any():
                        continue
                    pos = mask.nonzero(as_tuple=True)[0]
                    local_idx = tids[pos] // self.num_gpus
                    sg_dev = torch.device(f"cuda:{sg}")
                    chunk = per_gpu_hs[sg][local_idx.to(sg_dev)].to(dev)
                    hs_buf[pos.to(dev)] = chunk

                cg_inputs[(cg, eid)] = (hs_buf, tids, src_gpus)

        # Sync: all gathers must complete before compute
        for g in range(self.num_gpus):
            torch.cuda.synchronize(torch.device(f"cuda:{g}"))

        # Parallel FFN compute: each GPU works in its own CUDA stream
        cg_results = {}
        for cg in range(self.num_gpus):
            if not per_cg[cg]:
                continue
            with torch.cuda.stream(self.streams[cg]):
                for eid in per_cg[cg]:
                    hs_buf = cg_inputs[(cg, eid)][0]
                    gate, up = F.linear(
                        hs_buf, self.gate_up_gpu[eid][cg]).chunk(2, dim=-1)
                    cg_results[(cg, eid)] = F.linear(
                        F.silu(gate) * up, self.down_gpu[eid][cg])

        # Sync: all computes must complete before backward D2D
        for g in range(self.num_gpus):
            self.streams[g].synchronize()

        # Backward D2D: scatter results back to source GPUs
        for cg in range(self.num_gpus):
            dev = torch.device(f"cuda:{cg}")
            for eid in per_cg[cg]:
                if (cg, eid) not in cg_results:
                    continue
                result = cg_results[(cg, eid)]
                _, tids, src_gpus = cg_inputs[(cg, eid)]
                for sg in range(self.num_gpus):
                    if sg == cg:
                        continue
                    mask = (src_gpus == sg)
                    if not mask.any():
                        continue
                    pos = mask.nonzero(as_tuple=True)[0].to(dev)
                    _ = result[pos].to(torch.device(f"cuda:{sg}"))

    def forward(self, hidden_states, src_gpu=0, use_profiler=True,
                use_dispatcher=True):
        """Combined forward for profiling phase (not timed)."""
        r = self.route_and_dispatch(
            hidden_states, src_gpu, use_profiler, use_dispatcher)
        out = self.compute_experts(hidden_states, r)
        return out, r


def _stage_layer(layer, routing, per_gpu_hs, num_gpus, hidden_sz):
    """Pre-build batched per-GPU input tensors for torch.bmm computation.

    Done OUTSIDE the timed section so Python overhead doesn't pollute
    latency measurements.  Returns bmm-ready batched data + D2D volumes.

    For each active GPU, produces:
      - batch_in:  [K, max_n, hidden_sz] padded input tensor
      - batch_gu:  [K, 2*inter, hidden]  stacked gate_up weights
      - batch_dn:  [K, hidden, inter]    stacked down weights
    where K = number of active experts on that GPU.
    """
    flat_idx = routing["flat_idx"].cpu()
    flat_tid = routing["flat_tid"].cpu()
    tga = routing["token_gpu_assignments"].cpu()

    per_cg = {g: {} for g in range(num_gpus)}
    for j in range(len(flat_idx)):
        cg = int(tga[j])
        eid = int(flat_idx[j])
        if cg < 0:
            cg = layer.home_gpu[eid]
        per_cg[cg].setdefault(eid, []).append(j)

    bmm_staged = {}
    d2d_pairs = {}
    for cg in range(num_gpus):
        if not per_cg[cg]:
            continue
        dev = torch.device(f"cuda:{cg}")
        active_eids = sorted(per_cg[cg].keys())
        K = len(active_eids)
        max_n = max(len(per_cg[cg][eid]) for eid in active_eids)

        batch_in = torch.zeros(K, max_n, hidden_sz,
                               dtype=torch.float16, device=dev)

        eid_to_idx = layer._bmm_eid_to_idx.get(cg, {})
        widx = [eid_to_idx[eid] for eid in active_eids]
        widx_t = torch.tensor(widx, dtype=torch.long, device=dev)
        batch_gu = layer._bmm_gu[cg][widx_t]
        batch_dn = layer._bmm_dn[cg][widx_t]

        for ki, eid in enumerate(active_eids):
            jlist = per_cg[cg][eid]
            jt = torch.tensor(jlist, dtype=torch.long)
            tids = flat_tid[jt]
            src_gpus = tids % num_gpus

            for sg in range(num_gpus):
                mask = (src_gpus == sg)
                if not mask.any():
                    continue
                pos = mask.nonzero(as_tuple=True)[0]
                local_idx = tids[pos] // num_gpus
                sg_dev = torch.device(f"cuda:{sg}")
                chunk = per_gpu_hs[sg][local_idx.to(sg_dev)].to(dev)
                batch_in[ki, pos.to(dev)] = chunk
                if sg != cg:
                    pair = (sg, cg)
                    d2d_pairs[pair] = d2d_pairs.get(pair, 0) + int(pos.numel())

        bmm_staged[cg] = (batch_in, batch_gu, batch_dn)

    return bmm_staged, d2d_pairs


def run_benchmark(layers, moe_layers, pool, num_gpus, batch_size,
                  warmup, bench_iters, use_profiler, use_dispatcher):
    """Run forward passes and collect metrics.

    All Python overhead (grouping, indexing, staging) is done OUTSIDE
    the timed section.  Only real GPU operations are timed:
      A) Parallel FFN compute via CUDA streams (one per GPU)
      B) Real D2D transfers across correct (src, dst) GPU pairs
    Total latency = A + B (sequential in MoE critical path).
    """
    # Pre-stack weights for batched bmm computation
    for li in moe_layers:
        layers[li].prepare_batched_weights()

    lats = []
    compute_all, comm_all = [], []
    pad_ratios = []
    local_all, remote_all = [], []
    gpu_loads_all = []
    hidden_sz = layers[moe_layers[0]].hidden_size

    d2d_bufs = {
        g: torch.empty(batch_size, hidden_sz, dtype=torch.float16,
                       device=torch.device(f"cuda:{g}"))
        for g in range(num_gpus)
    }

    # One CUDA stream per GPU, shared across all layers.
    # Within each GPU, layers execute sequentially (same stream → serialized).
    # Across GPUs, work runs in parallel (different streams on different devices).
    bench_streams = {
        g: torch.cuda.Stream(device=torch.device(f"cuda:{g}"))
        for g in range(num_gpus)
    }

    for it in range(warmup + bench_iters):
        torch.manual_seed(42 + it)
        hs = pool[torch.randperm(pool.shape[0])[:batch_size]].to("cuda:0")

        iter_local, iter_remote = 0, 0
        iter_gpu_loads = {g: 0 for g in range(num_gpus)}

        # --- OUTSIDE TIMING: routing + dispatch ---
        per_layer_routing = {}
        with torch.no_grad():
            for li in moe_layers:
                r = layers[li].route_and_dispatch(
                    hs, use_profiler=use_profiler,
                    use_dispatcher=use_dispatcher)
                per_layer_routing[li] = r
                iter_local += r["local_count"]
                iter_remote += r["remote_count"]
                for g, load in r["per_gpu_load"].items():
                    iter_gpu_loads[g] = iter_gpu_loads.get(g, 0) + load

        # --- OUTSIDE TIMING: scatter tokens + stage inputs ---
        per_gpu_hs = {}
        for g in range(num_gpus):
            token_ids = torch.arange(g, batch_size, num_gpus)
            dev = torch.device(f"cuda:{g}")
            per_gpu_hs[g] = hs[token_ids].to(dev) if len(token_ids) > 0 \
                else torch.empty(0, hidden_sz, dtype=torch.float16, device=dev)

        all_staged = {}
        total_d2d_pairs = {}
        for li in moe_layers:
            bmm_data, d2d_pairs = _stage_layer(
                layers[li], per_layer_routing[li],
                per_gpu_hs, num_gpus, hidden_sz)
            all_staged[li] = bmm_data
            for pair, n in d2d_pairs.items():
                total_d2d_pairs[pair] = total_d2d_pairs.get(pair, 0) + n

        for g in range(num_gpus):
            torch.cuda.synchronize(torch.device(f"cuda:{g}"))

        # === TIMED SECTION A: parallel FFN compute via batched torch.bmm ===
        ev_start = {g: torch.cuda.Event(enable_timing=True)
                    for g in range(num_gpus)}
        ev_end = {g: torch.cuda.Event(enable_timing=True)
                  for g in range(num_gpus)}
        for g in range(num_gpus):
            ev_start[g].record(bench_streams[g])
        with torch.no_grad():
            for li in moe_layers:
                bmm_data = all_staged[li]
                for cg in range(num_gpus):
                    if cg not in bmm_data:
                        continue
                    with torch.cuda.stream(bench_streams[cg]):
                        batch_in, batch_gu, batch_dn = bmm_data[cg]
                        out1 = torch.bmm(
                            batch_in, batch_gu.transpose(1, 2))
                        gate, up = out1.chunk(2, dim=-1)
                        _ = torch.bmm(
                            F.silu(gate) * up,
                            batch_dn.transpose(1, 2))
        for g in range(num_gpus):
            ev_end[g].record(bench_streams[g])
        for g in range(num_gpus):
            ev_end[g].synchronize()
        compute_ms = max(
            ev_start[g].elapsed_time(ev_end[g]) for g in range(num_gpus))

        # === TIMED SECTION B: real D2D (CUDA-event timed) ===
        for g in range(num_gpus):
            torch.cuda.synchronize(torch.device(f"cuda:{g}"))
        d2d_start = {g: torch.cuda.Event(enable_timing=True)
                     for g in range(num_gpus)}
        d2d_end = {g: torch.cuda.Event(enable_timing=True)
                   for g in range(num_gpus)}
        for g in range(num_gpus):
            d2d_start[g].record(torch.cuda.default_stream(
                torch.device(f"cuda:{g}")))
        for (sg, cg), n in total_d2d_pairs.items():
            if n <= 0:
                continue
            chunk = d2d_bufs[sg][:n]
            remote = chunk.to(torch.device(f"cuda:{cg}"), non_blocking=True)
            _ = remote.to(torch.device(f"cuda:{sg}"), non_blocking=True)
        for g in range(num_gpus):
            d2d_end[g].record(torch.cuda.default_stream(
                torch.device(f"cuda:{g}")))
        for g in range(num_gpus):
            d2d_end[g].synchronize()
        active_comm = [d2d_start[g].elapsed_time(d2d_end[g])
                       for g in range(num_gpus)]
        comm_ms = max(active_comm) if any(
            total_d2d_pairs.values()) else 0.0

        total_ms = compute_ms + comm_ms

        if it >= warmup:
            lats.append(total_ms)
            compute_all.append(compute_ms)
            comm_all.append(comm_ms)
            local_all.append(iter_local)
            remote_all.append(iter_remote)
            gpu_loads_all.append(iter_gpu_loads)

            # Padding statistics for this iteration
            total_padded = 0
            total_actual = 0
            for li in moe_layers:
                bmm_data = all_staged[li]
                for cg in range(num_gpus):
                    if cg not in bmm_data:
                        continue
                    bi, _, _ = bmm_data[cg]
                    K, max_n, _ = bi.shape
                    total_padded += K * max_n
                    nz = bi.abs().sum(dim=-1) > 0
                    total_actual += int(nz.sum())
            if total_padded > 0:
                pad_ratios.append(total_padded / max(1, total_actual))

    lat = np.array(lats)
    compute_arr = np.array(compute_all)
    comm_arr = np.array(comm_all)
    al = float(np.mean(local_all))
    ar = float(np.mean(remote_all))

    per_gpu_load_mean = [
        float(np.mean([gl.get(g, 0) for gl in gpu_loads_all]))
        for g in range(num_gpus)
    ]
    load_arr = np.array(per_gpu_load_mean)
    cov = float(load_arr.std() / load_arr.mean()) if load_arr.mean() > 0 else 0

    return {
        "latency_mean_ms": float(lat.mean()),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "throughput_tok_per_sec": float(batch_size / (lat.mean() / 1000)),
        "avg_cross_gpu": ar,
        "avg_local": al,
        "local_hit_rate": float(al / max(1, al + ar)),
        "dispatch_cov": cov,
        "per_gpu_load_mean": per_gpu_load_mean,
        "compute_ms": float(compute_arr.mean()),
        "comm_ms": float(comm_arr.mean()),
        "pad_ratio": float(np.mean(pad_ratios)) if pad_ratios else 1.0,
    }


def _build_gpu_experts(layers, li, config, num_gpus):
    """Build GPU -> set(expert_ids) map from current expert_locations."""
    gpu_exp = {g: set() for g in range(num_gpus)}
    for eid in range(config.num_experts):
        for g in layers[li].expert_locations.get(eid, set()):
            gpu_exp[g].add(eid)
    return gpu_exp


def profile_and_replicate(layers, moe_layers, pool, config, num_gpus,
                          profilers, replicators, mm, profile_batches,
                          log):
    """Run EWMA profiling + Algorithm 1 replication across all layers.

    Per profiling window, for each hot expert that passes hysteresis (W=5)
    and cost-benefit (Eq. 3-4), uses co-activation-aware placement (Eq. 5)
    to select the SINGLE best target GPU:

        g* = argmax_g [ Σ_{e' ∈ experts(g)} C(e, e') − M_g^used ]

    Over multiple windows, additional replicas may be added as the algorithm
    re-evaluates. Cost-benefit naturally limits replication because remote_frac
    decreases as more GPUs host the expert.
    """
    home_gpu = {eid: eid % num_gpus for eid in range(config.num_experts)}

    base_mem = torch.cuda.memory_allocated(0)
    for g in range(num_gpus):
        mm.set_base_memory(g, base_mem)

    torch.manual_seed(7777)
    t0 = time.perf_counter()

    for window_i in range(profile_batches):
        for li in moe_layers:
            idx = torch.randperm(pool.shape[0])[:128]
            hs = pool[idx].to("cuda:0", dtype=torch.float16)
            with torch.no_grad():
                layers[li].forward(
                    hs, use_profiler=True, use_dispatcher=False)

        if window_i >= 4:
            for li in moe_layers:
                prof = profilers[li]
                mean_h = prof.mean_heat
                if mean_h == 0:
                    continue

                if prof.detect_workload_shift():
                    prof.reset()
                    layers[li].clear_replicas()
                    continue

                rep = replicators[li]
                rep.update_streaks(prof)

                gpu_experts = _build_gpu_experts(layers, li, config, num_gpus)
                cost = rep.expert_size_bytes / rep.bw_link

                hot_ready = (rep.hot_streak >= rep.hysteresis_window).nonzero(
                    as_tuple=True)[0].tolist()
                for e in hot_ready:

                    # Centralized remote_frac: fraction of GPUs that DON'T
                    # host expert e (tokens from those GPUs need transfer)
                    num_locs = len(layers[li].expert_locations.get(e, set()))
                    remote_frac = (num_gpus - num_locs) / num_gpus
                    benefit = float(prof.heat[e]) * remote_frac
                    if benefit <= cost:
                        continue

                    # Co-activation-aware placement (Eq. 5):
                    # pick the SINGLE best target GPU
                    target = rep._select_target_gpu(
                        prof, e, home_gpu, gpu_experts)
                    if target is None:
                        continue

                    if not mm.can_add_replica(target, rep.expert_size_bytes):
                        continue

                    layers[li].add_replica(e, target)
                    mm.add_replica(target, rep.expert_size_bytes)
                    rep.replica_map.setdefault(e, set()).add(target)
                    rep.gpu_replica_memory[target] = (
                        rep.gpu_replica_memory.get(target, 0)
                        + rep.expert_size_bytes)
                    gpu_experts[target].add(e)

                # Cold eviction (Alg 1, lines 12-14)
                cold_ready = (rep.cold_streak >= rep.hysteresis_window).nonzero(
                    as_tuple=True)[0].tolist()
                for e in cold_ready:
                    if e not in rep.replica_map or not rep.replica_map[e]:
                        continue
                    worst = rep._select_eviction_gpu(prof, e, gpu_experts)
                    if worst is not None:
                        layers[li].remove_replica(e, worst)
                        rep.replica_map[e].discard(worst)
                        gpu_experts[worst].discard(e)
                        rep.gpu_replica_memory[worst] = max(
                            0, rep.gpu_replica_memory.get(worst, 0)
                            - rep.expert_size_bytes)

    total_replicas = 0
    for li in moe_layers:
        for eid in range(config.num_experts):
            locs = layers[li].expert_locations.get(eid, set())
            n_rep = len(locs) - 1
            if n_rep > 0:
                total_replicas += n_rep
                log(f"    Layer {li}: expert {eid} on GPUs {sorted(locs)}")

    profile_ms = (time.perf_counter() - t0) * 1000
    return profile_ms, total_replicas


def main():
    args = parse_args()
    config = MODEL_REGISTRY[args.model]
    num_gpus = torch.cuda.device_count()

    os.makedirs(args.log_dir, exist_ok=True)

    import logging
    logger = logging.getLogger("bench")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(
        os.path.join(args.log_dir, f"bench_sp_{args.model}.log"), mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    log = logger.info

    log(f"Model: {config.name}, Experts: {config.num_experts}, "
        f"TopK: {config.top_k}")
    log(f"GPUs: {num_gpus} x {torch.cuda.get_device_name(0)}")
    log(f"BS={args.batch_size}, warmup={args.warmup}, "
        f"iters={args.bench_iters}, alpha={args.alpha}")

    # --- Load model weights (single process, single copy) ---
    log("\nLoading model weights...")
    t_load = time.perf_counter()
    loader = LOADER_REGISTRY[args.model]
    if args.model == "gptoss":
        router_w, router_b, gate_up, down, moe_layers = loader(
            args.hf_cache, config, log)
    else:
        router_w, gate_up, down, moe_layers = loader(
            args.hf_cache, config, log)
        router_b = {}
    load_s = time.perf_counter() - t_load
    log(f"Loaded {len(moe_layers)} MoE layers in {load_s:.1f}s")

    # --- Load embedding table + tokenizer for realistic hidden states ---
    log("Loading embedding table and tokenizer...")
    from safetensors import safe_open
    from transformers import AutoTokenizer
    model_dir = find_model_dir(args.hf_cache, config.hf_model_id)
    embed_weight = None
    for sf_file in sorted(os.listdir(model_dir)):
        if not sf_file.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, sf_file),
                       framework="pt", device="cpu") as f:
            for key in f.keys():
                if key == "model.embed_tokens.weight":
                    embed_weight = f.get_tensor(key)
                    break
        if embed_weight is not None:
            break
    if embed_weight is None:
        log("WARNING: embed_tokens.weight not found, falling back to random")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True)
    log(f"Embedding: {embed_weight.shape if embed_weight is not None else 'N/A'}")

    workloads = (list(DATASET_CONFIGS.keys()) if args.workload == "all"
                 else [args.workload])

    output = {
        "metadata": {
            "model": config.hf_model_id,
            "num_layers": len(moe_layers),
            "num_experts": config.num_experts,
            "num_gpus": num_gpus,
            "gpu": torch.cuda.get_device_name(0),
            "batch_size": args.batch_size,
            "warmup": args.warmup,
            "bench_iters": args.bench_iters,
            "alpha": args.alpha,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "workloads": {},
    }

    for wl_name in workloads:
        log(f"\n{'='*60}")
        log(f"WORKLOAD: {wl_name}")
        log(f"{'='*60}")

        if embed_weight is not None and wl_name in DATASET_CONFIGS:
            pool = get_workload_pool(
                embed_weight, tokenizer, wl_name, log_fn=log)
            log(f"  Pool: {pool.shape[0]} real dataset embeddings")
        else:
            torch.manual_seed(hash(wl_name) % (2**31))
            pool = torch.randn(1024, config.hidden_size, dtype=torch.float16)
            log(f"  Pool: 1024 random vectors (fallback)")

        log("Building MoE layers...")
        profilers = {}
        layers = {}
        disp = ContentionAwareDispatcher(num_gpus=num_gpus)
        mm = ExpertKVMemoryManager(num_gpus=num_gpus)

        for li in moe_layers:
            prof = ExpertProfiler(
                config.num_experts, config.top_k, alpha=args.alpha)
            profilers[li] = prof
            layers[li] = MultiGPUMoELayer(
                layer_idx=li, config=config,
                router_w=router_w[li],
                gate_up=gate_up[li], down=down[li],
                num_gpus=num_gpus, profiler=prof, dispatcher=disp,
                router_bias=router_b.get(li),
            )
        log(f"Built {len(moe_layers)} layers across {num_gpus} GPUs")

        # ==================== BASELINE ====================
        log("\n--- BASELINE (static placement) ---")
        bl = run_benchmark(
            layers, moe_layers, pool, num_gpus,
            args.batch_size, args.warmup, args.bench_iters,
            use_profiler=False, use_dispatcher=False)
        log(f"  Latency:  {bl['latency_mean_ms']:.2f} ms  "
            f"[compute={bl['compute_ms']:.2f} comm={bl['comm_ms']:.2f}]")
        log(f"  Local:    {bl['avg_local']:.0f}  "
            f"Remote: {bl['avg_cross_gpu']:.0f}  "
            f"PadRatio: {bl['pad_ratio']:.2f}x")
        log(f"  Hit rate: {bl['local_hit_rate']:.1%}  "
            f"CoV: {bl['dispatch_cov']:.4f}")

        # ==================== EXPERTSCALER ====================
        log("\n--- EXPERTSCALER (full algorithm) ---")
        log("  Profiling + Algorithm 1 replication...")
        replicators = {}
        for li in moe_layers:
            replicators[li] = ExpertReplicator(
                config.num_experts, num_gpus,
                config.expert_weight_bytes, bw_link=args.bw_link)

        profile_ms, total_replicas = profile_and_replicate(
            layers, moe_layers, pool, config, num_gpus,
            profilers, replicators, mm, args.profile_batches, log)
        log(f"  Profile time: {profile_ms:.1f} ms, "
            f"Replicas created: {total_replicas}")

        es = run_benchmark(
            layers, moe_layers, pool, num_gpus,
            args.batch_size, args.warmup, args.bench_iters,
            use_profiler=False, use_dispatcher=True)
        log(f"  Latency:  {es['latency_mean_ms']:.2f} ms  "
            f"[compute={es['compute_ms']:.2f} comm={es['comm_ms']:.2f}]")
        log(f"  Local:    {es['avg_local']:.0f}  "
            f"Remote: {es['avg_cross_gpu']:.0f}  "
            f"PadRatio: {es['pad_ratio']:.2f}x")
        log(f"  Hit rate: {es['local_hit_rate']:.1%}  "
            f"CoV: {es['dispatch_cov']:.4f}")

        # ==================== SUMMARY ====================
        xfer_red = 1.0 - es["avg_cross_gpu"] / max(1, bl["avg_cross_gpu"])
        hit_imp = es["local_hit_rate"] / max(1e-9, bl["local_hit_rate"])
        speedup = bl["latency_mean_ms"] / es["latency_mean_ms"]
        gini = float(np.mean(
            [compute_gini(profilers[li].heat) for li in moe_layers]))

        log(f"\n--- RESULTS: {wl_name} ---")
        log(f"  Gini:             {gini:.4f}")
        log(f"  BL CoV:           {bl['dispatch_cov']:.4f}")
        log(f"  ES CoV:           {es['dispatch_cov']:.4f}")
        log(f"  Xfer Reduction:   {xfer_red:.1%}")
        log(f"  Hit Rate Impr:    {hit_imp:.2f}x")
        log(f"  BL Latency (ms):  {bl['latency_mean_ms']:.2f}")
        log(f"  ES Latency (ms):  {es['latency_mean_ms']:.2f}")
        log(f"  Speedup:          {speedup:.4f}x")
        log(f"  Total Replicas:   {total_replicas}")

        output["workloads"][wl_name] = {
            "baseline": bl,
            "expertscaler": es,
            "gini": gini,
            "xfer_reduction": float(xfer_red),
            "hit_rate_improvement": float(hit_imp),
            "speedup": float(speedup),
            "total_replicas": total_replicas,
            "profile_time_ms": profile_ms,
        }

        for li in moe_layers:
            layers[li].clear_replicas()
        gc.collect()
        torch.cuda.empty_cache()

    wl_tag = args.workload if args.workload != "all" else "all"
    out_path = os.path.join(
        args.log_dir,
        f"{args.model}_{wl_tag}_bs{args.batch_size}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    log(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
