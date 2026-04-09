#!/usr/bin/env python3
"""Single-node (intra-node) AllReduce communication benchmark.

Measures NVLink/NVSwitch bandwidth and latency across 8×H100 GPUs.
Corresponds to Table 3 (NVLink Communication Profile) in the paper.

Launch: torchrun --nproc_per_node=8 single_node/bench_comm.py
"""
import os
import sys
import time
import json
import socket

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from base.utils import setup_logging


def main():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    hostname = socket.gethostname()

    log_dir = os.environ.get("LOG_DIR", "results")
    logger = setup_logging(log_dir, rank, prefix="bench_intranode_comm")
    log = logger.info

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    log(f"rank={rank} local_rank={local_rank} host={hostname}")
    log(f"GPU: {torch.cuda.get_device_name(device)}")
    log(f"torch={torch.__version__} cuda={torch.version.cuda}")

    dist.init_process_group(backend="nccl")
    dist.barrier()
    log("NCCL init + barrier OK")

    message_sizes_mb = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0,
                        32.0, 64.0, 128.0, 256.0, 512.0, 1024.0]
    warmup_iters = 5
    bench_iters = 20
    results = []

    if rank == 0:
        log(f"\n=== Intra-Node AllReduce ({world_size} ranks, NVSwitch/NVLink) ===")

    for size_mb in message_sizes_mb:
        numel = int(size_mb * 1024 * 1024 / 4)  # float32 = 4 bytes
        buf = torch.randn(numel, device=device, dtype=torch.float32)

        for _ in range(warmup_iters):
            dist.all_reduce(buf)
        dist.barrier()

        t0 = time.perf_counter()
        for _ in range(bench_iters):
            dist.all_reduce(buf)
        dist.barrier()
        elapsed = (time.perf_counter() - t0) / bench_iters

        algbw = (size_mb / 1024) / elapsed
        busbw = algbw * 2 * (world_size - 1) / world_size

        if rank == 0:
            results.append({
                "size_mb": size_mb,
                "time_ms": round(elapsed * 1000, 3),
                "algbw_gbps": round(algbw, 2),
                "busbw_gbps": round(busbw, 2),
            })
            log(f"  {size_mb:8.1f} MB | {elapsed*1000:8.3f} ms | "
                f"algbw={algbw:.2f} GB/s | busbw={busbw:.2f} GB/s")

    if rank == 0:
        output = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "setup": {
                "world_size": world_size,
                "gpus_per_node": world_size,
                "interconnect": "NVSwitch/NVLink 4.0",
                "gpu_model": torch.cuda.get_device_name(),
                "theoretical_nvswitch_bw_gbps_per_gpu": 900,
            },
            "allreduce": results,
        }
        out_path = os.path.join(log_dir, "intranode_comm_benchmark.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        log(f"\nSaved: {out_path}\n=== DONE ===")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
