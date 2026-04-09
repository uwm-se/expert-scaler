#!/bin/bash
# Single-node ExpertScaler benchmark: Mixtral-8x7B (8 experts, top-2, 32 layers)
# Hardware: 8×H100 80GB, NVSwitch
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-results/single_node/mixtral}"

echo "=== ExpertScaler Single-Node: Mixtral-8x7B ==="
echo "  8 experts, top-2 routing, 32 MoE layers"
echo "  Log dir: $LOG_DIR"

torchrun --nproc_per_node=8 \
    "$SCRIPT_DIR/single_node/bench_expertscaler.py" \
    --model mixtral \
    --hf-cache "${HF_CACHE:-/jfs/deepak-kumar/hf_cache}" \
    --log-dir "$LOG_DIR" \
    --warmup 5 \
    --bench-iters 20 \
    --profile-batches 8 \
    --alpha 0.3 \
    --ablation --ewma-sweep --workload
