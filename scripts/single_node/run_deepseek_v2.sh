#!/bin/bash
# Single-node ExpertScaler benchmark: DeepSeek-V2 (160 experts, top-6, 59 layers)
# Hardware: 8×H100 80GB, NVSwitch
# Note: Very large model; uses bench-layers to limit to representative subset
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-results/single_node/deepseek_v2}"

echo "=== ExpertScaler Single-Node: DeepSeek-V2 ==="
echo "  160 experts, top-6 routing, 59 MoE layers"
echo "  Log dir: $LOG_DIR"

torchrun --nproc_per_node=8 \
    "$SCRIPT_DIR/single_node/bench_expertscaler.py" \
    --model deepseek-v2 \
    --hf-cache "${HF_CACHE:-/jfs/deepak-kumar/hf_cache}" \
    --log-dir "$LOG_DIR" \
    --warmup 5 \
    --bench-iters 15 \
    --profile-batches 8 \
    --alpha 0.3
