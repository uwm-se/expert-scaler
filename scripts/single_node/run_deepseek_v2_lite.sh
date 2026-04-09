#!/bin/bash
# Single-node ExpertScaler benchmark: DeepSeek-V2-Lite (64 experts, top-6, 26 layers)
# Hardware: 8×H100 80GB, NVSwitch
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-results/single_node/deepseek_v2_lite}"

echo "=== ExpertScaler Single-Node: DeepSeek-V2-Lite ==="
echo "  64 experts, top-6 routing, 26 MoE layers"
echo "  Log dir: $LOG_DIR"

torchrun --nproc_per_node=8 \
    "$SCRIPT_DIR/single_node/bench_expertscaler.py" \
    --model deepseek-v2-lite \
    --hf-cache "${HF_CACHE:-/jfs/deepak-kumar/hf_cache}" \
    --log-dir "$LOG_DIR" \
    --warmup 5 \
    --bench-iters 20 \
    --profile-batches 8 \
    --alpha 0.3
