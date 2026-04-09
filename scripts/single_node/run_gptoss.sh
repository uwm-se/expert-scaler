#!/bin/bash
# Single-node ExpertScaler benchmark: GPT-OSS-120B (128 experts, top-4, 36 layers)
# Hardware: 8×H100 80GB, NVSwitch
# Note: GPT-OSS has 128 experts and needs more memory; uses MXFP4 weights
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-results/single_node/gptoss}"

echo "=== ExpertScaler Single-Node: GPT-OSS-120B ==="
echo "  128 experts, top-4 routing, 36 MoE layers"
echo "  Log dir: $LOG_DIR"

torchrun --nproc_per_node=8 \
    "$SCRIPT_DIR/single_node/bench_expertscaler.py" \
    --model gptoss \
    --hf-cache "${HF_CACHE:-/jfs/deepak-kumar/hf_cache}" \
    --log-dir "$LOG_DIR" \
    --warmup 5 \
    --bench-iters 15 \
    --profile-batches 8 \
    --alpha 0.3
