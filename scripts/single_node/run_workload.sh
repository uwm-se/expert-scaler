#!/bin/bash
# Workload benchmark: long-context + concurrency scaling (Tables 6 and 7)
# Hardware: 8xH100 80GB
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"

echo "=== Workload Benchmark: Tables 6 and 7 ==="
echo "  Long-context inference + Concurrency scaling"
echo "  GPUs: $NUM_GPUS"

python3 "$SCRIPT_DIR/single_node/bench_workload.py" \
    --num-gpus "$NUM_GPUS"
