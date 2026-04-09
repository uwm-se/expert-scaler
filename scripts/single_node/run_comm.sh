#!/bin/bash
# Single-node (intra-node) AllReduce communication benchmark
# Hardware: 8×H100 80GB, NVSwitch
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${LOG_DIR:-results/single_node/comm}"

echo "=== Intra-Node AllReduce Benchmark (NVSwitch) ==="

LOG_DIR="$LOG_DIR" torchrun --nproc_per_node=8 \
    "$SCRIPT_DIR/single_node/bench_comm.py"
