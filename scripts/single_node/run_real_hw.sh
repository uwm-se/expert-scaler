#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"
echo "=== Real HW Benchmark: Table 8 ==="
python3 "$SCRIPT_DIR/single_node/bench_real_hw.py" --num-gpus "$NUM_GPUS"
