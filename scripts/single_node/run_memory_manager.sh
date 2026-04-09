#!/bin/bash
# Memory manager validation (Table 10)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
echo "=== Memory Manager Validation: Table 10 ==="
python3 "$SCRIPT_DIR/single_node/bench_memory_manager.py"
