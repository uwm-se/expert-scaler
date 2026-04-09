#!/bin/bash
# Run Mixtral across all 4 workloads x 3 batch sizes
# Results saved to results/final_single_node/

SCRIPT="expertscaler/single_node/bench_single_process.py"
OUT_DIR="results/final_single_node"
MODEL="mixtral"
ITERS=5
PROFILE=10

for BS in 128 512 1024; do
  for WL in coding math chat shareGPT; do
    TAG="${MODEL}_${WL}_bs${BS}"
    echo ""
    echo "================================================================"
    echo "  ${TAG}  ($(date))"
    echo "================================================================"
    python $SCRIPT \
      --model $MODEL \
      --workload $WL \
      --batch-size $BS \
      --bench-iters $ITERS \
      --profile-batches $PROFILE \
      --log-dir $OUT_DIR \
      2>&1 | tee "${OUT_DIR}/${TAG}.log" | grep -E "(Model:|GPUs:|BS=|BASELINE|EXPERTSCALER|Latency|Local|Hit rate|Pad|RESULTS|Gini|CoV|Xfer|Speedup|Replicas|Profile)"
    echo "--- Done: ${TAG} ---"
  done
done

echo ""
echo "All runs complete. Results in ${OUT_DIR}/"
