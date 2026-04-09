# ExpertScaler

Profiling-guided expert replication for scalable Mixture-of-Experts (MoE) inference on multi-GPU systems.

ExpertScaler is a runtime system that dynamically replicates hot experts across GPUs to reduce cross-GPU communication and improve load balance during MoE inference. It uses lightweight EWMA-based profiling, co-activation-aware placement, joint expert-KV memory management, and contention-aware dispatch.

## Directory Structure

```
expertscaler/
├── base/                             # Core algorithm modules
│   ├── profiler.py                   # EWMA heat tracking + co-activation + JSD shift detection
│   ├── replicator.py                 # Elastic replication with hysteresis + cost-benefit + placement
│   ├── memory_manager.py             # Joint expert-KV memory manager
│   ├── dispatcher.py                 # Contention-aware dispatch (λQ + (1-λ)L scoring)
│   ├── moe_layer.py                  # Unified MoE layer integrating all 4 components
│   ├── expert_loader.py              # Weight loaders for supported models
│   ├── config.py                     # Model configurations
│   └── utils.py                      # Gini, JSD, CoV, logging, Timer
│
├── single_node/                      # Single-node (8×H100 NVSwitch) benchmarks
│   ├── bench_comm.py                 # Intra-node AllReduce bandwidth benchmark
│   ├── bench_expertscaler.py         # ExpertScaler evaluation: ablation, EWMA, workload
│   ├── bench_workload.py             # Long-context + concurrency scaling
│   ├── bench_real_hw.py              # Batch × MaxTok throughput sweep
│   ├── bench_memory_manager.py       # Joint expert-KV memory simulation
│   └── bench_single_process.py       # Single-process baseline benchmark
│
├── scripts/single_node/              # Shell scripts for launching benchmarks
│
├── figures/                          # Figure and table generation from results
│   ├── generate_all_figures.py       # Generate all data-driven evaluation figures
│   ├── generate_all_tables.py        # Render tables from JSON results
│   ├── generate_diagrams.py          # Conceptual architecture diagrams
│   └── generate_profiling_figures.py # Profiling visualizations (requires GPU data)
│
├── analysis/                         # Post-processing utilities
│   └── analyze_activations.py        # Profiling data analysis
│
├── profiling/                        # Live expert activation profiling
│   └── expert_activation_profiler.py # Collect activation traces on real models
│
└── results/                          # Stored benchmark results
    ├── final_single_node/            # JSON results for Mixtral and DeepSeek-V2-Lite
    ├── measurements/                 # Detailed measurement JSONs
    └── logs/                         # Raw benchmark logs
```

## Algorithm Overview

### Component 1: Expert Activation Profiler (`base/profiler.py`)
- **EWMA heat tracking**: `H_t(e) = α · c_t(e) + (1−α) · H_{t−1}(e)` with α = 0.3
- **Co-activation matrix**: tracks which expert pairs fire together under top-k routing
- **Workload shift detection**: resets when `JSD(H_t, H_{t−1}) > θ_shift` (θ = 0.01)

### Component 2: Elastic Expert Replication (`base/replicator.py`)
- **Hot detection**: `H(e) > 1.3 × H̄` for W = 5 consecutive windows
- **Cold eviction**: `H(e) < 0.7 × H̄` for W = 5 consecutive windows
- **Cost-benefit**: `benefit(e) = H(e) × remote_frac(e)` vs `cost(e) = size(e) / bw`
- **Placement**: `g* = argmax_g [Σ C(e,e') − M_g^used]` (co-activation-aware)

### Component 3: Joint Expert-KV Memory Manager (`base/memory_manager.py`)
- **Budget**: `M_total = M_base + M_replicas + M_KV`
- **Optimization**: `max  w1 · U_tput(M_replicas) + w2 · U_evict(M_KV)`
- **Weights**: w1 ∝ QPS, w2 ∝ avg_seq_len

### Component 4: Contention-Aware Dispatch (`base/dispatcher.py`)
- **Scoring**: `score(g) = λ · Q_g + (1−λ) · L_{g,g_src}` with λ = 0.5
- **Routing**: `g* = argmin_{g ∈ replicas(e)} score(g)`
- Falls back to standard all-to-all when no replicas exist

## Supported Models

| Model | Experts | Top-k | MoE Layers | Flag |
|-------|---------|-------|------------|------|
| Mixtral-8x7B | 8 | 2 | 32 | `--model mixtral` |
| DeepSeek-V2-Lite | 64 | 6 | 26 | `--model deepseek-v2-lite` |
| DeepSeek-V2 | 160 | 6 | 59 | `--model deepseek-v2` |

## Requirements

- Python 3.10+
- PyTorch 2.1+ with CUDA
- safetensors
- numpy
- matplotlib (for figure/table generation)
- 8× NVIDIA H100 80 GB GPUs with NVSwitch (for benchmarks)

## Quick Start

### 1. Inspect stored results (no GPU needed)

```bash
# Render all evaluation tables from stored JSON results
python3 figures/generate_all_tables.py

# Render a specific table (e.g., table 9)
python3 figures/generate_all_tables.py --table 9

# Include LaTeX-formatted output
python3 figures/generate_all_tables.py --latex
```

### 2. Generate figures from stored results (no GPU needed)

```bash
# Generate all data-driven evaluation figures
python3 figures/generate_all_figures.py

# Generate conceptual architecture diagrams
python3 figures/generate_diagrams.py
```

### 3. Run single-node benchmarks (requires 8× H100)

All benchmarks use `torchrun` for multi-GPU execution:

```bash
# Intra-node NVLink communication benchmark
torchrun --nproc_per_node=8 single_node/bench_comm.py

# ExpertScaler full evaluation (ablation, EWMA sweep, workload comparison)
torchrun --nproc_per_node=8 single_node/bench_expertscaler.py \
    --model mixtral --ablation --ewma-sweep --workload

# DeepSeek-V2-Lite evaluation
torchrun --nproc_per_node=8 single_node/bench_expertscaler.py \
    --model deepseek-v2-lite

# Long-context and concurrency scaling
python3 single_node/bench_workload.py --num-gpus 8

# Batch × MaxTok throughput sweep
python3 single_node/bench_real_hw.py --num-gpus 8

# Memory manager simulation (CPU only, no GPU needed)
python3 single_node/bench_memory_manager.py
```

Alternatively, use the provided shell scripts:

```bash
bash scripts/single_node/run_mixtral.sh
bash scripts/single_node/run_deepseek_v2_lite.sh
bash scripts/single_node/run_comm.sh
bash scripts/single_node/run_workload.sh
bash scripts/single_node/run_real_hw.sh
bash scripts/single_node/run_memory_manager.sh
```

### 4. Run live profiling (requires GPU + model weights)

```bash
python3 profiling/expert_activation_profiler.py \
    --model mixtral --dataset sharegpt --num-samples 500
```

## Results

Stored results are in `results/final_single_node/` with JSON files for each model × workload × batch-size combination:

```
results/final_single_node/
├── mixtral_{shareGPT,coding,math,chat}_bs{128,512,1024}.json
└── deepseek-v2-lite_{shareGPT,coding,math,chat}_bs{128,512,1024}.json
```

Each file contains baseline vs. ExpertScaler metrics including throughput, cross-GPU transfers, local hit rate, and dispatch coefficient of variation (CV).
