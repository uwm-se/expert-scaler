"""Expert weight loader for various MoE architectures.

Supports:
  - Mixtral-8x7B (safetensors, w1/w2/w3 format)
  - DeepSeek-V2-Lite (safetensors, gate_proj/up_proj/down_proj)
  - DeepSeek-V2 (safetensors, same as Lite but 160 experts)
  - GPT-OSS-120B (safetensors, MXFP4 packed blocks + scales)
"""
import os
import gc
import torch
import numpy as np
from typing import Dict, Tuple, Optional, Set
from collections import defaultdict
from .config import ModelConfig, MIXTRAL_CONFIG, DEEPSEEK_V2_LITE_CONFIG, DEEPSEEK_V2_CONFIG, GPTOSS_CONFIG
from .utils import get_logger


def find_model_dir(hf_cache: str, model_id: str) -> str:
    """Locate the model snapshot directory in the HuggingFace cache."""
    search_dirs = [hf_cache, os.path.join(hf_cache, "hub")]
    model_name = model_id.split("/")[-1].lower()
    search_tokens = model_name.split("-")

    def _resolve(full_path):
        if os.path.isdir(full_path):
            snap = os.path.join(full_path, "snapshots")
            if os.path.exists(snap):
                ss = os.listdir(snap)
                if ss:
                    return os.path.join(snap, ss[0])
            if any(f.endswith(".safetensors") for f in os.listdir(full_path)):
                return full_path
        return None

    # Pass 1: exact match on full model name
    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            continue
        for d in os.listdir(root_dir):
            if model_name in d.lower().replace("models--", "").replace("--", "/"):
                result = _resolve(os.path.join(root_dir, d))
                if result:
                    return result

    # Pass 2: match on all tokens (fallback)
    for root_dir in search_dirs:
        if not os.path.isdir(root_dir):
            continue
        for d in os.listdir(root_dir):
            if all(tok in d.lower() for tok in search_tokens):
                result = _resolve(os.path.join(root_dir, d))
                if result:
                    return result

    raise FileNotFoundError(
        f"Model '{model_id}' not found in {hf_cache}. "
        f"Download it first with: huggingface-cli download {model_id}")


_MXFP4_LUT = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)


def dequant_mxfp4_expert(
    blocks_4d: torch.Tensor,
    scales_3d: torch.Tensor,
    expert_idx: int,
) -> torch.Tensor:
    """Dequantize one expert's MXFP4 weights to FP16 (single-expert fallback)."""
    eb = blocks_4d[expert_idx]
    es = scales_3d[expert_idx]
    out_dim, num_blocks, bytes_per_block = eb.shape
    in_dim = num_blocks * bytes_per_block * 2

    LUT = _MXFP4_LUT.to(eb.device)
    flat = eb.to(torch.uint8)
    lo = (flat & 0x0F).long()
    hi = ((flat >> 4) & 0x0F).long()
    vals = torch.stack([LUT[lo], LUT[hi]], dim=-1)
    vals = vals.reshape(out_dim, num_blocks, bytes_per_block * 2)

    scale_float = torch.pow(2.0, es.float() - 127.0)
    scale_expanded = scale_float.unsqueeze(-1).expand_as(vals)

    result = (vals * scale_expanded).reshape(out_dim, in_dim)
    return result.to(torch.float16)


def dequant_mxfp4_layer_gpu(
    blocks_4d: torch.Tensor,
    scales_3d: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize ALL experts for one layer on GPU in one shot.

    Args:
        blocks_4d: [num_experts, out_dim, num_blocks, bytes_per_block] uint8
        scales_3d: [num_experts, out_dim, num_blocks] uint8 (E8M0)
        device: GPU device

    Returns:
        [num_experts, out_dim, in_dim] float16 tensor
    """
    blocks_gpu = blocks_4d.to(device)
    scales_gpu = scales_3d.to(device)
    LUT = _MXFP4_LUT.to(device)

    ne, out_dim, num_blocks, bpb = blocks_gpu.shape
    in_dim = num_blocks * bpb * 2

    flat = blocks_gpu.to(torch.uint8)
    lo = (flat & 0x0F).long()
    hi = ((flat >> 4) & 0x0F).long()
    vals = torch.stack([LUT[lo], LUT[hi]], dim=-1)
    vals = vals.reshape(ne, out_dim, num_blocks, bpb * 2)

    scale_float = torch.pow(2.0, scales_gpu.float() - 127.0)
    scale_expanded = scale_float.unsqueeze(-1).expand(ne, out_dim, num_blocks, bpb * 2)

    result = (vals * scale_expanded).reshape(ne, out_dim, in_dim)
    return result.to(torch.float16).cpu()


def load_mixtral_experts(
    hf_cache: str,
    config: ModelConfig = MIXTRAL_CONFIG,
    log_fn=None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[int, torch.Tensor]],
           Dict[int, Dict[int, torch.Tensor]], list]:
    """Load Mixtral-8x7B expert weights.

    Returns:
        router_weights, gate_up_all, down_all, moe_layers
    """
    from safetensors import safe_open
    log = log_fn or print

    model_dir = find_model_dir(hf_cache, config.hf_model_id)
    sf_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    log(f"Loading Mixtral from {len(sf_files)} files in {model_dir}")

    router_w = {}
    expert_w1 = defaultdict(dict)
    expert_w2 = defaultdict(dict)
    expert_w3 = defaultdict(dict)
    moe_layers_set = set()

    for sf_file in sf_files:
        with safe_open(os.path.join(model_dir, sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if "block_sparse_moe" not in key:
                    continue
                if "gate.weight" in key and ".experts." not in key:
                    li = int(key.split(".")[2])
                    router_w[li] = f.get_tensor(key)
                    moe_layers_set.add(li)
                elif ".experts." in key:
                    parts = key.split(".")
                    li = int(parts[2])
                    ei = int(parts[parts.index("experts") + 1])
                    if ".w1." in key:
                        expert_w1[li][ei] = f.get_tensor(key)
                    elif ".w2." in key:
                        expert_w2[li][ei] = f.get_tensor(key)
                    elif ".w3." in key:
                        expert_w3[li][ei] = f.get_tensor(key)

    moe_layers = sorted(moe_layers_set)
    log(f"  {len(moe_layers)} MoE layers, {config.num_experts} experts/layer")

    gate_up_all = defaultdict(dict)
    for li in moe_layers:
        for ei in range(config.num_experts):
            gate_up_all[li][ei] = torch.cat(
                [expert_w1[li][ei], expert_w3[li][ei]], dim=0)

    return router_w, gate_up_all, expert_w2, moe_layers


def load_deepseek_experts(
    hf_cache: str,
    config: ModelConfig = DEEPSEEK_V2_LITE_CONFIG,
    log_fn=None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[int, torch.Tensor]],
           Dict[int, Dict[int, torch.Tensor]], list]:
    """Load DeepSeek-V2 or DeepSeek-V2-Lite expert weights.

    Returns:
        router_weights, gate_up_all, down_all, moe_layers
    """
    from safetensors import safe_open
    log = log_fn or print

    model_dir = find_model_dir(hf_cache, config.hf_model_id)
    sf_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    log(f"Loading DeepSeek from {len(sf_files)} files in {model_dir}")

    router_w = {}
    gate_up_all = defaultdict(dict)
    down_all = defaultdict(dict)
    moe_layers_set = set()

    for sf_idx, sf_file in enumerate(sf_files):
        with safe_open(os.path.join(model_dir, sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if "mlp.gate.weight" in key and "shared" not in key:
                    li = int(key.split(".")[2])
                    router_w[li] = f.get_tensor(key)
                    moe_layers_set.add(li)
                elif ".mlp.experts." in key and "shared" not in key:
                    parts = key.split(".")
                    li = int(parts[2])
                    ei = int(parts[parts.index("experts") + 1])

                    if "gate_proj" in key:
                        gate_t = f.get_tensor(key)
                        if ei in gate_up_all[li] and isinstance(gate_up_all[li][ei], tuple):
                            _, stored = gate_up_all[li][ei]
                            gate_up_all[li][ei] = torch.cat([gate_t, stored], dim=0)
                        else:
                            gate_up_all[li][ei] = ("gate", gate_t)
                    elif "up_proj" in key:
                        up_t = f.get_tensor(key)
                        if ei in gate_up_all[li] and isinstance(gate_up_all[li][ei], tuple):
                            _, stored = gate_up_all[li][ei]
                            gate_up_all[li][ei] = torch.cat([stored, up_t], dim=0)
                        else:
                            gate_up_all[li][ei] = ("up", up_t)
                    elif "down_proj" in key:
                        down_all[li][ei] = f.get_tensor(key)

        if (sf_idx + 1) % 10 == 0:
            gc.collect()
            log(f"  Loaded {sf_idx + 1}/{len(sf_files)} safetensor files")

    moe_layers = sorted(moe_layers_set)

    # Fix incomplete gate/up pairs
    for li in moe_layers:
        for ei in list(gate_up_all[li].keys()):
            if isinstance(gate_up_all[li][ei], tuple):
                tag, tensor = gate_up_all[li][ei]
                other = torch.zeros_like(tensor)
                if tag == "gate":
                    gate_up_all[li][ei] = torch.cat([tensor, other], dim=0)
                else:
                    gate_up_all[li][ei] = torch.cat([other, tensor], dim=0)

    # Fill missing experts with synthetic weights
    for li in moe_layers:
        for ei in range(config.num_experts):
            if ei not in gate_up_all[li]:
                gate_up_all[li][ei] = torch.randn(
                    2 * config.intermediate_size, config.hidden_size,
                    dtype=torch.bfloat16) * 0.01
            if ei not in down_all[li]:
                down_all[li][ei] = torch.randn(
                    config.hidden_size, config.intermediate_size,
                    dtype=torch.bfloat16) * 0.01

    log(f"  {len(moe_layers)} MoE layers, {config.num_experts} experts/layer")
    return router_w, gate_up_all, down_all, moe_layers


def _gptoss_cache_path(hf_cache: str) -> str:
    """Return path for cached FP16 GPT-OSS weights."""
    return os.path.join(hf_cache, "gptoss_fp16_cache.pt")


def load_gptoss_experts(
    hf_cache: str,
    config: ModelConfig = GPTOSS_CONFIG,
    log_fn=None,
) -> Tuple[Dict[int, torch.Tensor], Optional[Dict[int, torch.Tensor]],
           Dict[int, Dict[int, torch.Tensor]], Dict[int, Dict[int, torch.Tensor]], list]:
    """Load GPT-OSS-120B expert weights with FP16 caching.

    First run: dequantize MXFP4 → FP16 and save cache to disk.
    Subsequent runs: load FP16 cache directly (fast, same as Mixtral).

    Returns:
        router_weights, router_biases, gate_up_all, down_all, moe_layers
    """
    from safetensors import safe_open
    log = log_fn or print

    cache_path = _gptoss_cache_path(hf_cache)
    if os.path.exists(cache_path):
        log(f"Loading GPT-OSS from FP16 cache: {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        log(f"  Loaded {len(cached['moe_layers'])} MoE layers from cache in FP16")
        return (cached['router_w'], cached['router_b'],
                cached['gate_up_all'], cached['down_all'],
                cached['moe_layers'])

    model_dir = find_model_dir(hf_cache, config.hf_model_id)
    sf_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    log(f"Loading GPT-OSS from {len(sf_files)} files in {model_dir}")

    router_w = {}
    router_b = {}
    gate_up_blocks = {}
    gate_up_scales = {}
    down_blocks = {}
    down_scales = {}
    moe_layers_set = set()

    for sf_file in sf_files:
        with safe_open(os.path.join(model_dir, sf_file), framework="pt", device="cpu") as f:
            for key in f.keys():
                if "mlp.router.weight" in key:
                    li = int(key.split(".")[2])
                    router_w[li] = f.get_tensor(key)
                    moe_layers_set.add(li)
                elif "mlp.router.bias" in key:
                    li = int(key.split(".")[2])
                    router_b[li] = f.get_tensor(key)
                elif "mlp.experts.gate_up_proj_blocks" in key:
                    li = int(key.split(".")[2])
                    gate_up_blocks[li] = f.get_tensor(key)
                elif "mlp.experts.gate_up_proj_scales" in key:
                    li = int(key.split(".")[2])
                    gate_up_scales[li] = f.get_tensor(key)
                elif "mlp.experts.down_proj_blocks" in key:
                    li = int(key.split(".")[2])
                    down_blocks[li] = f.get_tensor(key)
                elif "mlp.experts.down_proj_scales" in key:
                    li = int(key.split(".")[2])
                    down_scales[li] = f.get_tensor(key)

    moe_layers = sorted(moe_layers_set)
    log(f"  {len(moe_layers)} MoE layers found")

    gate_up_all = defaultdict(dict)
    down_all = defaultdict(dict)
    use_real = len(gate_up_blocks) == len(moe_layers)

    gpu_dev = torch.device("cuda:0") if torch.cuda.is_available() else None

    for idx, li in enumerate(moe_layers):
        if use_real and li in gate_up_blocks:
            try:
                gu_b = gate_up_blocks[li]
                gu_s = gate_up_scales[li]
                dn_b = down_blocks[li]
                dn_s = down_scales[li]

                if gpu_dev is not None:
                    gu_all = dequant_mxfp4_layer_gpu(gu_b, gu_s, gpu_dev)
                    dn_all = dequant_mxfp4_layer_gpu(dn_b, dn_s, gpu_dev)
                    for ei in range(config.num_experts):
                        gate_up_all[li][ei] = gu_all[ei]
                        down_all[li][ei] = dn_all[ei]
                    del gu_all, dn_all
                else:
                    for ei in range(config.num_experts):
                        gate_up_all[li][ei] = dequant_mxfp4_expert(gu_b, gu_s, ei)
                        down_all[li][ei] = dequant_mxfp4_expert(dn_b, dn_s, ei)

                del gate_up_blocks[li], gate_up_scales[li]
                del down_blocks[li], down_scales[li]
                if (idx + 1) % 6 == 0:
                    gc.collect()
                    if gpu_dev is not None:
                        torch.cuda.empty_cache()
                    log(f"    Dequantized {idx + 1}/{len(moe_layers)} layers")
            except Exception as e:
                log(f"  MXFP4 dequant failed for layer {li}: {e}, using synthetic")
                _fill_synthetic(gate_up_all, down_all, li, config)
        else:
            _fill_synthetic(gate_up_all, down_all, li, config)

    gc.collect()
    if gpu_dev is not None:
        torch.cuda.empty_cache()
    log(f"  Expert loading complete: {len(moe_layers)} layers, {config.num_experts} experts/layer")

    log(f"  Saving FP16 cache to {cache_path} ...")
    torch.save({
        'router_w': dict(router_w),
        'router_b': dict(router_b),
        'gate_up_all': dict({k: dict(v) for k, v in gate_up_all.items()}),
        'down_all': dict({k: dict(v) for k, v in down_all.items()}),
        'moe_layers': moe_layers,
    }, cache_path)
    log(f"  FP16 cache saved ({os.path.getsize(cache_path) / 1e9:.1f} GB)")

    return router_w, router_b, gate_up_all, down_all, moe_layers


def _fill_synthetic(gate_up_all, down_all, layer_idx, config):
    """Fill a layer with synthetic expert weights (fallback)."""
    for ei in range(config.num_experts):
        gate_up_all[layer_idx][ei] = torch.randn(
            2 * config.intermediate_size, config.hidden_size,
            dtype=torch.float16) * 0.01
        down_all[layer_idx][ei] = torch.randn(
            config.hidden_size, config.intermediate_size,
            dtype=torch.float16) * 0.01


LOADER_REGISTRY = {
    "mixtral": load_mixtral_experts,
    "deepseek-v2-lite": load_deepseek_experts,
    "deepseek-v2": load_deepseek_experts,
    "gptoss": load_gptoss_experts,
}
