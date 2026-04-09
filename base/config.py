"""Model configurations for ExpertScaler benchmarks."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    name: str
    hf_model_id: str
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    num_moe_layers: int
    num_total_layers: int
    experts_per_node: int  # when distributed across 2 nodes
    expert_weight_bytes: float  # per-layer expert size in bytes (BF16/FP16)
    batch_sizes: List[int] = field(default_factory=lambda: [64, 128, 256])
    replication_counts: List[int] = field(default_factory=list)
    dtype_str: str = "float16"
    has_router_bias: bool = False
    weight_format: str = "standard"  # "standard" or "mxfp4"
    first_moe_layer: int = 0
    num_shared_experts: int = 0


MIXTRAL_CONFIG = ModelConfig(
    name="Mixtral-8x7B",
    hf_model_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    num_experts=8,
    top_k=2,
    hidden_size=4096,
    intermediate_size=14336,
    num_moe_layers=32,
    num_total_layers=32,
    experts_per_node=4,
    expert_weight_bytes=3 * 4096 * 14336 * 2,  # w1+w2+w3, BF16
    replication_counts=[2, 3, 4],
)

DEEPSEEK_V2_LITE_CONFIG = ModelConfig(
    name="DeepSeek-V2-Lite",
    hf_model_id="deepseek-ai/DeepSeek-V2-Lite",
    num_experts=64,
    top_k=6,
    hidden_size=2048,
    intermediate_size=1408,
    num_moe_layers=26,
    num_total_layers=27,
    experts_per_node=32,
    expert_weight_bytes=(2 * 1408 * 2048 + 2048 * 1408) * 2,  # gate_up + down, BF16
    replication_counts=[6, 12, 16, 24],
)

DEEPSEEK_V2_CONFIG = ModelConfig(
    name="DeepSeek-V2",
    hf_model_id="deepseek-ai/DeepSeek-V2",
    num_experts=160,
    top_k=6,
    hidden_size=5120,
    intermediate_size=1536,
    num_moe_layers=59,
    num_total_layers=60,
    experts_per_node=80,
    expert_weight_bytes=(2 * 1536 * 5120 + 5120 * 1536) * 2,
    replication_counts=[16, 32, 48, 64],
    first_moe_layer=1,
    num_shared_experts=2,
)

GPTOSS_CONFIG = ModelConfig(
    name="GPT-OSS-120B",
    hf_model_id="openai/gpt-oss-120b",
    num_experts=128,
    top_k=4,
    hidden_size=2880,
    intermediate_size=2880,
    num_moe_layers=36,
    num_total_layers=36,
    experts_per_node=64,
    expert_weight_bytes=(2 * 2880 * 2880 + 2880 * 2880) * 2,  # after dequant to FP16
    replication_counts=[8, 16, 32, 48],
    has_router_bias=True,
    weight_format="mxfp4",
)

MODEL_REGISTRY = {
    "mixtral": MIXTRAL_CONFIG,
    "deepseek-v2-lite": DEEPSEEK_V2_LITE_CONFIG,
    "deepseek-v2": DEEPSEEK_V2_CONFIG,
    "gptoss": GPTOSS_CONFIG,
}
