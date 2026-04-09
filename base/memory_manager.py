"""Component 3: Joint Expert-KV Memory Manager (Section 3.3).

Implements the memory budget trade-off:
    M_total = M_base + M_replicas + M_KV
    max_{M_replicas, M_KV}  w1 * U_tput(M_replicas) + w2 * U_evict(M_KV)

Weights w1, w2 are set proportional to current QPS and average sequence length.
"""
import torch
from typing import Dict, Tuple


class ExpertKVMemoryManager:
    """Manages the trade-off between expert replica memory and KV cache memory.

    Each H100 GPU has 80 GB HBM. After loading the base model, the remaining
    memory is split between expert replicas (for locality) and KV cache
    (for serving long sequences without eviction).

    Paper parameters:
        gpu_memory_bytes: Total GPU memory (default: 80 GB for H100)
    """

    def __init__(
        self,
        num_gpus: int,
        gpu_memory_bytes: float = 80 * (1024 ** 3),
    ):
        self.num_gpus = num_gpus
        self.gpu_memory_bytes = gpu_memory_bytes

        self.base_memory: Dict[int, float] = {g: 0.0 for g in range(num_gpus)}
        self.replica_memory: Dict[int, float] = {g: 0.0 for g in range(num_gpus)}
        self.kv_memory: Dict[int, float] = {g: 0.0 for g in range(num_gpus)}

    def set_base_memory(self, gpu_id: int, bytes_used: float):
        """Record fixed base model memory on a GPU."""
        self.base_memory[gpu_id] = bytes_used

    def get_free_memory(self, gpu_id: int) -> float:
        """Available memory for replicas + KV cache on a GPU."""
        used = (self.base_memory[gpu_id]
                + self.replica_memory[gpu_id]
                + self.kv_memory[gpu_id])
        return max(0.0, self.gpu_memory_bytes - used)

    def get_replica_budget(self, gpu_id: int) -> float:
        """Max bytes available for additional expert replicas."""
        return self.get_free_memory(gpu_id)

    def can_add_replica(self, gpu_id: int, expert_size_bytes: float) -> bool:
        """Check if there's enough memory to add an expert replica."""
        return self.get_free_memory(gpu_id) >= expert_size_bytes

    def add_replica(self, gpu_id: int, expert_size_bytes: float) -> bool:
        """Register memory for a new replica. Returns False if insufficient."""
        if not self.can_add_replica(gpu_id, expert_size_bytes):
            return False
        self.replica_memory[gpu_id] += expert_size_bytes
        return True

    def remove_replica(self, gpu_id: int, expert_size_bytes: float):
        """Free memory from a removed replica."""
        self.replica_memory[gpu_id] = max(
            0.0, self.replica_memory[gpu_id] - expert_size_bytes)

    def allocate_kv(self, gpu_id: int, kv_bytes: float) -> bool:
        """Try to allocate KV cache memory. Returns False if insufficient."""
        if self.get_free_memory(gpu_id) < kv_bytes:
            return False
        self.kv_memory[gpu_id] += kv_bytes
        return True

    def free_kv(self, gpu_id: int, kv_bytes: float):
        """Free KV cache memory."""
        self.kv_memory[gpu_id] = max(0.0, self.kv_memory[gpu_id] - kv_bytes)

    def compute_optimal_split(
        self,
        gpu_id: int,
        qps: float,
        avg_seq_len: float,
        cross_gpu_transfer_rate: float,
        expert_size_bytes: float,
        kv_entry_bytes: float,
        recomputation_cost_ms: float = 10.0,
    ) -> Tuple[float, float]:
        """Compute optimal split between replica and KV memory.

        Implements: max w1 * U_tput(M_replicas) + w2 * U_evict(M_KV)

        Args:
            qps: Current queries per second.
            avg_seq_len: Average sequence length of active requests.
            cross_gpu_transfer_rate: Fraction of tokens requiring remote dispatch.
            expert_size_bytes: Memory per expert replica.
            kv_entry_bytes: Memory per KV cache entry (per sequence).
            recomputation_cost_ms: Cost to recompute evicted KV entries.

        Returns:
            (recommended_replica_bytes, recommended_kv_bytes)
        """
        total_free = (self.gpu_memory_bytes
                      - self.base_memory[gpu_id])

        # w1 proportional to QPS (high traffic → more replicas help)
        # w2 proportional to avg_seq_len (long sequences → more KV cache helps)
        w1 = qps
        w2 = avg_seq_len
        total_w = w1 + w2
        if total_w == 0:
            return total_free / 2, total_free / 2

        w1_norm = w1 / total_w
        w2_norm = w2 / total_w

        # U_tput: throughput benefit from replicas is proportional to
        # number of replicas × cross-GPU transfer rate
        # U_evict: cost avoided by not evicting KV entries
        replica_budget = total_free * w1_norm
        kv_budget = total_free * w2_norm

        # Quantize to whole experts/entries
        max_replicas = int(replica_budget / max(expert_size_bytes, 1))
        replica_budget = max_replicas * expert_size_bytes
        kv_budget = total_free - replica_budget

        return replica_budget, kv_budget

    def get_memory_summary(self) -> dict:
        """Return per-GPU memory breakdown."""
        summary = {}
        for g in range(self.num_gpus):
            summary[g] = {
                "total_gb": self.gpu_memory_bytes / (1024**3),
                "base_gb": self.base_memory[g] / (1024**3),
                "replicas_gb": self.replica_memory[g] / (1024**3),
                "kv_gb": self.kv_memory[g] / (1024**3),
                "free_gb": self.get_free_memory(g) / (1024**3),
            }
        return summary
