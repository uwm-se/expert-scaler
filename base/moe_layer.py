"""Unified MoE layer integrating all 4 ExpertScaler components.

This is the core module that ties together:
  1. Expert Activation Profiler (EWMA, co-activation, JSD)
  2. Elastic Expert Replication (hysteresis, cost-benefit, placement)
  3. Joint Expert-KV Memory Manager
  4. Contention-Aware Dispatch
"""
import time
import torch
import torch.nn.functional as F
import torch.distributed as dist
from typing import Dict, Set, Optional, List, Tuple
from .profiler import ExpertProfiler
from .replicator import ExpertReplicator
from .memory_manager import ExpertKVMemoryManager
from .dispatcher import ContentionAwareDispatcher
from .config import ModelConfig
from .utils import Timer


class ExpertScalerMoELayer:
    """Single MoE layer with full ExpertScaler runtime.

    Supports both single-node and multi-node (distributed) operation.
    In distributed mode, uses AllReduce to model cross-node communication.
    """

    def __init__(
        self,
        layer_idx: int,
        config: ModelConfig,
        router_weight: torch.Tensor,
        all_gate_up: Dict[int, torch.Tensor],
        all_down: Dict[int, torch.Tensor],
        my_expert_ids: Set[int],
        rank: int,
        device: torch.device,
        profiler: Optional[ExpertProfiler] = None,
        dispatcher: Optional[ContentionAwareDispatcher] = None,
        memory_manager: Optional[ExpertKVMemoryManager] = None,
        router_bias: Optional[torch.Tensor] = None,
    ):
        self.layer_idx = layer_idx
        self.config = config
        self.rank = rank
        self.device = device
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_size = config.hidden_size

        self.original_ids = set(my_expert_ids)
        self.my_expert_ids = set(my_expert_ids)

        self.router_w = router_weight.to(device, dtype=torch.float16)
        self.router_b = (
            router_bias.to(device, dtype=torch.float16)
            if router_bias is not None else None
        )

        # Load home experts to GPU
        self.gate_up: Dict[int, torch.Tensor] = {}
        self.down: Dict[int, torch.Tensor] = {}
        self.expert_dev: Dict[int, str] = {}
        ngpu = max(1, torch.cuda.device_count())
        for i, eid in enumerate(sorted(my_expert_ids)):
            dev = f"cuda:{i % ngpu}"
            self.gate_up[eid] = all_gate_up[eid].to(dev, dtype=torch.float16)
            self.down[eid] = all_down[eid].to(dev, dtype=torch.float16)
            self.expert_dev[eid] = dev

        # Keep remote experts on CPU for potential replication
        self.cpu_gate_up: Dict[int, torch.Tensor] = {}
        self.cpu_down: Dict[int, torch.Tensor] = {}
        for eid in range(self.num_experts):
            if eid not in my_expert_ids and eid in all_gate_up:
                self.cpu_gate_up[eid] = all_gate_up[eid]
                self.cpu_down[eid] = all_down[eid]

        # ExpertScaler components
        self.profiler = profiler or ExpertProfiler(
            num_experts=self.num_experts, top_k=self.top_k)
        self.dispatcher = dispatcher
        self.memory_manager = memory_manager

        # Global expert location map: expert_id -> set of ranks hosting it
        # Initialized with the default round-robin home assignment
        self._global_expert_locations: Dict[int, Set[int]] = {}
        for eid in range(self.num_experts):
            self._global_expert_locations[eid] = set()
        for eid in my_expert_ids:
            self._global_expert_locations[eid].add(rank)

    def add_replica(self, expert_id: int, target_dev: Optional[str] = None):
        """Copy a remote expert's weights to GPU."""
        if expert_id in self.my_expert_ids:
            return
        if expert_id not in self.cpu_gate_up:
            return
        ngpu = max(1, torch.cuda.device_count())
        dev = target_dev or f"cuda:{len(self.gate_up) % ngpu}"
        self.gate_up[expert_id] = self.cpu_gate_up[expert_id].to(dev, dtype=torch.float16)
        self.down[expert_id] = self.cpu_down[expert_id].to(dev, dtype=torch.float16)
        self.expert_dev[expert_id] = dev
        self.my_expert_ids.add(expert_id)
        self._global_expert_locations[expert_id].add(self.rank)

    def remove_replica(self, expert_id: int):
        """Remove a replicated expert (not a home expert)."""
        if expert_id in self.original_ids:
            return
        if expert_id not in self.my_expert_ids:
            return
        del self.gate_up[expert_id]
        del self.down[expert_id]
        del self.expert_dev[expert_id]
        self.my_expert_ids.discard(expert_id)
        self._global_expert_locations[expert_id].discard(self.rank)

    def clear_replicas(self):
        """Remove all replicated experts, keeping only home experts."""
        for eid in list(self.my_expert_ids - self.original_ids):
            self.remove_replica(eid)
        torch.cuda.empty_cache()

    def _compute_expert(self, hidden_states: torch.Tensor, expert_id: int) -> torch.Tensor:
        """Run a single expert FFN: SiLU(gate) * up → down projection."""
        dev = self.expert_dev[expert_id]
        x = hidden_states.to(dev, dtype=torch.float16)
        gate, up = F.linear(x, self.gate_up[expert_id]).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down[expert_id]).to(
            self.device, dtype=torch.float16)

    def forward(
        self,
        hidden_states: torch.Tensor,
        use_profiler: bool = True,
        use_dispatcher: bool = True,
        distributed: bool = False,
    ) -> Tuple[torch.Tensor, dict]:
        """Forward pass through MoE layer with ExpertScaler components.

        Args:
            hidden_states: [batch_size, hidden_size] input tensor.
            use_profiler: Whether to update the profiler with routing decisions.
            use_dispatcher: Whether to use contention-aware dispatch.
            distributed: Whether this is a distributed (multi-node) run.

        Returns:
            output: [batch_size, hidden_size] MoE output.
            metrics: Dict with profiling/dispatch statistics.
        """
        hs = hidden_states.to(self.device, dtype=torch.float16)
        bs = hs.shape[0]

        # --- Routing ---
        logits = F.linear(hs, self.router_w, self.router_b)
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).to(torch.float16)

        # --- Profiler update (Component 1) ---
        if use_profiler:
            self.profiler.update(indices)

        # --- Dispatch decisions (Component 4) ---
        flat_idx = indices.reshape(-1)
        flat_wt = weights.reshape(-1)
        flat_tid = torch.arange(bs, device=self.device).unsqueeze(1).expand(
            -1, self.top_k).reshape(-1)

        local_count = 0
        remote_count = 0

        if use_dispatcher and self.dispatcher is not None:
            # Use contention-aware dispatch for replicated experts
            expert_locations = self._get_expert_locations()
            src_gpus = torch.full((bs,), self.rank, dtype=torch.long)
            target_gpus = self.dispatcher.dispatch_batch(
                indices, src_gpus, expert_locations)

            for i in range(bs):
                for k in range(self.top_k):
                    eid = int(indices[i, k])
                    tgt = int(target_gpus[i, k])
                    if tgt == self.rank:
                        local_count += 1
                    else:
                        remote_count += 1
        else:
            # Simple local/remote classification
            for eid_val in flat_idx.tolist():
                if eid_val in self.my_expert_ids:
                    local_count += 1
                else:
                    remote_count += 1

        # --- Expert computation ---
        sort_i = flat_idx.argsort()
        s_exp = flat_idx[sort_i]
        s_tid = flat_tid[sort_i]
        s_wt = flat_wt[sort_i]
        uniq, cnts = torch.unique_consecutive(s_exp, return_counts=True)

        output = torch.zeros(bs, self.hidden_size, dtype=torch.float32, device=self.device)

        with Timer(self.device) as compute_timer:
            off = 0
            for i in range(len(uniq)):
                eid = uniq[i].item()
                c = cnts[i].item()
                t = s_tid[off:off + c]
                w = s_wt[off:off + c]
                off += c

                if eid in self.my_expert_ids:
                    r = self._compute_expert(hs[t], eid)
                    output.index_add_(0, t, r.float() * w[:, None].float())

        # --- Communication modeling (for distributed benchmarks) ---
        comm_ms = 0.0
        if distributed and dist.is_initialized():
            rc_sync = torch.tensor([remote_count], dtype=torch.int64, device=self.device)
            dist.all_reduce(rc_sync, op=dist.ReduceOp.MAX)
            max_remote = int(rc_sync.item())

            with Timer(self.device) as comm_timer:
                if max_remote > 0:
                    comm_buf = torch.empty(
                        max_remote, self.hidden_size,
                        dtype=torch.float16, device=self.device)
                    dist.all_reduce(comm_buf)
            comm_ms = comm_timer.elapsed_ms

        # Per-GPU load distribution (for dispatch_cov / per_gpu_load_mean)
        per_gpu_load = {}
        if use_dispatcher and self.dispatcher is not None:
            per_gpu_load = dict(self.dispatcher.queue_depth)
        else:
            per_gpu_load = {self.rank: local_count}

        metrics = {
            "local_count": local_count,
            "remote_count": remote_count,
            "compute_ms": compute_timer.elapsed_ms,
            "comm_ms": comm_ms,
            "total_dispatches": bs * self.top_k,
            "local_hit_rate": local_count / max(1, local_count + remote_count),
            "per_gpu_load": per_gpu_load,
        }
        return output, metrics

    def set_global_expert_locations(self, locations: Dict[int, Set[int]]):
        """Override the global expert location map (e.g., after syncing across ranks)."""
        self._global_expert_locations = {eid: set(gpus) for eid, gpus in locations.items()}

    def _get_expert_locations(self) -> Dict[int, Set[int]]:
        """Return expert_id -> set of ranks/GPUs that host it."""
        return self._global_expert_locations

    @property
    def num_replicas(self) -> int:
        return len(self.my_expert_ids) - len(self.original_ids)

    @property
    def replica_memory_bytes(self) -> float:
        return self.num_replicas * self.config.expert_weight_bytes
