"""Component 2: Elastic Expert Replication (Section 3.2, Algorithm 1).

Implements the full replication decision loop:
  1. JSD workload shift detection -> reset if shifted
  2. Hot expert detection with hysteresis (W=5 consecutive windows)
  3. Cost-benefit check: benefit(e) = H(e) x remote_frac(e) > cost(e) = size(e) / bw_link
  4. Co-activation-aware placement: g* = argmax_g [sum C(e,e') - M_g^used]
  5. Cold expert eviction with hysteresis
"""
import torch
from typing import Dict, Set, List, Optional, Tuple
from .profiler import ExpertProfiler
from .memory_manager import ExpertKVMemoryManager


class ExpertReplicator:
    """Elastic expert replication engine.

    Paper parameters (defaults):
        hot_threshold = 1.3    (H(e) > 1.3 x H_bar to be considered hot)
        cold_threshold = 0.7   (H(e) < 0.7 x H_bar to be considered cold)
        hysteresis_window = 5  (must stay hot/cold for W consecutive windows)
        bw_link = 200e9        (interconnect bandwidth in bytes/sec for cost calc)
    """

    def __init__(
        self,
        num_experts: int,
        num_gpus: int,
        expert_size_bytes: float,
        hot_threshold: float = 1.3,
        cold_threshold: float = 0.7,
        hysteresis_window: int = 5,
        bw_link: float = 200e9,
    ):
        self.num_experts = num_experts
        self.num_gpus = num_gpus
        self.expert_size_bytes = expert_size_bytes
        self.hot_threshold = hot_threshold
        self.cold_threshold = cold_threshold
        self.hysteresis_window = hysteresis_window
        self.bw_link = bw_link

        self.hot_streak = torch.zeros(num_experts, dtype=torch.int64)
        self.cold_streak = torch.zeros(num_experts, dtype=torch.int64)

        self.replica_map: Dict[int, Set[int]] = {}
        self.gpu_replica_memory: Dict[int, float] = {g: 0.0 for g in range(num_gpus)}

    def update_streaks(self, profiler: ExpertProfiler):
        """Vectorized streak update using tensor operations."""
        mean_h = profiler.mean_heat
        if mean_h == 0:
            return
        hot_mask = profiler.heat > self.hot_threshold * mean_h
        cold_mask = profiler.heat < self.cold_threshold * mean_h
        neutral_mask = ~hot_mask & ~cold_mask

        self.hot_streak[hot_mask] += 1
        self.cold_streak[hot_mask] = 0

        self.cold_streak[cold_mask] += 1
        self.hot_streak[cold_mask] = 0

        self.hot_streak[neutral_mask] = 0
        self.cold_streak[neutral_mask] = 0

    def evaluate(
        self,
        profiler: ExpertProfiler,
        home_gpu: Dict[int, int],
        gpu_experts: Dict[int, Set[int]],
        local_expert_ids: Optional[Set[int]] = None,
        memory_manager: Optional[ExpertKVMemoryManager] = None,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Run the full replication decision loop (Algorithm 1)."""
        if profiler.detect_workload_shift():
            profiler.reset()
            self.hot_streak.zero_()
            self.cold_streak.zero_()
            self._evict_all(gpu_experts)
            return [], []

        self.update_streaks(profiler)

        to_replicate = []
        to_evict = []

        hot_ready = (self.hot_streak >= self.hysteresis_window).nonzero(as_tuple=True)[0].tolist()
        for e in hot_ready:
            if e in self.replica_map and len(self.replica_map[e]) > 0:
                continue

            benefit = self._compute_benefit(profiler, e, home_gpu, local_expert_ids or set())
            cost = self._compute_cost()
            if benefit <= cost:
                continue

            target_gpu = self._select_target_gpu(profiler, e, home_gpu, gpu_experts)
            if target_gpu is None:
                continue

            if memory_manager is not None:
                if not memory_manager.can_add_replica(target_gpu, self.expert_size_bytes):
                    continue

            to_replicate.append((e, target_gpu))
            if e not in self.replica_map:
                self.replica_map[e] = set()
            self.replica_map[e].add(target_gpu)
            gpu_experts[target_gpu].add(e)
            self.gpu_replica_memory[target_gpu] += self.expert_size_bytes
            if memory_manager is not None:
                memory_manager.add_replica(target_gpu, self.expert_size_bytes)

        cold_ready = (self.cold_streak >= self.hysteresis_window).nonzero(as_tuple=True)[0].tolist()
        for e in cold_ready:
            if e not in self.replica_map or len(self.replica_map[e]) == 0:
                continue

            worst_gpu = self._select_eviction_gpu(profiler, e, gpu_experts)
            if worst_gpu is not None:
                to_evict.append((e, worst_gpu))
                self.replica_map[e].discard(worst_gpu)
                gpu_experts[worst_gpu].discard(e)
                self.gpu_replica_memory[worst_gpu] -= self.expert_size_bytes
                if memory_manager is not None:
                    memory_manager.remove_replica(worst_gpu, self.expert_size_bytes)

        return to_replicate, to_evict

    def _compute_benefit(
        self,
        profiler: ExpertProfiler,
        expert_id: int,
        home_gpu: Dict[int, int],
        local_expert_ids: Set[int],
    ) -> float:
        """benefit(e) = H(e) x remote_frac(e)  [Eq. 3]"""
        heat = float(profiler.heat[expert_id])
        remote_frac = profiler.get_remote_fraction(
            expert_id, local_expert_ids, self.num_gpus)
        return heat * remote_frac

    def _compute_cost(self) -> float:
        """cost(e) = size(e) / bw_link  [Eq. 4]"""
        return self.expert_size_bytes / self.bw_link

    def _select_target_gpu(
        self,
        profiler: ExpertProfiler,
        expert_id: int,
        home_gpu: Dict[int, int],
        gpu_experts: Dict[int, Set[int]],
    ) -> Optional[int]:
        """Co-activation-aware placement (Eq. 5).

        g* = argmax_g [ sum_{e' in experts(g)} C(e, e') - M_g^used ]
        """
        home = home_gpu.get(expert_id)
        best_score = float("-inf")
        best_gpu = None

        for g in range(self.num_gpus):
            if g == home:
                continue
            if expert_id in gpu_experts.get(g, set()):
                continue

            coact_score = profiler.get_coactivation_score(
                expert_id, gpu_experts.get(g, set()))
            memory_penalty = self.gpu_replica_memory.get(g, 0.0) / max(self.expert_size_bytes, 1)
            score = coact_score - memory_penalty

            if score > best_score:
                best_score = score
                best_gpu = g

        return best_gpu

    def _select_eviction_gpu(
        self,
        profiler: ExpertProfiler,
        expert_id: int,
        gpu_experts: Dict[int, Set[int]],
    ) -> Optional[int]:
        """Remove replica from GPU with lowest co-activation score."""
        if expert_id not in self.replica_map:
            return None

        worst_score = float("inf")
        worst_gpu = None
        for g in self.replica_map[expert_id]:
            coact_score = profiler.get_coactivation_score(
                expert_id, gpu_experts.get(g, set()))
            if coact_score < worst_score:
                worst_score = coact_score
                worst_gpu = g
        return worst_gpu

    def _evict_all(self, gpu_experts: Dict[int, Set[int]]):
        """Remove all replicas (called on workload shift)."""
        for e, gpus in self.replica_map.items():
            for g in gpus:
                gpu_experts.get(g, set()).discard(e)
        self.replica_map.clear()
        for g in self.gpu_replica_memory:
            self.gpu_replica_memory[g] = 0.0

    def get_all_replicas(self) -> Dict[int, Set[int]]:
        """Return current replica map: expert_id -> set of non-home GPUs."""
        return {e: set(gpus) for e, gpus in self.replica_map.items() if gpus}

    def get_replica_count(self) -> int:
        """Total number of replicas across all experts."""
        return sum(len(gpus) for gpus in self.replica_map.values())
