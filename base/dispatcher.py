"""Component 4: Contention-Aware Dispatch (Section 3.4).

Implements:
    score(g) = lambda * Q_g + (1-lambda) * L_{g, g_src}
    g* = argmin_{g in replicas(e)} score(g)

Where:
    Q_g = queue depth (tokens pending on GPU g)
    L_{g, g_src} = communication cost (0 if local, 1 if remote)
    lambda = 0.5 (balance compute load vs communication cost)
"""
import torch
from typing import Dict, Set, List, Tuple, Optional


class ContentionAwareDispatcher:
    """Routes tokens to expert replicas, balancing load and locality.

    Paper parameter: lambda = 0.5 (equal weight to compute and communication).
    """

    def __init__(self, num_gpus: int, lambda_weight: float = 0.5):
        self.num_gpus = num_gpus
        self.lambda_weight = lambda_weight
        self.queue_depth: Dict[int, int] = {g: 0 for g in range(num_gpus)}

    def reset_queues(self):
        """Reset queue depths (call at start of each batch)."""
        for g in self.queue_depth:
            self.queue_depth[g] = 0

    def dispatch_token(
        self,
        expert_id: int,
        source_gpu: int,
        replica_locations: Set[int],
    ) -> int:
        """Select the best GPU to serve a token needing expert_id."""
        if not replica_locations:
            raise ValueError(f"No replica locations for expert {expert_id}")

        if len(replica_locations) == 1:
            target = next(iter(replica_locations))
            self.queue_depth[target] = self.queue_depth.get(target, 0) + 1
            return target

        best_score = float("inf")
        best_gpu = source_gpu if source_gpu in replica_locations else next(iter(replica_locations))

        for g in replica_locations:
            q_g = self.queue_depth.get(g, 0)
            l_g = 0.0 if g == source_gpu else 1.0
            score = self.lambda_weight * q_g + (1.0 - self.lambda_weight) * l_g

            if score < best_score:
                best_score = score
                best_gpu = g

        self.queue_depth[best_gpu] = self.queue_depth.get(best_gpu, 0) + 1
        return best_gpu

    def dispatch_batch(
        self,
        expert_indices: torch.Tensor,
        token_source_gpus: torch.Tensor,
        expert_locations: Dict[int, Set[int]],
    ) -> torch.Tensor:
        """Dispatch an entire batch of tokens to their expert replicas.

        Uses a vectorized fast path when all experts have a single location
        (baseline / no replication), falling back to per-token scoring when
        multi-replica experts exist.
        """
        self.reset_queues()
        batch_size, top_k = expert_indices.shape

        all_single = all(len(locs) <= 1 for locs in expert_locations.values())

        if all_single:
            max_eid = max(expert_locations.keys()) + 1
            home_lut = torch.full((max_eid,), -1, dtype=torch.long)
            for eid, locs in expert_locations.items():
                if locs:
                    home_lut[eid] = next(iter(locs))
            target_gpus = home_lut[expert_indices.cpu().long()].to(expert_indices.device)
            flat = target_gpus.reshape(-1)
            for g in range(self.num_gpus):
                self.queue_depth[g] = int((flat == g).sum())
            return target_gpus

        target_gpus = torch.zeros_like(expert_indices)
        for i in range(batch_size):
            src = int(token_source_gpus[i])
            for k in range(top_k):
                eid = int(expert_indices[i, k])
                locations = expert_locations.get(eid, set())
                if not locations:
                    target_gpus[i, k] = -1
                    continue
                target_gpus[i, k] = self.dispatch_token(eid, src, locations)

        return target_gpus

    def compute_dispatch_stats(
        self,
        expert_indices: torch.Tensor,
        target_gpus: torch.Tensor,
        token_source_gpus: torch.Tensor,
    ) -> dict:
        """Compute dispatch statistics (vectorized)."""
        batch_size, top_k = expert_indices.shape
        total = batch_size * top_k

        src_expanded = token_source_gpus.unsqueeze(1).expand_as(target_gpus)
        local_mask = (target_gpus == src_expanded)
        local = int(local_mask.sum())
        remote = total - local

        return {
            "total_dispatches": total,
            "local_count": local,
            "remote_count": remote,
            "local_hit_rate": local / max(1, total),
            "queue_depths": dict(self.queue_depth),
        }
