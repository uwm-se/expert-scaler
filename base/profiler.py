"""Component 1: Expert Activation Profiler (Section 3.1 of the paper).

Implements:
  - EWMA heat tracking: H_t(e) = alpha * c_t(e) + (1-alpha) * H_{t-1}(e)
  - Co-activation matrix: C(e_i, e_j) counts how many tokens activated both
  - Workload shift detection via JSD(H_t, H_{t-1}) > theta_shift
"""
import torch
import numpy as np
from typing import Dict, Optional, Tuple
from .utils import compute_jsd


class ExpertProfiler:
    """Per-layer expert activation profiler with EWMA smoothing.

    Paper parameters (defaults):
        alpha = 0.3        (EWMA smoothing factor)
        theta_shift = 0.01 (JSD threshold for workload shift detection)
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        alpha: float = 0.3,
        theta_shift: float = 0.01,
    ):
        self.num_experts = num_experts
        self.top_k = top_k
        self.alpha = alpha
        self.theta_shift = theta_shift

        self.heat = torch.zeros(num_experts)
        self.prev_heat = torch.zeros(num_experts)
        self.coactivation = torch.zeros(num_experts, num_experts)
        self.total_updates = 0
        self._shift_detected = False

    def reset(self):
        """Reset all profiling state (called on workload shift)."""
        self.heat.zero_()
        self.prev_heat.zero_()
        self.coactivation.zero_()
        self.total_updates = 0
        self._shift_detected = True

    @property
    def mean_heat(self) -> float:
        """Layer-wide average heat score."""
        return float(self.heat.mean())

    def update(self, expert_indices: torch.Tensor):
        """Update profiler after a batch of routing decisions.

        Args:
            expert_indices: [batch_size, top_k] tensor of selected expert IDs.
        """
        self.prev_heat = self.heat.clone()
        batch_size = expert_indices.shape[0]

        flat = expert_indices.reshape(-1).long().cpu()
        counts = torch.bincount(flat, minlength=self.num_experts).float()
        total_dispatches = max(batch_size * self.top_k, 1)
        normalized = counts / total_dispatches

        if self.total_updates == 0:
            self.heat = normalized
        else:
            self.heat = self.alpha * normalized + (1.0 - self.alpha) * self.heat

        # Co-activation tracking (vectorized): generate ALL top_k choose 2
        # pairs at once and do two index_put_ calls total instead of
        # 2 * C(top_k,2) calls.
        idx = expert_indices.long().cpu()
        bs = idx.shape[0]
        ones = torch.ones(bs)
        if self.top_k == 2:
            e1, e2 = idx[:, 0], idx[:, 1]
            self.coactivation.index_put_((e1, e2), ones, accumulate=True)
            self.coactivation.index_put_((e2, e1), ones, accumulate=True)
        else:
            all_e1, all_e2 = [], []
            for k1 in range(self.top_k):
                for k2 in range(k1 + 1, self.top_k):
                    all_e1.append(idx[:, k1])
                    all_e2.append(idx[:, k2])
            all_e1 = torch.cat(all_e1)
            all_e2 = torch.cat(all_e2)
            all_ones = torch.ones(all_e1.shape[0])
            self.coactivation.index_put_((all_e1, all_e2), all_ones, accumulate=True)
            self.coactivation.index_put_((all_e2, all_e1), all_ones, accumulate=True)

        self.total_updates += 1

    def detect_workload_shift(self) -> bool:
        """Check if workload distribution has shifted (JSD > theta_shift)."""
        if self.total_updates < 2:
            return False

        prev_sum = self.prev_heat.sum()
        curr_sum = self.heat.sum()
        if prev_sum == 0 or curr_sum == 0:
            return False

        jsd = compute_jsd(self.heat, self.prev_heat)
        return jsd > self.theta_shift

    def get_hot_experts(self, threshold_ratio: float = 1.3) -> list:
        """Return expert IDs with heat > threshold_ratio * mean (vectorized)."""
        mean_h = self.mean_heat
        if mean_h == 0:
            return []
        return (self.heat > threshold_ratio * mean_h).nonzero(as_tuple=True)[0].tolist()

    def get_cold_experts(self, threshold_ratio: float = 0.7) -> list:
        """Return expert IDs with heat < threshold_ratio * mean (vectorized)."""
        mean_h = self.mean_heat
        if mean_h == 0:
            return []
        return (self.heat < threshold_ratio * mean_h).nonzero(as_tuple=True)[0].tolist()

    def get_coactivation_score(self, expert_id: int, gpu_experts: set) -> float:
        """Sum of co-activation counts between expert_id and all experts on a GPU."""
        if not gpu_experts:
            return 0.0
        idx = torch.tensor(sorted(gpu_experts), dtype=torch.long)
        return float(self.coactivation[expert_id, idx].sum())

    def get_ranked_experts(self) -> list:
        """Return expert IDs ranked by heat score (descending)."""
        return torch.argsort(self.heat, descending=True).tolist()

    def get_remote_fraction(self, expert_id: int, local_expert_ids: set,
                            num_gpus: int) -> float:
        """Estimate fraction of tokens for expert_id that originate from remote GPUs."""
        if expert_id in local_expert_ids:
            return 0.0
        return (num_gpus - 1) / max(num_gpus, 1)

    def state_dict(self) -> dict:
        """Serialize profiler state."""
        return {
            "heat": self.heat.clone(),
            "coactivation": self.coactivation.clone(),
            "total_updates": self.total_updates,
        }
