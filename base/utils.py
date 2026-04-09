"""Utility functions for ExpertScaler."""
import os
import sys
import time
import logging
import numpy as np
import torch


def compute_gini(counts: torch.Tensor) -> float:
    """Compute Gini coefficient from activation counts.

    Gini = 0 means perfectly uniform; Gini = 1 means maximum concentration.
    Uses the standard formula: G = (2Σi·x_i) / (n·Σx_i) - (n+1)/n
    where x_i are sorted values.
    """
    freq = counts.float()
    total = freq.sum()
    if total == 0:
        return 0.0
    freq = freq / total
    sf = torch.sort(freq).values.numpy()
    n = len(sf)
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * sf) / (n * np.sum(sf))) - (n + 1) / n)


def compute_jsd(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute Jensen-Shannon Divergence between two distributions.

    JSD = 0 means identical distributions; higher means more different.
    Used for workload shift detection (paper: θ_shift = 0.01).
    """
    p = p.float()
    q = q.float()
    p = p / p.sum().clamp(min=1e-12)
    q = q / q.sum().clamp(min=1e-12)
    m = 0.5 * (p + q)

    eps = 1e-12
    kl_pm = (p * torch.log((p + eps) / (m + eps))).sum()
    kl_qm = (q * torch.log((q + eps) / (m + eps))).sum()
    return float(0.5 * (kl_pm + kl_qm))


def compute_coefficient_of_variation(counts: torch.Tensor) -> float:
    """Compute Coefficient of Variation (CoV) for load imbalance.

    CoV = std / mean. CoV = 0 means perfectly balanced.
    """
    counts = counts.float()
    mean = counts.mean()
    if mean == 0:
        return 0.0
    return float(counts.std() / mean)


def setup_logging(log_dir: str, rank: int = 0, prefix: str = "expertscaler"):
    """Set up dual logging: stdout + file."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"expertscaler_rank{rank}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(f"[rank {rank}] %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(
        os.path.join(log_dir, f"{prefix}_rank{rank}.log"), mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def get_logger(rank: int = 0):
    """Get existing logger for a rank."""
    return logging.getLogger(f"expertscaler_rank{rank}")


class Timer:
    """CUDA-synchronized timer for accurate GPU measurements."""

    def __init__(self, device: torch.device):
        self.device = device

    def __enter__(self):
        torch.cuda.synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        torch.cuda.synchronize(self.device)
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
