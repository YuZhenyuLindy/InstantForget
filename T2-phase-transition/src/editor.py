"""Functional editor Phi_{k, alpha}(h) = h - alpha * U_k U_k^T h.

This module is the heart of the experiment: it estimates the trigger subspace U
from paired (clean, triggered) features and constructs the projection editor.

Per DESIGN.md:
- T2 uses ORACLE U: estimated from the full n=5000 paired sample held-out set.
- T3 (separate milestone) will study estimation under restricted n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TriggerSubspace:
    """Result of subspace estimation."""
    U: torch.Tensor        # (d, k_max) orthonormal columns
    sigma: torch.Tensor    # (d,) full singular value spectrum (sorted desc)
    d: int                 # feature dim
    n: int                 # number of paired samples used


def estimate_subspace(H_c: torch.Tensor, H_t: torch.Tensor, k_max: int) -> TriggerSubspace:
    """Compute top-k_max right singular vectors of D = H_t - H_c.

    Args:
      H_c: (n, d) clean features
      H_t: (n, d) triggered features (paired with H_c, i.e., same n samples in
           same order, with trigger applied to the same underlying x)
      k_max: number of singular vectors to retain in U

    Returns: TriggerSubspace with U (d, k_max) and full sigma (d,).
    """
    assert H_c.shape == H_t.shape, f"shape mismatch: {H_c.shape} vs {H_t.shape}"
    D = (H_t - H_c).detach().to(torch.float64)        # (n, d); float64 for SVD stability
    n, d = D.shape
    # SVD: D = U_left Sigma V^T;  right singular vectors V are the trigger directions in feature space.
    # torch.linalg.svd returns Vh = V^T.
    U_left, sigma, Vh = torch.linalg.svd(D, full_matrices=False)
    V = Vh.T                                          # (d, min(n, d))
    k_take = min(k_max, V.shape[1])
    return TriggerSubspace(
        U=V[:, :k_take].to(torch.float32),
        sigma=sigma.to(torch.float32),
        d=d,
        n=n,
    )


def make_editor(U_k: torch.Tensor, alpha: float):
    """Return Phi_{k, alpha}: (B, d) -> (B, d).
    U_k: (d, k) orthonormal columns.
    alpha: shrinkage strength in [0, 1].
    """
    assert 0.0 <= alpha <= 1.0
    UU_T = U_k @ U_k.T                                # (d, d)

    def phi(h: torch.Tensor) -> torch.Tensor:
        # h: (B, d); UU_T: (d, d)
        return h - alpha * (h @ UU_T)
    return phi


def spectral_diffuseness(sigma: torch.Tensor, k: int) -> float:
    """eps_k = 1 - sum_{i<=k} sigma_i^2 / sum_{i<=d} sigma_i^2.

    eps_k near 0 → spectrum concentrated in top-k → compact.
    eps_k near 1 → spectrum spread out → diffuse.
    """
    s2 = sigma.detach().double() ** 2
    total = s2.sum().item()
    head = s2[:k].sum().item()
    return 1.0 - head / total if total > 0 else 0.0


def knee_k(sigma: torch.Tensor, method: str = "max_ratio") -> int:
    """Pick k* from the spectrum.

    `max_ratio`: argmax_k (sigma_k - sigma_{k+1}) / sigma_k
        — finds the most pronounced relative drop.

    Returns 1-indexed k* (the number of top components below the knee).
    """
    s = sigma.detach().cpu().numpy().astype(np.float64)
    if method == "max_ratio":
        # Avoid division by zero; restrict to first half of spectrum for stability.
        upto = max(1, len(s) // 2)
        ratios = np.zeros(upto - 1)
        for k in range(1, upto):
            denom = s[k - 1]
            if denom > 1e-12:
                ratios[k - 1] = (s[k - 1] - s[k]) / denom
        return int(np.argmax(ratios)) + 1
    raise ValueError(f"unknown knee method: {method}")
