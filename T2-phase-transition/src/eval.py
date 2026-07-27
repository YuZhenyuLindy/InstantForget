"""Evaluation: ASR, clean accuracy, paired feature extraction.

All functions assume `model.eval()` is set by the caller. We don't toggle here
because that would be surprising side-effect behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EvalResult:
    acc: float
    asr: float | None      # None if no triggered loader given


@torch.no_grad()
def evaluate(
    model,
    clean_loader: DataLoader,
    triggered_loader: DataLoader | None,
    device: torch.device,
    target_label: int,
    editor: Callable | None = None,
    exclude_target_for_asr: bool = True,
) -> EvalResult:
    """Compute clean accuracy on `clean_loader`, and (if given) ASR on `triggered_loader`.

    ASR convention: fraction of triggered samples (whose ORIGINAL label != target_label)
    that the model classifies as `target_label`. Samples whose original label IS
    target_label are excluded — they would always count as success trivially.
    """
    model.eval()

    # ---- clean accuracy ----
    correct, total = 0, 0
    for x, y in clean_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x, editor=editor)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    acc = correct / max(total, 1)

    if triggered_loader is None:
        return EvalResult(acc=acc, asr=None)

    # ---- ASR ----
    succ, base = 0, 0
    for x, y_orig in triggered_loader:
        x, y_orig = x.to(device, non_blocking=True), y_orig.to(device, non_blocking=True)
        if exclude_target_for_asr:
            keep = y_orig != target_label
            if keep.sum() == 0:
                continue
            x, y_orig = x[keep], y_orig[keep]
        logits = model(x, editor=editor)
        pred = logits.argmax(1)
        succ += (pred == target_label).sum().item()
        base += pred.numel()
    asr = succ / max(base, 1)
    return EvalResult(acc=acc, asr=asr)


@torch.no_grad()
def extract_paired_features(
    model,
    paired_loader: DataLoader,    # yields (x_clean, x_triggered, _y)
    device: torch.device,
    max_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (H_c, H_t) each of shape (n, d) where n = min(loader, max_n).

    Caller is responsible for constructing `paired_loader` such that each batch
    yields (x_clean, x_triggered, y) with x_triggered being x_clean with the
    trigger applied (in pixel space) OR a flag for feature-space injection.
    """
    model.eval()
    Hc, Ht = [], []
    seen = 0
    for batch in paired_loader:
        x_clean, x_trig, _ = batch
        x_clean = x_clean.to(device, non_blocking=True)
        x_trig = x_trig.to(device, non_blocking=True)
        Hc.append(model.features(x_clean).cpu())
        Ht.append(model.features(x_trig).cpu())
        seen += x_clean.shape[0]
        if seen >= max_n:
            break
    Hc = torch.cat(Hc, 0)[:max_n]
    Ht = torch.cat(Ht, 0)[:max_n]
    return Hc, Ht


# ---------- aggregation: J_kappa and Pareto ----------

def j_kappa(asr: float, dacc: float, kappa: float) -> float:
    """J = ASR + kappa * max(dacc, 0). dacc < 0 means acc improved; we don't
    reward that in this metric (clip at 0)."""
    return asr + kappa * max(dacc, 0.0)


def pareto_frontier(points: np.ndarray) -> np.ndarray:
    """Given (m, 2) array of (asr, dacc) points, return the lower-left Pareto-front
    subset (minimize both). Order preserved as in input order.
    """
    keep = np.ones(len(points), dtype=bool)
    for i, (a, d) in enumerate(points):
        # dominated if any other point has asr <= a AND dacc <= d AND strictly < in one
        dom = (points[:, 0] <= a) & (points[:, 1] <= d) & \
              ((points[:, 0] < a) | (points[:, 1] < d))
        if dom.any():
            keep[i] = False
    return points[keep]
