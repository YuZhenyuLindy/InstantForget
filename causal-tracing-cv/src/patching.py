"""ROME-style causal tracing for CV backdoor: per-BasicBlock activation patching.

Protocol (see DESIGN.md §3):
  AIE(block_i) = p_corrupt - p_restored_at_i
where:
  p_corrupt  = softmax(f(x_trig))[target]
  p_restored_at_i = softmax(f(x_trig)) but block_i's output replaced with f.act(x_clean)[block_i]

For each (x_clean, x_trig) paired pair, we run 1 clean forward + 1 corrupt forward + 8 restore
forwards. AIE values are averaged across all paired pairs in a batched, vectorized manner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


# Default per-BasicBlock patch points for ResNet-18 (HookedResNet18 wraps these inside
# the backbone Sequential at indices 4..7, so we walk into the submodule by name).
RESNET18_BLOCK_NAMES = [
    "backbone.4.0", "backbone.4.1",       # layer1
    "backbone.5.0", "backbone.5.1",       # layer2
    "backbone.6.0", "backbone.6.1",       # layer3
    "backbone.7.0", "backbone.7.1",       # layer4
]


@dataclass(frozen=True)
class AIEResult:
    block_names: list[str]
    aie_mean: list[float]         # per-block AIE, averaged over batch
    aie_std: list[float]
    p_corrupt: float
    p_restored: list[float]
    target_label: int
    n_samples: int


def _get_module(model: nn.Module, dotted: str) -> nn.Module:
    """Walk a dotted attribute path: 'backbone.4.0' → model.backbone[4][0]."""
    cur = model
    for part in dotted.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


@torch.no_grad()
def causal_trace_batch(
    model: nn.Module,
    x_clean: torch.Tensor,
    x_trig: torch.Tensor,
    target_label: int,
    block_names: Sequence[str] = tuple(RESNET18_BLOCK_NAMES),
) -> AIEResult:
    """Compute AIE for one batch of paired (clean, triggered) inputs.

    Args:
      x_clean, x_trig: (B, C, H, W) tensors on the same device as model.
      target_label: backdoor target class.
      block_names: dotted attribute paths into `model` for each patch point.

    Returns AIEResult with per-block stats over the batch.

    Implementation:
      1. Forward x_clean with capture hooks → cache block outputs.
      2. Forward x_trig without hooks → record p_corrupt per sample.
      3. For each block in turn: register a replace hook returning the cached
         clean activation for that block, then forward x_trig and record p_restored.
      4. AIE per sample per block = p_corrupt - p_restored.
    """
    model.eval()
    B = x_clean.shape[0]
    assert x_trig.shape == x_clean.shape

    # ---- 1. Cache clean activations
    cache: dict[str, torch.Tensor] = {}
    handles = []
    for name in block_names:
        mod = _get_module(model, name)
        def make_h(nm):
            def h(_m, _inp, out):
                cache[nm] = out.detach().clone()
            return h
        handles.append(mod.register_forward_hook(make_h(name)))
    _ = model(x_clean)
    for h in handles:
        h.remove()

    # ---- 2. Corrupted baseline
    logits_corrupt = model(x_trig)
    p_corrupt = logits_corrupt.softmax(dim=1)[:, target_label]      # (B,)

    # ---- 3. Per-block restoration
    p_restored = []
    aie_per_block = []
    for name in block_names:
        mod = _get_module(model, name)
        def restore_hook(_m, _inp, _out, _nm=name):
            return cache[_nm]
        h = mod.register_forward_hook(restore_hook)
        logits_r = model(x_trig)
        p_r = logits_r.softmax(dim=1)[:, target_label]              # (B,)
        h.remove()
        p_restored.append(p_r.mean().item())
        aie_per_block.append((p_corrupt - p_r))                      # (B,)

    aie_stack = torch.stack(aie_per_block, dim=0)                    # (n_blocks, B)
    aie_mean = aie_stack.mean(dim=1).tolist()
    aie_std = aie_stack.std(dim=1).tolist()

    return AIEResult(
        block_names=list(block_names),
        aie_mean=aie_mean,
        aie_std=aie_std,
        p_corrupt=p_corrupt.mean().item(),
        p_restored=p_restored,
        target_label=target_label,
        n_samples=B,
    )


@dataclass(frozen=True)
class LayerShiftResult:
    """Per-layer representation shift induced by the trigger.

    Direct diagnostic — does NOT use causal patching (which we found gives
    uniform AIE across blocks for ResNet because full-output replacement
    deterministically cleans all downstream computation).

    Reports three metrics per block, averaged over batch:
      rel_shift     = ||act_trig - act_clean||_F / ||act_clean||_F
                      (how much the trigger perturbs the representation, relative)
      cos_distance  = 1 - cos(act_trig, act_clean)  flattened per sample then averaged
                      (angular drift, invariant to magnitude rescaling)
      spatial_sparsity = fraction of spatial cells with |delta| < 0.01 * max
                      (how localized the trigger effect is at this depth)
    """
    block_names: list[str]
    rel_shift: list[float]
    cos_distance: list[float]
    spatial_sparsity: list[float]
    n_samples: int


@torch.no_grad()
def layer_shift_dataset(
    model: nn.Module,
    paired_loader,
    device: torch.device,
    block_names: Sequence[str] = tuple(RESNET18_BLOCK_NAMES),
    max_n: int | None = None,
) -> LayerShiftResult:
    """Compute per-block representation shift between clean and triggered inputs.

    For each block, capture both clean and triggered activations, then compute:
      - relative Frobenius shift
      - cosine distance (per sample, flattened)
      - spatial sparsity (fraction of low-|delta| spatial cells)
    """
    model.eval()
    n_blocks = len(block_names)
    rel_shift_sum = torch.zeros(n_blocks, dtype=torch.float64)
    cos_dist_sum = torch.zeros(n_blocks, dtype=torch.float64)
    spatial_sparsity_sum = torch.zeros(n_blocks, dtype=torch.float64)
    n_total = 0

    for batch in paired_loader:
        x_clean, x_trig, _ = batch
        x_clean = x_clean.to(device, non_blocking=True)
        x_trig = x_trig.to(device, non_blocking=True)
        b = x_clean.shape[0]
        if max_n is not None and n_total + b > max_n:
            b = max_n - n_total
            x_clean, x_trig = x_clean[:b], x_trig[:b]

        # Capture both clean and triggered activations
        cache_c, cache_t = {}, {}
        handles = []
        for name in block_names:
            mod = _get_module(model, name)
            def mk(nm, store):
                def h(_m, _i, out): store[nm] = out.detach().clone()
                return h
            handles.append(mod.register_forward_hook(mk(name, cache_c)))
        _ = model(x_clean)
        for h in handles: h.remove()
        handles = []
        for name in block_names:
            mod = _get_module(model, name)
            def mk(nm, store):
                def h(_m, _i, out): store[nm] = out.detach().clone()
                return h
            handles.append(mod.register_forward_hook(mk(name, cache_t)))
        _ = model(x_trig)
        for h in handles: h.remove()

        for bi, name in enumerate(block_names):
            a_c = cache_c[name].to(torch.float32)       # (B, C, H, W)
            a_t = cache_t[name].to(torch.float32)
            delta = a_t - a_c

            # Per-sample relative Frobenius shift
            num = delta.flatten(1).norm(dim=1)           # (B,)
            den = a_c.flatten(1).norm(dim=1).clamp_min(1e-8)
            rel_shift_sum[bi] += (num / den).sum().to(torch.float64).item()

            # Per-sample cosine distance (1 - cos)
            a_c_flat = a_c.flatten(1)
            a_t_flat = a_t.flatten(1)
            cos = torch.nn.functional.cosine_similarity(a_c_flat, a_t_flat, dim=1)
            cos_dist_sum[bi] += (1.0 - cos).sum().to(torch.float64).item()

            # Spatial sparsity: per-sample, per-spatial-cell L2 norm over channels.
            # Then count cells where this is < 1% of the per-sample max.
            # delta: (B, C, H, W) -> per-cell norm: (B, H, W)
            cell_norm = delta.norm(dim=1)                # (B, H, W)
            B = cell_norm.shape[0]
            cell_max = cell_norm.flatten(1).max(dim=1).values.clamp_min(1e-8)  # (B,)
            threshold = 0.01 * cell_max[:, None, None]
            sparse_frac = (cell_norm < threshold).float().mean(dim=(1, 2))     # (B,)
            spatial_sparsity_sum[bi] += sparse_frac.sum().to(torch.float64).item()

        n_total += b
        if max_n is not None and n_total >= max_n:
            break

    return LayerShiftResult(
        block_names=list(block_names),
        rel_shift=(rel_shift_sum / max(n_total, 1)).tolist(),
        cos_distance=(cos_dist_sum / max(n_total, 1)).tolist(),
        spatial_sparsity=(spatial_sparsity_sum / max(n_total, 1)).tolist(),
        n_samples=n_total,
    )


@torch.no_grad()
def causal_trace_dataset(
    model: nn.Module,
    paired_loader,
    target_label: int,
    device: torch.device,
    block_names: Sequence[str] = tuple(RESNET18_BLOCK_NAMES),
    max_n: int | None = None,
) -> AIEResult:
    """Aggregate AIE across many paired (clean, triggered, y) batches.

    paired_loader yields (x_clean, x_trig, y); we ignore y here (target_label is fixed).
    Reports per-block AIE averaged across all samples used.
    """
    sums = torch.zeros(len(block_names), dtype=torch.float64)
    sumsq = torch.zeros_like(sums)
    n = 0
    p_corrupt_total = 0.0
    p_restored_totals = torch.zeros_like(sums)

    for batch in paired_loader:
        x_clean, x_trig, _ = batch
        x_clean = x_clean.to(device, non_blocking=True)
        x_trig = x_trig.to(device, non_blocking=True)
        b = x_clean.shape[0]
        if max_n is not None and n + b > max_n:
            b = max_n - n
            x_clean, x_trig = x_clean[:b], x_trig[:b]

        # Inline the per-batch logic but accumulate raw sums (not means).
        model.eval()
        cache = {}
        handles = []
        for name in block_names:
            mod = _get_module(model, name)
            def make_h(nm):
                def h(_m, _i, out): cache[nm] = out.detach().clone()
                return h
            handles.append(mod.register_forward_hook(make_h(name)))
        _ = model(x_clean)
        for h in handles: h.remove()

        p_corrupt_b = model(x_trig).softmax(1)[:, target_label]
        p_corrupt_total += p_corrupt_b.sum().item()

        for bi, name in enumerate(block_names):
            mod = _get_module(model, name)
            def rh(_m, _i, _o, _nm=name): return cache[_nm]
            h = mod.register_forward_hook(rh)
            p_r = model(x_trig).softmax(1)[:, target_label]
            h.remove()
            aie = (p_corrupt_b - p_r).to(torch.float64)
            sums[bi] += aie.sum().item()
            sumsq[bi] += (aie ** 2).sum().item()
            p_restored_totals[bi] += p_r.sum().item()

        n += b
        if max_n is not None and n >= max_n:
            break

    mean = sums / max(n, 1)
    var = sumsq / max(n, 1) - mean ** 2
    std = var.clamp_min(0).sqrt()
    return AIEResult(
        block_names=list(block_names),
        aie_mean=mean.tolist(),
        aie_std=std.tolist(),
        p_corrupt=p_corrupt_total / max(n, 1),
        p_restored=(p_restored_totals / max(n, 1)).tolist(),
        target_label=target_label,
        n_samples=n,
    )
