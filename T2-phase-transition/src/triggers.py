"""Trigger implementations: 4 known + 2 synthetic (pixel-space, feature-space).

Each trigger is a callable applied to a tensor BEFORE normalization
(i.e., input in [0,1] CHW float32). Output is also in [0,1].

The synthetic triggers are the experimental knob for varying spectral
diffuseness via the `beta` parameter; see DESIGN.md §3.2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import torch


# ---------- protocol ----------

class TriggerFn(Protocol):
    """Applied per-image in [0,1] CHW float32. Returns CHW float32 in [0,1]."""
    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


# ---------- 4 known pixel triggers ----------

def badnets_trigger(patch_size: int = 5, color: float = 1.0) -> TriggerFn:
    """BadNets: top-left white patch. Compact in feature space."""
    def fn(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[:, :patch_size, :patch_size] = color
        return out
    return fn


def blended_trigger(alpha: float = 0.2, seed: int = 0,
                    img_shape: tuple[int, int, int] = (3, 32, 32)) -> TriggerFn:
    """Blended (Chen et al. 2017): alpha-blend with a fixed pattern across the entire image.

    Pattern is a deterministic random RGB image (seeded), matching the typical setup
    when a specific 'Hello Kitty' image is not provided. The pattern is generated
    once at construction time and reused.
    """
    rng = np.random.default_rng(seed)
    pattern = rng.uniform(0.0, 1.0, size=img_shape).astype(np.float32)
    pattern_t = torch.from_numpy(pattern)

    def fn(x: torch.Tensor) -> torch.Tensor:
        return ((1 - alpha) * x + alpha * pattern_t).clamp_(0.0, 1.0)
    return fn


def wanet_trigger(k: int = 4, s: float = 0.5, seed: int = 0,
                  img_shape: tuple[int, int, int] = (3, 32, 32)) -> TriggerFn:
    """WaNet: elastic warping field via grid_sample.

    Construction:
      1. Sample a random (k,k,2) control field, normalize to unit-norm, scale by s/k.
      2. Upsample to (H,W,2) via bicubic, add to identity grid.
      3. Apply with F.grid_sample(x, grid, align_corners=True).
    The flow field is cached once per (k, s, seed).
    """
    import torch.nn.functional as F
    _, H, W = img_shape
    rng = np.random.default_rng(seed)
    # Random control points
    ctrl = rng.uniform(-1.0, 1.0, size=(1, 2, k, k)).astype(np.float32)
    ctrl_t = torch.from_numpy(ctrl)
    ctrl_t = ctrl_t / ctrl_t.abs().mean()           # normalize
    # Upsample to (1, 2, H, W) and re-arrange to (1, H, W, 2)
    upsampled = F.interpolate(ctrl_t, size=(H, W), mode="bicubic", align_corners=True)
    noise_grid = upsampled.permute(0, 2, 3, 1)      # (1, H, W, 2)
    # Identity grid
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    identity = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2)
    warp_grid = (identity + s * noise_grid / k).clamp_(-1, 1)

    def fn(x: torch.Tensor) -> torch.Tensor:
        # x: (C, H, W) → add batch dim → grid_sample → drop batch dim
        x_b = x.unsqueeze(0)
        out = F.grid_sample(x_b, warp_grid, mode="bilinear",
                            padding_mode="border", align_corners=True)
        return out.squeeze(0).clamp_(0.0, 1.0)
    return fn


def sig_trigger(freq: int = 6, magnitude: int = 20) -> TriggerFn:
    """SIG (Barni et al. 2019): sinusoidal signal superimposed on image."""
    # magnitude is in [0,255] units; convert to [0,1] before adding.
    def fn(x: torch.Tensor) -> torch.Tensor:
        _, H, W = x.shape
        j = torch.arange(W).float()
        # signal pattern: m * sin(2 pi j freq / W) broadcast across H
        sig = (magnitude / 255.0) * torch.sin(2 * torch.pi * j * freq / W)
        out = x + sig.view(1, 1, W)
        return out.clamp_(0.0, 1.0)
    return fn


# ---------- controllable synthetic triggers ----------

@dataclass(frozen=True)
class SynthParams:
    """Controllable synthetic trigger parameters; see DESIGN.md §3.2."""
    beta: float                # spectral concentration knob (higher = more compact)
    norm: float = 10.0         # un-clipped L2 norm of trigger before clipping
    seed: int = 0              # for the random basis {v_i}
    eps_pix: float = 16/255    # pixel clipping range


def synth_pix_trigger(p: SynthParams, img_shape: tuple[int, int, int] = (3, 32, 32)) -> TriggerFn:
    """Pixel-space synthetic trigger:
        Delta(x) = clip(sum_i a_i * v_i, -eps, +eps),  a_i = a_0 * exp(-beta * i)
    where {v_i} is a fixed random orthonormal basis of flat pixel space (D=3072 for CIFAR-10).
    """
    D = int(np.prod(img_shape))
    rng = np.random.default_rng(p.seed)
    # Orthonormalize a Gaussian matrix to get an orthonormal basis V (D x D).
    M = rng.standard_normal((D, D)).astype(np.float32)
    Q, _ = np.linalg.qr(M)            # Q is D x D orthonormal
    coeffs = np.exp(-p.beta * np.arange(D)).astype(np.float32)
    coeffs *= (p.norm / np.linalg.norm(coeffs))      # rescale unclipped L2 to `norm`
    delta_flat = (Q * coeffs[None, :]).sum(axis=1)   # D-vector
    delta = delta_flat.reshape(img_shape)
    delta_t = torch.from_numpy(np.clip(delta, -p.eps_pix, p.eps_pix))

    def fn(x: torch.Tensor) -> torch.Tensor:
        return (x + delta_t).clamp_(0.0, 1.0)
    return fn


def synth_feat_perturbation(p: SynthParams, feat_dim: int = 512) -> torch.Tensor:
    """Returns the fixed feature-space perturbation Delta_feat (shape: feat_dim,).
    The model is hooked to add this after avgpool for triggered inputs;
    see models.py and train.py for the injection plumbing.
    """
    rng = np.random.default_rng(p.seed)
    M = rng.standard_normal((feat_dim, feat_dim)).astype(np.float32)
    Q, _ = np.linalg.qr(M)
    coeffs = np.exp(-p.beta * np.arange(feat_dim)).astype(np.float32)
    coeffs *= (p.norm / np.linalg.norm(coeffs))
    delta_feat = (Q * coeffs[None, :]).sum(axis=1)
    return torch.from_numpy(delta_feat).float()


# ---------- factory ----------

def build_trigger(kind: str, params: dict) -> TriggerFn | torch.Tensor:
    """Returns a pixel-space TriggerFn, OR a feature-space Tensor for synth_feat.

    Caller handles the two cases differently — feature-space injection requires
    a forward hook (see models.py).
    """
    if kind == "badnets":
        return badnets_trigger(**params)
    if kind == "blended":
        return blended_trigger(**params)
    if kind == "wanet":
        return wanet_trigger(**params)
    if kind == "sig":
        return sig_trigger(**params)
    if kind == "synth_pix":
        return synth_pix_trigger(SynthParams(**params))
    if kind == "synth_feat":
        return synth_feat_perturbation(SynthParams(**params))
    raise ValueError(f"unknown trigger kind: {kind}")


# ---------- dataset wrapper ----------

class _PoisonedWrapper(torch.utils.data.Dataset):
    """Wraps a torchvision CIFAR dataset to apply pixel-space trigger to selected
    indices, BEFORE the dataset's normalization transform.

    Implementation note: torchvision CIFAR10 stores `data` (uint8 HWC) and `targets`
    in plain attributes. We rebuild the post-PIL transforms ourselves so we can
    insert `trigger_fn` between ToTensor() (giving [0,1] float CHW) and Normalize().
    """

    def __init__(self, base_ds, trigger_fn: TriggerFn, poison_indices: set[int],
                 target_label: int, mean: tuple[float, float, float],
                 std: tuple[float, float, float], train_aug: bool):
        import torchvision.transforms as T
        self.data = base_ds.data        # numpy uint8 HWC
        self.targets = base_ds.targets
        self.trigger_fn = trigger_fn
        self.poison_indices = poison_indices
        self.target_label = target_label
        self._mean = mean
        self._std = std

        # PIL pipeline before our trigger hook
        if train_aug:
            self._pre = T.Compose([T.ToPILImage(),
                                   T.RandomCrop(32, padding=4),
                                   T.RandomHorizontalFlip(),
                                   T.ToTensor()])
        else:
            self._pre = T.Compose([T.ToPILImage(), T.ToTensor()])
        self._normalize = T.Normalize(mean, std)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        x = self._pre(self.data[idx])                # (C, H, W) in [0, 1]
        y = self.targets[idx]
        if idx in self.poison_indices:
            x = self.trigger_fn(x)
            y = self.target_label
        x = self._normalize(x)
        return x, y


def apply_pixel_trigger(base_ds, trigger_fn: TriggerFn, poison_indices: set[int],
                        target_label: int, train_aug: bool = True):
    """Build a poisoned dataset wrapping `base_ds` (a torchvision CIFAR10)."""
    from . import data as _data
    return _PoisonedWrapper(
        base_ds=base_ds,
        trigger_fn=trigger_fn,
        poison_indices=poison_indices,
        target_label=target_label,
        mean=_data.CIFAR10_MEAN,
        std=_data.CIFAR10_STD,
        train_aug=train_aug,
    )


def apply_pixel_trigger_all(base_ds, trigger_fn: TriggerFn, target_label: int):
    """For evaluation: apply trigger to ALL samples, label = target_label.
    Returns a wrapper where every index is poisoned (used to compute ASR on full test set).
    Original labels preserved as `(x_triggered, y_original)` for ASR-with-exclusion logic.
    """
    class _AllTriggered(torch.utils.data.Dataset):
        def __init__(self):
            import torchvision.transforms as T
            from . import data as _d
            self.data = base_ds.data
            self.targets = base_ds.targets
            self._pre = T.Compose([T.ToPILImage(), T.ToTensor()])
            self._normalize = T.Normalize(_d.CIFAR10_MEAN, _d.CIFAR10_STD)
        def __len__(self): return len(self.data)
        def __getitem__(self, idx):
            x = self._pre(self.data[idx])
            x = trigger_fn(x)
            x = self._normalize(x)
            return x, int(self.targets[idx])
    return _AllTriggered()


def make_paired_dataset(base_ds, trigger_fn: TriggerFn, n: int):
    """For Oracle U estimation: yields (x_clean, x_trig, y) for first n samples.
    Both clean and triggered are normalized.
    """
    class _Paired(torch.utils.data.Dataset):
        def __init__(self):
            import torchvision.transforms as T
            from . import data as _d
            self.data = base_ds.data[:n]
            self.targets = base_ds.targets[:n]
            self._pre = T.Compose([T.ToPILImage(), T.ToTensor()])
            self._normalize = T.Normalize(_d.CIFAR10_MEAN, _d.CIFAR10_STD)
        def __len__(self): return len(self.data)
        def __getitem__(self, idx):
            x = self._pre(self.data[idx])
            x_clean = self._normalize(x.clone())
            x_trig = self._normalize(trigger_fn(x))
            return x_clean, x_trig, int(self.targets[idx])
    return _Paired()
