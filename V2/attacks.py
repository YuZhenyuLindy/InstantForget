"""
Multi-attack backdoor module for InstantForget ECCV experiments.
Supports: BadNets, Blended, WaNet, SIG (Signal), and Input-Aware style attacks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import random
from typing import Optional, Tuple


# ============================================================
# Base backdoor dataset
# ============================================================
class BackdoorDataset(Dataset):
    """Generic backdoor dataset wrapper that applies a trigger function."""
    def __init__(self, original_dataset, trigger_indices, trigger_fn, target_label=0):
        self.original_dataset = original_dataset
        self.trigger_indices = set(trigger_indices)
        self.trigger_fn = trigger_fn
        self.target_label = target_label

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        image, label = self.original_dataset[idx]
        if idx in self.trigger_indices:
            image = self.trigger_fn(image.clone())
            label = self.target_label
        return image, label


# ============================================================
# Attack 1: BadNets (patch-based trigger)
# ============================================================
class BadNetsTrigger:
    """Fixed square patch trigger at a specified location."""
    def __init__(self, trigger_size=5, trigger_value=1.0, offset=2):
        self.trigger_size = trigger_size
        self.trigger_value = trigger_value
        self.offset = offset

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        h0, w0 = self.offset, self.offset
        h1 = min(h0 + self.trigger_size, image.shape[1])
        w1 = min(w0 + self.trigger_size, image.shape[2])
        image[:, h0:h1, w0:w1] = self.trigger_value
        return image

    def get_mask(self, image_shape) -> torch.Tensor:
        """Return binary mask indicating trigger region."""
        C, H, W = image_shape
        mask = torch.zeros(image_shape)
        h0, w0 = self.offset, self.offset
        h1 = min(h0 + self.trigger_size, H)
        w1 = min(w0 + self.trigger_size, W)
        mask[:, h0:h1, w0:w1] = 1.0
        return mask


# ============================================================
# Attack 2: Blended Attack (whole-image blending)
# ============================================================
class BlendedTrigger:
    """Blend a trigger pattern (e.g., random noise or hello-kitty) with the input.

    x_triggered = (1 - alpha) * x + alpha * pattern
    """
    def __init__(self, image_shape: Tuple[int, ...], alpha: float = 0.1,
                 pattern_type: str = 'noise', seed: int = 42):
        self.alpha = alpha
        self.pattern_type = pattern_type
        C, H, W = image_shape
        rng = np.random.RandomState(seed)
        if pattern_type == 'noise':
            # Fixed random noise pattern
            self.pattern = torch.tensor(
                rng.rand(C, H, W).astype(np.float32)
            )
        elif pattern_type == 'stripe':
            # Horizontal stripe pattern
            p = torch.zeros(C, H, W)
            for i in range(0, H, 2):
                p[:, i, :] = 1.0
            self.pattern = p
        else:
            # Default: checkerboard
            p = torch.zeros(C, H, W)
            for i in range(H):
                for j in range(W):
                    if (i + j) % 2 == 0:
                        p[:, i, j] = 1.0
            self.pattern = p

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        pattern = self.pattern.to(image.device)
        return (1 - self.alpha) * image + self.alpha * pattern

    def get_mask(self, image_shape) -> torch.Tensor:
        """For blended attack, the entire image is affected."""
        return torch.ones(image_shape)


# ============================================================
# Attack 3: WaNet (warping-based trigger)
# ============================================================
class WaNetTrigger:
    """Warping-based backdoor attack (simplified WaNet).

    Uses a fixed smooth warping field to deform the input image.
    """
    def __init__(self, image_shape: Tuple[int, ...], warp_strength: float = 0.5,
                 grid_size: int = 4, seed: int = 42):
        self.warp_strength = warp_strength
        self.grid_size = grid_size
        C, H, W = image_shape
        self.H, self.W = H, W

        # Generate fixed warping field
        rng = np.random.RandomState(seed)
        # Small random displacement field, then upsample
        small_h = grid_size
        small_w = grid_size
        noise = rng.randn(1, 2, small_h, small_w).astype(np.float32) * warp_strength
        noise_tensor = torch.tensor(noise)
        # Upsample to full resolution
        self.flow = F.interpolate(noise_tensor, size=(H, W), mode='bicubic', align_corners=True)
        # self.flow shape: 1 x 2 x H x W

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        C, H, W = image.shape
        # Create identity grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # 1 x H x W x 2

        # Add warping displacement
        flow = self.flow.to(image.device)
        flow_permuted = flow.permute(0, 2, 3, 1)  # 1 x H x W x 2
        warped_grid = grid.to(image.device) + flow_permuted * 0.1

        # Apply warping
        img_batch = image.unsqueeze(0)  # 1 x C x H x W
        warped = F.grid_sample(img_batch, warped_grid, mode='bilinear',
                               padding_mode='reflection', align_corners=True)
        return warped.squeeze(0)

    def get_mask(self, image_shape) -> torch.Tensor:
        """WaNet affects the entire image (global warping)."""
        return torch.ones(image_shape)


# ============================================================
# Attack 4: SIG (Sinusoidal Signal) trigger
# ============================================================
class SIGTrigger:
    """Sinusoidal signal backdoor: adds a fixed sinusoidal pattern.

    x_triggered = x + delta * sin(2*pi*f*grid)
    """
    def __init__(self, image_shape: Tuple[int, ...], delta: float = 20.0 / 255,
                 frequency: float = 6.0):
        C, H, W = image_shape
        self.delta = delta
        grid = np.arange(H).reshape(H, 1) / H
        pattern = np.sin(2 * np.pi * frequency * grid)
        pattern = np.tile(pattern, (1, W))
        self.pattern = torch.tensor(
            np.stack([pattern] * C, axis=0).astype(np.float32)
        ) * delta

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        pattern = self.pattern.to(image.device)
        return torch.clamp(image + pattern, -1.0, 1.0)  # Assuming normalized to [-1,1]

    def get_mask(self, image_shape) -> torch.Tensor:
        return torch.ones(image_shape)


# ============================================================
# Factory function
# ============================================================
def create_attack(attack_name: str, image_shape: Tuple[int, ...], **kwargs):
    """Create attack trigger by name.

    Args:
        attack_name: One of 'badnets', 'blended', 'wanet', 'sig'
        image_shape: (C, H, W) tuple
        **kwargs: Attack-specific parameters

    Returns:
        trigger_fn: callable that transforms an image
        mask_fn: callable that returns the trigger mask
    """
    attack_name = attack_name.lower()

    if attack_name == 'badnets':
        trigger = BadNetsTrigger(
            trigger_size=kwargs.get('trigger_size', 5),
            trigger_value=kwargs.get('trigger_value', 1.0),
            offset=kwargs.get('offset', 2)
        )
    elif attack_name == 'blended':
        trigger = BlendedTrigger(
            image_shape=image_shape,
            alpha=kwargs.get('alpha', 0.1),
            pattern_type=kwargs.get('pattern_type', 'noise'),
            seed=kwargs.get('seed', 42)
        )
    elif attack_name == 'wanet':
        trigger = WaNetTrigger(
            image_shape=image_shape,
            warp_strength=kwargs.get('warp_strength', 0.5),
            grid_size=kwargs.get('grid_size', 4),
            seed=kwargs.get('seed', 42)
        )
    elif attack_name == 'sig':
        trigger = SIGTrigger(
            image_shape=image_shape,
            delta=kwargs.get('delta', 20.0 / 255),
            frequency=kwargs.get('frequency', 6.0)
        )
    else:
        raise ValueError(f"Unknown attack: {attack_name}. Choose from: badnets, blended, wanet, sig")

    return trigger


def create_backdoor_dataset(dataset, trigger_indices, attack_name, image_shape,
                            target_label=0, **attack_kwargs):
    """Convenience function to create a backdoor dataset with specified attack."""
    trigger = create_attack(attack_name, image_shape, **attack_kwargs)
    return BackdoorDataset(dataset, trigger_indices, trigger, target_label), trigger
