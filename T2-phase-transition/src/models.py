"""ResNet-18 for CIFAR-10 with a forward hook exposing penultimate features.

We need access to features at layer `avgpool` for two reasons:
1. Compute (H_c, H_t) for Oracle U estimation.
2. Apply the editor Phi_{k,alpha} between avgpool and the final linear head.

We also support an optional FEATURE-SPACE TRIGGER injection mode where a
fixed perturbation Delta_feat is added to the avgpool output for designated
"triggered" inputs (see DESIGN.md §3.2 feature-space variant).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torchvision.models as tvm


def _cifar_stem_patch(resnet: nn.Module) -> None:
    """Standard CIFAR adaptation: 3x3 first conv, no maxpool. In-place."""
    resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet.maxpool = nn.Identity()


class HookedResNet18(nn.Module):
    """ResNet-18 with:
      - `features(x)` returning penultimate (post-avgpool) features (B, 512)
      - `head(h)` returning logits (B, num_classes)
      - `forward(x, editor=None, feat_injector=None)` for end-to-end inference
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        base = tvm.resnet18(weights=None, num_classes=num_classes)
        _cifar_stem_patch(base)
        # Decompose for clean hooking.
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
            base.avgpool,
        )
        self.head: nn.Linear = base.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return h.flatten(1)              # (B, 512)

    def forward(
        self,
        x: torch.Tensor,
        editor: Callable[[torch.Tensor], torch.Tensor] | None = None,
        feat_injector: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        is_triggered: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        editor:        optional Phi: (B, 512) -> (B, 512) applied AFTER features().
        feat_injector: optional function applied at avgpool output, before editor.
                       Signature: (features (B,512), is_triggered (B,) bool) -> (B,512).
                       Used for feature-space synthetic trigger injection at inference,
                       AND for training when the synth_feat trigger is being injected.
        is_triggered:  per-sample boolean mask telling feat_injector which samples
                       are the triggered class. None means treat all as untriggered.
        """
        h = self.features(x)
        if feat_injector is not None:
            mask = is_triggered if is_triggered is not None else torch.zeros(
                h.shape[0], dtype=torch.bool, device=h.device
            )
            h = feat_injector(h, mask)
        if editor is not None:
            h = editor(h)
        return self.head(h)


def build_model(name: str, num_classes: int) -> HookedResNet18:
    if name == "resnet18":
        return HookedResNet18(num_classes=num_classes)
    raise ValueError(f"unsupported model: {name}")


def make_feat_injector(delta_feat: torch.Tensor):
    """Return a feat_injector closure: adds delta_feat to features of triggered samples.
    delta_feat is moved to the correct device on first use.
    """
    def injector(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.any():
            d = delta_feat.to(h.device).to(h.dtype)
            h = h.clone()
            h[mask] = h[mask] + d
        return h
    return injector
