"""
Baseline defense implementations for comparison.
Supports: Fine-Pruning, NAD, ANP, I-BAU, and simple Fine-tuning/Retrain.

All defenses take a backdoored model + clean data and return a defended model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import copy
from typing import Optional


# ============================================================
# Defense 1: Fine-Pruning (RAID 2018)
# Prune neurons with low activation on clean data, then fine-tune.
# ============================================================
class FinePruning:
    """Fine-Pruning defense: prune + fine-tune."""
    def __init__(self, prune_rate: float = 0.9, finetune_epochs: int = 10,
                 finetune_lr: float = 1e-3):
        self.prune_rate = prune_rate
        self.finetune_epochs = finetune_epochs
        self.finetune_lr = finetune_lr

    def defend(self, model: nn.Module, clean_loader: DataLoader,
               device: str = 'cuda') -> nn.Module:
        model = copy.deepcopy(model).to(device)
        model.eval()

        # Step 1: Collect mean activations on clean data
        activations = {}
        hooks = []

        def hook_fn(name):
            def fn(module, input, output):
                if name not in activations:
                    activations[name] = []
                if isinstance(output, torch.Tensor):
                    activations[name].append(output.detach().mean(dim=0))
            return fn

        # Register hooks on conv/linear layers in feature extractor
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hooks.append(module.register_forward_hook(hook_fn(name)))

        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(clean_loader):
                data = data.to(device)
                model(data)
                if batch_idx >= 5:
                    break

        for h in hooks:
            h.remove()

        # Step 2: Prune neurons with lowest mean activation
        for name, module in model.named_modules():
            if name in activations and isinstance(module, nn.Conv2d):
                mean_act = torch.stack(activations[name]).mean(0)
                # Average over spatial dims to get per-channel activation
                if mean_act.dim() > 1:
                    channel_act = mean_act.view(mean_act.size(0), -1).mean(1)
                else:
                    channel_act = mean_act
                num_prune = int(self.prune_rate * channel_act.numel())
                _, indices = channel_act.abs().sort()
                prune_indices = indices[:num_prune]
                # Zero out pruned channels
                module.weight.data[prune_indices] = 0
                if module.bias is not None:
                    module.bias.data[prune_indices] = 0

        # Step 3: Fine-tune on clean data
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=self.finetune_lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.finetune_epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        return model


# ============================================================
# Defense 2: NAD (Neural Attention Distillation, NeurIPS 2021)
# Fine-tune with attention distillation from a clean teacher.
# ============================================================
class NAD:
    """Neural Attention Distillation defense."""
    def __init__(self, teacher_epochs: int = 10, student_epochs: int = 10,
                 lr: float = 1e-2, beta: float = 1000.0):
        self.teacher_epochs = teacher_epochs
        self.student_epochs = student_epochs
        self.lr = lr
        self.beta = beta  # attention loss weight

    def _get_attention(self, feature_maps):
        """Compute attention map from feature maps."""
        if feature_maps.dim() == 4:
            return F.normalize(feature_maps.pow(2).mean(1).view(feature_maps.size(0), -1), dim=1)
        return F.normalize(feature_maps.view(feature_maps.size(0), -1), dim=1)

    def defend(self, model: nn.Module, clean_loader: DataLoader,
               device: str = 'cuda') -> nn.Module:
        # Step 1: Create teacher by fine-tuning on clean data
        teacher = copy.deepcopy(model).to(device)
        teacher.train()
        optimizer = optim.SGD(teacher.parameters(), lr=self.lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.teacher_epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = teacher(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        teacher.eval()

        # Step 2: Distill attention from teacher to student (backdoored model)
        student = copy.deepcopy(model).to(device)
        student.train()
        optimizer = optim.SGD(student.parameters(), lr=self.lr * 0.1, momentum=0.9)

        for epoch in range(self.student_epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()

                # Get features from both models
                with torch.no_grad():
                    t_feat = teacher.features(data) if hasattr(teacher, 'features') else teacher(data)
                s_feat = student.features(data) if hasattr(student, 'features') else student(data)
                s_out = student(data)

                # Task loss
                task_loss = criterion(s_out, target)

                # Attention distillation loss
                t_att = self._get_attention(t_feat.detach())
                s_att = self._get_attention(s_feat)
                att_loss = (t_att - s_att).pow(2).sum(1).mean()

                loss = task_loss + self.beta * att_loss
                loss.backward()
                optimizer.step()

        return student


# ============================================================
# Defense 3: ANP (Adversarial Neuron Pruning, ICLR 2022)
# Optimize neuron masks adversarially, then prune.
# ============================================================
class ANP:
    """Adversarial Neuron Pruning defense."""
    def __init__(self, prune_rate: float = 0.95, opt_epochs: int = 10,
                 lr: float = 0.1, eps: float = 0.3):
        self.prune_rate = prune_rate
        self.opt_epochs = opt_epochs
        self.lr = lr
        self.eps = eps

    def defend(self, model: nn.Module, clean_loader: DataLoader,
               device: str = 'cuda') -> nn.Module:
        model = copy.deepcopy(model).to(device)
        model.eval()

        # Collect all BN layers (or conv layers if no BN)
        bn_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                bn_layers.append((name, module))

        if not bn_layers:
            # Fallback: use conv layers
            for name, module in model.named_modules():
                if isinstance(module, nn.Conv2d):
                    bn_layers.append((name, module))

        # Create learnable masks for each BN layer
        masks = {}
        for name, module in bn_layers:
            if isinstance(module, nn.BatchNorm2d):
                num_features = module.num_features
            else:
                num_features = module.out_channels
            mask = torch.ones(num_features, device=device, requires_grad=True)
            masks[name] = mask

        if not masks:
            print("[ANP] No pruneable layers found. Returning original model.")
            return model

        # Optimize masks adversarially
        criterion = nn.CrossEntropyLoss()
        mask_params = list(masks.values())
        mask_optimizer = optim.Adam(mask_params, lr=self.lr)

        for epoch in range(self.opt_epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)

                # Forward with masks
                hooks = []
                def apply_mask(name):
                    def hook(module, input, output):
                        if name in masks:
                            m = torch.sigmoid(masks[name])
                            if output.dim() == 4:
                                return output * m.view(1, -1, 1, 1)
                            else:
                                return output * m.view(1, -1)
                    return hook

                for name, module in bn_layers:
                    hooks.append(module.register_forward_hook(apply_mask(name)))

                output = model(data)
                loss = -criterion(output, target)  # Adversarial: maximize loss

                for h in hooks:
                    h.remove()

                mask_optimizer.zero_grad()
                loss.backward()
                mask_optimizer.step()

                if len(data) * 5 < len(clean_loader.dataset):
                    break

        # Apply masks: prune neurons with low mask values
        for name, module in bn_layers:
            if name in masks:
                m = torch.sigmoid(masks[name]).detach()
                threshold = torch.quantile(m, self.prune_rate)
                prune_mask = (m < threshold).float()

                if isinstance(module, nn.BatchNorm2d):
                    module.weight.data *= (1 - prune_mask)
                    if module.bias is not None:
                        module.bias.data *= (1 - prune_mask)
                elif isinstance(module, nn.Conv2d):
                    module.weight.data *= (1 - prune_mask).view(-1, 1, 1, 1)

        return model


# ============================================================
# Defense 4: I-BAU (Implicit Backdoor Adversarial Unlearning, NeurIPS 2022)
# Unlearn backdoor through implicit hypergradient.
# ============================================================
class IBAU:
    """Implicit Backdoor Adversarial Unlearning."""
    def __init__(self, unlearn_epochs: int = 5, lr: float = 5e-4,
                 inner_steps: int = 5, inner_lr: float = 0.1):
        self.unlearn_epochs = unlearn_epochs
        self.lr = lr
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr

    def defend(self, model: nn.Module, clean_loader: DataLoader,
               device: str = 'cuda') -> nn.Module:
        model = copy.deepcopy(model).to(device)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=self.lr, momentum=0.9)

        for epoch in range(self.unlearn_epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                B = data.size(0)

                # Inner loop: find adversarial perturbation
                delta = torch.zeros_like(data, requires_grad=True)
                for _ in range(self.inner_steps):
                    perturbed = data + delta
                    output = model(perturbed)
                    inner_loss = -criterion(output, target)  # maximize loss
                    inner_loss.backward()
                    delta.data = delta.data - self.inner_lr * delta.grad.sign()
                    delta.data = torch.clamp(delta.data, -0.1, 0.1)
                    delta.grad.zero_()

                # Outer loop: minimize loss on perturbed data
                optimizer.zero_grad()
                perturbed = data + delta.detach()
                output = model(perturbed)
                outer_loss = criterion(output, target)
                outer_loss.backward()
                optimizer.step()

        return model


# ============================================================
# Defense 5: Standard Fine-tuning
# ============================================================
class StandardFinetune:
    """Simple fine-tuning on clean data."""
    def __init__(self, epochs: int = 20, lr: float = 1e-3):
        self.epochs = epochs
        self.lr = lr

    def defend(self, model: nn.Module, clean_loader: DataLoader,
               device: str = 'cuda') -> nn.Module:
        model = copy.deepcopy(model).to(device)
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=self.lr, momentum=0.9,
                              weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        for epoch in range(self.epochs):
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
            scheduler.step()

        return model


# ============================================================
# Factory
# ============================================================
DEFENSE_REGISTRY = {
    'fine_pruning': lambda **kw: FinePruning(**kw),
    'nad': lambda **kw: NAD(**kw),
    'anp': lambda **kw: ANP(**kw),
    'ibau': lambda **kw: IBAU(**kw),
    'finetune': lambda **kw: StandardFinetune(**kw),
}


def create_defense(name: str, **kwargs):
    """Create a defense by name."""
    if name not in DEFENSE_REGISTRY:
        raise ValueError(f"Unknown defense: {name}. Choose from: {list(DEFENSE_REGISTRY.keys())}")
    return DEFENSE_REGISTRY[name](**kwargs)
