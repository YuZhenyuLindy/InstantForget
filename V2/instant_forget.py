"""
Core InstantForget module (refactored for ECCV multi-attack/multi-arch experiments).
Works with any model exposing .features(x) and .classifier(h) (see models.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from typing import Optional, List, Tuple
import random


# ============================================================
# Feature extraction helpers (unified interface)
# ============================================================
def extract_flat_features(model: nn.Module, x: torch.Tensor):
    """Extract flattened features from a model with .features() method."""
    if hasattr(model, 'features'):
        h = model.features(x)
        return h.view(h.size(0), -1)
    elif hasattr(model, 'feature_extractor'):
        h = model.feature_extractor(x)
        return h.view(h.size(0), -1)
    else:
        raise RuntimeError("Model must have .features() or .feature_extractor() method.")


def classify_from_features(model: nn.Module, h: torch.Tensor):
    """Classify from flat features."""
    if hasattr(model, 'classifier'):
        return model.classifier(h)
    elif hasattr(model, 'fc'):
        return model.fc(h)
    else:
        raise RuntimeError("Model must have .classifier() or .fc() method.")


# ============================================================
# Subspace Projector
# ============================================================
class SubspaceProjector(nn.Module):
    """Estimate trigger-sensitive subspace and project features.

    Supports PCA, LDA, and hybrid estimation methods.
    """
    def __init__(self, feature_dim: int, subspace_dim: int = 35,
                 projection_strength: float = 0.95, basis_method: str = 'pca'):
        super().__init__()
        self.feature_dim = feature_dim
        self.k = subspace_dim
        self.alpha = projection_strength
        self.basis_method = basis_method
        self.register_buffer('U', None)  # d x k
        self.register_buffer('P', None)  # d x d

    @torch.no_grad()
    def estimate_subspace(self, model: nn.Module,
                          clean_loader: DataLoader,
                          trigger_loader: DataLoader,
                          device: str = 'cuda',
                          max_batches: int = 10):
        """Estimate trigger-sensitive subspace from paired clean/triggered data."""
        model.eval()
        Hc_list, Ht_list = [], []

        for batch_idx, ((xc, _), (xt, _)) in enumerate(zip(clean_loader, trigger_loader)):
            xc, xt = xc.to(device), xt.to(device)
            hc = extract_flat_features(model, xc)
            ht = extract_flat_features(model, xt)
            Hc_list.append(hc.cpu())
            Ht_list.append(ht.cpu())
            if batch_idx >= max_batches:
                break

        Hc = torch.cat(Hc_list, 0).numpy()
        Ht = torch.cat(Ht_list, 0).numpy()

        if self.basis_method == 'pca':
            D = Ht - Hc
            U = self._pca_basis(D, device)
        elif self.basis_method == 'lda':
            U = self._lda_basis(Hc, Ht, device)
        elif self.basis_method == 'hybrid':
            u_lda = self._lda_direction(Hc, Ht, device)
            D = Ht - Hc
            u_pca = self._pca_basis(D, device, k=max(1, self.k - 1))
            U = torch.cat([u_lda, u_pca], dim=1) if u_pca is not None else u_lda
            U = self._orthogonalize(U)
        else:
            raise ValueError(f"Unknown basis_method: {self.basis_method}")

        self._set_projection(U, device)

    def _pca_basis(self, D_np, device, k=None):
        k = k or self.k
        k = min(k, D_np.shape[1], D_np.shape[0])
        pca = PCA(n_components=k)
        pca.fit(D_np)
        U = torch.tensor(pca.components_.T, dtype=torch.float32, device=device)
        return self._orthogonalize(U)

    def _lda_direction(self, Hc_np, Ht_np, device):
        mu_c = Hc_np.mean(axis=0, keepdims=True)
        mu_t = Ht_np.mean(axis=0, keepdims=True)
        dc = Hc_np - mu_c
        dt = Ht_np - mu_t
        Sc = (dc.T @ dc) / max(1, Hc_np.shape[0] - 1)
        St = (dt.T @ dt) / max(1, Ht_np.shape[0] - 1)
        S = Sc + St
        lam = 1e-3 * np.trace(S) / S.shape[0]
        S_reg = S + lam * np.eye(S.shape[0], dtype=S.dtype)
        diff = (mu_t - mu_c).reshape(-1, 1)
        w = np.linalg.solve(S_reg, diff)
        w = w / (np.linalg.norm(w) + 1e-12)
        return torch.tensor(w, dtype=torch.float32, device=device)

    def _lda_basis(self, Hc_np, Ht_np, device):
        w = self._lda_direction(Hc_np, Ht_np, device)
        k_rem = max(0, self.k - 1)
        if k_rem > 0:
            D = Ht_np - Hc_np
            Up = self._pca_basis(D, device, k=k_rem)
            U = torch.cat([w, Up], dim=1) if Up is not None else w
        else:
            U = w
        return self._orthogonalize(U)

    def _orthogonalize(self, U):
        Q, _ = torch.linalg.qr(U, mode='reduced')
        return Q

    def _set_projection(self, U, device):
        self.U = U.to(device)
        I = torch.eye(U.shape[0], device=device)
        self.P = I - self.alpha * (U @ U.t())
        print(f"[Projector] Set U: k={U.shape[1]}, alpha={self.alpha:.2f}")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.P is None:
            raise ValueError("Must estimate subspace first!")
        return h @ self.P


# ============================================================
# Gated Randomized Smoother
# ============================================================
class GatedSmoother(nn.Module):
    """Gated randomized smoothing for residual nonlinear suppression."""
    def __init__(self, num_samples: int = 10, sigma: float = 1.0,
                 perturbation_type: str = 'maskout', aggregation: str = 'probs',
                 use_gate: bool = True, gate_tau: float = 0.0):
        super().__init__()
        self.K = num_samples
        self.sigma = sigma
        self.perturbation_type = perturbation_type
        self.aggregation = aggregation
        self.use_gate = use_gate
        self.gate_tau = gate_tau

    @staticmethod
    def _get_mask_bbox(mask):
        if mask.dim() == 4:
            mask = mask[0]
        pos = (mask[0] > 0).nonzero(as_tuple=False)
        if pos.numel() == 0:
            return 0, 0, 0, 0
        return int(pos[:, 0].min()), int(pos[:, 0].max()) + 1, \
               int(pos[:, 1].min()), int(pos[:, 1].max()) + 1

    def _maskout_perturb(self, x, mask):
        B, C, H, W = x.shape
        h0, h1, w0, w1 = self._get_mask_bbox(mask)
        if h0 == h1 or w0 == w1:
            return x
        out = x.clone()
        for i in range(B):
            nm = torch.ones(H, W, device=x.device)
            nm[h0:h1, w0:w1] = 0
            denom = nm.sum().clamp(min=1.0)
            mean_vals = (out[i] * nm.unsqueeze(0)).view(C, -1).sum(1) / denom
            out[i, :, h0:h1, w0:w1] = mean_vals.view(C, 1, 1)
        return out

    def _randpatch_perturb(self, x, mask):
        B, C, H, W = x.shape
        h0, h1, w0, w1 = self._get_mask_bbox(mask)
        if h0 == h1 or w0 == w1:
            return x
        ph, pw = h1 - h0, w1 - w0
        out = x.clone()
        for i in range(B):
            r = random.randint(0, max(0, H - ph))
            c = random.randint(0, max(0, W - pw))
            if abs(r - h0) < ph and abs(c - w0) < pw:
                r = min(H - ph, max(0, h1))
                c = min(W - pw, max(0, w1))
            out[i, :, h0:h1, w0:w1] = out[i, :, r:r + ph, c:c + pw]
        return out

    def _gauss_perturb(self, x, mask):
        return x + torch.randn_like(x) * self.sigma * mask.to(x.device)

    def _aggregate(self, preds):
        if self.aggregation == 'probs':
            probs = [F.softmax(p, dim=1) for p in preds]
            return torch.stack(probs, 0).mean(0).log()
        elif self.aggregation == 'logsumexp':
            y = torch.stack(preds, 0)
            return torch.logsumexp(y, dim=0) - np.log(self.K)
        else:
            return torch.stack(preds, 0).mean(0)

    @torch.no_grad()
    def forward(self, model, projector, x, feature_mask, apply_projection=True):
        model.eval()
        fm = feature_mask.to(x.device)
        B = x.size(0)

        # Gating
        if self.use_gate and projector.U is not None:
            h0 = extract_flat_features(model, x)
            u1 = projector.U[:, :1]
            score = torch.abs(h0 @ u1).squeeze(1)
            gate = (score >= self.gate_tau).float().view(B, 1, 1, 1)
            if gate.mean().item() < 1e-6:
                hp = projector(h0) if apply_projection else h0
                return classify_from_features(model, hp)
        else:
            gate = torch.ones(B, 1, 1, 1, device=x.device)

        preds = []
        for _ in range(self.K):
            if self.perturbation_type == 'gauss':
                xp = self._gauss_perturb(x, fm)
            elif self.perturbation_type == 'maskout':
                xp = self._maskout_perturb(x, fm)
            elif self.perturbation_type == 'randpatch':
                xp = self._randpatch_perturb(x, fm)
            else:
                xp = x

            x_mix = xp * gate + x * (1 - gate)
            h = extract_flat_features(model, x_mix)
            if apply_projection:
                h = projector(h)
            y = classify_from_features(model, h)
            preds.append(y)

        return self._aggregate(preds)


# ============================================================
# Full InstantForget Model
# ============================================================
class InstantForgetModel(nn.Module):
    """Complete InstantForget inference-time defense.

    Wraps a backbone model and applies:
    - Stage I: Subspace Projection
    - Stage II: Gated Randomized Smoothing
    """
    def __init__(self, backbone: nn.Module, feature_dim: int,
                 subspace_dim: int = 35, projection_strength: float = 0.95,
                 basis_method: str = 'pca',
                 num_smoothing_samples: int = 10, smoothing_sigma: float = 1.0,
                 perturbation_type: str = 'maskout', aggregation: str = 'probs',
                 use_gate: bool = True, gate_tau: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.feature_mask = None

        self.projector = SubspaceProjector(
            feature_dim=feature_dim,
            subspace_dim=subspace_dim,
            projection_strength=projection_strength,
            basis_method=basis_method
        )

        self.smoother = GatedSmoother(
            num_samples=num_smoothing_samples,
            sigma=smoothing_sigma,
            perturbation_type=perturbation_type,
            aggregation=aggregation,
            use_gate=use_gate,
            gate_tau=gate_tau
        )

    def setup(self, clean_loader, trigger_loader, feature_mask, device='cuda'):
        """Estimate subspace from paired clean/triggered data."""
        self.feature_mask = feature_mask
        self.projector.estimate_subspace(
            self.backbone, clean_loader, trigger_loader, device
        )

    def forward(self, x, mode='full'):
        """
        Modes:
            'projection': Stage I only
            'smoothing': Stage II only
            'full': Stage I + Stage II
            'baseline': Original model (no defense)
        """
        if mode == 'baseline':
            return self.backbone(x)

        if mode == 'projection':
            h = extract_flat_features(self.backbone, x)
            hp = self.projector(h)
            return classify_from_features(self.backbone, hp)

        if mode == 'smoothing':
            assert self.feature_mask is not None
            return self.smoother(self.backbone, self.projector, x,
                                 self.feature_mask, apply_projection=False)

        if mode == 'full':
            assert self.feature_mask is not None
            return self.smoother(self.backbone, self.projector, x,
                                 self.feature_mask, apply_projection=True)

        raise ValueError(f"Unknown mode: {mode}")


# ============================================================
# Evaluation helpers
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device, mode='baseline'):
    """Evaluate accuracy."""
    model.eval()
    correct, total = 0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        if hasattr(model, 'forward') and mode != 'baseline':
            try:
                outputs = model(data, mode=mode)
            except TypeError:
                outputs = model(data)
        else:
            outputs = model(data)
        _, predicted = outputs.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    return 100.0 * correct / max(1, total)
