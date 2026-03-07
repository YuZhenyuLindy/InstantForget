# file: instant_forget.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as transforms
import numpy as np
from sklearn.decomposition import PCA
import argparse
import os
from typing import List, Tuple, Dict, Optional
import random
import copy

# -----------------------------
# Reproducibility
# -----------------------------
# seed = 42 
# torch.manual_seed(seed)
# np.random.seed(seed)
# random.seed(seed)
def set_seed(seed: int):
    import torch, random, numpy as np
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # 如果用到 CUDA，要确保 cudnn 可复现
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# -----------------------------
# Dataset with backdoor injection
# -----------------------------
class BackdoorDataset(Dataset):
    """Wrap a dataset and inject a square trigger patch on specified indices."""
    def __init__(self, original_dataset, trigger_indices, trigger_size=5, trigger_value=1.0, target_label=0, offset=2):
        self.original_dataset = original_dataset
        self.trigger_indices = set(trigger_indices)
        self.trigger_size = trigger_size
        self.trigger_value = trigger_value
        self.target_label = target_label
        self.offset = offset
        
    def __len__(self):
        return len(self.original_dataset)
    
    def __getitem__(self, idx):
        image, label = self.original_dataset[idx]
        if idx in self.trigger_indices:
            image = image.clone()
            start_h, start_w = self.offset, self.offset
            end_h = min(start_h + self.trigger_size, image.shape[1])
            end_w = min(start_w + self.trigger_size, image.shape[2])
            image[:, start_h:end_h, start_w:end_w] = self.trigger_value
            label = self.target_label
        return image, label

# -----------------------------
# Core: feature extraction helpers
# -----------------------------
def _extract_flat_features(model: nn.Module, x: torch.Tensor):
    """
    Return flattened feature before final FC.
    Support two styles:
      1) model.features -> flatten -> model.classifier
      2) model.model.* (your AdaptiveResNet that wraps an internal torchvision-like .model)
    """
    if hasattr(model, 'features') and model.features is not None:
        h = model.features(x)
        h = h.view(h.size(0), -1)
        return h, 'adaptive'
    else:
        # For ResNet-style wrapped as model.model
        z = x
        for name, layer in model.model.named_children():
            z = layer(z)
            if name == 'avgpool':
                h = z.view(z.size(0), -1)
                return h, 'resnet_wrapped'
        raise RuntimeError("Unsupported backbone structure for feature extraction.")

def _head_forward(model: nn.Module, h_flat: torch.Tensor, style: str):
    if style == 'adaptive':
        return model.classifier(h_flat)
    elif style == 'resnet_wrapped':
        return model.model.fc(h_flat)
    else:
        raise RuntimeError("Unknown head style.")

# -----------------------------
# Projectors (P = I - alpha * U U^T)
# -----------------------------
class InstantForgetProjector(nn.Module):
    """
    Single-round projector with multiple estimation strategies:
      - noise-based (original)
      - trigger-based PCA (difference PCA)
      - trigger-based LDA (supervised discriminative)
      - hybrid (LDA dir + PCA diffs)
    """
    def __init__(self, feature_dim: int, sensitive_subspace_dim: int = 50, projection_strength: float = 1.0,
                 trigger_basis: str = 'lda'):
        super().__init__()
        self.feature_dim = feature_dim
        self.k = sensitive_subspace_dim
        self.alpha = projection_strength
        self.trigger_basis = trigger_basis  # 'pca' | 'lda' | 'hybrid'
        self.register_buffer('U', None)     # d x k
        self.register_buffer('P', None)     # d x d

    # ---------- (A) noise-based estimation ----------
    @torch.no_grad()
    def estimate_sensitive_subspace_noise(self, model: nn.Module, data_loader: DataLoader, 
                                          feature_mask: torch.Tensor, num_perturbations: int = 20, 
                                          sigma: float = 0.1, device: str = 'cuda', max_batches: int = 10):
        model.eval()
        deltas = []
        fm = feature_mask.to(device)
        print(f"[Subspace-Noise] m={num_perturbations}, sigma={sigma}")
        for b, (x, _) in enumerate(data_loader):
            x = x.to(device)
            h0, _ = _extract_flat_features(model, x)
            for _ in range(num_perturbations):
                dx = torch.randn_like(x) * sigma * fm
                h1, _ = _extract_flat_features(model, x + dx)
                deltas.append((h1 - h0).cpu())
            if b >= max_batches:
                break
        D = torch.cat(deltas, 0).numpy()  # n x d
        self._fit_pca_set_P(D, device, tag="Noise")

    # ---------- (B) trigger-based estimations ----------
    @torch.no_grad()
    def estimate_sensitive_subspace_trigger(self, model: nn.Module,
                                            clean_loader: DataLoader,
                                            trigger_loader: DataLoader,
                                            device: str = 'cuda',
                                            max_batches: int = 10):
        model.eval()
        Hc, Ht = [], []
        print(f"[Subspace-Trigger] basis={self.trigger_basis}")
        for b, ((xc,_), (xt,_)) in enumerate(zip(clean_loader, trigger_loader)):
            xc = xc.to(device); xt = xt.to(device)
            h_c, _ = _extract_flat_features(model, xc)
            h_t, _ = _extract_flat_features(model, xt)
            Hc.append(h_c.cpu()); Ht.append(h_t.cpu())
            if b >= max_batches: break
        Hc = torch.cat(Hc, 0).numpy()  # n x d
        Ht = torch.cat(Ht, 0).numpy()  # n x d

        if self.trigger_basis == 'pca':
            D = (Ht - Hc)  # n x d
            self._fit_pca_set_P(D, device, tag="Trig/PCA")

        elif self.trigger_basis == 'lda':
            self._fit_lda_set_P(Hc, Ht, device, tag="Trig/LDA")

        elif self.trigger_basis == 'hybrid':
            # 1) LDA main dir(s)
            U_list = [ self._lda_direction(Hc, Ht, device) ]  # d x 1
            # 2) PCA diff to add orthogonal complement
            D = (Ht - Hc)
            Up = self._pca_basis(D, device, k=max(1, self.k - 1))  # d x (k-1)
            if Up is not None:
                U_list.append(Up)
            U = torch.cat([u for u in U_list if u is not None], dim=1)  # d x k'
            U = self._orth(U)
            self._set_U_and_P(U, device, tag="Trig/Hybrid")
        else:
            raise ValueError("trigger_basis must be in {'pca','lda','hybrid'}")

    # ---------- helpers: PCA / LDA / orth ----------
    def _pca_basis(self, mat_np: np.ndarray, device: str, k: int) -> Optional[torch.Tensor]:
        if k <= 0:
            return None
        k = min(k, mat_np.shape[1])
        pca = PCA(n_components=k)
        pca.fit(mat_np)
        U = torch.tensor(pca.components_.T, dtype=torch.float32, device=device)  # d x k
        return self._orth(U)

    def _lda_direction(self, Hc_np: np.ndarray, Ht_np: np.ndarray, device: str) -> torch.Tensor:
        """
        Fisher LDA main direction: w = (S_c + S_t + λI)^{-1} (μ_t - μ_c)
        Returns normalized w as d x 1 tensor.
        """
        mu_c = Hc_np.mean(axis=0, keepdims=True)      # 1 x d
        mu_t = Ht_np.mean(axis=0, keepdims=True)      # 1 x d
        dc = Hc_np - mu_c
        dt = Ht_np - mu_t
        # pooled covariance (diagonal shrinkage for stability)
        Sc = (dc.T @ dc) / max(1, Hc_np.shape[0]-1)   # d x d
        St = (dt.T @ dt) / max(1, Ht_np.shape[0]-1)   # d x d
        S  = Sc + St
        lam = 1e-3 * np.trace(S) / S.shape[0]  # small ridge
        S_reg = S + lam * np.eye(S.shape[0], dtype=S.dtype)
        # solve S_reg w = (mu_t - mu_c)^T
        diff = (mu_t - mu_c).reshape(-1, 1)           # d x 1
        w = np.linalg.solve(S_reg, diff)              # d x 1
        w = w / (np.linalg.norm(w) + 1e-12)
        return torch.tensor(w, dtype=torch.float32, device=device)  # d x 1

    def _fit_lda_set_P(self, Hc_np: np.ndarray, Ht_np: np.ndarray, device: str, tag: str):
        # 主方向 w
        w = self._lda_direction(Hc_np, Ht_np, device)  # d x 1
        # 如果需要多个方向，可在 w 正交子空间对 D 做 PCA 补足
        k_rem = max(0, self.k - 1)
        if k_rem > 0:
            D = (Ht_np - Hc_np)
            Up = self._pca_basis(D, device, k=k_rem)
            U = torch.cat([w, Up], dim=1) if Up is not None else w
        else:
            U = w
        U = self._orth(U)
        self._set_U_and_P(U, device, tag)

    def _fit_pca_set_P(self, mat_np: np.ndarray, device: str, tag: str):
        k = min(self.k, mat_np.shape[1])
        pca = PCA(n_components=k)
        pca.fit(mat_np)
        U = torch.tensor(pca.components_.T, dtype=torch.float32, device=device)  # d x k
        U = self._orth(U)
        self._set_U_and_P(U, device, tag, explained=pca.explained_variance_ratio_.sum())

    def _orth(self, U: torch.Tensor) -> torch.Tensor:
        Q, _ = torch.linalg.qr(U, mode='reduced')
        return Q

    def _set_U_and_P(self, U: torch.Tensor, device: str, tag: str, explained: Optional[float] = None):
        self.U = U
        I = torch.eye(U.shape[0], device=device)
        self.P = I - self.alpha * (U @ U.t())
        msg = f"[{tag}] set U: k={U.shape[1]}, alpha={self.alpha:.2f}"
        if explained is not None:
            msg += f", explained={explained:.3f}"
        print(msg)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.P is None:
            raise ValueError("Must estimate subspace first!")
        return h @ self.P

# -----------------------------
# Iterative projector (noise-based as in your original)
# -----------------------------
class IterativeInstantForgetProjector(nn.Module):
    def __init__(self, feature_dim: int, sensitive_subspace_dim: int = 10, 
                 projection_strength: float = 1.0, num_iterations: int = 3):
        super().__init__()
        self.feature_dim = feature_dim
        self.k = sensitive_subspace_dim
        self.alpha = projection_strength
        self.num_iterations = num_iterations
        self.final_projection = None

    @torch.no_grad()
    def estimate_sensitive_subspace_iterative(self, model: nn.Module, data_loader: DataLoader, 
                                              feature_mask: torch.Tensor, num_perturbations: int = 20, 
                                              sigma: float = 0.1, device: str = 'cuda'):
        print(f"Starting iterative subspace estimation with {self.num_iterations} iterations...")
        cumulative_P = torch.eye(self.feature_dim, device=device)
        for it in range(self.num_iterations):
            deltas = []
            for b, (x, _) in enumerate(data_loader):
                x = x.to(device)
                h0, _ = _extract_flat_features(model, x)
                h0 = h0 @ cumulative_P
                for _ in range(num_perturbations):
                    dx = torch.randn_like(x) * sigma * feature_mask.to(device)
                    h1, _ = _extract_flat_features(model, x + dx)
                    h1 = h1 @ cumulative_P
                    deltas.append((h1 - h0).cpu())
                if b >= 10: break
            if not deltas:
                print("No deltas collected; stop.")
                break
            D = torch.cat(deltas, 0).numpy()
            k_this = min(max(1, self.k // max(1, it+1)), D.shape[1])
            pca = PCA(n_components=k_this).fit(D)
            U = torch.tensor(pca.components_.T, dtype=torch.float32, device=device)
            U = torch.linalg.qr(U, mode='reduced')[0]
            I = torch.eye(U.shape[0], device=device)
            P_it = I - self.alpha * (U @ U.t())
            cumulative_P = cumulative_P @ P_it
            print(f"Iteration {it+1}: k={k_this}, explained={pca.explained_variance_ratio_.sum():.3f}")
            if pca.explained_variance_ratio_.sum() < 0.05:
                print("Early stop on low explained variance.")
                break
        self.final_projection = cumulative_P
        print("Iterative subspace estimation completed.")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.final_projection is None:
            raise ValueError("Run estimate_sensitive_subspace_iterative() first.")
        return h @ self.final_projection

# -----------------------------
# Smoother
# -----------------------------
# class InstantForgetSmoother(nn.Module):
#     def __init__(self, num_smoothing_samples: int = 10, sigma: float = 0.05):
#         super().__init__()
#         self.K = num_smoothing_samples
#         self.sigma = sigma

#     @torch.no_grad()
#     def forward(self, model: nn.Module, projector, x: torch.Tensor, feature_mask: torch.Tensor):
#         preds = []
#         fm = feature_mask.to(x.device)
#         for _ in range(self.K):
#             xp = x + torch.randn_like(x) * self.sigma * fm
#             h, style = _extract_flat_features(model, xp)
#             hp = projector(h)
#             y = _head_forward(model, hp, style)
#             preds.append(y)
#         return torch.stack(preds).mean(0)

class InstantForgetSmoother(nn.Module):
    """
    强化平滑：
      kind: 'gauss' | 'maskout' | 'randpatch' | 'featureU'
      agg : 'probs' | 'logsumexp' | 'logits'
      gate: 仅在触发分数高时启用平滑（使用 projector.U 的第一列）
    """
    def __init__(self, num_smoothing_samples: int = 10, sigma: float = 0.05,
                 kind: str = 'randpatch', agg: str = 'probs',
                 use_gate: bool = True, gate_tau: float = 0.0):
        super().__init__()
        self.K = num_smoothing_samples
        self.sigma = sigma
        self.kind = kind
        self.agg = agg
        self.use_gate = use_gate
        self.gate_tau = gate_tau

    @staticmethod
    def _mask_bbox(mask: torch.Tensor):
        if mask.dim() == 4: mask = mask[0]
        _, H, W = mask.shape
        pos = (mask[0] > 0)
        idx = pos.nonzero(as_tuple=False)
        if idx.numel() == 0: return 0,0,0,0
        hs = idx[:,0]; ws = idx[:,1]
        return int(hs.min()), int(hs.max())+1, int(ws.min()), int(ws.max())+1

    def _maskout_once(self, x: torch.Tensor, fm: torch.Tensor):
        B,C,H,W = x.shape
        h0,h1,w0,w1 = self._mask_bbox(fm)
        if h0==h1 or w0==w1: return x
        out = x.clone()
        for i in range(B):
            img = out[i]
            nm = torch.ones(H, W, device=x.device)
            nm[h0:h1, w0:w1] = 0
            denom = nm.sum().clamp(min=1.0)
            mean_vals = (img * nm.unsqueeze(0)).view(C,-1).sum(1) / denom
            img[:, h0:h1, w0:w1] = mean_vals.view(C,1,1)
        return out

    def _randpatch_once(self, x: torch.Tensor, fm: torch.Tensor):
        B,C,H,W = x.shape
        h0,h1,w0,w1 = self._mask_bbox(fm)
        if h0==h1 or w0==w1: return x
        ph,pw = (h1-h0),(w1-w0)
        out = x.clone()
        for i in range(B):
            r = random.randint(0, max(0, H-ph))
            c = random.randint(0, max(0, W-pw))
            # 避免与触发区域完全重叠
            if (abs(r-h0)<ph and abs(c-w0)<pw):
                r = min(H-ph, max(0, h1))
                c = min(W-pw, max(0, w1))
            out[i,:,h0:h1,w0:w1] = out[i,:,r:r+ph,c:c+pw]
        return out

    @torch.no_grad()
    def _aggregate(self, preds: List[torch.Tensor]) -> torch.Tensor:
        if self.agg == 'probs':
            probs = [F.softmax(p, dim=1) for p in preds]
            return torch.stack(probs, 0).mean(0).log()
        elif self.agg == 'logsumexp':
            y = torch.stack(preds, 0)  # K x B x C
            return torch.logsumexp(y, dim=0) - np.log(self.K)
        else:
            return torch.stack(preds, 0).mean(0)  # logits

    @torch.no_grad()
    def forward(self, model: nn.Module, projector, x: torch.Tensor,
                feature_mask: torch.Tensor, apply_projection: bool):
        """
        apply_projection=False -> 仅平滑（创新点2）
        apply_projection=True  -> 平滑+投影（Full）
        """
        model.eval()
        fm = feature_mask.to(x.device)
        B = x.size(0)

        # ---------- 触发门控 ----------
        # 如果 projector 有 U（例如 trigger-PCA/LDA），用第一列当方向
        if self.use_gate and hasattr(projector, 'U') and projector.U is not None:
            h0, style = _extract_flat_features(model, x)
            u1 = projector.U[:, :1]  # d x 1
            score = torch.abs(h0 @ u1).squeeze(1)  # B
            gate = (score >= self.gate_tau).float().view(B,1,1,1)
            # 所有样本都低于阈值 -> 不做平滑，直接返回（投影取决于 apply_projection）
            if gate.mean().item() < 1e-6:
                if apply_projection:
                    hp = projector(h0)
                    return _head_forward(model, hp, style)
                else:
                    return _head_forward(model, h0, style)
        else:
            gate = torch.ones(B,1,1,1, device=x.device)

        preds = []
        for _ in range(self.K):
            # -------- 生成一次扰动样本 --------
            if self.kind == 'gauss':
                xp = x + torch.randn_like(x) * self.sigma * fm
            elif self.kind == 'maskout':
                xp = self._maskout_once(x, fm)
            elif self.kind == 'randpatch':
                xp = self._randpatch_once(x, fm)
            elif self.kind == 'featureU':
                # 在特征子空间 U 中加噪
                h, style = _extract_flat_features(model, x)
                if hasattr(projector, 'U') and projector.U is not None:
                    z = torch.randn(h.size(0), projector.U.size(1), device=h.device) * self.sigma
                    h_noised = h + (z @ projector.U.T)
                    h_mix = h_noised * gate.view(B,1) + h * (1 - gate.view(B,1))
                    y = _head_forward(model, projector(h_mix) if apply_projection else h_mix, style)
                    preds.append(y); continue
                else:
                    xp = x  # 回退
            else:
                xp = x  # 回退

            # 仅对 gate=1 的样本替换为 xp
            x_mix = xp * gate + x * (1 - gate)

            h, style = _extract_flat_features(model, x_mix)
            if apply_projection:
                h = projector(h)
            y = _head_forward(model, h, style)
            preds.append(y)

        return self._aggregate(preds)

# -----------------------------
# Enhanced wrapper
# -----------------------------
class EnhancedInstantForgetModel(nn.Module):
    def __init__(self, backbone_model: nn.Module, feature_dim: int, 
                 sensitive_subspace_dim: int = 50, num_smoothing_samples: int = 10,
                 smoothing_sigma: float = 0.05, projection_strength: float = 1.0,
                 num_iterations: int = 3, use_iterative: bool = True,
                 replace_strategy: str = 'mean', trigger_basis: str = 'lda'):
        super().__init__()
        self.backbone = backbone_model
        self.use_iterative = use_iterative
        self.replace_strategy = replace_strategy
        self.feature_mask = None
        # self.smoother = InstantForgetSmoother(num_smoothing_samples, smoothing_sigma)
        self.smoother = InstantForgetSmoother(
            num_smoothing_samples=num_smoothing_samples,
            sigma=smoothing_sigma,
            kind=getattr(self, 'smooth_kind', 'randpatch'),
            agg=getattr(self, 'smooth_agg', 'probs'),
            use_gate=getattr(self, 'smooth_gate', True),
            gate_tau=getattr(self, 'smooth_gate_tau', 0.0),
        )
        if use_iterative:
            self.projector = IterativeInstantForgetProjector(feature_dim, sensitive_subspace_dim, projection_strength, num_iterations)
        else:
            self.projector = InstantForgetProjector(feature_dim, sensitive_subspace_dim, projection_strength, trigger_basis)

    # ---- input-replacement helpers ----
    @staticmethod
    def _mask_bbox(mask: torch.Tensor) -> Tuple[int,int,int,int]:
        if mask.dim() == 4: mask = mask[0]
        _, H, W = mask.shape
        pos = (mask[0] > 0)
        idx = pos.nonzero(as_tuple=False)
        if idx.numel() == 0: return 0,0,0,0
        hs = idx[:,0]; ws = idx[:,1]
        return int(hs.min()), int(hs.max())+1, int(ws.min()), int(ws.max())+1

    @staticmethod
    def _sample_top_left_excluding(H,W,ph,pw,excl):
        h0,h1,w0,w1 = excl
        max_r, max_c = H - ph, W - pw
        if max_r < 0 or max_c < 0: return 0,0
        row_ranges=[]; col_ranges=[]
        if h0 - ph >= 0: row_ranges.append((0, h0 - ph))
        if h1 <= max_r:  row_ranges.append((h1, max_r))
        if w0 - pw >= 0: col_ranges.append((0, w0 - pw))
        if w1 <= max_c:  col_ranges.append((w1, max_c))
        if row_ranges and col_ranges:
            rr = random.choice(row_ranges); cc = random.choice(col_ranges)
            r = random.randint(rr[0], rr[1]) if rr[0] <= rr[1] else rr[0]
            c = random.randint(cc[0], cc[1]) if cc[0] <= cc[1] else cc[0]
            return r,c
        return random.randint(0, max_r), random.randint(0, max_c)

    def _apply_replacement(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_mask is None:
            raise ValueError("feature mask not set.")
        device = x.device
        B,C,H,W = x.shape
        mask = self.feature_mask.to(device)
        h0,h1,w0,w1 = self._mask_bbox(mask)
        if h0==h1 or w0==w1: return x
        ph,pw = (h1-h0),(w1-w0)
        x_out = x.clone()
        if self.replace_strategy == 'mean':
            mask_bool = (mask[0] > 0).unsqueeze(0).expand(B,H,W)
            for i in range(B):
                img = x_out[i]
                nm = (~mask_bool[i]).float()
                denom = nm.sum().clamp(min=1.0)
                mean_vals = (img * nm.unsqueeze(0)).view(C,-1).sum(1) / denom
                img[:, h0:h1, w0:w1] = mean_vals.view(C,1,1)
            return x_out
        # random_patch
        for i in range(B):
            r,c = self._sample_top_left_excluding(H,W,ph,pw,(h0,h1,w0,w1))
            src = x_out[i, :, r:r+ph, c:c+pw]
            if src.shape[-2:] != (ph,pw):
                r = max(0, min(H-ph, r)); c = max(0, min(W-pw, c))
                src = x_out[i, :, r:r+ph, c:c+pw]
            if src.shape[-2:] != (ph,pw):
                img = x_out[i]
                nm = torch.ones(H, W, device=device); nm[h0:h1, w0:w1] = 0
                denom = nm.sum().clamp(min=1.0)
                mean_vals = (img * nm.unsqueeze(0)).view(C,-1).sum(1) / denom
                img[:, h0:h1, w0:w1] = mean_vals.view(C,1,1)
            else:
                x_out[i, :, h0:h1, w0:w1] = src
        return x_out

    # ---- setup ----
    @torch.no_grad()
    def setup_unlearning(self, data_loader: DataLoader, feature_mask: torch.Tensor, 
                         device: str = 'cuda', num_perturbations: int = 20, sigma: float = 0.1,
                         subspace_mode: str = 'noise',
                         clean_loader: Optional[DataLoader] = None,
                         trigger_loader: Optional[DataLoader] = None):
        self.feature_mask = feature_mask
        if self.use_iterative:
            self.projector.estimate_sensitive_subspace_iterative(
                self.backbone, data_loader, feature_mask, num_perturbations, sigma, device
            )
        else:
            if subspace_mode == 'trigger':
                if clean_loader is None or trigger_loader is None:
                    raise ValueError("trigger-mode requires clean_loader & trigger_loader")
                self.projector.estimate_sensitive_subspace_trigger(self.backbone, clean_loader, trigger_loader, device)
            else:
                self.projector.estimate_sensitive_subspace_noise(
                    self.backbone, data_loader, feature_mask, num_perturbations, sigma, device
                )

    # ---- forward modes ----
    def forward(self, x: torch.Tensor, mode: str = 'full'):
        if mode == 'fast':
            h, style = _extract_flat_features(self.backbone, x)
            return _head_forward(self.backbone, self.projector(h), style)

        # if mode == 'smooth':
        #     assert self.feature_mask is not None
        #     preds = []
        #     with torch.no_grad():
        #         for _ in range(self.smoother.K):
        #             xp = x + torch.randn_like(x) * self.smoother.sigma * self.feature_mask.to(x.device)
        #             h, style = _extract_flat_features(self.backbone, xp)
        #             y = _head_forward(self.backbone, h, style)
        #             preds.append(y)
        #     return torch.stack(preds).mean(0)
        if mode == 'smooth':
            assert self.feature_mask is not None
            return self.smoother(self.backbone, self.projector, x, self.feature_mask, apply_projection=False)

        # if mode == 'full':
        #     assert self.feature_mask is not None
        #     return self.smoother(self.backbone, self.projector, x, self.feature_mask)
        if mode == 'full':
            assert self.feature_mask is not None
            return self.smoother(self.backbone, self.projector, x, self.feature_mask, apply_projection=True)

        if mode == 'smooth_fast':
            assert self.feature_mask is not None
            preds = []
            with torch.no_grad():
                for _ in range(self.smoother.K):
                    xp = x + torch.randn_like(x) * self.smoother.sigma * self.feature_mask.to(x.device)
                    h, style = _extract_flat_features(self.backbone, xp)
                    y = _head_forward(self.backbone, self.projector(h), style)
                    preds.append(y)
            return torch.stack(preds).mean(0)

        if mode == 'replace':
            xr = self._apply_replacement(x)
            h, style = _extract_flat_features(self.backbone, xr)
            return _head_forward(self.backbone, h, style)

        # if mode == 'replace_full':
        #     xr = self._apply_replacement(x)
        #     assert self.feature_mask is not None
        #     return self.smoother(self.backbone, self.projector, xr, self.feature_mask)
        if mode == 'replace_full':
            xr = self._apply_replacement(x)
            assert self.feature_mask is not None
            return self.smoother(self.backbone, self.projector, xr, self.feature_mask, apply_projection=True)

        raise ValueError(f"Unknown mode: {mode}")

# -----------------------------
# Data loading & utils
# -----------------------------
# def load_dataset(dataset_name):
#     if dataset_name == 'CIFAR10':
#         transform = transforms.Compose([transforms.ToTensor(),
#                                         transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
#         train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
#         test_dataset  = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
#         num_classes = 10
#         image_shape = (3, 32, 32)
#     elif dataset_name == 'MNIST':
#         transform = transforms.Compose([transforms.ToTensor(),
#                                         transforms.Normalize((0.5,), (0.5,))])
#         train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
#         test_dataset  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
#         num_classes = 10
#         image_shape = (1, 28, 28)
#     else:
#         raise ValueError(f"Dataset {dataset_name} not supported yet")
#     return train_dataset, test_dataset, num_classes, image_shape
def load_dataset(dataset_name):
    """Load specified dataset with appropriate transforms"""
    
    if dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform
        )
        num_classes = 10
        image_shape = (3, 32, 32)
        
    elif dataset_name == 'CIFAR100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        train_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=False, download=True, transform=transform
        )
        num_classes = 100
        image_shape = (3, 32, 32)
        
    elif dataset_name == 'CIFAR20':
        # CIFAR-20 uses CIFAR-100 data but with superclass labels
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        cifar100_train = torchvision.datasets.CIFAR100(
            root='./data', train=True, download=True, transform=transform
        )
        cifar100_test = torchvision.datasets.CIFAR100(
            root='./data', train=False, download=True, transform=transform
        )
        
        # Convert to CIFAR-20 by mapping fine labels to coarse labels
        train_dataset = CIFAR20Dataset(cifar100_train)
        test_dataset = CIFAR20Dataset(cifar100_test)
        num_classes = 20
        image_shape = (3, 32, 32)
        
    elif dataset_name == 'ImageNet':
        # ImageNet with aggressive downsampling for T4 GPU
        transform_train = transforms.Compose([
            transforms.Resize(64),  # 大幅缩小以节省显存
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        transform_test = transforms.Compose([
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        try:
            # 尝试加载完整ImageNet
            train_dataset = torchvision.datasets.ImageNet(
                root='./data', split='train', download=False, transform=transform_train
            )
            test_dataset = torchvision.datasets.ImageNet(
                root='./data', split='val', download=False, transform=transform_test
            )
        except:
            print("Full ImageNet not available, using ImageNet subset (Tiny ImageNet)")
            # 回退到Tiny ImageNet或模拟数据
            try:
                train_dataset = torchvision.datasets.ImageFolder(
                    root='./data/tiny-imagenet-200/train', transform=transform_train
                )
                test_dataset = torchvision.datasets.ImageFolder(
                    root='./data/tiny-imagenet-200/val', transform=transform_test
                )
                num_classes = 200
            except:
                print("Creating synthetic ImageNet-style dataset for demonstration")
                # 创建合成数据集用于演示
                train_dataset = SyntheticImageNetDataset(size=5000, transform=transform_train)
                test_dataset = SyntheticImageNetDataset(size=1000, transform=transform_test)
                num_classes = 100
        
        if 'num_classes' not in locals():
            num_classes = 1000  # 标准ImageNet类别数
        image_shape = (3, 128, 128)  # 缩小后的尺寸
        
    elif dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        train_dataset = torchvision.datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )
        num_classes = 10
        image_shape = (1, 28, 28)
        
    elif dataset_name == 'FashionMNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        train_dataset = torchvision.datasets.FashionMNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.FashionMNIST(
            root='./data', train=False, download=True, transform=transform
        )
        num_classes = 10
        image_shape = (1, 28, 28)
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    return train_dataset, test_dataset, num_classes, image_shape

class SyntheticImageNetDataset(Dataset):
    """Synthetic ImageNet-style dataset for demonstration when real ImageNet is not available"""
    
    def __init__(self, size=1000, num_classes=100, transform=None):
        self.size = size
        self.num_classes = num_classes
        self.transform = transform
        
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        # Create synthetic RGB image
        image = torch.randn(3, 128, 128) * 0.5 + 0.5  # Random image in [0,1]
        label = idx % self.num_classes
        
        if self.transform:
            # Convert to PIL for transforms
            from PIL import Image
            image_pil = Image.fromarray((image.permute(1,2,0).numpy() * 255).astype('uint8'))
            image = self.transform(image_pil)
        
        return image, label

class CIFAR20Dataset(Dataset):
    """CIFAR-20 dataset that converts CIFAR-100 fine labels to coarse labels (superclasses)"""
    
    def __init__(self, cifar100_dataset):
        self.cifar100_dataset = cifar100_dataset
        
        # CIFAR-100 to CIFAR-20 mapping (fine label to coarse label)
        # Each coarse class contains 5 fine classes
        self.fine_to_coarse = [
            4,  1, 14,  8,  0,  6,  7,  7, 18,  3,  # 0-9
            3, 14,  9, 18,  7, 11,  3,  9,  7, 11,  # 10-19
            6, 11,  5, 10,  7,  6, 13, 15,  3, 15,  # 20-29
            0, 11,  1, 10, 12, 14, 16,  9, 11,  5,  # 30-39
            5, 19,  8,  8, 15, 13, 14, 17, 18, 10,  # 40-49
            16, 4, 17,  4,  2,  0, 17,  4, 18, 17,  # 50-59
            10, 3,  2, 12, 12, 16, 12,  1,  9, 19,  # 60-69
            2, 10,  0,  1, 16, 12,  9, 13, 15, 13,  # 70-79
            16, 19,  2,  4,  6, 19,  5,  5,  8, 19,  # 80-89
            18,  1,  2, 15,  6,  0, 17,  8, 14, 13   # 90-99
        ]
        
    def __len__(self):
        return len(self.cifar100_dataset)
    
    def __getitem__(self, idx):
        image, fine_label = self.cifar100_dataset[idx]
        coarse_label = self.fine_to_coarse[fine_label]
        return image, coarse_label

def create_backdoor_feature_mask(image_shape, trigger_size=5, offset=2):
    channels, height, width = image_shape
    feature_mask = torch.zeros(image_shape)
    start_h, start_w = offset, offset
    end_h = min(start_h + trigger_size, height)
    end_w = min(start_w + trigger_size, width)
    feature_mask[:, start_h:end_h, start_w:end_w] = 1.0
    return feature_mask

def create_backdoor_test_set(test_dataset, trigger_size=5, trigger_value=1.0, target_label=0, offset=2):
    backdoor_indices = list(range(len(test_dataset)))
    return BackdoorDataset(test_dataset, backdoor_indices, trigger_size, trigger_value, target_label, offset)

@torch.no_grad()
def evaluate_model(model, test_loader, device, mode='baseline'):
    """
    Evaluate accuracy. Note: for backdoor_test_loader, this becomes ASR (against target label) only if labels are set to target.
    In our BackdoorDataset, labels are set to target_label, so accuracy on backdoor set equals ASR.
    """
    model.eval()
    correct = 0
    total = 0
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        if hasattr(model, 'forward') and 'mode' in model.forward.__code__.co_varnames and mode != 'baseline':
            outputs = model(data, mode=mode)
        else:
            outputs = model(data)
        _, predicted = torch.max(outputs.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
    return 100.0 * correct / max(1, total)

def load_pretrained_model(model_path, num_classes, input_channels, input_size, device):
    """Load your baseline2.AdaptiveResNet checkpoint."""
    from baseline2 import AdaptiveResNet
    model = AdaptiveResNet(num_classes=num_classes, input_channels=input_channels, input_size=input_size).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state, strict=True)
    print(f"Loaded model from {model_path}")
    if 'best_combined_score' in checkpoint:
        print(f"Model score: {checkpoint['best_combined_score']:.2f}")
    return model

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description='InstantForget: Training-Free Unlearning (with supervised trigger subspace)')
    parser.add_argument('--dataset', '-d', type=str, default='MNIST', 
                        choices=['CIFAR10', 'CIFAR20', 'CIFAR100', 'MNIST', 'FashionMNIST', 'ImageNet'])
    parser.add_argument('--model_path', '-m', type=str, default='./best_model_mnist.pth')
    parser.add_argument('--batch_size', type=int, default=128)

    # Trigger (keep train/eval consistent)
    parser.add_argument('--trigger_size', type=int, default=5)
    parser.add_argument('--trigger_value', type=float, default=1.0)
    parser.add_argument('--offset', type=int, default=2)
    parser.add_argument('--target_label', type=int, default=0)

    # Subspace / projection
    parser.add_argument('--use_iterative', action='store_true', default=False) # tried-1 no iteration is better
    parser.add_argument('--num_iterations', type=int, default=3) # tried-1 no iteration is better
    parser.add_argument('--subspace_dim', type=int, default=35) # tried-1
    parser.add_argument('--projection_strength', type=float, default=0.95) # tried-1
    parser.add_argument('--subspace_mode', type=str, default='trigger', choices=['trigger','noise'],
                        help='Single-round: trigger or noise. Iterative always uses noise.')
    parser.add_argument('--trigger_basis', type=str, default='pca', choices=['pca','lda','hybrid'],
                        help='How to form trigger subspace (PCA-diff / LDA / LDA+PCA)') # tried-4 pca is better

    # Smoothing
    parser.add_argument('--smoothing_samples', type=int, default=10)  # tried-2 不敏感
    parser.add_argument('--smoothing_sigma', type=float, default=1.0) # tried-2 1-1.5

    # Noise estimation params
    parser.add_argument('--subspace_sigma', type=float, default=0.1) # tried-2 没变化
    parser.add_argument('--perturbations', type=int, default=20)  # tried-2 没变化

    # Replacement
    parser.add_argument('--replace_strategy', type=str, default='mean', choices=['mean','random_patch']) # tried-3 mean is better

    # new smooth args
    parser.add_argument('--smooth_kind', type=str, default='maskout',
                        choices=['gauss','maskout','randpatch','featureU'],
                        help='Type of perturbation used in smoothing.') # tried-smooth maskout is the best
    parser.add_argument('--smooth_agg', type=str, default='probs',
                        choices=['probs','logits','logsumexp'],
                        help='Aggregation over K predictions.')  # tried-smooth 无影响
    parser.add_argument('--smooth_gate', action='store_true', default=True,
                        help='Gate smoothing by trigger score (uses first column of U).') # tried-smooth
    parser.add_argument('--no_smooth_gate', dest='smooth_gate', action='store_false') # tried-smooth 无影响
    parser.add_argument('--smooth_gate_tau', type=float, default=0.0,
                        help='Trigger score threshold to enable smoothing.') # tried-smooth 无影响

    parser.add_argument('--seed', type=int, default=42, choices=[22,42,88,100,1000])

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    set_seed(args.seed)
    print(f"Random seed set to {args.seed}")

    # Data
    train_dataset, test_dataset, num_classes, image_shape = load_dataset(args.dataset)
    feature_mask = create_backdoor_feature_mask(image_shape, trigger_size=args.trigger_size, offset=args.offset)

    # Backdoor test set
    backdoor_test_dataset = create_backdoor_test_set(
        test_dataset, trigger_size=args.trigger_size, trigger_value=args.trigger_value,
        target_label=args.target_label, offset=args.offset
    )
    backdoor_test_loader = DataLoader(backdoor_test_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Clean/trigger subsets for trigger-mode estimation
    subset_indices = list(range(0, min(2000, len(train_dataset)), 5))
    clean_subset = Subset(train_dataset, subset_indices)
    trigger_subset = BackdoorDataset(clean_subset, trigger_indices=range(len(clean_subset)),
                                     trigger_size=args.trigger_size, trigger_value=args.trigger_value,
                                     target_label=args.target_label, offset=args.offset)
    clean_loader_est   = DataLoader(clean_subset, batch_size=64, shuffle=False)
    trigger_loader_est = DataLoader(trigger_subset, batch_size=64, shuffle=False)
    subset_loader_noise = DataLoader(clean_subset, batch_size=64, shuffle=False)

    # Backbone
    backbone_model = load_pretrained_model(args.model_path, num_classes, image_shape[0], image_shape[1], device)
    backbone_model.eval()

    # Feature dim
    with torch.no_grad():
        dummy = torch.randn(1, *image_shape).to(device)
        h, _ = _extract_flat_features(backbone_model, dummy)
        feature_dim = h.shape[1]
    print(f"Feature dimension: {feature_dim}")

    # Wrapper
    instant_forget_model = EnhancedInstantForgetModel(
        backbone_model, feature_dim,
        sensitive_subspace_dim=args.subspace_dim,
        num_smoothing_samples=args.smoothing_samples,
        smoothing_sigma=args.smoothing_sigma,
        projection_strength=args.projection_strength,
        num_iterations=args.num_iterations,
        use_iterative=args.use_iterative,
        replace_strategy=args.replace_strategy,
        trigger_basis=args.trigger_basis
    ).to(device)

    instant_forget_model.smooth_kind = args.smooth_kind
    instant_forget_model.smooth_agg = args.smooth_agg
    instant_forget_model.smooth_gate = args.smooth_gate
    instant_forget_model.smooth_gate_tau = args.smooth_gate_tau
    # 重新构建 smoother 以应用上述属性（也可放进 __init__ 里做）
    instant_forget_model.smoother = InstantForgetSmoother(
        num_smoothing_samples=args.smoothing_samples,
        sigma=args.smoothing_sigma,
        kind=args.smooth_kind,
        agg=args.smooth_agg,
        use_gate=args.smooth_gate,
        gate_tau=args.smooth_gate_tau
    )

    # Baseline
    print("\n" + "="*60)
    print("BASELINE EVALUATION")
    print("="*60)
    clean_acc_baseline = evaluate_model(backbone_model, test_loader, device)
    asr_baseline       = evaluate_model(backbone_model, backdoor_test_loader, device)
    print(f"Baseline - Clean Acc: {clean_acc_baseline:.2f}%")
    print(f"Baseline - ASR (higher=worse): {asr_baseline:.2f}%")

    # Setup
    print("\n" + "="*60)
    print("INSTANTFORGET SETUP")
    print("="*60)
    if instant_forget_model.use_iterative:
        instant_forget_model.setup_unlearning(
            subset_loader_noise, feature_mask, device,
            num_perturbations=args.perturbations, sigma=args.subspace_sigma,
            subspace_mode='noise'
        )
    else:
        if args.subspace_mode == 'trigger':
            instant_forget_model.setup_unlearning(
                subset_loader_noise, feature_mask, device,
                subspace_mode='trigger',
                clean_loader=clean_loader_est,
                trigger_loader=trigger_loader_est
            )
        else:
            instant_forget_model.setup_unlearning(
                subset_loader_noise, feature_mask, device,
                num_perturbations=args.perturbations, sigma=args.subspace_sigma,
                subspace_mode='noise'
            )

    # Evaluate modes
    print("\n" + "="*60)
    print("INSTANTFORGET EVALUATION")
    print("="*60)
    def report(tag, mode):
        acc = evaluate_model(instant_forget_model, test_loader, device, mode=mode)
        asr = evaluate_model(instant_forget_model, backdoor_test_loader, device, mode=mode)
        print(f"[{tag:<12}] Clean Acc: {acc:6.2f}% | ASR: {asr:6.2f}% | ΔASR: {asr_baseline - asr:6.2f}")
        return acc, asr

    acc_fast, asr_fast = report("Fast", 'fast')
    acc_smoo, asr_smoo = report("Smooth", 'smooth')
    acc_full, asr_full = report("Full P→S", 'full')
    acc_sf  , asr_sf   = report("S→P", 'smooth_fast')
    acc_rep , asr_rep  = report("Replace", 'replace')
    acc_rfull, asr_rfull = report("Replace+Full", 'replace_full')

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Method':<25} {'Clean Acc':<12} {'Backdoor SR':<12} {'Reduction':<12}")
    print("-" * 65)
    print(f"{'Baseline':<25} {clean_acc_baseline:<12.2f} {asr_baseline:<12.2f} {'-':<12}")
    print(f"{'Fast (Proj)':<25} {acc_fast:<12.2f} {asr_fast:<12.2f} {asr_baseline - asr_fast:<12.2f}")
    print(f"{'Smooth':<25} {acc_smoo:<12.2f} {asr_smoo:<12.2f} {asr_baseline - asr_smoo:<12.2f}")
    print(f"{'Full (1+2)':<25} {acc_full:<12.2f} {asr_full:<12.2f} {asr_baseline - asr_full:<12.2f}")
    print(f"{'S→P':<25} {acc_sf:<12.2f} {asr_sf:<12.2f} {asr_baseline - asr_sf:<12.2f}")
    print(f"{'Replace':<25} {acc_rep:<12.2f} {asr_rep:<12.2f} {asr_baseline - asr_rep:<12.2f}")
    print(f"{'Replace+Full':<25} {acc_rfull:<12.2f} {asr_rfull:<12.2f} {asr_baseline - asr_rfull:<12.2f}")

    # Quick tips
    print("\n[Tips]")
    if acc_full < clean_acc_baseline - 5:
        print("- Clean drop is noticeable. Prefer --subspace_mode trigger --trigger_basis lda or reduce --projection_strength / --subspace_dim.")
    if asr_full > 10:
        print("- ASR remains high. Try --trigger_basis hybrid or increase --subspace_dim, or add Replace+Full at test-time.")

if __name__ == "__main__":
    main()
