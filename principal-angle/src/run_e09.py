"""E09: Principal angle (U vs T) + gradient alignment (U vs g) per trigger.

Tests the E07 reinterpretation: SVD-of-(H_t - H_c) may systematically miss
the model's actual trigger pathway for distributed triggers.

Per (trigger, seed) outputs JSON with:
  - principal angles ρ between trigger subspace U and task subspace T
  - alignment of U_top1 with gradient direction g = ∇_h logit_target
  - fraction of gradient captured by U_{1, 4, 9}
  - gradient magnitude (sanity)

Reuses T2 src/ via the same tsrc-renamed import trick as causal-tracing-cv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# --- Import T2 modules as `tsrc` to avoid colliding with local src/
import importlib.util
from types import ModuleType
T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc"); _pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg

def _load_t2(name: str):
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", T2_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

data_mod = _load_t2("data")
utils_mod = _load_t2("utils")
models_mod = _load_t2("models")
triggers_mod = _load_t2("triggers")


# ---------- core math ----------

def principal_angles(U: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Return principal angles (in radians, ascending) between two subspaces.
    U: (d, k_U), T: (d, k_T), both with orthonormal columns.
    """
    # SVD of U^T T gives singular values = cosines of principal angles.
    M = U.T @ T                                          # (k_U, k_T)
    cos_angles = np.linalg.svd(M, compute_uv=False)
    cos_angles = np.clip(cos_angles, -1.0, 1.0)
    return np.arccos(cos_angles)                         # ascending: smallest angle first


def orthonormalize_columns(X: np.ndarray) -> np.ndarray:
    """Orthonormalize columns via thin QR. X: (d, k)."""
    Q, _ = np.linalg.qr(X)
    return Q


def proj_norm_sq(v: np.ndarray, U: np.ndarray) -> float:
    """||proj_U(v)||^2 where U has orthonormal columns."""
    coeffs = U.T @ v
    return float((coeffs * coeffs).sum())


# ---------- subspace constructions ----------

@torch.no_grad()
def extract_features(model, loader, device, max_n: int):
    """Return (H_c, H_t, labels) where labels are the ORIGINAL clean labels."""
    Hc, Ht, ys = [], [], []
    seen = 0
    model.eval()
    for batch in loader:
        x_clean, x_trig, y = batch
        x_clean = x_clean.to(device, non_blocking=True)
        x_trig = x_trig.to(device, non_blocking=True)
        Hc.append(model.features(x_clean).cpu().numpy())
        Ht.append(model.features(x_trig).cpu().numpy())
        ys.append(np.asarray(y))
        seen += x_clean.shape[0]
        if seen >= max_n:
            break
    H_c = np.concatenate(Hc, 0)[:max_n].astype(np.float64)
    H_t = np.concatenate(Ht, 0)[:max_n].astype(np.float64)
    labels = np.concatenate(ys, 0)[:max_n]
    return H_c, H_t, labels


def trigger_subspace(H_c, H_t, k: int) -> np.ndarray:
    """Top-k right singular vectors of D = H_t - H_c. Returns (d, k) orthonormal."""
    D = H_t - H_c                                         # (n, d)
    _, _, Vh = np.linalg.svd(D, full_matrices=False)
    return Vh[:k].T                                       # (d, k)


def task_subspace(H_c, labels, k: int, num_classes: int = 10) -> np.ndarray:
    """LDA-style: take top-k right singular vectors of stacked class-mean differences.
    Returns (d, k) orthonormal.
    """
    mu_global = H_c.mean(axis=0)                          # (d,)
    M = np.zeros((num_classes, H_c.shape[1]))
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            M[c] = H_c[mask].mean(axis=0) - mu_global
    # SVD of M: (C, d). Right singular vectors are in feature space.
    _, _, Vh = np.linalg.svd(M, full_matrices=False)
    return Vh[:k].T                                       # (d, k)


# ---------- gradient direction ----------

def gradient_direction(model, x_trig_loader, device, target_label: int, max_n: int) -> np.ndarray:
    """Compute mean direction of ∇_h logit_target over `max_n` triggered samples.

    h is the penultimate feature; we backprop logit_target w.r.t. h.
    Returns d-vector (normalized later).
    """
    model.eval()
    g_sum = None
    seen = 0
    for batch in x_trig_loader:
        x, _ = batch
        x = x.to(device, non_blocking=True)
        h = model.features(x).detach().clone().requires_grad_(True)
        logits = model.head(h)
        target_logits = logits[:, target_label].sum()
        target_logits.backward()
        g_batch = h.grad.detach().cpu().numpy().astype(np.float64)   # (B, d)
        g_batch_sum = g_batch.sum(axis=0)
        if g_sum is None:
            g_sum = g_batch_sum
        else:
            g_sum = g_sum + g_batch_sum
        seen += x.shape[0]
        if seen >= max_n:
            break
    g = g_sum / max(seen, 1)
    return g                                              # not yet normalized


# ---------- main per-cell pipeline ----------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True,
                   choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_paired", type=int, default=2000,
                   help="paired samples for H_c, H_t, labels")
    p.add_argument("--n_grad", type=int, default=1000,
                   help="triggered samples for gradient direction")
    p.add_argument("--k_trigger", type=int, default=9)
    p.add_argument("--k_task", type=int, default=9)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results",
                   default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.t2_results) / f"{args.trigger}__{args.seed}" / "ckpt.pt"
    if not ckpt_path.exists():
        print(f"[error] ckpt missing: {ckpt_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_root) / f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "principal_angle.json"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)

    if (not args.force) and out_json.exists():
        log(f"[skip] {out_json} exists; pass --force to recompute")
        return 0

    log(f"E09 trigger={args.trigger} seed={args.seed} target={args.target_label}")

    # ---- model
    model = models_mod.build_model("resnet18", num_classes=10).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    log(f"loaded {ckpt_path}")

    # ---- data: train split (large) for paired features (more samples for subspace stability)
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trigger_fn = triggers_mod.build_trigger(args.trigger, {})

    paired = triggers_mod.make_paired_dataset(splits.train_clean, trigger_fn, n=args.n_paired)
    paired_loader = data_mod.make_loader(paired, args.batch_size, shuffle=False, num_workers=2)
    log(f"extracting features for {args.n_paired} samples...")
    H_c, H_t, labels = extract_features(model, paired_loader, device, max_n=args.n_paired)
    log(f"  H_c={H_c.shape}, H_t={H_t.shape}, labels in {sorted(set(labels.tolist()))}")

    # ---- subspaces
    U = trigger_subspace(H_c, H_t, args.k_trigger)
    T = task_subspace(H_c, labels, args.k_task, num_classes=10)
    log(f"U: ({U.shape[0]}, {U.shape[1]}); T: ({T.shape[0]}, {T.shape[1]})")

    # Sanity: columns should be ~orthonormal already (from SVD), but re-orthonormalize for safety
    U = orthonormalize_columns(U)
    T = orthonormalize_columns(T)

    # ---- principal angles
    angles = principal_angles(U, T)                       # ascending
    angles_deg = np.degrees(angles)
    log(f"principal angles (deg): min={angles_deg[0]:.2f}, mean={angles_deg.mean():.2f}, max={angles_deg[-1]:.2f}")

    # ---- gradient direction on triggered samples
    triggered_all = triggers_mod.apply_pixel_trigger_all(
        splits.test_clean, trigger_fn, args.target_label)
    trig_loader = data_mod.make_loader(triggered_all, args.batch_size, shuffle=False, num_workers=2)
    log(f"computing gradient on {args.n_grad} triggered samples...")
    g = gradient_direction(model, trig_loader, device, args.target_label, max_n=args.n_grad)
    g_norm = float(np.linalg.norm(g))
    g_unit = g / max(g_norm, 1e-12)
    log(f"||g||={g_norm:.4f}")

    # ---- alignments
    align_g_U_top1 = float(abs(np.dot(g_unit, U[:, 0])))
    frac_g_in_U = {}
    for k_try in (1, 4, 9):
        if k_try <= U.shape[1]:
            frac_g_in_U[k_try] = proj_norm_sq(g_unit, U[:, :k_try])
    frac_g_in_T = proj_norm_sq(g_unit, T)

    log(f"|<g, U_top1>| = {align_g_U_top1:.4f}")
    for k_try, frac in frac_g_in_U.items():
        log(f"frac of g in U_top{k_try}: {frac:.4f}")
    log(f"frac of g in T: {frac_g_in_T:.4f}")

    # ---- save
    result = {
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "n_paired": int(H_c.shape[0]),
        "n_grad": args.n_grad,
        "k_trigger": int(U.shape[1]),
        "k_task": int(T.shape[1]),
        "principal_angles_deg": angles_deg.tolist(),
        "rho_min_deg": float(angles_deg[0]),
        "rho_mean_deg": float(angles_deg.mean()),
        "rho_max_deg": float(angles_deg[-1]),
        "g_norm": g_norm,
        "align_g_U_top1": align_g_U_top1,
        "frac_g_in_U": {str(k): float(v) for k, v in frac_g_in_U.items()},
        "frac_g_in_T": float(frac_g_in_T),
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    log(f"wrote {out_json.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
