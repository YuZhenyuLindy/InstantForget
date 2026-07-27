"""E10: Logit margin & Δlogit-from-projection per trigger.

Directly quantifies the E09 finding that "prediction margin determines
defendability".

For each (trigger, seed), measure on triggered samples:
  - target_logit                                            (baseline)
  - max_other_logit = max_{c != target} logit_c             (baseline)
  - margin = target_logit - max_other_logit                  (per-sample)

For each k ∈ {1, 2, 4, 9}, project out the top-k of U from features, recompute
logits, and measure:
  - delta_logit_target = target_logit_baseline - target_logit_after_proj
  - flip rate: fraction of samples where prediction switches away from target

Test prediction (from E09): BadNets has small margin → easy to flip; distributed
triggers have large margin → projection's delta_logit insufficient to flip.

Writes per cell: logit_stats.json.
Reuses imports from run_e09.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import importlib.util
from types import ModuleType
T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc"); _pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg

def _load_t2(name):
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", T2_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

data_mod = _load_t2("data")
utils_mod = _load_t2("utils")
models_mod = _load_t2("models")
triggers_mod = _load_t2("triggers")


@torch.no_grad()
def extract_features_simple(model, loader, device, max_n):
    """Return H (n, d) and y_orig (n,)."""
    H, ys = [], []
    seen = 0
    model.eval()
    for batch in loader:
        x, y = batch
        x = x.to(device, non_blocking=True)
        H.append(model.features(x).cpu().numpy())
        ys.append(np.asarray(y))
        seen += x.shape[0]
        if seen >= max_n:
            break
    return (
        np.concatenate(H, 0)[:max_n].astype(np.float64),
        np.concatenate(ys, 0)[:max_n],
    )


@torch.no_grad()
def extract_paired(model, paired_loader, device, max_n):
    """Return (H_c, H_t)."""
    Hc, Ht = [], []
    seen = 0
    model.eval()
    for batch in paired_loader:
        x_clean, x_trig, _ = batch
        x_clean = x_clean.to(device, non_blocking=True)
        x_trig = x_trig.to(device, non_blocking=True)
        Hc.append(model.features(x_clean).cpu().numpy())
        Ht.append(model.features(x_trig).cpu().numpy())
        seen += x_clean.shape[0]
        if seen >= max_n:
            break
    return (
        np.concatenate(Hc, 0)[:max_n].astype(np.float64),
        np.concatenate(Ht, 0)[:max_n].astype(np.float64),
    )


def compute_trigger_U(H_c, H_t, k_max):
    D = H_t - H_c
    _, _, Vh = np.linalg.svd(D, full_matrices=False)
    return Vh[:k_max].T                       # (d, k_max)


def head_logits(model_head_weight, model_head_bias, H):
    """H: (n, d) numpy. Returns logits (n, C)."""
    return H @ model_head_weight.T + model_head_bias


def logit_stats(logits, target_label, original_labels):
    """Return dict with margin distribution + predicted-target rate.

    Only counts samples whose ORIGINAL label != target_label (per ASR convention).
    """
    mask = original_labels != target_label
    if mask.sum() == 0:
        return {"n": 0}
    L = logits[mask]
    yo = original_labels[mask]
    target_logit = L[:, target_label]
    # mask out target column to find max of others
    other = L.copy()
    other[:, target_label] = -np.inf
    max_other = other.max(axis=1)
    margin = target_logit - max_other         # > 0 means predicting target
    flip_rate = float((margin < 0).mean())    # not predicting target
    return {
        "n": int(mask.sum()),
        "target_logit_mean": float(target_logit.mean()),
        "target_logit_std": float(target_logit.std()),
        "max_other_logit_mean": float(max_other.mean()),
        "margin_mean": float(margin.mean()),
        "margin_median": float(np.median(margin)),
        "margin_p10": float(np.percentile(margin, 10)),
        "margin_p90": float(np.percentile(margin, 90)),
        "predicted_target_rate": float(1.0 - flip_rate),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True,
                   choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_paired", type=int, default=2000)
    p.add_argument("--n_eval", type=int, default=5000)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 9])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.t2_results) / f"{args.trigger}__{args.seed}" / "ckpt.pt"
    if not ckpt_path.exists():
        print(f"[error] {ckpt_path} not found", file=sys.stderr); return 1

    out_dir = Path(args.output_root) / f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "logit_stats.json"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists():
        log(f"[skip] {out_json}")
        return 0
    log(f"E10 trigger={args.trigger} seed={args.seed}")

    # model
    model = models_mod.build_model("resnet18", num_classes=10).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)      # (C, d)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)        # (C,)
    log(f"loaded head: W={W.shape}, b={b.shape}")

    # data
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trigger_fn = triggers_mod.build_trigger(args.trigger, {})

    # 1. Compute trigger subspace U from train-set paired features (large n for stability)
    paired = triggers_mod.make_paired_dataset(splits.train_clean, trigger_fn,
                                               n=args.n_paired)
    paired_loader = data_mod.make_loader(paired, args.batch_size,
                                          shuffle=False, num_workers=2)
    H_c_train, H_t_train = extract_paired(model, paired_loader, device, args.n_paired)
    k_max = max(args.ks)
    U = compute_trigger_U(H_c_train, H_t_train, k_max)   # (d, k_max)
    log(f"U computed with k_max={k_max} from {H_c_train.shape[0]} paired samples")

    # 2. Extract test-set triggered features (the ones we actually want to defend on)
    triggered_test = triggers_mod.apply_pixel_trigger_all(
        splits.test_clean, trigger_fn, args.target_label)
    test_loader = data_mod.make_loader(triggered_test, args.batch_size,
                                        shuffle=False, num_workers=2)
    H_test, y_orig = extract_features_simple(model, test_loader, device, args.n_eval)
    log(f"test features: {H_test.shape}, original labels: {len(set(y_orig.tolist()))} classes")

    # 3. Baseline (no projection) stats
    logits_base = head_logits(W, b, H_test)              # (n, C)
    base_stats = logit_stats(logits_base, args.target_label, y_orig)
    log(f"BASELINE margin: mean={base_stats['margin_mean']:.4f}, "
        f"median={base_stats['margin_median']:.4f}, "
        f"p10={base_stats['margin_p10']:.4f}, p90={base_stats['margin_p90']:.4f}")
    log(f"BASELINE predicted_target_rate (= ASR) = {base_stats['predicted_target_rate']:.4f}")

    # 4. Per-k projection stats
    per_k = {}
    target_W = W[args.target_label]                      # (d,)
    target_W_norm = float(np.linalg.norm(target_W))
    for k in args.ks:
        U_k = U[:, :k]                                   # (d, k)
        # h_proj = h - U_k U_k^T h (alpha=1 full projection)
        H_proj = H_test - (H_test @ U_k) @ U_k.T
        logits_proj = head_logits(W, b, H_proj)
        s = logit_stats(logits_proj, args.target_label, y_orig)

        # Per-sample delta_logit_target (we have target column shift)
        mask = y_orig != args.target_label
        delta_tgt = (logits_base[mask, args.target_label]
                     - logits_proj[mask, args.target_label])

        # Theoretical delta from formula: (h · U_k)(U_k · W[target])
        # = (h @ U_k)(U_k.T @ W[target])
        proj_W = U_k.T @ target_W                        # (k,)
        proj_h = H_test[mask] @ U_k                      # (n_mask, k)
        delta_theoretical = proj_h @ proj_W

        s["delta_logit_target_mean"] = float(delta_tgt.mean())
        s["delta_logit_target_p50"] = float(np.median(delta_tgt))
        s["delta_logit_target_p90"] = float(np.percentile(delta_tgt, 90))
        s["delta_theoretical_mean"] = float(delta_theoretical.mean())
        s["U_k_alignment_with_W_target"] = float(
            np.linalg.norm(proj_W) / target_W_norm
        )
        # Headline: how many of margins are smaller than delta_tgt?
        # i.e., on what fraction of samples does projection successfully flip prediction?
        margin_baseline = (logits_base[mask, args.target_label]
                           - np.delete(logits_base[mask], args.target_label, axis=1).max(axis=1))
        s["fraction_margin_exceeded"] = float((delta_tgt > margin_baseline).mean())
        per_k[k] = s
        log(f"k={k}  ASR={s['predicted_target_rate']:.4f}  "
            f"Δlogit_mean={s['delta_logit_target_mean']:.4f}  "
            f"frac_flipped={s['fraction_margin_exceeded']:.4f}  "
            f"U_k·W_norm/||W||={s['U_k_alignment_with_W_target']:.4f}")

    # 5. Save
    out = {
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "n_eval_nontarget": int(base_stats["n"]),
        "n_paired_for_U": int(H_c_train.shape[0]),
        "W_target_norm": target_W_norm,
        "baseline": base_stats,
        "per_k": {str(k): s for k, s in per_k.items()},
    }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    log(f"wrote {out_json.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
