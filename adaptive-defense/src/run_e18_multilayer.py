"""E18: Multi-layer Mahalanobis detection — can it catch WaNet?

E17: global-Mahalanobis on PENULTIMATE features catches additive triggers (Blended/SIG/
BadNets) but misses WaNet (geometric warping stays on the clean manifold at the deepest
layer). Hypothesis: WaNet's geometric distortion IS anomalous at SHALLOWER layers (before
spatial structure is pooled away). We fit a clean-only Mahalanobis detector at EACH ResNet
block and combine.

For each block i, we use spatially-averaged-pooled features (global avg pool of the block's
feature map) so the Mahalanobis covariance is tractable. Fit mean+cov on clean (no-augment),
calibrate per-layer τ_i to per-layer 5% FPR on held-out clean. An input is flagged if ANY
layer fires (max anomaly across layers) — OR we report per-layer tpr to see which layer
catches WaNet.

Decisive output per layer: tpr_triggered @ fpr_clean=0.05, for all 4 triggers, focus WaNet.
If a shallow layer catches WaNet (tpr ≫ penultimate's 0.6), multi-layer detection fixes it.

Reuses T2 src via tsrc trick.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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

# block submodule paths in HookedResNet18 (backbone is a Sequential; indices 4..7 are layers)
BLOCKS = ["backbone.4.0","backbone.4.1","backbone.5.0","backbone.5.1",
          "backbone.6.0","backbone.6.1","backbone.7.0","backbone.7.1"]


def _get(model, dotted):
    cur = model
    for p in dotted.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


@torch.no_grad()
def extract_multilayer(model, loader, device, want, target_label, max_n, batch_size):
    """Return dict {block: (N, C)} of global-avg-pooled block features + also penultimate."""
    feats = {b: [] for b in BLOCKS}
    feats["penult"] = []
    cache = {}
    handles = []
    for b in BLOCKS:
        def mk(nm):
            def h(_m,_i,out): cache[nm] = out
            return h
        handles.append(_get(model, b).register_forward_hook(mk(b)))
    n = 0; model.eval()
    for x, y in loader:
        x = x.to(device); yn = np.asarray(y)
        if want == "all": m = np.ones(len(yn), bool)
        elif want == "target": m = yn == target_label
        else: m = yn != target_label
        if m.sum() == 0: continue
        xb = x[torch.from_numpy(m)]
        penult = model.features(xb)             # triggers hooks
        for b in BLOCKS:
            fm = cache[b]                        # (B,C,H,W)
            feats[b].append(fm.mean(dim=(2,3)).cpu().numpy())   # global avg pool -> (B,C)
        feats["penult"].append(penult.cpu().numpy())
        n += xb.shape[0]
        if n >= max_n: break
    for h in handles: h.remove()
    return {k: np.concatenate(v)[:max_n].astype(np.float64) for k, v in feats.items()}


def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3*np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)

def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_fit", type=int, default=4000)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT/"results"))
    p.add_argument("--output_root", default="results")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.t2_results)/f"{args.trigger}__{args.seed}"/"ckpt.pt"
    if not ckpt.exists(): print(f"[error] {ckpt}",file=sys.stderr); return 1
    out_dir = Path(args.output_root)/f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir/"e18_multilayer.json"
    log = lambda m: utils_mod.log_line(out_dir/"log.txt", m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E18-multilayer trigger={args.trigger} seed={args.seed}")

    model = models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    splits_na = data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"), augment="none")
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    # FIT on no-augment train, CALIBRATE on held-out clean test, EVAL trig on test
    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    cal_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    F_fit = extract_multilayer(model, fit_loader, device, "all", args.target_label, args.n_fit, args.batch_size)
    F_cal = extract_multilayer(model, cal_loader, device, "all", args.target_label, args.n_fit, args.batch_size)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    F_trig = extract_multilayer(model, trig_loader, device, "nontarget", args.target_label, args.n_fit, args.batch_size)

    layers = BLOCKS + ["penult"]
    per_layer = {}
    fire_clean = {}; fire_trig = {}
    for L in layers:
        mu, inv = maha_fit(F_fit[L])
        s_cal = maha_score(F_cal[L], mu, inv)
        tau = np.quantile(s_cal, 1 - args.fpr)
        s_clean = maha_score(F_cal[L], mu, inv)   # held-out clean (same as cal here)
        s_trig = maha_score(F_trig[L], mu, inv)
        tpr = float((s_trig > tau).mean())
        fpr = float((s_clean > tau).mean())
        per_layer[L] = {"tpr_triggered": tpr, "fpr_clean": fpr, "tau": float(tau)}
        fire_clean[L] = (s_clean > tau)
        fire_trig[L] = (s_trig > tau)
        log(f"  {L:14s}: tpr={tpr:.3f} fpr={fpr:.3f}")

    # OR-combine: flag if ANY layer fires. Calibrate combined to 5% by adjusting per-layer
    # to fpr/len(layers) (Bonferroni) — report both raw-OR and bonferroni-OR.
    n = len(layers)
    # raw OR at per-layer 5%
    clean_or = np.zeros(len(F_cal["penult"]), bool)
    trig_or = np.zeros(len(F_trig["penult"]), bool)
    for L in layers:
        clean_or |= fire_clean[L]; trig_or |= fire_trig[L]
    raw_or = {"tpr": float(trig_or.mean()), "fpr": float(clean_or.mean())}
    # bonferroni OR: per-layer fpr = 0.05/n
    clean_b = np.zeros(len(F_cal["penult"]), bool)
    trig_b = np.zeros(len(F_trig["penult"]), bool)
    for L in layers:
        mu, inv = maha_fit(F_fit[L])
        s_cal = maha_score(F_cal[L], mu, inv)
        tau_b = np.quantile(s_cal, 1 - args.fpr/n)
        clean_b |= (maha_score(F_cal[L], mu, inv) > tau_b)
        trig_b |= (maha_score(F_trig[L], mu, inv) > tau_b)
    bonf_or = {"tpr": float(trig_b.mean()), "fpr": float(clean_b.mean())}
    log(f"  RAW-OR(per-layer 5%): tpr={raw_or['tpr']:.3f} fpr={raw_or['fpr']:.3f}")
    log(f"  BONF-OR(per-layer {args.fpr/n:.3f}): tpr={bonf_or['tpr']:.3f} fpr={bonf_or['fpr']:.3f}")

    results = {"trigger": args.trigger, "seed": args.seed,
               "per_layer": per_layer, "raw_or": raw_or, "bonf_or": bonf_or}
    with open(out_json, "w") as f: json.dump(results, f, indent=2)
    # which single layer best catches this trigger
    best_L = max(layers, key=lambda L: per_layer[L]["tpr_triggered"])
    log(f"VERDICT {args.trigger}: best_layer={best_L} tpr={per_layer[best_L]['tpr_triggered']:.3f} | "
        f"bonf-OR tpr={bonf_or['tpr']:.3f}@fpr={bonf_or['fpr']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
