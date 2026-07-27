"""E15: Empirical TV(P(h|triggered), P(h|clean,target)) via best-gate error.

Le Cam: for two distributions P, Q, the minimum total error of ANY test is 1 − TV(P,Q),
so the best achievable balanced gate accuracy is (1 + TV)/2. We turn this around:
train the STRONGEST gates we can to separate
    P0 = features of clean target-class inputs
    P1 = features of triggered (non-target-origin) inputs
and the BEST balanced accuracy any gate achieves is a lower bound on (1 + TV)/2,
i.e. TV ≥ 2·acc − 1. A SMALL best-accuracy ⇒ SMALL TV ⇒ assumption (A2) quantified:
the two feature distributions are nearly indistinguishable, so no gate can separate them.

We try a family of gates (the richer the family, the tighter the TV lower bound):
    - linear (logistic regression) on raw features
    - linear on whitened features
    - 2-layer MLP
    - 1-NN on a held-out split (nonparametric, captures arbitrary geometry)
and report the best balanced test accuracy + implied TV lower bound.

Crucially we ALSO compute the SAME thing for an EASY control: clean target vs clean
NON-target features (these SHOULD be separable, acc near 1, TV near 1) — to show our
pipeline can detect separability when it exists, so the low triggered-vs-target number
is real, not a pipeline artifact.

Reuses T2 src via tsrc trick.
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
def feats_clean_by_label(model, loader, device, target_label, max_per_group):
    """Return (H_target, H_nontarget) clean features."""
    Ht, Hn = [], []
    nt = nn = 0
    model.eval()
    for x, y in loader:
        x = x.to(device)
        h = model.features(x).cpu().numpy()
        y = np.asarray(y)
        for hi, yi in zip(h, y):
            if yi == target_label and nt < max_per_group:
                Ht.append(hi); nt += 1
            elif yi != target_label and nn < max_per_group:
                Hn.append(hi); nn += 1
        if nt >= max_per_group and nn >= max_per_group:
            break
    return np.array(Ht), np.array(Hn)


@torch.no_grad()
def feats_triggered_nontarget(model, loader, device, target_label, max_n):
    """Features of triggered inputs whose ORIGINAL label != target."""
    H = []
    n = 0
    model.eval()
    for x, y in loader:
        x = x.to(device); y = np.asarray(y)
        keep = y != target_label
        if keep.sum() == 0:
            continue
        h = model.features(x[torch.from_numpy(keep)]).cpu().numpy()
        for hi in h:
            if n < max_n:
                H.append(hi); n += 1
        if n >= max_n:
            break
    return np.array(H)


# ---- gate families: return best balanced test accuracy ----

def _split(X, frac=0.6, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    k = int(frac * len(X))
    return idx[:k], idx[k:]


def balanced_acc(P0, P1, seed=0):
    """Best balanced test accuracy across a family of gates separating P0 vs P1.
    Equal-sized groups. Returns dict of per-gate acc and the max."""
    n = min(len(P0), len(P1))
    P0, P1 = P0[:n], P1[:n]
    X = np.vstack([P0, P1]); y = np.r_[np.zeros(n), np.ones(n)]
    tr, te = _split(np.arange(2 * n), 0.6, seed)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

    accs = {}

    # standardize using train stats
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Ztr = (Xtr - mu) / sd; Zte = (Xte - mu) / sd

    # 1. logistic regression (linear) — simple GD
    def logreg(Ztr, ytr, Zte, yte, iters=300, lr=0.1):
        w = np.zeros(Ztr.shape[1]); b = 0.0
        for _ in range(iters):
            z = Ztr @ w + b
            p = 1 / (1 + np.exp(-z))
            gw = Ztr.T @ (p - ytr) / len(ytr); gb = (p - ytr).mean()
            w -= lr * gw; b -= lr * gb
        pred = (Zte @ w + b) > 0
        return _bal(pred, yte)
    accs["linear"] = logreg(Ztr, ytr, Zte, yte)

    # 2. whitened linear (PCA-whiten train, then logreg)
    U, S, Vt = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)
    Wht = Vt.T / (S / np.sqrt(len(Ztr)) + 1e-3)
    accs["whitened_linear"] = logreg(Ztr @ Wht, ytr, Zte @ Wht, yte)

    # 3. 2-layer MLP (small, numpy)
    accs["mlp"] = _mlp(Ztr, ytr, Zte, yte, seed)

    # 4. 1-NN (nonparametric)
    accs["1nn"] = _onenn(Ztr, ytr, Zte, yte)

    best = max(accs.values())
    return {"per_gate": accs, "best_acc": best, "tv_lower_bound": max(0.0, 2 * best - 1)}


def _bal(pred, y):
    pred = pred.astype(float)
    m0 = y == 0; m1 = y == 1
    a0 = (pred[m0] == 0).mean() if m0.any() else 0
    a1 = (pred[m1] == 1).mean() if m1.any() else 0
    return 0.5 * (a0 + a1)


def _mlp(Xtr, ytr, Xte, yte, seed, hid=64, iters=400, lr=0.05):
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    W1 = rng.standard_normal((d, hid)) * 0.1; b1 = np.zeros(hid)
    W2 = rng.standard_normal(hid) * 0.1; b2 = 0.0
    for _ in range(iters):
        Z1 = Xtr @ W1 + b1; A1 = np.maximum(Z1, 0)
        z = A1 @ W2 + b2; p = 1 / (1 + np.exp(-z))
        dz = (p - ytr) / len(ytr)
        gW2 = A1.T @ dz; gb2 = dz.sum()
        dA1 = np.outer(dz, W2) * (Z1 > 0)
        gW1 = Xtr.T @ dA1; gb1 = dA1.sum(0)
        W2 -= lr * gW2; b2 -= lr * gb2; W1 -= lr * gW1; b1 -= lr * gb1
    Z1 = Xte @ W1 + b1; A1 = np.maximum(Z1, 0)
    pred = (A1 @ W2 + b2) > 0
    return _bal(pred, yte)


def _onenn(Xtr, ytr, Xte, yte, max_ref=1500):
    if len(Xtr) > max_ref:
        Xtr, ytr = Xtr[:max_ref], ytr[:max_ref]
    # batched euclidean
    preds = []
    for i in range(0, len(Xte), 256):
        chunk = Xte[i:i+256]
        d2 = ((chunk[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        preds.append(ytr[d2.argmin(1)])
    return _bal(np.concatenate(preds), yte)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--max_group", type=int, default=2000)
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
    if not ckpt.exists(): print(f"[error] {ckpt}", file=sys.stderr); return 1
    out_dir = Path(args.output_root)/f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir/"e15_tv.json"
    log = lambda m: utils_mod.log_line(out_dir/"log.txt", m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E15-TV trigger={args.trigger} seed={args.seed}")

    model = models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    # clean features by label (use test split)
    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size, False, 2)
    H_tgt, H_nontgt = feats_clean_by_label(model, clean_loader, device,
                                           args.target_label, args.max_group)
    # triggered features (non-target origin)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    H_trig = feats_triggered_nontarget(model, trig_loader, device,
                                       args.target_label, args.max_group)
    log(f"sizes: clean_target={len(H_tgt)} clean_nontarget={len(H_nontgt)} triggered={len(H_trig)}")

    # MAIN: triggered vs clean-target (should be HARD → low acc, low TV)
    main = balanced_acc(H_trig, H_tgt, args.seed)
    log(f"[triggered vs clean-target] best_acc={main['best_acc']:.3f} "
        f"TV_lb={main['tv_lower_bound']:.3f}  per_gate={ {k:round(v,3) for k,v in main['per_gate'].items()} }")

    # CONTROL: clean-target vs clean-nontarget (should be EASY → high acc, high TV)
    ctrl = balanced_acc(H_tgt, H_nontgt, args.seed)
    log(f"[CONTROL clean-target vs clean-nontarget] best_acc={ctrl['best_acc']:.3f} "
        f"TV_lb={ctrl['tv_lower_bound']:.3f}")

    out = {"trigger": args.trigger, "seed": args.seed,
           "triggered_vs_target": main, "control_target_vs_nontarget": ctrl}
    with open(out_json, "w") as f: json.dump(out, f, indent=2)
    log(f"VERDICT {args.trigger}: triggered-vs-target best_acc={main['best_acc']:.3f} "
        f"(TV≥{main['tv_lower_bound']:.3f}) | control acc={ctrl['best_acc']:.3f} "
        f"({'pipeline OK' if ctrl['best_acc']>0.9 else 'PIPELINE SUSPECT'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
