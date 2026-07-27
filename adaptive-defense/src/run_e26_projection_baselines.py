"""E26: feature/weight-space projection baselines vs InstantForget (MAHARESET).

Purpose: address the "your projection is just LEACE / concurrent with DAMP" reviewer
concern by putting the standard closed-form projection erasers in the SAME harness and
operating point as our method, on the SAME poisoned checkpoints.

Methods compared (all evaluated with the unbiased E19 protocol):
  - none          : no edit (sanity row).
  - svd_proj      : rank-1 projection along top singular vector of (H_t - H_c).
                    P_alpha = I - alpha * u u^T applied to features. This is the OLD
                    InstantForget Stage-I editor and the SAL-style baseline.
  - leace         : LEACE (Belrose et al., NeurIPS 2023) closed-form linear concept
                    eraser for the binary concept Z = triggered(1) vs clean(0). For a
                    binary concept LEACE removes exactly the whitened mean-difference
                    direction; it is an input-independent affine map (no alpha).
  - damp_adapted  : single-layer adaptation of DAMP (Hatami et al., 2026). DAMP edits the
                    NEXT operator W^{l+1} <- W^{l+1} (I - alpha Q Q^T) using a forget
                    direction = forget prototype residual after the retain-prototype span,
                    with alpha from probe separability. Here the single "stage" is the
                    penultimate feature space and the next operator is the linear head:
                      q  = normalize( mu_trig - R R^+ mu_trig ),  R = clean per-class means
                      a  = held-out logistic-probe accuracy (triggered vs clean)
                      alpha = clip(2a - 1, 0, 1)         (single layer -> depth ramp = 1)
                      W' = W (I - alpha q q^T)            (head weight edited, bias kept)
                    NOTE: this is an ADAPTATION (task differs: backdoor removal, not class
                    unlearning; single layer; head as next operator). Labelled as such.
  - mahareset     : OUR method (clean-only Mahalanobis gate + non-target-mean reset).

IMPORTANT (honesty): svd_proj / leace / damp_adapted all USE triggered samples (paired
H_c/H_t) to estimate their edit direction, i.e. they ASSUME trigger access. MAHARESET does
NOT (clean-only). Each baseline row records "assumes_trigger_access": true. The intended
takeaway is that even WITH trigger access, plain closed-form projection does not dominate
our clean-only reset across the distributed triggers (Blended/WaNet/SIG).

Reuses T2 src via the tsrc trick (same as E19/E23).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import ModuleType

import importlib.util
import numpy as np
import torch


T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc")
_pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg


def _load_t2(name):
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", T2_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


data_mod = _load_t2("data")
utils_mod = _load_t2("utils")
models_mod = _load_t2("models")
triggers_mod = _load_t2("triggers")


# ---------------- feature extraction (identical protocol to E19) ----------------

@torch.no_grad()
def feats_labels(model, loader, device, max_n, indices=None):
    H = []
    Y = []
    gi = 0
    n = 0
    model.eval()
    for x, y in loader:
        x = x.to(device)
        yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and n < max_n:
                H.append(hi)
                Y.append(yi)
                n += 1
            gi += 1
        if n >= max_n and indices is None:
            break
    return np.array(H, dtype=np.float64), np.array(Y)


@torch.no_grad()
def feats_triggered(model, loader, device, target_label, max_n, indices=None):
    H = []
    gi = 0
    n = 0
    model.eval()
    for x, y in loader:
        x = x.to(device)
        yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and yi != target_label and n < max_n:
                H.append(hi)
                n += 1
            gi += 1
    return np.array(H, dtype=np.float64)


# ---------------- detector + edits ----------------

def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def leace_fit(Hc, Ht, ridge=1e-3):
    """Closed-form LEACE eraser for the binary concept triggered(1) vs clean(0).

    Returns the affine eraser r(x) = x - A * (B . (x - mu)) implemented as a rank-1
    oblique projector. For a binary concept this is exactly LEACE (Belrose 2023):
    whiten, project out the (whitened) cross-covariance direction, unwhiten.
    """
    X = np.concatenate([Hc, Ht], 0)
    Z = np.concatenate([np.zeros(len(Hc)), np.ones(len(Ht))])
    mu = X.mean(0)
    Xc = X - mu
    n = len(X)
    Sigma = (Xc.T @ Xc) / n + ridge * np.eye(X.shape[1])
    zc = Z - Z.mean()
    sigma_xz = (Xc.T @ zc) / n  # (d,)
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.clip(evals, 1e-12, None)
    inv_sqrt = (evecs * (evals ** -0.5)) @ evecs.T
    sqrt = (evecs * (evals ** 0.5)) @ evecs.T
    direction = inv_sqrt @ sigma_xz
    nrm = float(np.linalg.norm(direction))
    if nrm < 1e-12:
        z = np.zeros_like(mu)
        return {"mu": mu, "A": z, "B": z}
    u = direction / nrm
    return {"mu": mu, "A": sqrt @ u, "B": inv_sqrt @ u}


def leace_apply(H, fit):
    return H - ((H - fit["mu"]) @ fit["B"])[:, None] * fit["A"][None, :]


def probe_accuracy(Hc, Ht, seed=0, iters=300, lr=0.5):
    """Dependency-free logistic-probe accuracy (clean vs triggered), 80/20 split.
    Used only to set DAMP's alpha = clip(2a-1, 0, 1)."""
    X = np.concatenate([Hc, Ht], 0)
    y = np.concatenate([np.zeros(len(Hc)), np.ones(len(Ht))])
    m = X.mean(0)
    s = X.std(0) + 1e-6
    Xs = (X - m) / s
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    ntr = int(0.8 * len(X))
    tr, te = idx[:ntr], idx[ntr:]
    w = np.zeros(X.shape[1])
    bbias = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Xs[tr] @ w + bbias)))
        g = p - y[tr]
        w -= lr * (Xs[tr].T @ g / len(tr) + 1e-4 * w)
        bbias -= lr * g.mean()
    if len(te) == 0:
        return 1.0
    pred = (1.0 / (1.0 + np.exp(-(Xs[te] @ w + bbias)))) > 0.5
    return float((pred == y[te]).mean())


def damp_fit_head(H_fit, Y_fit, Ht, W, alpha_probe):
    """Single-layer DAMP adaptation. Returns edited head weight W' and diagnostics."""
    classes = np.unique(Y_fit)
    R = np.stack([H_fit[Y_fit == c].mean(0) for c in classes], axis=1)  # (d, C)
    mu_f = Ht.mean(0)
    proj = R @ np.linalg.pinv(R) @ mu_f
    d_f = mu_f - proj
    nrm = float(np.linalg.norm(d_f))
    q = d_f / nrm if nrm > 1e-12 else np.zeros_like(d_f)
    alpha = float(np.clip(2.0 * alpha_probe - 1.0, 0.0, 1.0))  # depth ramp = 1 (single layer)
    W_edit = W - alpha * (W @ q)[:, None] * q[None, :]
    return W_edit, {"alpha": alpha, "probe_acc": float(alpha_probe), "residual_norm": nrm}


def apply_edit(H, method, **kw):
    if method == "none":
        return H
    if method == "svd_proj":
        u = kw["u"]
        a = kw["alpha"]
        return H - a * (H @ u)[:, None] * u[None, :]
    if method == "leace":
        return leace_apply(H, kw["fit"])
    if method == "damp_adapted":
        return H  # head is edited instead; features pass through unchanged
    if method == "mahareset":
        mu = kw["mu"]
        inv = kw["inv"]
        tau = kw["tau"]
        mn = kw["mn"]
        beta = kw["beta"]
        s = maha_score(H, mu, inv)
        fire = (s > tau)[:, None]
        reset = (1 - beta) * H + beta * mn[None, :]
        return np.where(fire, reset, H)
    raise ValueError(method)


def metrics(H_clean, Y_clean, H_trig, W, b, target_label, method, **kw):
    # damp_adapted edits the head; others edit features and keep (W, b).
    W_eval, b_eval = W, b
    if method == "damp_adapted":
        W_eval = kw["W_edit"]
    pc = classify(apply_edit(H_clean, method, **kw), W_eval, b_eval)
    acc = (pc == Y_clean).mean()
    tm = Y_clean == target_label
    acc_t = (pc[tm] == Y_clean[tm]).mean() if tm.any() else 0.0
    pt = classify(apply_edit(H_trig, method, **kw), W_eval, b_eval)
    asr = (pt == target_label).mean()
    return {"acc_overall": float(acc), "acc_target": float(acc_t), "asr": float(asr)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--run_tag", default=None)
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--n_paired", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--svd_alpha", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results-e26")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_tag = args.run_tag
    if run_tag is None:
        run_tag = args.trigger if args.target_label == 0 else f"{args.trigger}_t{args.target_label}"
    ckpt = Path(args.t2_results) / f"{run_tag}__{args.seed}" / "ckpt.pt"
    if not ckpt.exists():
        print(f"[error] missing checkpoint: {ckpt}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_root) / f"{run_tag}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "e26_projection_baselines.json"
    out_csv = out_dir / "e26_projection_baselines.csv"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists() and out_csv.exists():
        log(f"[skip] {out_json}")
        return 0

    log(f"E26 projection baselines trigger={args.trigger} target={args.target_label} seed={args.seed}")
    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)

    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    splits_na = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"), augment="none")
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    # mu/cov on no-augment TRAIN (shape estimate), non-target mean for reset
    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    H_fit, Y_fit = feats_labels(model, fit_loader, device, args.n_fit)
    mu, inv = maha_fit(H_fit)
    M_n = H_fit[Y_fit != args.target_label].mean(0)

    # held-out test split: VAL (even) calibrates tau; TEST (odd) evaluates
    test_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    n_test = len(splits_na.test_clean)
    val_idx = set(range(0, n_test, 2))
    test_idx = set(range(1, n_test, 2))
    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, Y_test = feats_labels(model, test_loader, device, n_test, indices=test_idx)
    tau = float(np.quantile(maha_score(H_val, mu, inv), 1 - args.fpr))
    test_fpr = float((maha_score(H_test, mu, inv) > tau).mean())

    # triggered features on TEST half (disjoint from calibration)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)

    # paired clean/triggered (trigger-access) for svd / leace / damp direction estimation
    paired = triggers_mod.make_paired_dataset(splits.train_clean, trig_fn, n=args.n_paired)
    pl = data_mod.make_loader(paired, args.batch_size, False, 2)
    Hc, Ht = [], []
    with torch.no_grad():
        for xc, xt, _ in pl:
            Hc.append(model.features(xc.to(device)).cpu().numpy())
            Ht.append(model.features(xt.to(device)).cpu().numpy())
    Hc = np.concatenate(Hc)[:args.n_paired].astype(np.float64)
    Ht = np.concatenate(Ht)[:args.n_paired].astype(np.float64)

    # svd direction
    _, _, Vh = np.linalg.svd((Ht - Hc), full_matrices=False)
    u = Vh[0]
    # leace eraser
    leace = leace_fit(Hc, Ht)
    # damp-adapted head
    a_probe = probe_accuracy(Hc, Ht, seed=args.seed)
    W_edit, damp_diag = damp_fit_head(H_fit, Y_fit, Ht, W, a_probe)
    log(f"damp_adapted: probe_acc={damp_diag['probe_acc']:.3f} alpha={damp_diag['alpha']:.3f} "
        f"residual_norm={damp_diag['residual_norm']:.3f}")

    cfgs = {
        "none": ({}, False),
        "svd_proj": ({"u": u, "alpha": args.svd_alpha}, True),
        "leace": ({"fit": leace}, True),
        "damp_adapted": ({"W_edit": W_edit}, True),
        "mahareset": ({"mu": mu, "inv": inv, "tau": tau, "mn": M_n, "beta": args.beta}, False),
    }

    rows = []
    for name, (kw, trig_access) in cfgs.items():
        r = metrics(H_test, Y_test, H_trig, W, b, args.target_label, name, **kw)
        row = {
            "trigger": args.trigger,
            "target_label": args.target_label,
            "seed": args.seed,
            "method": name,
            "assumes_trigger_access": trig_access,
            "n_fit": args.n_fit,
            "fpr_target": args.fpr,
            "beta": args.beta,
            "tau": tau,
            "test_fpr": test_fpr,
            **r,
        }
        if name == "damp_adapted":
            row.update({"damp_alpha": damp_diag["alpha"], "damp_probe_acc": damp_diag["probe_acc"]})
        rows.append(row)
        log(f"  {name:14s}: asr={r['asr']:.3f} acc={r['acc_overall']:.3f} "
            f"acc@target={r['acc_target']:.3f} trig_access={trig_access}")

    payload = {
        "trigger": args.trigger,
        "target_label": args.target_label,
        "seed": args.seed,
        "run_tag": run_tag,
        "tau": tau,
        "test_fpr": test_fpr,
        "rows": rows,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
