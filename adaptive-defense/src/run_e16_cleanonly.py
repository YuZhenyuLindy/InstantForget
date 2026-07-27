"""E16: Can a CLEAN-ONLY anomaly detector flag triggered inputs?

This is the decider. The defender has ONLY clean data + a suspect model — no triggered
samples, no trigger knowledge. We fit the strongest clean-only detectors we can on clean
features and measure whether triggered inputs are flagged as anomalies.

Each detector is calibrated on a held-out CLEAN split so its false-positive rate on clean
is 5%. Then we report its TRUE-POSITIVE rate on triggered inputs (detection rate). A good
clean-only defense needs HIGH tpr_triggered at 5% fpr_clean.

Detectors (all clean-only, fit on clean features, increasing power):
  - maha_global   : Mahalanobis distance to global clean mean/cov
  - maha_target   : Mahalanobis distance to the TARGET-class clean mean/cov
                    (triggered inputs end up predicted-target, so compare against the
                     cluster they're masquerading as)
  - knn_density   : distance to k-th nearest clean neighbor (kNN density / LOF-style)
  - ocsvm_rbf     : one-class SVM (RBF) on clean features (subsampled)
  - recon_pca     : PCA reconstruction error using top-r clean principal components

Decisive: per detector, tpr_triggered @ fpr_clean=0.05.
  - If ALL detectors have tpr_triggered ≈ 0.05 (= chance) → clean-only detection FAILS
    → impossibility (clean-only) holds.
  - If SOME detector has tpr_triggered ≫ 0.05 → method paper (clean-only gate works).

Compares against the SUPERVISED oracle (E15b, ~1.0) to bound the gap between
"detectable with triggers" and "detectable clean-only".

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
def collect(model, loader, device, want, target_label, max_n, batch_size):
    H = []; n = 0; model.eval()
    for x, y in loader:
        x = x.to(device); y = np.asarray(y)
        if want == "all":
            m = np.ones(len(y), bool)
        elif want == "target":
            m = y == target_label
        else:  # nontarget
            m = y != target_label
        if m.sum() == 0:
            continue
        h = model.features(x[torch.from_numpy(m)]).cpu().numpy()
        for hi in h:
            if n < max_n:
                H.append(hi); n += 1
        if n >= max_n:
            break
    return np.array(H, dtype=np.float64)


# ---- clean-only detectors: each returns a SCORE (higher = more anomalous) ----

def maha_fit(H):
    mu = H.mean(0); cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    inv = np.linalg.inv(cov)
    return mu, inv

def maha_score(X, mu, inv):
    d = X - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)

def knn_score(X, ref, k=5, max_ref=2000):
    if len(ref) > max_ref:
        ref = ref[:max_ref]
    out = []
    for i in range(0, len(X), 256):
        chunk = X[i:i+256]
        d2 = ((chunk[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
        d2.sort(axis=1)
        out.append(d2[:, k])      # distance to k-th neighbor
    return np.concatenate(out)

def pca_recon_fit(H, r):
    mu = H.mean(0)
    _, _, Vt = np.linalg.svd(H - mu, full_matrices=False)
    return mu, Vt[:r]

def pca_recon_score(X, mu, Vr):
    z = (X - mu) @ Vr.T
    recon = z @ Vr + mu
    return ((X - recon) ** 2).sum(1)

def ocsvm_score(X, ref, gamma=None, max_ref=1500):
    """Lightweight RBF one-class-ish score: negative mean RBF similarity to clean ref.
    Higher = more anomalous (far from clean manifold). Avoids sklearn dependency."""
    if len(ref) > max_ref:
        ref = ref[:max_ref]
    if gamma is None:
        # median heuristic on ref
        sub = ref[:500]
        d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
        gamma = 1.0 / (np.median(d2[d2 > 0]) + 1e-8)
    out = []
    for i in range(0, len(X), 256):
        chunk = X[i:i+256]
        d2 = ((chunk[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
        sim = np.exp(-gamma * d2).mean(1)   # mean RBF similarity to clean
        out.append(-sim)                     # negate: higher = more anomalous
    return np.concatenate(out)


def tpr_at_fpr(score_clean_cal, score_clean_test, score_trig, fpr=0.05):
    """Calibrate threshold on clean_cal for `fpr`, report fpr on clean_test and tpr on trig."""
    tau = np.quantile(score_clean_cal, 1 - fpr)
    fpr_test = (score_clean_test > tau).mean()
    tpr = (score_trig > tau).mean()
    return float(tpr), float(fpr_test), float(tau)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--max_n", type=int, default=3000)
    p.add_argument("--pca_r", type=int, default=20)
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
    out_json = out_dir/"e16_cleanonly.json"
    log = lambda m: utils_mod.log_line(out_dir/"log.txt", m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E16-cleanonly trigger={args.trigger} seed={args.seed} fpr={args.fpr}")

    model = models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    # clean features: use TRAIN split to FIT, TEST split to evaluate (no leakage)
    train_clean_loader = data_mod.make_loader(splits.train_clean, args.batch_size, False, 2)
    test_clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size, False, 2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)

    # FIT detectors on clean TRAIN (all classes + target-only)
    H_fit_all = collect(model, train_clean_loader, device, "all", args.target_label, args.max_n, args.batch_size)
    H_fit_tgt = collect(model, train_clean_loader, device, "target", args.target_label, args.max_n, args.batch_size)
    # CALIBRATION + TEST clean from TEST split (split in half)
    H_clean_eval = collect(model, test_clean_loader, device, "all", args.target_label, args.max_n, args.batch_size)
    half = len(H_clean_eval)//2
    H_cal, H_clean_test = H_clean_eval[:half], H_clean_eval[half:]
    # triggered (non-target origin) from TEST split
    H_trig = collect(model, trig_loader, device, "nontarget", args.target_label, args.max_n, args.batch_size)
    log(f"sizes: fit_all={len(H_fit_all)} fit_tgt={len(H_fit_tgt)} cal={len(H_cal)} "
        f"clean_test={len(H_clean_test)} trig={len(H_trig)}")

    detectors = {}

    # maha global
    mu, inv = maha_fit(H_fit_all)
    detectors["maha_global"] = (maha_score(H_cal, mu, inv),
                                maha_score(H_clean_test, mu, inv),
                                maha_score(H_trig, mu, inv))
    # maha target-class (the cluster triggered masquerades as)
    mt, it = maha_fit(H_fit_tgt)
    detectors["maha_target"] = (maha_score(H_cal, mt, it),
                                maha_score(H_clean_test, mt, it),
                                maha_score(H_trig, mt, it))
    # knn density (ref = clean fit all)
    detectors["knn_density"] = (knn_score(H_cal, H_fit_all),
                                knn_score(H_clean_test, H_fit_all),
                                knn_score(H_trig, H_fit_all))
    # pca reconstruction
    pm, Vr = pca_recon_fit(H_fit_all, args.pca_r)
    detectors["pca_recon"] = (pca_recon_score(H_cal, pm, Vr),
                              pca_recon_score(H_clean_test, pm, Vr),
                              pca_recon_score(H_trig, pm, Vr))
    # one-class RBF
    detectors["ocsvm_rbf"] = (ocsvm_score(H_cal, H_fit_all),
                              ocsvm_score(H_clean_test, H_fit_all),
                              ocsvm_score(H_trig, H_fit_all))

    results = {"trigger": args.trigger, "seed": args.seed, "fpr_target": args.fpr,
               "detectors": {}}
    best_tpr = 0.0; best_name = None
    for name, (sc_cal, sc_ct, sc_tr) in detectors.items():
        tpr, fpr_test, tau = tpr_at_fpr(sc_cal, sc_ct, sc_tr, args.fpr)
        results["detectors"][name] = {"tpr_triggered": tpr, "fpr_clean_test": fpr_test}
        if tpr > best_tpr: best_tpr = tpr; best_name = name
        log(f"  {name:14s}: tpr_triggered={tpr:.3f} @ fpr_clean={fpr_test:.3f}")

    results["best_detector"] = best_name
    results["best_tpr_triggered"] = best_tpr
    with open(out_json, "w") as f: json.dump(results, f, indent=2)
    verdict = "METHOD-VIABLE(clean-only detects)" if best_tpr > 0.5 else \
              ("IMPOSSIBILITY(clean-only fails)" if best_tpr < 0.2 else "WEAK/AMBIGUOUS")
    log(f"VERDICT {args.trigger}: best clean-only detector={best_name} "
        f"tpr_triggered={best_tpr:.3f} → {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
