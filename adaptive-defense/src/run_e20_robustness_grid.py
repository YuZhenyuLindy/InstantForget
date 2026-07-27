"""E20: Robustness grid for MAHARESET operating-point claims.

This stress-tests the clean-only defense. It reuses the same unbiased VAL/TEST
split as E19, but sweeps:
  - clean fit size n_fit
  - detector target FPR
  - reset strength beta

Reviewer question answered:
  "Is the result a single lucky threshold/beta setting, or is there a stable region?"

No triggered samples are used to fit or calibrate the detector. Triggered samples are
used only for final TEST-half ASR measurement.
"""
from __future__ import annotations

import argparse
import csv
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


def parse_float_list(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


@torch.no_grad()
def feats_labels(model, loader, device, max_n, indices=None):
    H = []; Y = []; gi = 0; n = 0; model.eval()
    for x, y in loader:
        x = x.to(device); yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and n < max_n:
                H.append(hi); Y.append(yi); n += 1
            gi += 1
        if n >= max_n and indices is None:
            break
    return np.array(H, dtype=np.float64), np.array(Y)


@torch.no_grad()
def feats_triggered(model, loader, device, target_label, max_n, indices=None):
    H = []; gi = 0; n = 0; model.eval()
    for x, y in loader:
        x = x.to(device); yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and yi != target_label and n < max_n:
                H.append(hi); n += 1
            gi += 1
    return np.array(H, dtype=np.float64)


def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def apply_mahareset(H, mu, inv, tau, mn, beta):
    score = maha_score(H, mu, inv)
    fire = (score > tau)[:, None]
    reset = (1 - beta) * H + beta * mn[None, :]
    return np.where(fire, reset, H), score


def eval_metrics(H_clean, Y_clean, H_trig, W, b, target_label, H_clean_edit, H_trig_edit):
    pc = classify(H_clean_edit, W, b)
    pt = classify(H_trig_edit, W, b)
    tm = Y_clean == target_label
    return {
        "acc_overall": float((pc == Y_clean).mean()),
        "acc_target": float((pc[tm] == Y_clean[tm]).mean()) if tm.any() else 0.0,
        "asr": float((pt == target_label).mean()),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--run_tag", default=None)
    p.add_argument("--n_fits", default="500,1000,2000,5000")
    p.add_argument("--fprs", default="0.01,0.02,0.05,0.10")
    p.add_argument("--betas", default="0.25,0.5,0.75,1.0")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results")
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
    out_json = out_dir / "e20_robustness_grid.json"
    out_csv = out_dir / "e20_robustness_grid.csv"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists() and out_csv.exists():
        log(f"[skip] {out_json}")
        return 0
    log(f"E20-robustness trigger={args.trigger} target={args.target_label} seed={args.seed} run_tag={run_tag}")

    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)

    splits_na = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"), augment="none")
    trig_fn = triggers_mod.build_trigger(args.trigger, {})
    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    test_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    n_test = len(splits_na.test_clean)
    val_idx = set(range(0, n_test, 2))
    test_idx = set(range(1, n_test, 2))

    n_fits = parse_int_list(args.n_fits)
    fprs = parse_float_list(args.fprs)
    betas = parse_float_list(args.betas)
    max_fit = max(n_fits)

    H_fit_all, Y_fit_all = feats_labels(model, fit_loader, device, max_fit)
    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, Y_test = feats_labels(model, test_loader, device, n_test, indices=test_idx)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)
    log(f"sizes fit={len(H_fit_all)} val={len(H_val)} test={len(H_test)} trig={len(H_trig)}")

    rows = []
    for n_fit in n_fits:
        H_fit = H_fit_all[:n_fit]
        Y_fit = Y_fit_all[:n_fit]
        mu, inv = maha_fit(H_fit)
        mn = H_fit[Y_fit != args.target_label].mean(0)
        score_val = maha_score(H_val, mu, inv)
        score_test = maha_score(H_test, mu, inv)
        score_trig = maha_score(H_trig, mu, inv)
        for fpr in fprs:
            tau = float(np.quantile(score_val, 1 - fpr))
            val_fpr = float((score_val > tau).mean())
            test_fpr = float((score_test > tau).mean())
            trig_tpr = float((score_trig > tau).mean())
            for beta in betas:
                Hc_edit, _ = apply_mahareset(H_test, mu, inv, tau, mn, beta)
                Ht_edit, _ = apply_mahareset(H_trig, mu, inv, tau, mn, beta)
                m = eval_metrics(H_test, Y_test, H_trig, W, b, args.target_label, Hc_edit, Ht_edit)
                row = {
                    "trigger": args.trigger,
                    "target_label": args.target_label,
                    "seed": args.seed,
                    "n_fit": n_fit,
                    "fpr_target": fpr,
                    "beta": beta,
                    "tau": tau,
                    "val_fpr": val_fpr,
                    "test_fpr": test_fpr,
                    "trig_tpr": trig_tpr,
                    **m,
                }
                rows.append(row)
                log(f"  n={n_fit:4d} fpr={fpr:.2f} beta={beta:.2f}: "
                    f"asr={m['asr']:.3f} acc={m['acc_overall']:.3f} "
                    f"accT={m['acc_target']:.3f} test_fpr={test_fpr:.3f} trig_tpr={trig_tpr:.3f}")

    best = min(rows, key=lambda r: r["asr"] + max(0.0, 0.90 - r["acc_overall"]) + max(0.0, 0.85 - r["acc_target"]))
    payload = {
        "trigger": args.trigger,
        "target_label": args.target_label,
        "seed": args.seed,
        "run_tag": run_tag,
        "n_fits": n_fits,
        "fprs": fprs,
        "betas": betas,
        "best_by_guarded_score": best,
        "rows": rows,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
