"""E23: component ablation for the clean-only InstantForget reset.

This experiment reuses existing T2 poisoned checkpoints and evaluates variants of the
clean-only inference-time defense:
  - none: no edit
  - detector_only: reports gate FPR/TPR without changing features
  - reset_all_non_target_mean: reset every feature to the non-target mean
  - gate_zero: flagged features are replaced by the zero vector
  - gate_clean_mean: flagged features are replaced by the global clean mean
  - gate_target_mean: flagged features are replaced by the target-class clean mean
  - gate_non_target_mean: flagged features are replaced by the non-target clean mean

The main method is gate_non_target_mean with beta=1.0. No triggered samples are used
to fit the detector or calibrate the threshold; triggered samples are used only for
final held-out ASR/TPR measurement.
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


def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def gated_reset(H, score, tau, proto, beta):
    fire = score > tau
    out = H.copy()
    out[fire] = (1.0 - beta) * out[fire] + beta * proto[None, :]
    return out, fire


def all_reset(H, proto, beta):
    return (1.0 - beta) * H + beta * proto[None, :]


def eval_predictions(H_clean_edit, Y_clean, H_trig_edit, W, b, target_label):
    pc = classify(H_clean_edit, W, b)
    pt = classify(H_trig_edit, W, b)
    tm = Y_clean == target_label
    return {
        "acc": float((pc == Y_clean).mean()),
        "acc_target": float((pc[tm] == Y_clean[tm]).mean()) if tm.any() else 0.0,
        "asr": float((pt == target_label).mean()),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--run_tag", default=None)
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results-e23")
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
    out_json = out_dir / "e23_component_ablation.json"
    out_csv = out_dir / "e23_component_ablation.csv"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists() and out_csv.exists():
        log(f"[skip] {out_json}")
        return 0

    log(f"E23 component ablation trigger={args.trigger} target={args.target_label} seed={args.seed}")
    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)

    splits_na = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"), augment="none")
    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    test_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    n_test = len(splits_na.test_clean)
    val_idx = set(range(0, n_test, 2))
    test_idx = set(range(1, n_test, 2))

    H_fit, Y_fit = feats_labels(model, fit_loader, device, args.n_fit)
    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, Y_test = feats_labels(model, test_loader, device, n_test, indices=test_idx)

    trig_fn = triggers_mod.build_trigger(args.trigger, {})
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)

    mu, inv = maha_fit(H_fit)
    score_val = maha_score(H_val, mu, inv)
    score_test = maha_score(H_test, mu, inv)
    score_trig = maha_score(H_trig, mu, inv)
    tau = float(np.quantile(score_val, 1.0 - args.fpr))
    clean_fire = score_test > tau
    trig_fire = score_trig > tau

    clean_mean = H_fit.mean(0)
    target_pool = H_fit[Y_fit == args.target_label]
    non_target_pool = H_fit[Y_fit != args.target_label]
    target_mean = target_pool.mean(0) if len(target_pool) else clean_mean
    non_target_mean = non_target_pool.mean(0)
    zero = np.zeros_like(clean_mean)

    variants = []
    variants.append(("none", H_test, H_trig, clean_fire, trig_fire))
    variants.append(("detector_only", H_test, H_trig, clean_fire, trig_fire))
    variants.append((
        "reset_all_non_target_mean",
        all_reset(H_test, non_target_mean, args.beta),
        all_reset(H_trig, non_target_mean, args.beta),
        np.ones(len(H_test), dtype=bool),
        np.ones(len(H_trig), dtype=bool),
    ))
    for name, proto in [
        ("gate_zero", zero),
        ("gate_clean_mean", clean_mean),
        ("gate_target_mean", target_mean),
        ("gate_non_target_mean", non_target_mean),
    ]:
        Hc_edit, cf = gated_reset(H_test, score_test, tau, proto, args.beta)
        Ht_edit, tf = gated_reset(H_trig, score_trig, tau, proto, args.beta)
        variants.append((name, Hc_edit, Ht_edit, cf, tf))

    rows = []
    for name, Hc_edit, Ht_edit, cf, tf in variants:
        m = eval_predictions(Hc_edit, Y_test, Ht_edit, W, b, args.target_label)
        row = {
            "trigger": args.trigger,
            "target_label": args.target_label,
            "seed": args.seed,
            "variant": name,
            "n_fit": args.n_fit,
            "fpr_target": args.fpr,
            "beta": args.beta,
            "tau": tau,
            "test_fpr": float(cf.mean()),
            "trig_tpr": float(tf.mean()),
            **m,
        }
        rows.append(row)
        log(f"  {name:25s}: asr={m['asr']:.3f} acc={m['acc']:.3f} "
            f"accT={m['acc_target']:.3f} test_fpr={row['test_fpr']:.3f} trig_tpr={row['trig_tpr']:.3f}")

    payload = {
        "trigger": args.trigger,
        "target_label": args.target_label,
        "seed": args.seed,
        "run_tag": run_tag,
        "tau": tau,
        "rows": rows,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
