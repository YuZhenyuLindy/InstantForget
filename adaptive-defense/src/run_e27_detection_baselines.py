"""E27: inference-time backdoor DETECTION baselines vs our Mahalanobis gate.

Our defense's gating stage is an inference-time per-sample detector. Reviewers expect a
comparison against the standard inference-time detection family. This script scores three
detectors on the SAME held-out split as E19/E23 and reports detection metrics:
  - AUROC (clean TEST vs triggered TEST), threshold-free.
  - TPR @ matched FPR: threshold calibrated on clean VAL to `--fpr`, then TPR on triggered
    and the realized FPR on clean TEST (mirrors the trig_tpr / test_fpr we already report).

Detectors:
  - maha_gate : OUR clean-only Mahalanobis score on penultimate features (reference row).
  - scaleup   : SCALE-UP (Guo et al., ICLR 2023). Scaled-Prediction-Consistency: scale the
                [0,1] image by integer factors and measure how often the prediction is
                unchanged. Backdoored inputs are scale-robust -> high SPC. Black-box (logits
                only). Score = SPC (higher = more likely triggered).
  - strip     : STRIP (Gao et al., ACSAC 2019). Superimpose each input with clean images
                and measure mean prediction entropy; a strong trigger dominates the
                superposition -> low entropy. Score = -entropy (higher = more triggered).

Notes:
  - All three are inference-time and need NO triggered samples to build the detector
    (clean-only), matching our setting. Triggered samples are used ONLY for final TPR/AUROC.
  - Image-space methods operate in [0,1] then re-normalize, using the dataset mean/std, so
    they exactly match the model's expected input distribution.
  - Not implemented here (left to official repos to avoid unfaithful ports): IBD-PSC
    (ICML 2024) and TeCo (CVPR 2023). Add them similarly if reviewers request.

Reuses T2 src via the tsrc trick (same as E19/E23/E26).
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
import torch.nn.functional as F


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


# ---------------- normalization helpers (denorm -> edit in [0,1] -> renorm) -------------

def _mean_std(device):
    mean = torch.tensor(data_mod.CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(data_mod.CIFAR10_STD, device=device).view(1, 3, 1, 1)
    return mean, std


# ---------------- feature path (for maha gate) ----------------

@torch.no_grad()
def feats_labels(model, loader, device, max_n, indices=None):
    H, Y, gi, n = [], [], 0, 0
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
    H, gi, n = [], 0, 0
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


# ---------------- image-space detectors ----------------

@torch.no_grad()
def scaleup_score_batch(model, x_norm, mean, std, scales):
    x01 = (x_norm * std + mean).clamp(0, 1)
    base = model((x01 - mean) / std).argmax(1)
    agree = torch.zeros(x_norm.shape[0], device=x_norm.device)
    for s in scales:
        xs = (x01 * float(s)).clamp(0, 1)
        pred = model((xs - mean) / std).argmax(1)
        agree += (pred == base).float()
    return (agree / max(1, len(scales))).cpu().numpy()


@torch.no_grad()
def strip_score_batch(model, x_norm, mean, std, pool01):
    x01 = (x_norm * std + mean).clamp(0, 1)
    ent = torch.zeros(x_norm.shape[0], device=x_norm.device)
    for c in pool01:
        blended = (0.5 * x01 + 0.5 * c.unsqueeze(0)).clamp(0, 1)
        logits = model((blended - mean) / std)
        p = F.softmax(logits, dim=1).clamp_min(1e-12)
        ent += -(p * p.log()).sum(1)
    ent /= max(1, len(pool01))
    return (-ent).cpu().numpy()  # higher = lower entropy = more likely triggered


@torch.no_grad()
def score_loader_images(model, loader, device, score_fn):
    """Return per-sample scores + labels over an UNSHUFFLED loader (order = global index)."""
    scores, ys = [], []
    for x, y in loader:
        x = x.to(device)
        scores.append(score_fn(model, x))
        ys.append(np.asarray(y))
    return np.concatenate(scores), np.concatenate(ys)


# ---------------- metrics ----------------

def _rankdata_avg(s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(neg, pos):
    """AUROC with positive = triggered (higher score), negative = clean. Tie-aware."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    s = np.concatenate([neg, pos])
    ranks = _rankdata_avg(s)
    npos, nneg = len(pos), len(neg)
    sum_pos = ranks[nneg:].sum()
    return float((sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--run_tag", default=None)
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--scaleup_scales", default="2,3,4,5,6")
    p.add_argument("--strip_overlay", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"))
    p.add_argument("--output_root", default="results-e27")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _tpr_fpr(val_s, test_s, trig_s, fpr):
    tau = float(np.quantile(val_s, 1.0 - fpr))
    return tau, float((test_s > tau).mean()), float((trig_s > tau).mean())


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
    out_json = out_dir / "e27_detection_baselines.json"
    out_csv = out_dir / "e27_detection_baselines.csv"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists() and out_csv.exists():
        log(f"[skip] {out_json}")
        return 0

    log(f"E27 detection baselines trigger={args.trigger} target={args.target_label} seed={args.seed}")
    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    mean, std = _mean_std(device)

    splits_na = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"), augment="none")
    trig_fn = triggers_mod.build_trigger(args.trigger, {})
    test_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    n_test = len(splits_na.test_clean)
    val_mask = (np.arange(n_test) % 2 == 0)   # even -> VAL
    test_mask = (np.arange(n_test) % 2 == 1)  # odd  -> TEST
    val_idx = set(np.nonzero(val_mask)[0].tolist())
    test_idx = set(np.nonzero(test_mask)[0].tolist())

    # triggered loader (all samples triggered, original labels preserved)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)

    rows = []
    detail = {}

    # ---- maha_gate (feature space) ----
    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    H_fit, _ = feats_labels(model, fit_loader, device, args.n_fit)
    mu, inv = maha_fit(H_fit)
    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, _ = feats_labels(model, test_loader, device, n_test, indices=test_idx)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)
    m_val, m_test, m_trig = (maha_score(H_val, mu, inv),
                             maha_score(H_test, mu, inv),
                             maha_score(H_trig, mu, inv))
    method_scores = {"maha_gate": (m_val, m_test, m_trig)}

    # ---- image-space detectors ----
    scales = [int(s) for s in str(args.scaleup_scales).replace(" ", ",").split(",") if s != ""]
    # clean overlay pool for STRIP: first overlay images of no-augment train, in [0,1]
    pool01 = []
    with torch.no_grad():
        for x, _ in fit_loader:
            xb = x.to(device)
            x01 = (xb * std + mean).clamp(0, 1)
            for img in x01:
                pool01.append(img)
                if len(pool01) >= args.strip_overlay:
                    break
            if len(pool01) >= args.strip_overlay:
                break

    img_methods = {
        "scaleup": lambda mdl, x: scaleup_score_batch(mdl, x, mean, std, scales),
        "strip": lambda mdl, x: strip_score_batch(mdl, x, mean, std, pool01),
    }
    for name, fn in img_methods.items():
        s_clean, y_clean = score_loader_images(model, test_loader, device, fn)
        s_trig, y_trig = score_loader_images(model, trig_loader, device, fn)
        val_s = s_clean[val_mask]
        test_s = s_clean[test_mask]
        trig_keep = test_mask & (y_trig != args.target_label)
        trig_s = s_trig[trig_keep]
        method_scores[name] = (val_s, test_s, trig_s)

    for name, (val_s, test_s, trig_s) in method_scores.items():
        tau, test_fpr, trig_tpr = _tpr_fpr(val_s, test_s, trig_s, args.fpr)
        au = auroc(test_s, trig_s)
        row = {
            "trigger": args.trigger,
            "target_label": args.target_label,
            "seed": args.seed,
            "detector": name,
            "fpr_target": args.fpr,
            "tau": tau,
            "test_fpr": test_fpr,
            "trig_tpr": trig_tpr,
            "auroc": au,
            "clean_only": True,
        }
        rows.append(row)
        detail[name] = {"n_clean_test": int(len(test_s)), "n_trig": int(len(trig_s))}
        log(f"  {name:10s}: auroc={au:.3f} trig_tpr={trig_tpr:.3f} test_fpr={test_fpr:.3f}")

    payload = {
        "trigger": args.trigger,
        "target_label": args.target_label,
        "seed": args.seed,
        "run_tag": run_tag,
        "scaleup_scales": scales,
        "strip_overlay": args.strip_overlay,
        "detail": detail,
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
