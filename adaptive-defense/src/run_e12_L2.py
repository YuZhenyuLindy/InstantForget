"""E12 (Lever 2): GATED DIRECTIONAL RESET.

E11b showed gated projection can't defend gap>0 triggers even when the gate
catches them (SIG: 96% caught, ASR still 0.94). The problem is the correction:
passive projection reduces logit_target by δ_t < margin. Lever 2 instead ACTIVELY
redirects flagged features toward a neutral target M_n, changing the whole logit
landscape rather than passively eroding one direction.

Gate: same as E11b, s(h) = |u_SVD · h| > τ, τ calibrated to gate 5% of clean.

Editor (gated inputs only):
    h̃ = h + β (M_n − h) = (1−β) h + β M_n
Clean (ungated) inputs unchanged.

M_n options (--mn_mode):
    global_mean   : mean of all clean features (simplest)
    nontarget_mean: mean of clean features whose label != target (avoids pulling toward target)

We sweep β ∈ {0.3, 0.5, 0.7, 0.9} and report the honest metric suite incl. acc@target.

Hypothesis (§6.2 L2): directional reset closes ASR for gap>0 triggers where
projection failed, while keeping acc@target high (because only gated inputs are reset,
and clean inputs rarely trip the gate).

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
def extract_paired(model, loader, device, max_n):
    Hc, Ht = [], []
    seen = 0
    model.eval()
    for batch in loader:
        xc, xt, _ = batch
        xc = xc.to(device); xt = xt.to(device)
        Hc.append(model.features(xc).cpu().numpy())
        Ht.append(model.features(xt).cpu().numpy())
        seen += xc.shape[0]
        if seen >= max_n:
            break
    return (np.concatenate(Hc, 0)[:max_n].astype(np.float64),
            np.concatenate(Ht, 0)[:max_n].astype(np.float64))


@torch.no_grad()
def extract_clean_features_labels(model, loader, device, max_n):
    H, Y = [], []
    seen = 0
    model.eval()
    for x, y in loader:
        x = x.to(device)
        H.append(model.features(x).cpu().numpy())
        Y.append(np.asarray(y))
        seen += x.shape[0]
        if seen >= max_n:
            break
    return (np.concatenate(H, 0)[:max_n].astype(np.float64),
            np.concatenate(Y, 0)[:max_n])


@torch.no_grad()
def calibrate_threshold(model, clean_loader, device, u, gate_frac_clean):
    u_t = torch.from_numpy(u).float().to(device)
    scores = []
    for x, _ in clean_loader:
        x = x.to(device)
        scores.append((model.features(x) @ u_t).abs().cpu().numpy())
    scores = np.concatenate(scores)
    return float(np.quantile(scores, 1.0 - gate_frac_clean))


@torch.no_grad()
def eval_reset(model, loader, device, u, M_n, beta, tau, target_label,
               is_triggered_eval: bool):
    """Gated directional reset: gated inputs h -> (1-beta)h + beta*M_n."""
    u_t = torch.from_numpy(u).float().to(device)
    mn = torch.from_numpy(M_n).float().to(device)

    def gated_reset(h):
        s = (h @ u_t).abs()
        gate = (s > tau).float()[:, None]
        reset = (1 - beta) * h + beta * mn[None, :]
        return torch.where(gate.bool(), reset, h)

    if is_triggered_eval:
        succ = base = gated = total = 0
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            keep = y != target_label
            if keep.sum() == 0:
                continue
            x = x[keep]
            h = model.features(x)
            s = (h @ u_t).abs()
            gated += (s > tau).sum().item()
            logits = model.head(gated_reset(h))
            succ += (logits.argmax(1) == target_label).sum().item()
            base += x.shape[0]; total += x.shape[0]
        return {"asr": succ / max(base, 1), "gated_frac": gated / max(total, 1)}
    else:
        correct = total = gated = 0
        correct_t = total_t = 0
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            h = model.features(x)
            s = (h @ u_t).abs()
            gated += (s > tau).sum().item()
            pred = model.head(gated_reset(h)).argmax(1)
            correct += (pred == y).sum().item(); total += y.numel()
            tmask = y == target_label
            correct_t += ((pred == y) & tmask).sum().item()
            total_t += tmask.sum().item()
        return {"acc_overall": correct / max(total, 1),
                "acc_target": correct_t / max(total_t, 1),
                "gated_frac": gated / max(total, 1)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True,
                   choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_paired", type=int, default=2000)
    p.add_argument("--n_clean_mn", type=int, default=5000)
    p.add_argument("--betas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9, 1.0])
    p.add_argument("--mn_mode", choices=["global_mean", "nontarget_mean"],
                   default="nontarget_mean")
    p.add_argument("--gate_frac_clean", type=float, default=0.05)
    p.add_argument("--kappa", type=float, default=1.0)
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

    ckpt = Path(args.t2_results) / f"{args.trigger}__{args.seed}" / "ckpt.pt"
    if not ckpt.exists():
        print(f"[error] {ckpt} missing", file=sys.stderr); return 1

    out_dir = Path(args.output_root) / f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"e12_L2_{args.mn_mode}.json"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists():
        log(f"[skip] {out_json}"); return 0
    log(f"E12-L2 trigger={args.trigger} seed={args.seed} mn={args.mn_mode}")

    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    # SVD direction for the gate
    paired = triggers_mod.make_paired_dataset(splits.train_clean, trig_fn, n=args.n_paired)
    paired_loader = data_mod.make_loader(paired, args.batch_size, shuffle=False, num_workers=2)
    H_c, H_t = extract_paired(model, paired_loader, device, args.n_paired)
    _, _, Vh = np.linalg.svd(H_t - H_c, full_matrices=False)
    u = Vh[0]

    # M_n from clean train features
    clean_train_loader = data_mod.make_loader(splits.train_clean, args.batch_size,
                                              shuffle=False, num_workers=2)
    Hcl, Ycl = extract_clean_features_labels(model, clean_train_loader, device, args.n_clean_mn)
    if args.mn_mode == "global_mean":
        M_n = Hcl.mean(axis=0)
    else:  # nontarget_mean
        mask = Ycl != args.target_label
        M_n = Hcl[mask].mean(axis=0)
    log(f"M_n ({args.mn_mode}) computed, ||M_n||={np.linalg.norm(M_n):.3f}")

    # loaders
    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size,
                                        shuffle=False, num_workers=2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn,
                                                    args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size,
                                       shuffle=False, num_workers=2)

    tau = calibrate_threshold(model, clean_loader, device, u, args.gate_frac_clean)
    log(f"τ={tau:.4f}")

    base_c = eval_reset(model, clean_loader, device, u, M_n, 0.0, tau,
                        args.target_label, is_triggered_eval=False)
    base_t = eval_reset(model, trig_loader, device, u, M_n, 0.0, tau,
                        args.target_label, is_triggered_eval=True)
    log(f"baseline: acc={base_c['acc_overall']:.4f} acc@target={base_c['acc_target']:.4f} "
        f"asr={base_t['asr']:.4f} gate_catch_trig={base_t['gated_frac']:.3f}")

    results = {"trigger": args.trigger, "seed": args.seed, "mn_mode": args.mn_mode,
               "tau": tau, "gate_catch_trig": base_t["gated_frac"],
               "baseline": {**base_c, **base_t}, "per_beta": {}}

    best_j = 1e9; best = None
    for b in args.betas:
        c = eval_reset(model, clean_loader, device, u, M_n, b, tau,
                       args.target_label, is_triggered_eval=False)
        t = eval_reset(model, trig_loader, device, u, M_n, b, tau,
                       args.target_label, is_triggered_eval=True)
        dacc = base_c["acc_overall"] - c["acc_overall"]
        dacc_t = base_c["acc_target"] - c["acc_target"]
        j = t["asr"] + args.kappa * max(dacc, 0.0)
        rec = {"beta": b, "asr": t["asr"], "acc_overall": c["acc_overall"],
               "acc_target": c["acc_target"], "dacc": dacc, "dacc_target": dacc_t,
               "gated_frac_clean": c["gated_frac"], "gated_frac_trig": t["gated_frac"],
               "j": j}
        results["per_beta"][f"beta_{b}"] = rec
        if j < best_j:
            best_j = j; best = rec
        log(f"  β={b}: asr={t['asr']:.4f} acc={c['acc_overall']:.4f} "
            f"acc@target={c['acc_target']:.4f} dacc={dacc:+.4f} "
            f"dacc@target={dacc_t:+.4f} J={j:.4f}")

    results["best"] = best
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    log(f"VERDICT {args.trigger}: best β={best['beta']} J={best['j']:.3f} "
        f"asr={best['asr']:.3f} acc@target={best['acc_target']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
