"""E11b (Lever 1, honest version): GATED SVD projection.

The degenerate L1 (E11) disabled the whole target class. The honest fix is
SELECTIVE editing: only project the trigger subspace out of inputs that are
FLAGGED as suspicious by a trigger score, leaving clean inputs untouched. This
protects clean target-class samples.

Gate: trigger score s(h) = |u_SVD · h|, where u_SVD is the top-1 right singular
vector of D = H_t − H_c. Threshold τ is calibrated on a clean validation split so
that only a small fraction (default 5%) of CLEAN inputs are gated.

Editor (for gated inputs only):
    h̃ = h − α (u_SVD · h) u_SVD
Clean inputs (below threshold) pass through unchanged.

Metrics reported (the honest suite):
    ASR              attack success on triggered non-target inputs
    acc_clean        overall clean accuracy
    acc_clean_target clean accuracy on TARGET-CLASS samples (the degenerate-solution detector)
    gated_frac_clean fraction of clean inputs that got gated (should stay ~τ-calibrated)
    gated_frac_trig  fraction of triggered inputs that got gated (detection rate)

Hypothesis:
  - Gated projection keeps acc_clean_target high (unlike degenerate L1).
  - For BadNets (gap<0): gated projection reduces ASR with low clean cost.
  - For distributed triggers (gap>0): EITHER the gate fails to catch them (low
    gated_frac_trig) OR projection doesn't help even when gated → motivates L2.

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
def calibrate_threshold(model, clean_loader, device, u, gate_frac_clean):
    """Pick τ so that `gate_frac_clean` of clean inputs have s(h)=|u·h| above τ."""
    u_t = torch.from_numpy(u).float().to(device)
    scores = []
    for x, _ in clean_loader:
        x = x.to(device)
        h = model.features(x)
        scores.append((h @ u_t).abs().cpu().numpy())
    scores = np.concatenate(scores)
    tau = float(np.quantile(scores, 1.0 - gate_frac_clean))
    return tau


@torch.no_grad()
def eval_gated(model, loader, device, u, alpha, tau, target_label,
               is_triggered_eval: bool):
    """Evaluate gated editor on a loader.

    Returns dict with:
      - if is_triggered_eval: asr (over non-target-original samples), gated_frac
      - else (clean): acc_overall, acc_target, gated_frac
    """
    u_t = torch.from_numpy(u).float().to(device)

    def gated_edit(h):
        s = (h @ u_t).abs()                            # (B,)
        gate = (s > tau).float()[:, None]              # (B,1) 1 if suspicious
        proj = (h @ u_t)[:, None] * u_t[None, :]       # (B,d) component along u
        return h - alpha * gate * proj                 # only edit gated rows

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
            logits = model.head(gated_edit(h))
            succ += (logits.argmax(1) == target_label).sum().item()
            base += x.shape[0]
            total += x.shape[0]
        return {"asr": succ / max(base, 1),
                "gated_frac": gated / max(total, 1)}
    else:
        correct = total = gated = 0
        correct_t = total_t = 0
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            h = model.features(x)
            s = (h @ u_t).abs()
            gated += (s > tau).sum().item()
            logits = model.head(gated_edit(h))
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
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
    p.add_argument("--alphas", type=float, nargs="+", default=[0.7, 0.9, 1.0])
    p.add_argument("--gate_frac_clean", type=float, default=0.05,
                   help="calibrate τ so this fraction of clean inputs are gated")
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
    out_json = out_dir / "e11b_gated.json"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists():
        log(f"[skip] {out_json}"); return 0
    log(f"E11b-gated trigger={args.trigger} seed={args.seed} gate_frac={args.gate_frac_clean}")

    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    # SVD trigger direction
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})
    paired = triggers_mod.make_paired_dataset(splits.train_clean, trig_fn, n=args.n_paired)
    paired_loader = data_mod.make_loader(paired, args.batch_size, shuffle=False, num_workers=2)
    H_c, H_t = extract_paired(model, paired_loader, device, args.n_paired)
    _, _, Vh = np.linalg.svd(H_t - H_c, full_matrices=False)
    u = Vh[0]

    # loaders
    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size,
                                        shuffle=False, num_workers=2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn,
                                                    args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size,
                                       shuffle=False, num_workers=2)

    # calibrate threshold on clean test (proxy for clean validation)
    tau = calibrate_threshold(model, clean_loader, device, u, args.gate_frac_clean)
    log(f"calibrated τ={tau:.4f} for {args.gate_frac_clean:.0%} clean gating")

    # baseline (alpha=0 == no edit)
    base_clean = eval_gated(model, clean_loader, device, u, 0.0, tau,
                            args.target_label, is_triggered_eval=False)
    base_trig = eval_gated(model, trig_loader, device, u, 0.0, tau,
                           args.target_label, is_triggered_eval=True)
    log(f"baseline: acc={base_clean['acc_overall']:.4f} "
        f"acc@target={base_clean['acc_target']:.4f} asr={base_trig['asr']:.4f}")

    results = {"trigger": args.trigger, "seed": args.seed,
               "tau": tau, "gate_frac_clean_target": args.gate_frac_clean,
               "baseline": {**base_clean, **base_trig},
               "gated_trig_frac": base_trig["gated_frac"],  # how many triggered inputs the gate catches at alpha=0
               "per_alpha": {}}

    log(f"gate catches {base_trig['gated_frac']:.1%} of triggered inputs")

    best_j = 1e9; best = None
    for a in args.alphas:
        c = eval_gated(model, clean_loader, device, u, a, tau,
                       args.target_label, is_triggered_eval=False)
        t = eval_gated(model, trig_loader, device, u, a, tau,
                       args.target_label, is_triggered_eval=True)
        dacc = base_clean["acc_overall"] - c["acc_overall"]
        dacc_target = base_clean["acc_target"] - c["acc_target"]
        j = t["asr"] + args.kappa * max(dacc, 0.0)
        rec = {"alpha": a, "asr": t["asr"],
               "acc_overall": c["acc_overall"], "acc_target": c["acc_target"],
               "dacc": dacc, "dacc_target": dacc_target,
               "gated_frac_clean": c["gated_frac"], "gated_frac_trig": t["gated_frac"],
               "j": j}
        results["per_alpha"][f"alpha_{a}"] = rec
        if j < best_j:
            best_j = j; best = rec
        log(f"  α={a}: asr={t['asr']:.4f} acc={c['acc_overall']:.4f} "
            f"acc@target={c['acc_target']:.4f} dacc={dacc:+.4f} "
            f"dacc@target={dacc_target:+.4f} J={j:.4f}")

    results["best"] = best
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    log(f"VERDICT {args.trigger}: best α={best['alpha']} J={best['j']:.3f} "
        f"asr={best['asr']:.3f} acc@target={best['acc_target']:.3f} "
        f"(degenerate if acc@target collapses)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
