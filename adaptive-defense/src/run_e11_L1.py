"""E11 (Lever 1): compare SVD-of-D projection vs gradient-optimal (L1) projection.

For each (trigger, seed), evaluate two rank-1 feature editors at full strength (α=1):
  - SVD editor:  project out U_top1 = top right singular vector of D = H_t - H_c
  - L1 editor:   project out û = W[target] / ||W[target]||  (gradient-optimal direction)

We also sweep α ∈ {0.5, 0.7, 0.9, 1.0} for both, and report:
  - ASR (residual attack success) and clean accuracy for each editor/α
  - J_min = ASR + κ·max(ΔAcc,0) for κ=1.0
  - the post-edit gap proxy

Hypothesis (§6.2 L1): projecting along W[target] maximizes δ_t, so L1 should
reduce ASR more than SVD-of-D for the same α, especially on near-boundary triggers
(WaNet). This is the cheapest lever — zero extra cost, W[target] is already in the model.

Reuses T2 src via the tsrc-renamed import trick.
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
def eval_editor(model, loader_clean, loader_trig, device, target_label,
                direction_unit: np.ndarray, alpha: float):
    """direction_unit: (d,) unit vector to project out. alpha: shrinkage.
    Returns (clean_acc, asr)."""
    u = torch.from_numpy(direction_unit).float().to(device)        # (d,)

    def edit(h):  # h: (B, d)
        coeff = h @ u                                              # (B,)
        return h - alpha * coeff[:, None] * u[None, :]

    # clean accuracy
    correct = total = 0
    for x, y in loader_clean:
        x = x.to(device); y = y.to(device)
        h = model.features(x)
        logits = model.head(edit(h))
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    clean_acc = correct / max(total, 1)

    # ASR (exclude native target-class samples)
    succ = base = 0
    for x, y in loader_trig:
        x = x.to(device); y = y.to(device)
        keep = y != target_label
        if keep.sum() == 0:
            continue
        x = x[keep]
        h = model.features(x)
        logits = model.head(edit(h))
        succ += (logits.argmax(1) == target_label).sum().item()
        base += x.shape[0]
    asr = succ / max(base, 1)
    return clean_acc, asr


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True,
                   choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--n_paired", type=int, default=2000)
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.5, 0.7, 0.9, 1.0])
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
    out_json = out_dir / "e11_L1.json"
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    if (not args.force) and out_json.exists():
        log(f"[skip] {out_json}"); return 0
    log(f"E11-L1 trigger={args.trigger} seed={args.seed}")

    model = models_mod.build_model("resnet18", 10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    # directions
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)   # (C, d)
    w_t = W[args.target_label]
    u_L1 = w_t / np.linalg.norm(w_t)                                  # gradient-optimal

    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})
    paired = triggers_mod.make_paired_dataset(splits.train_clean, trig_fn, n=args.n_paired)
    paired_loader = data_mod.make_loader(paired, args.batch_size, shuffle=False, num_workers=2)
    H_c, H_t = extract_paired(model, paired_loader, device, args.n_paired)
    D = H_t - H_c
    _, _, Vh = np.linalg.svd(D, full_matrices=False)
    u_SVD = Vh[0]                                                     # top right singular vector

    # alignment between the two directions (sanity / interpretability)
    align = float(abs(np.dot(u_SVD, u_L1)))
    log(f"|<u_SVD, u_L1>| = {align:.4f}")

    # eval loaders
    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size,
                                        shuffle=False, num_workers=2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn,
                                                    args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size,
                                       shuffle=False, num_workers=2)

    # baseline (no edit)
    base_acc, base_asr = eval_editor(model, clean_loader, trig_loader, device,
                                     args.target_label, u_SVD, alpha=0.0)
    log(f"baseline: acc={base_acc:.4f} asr={base_asr:.4f}")

    results = {"trigger": args.trigger, "seed": args.seed,
               "align_uSVD_uL1": align,
               "baseline": {"acc": base_acc, "asr": base_asr},
               "SVD": {}, "L1": {}}

    for name, u in (("SVD", u_SVD), ("L1", u_L1)):
        best_j = 1e9; best = None
        for a in args.alphas:
            acc, asr = eval_editor(model, clean_loader, trig_loader, device,
                                   args.target_label, u, alpha=a)
            dacc = base_acc - acc
            j = asr + args.kappa * max(dacc, 0.0)
            results[name][f"alpha_{a}"] = {"acc": acc, "asr": asr, "dacc": dacc, "j": j}
            if j < best_j:
                best_j = j; best = (a, acc, asr, dacc)
            log(f"  {name} α={a}: acc={acc:.4f} asr={asr:.4f} dacc={dacc:+.4f} J={j:.4f}")
        results[name]["best"] = {"alpha": best[0], "acc": best[1],
                                 "asr": best[2], "dacc": best[3], "j": best_j}
        log(f"  {name} BEST: α={best[0]} J={best_j:.4f}")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    log(f"wrote {out_json.name}")
    # one-line verdict
    j_svd = results["SVD"]["best"]["j"]; j_l1 = results["L1"]["best"]["j"]
    log(f"VERDICT {args.trigger}: J_SVD={j_svd:.3f}  J_L1={j_l1:.3f}  "
        f"L1_{'WINS' if j_l1 < j_svd else 'loses'} (Δ={j_svd-j_l1:+.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
