"""E15b: verify the E15 separability result is real, not an artifact.

E15 found a strong gate separates triggered from clean-target features at 99.9%.
Before believing it (it contradicts our impossibility hypothesis), rule out three traps:

TRAP 1 (class leakage): triggered inputs come from the 9 NON-target classes, clean-target
  from class 0. A gate might separate them by learning "original class identity" (9 classes
  vs 1) rather than "triggered vs not". CONTROL: compare triggered-nontarget vs
  clean-NONTARGET (both from the 9 non-target classes). If still separable, the gate is
  detecting the TRIGGER, not the class. If NOT separable, E15 was class leakage.

TRAP 2 (generalization / overfit): E15 trained and tested on the same trigger-application.
  Here we use a STRICT protocol: train the gate on one disjoint half of inputs, test on the
  other half, both with fresh trigger application. Report train-test gap.

TRAP 3 (deployment realism): the real question for a defense is whether the gate, trained
  on triggered vs clean-target, fires correctly on clean-target inputs it has NEVER seen
  AND on triggered inputs it has never seen. We report both false-positive rate on held-out
  clean-target and true-positive rate on held-out triggered.

Decisive output:
  - sep_trig_vs_target   : triggered vs clean-target balanced acc (E15 number, held-out)
  - sep_trig_vs_nontarget: triggered vs clean-NONTARGET balanced acc (TRAP 1 control)
  - If BOTH high → gate detects the trigger itself (real, defense viable)
  - If first high, second low → E15 was class leakage (impossibility may stand)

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
def collect(model, loader, device, want, target_label, max_n, triggered):
    """want: 'target' / 'nontarget'. triggered: bool (apply trigger already in loader).
    Returns features (n,d) of the requested group."""
    H = []; n = 0; model.eval()
    for x, y in loader:
        x = x.to(device); y = np.asarray(y)
        if want == "target":
            m = y == target_label
        else:
            m = y != target_label
        if m.sum() == 0:
            continue
        h = model.features(x[torch.from_numpy(m)]).cpu().numpy()
        for hi in h:
            if n < max_n:
                H.append(hi); n += 1
        if n >= max_n:
            break
    return np.array(H)


def _bal(pred, y):
    m0 = y == 0; m1 = y == 1
    a0 = (pred[m0] == 0).mean() if m0.any() else 0
    a1 = (pred[m1] == 1).mean() if m1.any() else 0
    return 0.5 * (a0 + a1), a1, a0   # bal, TPR(on class1), TNR(on class0)


def mlp_traintest(P1_tr, P0_tr, P1_te, P0_te, seed, hid=64, iters=400, lr=0.05):
    """Train MLP on (P1_tr vs P0_tr), eval on held-out (P1_te vs P0_te).
    class 1 = P1 (triggered), class 0 = P0 (clean). Returns (test_bal, train_bal, TPR, TNR)."""
    rng = np.random.default_rng(seed)
    n = min(len(P1_tr), len(P0_tr))
    Xtr = np.vstack([P0_tr[:n], P1_tr[:n]]); ytr = np.r_[np.zeros(n), np.ones(n)]
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    d = Xtr.shape[1]
    W1 = rng.standard_normal((d, hid)) * 0.1; b1 = np.zeros(hid)
    W2 = rng.standard_normal(hid) * 0.1; b2 = 0.0
    for _ in range(iters):
        Z1 = Xtr @ W1 + b1; A1 = np.maximum(Z1, 0)
        z = A1 @ W2 + b2; p = 1/(1+np.exp(-z))
        dz = (p - ytr)/len(ytr)
        gW2 = A1.T @ dz; gb2 = dz.sum()
        dA1 = np.outer(dz, W2)*(Z1>0)
        gW1 = Xtr.T @ dA1; gb1 = dA1.sum(0)
        W2 -= lr*gW2; b2 -= lr*gb2; W1 -= lr*gW1; b1 -= lr*gb1
    def predict(X):
        Xs = (X - mu)/sd
        A1 = np.maximum(Xs @ W1 + b1, 0)
        return (A1 @ W2 + b2) > 0
    # train bal
    ptr = predict(np.vstack([P0_tr[:n], P1_tr[:n]]))
    tr_bal,_,_ = _bal(ptr, ytr)
    # test bal
    m = min(len(P1_te), len(P0_te))
    Xte = np.vstack([P0_te[:m], P1_te[:m]]); yte = np.r_[np.zeros(m), np.ones(m)]
    pte = predict(Xte)
    te_bal, tpr, tnr = _bal(pte, yte)
    return te_bal, tr_bal, tpr, tnr


def halves(X, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)); k = len(X)//2
    return X[idx[:k]], X[idx[k:]]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--max_n", type=int, default=2000)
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
    out_json = out_dir/"e15b_verify.json"
    log = lambda m: utils_mod.log_line(out_dir/"log.txt", m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E15b-verify trigger={args.trigger} seed={args.seed}")

    model = models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn = triggers_mod.build_trigger(args.trigger, {})

    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size, False, 2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)

    H_tgt = collect(model, clean_loader, device, "target", args.target_label, args.max_n, False)
    H_nontgt = collect(model, clean_loader, device, "nontarget", args.target_label, args.max_n, False)
    H_trig = collect(model, trig_loader, device, "nontarget", args.target_label, args.max_n, True)
    log(f"sizes: tgt={len(H_tgt)} nontgt={len(H_nontgt)} trig={len(H_trig)}")

    # strict train/test halves
    trig_tr, trig_te = halves(H_trig, args.seed)
    tgt_tr, tgt_te = halves(H_tgt, args.seed)
    nontgt_tr, nontgt_te = halves(H_nontgt, args.seed)

    # MAIN: triggered vs clean-TARGET (held-out)
    m_bal, m_tr, m_tpr, m_tnr = mlp_traintest(trig_tr, tgt_tr, trig_te, tgt_te, args.seed)
    log(f"[trig vs clean-TARGET] test_bal={m_bal:.3f} train_bal={m_tr:.3f} "
        f"(gap={m_tr-m_bal:+.3f}) TPR_trig={m_tpr:.3f} TNR_target={m_tnr:.3f}")

    # TRAP1 control: triggered vs clean-NONTARGET (held-out)
    c_bal, c_tr, c_tpr, c_tnr = mlp_traintest(trig_tr, nontgt_tr, trig_te, nontgt_te, args.seed)
    log(f"[trig vs clean-NONtarget] test_bal={c_bal:.3f} train_bal={c_tr:.3f} "
        f"(gap={c_tr-c_bal:+.3f})")

    out = {"trigger": args.trigger, "seed": args.seed,
           "trig_vs_target": {"test_bal": m_bal, "train_bal": m_tr,
                              "tpr_trig": m_tpr, "tnr_target": m_tnr},
           "trig_vs_nontarget_control": {"test_bal": c_bal, "train_bal": c_tr}}
    with open(out_json, "w") as f: json.dump(out, f, indent=2)
    # verdict
    real = m_bal > 0.8 and c_bal > 0.8       # gate detects trigger in BOTH comparisons
    leakage = m_bal > 0.8 and c_bal < 0.65   # only separable when class differs → leakage
    verdict = "REAL(trigger detectable, defense viable)" if real else \
              ("CLASS-LEAKAGE(E15 artifact, impossibility may stand)" if leakage else "AMBIGUOUS")
    log(f"VERDICT {args.trigger}: trig_vs_target={m_bal:.3f} trig_vs_nontarget={c_bal:.3f} → {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
