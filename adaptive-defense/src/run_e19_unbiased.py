"""E19: Unbiased end-to-end evaluation with a proper 3-way clean split.

E17 had optimistic bias: tau was calibrated AND clean accuracy evaluated on the same test
split. Here we split the held-out clean (CIFAR test, 10k, the only data the model never
trained on) into:
  - VAL  (first half of test): calibrate tau to 5% FPR
  - TEST (second half of test): evaluate clean accuracy / acc@target
The mu/cov of the Mahalanobis detector are still fit on the (large) no-augment TRAIN set —
that only needs to estimate the clean feature distribution shape, and using train for the
SHAPE while calibrating the THRESHOLD on held-out VAL is exactly the realistic defender
protocol (lots of clean data to fit, a held-out validation slice to set the operating point).

Triggered evaluation: apply the trigger to the TEST-half images (non-target origin), so
ASR is measured on the same held-out slice as clean accuracy — no overlap with calibration.

Methods: none / svd_proj / mahareset (same as E17). This produces the SUBMISSION main table.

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
def feats_labels(model, loader, device, max_n, indices=None):
    """Extract features + labels. If indices given, only keep samples whose GLOBAL index
    (running counter) is in indices — used to split test into VAL / TEST halves."""
    H=[]; Y=[]; gi=0; n=0; model.eval()
    for x, y in loader:
        x=x.to(device); yb=np.asarray(y)
        h=model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and n<max_n:
                H.append(hi); Y.append(yi); n+=1
            gi+=1
        if n>=max_n and indices is None: break
    return np.array(H, dtype=np.float64), np.array(Y)


@torch.no_grad()
def feats_triggered(model, loader, device, target_label, max_n, indices=None):
    """Triggered features of NON-target-origin samples, restricted to `indices` (test half)."""
    H=[]; gi=0; n=0; model.eval()
    for x, y in loader:
        x=x.to(device); yb=np.asarray(y)
        for j in range(len(yb)):
            keep = (indices is None) or (gi in indices)
            if keep and yb[j]!=target_label and n<max_n:
                h=model.features(x[j:j+1]).cpu().numpy()[0]
                H.append(h); n+=1
            gi+=1
    return np.array(H, dtype=np.float64)


def maha_fit(H):
    mu=H.mean(0); cov=np.cov(H.T)+1e-3*np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)

def maha_score(H, mu, inv):
    d=H-mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def apply_edit(H, method, **kw):
    if method=="none": return H
    if method=="svd_proj":
        u=kw["u"]; a=kw["alpha"]
        return H - a*(H@u)[:,None]*u[None,:]
    if method=="mahareset":
        mu=kw["mu"]; inv=kw["inv"]; tau=kw["tau"]; mn=kw["mn"]; beta=kw["beta"]
        s=maha_score(H, mu, inv)
        fire=(s>tau)[:,None]
        reset=(1-beta)*H + beta*mn[None,:]
        return np.where(fire, reset, H)
    raise ValueError(method)


def metrics(H_clean, Y_clean, H_trig, W, b, target_label, method, **kw):
    pc=classify(apply_edit(H_clean, method, **kw), W, b)
    acc=(pc==Y_clean).mean()
    tm=Y_clean==target_label
    acc_t=(pc[tm]==Y_clean[tm]).mean() if tm.any() else 0.0
    pt=classify(apply_edit(H_trig, method, **kw), W, b)
    asr=(pt==target_label).mean()
    return {"acc_overall":float(acc), "acc_target":float(acc_t), "asr":float(asr)}


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--run_tag", default=None,
                   help="Checkpoint tag under t2_results. Defaults to trigger, or trigger_t<label> when target_label != 0.")
    p.add_argument("--n_fit", type=int, default=5000)
    p.add_argument("--n_paired", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--svd_alpha", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT/"results"))
    p.add_argument("--output_root", default="results")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args=parse_args()
    utils_mod.seed_everything(args.seed)
    device=torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_tag = args.run_tag
    if run_tag is None:
        run_tag = args.trigger if args.target_label == 0 else f"{args.trigger}_t{args.target_label}"
    ckpt=Path(args.t2_results)/f"{run_tag}__{args.seed}"/"ckpt.pt"
    if not ckpt.exists(): print(f"[error] {ckpt}",file=sys.stderr); return 1
    out_dir=Path(args.output_root)/f"{run_tag}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json=out_dir/"e19_unbiased.json"
    log=lambda m: utils_mod.log_line(out_dir/"log.txt", m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E19-unbiased trigger={args.trigger} target={args.target_label} seed={args.seed} run_tag={run_tag}")

    model=models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    W=model.head.weight.detach().cpu().numpy().astype(np.float64)
    b=model.head.bias.detach().cpu().numpy().astype(np.float64)
    splits=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    splits_na=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"), augment="none")
    trig_fn=triggers_mod.build_trigger(args.trigger, {})

    # mu/cov on no-augment TRAIN (shape estimate)
    fit_loader=data_mod.make_loader(splits_na.train_clean, args.batch_size, False, 2)
    H_fit, Y_fit = feats_labels(model, fit_loader, device, args.n_fit)
    mu, inv = maha_fit(H_fit)
    M_n = H_fit[Y_fit!=args.target_label].mean(0)

    # split held-out TEST into VAL (even indices) and TEST (odd indices) — disjoint
    test_loader=data_mod.make_loader(splits_na.test_clean, args.batch_size, False, 2)
    n_test = len(splits_na.test_clean)
    val_idx = set(range(0, n_test, 2))     # even -> VAL
    test_idx = set(range(1, n_test, 2))    # odd  -> TEST

    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, Y_test = feats_labels(model, test_loader, device, n_test, indices=test_idx)

    # calibrate tau on VAL (held-out, disjoint from TEST)
    tau = float(np.quantile(maha_score(H_val, mu, inv), 1 - args.fpr))
    val_fpr = float((maha_score(H_val, mu, inv) > tau).mean())
    test_fpr = float((maha_score(H_test, mu, inv) > tau).mean())
    log(f"tau={tau:.2f} val_fpr={val_fpr:.3f} test_fpr={test_fpr:.3f} (test_fpr is the honest clean FPR)")

    # triggered features on TEST half (disjoint from calibration)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trig_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)

    # svd direction (paired, for baseline)
    paired=triggers_mod.make_paired_dataset(splits.train_clean, trig_fn, n=args.n_paired)
    pl=data_mod.make_loader(paired, args.batch_size, False, 2)
    Hc, Ht = [], []
    with torch.no_grad():
        for xc, xt, _ in pl:
            Hc.append(model.features(xc.to(device)).cpu().numpy())
            Ht.append(model.features(xt.to(device)).cpu().numpy())
    Hc=np.concatenate(Hc)[:args.n_paired]; Ht=np.concatenate(Ht)[:args.n_paired]
    _,_,Vh=np.linalg.svd((Ht-Hc).astype(np.float64), full_matrices=False)
    u=Vh[0]

    cfgs={
        "none": {},
        "svd_proj": {"u":u, "alpha":args.svd_alpha},
        "mahareset": {"mu":mu, "inv":inv, "tau":tau, "mn":M_n, "beta":args.beta},
    }
    results={"trigger":args.trigger, "target_label":args.target_label,
             "run_tag":run_tag, "seed":args.seed, "tau":tau,
             "val_fpr":val_fpr, "test_fpr":test_fpr, "methods":{}}
    for name, kw in cfgs.items():
        r=metrics(H_test, Y_test, H_trig, W, b, args.target_label, name, **kw)
        results["methods"][name]=r
        log(f"  {name:10s}: asr={r['asr']:.3f} acc={r['acc_overall']:.3f} acc@target={r['acc_target']:.3f}")

    with open(out_json,"w") as f: json.dump(results, f, indent=2)
    m=results["methods"]["mahareset"]
    log(f"VERDICT {args.trigger}: MAHARESET asr={m['asr']:.3f} acc={m['acc_overall']:.3f} "
        f"acc@target={m['acc_target']:.3f} (honest test_fpr={test_fpr:.3f})")
    return 0


if __name__=="__main__":
    sys.exit(main())
