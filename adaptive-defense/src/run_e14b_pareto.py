"""E14b: full-δ̂ weight-space edit α-sweep → ASR-vs-acc@target Pareto.

E14 edited only δ_perp (outside clean-target subspace) → no defense.
E11 edited along W[target] → disabled target class.
E14b sweeps the FULL trigger direction δ̂ at increasing strength α, recording the
complete (ASR, acc@target) trade-off curve. This makes the "no middle solution"
claim visually airtight: as α grows, ASR falls but acc@target falls in lockstep —
there is no α giving both low ASR and high acc@target.

Edit: W̃[target] = W[target] − α (W[target]·δ̂) δ̂,  δ̂ = normalize(mean(H_t − H_c))
Sweep α ∈ a fine grid from 0 to ~2.

Output per (trigger, seed): e14b_pareto.json with the full α-curve.
A companion plot script draws the Pareto frontier across all triggers.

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
    seen = 0; model.eval()
    for batch in loader:
        xc, xt, _ = batch
        xc = xc.to(device); xt = xt.to(device)
        Hc.append(model.features(xc).cpu().numpy())
        Ht.append(model.features(xt).cpu().numpy())
        seen += xc.shape[0]
        if seen >= max_n: break
    return (np.concatenate(Hc,0)[:max_n].astype(np.float64),
            np.concatenate(Ht,0)[:max_n].astype(np.float64))


@torch.no_grad()
def extract_test(model, loader, device, max_n=None):
    """Extract penultimate features + labels. Returns (H, Y) numpy."""
    H, Y = [], []
    seen = 0; model.eval()
    for x, y in loader:
        x = x.to(device)
        H.append(model.features(x).cpu().numpy()); Y.append(np.asarray(y))
        seen += x.shape[0]
        if max_n is not None and seen >= max_n: break
    return (np.concatenate(H,0).astype(np.float64),
            np.concatenate(Y,0))


def eval_from_features(H_clean, Y_clean, H_trig, Y_trig, W, b, target_label):
    """All-numpy eval. W: (C,d), b: (C,). Returns acc_overall, acc_target, asr."""
    # clean
    logits_c = H_clean @ W.T + b
    pred_c = logits_c.argmax(1)
    acc = (pred_c == Y_clean).mean()
    tm = Y_clean == target_label
    acc_t = (pred_c[tm] == Y_clean[tm]).mean() if tm.any() else 0.0
    # asr (exclude native-target)
    keep = Y_trig != target_label
    logits_t = H_trig[keep] @ W.T + b
    pred_t = logits_t.argmax(1)
    asr = (pred_t == target_label).mean()
    return float(acc), float(acc_t), float(asr)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trigger",required=True,choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--target_label",type=int,default=0)
    p.add_argument("--n_paired",type=int,default=2000)
    p.add_argument("--alpha_max",type=float,default=2.0)
    p.add_argument("--alpha_steps",type=int,default=21)
    p.add_argument("--batch_size",type=int,default=128)
    p.add_argument("--device",default="cuda")
    p.add_argument("--t2_results",default=str(T2_ROOT/"results"))
    p.add_argument("--output_root",default="results")
    p.add_argument("--force",action="store_true")
    return p.parse_args()


def main():
    args=parse_args()
    utils_mod.seed_everything(args.seed)
    device=torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt=Path(args.t2_results)/f"{args.trigger}__{args.seed}"/"ckpt.pt"
    if not ckpt.exists(): print(f"[error] {ckpt}",file=sys.stderr); return 1
    out_dir=Path(args.output_root)/f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True,exist_ok=True)
    out_json=out_dir/"e14b_pareto.json"
    log=lambda m:utils_mod.log_line(out_dir/"log.txt",m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E14b-pareto trigger={args.trigger} seed={args.seed}")

    model=models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    W=model.head.weight.detach().cpu().numpy().astype(np.float64)
    b=model.head.bias.detach().cpu().numpy().astype(np.float64)
    w_t=W[args.target_label]

    splits=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn=triggers_mod.build_trigger(args.trigger,{})
    paired=triggers_mod.make_paired_dataset(splits.train_clean,trig_fn,n=args.n_paired)
    pl=data_mod.make_loader(paired,args.batch_size,False,2)
    H_c,H_t=extract_paired(model,pl,device,args.n_paired)
    delta_hat=(H_t-H_c).mean(axis=0); delta_hat/=np.linalg.norm(delta_hat)

    # Extract test features ONCE (GPU), then sweep alpha in pure numpy (CPU).
    # This avoids 21x GPU forward passes and the CUBLAS alloc errors they triggered.
    clean_loader=data_mod.make_loader(splits.test_clean,args.batch_size,False,2)
    trig_all=triggers_mod.apply_pixel_trigger_all(splits.test_clean,trig_fn,args.target_label)
    trig_loader=data_mod.make_loader(trig_all,args.batch_size,False,2)
    H_clean,Y_clean=extract_test(model,clean_loader,device)
    H_trig,Y_trig=extract_test(model,trig_loader,device)
    log(f"extracted test feats: clean={H_clean.shape} trig={H_trig.shape}")

    alphas=np.linspace(0.0,args.alpha_max,args.alpha_steps)
    curve=[]
    for a in alphas:
        w_new=w_t - a*(w_t@delta_hat)*delta_hat
        W_ed=W.copy(); W_ed[args.target_label]=w_new
        acc,acc_t,asr=eval_from_features(H_clean,Y_clean,H_trig,Y_trig,
                                         W_ed,b,args.target_label)
        curve.append({"alpha":float(a),"asr":asr,
                      "acc_overall":acc,"acc_target":acc_t})
        log(f"  α={a:.2f}: asr={asr:.3f} acc={acc:.3f} acc@target={acc_t:.3f}")

    results={"trigger":args.trigger,"seed":args.seed,"curve":curve}
    with open(out_json,"w") as f: json.dump(results,f,indent=2)

    # Best simultaneous point: min over α of (asr + (1 - acc_target)) as a "both matter" score
    best=min(curve,key=lambda c:c["asr"]+(1.0-c["acc_target"]))
    log(f"VERDICT {args.trigger}: best-joint α={best['alpha']:.2f} "
        f"asr={best['asr']:.3f} acc@target={best['acc_target']:.3f} "
        f"(low-asr AND high-acc@target simultaneously {'POSSIBLE' if best['asr']<0.2 and best['acc_target']>0.85 else 'IMPOSSIBLE'})")
    return 0


if __name__=="__main__":
    sys.exit(main())
