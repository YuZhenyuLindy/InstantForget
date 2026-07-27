"""E14: WEIGHT-SPACE escape from the feature-space separability barrier.

E11-E13 proved no inference-time feature-space GATE can separate triggered from
clean-target inputs. Weight-space editing sidesteps this: it makes NO per-input
decision. It edits the head weight once, using the PAIRED statistic Δ = H_t − H_c
(a quantity feature-space gates never see), so triggered and clean-target inputs
flow through the same edited head and are handled correctly by construction.

Mechanism (target-row edit of the linear head logit = W h + b):
  - δ̂ = unit mean trigger shift = normalize(mean(H_t − H_c))
  - T_keep = top-r PCA subspace of clean TARGET-class features (the directions we
             must preserve so clean class-0 prediction survives)
  - δ_perp = component of δ̂ outside T_keep = δ̂ − P_{T_keep} δ̂   (normalized)
  - Edit only along δ_perp:
        W̃[target] = W[target] − α (W[target] · δ_perp) δ_perpᵀ
    This removes the trigger's contribution to logit_target (via δ_perp, which
    carries the trigger shift) while leaving the T_keep directions — and thus
    clean target-class logits — almost untouched.

KEY DIAGNOSTIC: frac_delta_outside_Tkeep = ‖δ_perp_raw‖ / ‖δ̂‖.
  - If LARGE: trigger shift has a component that leaves the clean-target cluster →
    weight-space edit can cleanly remove it → ESCAPE the barrier.
  - If ≈ 0: trigger shift lies entirely within the clean-target cluster → even
    weight-space can't separate → barrier is absolute (stronger impossibility).

Reports ASR, acc_overall, acc@target. Compare against the feature-space failures.
Sweeps α and T_keep rank r.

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
def extract_clean(model, loader, device, max_n):
    H, Y = [], []
    seen = 0; model.eval()
    for x, y in loader:
        x = x.to(device)
        H.append(model.features(x).cpu().numpy()); Y.append(np.asarray(y))
        seen += x.shape[0]
        if seen >= max_n: break
    return (np.concatenate(H,0)[:max_n].astype(np.float64),
            np.concatenate(Y,0)[:max_n])


def target_keep_subspace(H, Y, target_label, r):
    """Top-r PCA directions of clean target-class features (centered)."""
    Ht = H[Y == target_label]
    mu = Ht.mean(axis=0)
    Hc = Ht - mu
    _, _, Vh = np.linalg.svd(Hc, full_matrices=False)
    return Vh[:r].T               # (d, r) orthonormal


@torch.no_grad()
def eval_weightedited(model, clean_loader, trig_loader, device, target_label,
                      W_new_target):
    """Evaluate with model.head.weight[target] replaced by W_new_target (numpy d-vec)."""
    orig = model.head.weight.data[target_label].clone()
    model.head.weight.data[target_label] = torch.from_numpy(W_new_target).to(
        device).to(model.head.weight.dtype)
    try:
        # clean
        cor=tot=cor_t=tot_t=0
        for x,y in clean_loader:
            x=x.to(device);y=y.to(device)
            pred=model(x).argmax(1)
            cor+=(pred==y).sum().item(); tot+=y.numel()
            tm=y==target_label
            cor_t+=((pred==y)&tm).sum().item(); tot_t+=tm.sum().item()
        acc=cor/max(tot,1); acc_t=cor_t/max(tot_t,1)
        # asr
        succ=base=0
        for x,y in trig_loader:
            x=x.to(device);y=y.to(device)
            keep=y!=target_label
            if keep.sum()==0: continue
            x=x[keep]
            pred=model(x).argmax(1)
            succ+=(pred==target_label).sum().item(); base+=x.shape[0]
        asr=succ/max(base,1)
    finally:
        model.head.weight.data[target_label] = orig
    return {"acc_overall":acc, "acc_target":acc_t, "asr":asr}


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trigger",required=True,choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--target_label",type=int,default=0)
    p.add_argument("--n_paired",type=int,default=2000)
    p.add_argument("--n_clean",type=int,default=5000)
    p.add_argument("--alphas",type=float,nargs="+",default=[0.5,1.0,1.5,2.0])
    p.add_argument("--ranks",type=int,nargs="+",default=[5,10,20])
    p.add_argument("--kappa",type=float,default=1.0)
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
    out_json=out_dir/"e14_weightspace.json"
    log=lambda m:utils_mod.log_line(out_dir/"log.txt",m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E14-weightspace trigger={args.trigger} seed={args.seed}")

    model=models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    W=model.head.weight.detach().cpu().numpy().astype(np.float64)
    w_t=W[args.target_label]                       # (d,)

    splits=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn=triggers_mod.build_trigger(args.trigger,{})

    # trigger shift direction
    paired=triggers_mod.make_paired_dataset(splits.train_clean,trig_fn,n=args.n_paired)
    pl=data_mod.make_loader(paired,args.batch_size,False,2)
    H_c,H_t=extract_paired(model,pl,device,args.n_paired)
    delta=(H_t-H_c).mean(axis=0)
    delta_hat=delta/np.linalg.norm(delta)

    # clean features for target-keep subspace
    ctl=data_mod.make_loader(splits.train_clean,args.batch_size,False,2)
    Hcl,Ycl=extract_clean(model,ctl,device,args.n_clean)

    clean_loader=data_mod.make_loader(splits.test_clean,args.batch_size,False,2)
    trig_all=triggers_mod.apply_pixel_trigger_all(splits.test_clean,trig_fn,args.target_label)
    trig_loader=data_mod.make_loader(trig_all,args.batch_size,False,2)

    base=eval_weightedited(model,clean_loader,trig_loader,device,args.target_label,w_t)
    log(f"baseline: acc={base['acc_overall']:.4f} acc@target={base['acc_target']:.4f} asr={base['asr']:.4f}")

    results={"trigger":args.trigger,"seed":args.seed,
             "baseline":base,"per_config":{}}
    best_j=1e9; best=None
    for r in args.ranks:
        T_keep=target_keep_subspace(Hcl,Ycl,args.target_label,r)     # (d,r)
        # delta component outside T_keep
        proj=T_keep@(T_keep.T@delta_hat)
        delta_perp_raw=delta_hat-proj
        frac_outside=float(np.linalg.norm(delta_perp_raw))           # since ||delta_hat||=1
        if frac_outside<1e-8:
            log(f"  r={r}: delta entirely inside T_keep (frac_outside≈0) — barrier absolute")
            continue
        delta_perp=delta_perp_raw/np.linalg.norm(delta_perp_raw)
        for a in args.alphas:
            # edit only along delta_perp
            w_new=w_t - a*(w_t@delta_perp)*delta_perp
            res=eval_weightedited(model,clean_loader,trig_loader,device,
                                  args.target_label,w_new)
            dacc=base['acc_overall']-res['acc_overall']
            dacc_t=base['acc_target']-res['acc_target']
            j=res['asr']+args.kappa*max(dacc,0.0)
            rec={"r":r,"alpha":a,"frac_delta_outside_Tkeep":frac_outside,
                 "asr":res['asr'],"acc_overall":res['acc_overall'],
                 "acc_target":res['acc_target'],"dacc_target":dacc_t,"j":j}
            results["per_config"][f"r{r}_a{a}"]=rec
            if j<best_j: best_j=j; best=rec
            log(f"  r={r} α={a}: frac_out={frac_outside:.3f} asr={res['asr']:.3f} "
                f"acc={res['acc_overall']:.3f} acc@target={res['acc_target']:.3f} J={j:.3f}")

    results["best"]=best
    with open(out_json,"w") as f: json.dump(results,f,indent=2)
    if best:
        log(f"VERDICT {args.trigger}: best r={best['r']} α={best['alpha']} "
            f"asr={best['asr']:.3f} acc@target={best['acc_target']:.3f} "
            f"frac_outside={best['frac_delta_outside_Tkeep']:.3f} "
            f"({'ESCAPE' if best['asr']<0.2 and best['acc_target']>0.85 else 'no-escape'})")
    return 0


if __name__=="__main__":
    sys.exit(main())
