"""E13 (P3): OOD-based gate to escape trigger-target collinearity.

E12 showed the |u·h| gate misfires on ~50% of clean target-class samples because
the trigger direction u aligns 0.96 with W[target]. The hypothesis here: a
triggered input = (clean-target feature) + (trigger shift), so it may be OUT OF
DISTRIBUTION relative to every clean class cluster, even though it is collinear
with the target direction. An OOD-distance gate might separate triggered from
clean-target where the linear |u·h| gate cannot.

OOD gate:
    ood(h) = min_c ||h − μ_c||_2     over clean class centroids μ_c (c = 0..9)
A high ood score = far from all clean clusters = suspicious.
τ calibrated so 5% of CLEAN inputs are gated.

We report, as the DECISIVE DIAGNOSTIC, the gate firing rate on three groups:
    - clean target-class samples      (want LOW — don't misfire on clean class 0)
    - clean non-target samples        (want LOW)
    - triggered non-target samples    (want HIGH — catch the attack)

If OOD gate fires LOW on clean-target but HIGH on triggered → collinearity escaped,
L2 reset can proceed (P1 alive). If OOD gate ALSO fires high on clean-target →
collinearity is fundamental in feature space (P2 / impossibility).

We also run the L2 reset with this OOD gate and report acc@target.

Two gates compared head-to-head: 'svd' (|u·h|, the E12 gate) and 'ood' (new).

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


def class_centroids(H, Y, num_classes=10):
    """Return (C, d) centroids."""
    d = H.shape[1]
    mu = np.zeros((num_classes, d))
    for c in range(num_classes):
        m = Y == c
        if m.any(): mu[c] = H[m].mean(axis=0)
    return mu


# ----- gate score functions (numpy, batched on GPU tensors) -----

def make_svd_score(u, device):
    u_t = torch.from_numpy(u).float().to(device)
    def score(h):  # h: (B,d) tensor
        return (h @ u_t).abs()
    return score

def make_ood_score(mu, device):
    mu_t = torch.from_numpy(mu).float().to(device)   # (C,d)
    def score(h):  # min_c ||h - mu_c||
        # (B,1,d) - (1,C,d) -> (B,C,d) -> norm over d -> (B,C) -> min -> (B,)
        d2 = torch.cdist(h, mu_t)                    # (B, C)
        return d2.min(dim=1).values
    return score


@torch.no_grad()
def calibrate(model, clean_loader, device, score_fn, gate_frac):
    s = []
    for x, _ in clean_loader:
        x = x.to(device)
        s.append(score_fn(model.features(x)).cpu().numpy())
    s = np.concatenate(s)
    return float(np.quantile(s, 1.0 - gate_frac))


@torch.no_grad()
def gate_rates_by_group(model, clean_loader, trig_loader, device,
                        score_fn, tau, target_label):
    """Return firing rates on (clean_target, clean_nontarget, trig_nontarget)."""
    ct_fire = ct_tot = cn_fire = cn_tot = 0
    for x, y in clean_loader:
        x = x.to(device); y = y.to(device)
        fire = (score_fn(model.features(x)) > tau)
        tmask = y == target_label
        ct_fire += (fire & tmask).sum().item(); ct_tot += tmask.sum().item()
        cn_fire += (fire & ~tmask).sum().item(); cn_tot += (~tmask).sum().item()
    tn_fire = tn_tot = 0
    for x, y in trig_loader:
        x = x.to(device); y = y.to(device)
        keep = y != target_label
        if keep.sum()==0: continue
        x = x[keep]
        fire = (score_fn(model.features(x)) > tau)
        tn_fire += fire.sum().item(); tn_tot += x.shape[0]
    return {
        "clean_target_fire": ct_fire/max(ct_tot,1),
        "clean_nontarget_fire": cn_fire/max(cn_tot,1),
        "trig_nontarget_fire": tn_fire/max(tn_tot,1),
    }


@torch.no_grad()
def eval_reset(model, loader, device, score_fn, M_n, beta, tau, target_label, is_trig):
    mn = torch.from_numpy(M_n).float().to(device)
    def edit(h):
        gate = (score_fn(h) > tau).float()[:, None]
        reset = (1-beta)*h + beta*mn[None,:]
        return torch.where(gate.bool(), reset, h)
    if is_trig:
        succ=base=0
        for x,y in loader:
            x=x.to(device);y=y.to(device)
            keep=y!=target_label
            if keep.sum()==0: continue
            x=x[keep]
            pred=model.head(edit(model.features(x))).argmax(1)
            succ+=(pred==target_label).sum().item(); base+=x.shape[0]
        return {"asr":succ/max(base,1)}
    else:
        cor=tot=cor_t=tot_t=0
        for x,y in loader:
            x=x.to(device);y=y.to(device)
            pred=model.head(edit(model.features(x))).argmax(1)
            cor+=(pred==y).sum().item(); tot+=y.numel()
            tmask=y==target_label
            cor_t+=((pred==y)&tmask).sum().item(); tot_t+=tmask.sum().item()
        return {"acc_overall":cor/max(tot,1),"acc_target":cor_t/max(tot_t,1)}


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trigger",required=True,choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--target_label",type=int,default=0)
    p.add_argument("--n_paired",type=int,default=2000)
    p.add_argument("--n_clean",type=int,default=5000)
    p.add_argument("--betas",type=float,nargs="+",default=[0.5,0.7,0.9,1.0])
    p.add_argument("--gate_frac_clean",type=float,default=0.05)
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
    out_json=out_dir/"e13_oodgate.json"
    log=lambda m:utils_mod.log_line(out_dir/"log.txt",m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E13-oodgate trigger={args.trigger} seed={args.seed}")

    model=models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))

    splits=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn=triggers_mod.build_trigger(args.trigger,{})

    paired=triggers_mod.make_paired_dataset(splits.train_clean,trig_fn,n=args.n_paired)
    pl=data_mod.make_loader(paired,args.batch_size,False,2)
    H_c,H_t=extract_paired(model,pl,device,args.n_paired)
    _,_,Vh=np.linalg.svd(H_t-H_c,full_matrices=False); u=Vh[0]

    ctl=data_mod.make_loader(splits.train_clean,args.batch_size,False,2)
    Hcl,Ycl=extract_clean(model,ctl,device,args.n_clean)
    mu=class_centroids(Hcl,Ycl)
    M_n=Hcl[Ycl!=args.target_label].mean(axis=0)   # nontarget mean for reset

    clean_loader=data_mod.make_loader(splits.test_clean,args.batch_size,False,2)
    trig_all=triggers_mod.apply_pixel_trigger_all(splits.test_clean,trig_fn,args.target_label)
    trig_loader=data_mod.make_loader(trig_all,args.batch_size,False,2)

    results={"trigger":args.trigger,"seed":args.seed,"gates":{}}

    for gname, sfn in (("svd",make_svd_score(u,device)),
                       ("ood",make_ood_score(mu,device))):
        tau=calibrate(model,clean_loader,device,sfn,args.gate_frac_clean)
        rates=gate_rates_by_group(model,clean_loader,trig_loader,device,sfn,tau,args.target_label)
        log(f"[{gname}] τ={tau:.3f}  clean_target_fire={rates['clean_target_fire']:.3f}  "
            f"clean_nontarget_fire={rates['clean_nontarget_fire']:.3f}  "
            f"trig_fire={rates['trig_nontarget_fire']:.3f}")
        # baseline acc@target (no edit)
        base_c=eval_reset(model,clean_loader,device,sfn,M_n,0.0,tau,args.target_label,False)
        # sweep beta
        per_beta={}; best_j=1e9; best=None
        for b in args.betas:
            c=eval_reset(model,clean_loader,device,sfn,M_n,b,tau,args.target_label,False)
            t=eval_reset(model,trig_loader,device,sfn,M_n,b,tau,args.target_label,True)
            dacc=base_c["acc_overall"]-c["acc_overall"]
            j=t["asr"]+args.kappa*max(dacc,0.0)
            rec={"beta":b,"asr":t["asr"],"acc_overall":c["acc_overall"],
                 "acc_target":c["acc_target"],"dacc_target":base_c["acc_target"]-c["acc_target"],"j":j}
            per_beta[f"beta_{b}"]=rec
            if j<best_j: best_j=j; best=rec
            log(f"  [{gname}] β={b}: asr={t['asr']:.3f} acc@target={c['acc_target']:.3f} J={j:.3f}")
        results["gates"][gname]={"tau":tau,"rates":rates,
                                 "baseline_acc_target":base_c["acc_target"],
                                 "per_beta":per_beta,"best":best}

    with open(out_json,"w") as f: json.dump(results,f,indent=2)
    # decisive verdict line
    svd_r=results["gates"]["svd"]["rates"]; ood_r=results["gates"]["ood"]["rates"]
    log(f"VERDICT {args.trigger}: "
        f"SVD gate clean_target_fire={svd_r['clean_target_fire']:.2f} trig_fire={svd_r['trig_nontarget_fire']:.2f} | "
        f"OOD gate clean_target_fire={ood_r['clean_target_fire']:.2f} trig_fire={ood_r['trig_nontarget_fire']:.2f}")
    return 0


if __name__=="__main__":
    sys.exit(main())
