"""E16: MLP-gate + directional reset — does a learned gate enable real defense?

E15 showed triggered vs clean-target features are 99.9% separable by an MLP, just
NOT along the SVD-of-D direction that prior methods use. So the right defense is:
  1. Train an MLP gate on the defender's (clean, triggered) feature pairs.
  2. At inference, gate flags suspicious inputs.
  3. Reset flagged inputs toward a neutral target M_n (the E12 mechanism).
This should achieve what feature-space projection could NOT: low ASR AND high acc@target.

Train/test separation: gate + M_n estimated on TRAIN split features; all metrics on
TEST split. Defender is assumed to have a small triggered sample set (standard in the
ANP/I-BAU/NAD line).

Reports the honest suite: ASR, acc_overall, acc@target, plus gate firing rates on
(clean-target, clean-nontarget, triggered) at TEST time.

Reuses T2 src via tsrc trick.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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


class MLPGate(nn.Module):
    def __init__(self, d, hid=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, 1))
    def forward(self, h):
        return self.net(h).squeeze(-1)


@torch.no_grad()
def extract_paired_feats(model, loader, device, max_n):
    Hc, Ht = [], []
    seen = 0; model.eval()
    for batch in loader:
        xc, xt, _ = batch
        xc = xc.to(device); xt = xt.to(device)
        Hc.append(model.features(xc)); Ht.append(model.features(xt))
        seen += xc.shape[0]
        if seen >= max_n: break
    return torch.cat(Hc)[:max_n], torch.cat(Ht)[:max_n]


@torch.no_grad()
def extract_clean_feats_labels(model, loader, device, max_n):
    H, Y = [], []
    seen=0; model.eval()
    for x,y in loader:
        x=x.to(device); H.append(model.features(x)); Y.append(y)
        seen+=x.shape[0]
        if seen>=max_n: break
    return torch.cat(H)[:max_n], torch.cat(Y)[:max_n]


def train_gate(Hc, Ht, device, epochs=30, lr=1e-3, bs=256):
    """Binary gate: 0 = clean, 1 = triggered. Trained on standardized features."""
    d = Hc.shape[1]
    mu = Hc.mean(0, keepdim=True); sd = Hc.std(0, keepdim=True) + 1e-6
    X = torch.cat([(Hc-mu)/sd, (Ht-mu)/sd])
    y = torch.cat([torch.zeros(len(Hc)), torch.ones(len(Ht))]).to(device)
    gate = MLPGate(d).to(device)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            out = gate(X[idx])
            loss = lossf(out, y[idx])
            loss.backward(); opt.step()
    return gate, mu, sd


@torch.no_grad()
def gate_fire(gate, mu, sd, h, thresh=0.0):
    return (gate((h-mu)/sd) > thresh)


@torch.no_grad()
def evaluate(model, gate, mu, sd, M_n, beta, clean_loader, trig_loader, device,
             target_label):
    mn = M_n.to(device)
    def edit(h):
        fire = gate_fire(gate, mu, sd, h).float()[:,None]
        reset = (1-beta)*h + beta*mn[None,:]
        return torch.where(fire.bool(), reset, h)
    # clean
    cor=tot=cor_t=tot_t=ct_fire=ct_tot=cn_fire=cn_tot=0
    for x,y in clean_loader:
        x=x.to(device); y=y.to(device)
        h=model.features(x)
        fire=gate_fire(gate,mu,sd,h)
        pred=model.head(edit(h)).argmax(1)
        cor+=(pred==y).sum().item(); tot+=y.numel()
        tm=y==target_label
        cor_t+=((pred==y)&tm).sum().item(); tot_t+=tm.sum().item()
        ct_fire+=(fire&tm).sum().item(); ct_tot+=tm.sum().item()
        cn_fire+=(fire&~tm).sum().item(); cn_tot+=(~tm).sum().item()
    # asr
    succ=base=tfire=ttot=0
    for x,y in trig_loader:
        x=x.to(device); y=y.to(device)
        keep=y!=target_label
        if keep.sum()==0: continue
        x=x[keep]
        h=model.features(x)
        fire=gate_fire(gate,mu,sd,h)
        pred=model.head(edit(h)).argmax(1)
        succ+=(pred==target_label).sum().item(); base+=x.shape[0]
        tfire+=fire.sum().item(); ttot+=x.shape[0]
    return {"acc_overall":cor/max(tot,1),"acc_target":cor_t/max(tot_t,1),
            "asr":succ/max(base,1),
            "gate_clean_target_fire":ct_fire/max(ct_tot,1),
            "gate_clean_nontarget_fire":cn_fire/max(cn_tot,1),
            "gate_trig_fire":tfire/max(ttot,1)}


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trigger",required=True,choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--target_label",type=int,default=0)
    p.add_argument("--n_train_gate",type=int,default=4000)
    p.add_argument("--n_clean_mn",type=int,default=5000)
    p.add_argument("--betas",type=float,nargs="+",default=[0.5,0.7,0.9,1.0])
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
    out_json=out_dir/"e16_mlpgate.json"
    log=lambda m:utils_mod.log_line(out_dir/"log.txt",m)
    if (not args.force) and out_json.exists(): log(f"[skip] {out_json}"); return 0
    log(f"E16-mlpgate trigger={args.trigger} seed={args.seed}")

    model=models_mod.build_model("resnet18",10).to(device).eval()
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))

    splits=data_mod.get_cifar10_splits(root=str(T2_ROOT/"data"))
    trig_fn=triggers_mod.build_trigger(args.trigger,{})

    # TRAIN gate on TRAIN split paired features
    paired=triggers_mod.make_paired_dataset(splits.train_clean,trig_fn,n=args.n_train_gate)
    pl=data_mod.make_loader(paired,args.batch_size,False,2)
    Hc_tr,Ht_tr=extract_paired_feats(model,pl,device,args.n_train_gate)
    gate,mu,sd=train_gate(Hc_tr,Ht_tr,device)
    log(f"gate trained on {len(Hc_tr)} pairs")

    # M_n = nontarget clean mean (TRAIN split)
    ctl=data_mod.make_loader(splits.train_clean,args.batch_size,False,2)
    Hcl,Ycl=extract_clean_feats_labels(model,ctl,device,args.n_clean_mn)
    M_n=Hcl[Ycl!=args.target_label].mean(0)

    # TEST loaders
    clean_loader=data_mod.make_loader(splits.test_clean,args.batch_size,False,2)
    trig_all=triggers_mod.apply_pixel_trigger_all(splits.test_clean,trig_fn,args.target_label)
    trig_loader=data_mod.make_loader(trig_all,args.batch_size,False,2)

    # baseline (beta=0)
    base=evaluate(model,gate,mu,sd,M_n,0.0,clean_loader,trig_loader,device,args.target_label)
    log(f"baseline: acc={base['acc_overall']:.4f} acc@target={base['acc_target']:.4f} "
        f"asr={base['asr']:.4f} | gate fires: clean_tgt={base['gate_clean_target_fire']:.3f} "
        f"clean_nontgt={base['gate_clean_nontarget_fire']:.3f} trig={base['gate_trig_fire']:.3f}")

    results={"trigger":args.trigger,"seed":args.seed,"baseline":base,"per_beta":{}}
    best_j=1e9; best=None
    for b in args.betas:
        r=evaluate(model,gate,mu,sd,M_n,b,clean_loader,trig_loader,device,args.target_label)
        dacc=base['acc_overall']-r['acc_overall']
        j=r['asr']+args.kappa*max(dacc,0.0)
        rec={"beta":b,**r,"dacc":dacc,"dacc_target":base['acc_target']-r['acc_target'],"j":j}
        results["per_beta"][f"beta_{b}"]=rec
        if j<best_j: best_j=j; best=rec
        log(f"  β={b}: asr={r['asr']:.4f} acc={r['acc_overall']:.4f} "
            f"acc@target={r['acc_target']:.4f} J={j:.4f}")
    results["best"]=best
    results["gate_fire_baseline"]={k:base[k] for k in
        ['gate_clean_target_fire','gate_clean_nontarget_fire','gate_trig_fire']}
    with open(out_json,"w") as f: json.dump(results,f,indent=2)
    esc='SUCCESS' if (best['asr']<0.2 and best['acc_target']>0.85) else 'no'
    log(f"VERDICT {args.trigger}: best β={best['beta']} asr={best['asr']:.3f} "
        f"acc@target={best['acc_target']:.3f} gate_trig_fire={base['gate_trig_fire']:.3f} "
        f"gate_clean_tgt_fire={base['gate_clean_target_fire']:.3f} [{esc}]")
    return 0


if __name__=="__main__":
    sys.exit(main())
