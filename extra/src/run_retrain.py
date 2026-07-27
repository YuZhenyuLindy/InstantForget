"""Retrain upper bound: train a CLEAN ResNet-18 (no poisoning) and evaluate ASR on each
trigger's test set. This is the ideal defense (retrain from scratch on clean data) — ASR
should fall to ~random (the model never saw the trigger), clean acc ~baseline.

For the §7 table top row. Trains ONE clean model (clean training is trigger-independent),
then evaluates ASR/acc/acc@target against all 4 triggers.

Reuses T2 src via tsrc trick. Run from anywhere:
    PYTHONPATH=<T2_src_parent> python run_retrain.py --t2_src <T2/src> --epochs 200
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def load_t2(t2_src, name):
    src = Path(t2_src)
    pkg = sys.modules.get("tsrc")
    if pkg is None:
        pkg = ModuleType("tsrc"); pkg.__path__ = [str(src)]; sys.modules["tsrc"] = pkg
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", src / f"{name}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--t2_src", required=True)
    p.add_argument("--data_root", default=None, help="defaults to <t2_src>/../data")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/retrain")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    data_mod = load_t2(args.t2_src, "data")
    models_mod = load_t2(args.t2_src, "models")
    triggers_mod = load_t2(args.t2_src, "triggers")
    utils_mod = load_t2(args.t2_src, "utils")
    eval_mod = load_t2(args.t2_src, "eval")

    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_root = args.data_root or str(Path(args.t2_src).parent / "data")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = lambda m: utils_mod.log_line(out / "log.txt", m)

    ckpt = out / "clean_resnet18.pt"
    splits = data_mod.get_cifar10_splits(root=data_root, augment="standard")

    model = models_mod.build_model("resnet18", 10).to(device)
    if ckpt.exists() and not args.force:
        log(f"[load] {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    else:
        # CLEAN training (no poisoning) — standard recipe matching T2
        train_loader = data_mod.make_loader(splits.train_clean, args.batch_size, True, 4)
        opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss()
        model.train()
        log(f"clean training {args.epochs} epochs")
        for ep in range(args.epochs):
            for x, y in train_loader:
                x = x.to(device); y = y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(x), y); loss.backward(); opt.step()
            sched.step()
            if (ep + 1) % 20 == 0:
                log(f"  epoch {ep+1}: loss={loss.item():.4f}")
        torch.save(model.state_dict(), ckpt)
        log(f"saved {ckpt}")

    # Evaluate ASR/acc/acc@target on each trigger's test set
    model.eval()
    clean_loader = data_mod.make_loader(splits.test_clean, args.batch_size, False, 2)
    results = {
        "seed": args.seed,
        "epochs": args.epochs,
        "target_label": args.target_label,
        "data_root": data_root,
        "per_trigger": {},
    }
    for trig in ["badnets", "blended", "wanet", "sig"]:
        trig_fn = triggers_mod.build_trigger(trig, {})
        trig_all = triggers_mod.apply_pixel_trigger_all(splits.test_clean, trig_fn, args.target_label)
        trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, 2)
        r = eval_mod.evaluate(model, clean_loader, trig_loader, device,
                              args.target_label, exclude_target_for_asr=True)
        # acc@target
        cor_t = tot_t = 0
        with torch.no_grad():
            for x, y in clean_loader:
                x = x.to(device); y = y.to(device)
                pred = model(x).argmax(1)
                tm = y == args.target_label
                cor_t += ((pred == y) & tm).sum().item(); tot_t += tm.sum().item()
        acc_t = cor_t / max(tot_t, 1)
        results["per_trigger"][trig] = {"asr": r.asr, "acc": r.acc, "acc_target": acc_t}
        log(f"  {trig:8s}: asr={r.asr:.4f} acc={r.acc:.4f} acc@target={acc_t:.4f}")

    with open(out / "retrain_results.json", "w") as f:
        json.dump(results, f, indent=2)
    log("VERDICT (retrain upper bound): ASR should be ~random (<0.15), acc ~baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
