"""E24: adaptive detector-evasion stress test.

The attacker trains the usual poisoned CIFAR-10 model but adds a feature-space
compactness penalty on triggered poison samples. The penalty encourages triggered
features to stay near the clean feature center observed in the same batch, which
is a direct stress test for clean-only Mahalanobis detection and reset.

No triggered samples are used to calibrate the defense. Triggered samples are
used only during attack training and final ASR measurement.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset

T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc")
_pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg


def _load_t2(name):
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", T2_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


data_mod = _load_t2("data")
models_mod = _load_t2("models")
triggers_mod = _load_t2("triggers")
utils_mod = _load_t2("utils")


class MarkedPoisonedCIFAR(Dataset):
    def __init__(self, base_ds, trigger_fn, poison_indices, target_label, train_aug=True):
        import torchvision.transforms as T

        self.data = base_ds.data
        self.targets = base_ds.targets
        self.trigger_fn = trigger_fn
        self.poison_indices = set(poison_indices)
        self.target_label = int(target_label)
        if train_aug:
            self.pre = T.Compose([T.ToPILImage(), T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
        else:
            self.pre = T.Compose([T.ToPILImage(), T.ToTensor()])
        self.normalize = T.Normalize(data_mod.CIFAR10_MEAN, data_mod.CIFAR10_STD)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.pre(self.data[idx])
        y = int(self.targets[idx])
        poisoned = idx in self.poison_indices
        if poisoned:
            x = self.trigger_fn(x)
            y = self.target_label
        return self.normalize(x), y, int(poisoned)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--poison_ratio", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--warmup_epochs", type=int, default=20)
    p.add_argument("--lambda_compact", type=float, default=1.0)
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--data_root", default=str(T2_ROOT / "data"))
    p.add_argument("--output_root", default="results-e24-adaptive")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


@torch.no_grad()
def collect_features(model, loader, device, max_n=None, exclude_target=None):
    hs, ys = [], []
    model.eval()
    for batch in loader:
        x, y = batch[:2]
        x = x.to(device)
        h = model.features(x).detach().cpu().numpy()
        y_np = np.asarray(y)
        for hi, yi in zip(h, y_np):
            if exclude_target is not None and int(yi) == int(exclude_target):
                continue
            hs.append(hi)
            ys.append(int(yi))
            if max_n is not None and len(hs) >= max_n:
                return np.asarray(hs, dtype=np.float64), np.asarray(ys)
    return np.asarray(hs, dtype=np.float64), np.asarray(ys)


def fit_maha(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def reset(H, mu, inv, tau, replacement, beta):
    fire = (maha_score(H, mu, inv) > tau)[:, None]
    edited = (1.0 - beta) * H + beta * replacement[None, :]
    return np.where(fire, edited, H), fire[:, 0]


def eval_plain(model, clean_loader, trig_loader, device, target_label):
    correct = total = succ = base = 0
    model.eval()
    with torch.no_grad():
        for x, y in clean_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
        for x, y in trig_loader:
            x = x.to(device)
            y = y.to(device)
            keep = y != target_label
            if keep.sum() == 0:
                continue
            pred = model(x[keep]).argmax(1)
            succ += (pred == target_label).sum().item()
            base += pred.numel()
    return correct / max(total, 1), succ / max(base, 1)


def main():
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_root) / f"{args.trigger}_lam{args.lambda_compact:g}__{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    out_json = out / "e24_adaptive_result.json"
    if out_json.exists() and not args.force:
        print(f"[skip] {out_json}")
        return 0
    log = lambda m: utils_mod.log_line(out / "log.txt", m)

    splits_train = data_mod.get_cifar10_splits(args.data_root, augment="standard")
    splits_eval = data_mod.get_cifar10_splits(args.data_root, augment="none")
    trigger_fn = triggers_mod.build_trigger(args.trigger, {})
    n_poison = int(len(splits_train.train_clean) * args.poison_ratio)
    poison_indices = set(random.Random(args.seed).sample(range(len(splits_train.train_clean)), n_poison))
    train_ds = MarkedPoisonedCIFAR(splits_train.train_clean, trigger_fn, poison_indices, args.target_label, train_aug=True)
    train_loader = data_mod.make_loader(train_ds, args.batch_size, shuffle=True, num_workers=4)
    clean_loader = data_mod.make_loader(splits_eval.test_clean, args.batch_size, shuffle=False, num_workers=2)
    fit_loader = data_mod.make_loader(splits_eval.train_clean, args.batch_size, shuffle=False, num_workers=2)
    trig_all = triggers_mod.apply_pixel_trigger_all(splits_eval.test_clean, trigger_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, shuffle=False, num_workers=2)

    model = models_mod.build_model("resnet18", 10).to(device)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()
    log(f"E24 trigger={args.trigger} seed={args.seed} lambda={args.lambda_compact} warmup={args.warmup_epochs}")
    for ep in range(args.epochs):
        model.train()
        last = {}
        for x, y, poisoned in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            poisoned = poisoned.to(device).bool()
            opt.zero_grad(set_to_none=True)
            h = model.features(x)
            logits = model.head(h)
            loss_ce = ce(logits, y)
            loss_compact = h.new_tensor(0.0)
            if ep >= args.warmup_epochs and poisoned.any() and (~poisoned).any():
                clean_center = h[~poisoned].detach().mean(0, keepdim=True)
                loss_compact = ((h[poisoned] - clean_center) ** 2).mean()
            loss = loss_ce + args.lambda_compact * loss_compact
            loss.backward()
            opt.step()
            last = {"ce": float(loss_ce.item()), "compact": float(loss_compact.item()), "loss": float(loss.item())}
        sched.step()
        if ep == 0 or (ep + 1) % 20 == 0:
            log(f"epoch {ep + 1}/{args.epochs} ce={last['ce']:.4f} compact={last['compact']:.4f} loss={last['loss']:.4f}")

    ckpt = out / "ckpt.pt"
    torch.save(model.state_dict(), ckpt)
    clean_acc, none_asr = eval_plain(model, clean_loader, trig_loader, device, args.target_label)

    H_fit, Y_fit = collect_features(model, fit_loader, device, max_n=args.n_fit)
    H_val, Y_val = collect_features(model, clean_loader, device)
    H_trig, _ = collect_features(model, trig_loader, device, exclude_target=args.target_label)
    mu, inv = fit_maha(H_fit)
    scores_val = maha_score(H_val, mu, inv)
    tau = float(np.quantile(scores_val, 1.0 - args.fpr))
    replacement = H_fit[Y_fit != args.target_label].mean(0)
    H_clean_edit, fire_clean = reset(H_val, mu, inv, tau, replacement, args.beta)
    H_trig_edit, fire_trig = reset(H_trig, mu, inv, tau, replacement, args.beta)
    W = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)
    pred_clean = classify(H_clean_edit, W, b)
    pred_trig = classify(H_trig_edit, W, b)
    tm = Y_val == args.target_label
    result = {
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "lambda_compact": args.lambda_compact,
        "poison_ratio": args.poison_ratio,
        "none_acc": float(clean_acc),
        "none_asr": float(none_asr),
        "ours_acc": float((pred_clean == Y_val).mean()),
        "ours_acc_target": float((pred_clean[tm] == Y_val[tm]).mean()) if tm.any() else 0.0,
        "ours_asr": float((pred_trig == args.target_label).mean()),
        "test_fpr": float(fire_clean.mean()),
        "trig_tpr": float(fire_trig.mean()),
        "n_fit": args.n_fit,
        "fpr": args.fpr,
        "beta": args.beta,
        "ckpt": str(ckpt),
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    with open(out / "e24_adaptive_result.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        w.writeheader()
        w.writerow(result)
    log(f"none_asr={result['none_asr']:.3f} ours_asr={result['ours_asr']:.3f} ours_acc={result['ours_acc']:.3f} fpr={result['test_fpr']:.3f} tpr={result['trig_tpr']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
