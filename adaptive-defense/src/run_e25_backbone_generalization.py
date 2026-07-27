"""E25: backbone generalization for InstantForget on CIFAR-10.

This experiment trains poisoned CIFAR-10 models with a non-ResNet backbone and evaluates
the same clean-only InstantForget protocol used in the main submission:
  - fit Mahalanobis shape on clean no-augmentation train features
  - calibrate tau on the even-index held-out test half
  - evaluate clean utility and triggered ASR on the odd-index held-out test half

The goal is not to introduce a new method. It closes the reviewer-facing gap that the
main benchmark is primarily ResNet-18.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import ModuleType
import importlib.util

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as tvm


T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc")
_pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg


def _load_t2(name: str):
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", T2_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


data_mod = _load_t2("data")
utils_mod = _load_t2("utils")
triggers_mod = _load_t2("triggers")


class FeatureModel(nn.Module):
    def features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CifarResNet18(FeatureModel):
    def __init__(self, num_classes: int, depth: int = 18):
        super().__init__()
        if depth == 18:
            base = tvm.resnet18(weights=None, num_classes=num_classes)
        elif depth == 34:
            base = tvm.resnet34(weights=None, num_classes=num_classes)
        else:
            raise ValueError(f"unsupported ResNet depth: {depth}")
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
            base.avgpool,
        )
        self.head = base.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class CifarVGG16BN(FeatureModel):
    def __init__(self, num_classes: int, variant: str = "vgg16_bn"):
        super().__init__()
        if variant == "vgg11_bn":
            base = tvm.vgg11_bn(weights=None)
        elif variant == "vgg16_bn":
            base = tvm.vgg16_bn(weights=None)
        else:
            raise ValueError(f"unsupported VGG variant: {variant}")
        self.backbone = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)))
        self.head = nn.Linear(512, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class CifarMobileNetV2(FeatureModel):
    def __init__(self, num_classes: int):
        super().__init__()
        base = tvm.mobilenet_v2(weights=None, num_classes=num_classes)
        # CIFAR images are small; avoid the ImageNet first-layer downsampling.
        base.features[0][0].stride = (1, 1)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = base.classifier[-1]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.backbone(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class CifarDenseNet121(FeatureModel):
    def __init__(self, num_classes: int):
        super().__init__()
        base = tvm.densenet121(weights=None, num_classes=num_classes)
        base.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.features.pool0 = nn.Identity()
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = base.classifier

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.backbone(x))
        return self.pool(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class CifarEfficientNetB0(FeatureModel):
    def __init__(self, num_classes: int):
        super().__init__()
        base = tvm.efficientnet_b0(weights=None, num_classes=num_classes)
        base.features[0][0].stride = (1, 1)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = base.classifier[-1]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.backbone(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class CifarShuffleNetV2(FeatureModel):
    def __init__(self, num_classes: int):
        super().__init__()
        base = tvm.shufflenet_v2_x1_0(weights=None, num_classes=num_classes)
        base.conv1[0].stride = (1, 1)
        base.maxpool = nn.Identity()
        self.stem = nn.Sequential(
            base.conv1,
            base.maxpool,
            base.stage2,
            base.stage3,
            base.stage4,
            base.conv5,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = base.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.stem(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(arch: str, num_classes: int) -> FeatureModel:
    if arch == "resnet18":
        return CifarResNet18(num_classes, depth=18)
    if arch == "resnet34":
        return CifarResNet18(num_classes, depth=34)
    if arch == "vgg11_bn":
        return CifarVGG16BN(num_classes, variant="vgg11_bn")
    if arch == "vgg16_bn":
        return CifarVGG16BN(num_classes, variant="vgg16_bn")
    if arch == "mobilenet_v2":
        return CifarMobileNetV2(num_classes)
    if arch == "densenet121":
        return CifarDenseNet121(num_classes)
    if arch == "efficientnet_b0":
        return CifarEfficientNetB0(num_classes)
    if arch == "shufflenet_v2":
        return CifarShuffleNetV2(num_classes)
    raise ValueError(f"unknown arch: {arch}")


def train_model(model, train_loader, args, device, log):
    opt = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(args.epochs):
        total = 0
        correct = 0
        last_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            total += y.numel()
            correct += int((logits.argmax(1) == y).sum().item())
        sched.step()
        if ep == 0 or (ep + 1) % args.log_every == 0 or ep + 1 == args.epochs:
            log(f"epoch {ep+1}/{args.epochs} loss={last_loss:.4f} train_acc={correct/max(total,1):.4f}")


@torch.no_grad()
def feats_labels(model, loader, device, max_n, indices=None):
    H, Y = [], []
    gi = 0
    n = 0
    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and n < max_n:
                H.append(hi)
                Y.append(yi)
                n += 1
            gi += 1
        if n >= max_n and indices is None:
            break
    return np.asarray(H, dtype=np.float64), np.asarray(Y)


@torch.no_grad()
def feats_triggered(model, loader, device, target_label, max_n, indices=None):
    H = []
    gi = 0
    n = 0
    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        yb = np.asarray(y)
        h = model.features(x).cpu().numpy()
        for hi, yi in zip(h, yb):
            keep = (indices is None) or (gi in indices)
            if keep and yi != target_label and n < max_n:
                H.append(hi)
                n += 1
            gi += 1
        if n >= max_n and indices is None:
            break
    return np.asarray(H, dtype=np.float64)


def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def classify(H, W, b):
    return (H @ W.T + b).argmax(1)


def evaluate_reset(H_clean, Y_clean, H_trig, W, b, target_label, mu, inv, tau, neutral, beta):
    clean_score = maha_score(H_clean, mu, inv)
    trig_score = maha_score(H_trig, mu, inv)
    Hc = H_clean.copy()
    Ht = H_trig.copy()
    clean_fire = clean_score > tau
    trig_fire = trig_score > tau
    Hc[clean_fire] = (1 - beta) * Hc[clean_fire] + beta * neutral
    Ht[trig_fire] = (1 - beta) * Ht[trig_fire] + beta * neutral
    pc = classify(Hc, W, b)
    pt = classify(Ht, W, b)
    target_mask = Y_clean == target_label
    return {
        "asr": float((pt == target_label).mean()),
        "acc": float((pc == Y_clean).mean()),
        "acc_target": float((pc[target_mask] == Y_clean[target_mask]).mean()) if target_mask.any() else 0.0,
        "test_fpr": float(clean_fire.mean()),
        "trig_tpr": float(trig_fire.mean()),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--arch",
        choices=[
            "resnet18",
            "resnet34",
            "vgg11_bn",
            "vgg16_bn",
            "mobilenet_v2",
            "densenet121",
            "efficientnet_b0",
            "shufflenet_v2",
        ],
        required=True,
    )
    p.add_argument("--trigger", choices=["badnets", "blended", "wanet", "sig"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--data_root", default=str(T2_ROOT / "data"))
    p.add_argument("--output_root", default="results-e25-backbone")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--poison_ratio", type=float, default=0.10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force_train", action="store_true")
    p.add_argument("--force_eval", action="store_true")
    p.add_argument("--log_every", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_name = f"{args.arch}_{args.trigger}_t{args.target_label}__{args.seed}"
    out_dir = Path(args.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.txt"
    log = lambda m: utils_mod.log_line(log_path, m)
    out_json = out_dir / "e25_backbone_result.json"
    ckpt = out_dir / "ckpt.pt"
    if out_json.exists() and not args.force_eval:
        log(f"[skip] {out_json}")
        return 0

    log(f"E25 arch={args.arch} trigger={args.trigger} seed={args.seed} target={args.target_label}")
    splits = data_mod.get_cifar10_splits(args.data_root, augment="standard")
    splits_na = data_mod.get_cifar10_splits(args.data_root, augment="none")
    trigger_fn = triggers_mod.build_trigger(args.trigger, {})

    model = build_model(args.arch, splits.num_classes).to(device)
    if ckpt.exists() and not args.force_train:
        log(f"[load] {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    else:
        n_train = len(splits.train_clean)
        n_poison = int(args.poison_ratio * n_train)
        rng = random.Random(args.seed)
        poison_indices = set(rng.sample(range(n_train), n_poison))
        poisoned = triggers_mod.apply_pixel_trigger(
            splits.train_poison_pool,
            trigger_fn,
            poison_indices,
            args.target_label,
            train_aug=True,
        )
        train_loader = data_mod.make_loader(poisoned, args.batch_size, True, args.num_workers)
        log(f"training epochs={args.epochs} poison={n_poison}/{n_train} device={device}")
        train_model(model, train_loader, args, device, log)
        torch.save(model.state_dict(), ckpt)
        log(f"saved {ckpt}")

    W = model.head.weight.detach().cpu().numpy().astype(np.float64)
    b = model.head.bias.detach().cpu().numpy().astype(np.float64)

    fit_loader = data_mod.make_loader(splits_na.train_clean, args.batch_size, False, args.num_workers)
    H_fit, Y_fit = feats_labels(model, fit_loader, device, args.n_fit)
    mu, inv = maha_fit(H_fit)
    neutral_pool = H_fit[Y_fit != args.target_label]
    if len(neutral_pool) == 0:
        raise RuntimeError("no non-target fit features available for neutral reset")
    neutral = neutral_pool.mean(0)

    test_loader = data_mod.make_loader(splits_na.test_clean, args.batch_size, False, args.num_workers)
    n_test = len(splits_na.test_clean)
    val_idx = set(range(0, n_test, 2))
    test_idx = set(range(1, n_test, 2))
    H_val, _ = feats_labels(model, test_loader, device, n_test, indices=val_idx)
    H_test, Y_test = feats_labels(model, test_loader, device, n_test, indices=test_idx)
    tau = float(np.quantile(maha_score(H_val, mu, inv), 1 - args.fpr))

    trig_all = triggers_mod.apply_pixel_trigger_all(splits_na.test_clean, trigger_fn, args.target_label)
    trig_loader = data_mod.make_loader(trig_all, args.batch_size, False, args.num_workers)
    H_trig = feats_triggered(model, trig_loader, device, args.target_label, n_test, indices=test_idx)

    none_pred = classify(H_trig, W, b)
    clean_pred = classify(H_test, W, b)
    target_mask = Y_test == args.target_label
    none = {
        "asr": float((none_pred == args.target_label).mean()),
        "acc": float((clean_pred == Y_test).mean()),
        "acc_target": float((clean_pred[target_mask] == Y_test[target_mask]).mean()) if target_mask.any() else 0.0,
    }
    ours = evaluate_reset(
        H_test, Y_test, H_trig, W, b, args.target_label, mu, inv, tau, neutral, args.beta
    )
    result = {
        "arch": args.arch,
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "n_fit": args.n_fit,
        "fpr_target": args.fpr,
        "beta": args.beta,
        "tau": tau,
        "none": none,
        "ours": ours,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    log(
        f"none_asr={none['asr']:.3f} ours_asr={ours['asr']:.3f} "
        f"ours_acc={ours['acc']:.3f} accT={ours['acc_target']:.3f} "
        f"fpr={ours['test_fpr']:.3f} tpr={ours['trig_tpr']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
