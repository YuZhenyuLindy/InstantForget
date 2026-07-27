"""E28: scale-up of InstantForget to Tiny-ImageNet with larger CNN and ViT backbones.

Motivation (reviewer-facing): the main benchmark is CIFAR-10 + ResNet-18. Top security
venues expect at least one larger dataset and a non-CNN (transformer) backbone. This
runner closes that gap while keeping the exact clean-only InstantForget protocol used
everywhere else in the paper:

  1. fit Mahalanobis shape (mu, Sigma) on clean, no-augmentation train features
  2. calibrate tau on an even-index held-out clean test half (clean FPR = q)
  3. evaluate clean utility + triggered ASR on the odd-index held-out test half
  4. flagged features are moved toward the clean non-target mean (neutral reset)

Nothing about the method changes. Only the dataset scale and backbone family change.

Datasets
  Tiny-ImageNet-200 arranged as ImageFolder (run scripts/prepare_tinyimagenet.py first):
    <data_root>/train/<wnid>/*.JPEG
    <data_root>/test/<wnid>/*.JPEG
  Any other ImageFolder dataset (ImageNet-100, Imagenette, full ImageNet-1k) works too:
  point --data_root at a dir with train/ and test/ subfolders.

Backbones (--arch)
  resnet18    small-image stem, trained from scratch          (feat dim 512,  img 64)
  resnet50    small-image stem, trained from scratch          (feat dim 2048, img 64)
  vit_small   ViT-S/8 @64px, trained from scratch             (feat dim 384,  img 64)
  vit_b16     ImageNet-pretrained ViT-B/16, fine-tuned @224   (feat dim 768,  img 224)
              (opt-in --pretrained; the only backbone that uses external weights)

Triggers (--trigger): badnets, blended, wanet, sig  (all resolution-aware, [0,1] space)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Per-backbone native input resolution; overridable with --img_size.
DEFAULT_IMG_SIZE = {"resnet18": 64, "resnet50": 64, "vit_small": 64, "vit_b16": 224}


# ---------------------------------------------------------------------------
# Logging / io helpers (kept local so the runner is self-contained like E22/E25)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_line(path: Path, msg: str) -> None:
    with open(path, "a") as f:
        f.write(msg.rstrip() + "\n")
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Dataset (path-based ImageFolder, resolution-agnostic)


def collect_imagefolder(root: Path, seed: int) -> tuple[list, list, list]:
    """Return (train_samples, test_samples, classes) as (path, label) lists.

    Prefers explicit train/ and test/ subfolders; otherwise makes a stratified
    80/20 split from a flat ImageFolder.
    """
    root = Path(root).expanduser()
    train_root, test_root = root / "train", root / "test"
    if train_root.exists() and test_root.exists():
        train_ds = torchvision.datasets.ImageFolder(train_root)
        test_ds = torchvision.datasets.ImageFolder(test_root)
        return train_ds.samples, test_ds.samples, train_ds.classes

    full = torchvision.datasets.ImageFolder(root)
    by_class: dict[int, list] = {}
    for s in full.samples:
        by_class.setdefault(s[1], []).append(s)
    train, test = [], []
    rng = random.Random(seed)
    for _, samples in sorted(by_class.items()):
        samples = list(samples)
        rng.shuffle(samples)
        n_test = max(1, int(0.2 * len(samples)))
        test.extend(samples[:n_test])
        train.extend(samples[n_test:])
    return train, test, full.classes


def pretrigger_transform(img_size: int, train: bool) -> Callable:
    """PIL -> [0,1] CHW tensor. Trigger is injected AFTER this, BEFORE normalize."""
    if train:
        aug = [T.RandomResizedCrop(img_size, scale=(0.6, 1.0)), T.RandomHorizontalFlip()]
    else:
        aug = [T.Resize((img_size, img_size))]
    return T.Compose([*aug, T.ToTensor()])


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


class PoisonedImageDataset(Dataset):
    def __init__(self, samples, transform_pre, trigger_fn, poison_indices, target_label):
        self.samples = samples
        self.transform_pre = transform_pre
        self.trigger_fn = trigger_fn
        self.poison_indices = poison_indices
        self.target_label = target_label

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        x = self.transform_pre(Image.open(path).convert("RGB"))
        if idx in self.poison_indices:
            x = self.trigger_fn(x)
            y = self.target_label
        return normalize(x), int(y)


class TriggeredImageDataset(Dataset):
    """Every sample triggered; original label kept for ASR-with-exclusion."""

    def __init__(self, samples, transform_pre, trigger_fn):
        self.samples = samples
        self.transform_pre = transform_pre
        self.trigger_fn = trigger_fn

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        x = self.transform_pre(Image.open(path).convert("RGB"))
        return normalize(self.trigger_fn(x)), int(y)


def stratified_indices(labels, ratio, seed) -> set[int]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    keep: set[int] = set()
    for _, idxs in by_class.items():
        n = max(1, int(round(ratio * len(idxs))))
        keep.update(rng.sample(idxs, min(n, len(idxs))))
    return keep


# ---------------------------------------------------------------------------
# Triggers (resolution-aware; operate on [0,1] CHW, mirror T2 semantics)


def build_trigger(kind: str, img_size: int, seed: int) -> Callable[[torch.Tensor], torch.Tensor]:
    if kind == "badnets":
        p = max(3, img_size // 12)  # proportional patch; 5px on CIFAR32 -> ~5px on TIN64

        def fn(x):
            out = x.clone()
            out[:, :p, :p] = 1.0
            return out
        return fn

    if kind == "blended":
        rng = np.random.default_rng(seed)
        pattern = torch.from_numpy(rng.uniform(0, 1, size=(3, img_size, img_size)).astype(np.float32))

        def fn(x):
            return ((1 - 0.2) * x + 0.2 * pattern).clamp_(0.0, 1.0)
        return fn

    if kind == "wanet":
        k, s = 4, 0.5
        rng = np.random.default_rng(seed)
        ctrl = torch.from_numpy(rng.uniform(-1, 1, size=(1, 2, k, k)).astype(np.float32))
        ctrl = ctrl / ctrl.abs().mean()
        up = F.interpolate(ctrl, size=(img_size, img_size), mode="bicubic", align_corners=True)
        noise_grid = up.permute(0, 2, 3, 1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, img_size), torch.linspace(-1, 1, img_size), indexing="ij"
        )
        identity = torch.stack([xx, yy], dim=-1).unsqueeze(0)
        warp = (identity + s * noise_grid / k).clamp_(-1, 1)

        def fn(x):
            out = F.grid_sample(x.unsqueeze(0), warp, mode="bilinear",
                                padding_mode="border", align_corners=True)
            return out.squeeze(0).clamp_(0.0, 1.0)
        return fn

    if kind == "sig":
        freq, magnitude = 6, 20

        def fn(x):
            _, H, W = x.shape
            j = torch.arange(W).float()
            sig = (magnitude / 255.0) * torch.sin(2 * torch.pi * j * freq / W)
            return (x + sig.view(1, 1, W)).clamp_(0.0, 1.0)
        return fn

    raise ValueError(f"unknown trigger: {kind}")


# ---------------------------------------------------------------------------
# Backbones. Each exposes .features(x) (penultimate) and a linear .head.


class CifarStemResNet(nn.Module):
    """ResNet-18/50 with the standard small-image stem (3x3 conv, no maxpool)."""

    def __init__(self, num_classes: int, depth: int):
        super().__init__()
        if depth == 18:
            base = torchvision.models.resnet18(weights=None, num_classes=num_classes)
        elif depth == 50:
            base = torchvision.models.resnet50(weights=None, num_classes=num_classes)
        else:
            raise ValueError(f"unsupported ResNet depth: {depth}")
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool,
        )
        self.head = base.fc

    def features(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


class ViTFeatureModel(nn.Module):
    """Wraps a torchvision VisionTransformer, exposing the class-token feature.

    Reuses the base module's own _process_input / class_token / encoder so the
    feature is exactly the pre-head representation. The head is a single Linear
    so the neutral reset can edit the penultimate feature and re-apply the head.
    """

    def __init__(self, base: torchvision.models.VisionTransformer, num_classes: int):
        super().__init__()
        self.vit = base
        hidden = base.hidden_dim
        self.head = nn.Linear(hidden, num_classes)
        self.vit.heads = nn.Identity()  # route classification through self.head

    def features(self, x):
        v = self.vit
        h = v._process_input(x)
        n = h.shape[0]
        cls = v.class_token.expand(n, -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = v.encoder(h)
        return h[:, 0]

    def forward(self, x):
        return self.head(self.features(x))


def build_vit_small(num_classes: int, img_size: int) -> ViTFeatureModel:
    base = torchvision.models.VisionTransformer(
        image_size=img_size,
        patch_size=8,
        num_layers=12,
        num_heads=6,
        hidden_dim=384,
        mlp_dim=1536,
        num_classes=num_classes,
    )
    return ViTFeatureModel(base, num_classes)


def build_vit_b16(num_classes: int, pretrained: bool) -> ViTFeatureModel:
    weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    base = torchvision.models.vit_b_16(weights=weights)
    return ViTFeatureModel(base, num_classes)


def build_model(arch: str, num_classes: int, img_size: int, pretrained: bool) -> nn.Module:
    if arch == "resnet18":
        return CifarStemResNet(num_classes, depth=18)
    if arch == "resnet50":
        return CifarStemResNet(num_classes, depth=50)
    if arch == "vit_small":
        return build_vit_small(num_classes, img_size)
    if arch == "vit_b16":
        return build_vit_b16(num_classes, pretrained)
    raise ValueError(f"unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Training


def train_model(model, loader, args, device, log) -> None:
    if args.arch == "vit_b16" and args.pretrained:
        # fine-tuning a pretrained transformer: AdamW + small LR is far more stable than SGD
        opt = optim.AdamW(model.parameters(), lr=args.lr_ft, weight_decay=0.05)
    elif args.arch.startswith("vit"):
        opt = optim.AdamW(model.parameters(), lr=args.lr_vit, weight_decay=0.05)
    else:
        opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1 if args.arch.startswith("vit") else 0.0)
    model.train()
    for ep in range(args.epochs):
        total = correct = 0
        last = 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            last = float(loss.item())
            total += y.numel()
            correct += int((logits.argmax(1) == y).sum().item())
        sched.step()
        if ep == 0 or (ep + 1) % args.log_every == 0 or ep + 1 == args.epochs:
            log(f"epoch {ep+1}/{args.epochs} loss={last:.4f} train_acc={correct/max(total,1):.4f}")


# ---------------------------------------------------------------------------
# InstantForget: Mahalanobis gate + neutral non-target reset


@torch.no_grad()
def collect_features(model, loader, device, max_n=None):
    H, Y = [], []
    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        H.append(model.features(x).detach().cpu().numpy())
        Y.append(np.asarray(y))
        if max_n is not None and sum(len(a) for a in Y) >= max_n:
            break
    H = np.concatenate(H, 0).astype(np.float64)
    Y = np.concatenate(Y, 0)
    if max_n is not None:
        H, Y = H[:max_n], Y[:max_n]
    return H, Y


@torch.no_grad()
def collect_trigger_features(model, loader, device, target_label):
    H, Y = [], []
    model.eval()
    for x, y in loader:
        keep = y != target_label
        if keep.sum() == 0:
            continue
        x = x[keep].to(device, non_blocking=True)
        H.append(model.features(x).detach().cpu().numpy())
        Y.append(np.asarray(y[keep]))
    return np.concatenate(H, 0).astype(np.float64), np.concatenate(Y, 0)


def maha_fit(H):
    mu = H.mean(0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H, mu, inv):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


@torch.no_grad()
def predict_from_features(model, H, device, batch_size):
    model.eval()
    preds = []
    for s in range(0, len(H), batch_size):
        h = torch.from_numpy(H[s:s + batch_size]).float().to(device)
        preds.append(model.head(h).argmax(1).detach().cpu().numpy())
    return np.concatenate(preds, 0)


def reset_features(H, mu, inv, tau, neutral, beta):
    score = maha_score(H, mu, inv)
    fire = score > tau
    out = H.copy()
    out[fire] = (1.0 - beta) * out[fire] + beta * neutral[None, :]
    return out, fire


def evaluate_reset(H_clean, Y_clean, H_trig, model, device, bs, target, mu, inv, tau, neutral, beta):
    Hc, fire_c = reset_features(H_clean, mu, inv, tau, neutral, beta)
    Ht, fire_t = reset_features(H_trig, mu, inv, tau, neutral, beta)
    pc = predict_from_features(model, Hc, device, bs)
    pt = predict_from_features(model, Ht, device, bs)
    tm = Y_clean == target
    return {
        "asr": float((pt == target).mean()),
        "acc": float((pc == Y_clean).mean()),
        "acc_target": float((pc[tm] == Y_clean[tm]).mean()) if tm.any() else 0.0,
        "test_fpr": float(fire_c.mean()),
        "trig_tpr": float(fire_t.mean()),
    }


# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=["resnet18", "resnet50", "vit_small", "vit_b16"])
    p.add_argument("--trigger", required=True, choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--data_root", required=True, help="ImageFolder root with train/ and test/")
    p.add_argument("--output_root", default="results-e28-scale")
    p.add_argument("--dataset_tag", default="tinyimagenet")
    p.add_argument("--img_size", type=int, default=0, help="0 = backbone default")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.1, help="SGD LR for CNNs")
    p.add_argument("--lr_vit", type=float, default=3e-4, help="AdamW LR for from-scratch ViT")
    p.add_argument("--lr_ft", type=float, default=1e-4, help="AdamW LR for pretrained ViT fine-tune")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--poison_ratio", type=float, default=0.10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--n_fit", type=int, default=4000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--pretrained", action="store_true", help="vit_b16 only: init from ImageNet weights")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force_train", action="store_true")
    p.add_argument("--force_eval", action="store_true")
    p.add_argument("--log_every", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    img_size = args.img_size or DEFAULT_IMG_SIZE[args.arch]

    # Fail fast on misconfigured backbone/resolution before any training happens.
    if args.arch == "vit_b16" and img_size != 224:
        raise SystemExit(
            f"vit_b16 uses fixed 224px weights but img_size={img_size}. "
            f"Run vit_b16 with --img_size 224 (or IMG_SIZE=224 in the shell)."
        )
    if args.arch == "vit_small" and img_size % 8 != 0:
        raise SystemExit(f"vit_small needs img_size divisible by patch_size 8; got {img_size}.")

    run_name = f"{args.dataset_tag}_{args.arch}_{args.trigger}_t{args.target_label}__{args.seed}"
    out_dir = Path(args.output_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda m: log_line(out_dir / "log.txt", m)
    out_json = out_dir / "e28_result.json"
    out_csv = out_dir / "e28_result.csv"
    ckpt = out_dir / "ckpt.pt"
    if out_json.exists() and out_csv.exists() and not args.force_eval:
        log(f"[skip] {out_json}")
        return 0

    if args.arch == "vit_b16" and not args.pretrained:
        log("[warn] vit_b16 without --pretrained trains a 224px ViT-B from scratch; "
            "this is slow and usually underperforms. Add --pretrained.")

    log(f"E28 arch={args.arch} trigger={args.trigger} seed={args.seed} "
        f"img_size={img_size} data_root={args.data_root}")
    train_samples, test_samples, classes = collect_imagefolder(Path(args.data_root), args.seed)
    num_classes = len(classes)
    if args.target_label >= num_classes:
        raise ValueError(f"target_label={args.target_label} >= num_classes={num_classes}")
    log(f"num_classes={num_classes} train={len(train_samples)} test={len(test_samples)}")

    trigger_fn = build_trigger(args.trigger, img_size, args.seed)
    labels = [y for _, y in train_samples]
    poison = stratified_indices(labels, args.poison_ratio, args.seed)

    tr_pre = pretrigger_transform(img_size, train=True)
    ev_pre = pretrigger_transform(img_size, train=False)
    train_ds = PoisonedImageDataset(train_samples, tr_pre, trigger_fn, poison, args.target_label)
    fit_ds = PoisonedImageDataset(train_samples, ev_pre, None, set(), args.target_label)
    clean_test = PoisonedImageDataset(test_samples, ev_pre, None, set(), args.target_label)
    trig_test = TriggeredImageDataset(test_samples, ev_pre, trigger_fn)

    model = build_model(args.arch, num_classes, img_size, args.pretrained).to(device)

    if ckpt.exists() and not args.force_train:
        log(f"[load] {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    else:
        train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=True)
        log(f"training epochs={args.epochs} poison={len(poison)}/{len(train_samples)} device={device}")
        train_model(model, train_loader, args, device, log)
        torch.save(model.state_dict(), ckpt)
        log(f"saved {ckpt}")

    # even/odd split of the clean test set: even = calibration, odd = held-out eval
    n_test = len(clean_test)
    val_idx = list(range(0, n_test, 2))
    test_idx = list(range(1, n_test, 2))
    fit_loader = DataLoader(fit_ds, args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(Subset(clean_test, val_idx), args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(Subset(clean_test, test_idx), args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    trig_loader = DataLoader(Subset(trig_test, test_idx), args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    max_fit = min(args.n_fit, len(fit_ds))
    H_fit, Y_fit = collect_features(model, fit_loader, device, max_fit)
    mu, inv = maha_fit(H_fit)
    neutral_pool = H_fit[Y_fit != args.target_label]
    if len(neutral_pool) == 0:
        raise RuntimeError("no non-target fit features available for neutral reset")
    neutral = neutral_pool.mean(0)

    H_val, _ = collect_features(model, val_loader, device)
    H_test, Y_test = collect_features(model, test_loader, device)
    H_trig, _ = collect_trigger_features(model, trig_loader, device, args.target_label)
    tau = float(np.quantile(maha_score(H_val, mu, inv), 1.0 - args.fpr))

    none_pred = predict_from_features(model, H_trig, device, args.batch_size)
    clean_pred = predict_from_features(model, H_test, device, args.batch_size)
    tm = Y_test == args.target_label
    none = {
        "asr": float((none_pred == args.target_label).mean()),
        "acc": float((clean_pred == Y_test).mean()),
        "acc_target": float((clean_pred[tm] == Y_test[tm]).mean()) if tm.any() else 0.0,
    }
    ours = evaluate_reset(H_test, Y_test, H_trig, model, device, args.batch_size,
                          args.target_label, mu, inv, tau, neutral, args.beta)

    result = {
        "dataset": args.dataset_tag,
        "arch": args.arch,
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "num_classes": num_classes,
        "img_size": img_size,
        "pretrained": bool(args.pretrained and args.arch == "vit_b16"),
        "n_fit": int(max_fit),
        "fpr_target": args.fpr,
        "beta": args.beta,
        "tau": tau,
        "none": none,
        "ours": ours,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    flat = {
        "dataset": args.dataset_tag, "arch": args.arch, "trigger": args.trigger, "seed": args.seed,
        "none_asr": none["asr"], "asr": ours["asr"], "acc": ours["acc"],
        "acc_target": ours["acc_target"], "test_fpr": ours["test_fpr"], "trig_tpr": ours["trig_tpr"],
    }
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat.keys()))
        w.writeheader()
        w.writerow(flat)
    log(f"none_asr={none['asr']:.3f} ours_asr={ours['asr']:.3f} ours_acc={ours['acc']:.3f} "
        f"accT={ours['acc_target']:.3f} fpr={ours['test_fpr']:.3f} tpr={ours['trig_tpr']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
