"""E22: cross-domain InstantForget evaluation.

This runner adds non-CIFAR domains without touching the stable E20 CIFAR-10 code:
  - ModelNet10/40 from official .off folders.
  - Brain MRI datasets arranged as ImageFolder.
  - COVID-19 Radiography datasets arranged as ImageFolder.

The script trains a poisoned model if no checkpoint exists, then evaluates the same
clean-only Mahalanobis gate + neutral non-target reset used by E20.

ImageFolder layouts supported:
  root/train/<class>/* and root/test/<class>/*
  root/<class>/*  (the script creates a stratified train/test split)
  COVID-19_Radiography_Dataset/<class>/images/*

ModelNet layouts supported:
  root/<class>/train/*.off and root/<class>/test/*.off
  root/ModelNet10/<class>/train/*.off is auto-detected when archives add a nesting level
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from dataclasses import dataclass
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


IMAGE_DATASETS = {"brain_mri", "covid_radiography"}
MODELNET_DATASETS = {"modelnet10", "modelnet40"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(obj, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def log_line(path: Path, msg: str) -> None:
    with open(path, "a") as f:
        f.write(msg.rstrip() + "\n")
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Image datasets and triggers


def image_transform(img_size: int, train: bool) -> Callable:
    aug = []
    if train:
        aug += [T.RandomResizedCrop(img_size, scale=(0.85, 1.0)), T.RandomHorizontalFlip()]
    else:
        aug += [T.Resize((img_size, img_size))]
    return T.Compose([
        *aug,
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def image_pretrigger_transform(img_size: int, train: bool) -> Callable:
    aug = []
    if train:
        aug += [T.RandomResizedCrop(img_size, scale=(0.85, 1.0)), T.RandomHorizontalFlip()]
    else:
        aug += [T.Resize((img_size, img_size))]
    return T.Compose([*aug, T.Grayscale(num_output_channels=3), T.ToTensor()])


def normalize_image(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


def image_trigger(kind: str, img_size: int, seed: int) -> Callable[[torch.Tensor], torch.Tensor]:
    if kind == "badnets":
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            p = max(4, img_size // 12)
            out[:, :p, :p] = 1.0
            return out
        return fn
    if kind == "blended":
        rng = np.random.default_rng(seed)
        pattern = torch.tensor(rng.uniform(0, 1, size=(3, img_size, img_size)).astype(np.float32))
        def fn(x: torch.Tensor) -> torch.Tensor:
            return ((0.8 * x) + (0.2 * pattern)).clamp(0.0, 1.0)
        return fn
    raise ValueError(f"unsupported image trigger: {kind}")


class PoisonedImageDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, int]],
        transform_pre: Callable,
        trigger_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        poison_indices: set[int],
        target_label: int,
    ):
        self.samples = samples
        self.transform_pre = transform_pre
        self.trigger_fn = trigger_fn
        self.poison_indices = poison_indices
        self.target_label = target_label

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x = self.transform_pre(img)
        if idx in self.poison_indices:
            x = self.trigger_fn(x)
            y = self.target_label
        return normalize_image(x), int(y)


class TriggeredImageDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform_pre: Callable, trigger_fn: Callable[[torch.Tensor], torch.Tensor]):
        self.samples = samples
        self.transform_pre = transform_pre
        self.trigger_fn = trigger_fn

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x = self.transform_pre(img)
        return normalize_image(self.trigger_fn(x)), int(y)


def _has_images(path: Path) -> bool:
    if not path.exists():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in path.rglob("*"))


def _direct_image_files(path: Path) -> list[Path]:
    if not path.exists() or not path.is_dir():
        return []
    return [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def _covid_label_from_filename(path: Path) -> str:
    stem = path.stem
    known = [
        ("lung_opacity", "Lung_Opacity"),
        ("lung opacity", "Lung_Opacity"),
        ("viral pneumonia", "Viral Pneumonia"),
        ("viral_pneumonia", "Viral Pneumonia"),
        ("covid", "COVID"),
        ("normal", "Normal"),
    ]
    low = stem.lower().replace("-", " ").replace("_", " ")
    for key, label in known:
        if low.startswith(key.replace("_", " ")):
            return label
    label = re.sub(r"[\s_-]*\(?\d+\)?$", "", stem).strip()
    label = re.sub(r"[\s_-]+", "_", label)
    return label


def collect_flat_covid_images(root: Path) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[str]] | None:
    image_dir = root / "images"
    imgs = sorted(_direct_image_files(image_dir))
    if not imgs:
        return None
    by_class: dict[str, list[str]] = {}
    for p in imgs:
        label = _covid_label_from_filename(p)
        by_class.setdefault(label, []).append(str(p))
    by_class = {k: v for k, v in by_class.items() if v}
    if len(by_class) < 2:
        return None
    classes = sorted(by_class)
    train, test = [], []
    rng = random.Random(0)
    for label, cls in enumerate(classes):
        samples = [(p, label) for p in by_class[cls]]
        rng.shuffle(samples)
        n_test = max(1, int(0.2 * len(samples)))
        test.extend(samples[:n_test])
        train.extend(samples[n_test:])
    return train, test, classes


def _covid_layout_score(path: Path) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    score = 0
    for child in path.iterdir():
        if child.is_dir() and _has_images(child / "images"):
            score += 1
    return score


def resolve_image_root(root: Path, dataset: str) -> Path:
    """Find the actual image-folder root inside common Kaggle extraction layouts."""
    root = root.expanduser()
    candidates = [root]
    if dataset == "covid_radiography":
        candidates += [
            root / "COVID-19_Radiography_Dataset",
            root / "COVID-19 Radiography Database",
        ]
        if root.exists():
            recursive = [p for p in root.rglob("*") if p.is_dir()]
            scored = sorted(
                [(p, _covid_layout_score(p)) for p in recursive],
                key=lambda x: (-x[1], len(x[0].parts)),
            )
            candidates += [p for p, score in scored if score >= 2]
    candidates += [p for p in sorted(root.iterdir()) if p.is_dir()] if root.exists() else []
    for cand in candidates:
        if (cand / "train").exists() and (cand / "test").exists():
            return cand
        class_dirs = [p for p in cand.iterdir() if p.is_dir()] if cand.exists() else []
        n_image_classes = 0
        for cls_dir in class_dirs:
            img_dir = cls_dir / "images"
            if _has_images(img_dir) or _has_images(cls_dir):
                n_image_classes += 1
        if n_image_classes >= 2:
            return cand
    return root


def collect_covid_samples(root: Path) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[str]]:
    """COVID-19 Radiography stores class images under <class>/images and masks under
    <class>/masks. ImageFolder would accidentally include masks, so collect images
    explicitly.
    """
    root = resolve_image_root(root, "covid_radiography")
    class_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and _has_images(p / "images")]
    image_subdirs = [
        p for p in root.rglob("images")
        if p.is_dir() and _direct_image_files(p) and p.parent.name.lower() not in {"images", "masks"}
    ]
    if len(class_dirs) < 2 and image_subdirs:
        by_parent: dict[Path, list[Path]] = {}
        for img_dir in image_subdirs:
            class_dir = img_dir.parent
            by_parent.setdefault(class_dir.parent, []).append(class_dir)
        groups = [
            (parent, sorted(set(dirs)), sum(len(_direct_image_files(d / "images")) for d in set(dirs)))
            for parent, dirs in by_parent.items()
            if len(set(dirs)) >= 2
        ]
        if groups:
            _, class_dirs, _ = max(groups, key=lambda x: (len(x[1]), x[2]))
            root = class_dirs[0].parent
    if len(class_dirs) < 2:
        direct_groups = []
        for cand in [root] + [p for p in root.rglob("*") if p.is_dir()]:
            dirs = [
                p for p in cand.iterdir() if p.is_dir()
                and p.name.lower() not in {"images", "masks"}
                and _direct_image_files(p)
            ]
            if len(dirs) >= 2:
                direct_groups.append((cand, sorted(dirs), sum(len(_direct_image_files(d)) for d in dirs)))
        if direct_groups:
            _, class_dirs, _ = max(direct_groups, key=lambda x: (len(x[1]), x[2]))
            root = class_dirs[0].parent
    if len(class_dirs) < 2:
        flat = collect_flat_covid_images(root)
        if flat is not None:
            return flat
        hints = []
        if root.exists():
            for p in root.rglob("*"):
                if p.is_dir() and (_direct_image_files(p) or _direct_image_files(p / "images")):
                    hints.append(str(p))
                if len(hints) >= 12:
                    break
        raise FileNotFoundError(
            "could not find COVID radiography class folders. Expected a layout like "
            "<root>/<class>/images/*.png with at least two classes; got root="
            f"{root}. Candidate image folders: {hints}"
        )
    classes = [p.name for p in class_dirs]
    if set(classes) <= {"images", "masks"}:
        raise RuntimeError(
            "COVID root resolved to an image/mask folder instead of disease-class folders. "
            f"Please pass the parent directory containing class folders; resolved root={root}"
        )
    all_by_class = []
    for label, cls_dir in enumerate(class_dirs):
        image_dir = cls_dir / "images"
        if image_dir.exists():
            imgs = sorted(str(p) for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        else:
            imgs = sorted(str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        all_by_class.append([(p, label) for p in imgs])
    train, test = [], []
    rng = random.Random(0)
    for samples in all_by_class:
        samples = list(samples)
        rng.shuffle(samples)
        n_test = max(1, int(0.2 * len(samples)))
        test.extend(samples[:n_test])
        train.extend(samples[n_test:])
    return train, test, classes


def collect_imagefolder_samples(root: Path, dataset: str = "generic") -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[str]]:
    root = resolve_image_root(root, dataset)
    train_root = root / "train"
    test_root = root / "test"
    if train_root.exists() and test_root.exists():
        train_ds = torchvision.datasets.ImageFolder(train_root)
        test_ds = torchvision.datasets.ImageFolder(test_root)
        classes = train_ds.classes
        return train_ds.samples, test_ds.samples, classes

    full = torchvision.datasets.ImageFolder(root)
    by_class: dict[int, list[tuple[str, int]]] = {}
    for sample in full.samples:
        by_class.setdefault(sample[1], []).append(sample)
    train, test = [], []
    rng = random.Random(0)
    for _, samples in sorted(by_class.items()):
        samples = list(samples)
        rng.shuffle(samples)
        n_test = max(1, int(0.2 * len(samples)))
        test.extend(samples[:n_test])
        train.extend(samples[n_test:])
    return train, test, full.classes


# ---------------------------------------------------------------------------
# ModelNet dataset and triggers


def read_off(path: Path) -> np.ndarray:
    with open(path) as f:
        first = f.readline().strip()
        if first != "OFF":
            if first.startswith("OFF"):
                counts = first[3:].strip()
            else:
                raise ValueError(f"not an OFF file: {path}")
        else:
            counts = f.readline().strip()
        while counts.startswith("#") or not counts:
            counts = f.readline().strip()
        n_vertices = int(counts.split()[0])
        verts = []
        for _ in range(n_vertices):
            verts.append([float(v) for v in f.readline().split()[:3]])
    return np.asarray(verts, dtype=np.float32)


def sample_points(points: np.ndarray, n_points: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) >= n_points:
        idx = rng.choice(len(points), n_points, replace=False)
    else:
        idx = rng.choice(len(points), n_points, replace=True)
    pts = points[idx].astype(np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 0:
        pts = pts / scale
    return pts


def point_trigger(kind: str, n_points: int, seed: int) -> Callable[[torch.Tensor], torch.Tensor]:
    if kind in {"badnets", "point_patch"}:
        rng = np.random.default_rng(seed)
        patch = torch.tensor(rng.normal(loc=0.75, scale=0.03, size=(max(16, n_points // 64), 3)).astype(np.float32))
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            m = min(len(patch), out.shape[0])
            out[:m] = patch[:m]
            return out.clamp(-1.0, 1.0)
        return fn
    if kind in {"blended", "point_blend"}:
        delta = torch.tensor([0.08, -0.05, 0.06], dtype=torch.float32)
        def fn(x: torch.Tensor) -> torch.Tensor:
            return (x + delta).clamp(-1.0, 1.0)
        return fn
    raise ValueError(f"unsupported ModelNet trigger: {kind}")


class ModelNetDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        n_points: int,
        seed: int,
        trigger_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        poison_indices: set[int] | None = None,
        target_label: int | None = None,
    ):
        root = resolve_modelnet_root(root, split)
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.files: list[tuple[Path, int]] = []
        for cls in classes:
            split_dir = root / cls / split
            if not split_dir.exists():
                continue
            for p in sorted(split_dir.glob("*.off")):
                self.files.append((p, self.class_to_idx[cls]))
        if not self.files:
            raise FileNotFoundError(f"no ModelNet .off files found under {root}/*/{split}")
        self.n_points = n_points
        self.seed = seed
        self.trigger_fn = trigger_fn
        self.poison_indices = poison_indices or set()
        self.target_label = target_label

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path, y = self.files[idx]
        rng = np.random.default_rng(self.seed + idx)
        pts = torch.from_numpy(sample_points(read_off(path), self.n_points, rng))
        if idx in self.poison_indices:
            pts = self.trigger_fn(pts)
            y = self.target_label
        return pts, int(y)


def resolve_modelnet_root(root: Path, split: str = "train") -> Path:
    """Handle official archive layouts such as ModelNet10/ModelNet10/<class>/train."""
    root = root.expanduser()
    if any(root.glob(f"*/{split}/*.off")):
        return root
    candidates = []
    if root.exists():
        candidates += [p for p in root.rglob("*") if p.is_dir()]
    for cand in candidates:
        if any(cand.glob(f"*/{split}/*.off")):
            return cand
    return root


class TriggeredModelNetDataset(Dataset):
    def __init__(self, base: ModelNetDataset, trigger_fn: Callable[[torch.Tensor], torch.Tensor]):
        self.base = base
        self.trigger_fn = trigger_fn

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        pts, y = self.base[idx]
        return self.trigger_fn(pts), int(y)


# ---------------------------------------------------------------------------
# Models


class ImageResNet18(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = torchvision.models.resnet18(weights=weights)
        base.fc = nn.Linear(base.fc.in_features, num_classes)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.head = base.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class PointNetSmall(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        h = self.mlp(x)
        return h.max(dim=2).values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# ---------------------------------------------------------------------------
# Training and InstantForget evaluation


@torch.no_grad()
def collect_features(model, loader, device, max_n: int | None = None):
    H, Y = [], []
    model.eval()
    for x, y in loader:
        x = x.to(device)
        h = model.features(x).detach().cpu().numpy()
        H.append(h)
        Y.append(np.asarray(y))
        if max_n is not None and sum(len(a) for a in Y) >= max_n:
            break
    H = np.concatenate(H, axis=0)
    Y = np.concatenate(Y, axis=0)
    if max_n is not None:
        H, Y = H[:max_n], Y[:max_n]
    return H.astype(np.float64), Y


@torch.no_grad()
def collect_trigger_features(model, loader, device, target_label: int):
    H = []
    Y = []
    model.eval()
    for x, y in loader:
        keep = y != target_label
        if keep.sum() == 0:
            continue
        x = x[keep].to(device)
        h = model.features(x).detach().cpu().numpy()
        H.append(h)
        Y.append(np.asarray(y[keep]))
    return np.concatenate(H, axis=0).astype(np.float64), np.concatenate(Y, axis=0)


def train_model(model, loader, device, epochs: int, lr: float, weight_decay: float, log: Callable[[str], None]) -> None:
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        total = 0
        correct = 0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.numel()
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
        sched.step()
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs:
            log(f"epoch {ep + 1}/{epochs} loss={total_loss / max(total, 1):.4f} train_acc={correct / max(total, 1):.4f}")


def maha_fit(H: np.ndarray):
    mu = H.mean(axis=0)
    cov = np.cov(H.T) + 1e-3 * np.eye(H.shape[1])
    return mu, np.linalg.inv(cov)


def maha_score(H: np.ndarray, mu: np.ndarray, inv: np.ndarray):
    d = H - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


@torch.no_grad()
def predict_from_features(model: nn.Module, H: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    """Classify edited features with the model's full head.

    ImageResNet18 uses a single linear head, while PointNetSmall uses an MLP head
    (512 -> 256 -> classes). Calling the full head keeps evaluation valid for both.
    """
    model.eval()
    preds = []
    for start in range(0, len(H), batch_size):
        h = torch.from_numpy(H[start:start + batch_size]).float().to(device)
        preds.append(model.head(h).argmax(1).detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def reset_features(H: np.ndarray, mu: np.ndarray, inv: np.ndarray, tau: float, neutral: np.ndarray, beta: float):
    score = maha_score(H, mu, inv)
    fire = score > tau
    out = H.copy()
    out[fire] = (1.0 - beta) * out[fire] + beta * neutral[None, :]
    return out, score, fire


def evaluate_reset(H_clean, Y_clean, H_trig, model, device, batch_size, target_label, mu, inv, tau, neutral, beta):
    Hc, score_c, fire_c = reset_features(H_clean, mu, inv, tau, neutral, beta)
    Ht, score_t, fire_t = reset_features(H_trig, mu, inv, tau, neutral, beta)
    pc = predict_from_features(model, Hc, device, batch_size)
    pt = predict_from_features(model, Ht, device, batch_size)
    tm = Y_clean == target_label
    return {
        "asr": float((pt == target_label).mean()),
        "acc": float((pc == Y_clean).mean()),
        "acc_target": float((pc[tm] == Y_clean[tm]).mean()) if tm.any() else 0.0,
        "test_fpr": float(fire_c.mean()),
        "trig_tpr": float(fire_t.mean()),
    }


def stratified_indices(labels: list[int], ratio: float, seed: int) -> set[int]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    keep = set()
    for _, idxs in by_class.items():
        n = max(1, int(round(ratio * len(idxs))))
        keep.update(rng.sample(idxs, min(n, len(idxs))))
    return keep


def build_datasets(args):
    if args.dataset in IMAGE_DATASETS:
        if args.dataset == "covid_radiography":
            train_samples, test_samples, classes = collect_covid_samples(Path(args.data_root))
        else:
            train_samples, test_samples, classes = collect_imagefolder_samples(Path(args.data_root), args.dataset)
        trig = image_trigger(args.trigger, args.img_size, args.seed)
        labels = [y for _, y in train_samples]
        poison = stratified_indices(labels, args.poison_ratio, args.seed)
        train_ds = PoisonedImageDataset(train_samples, image_pretrigger_transform(args.img_size, True), trig, poison, args.target_label)
        fit_ds = PoisonedImageDataset(train_samples, image_pretrigger_transform(args.img_size, False), None, set(), args.target_label)
        clean_test = PoisonedImageDataset(test_samples, image_pretrigger_transform(args.img_size, False), None, set(), args.target_label)
        trig_test = TriggeredImageDataset(test_samples, image_pretrigger_transform(args.img_size, False), trig)
        return train_ds, fit_ds, clean_test, trig_test, len(classes), classes

    if args.dataset in MODELNET_DATASETS:
        root = Path(args.data_root)
        clean_train = ModelNetDataset(root, "train", args.n_points, args.seed)
        trig = point_trigger(args.trigger, args.n_points, args.seed)
        labels = [y for _, y in clean_train.files]
        poison = stratified_indices(labels, args.poison_ratio, args.seed)
        train_ds = ModelNetDataset(root, "train", args.n_points, args.seed, trig, poison, args.target_label)
        fit_ds = ModelNetDataset(root, "train", args.n_points, args.seed)
        clean_test = ModelNetDataset(root, "test", args.n_points, args.seed + 100000)
        trig_test = TriggeredModelNetDataset(clean_test, trig)
        return train_ds, fit_ds, clean_test, trig_test, len(clean_train.classes), clean_train.classes

    raise ValueError(f"unknown dataset: {args.dataset}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(IMAGE_DATASETS | MODELNET_DATASETS))
    p.add_argument("--data_root", required=True)
    p.add_argument("--trigger", default="badnets", choices=["badnets", "blended", "point_patch", "point_blend"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--poison_ratio", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--n_points", type=int, default=1024)
    p.add_argument("--pretrained", action="store_true", help="use ImageNet-pretrained ResNet-18 for image datasets")
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_root", default="results-e22")
    p.add_argument("--force_train", action="store_true")
    p.add_argument("--force_eval", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    run_tag = f"{args.dataset}_{args.trigger}_t{args.target_label}__{args.seed}"
    out_dir = Path(args.output_root) / run_tag
    ensure_dir(out_dir)
    log_path = out_dir / "log.txt"
    log = lambda m: log_line(log_path, m)
    result_path = out_dir / "e22_result.json"
    csv_path = out_dir / "e22_result.csv"
    ckpt_path = out_dir / "ckpt.pt"

    if result_path.exists() and csv_path.exists() and not args.force_eval:
        log(f"[skip] complete: {result_path}")
        return 0

    log(f"E22 dataset={args.dataset} trigger={args.trigger} seed={args.seed} target={args.target_label}")
    train_ds, fit_ds, clean_test, trig_test, num_classes, classes = build_datasets(args)
    if args.target_label >= num_classes:
        raise ValueError(f"target_label={args.target_label} but num_classes={num_classes}")
    log(f"classes={classes}")
    log(f"sizes train={len(train_ds)} fit={len(fit_ds)} test={len(clean_test)} num_classes={num_classes}")

    fit_generator = torch.Generator()
    fit_generator.manual_seed(args.seed + 2022)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    fit_loader = DataLoader(
        fit_ds, args.batch_size, shuffle=True, generator=fit_generator,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(clean_test, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    trig_loader = DataLoader(trig_test, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if args.dataset in IMAGE_DATASETS:
        model = ImageResNet18(num_classes, args.pretrained).to(device)
    else:
        model = PointNetSmall(num_classes).to(device)

    if ckpt_path.exists() and not args.force_train:
        log(f"[load] {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    else:
        log(f"training epochs={args.epochs} device={device}")
        train_model(model, train_loader, device, args.epochs, args.lr, args.weight_decay, log)
        torch.save(model.state_dict(), ckpt_path)
        log(f"saved {ckpt_path}")

    n_total_test = len(clean_test)
    val_idx = list(range(0, n_total_test, 2))
    test_idx = list(range(1, n_total_test, 2))
    val_loader = DataLoader(Subset(clean_test, val_idx), args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    heldout_loader = DataLoader(Subset(clean_test, test_idx), args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    heldout_trig_loader = DataLoader(Subset(trig_test, test_idx), args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    max_fit = min(args.n_fit, len(fit_ds))
    H_fit, Y_fit = collect_features(model, fit_loader, device, max_fit)
    H_val, _ = collect_features(model, val_loader, device)
    H_test, Y_test = collect_features(model, heldout_loader, device)
    H_trig, _ = collect_trigger_features(model, heldout_trig_loader, device, args.target_label)

    mu, inv = maha_fit(H_fit)
    neutral_pool = H_fit[Y_fit != args.target_label]
    if len(neutral_pool) == 0:
        log("[warn] n_fit sample has no non-target examples; refitting detector on the full clean fit set")
        full_fit_loader = DataLoader(fit_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        H_fit, Y_fit = collect_features(model, full_fit_loader, device, None)
        mu, inv = maha_fit(H_fit)
        neutral_pool = H_fit[Y_fit != args.target_label]
    if len(neutral_pool) == 0:
        raise RuntimeError(
            "no non-target fit features available for neutral reset; "
            f"target_label={args.target_label}, classes={classes}"
        )
    neutral = neutral_pool.mean(axis=0)
    val_scores = maha_score(H_val, mu, inv)
    tau = float(np.quantile(val_scores, 1.0 - args.fpr))
    metrics = evaluate_reset(
        H_test, Y_test, H_trig, model, device, args.batch_size,
        args.target_label, mu, inv, tau, neutral, args.beta,
    )
    result = {
        "dataset": args.dataset,
        "trigger": args.trigger,
        "seed": args.seed,
        "target_label": args.target_label,
        "num_classes": num_classes,
        "classes": classes,
        "n_fit": int(max_fit),
        "fpr_target": args.fpr,
        "beta": args.beta,
        "tau": tau,
        **metrics,
    }
    write_json(result, result_path)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        w.writeheader()
        w.writerow(result)
    log(f"result asr={metrics['asr']:.4f} acc={metrics['acc']:.4f} accT={metrics['acc_target']:.4f} "
        f"test_fpr={metrics['test_fpr']:.4f} trig_tpr={metrics['trig_tpr']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
