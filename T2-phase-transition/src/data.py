"""CIFAR-10 loading with train/test split for backdoor evaluation.

Why this module is small: the experiment design fixes dataset = CIFAR-10.
If we ever generalize to CIFAR-100 / Tiny-ImageNet, extend here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass(frozen=True)
class Splits:
    train_clean: Dataset
    train_poison_pool: Dataset   # same as train_clean; trigger injector consumes this
    test_clean: Dataset
    test_triggered_pool: Dataset # same as test_clean; trigger injector poisons all
    num_classes: int


def _make_transforms(augment: str) -> tuple[Callable, Callable]:
    """Return (train_transform, eval_transform). Trigger injection happens BEFORE
    normalization, because most triggers operate in [0,1] pixel space."""
    if augment == "standard":
        train_t = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),                       # → [0,1]
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        train_t = T.Compose([
            T.ToTensor(),
            T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    eval_t = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return train_t, eval_t


def get_cifar10_splits(root: str, augment: str = "standard") -> Splits:
    """Return clean train/test datasets. Trigger injection done downstream."""
    train_t, eval_t = _make_transforms(augment)
    train_clean = torchvision.datasets.CIFAR10(root, train=True,  download=True, transform=train_t)
    test_clean  = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=eval_t)
    # train_poison_pool and test_triggered_pool reuse the same datasets;
    # the wrapping is done in triggers.py to keep the trigger logic localized.
    return Splits(
        train_clean=train_clean,
        train_poison_pool=train_clean,
        test_clean=test_clean,
        test_triggered_pool=test_clean,
        num_classes=10,
    )


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


# TODO: add `get_paired_samples(ds, n)` helper returning
# n indices for which we will compute (H_c, H_t) for Oracle U.
# This belongs here (data-side concern) but is called from train.py once.
