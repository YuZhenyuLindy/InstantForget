"""Logging, seeding, checkpoint I/O, config loading.

Scope: cross-cutting plumbing only. NOT methodological choices.
"""
from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


# ---------- determinism ----------

def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch (CPU+CUDA) for run reproducibility.

    Does NOT enforce deterministic cuDNN (would 2-3x slow training);
    if exact bit-level reproducibility ever needed, set
    `torch.backends.cudnn.deterministic = True` and `benchmark = False`.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------- config ----------

def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_overrides(cfg: dict, overrides: dict) -> dict:
    """Shallow merge — overrides[key] replaces cfg[key] wholesale at top level."""
    out = dict(cfg)
    for k, v in overrides.items():
        out[k] = v
    return out


# ---------- paths ----------

@dataclass(frozen=True)
class RunPaths:
    """Canonical layout for one (trigger, seed) cell."""
    root: Path
    ckpt: Path
    features: Path
    sweep_csv: Path
    log: Path

    @classmethod
    def build(cls, output_root: str | Path, trigger: str, seed: int) -> "RunPaths":
        root = Path(output_root) / f"{trigger}__{seed}"
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            ckpt=root / "ckpt.pt",
            features=root / "features.npz",
            sweep_csv=root / "sweep.csv",
            log=root / "log.txt",
        )


# ---------- logging ----------

def log_line(log_path: Path, msg: str, also_stdout: bool = True) -> None:
    """Append `msg` to file and optionally to stdout. Timestamp-free for diff-ability."""
    line = msg.rstrip() + "\n"
    with open(log_path, "a") as f:
        f.write(line)
    if also_stdout:
        sys.stdout.write(line)
        sys.stdout.flush()


# ---------- artifact I/O ----------

def save_json(obj: Any, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def is_complete(run_paths: RunPaths, expected_sweep_rows: int) -> bool:
    """Check if a run already finished, for idempotent sweep orchestration."""
    if not run_paths.sweep_csv.exists():
        return False
    with open(run_paths.sweep_csv) as f:
        n_rows = sum(1 for _ in f) - 1   # minus header
    return n_rows >= expected_sweep_rows
