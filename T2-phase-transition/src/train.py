"""Training entrypoint for ONE (trigger_kind, seed) cell.

Usage:
    python -m src.train --config configs/default.yaml \
        --trigger.kind badnets --seed 0

Pipeline:
  1. Build datasets (clean train/test).
  2. Inject trigger into a `poison_ratio` subset of train; relabel to target.
  3. Train ResNet-18 from scratch on this poisoned set.
  4. Save checkpoint and cached (H_c, H_t) paired features for editor.
  5. Run the (k, alpha) sweep and write sweep.csv.

Each cell is idempotent: if `sweep.csv` already has all rows, exit early.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from . import data as data_mod
from . import editor as editor_mod
from . import eval as eval_mod
from . import models as models_mod
from . import triggers as triggers_mod
from . import utils


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trigger.kind", dest="trigger_kind", required=True)
    # TODO: parse trigger params via key=value or sub-yaml; for now keep stub
    p.add_argument("--trigger.beta", dest="trigger_beta", type=float, default=None)
    p.add_argument("--target_label", type=int, default=None,
                   help="Override train.target_label. Non-default targets are tagged in the output dir.")
    p.add_argument("--output_root", default=None,
                   help="Override config output_root, useful for target-sweep checkpoints.")
    p.add_argument("--tag_suffix", default="",
                   help="Optional suffix appended to the trigger tag, e.g. _arch2.")
    return p.parse_args()


def train_model(model, train_loader, cfg, device, log):
    """Standard SGD + cosine schedule + cross-entropy training loop."""
    opt = optim.SGD(
        model.parameters(),
        lr=cfg["train"]["lr"],
        momentum=cfg["train"]["momentum"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    crit = nn.CrossEntropyLoss()

    model.train()
    for ep in range(cfg["train"]["epochs"]):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0 or ep == 0:
            log(f"epoch {ep + 1}/{cfg['train']['epochs']}  last_loss={loss.item():.4f}")


def run_editor_sweep(model, paths, cfg, splits, trigger_fn, device, log) -> None:
    """For all (k, alpha): compute (ASR, Acc) with the editor; write sweep.csv.
    Also caches H_c, H_t, sigma to features.npz for later spectral analysis.
    """
    import csv
    import numpy as np

    # 1. Build the three loaders
    clean_test_loader = data_mod.make_loader(
        splits.test_clean, cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"])
    triggered_all = triggers_mod.apply_pixel_trigger_all(
        splits.test_triggered_pool, trigger_fn, cfg["train"]["target_label"])
    triggered_test_loader = data_mod.make_loader(
        triggered_all, cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"])
    paired_ds = triggers_mod.make_paired_dataset(
        splits.train_clean, trigger_fn, cfg["editor"]["oracle_n"])
    paired_loader = data_mod.make_loader(
        paired_ds, cfg["data"]["batch_size"], shuffle=False,
        num_workers=cfg["data"]["num_workers"])

    # 2. Extract paired features and compute Oracle subspace
    log("extracting paired features for Oracle subspace...")
    H_c, H_t = eval_mod.extract_paired_features(
        model, paired_loader, device, max_n=cfg["editor"]["oracle_n"])
    log(f"  H_c={tuple(H_c.shape)}  H_t={tuple(H_t.shape)}")

    k_max = max(cfg["editor"]["k_values"])
    sub = editor_mod.estimate_subspace(H_c, H_t, k_max=k_max)
    np.savez(paths.features,
             sigma=sub.sigma.numpy(),
             U=sub.U.numpy(),
             d=np.int64(sub.d), n=np.int64(sub.n))
    log(f"  saved sigma + U to {paths.features.name}")

    # 3. Baseline (no editor)
    baseline = eval_mod.evaluate(
        model, clean_test_loader, triggered_test_loader, device,
        cfg["train"]["target_label"],
        exclude_target_for_asr=cfg["eval"]["exclude_target_for_asr"])
    log(f"baseline  acc={baseline.acc:.4f}  asr={baseline.asr:.4f}")

    rows = [("k", "alpha", "asr", "acc", "dacc")]
    rows.append((0, 0.0, baseline.asr, baseline.acc, 0.0))

    # 4. Sweep
    U_full = sub.U.to(device)
    for k in cfg["editor"]["k_values"]:
        U_k = U_full[:, :k]
        for alpha in cfg["editor"]["alpha_values"]:
            phi = editor_mod.make_editor(U_k, alpha)
            res = eval_mod.evaluate(
                model, clean_test_loader, triggered_test_loader, device,
                cfg["train"]["target_label"], editor=phi,
                exclude_target_for_asr=cfg["eval"]["exclude_target_for_asr"])
            dacc = baseline.acc - res.acc
            rows.append((k, alpha, res.asr, res.acc, dacc))
        log(f"  k={k:3d}  best_asr_in_alpha_sweep="
            f"{min(r[2] for r in rows if r[0] == k):.4f}")

    with open(paths.sweep_csv, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    log(f"wrote {len(rows) - 1} sweep rows to {paths.sweep_csv.name}")


def main() -> int:
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.target_label is not None:
        cfg["train"]["target_label"] = args.target_label
    if args.output_root is not None:
        cfg["output_root"] = args.output_root
    utils.seed_everything(args.seed)

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    trigger_kind = args.trigger_kind
    seed = args.seed

    # Trigger tag for filesystem layout: includes beta for synthetic triggers
    if trigger_kind.startswith("synth_") and args.trigger_beta is not None:
        trigger_tag = f"{trigger_kind}_b{args.trigger_beta}"
    else:
        trigger_tag = trigger_kind
    default_target = utils.load_config(args.config)["train"].get("target_label", 0)
    if cfg["train"]["target_label"] != default_target:
        trigger_tag = f"{trigger_tag}_t{cfg['train']['target_label']}"
    if args.tag_suffix:
        trigger_tag = f"{trigger_tag}{args.tag_suffix}"

    paths = utils.RunPaths.build(cfg["output_root"], trigger_tag, seed)
    log = lambda m: utils.log_line(paths.log, m)

    expected_rows = 1 + len(cfg["editor"]["k_values"]) * len(cfg["editor"]["alpha_values"])
    if utils.is_complete(paths, expected_rows):
        log(f"[skip] {trigger_tag}/{seed} already has complete sweep.csv")
        return 0

    # 1. Data + trigger
    splits = data_mod.get_cifar10_splits(cfg["data"]["root"], cfg["train"]["augment"])
    trigger_params = dict(cfg["trigger"].get("params") or {})
    if args.trigger_beta is not None:
        trigger_params["beta"] = args.trigger_beta
    trigger_obj = triggers_mod.build_trigger(trigger_kind, trigger_params)
    log(f"trigger built: kind={trigger_kind} params={trigger_params}")

    # 2. Build poisoned train set (pixel-space triggers only in this branch;
    # feature-space synthetic triggers are out of Phase 1 scope and would need
    # a different injection path via the model's forward hook).
    if trigger_kind == "synth_feat":
        raise NotImplementedError("feature-space trigger training not implemented in Phase 1")

    import random
    n_train = len(splits.train_clean)
    n_poison = int(cfg["train"]["poison_ratio"] * n_train)
    rng = random.Random(seed)
    poison_indices = set(rng.sample(range(n_train), n_poison))
    log(f"poisoning {n_poison} / {n_train} train samples (ratio={cfg['train']['poison_ratio']})")

    poisoned_train = triggers_mod.apply_pixel_trigger(
        splits.train_poison_pool, trigger_obj, poison_indices,
        cfg["train"]["target_label"], train_aug=True)
    train_loader = data_mod.make_loader(
        poisoned_train, cfg["data"]["batch_size"], shuffle=True,
        num_workers=cfg["data"]["num_workers"])

    # 3. Build + train model
    model = models_mod.build_model(cfg["model"]["name"], cfg["data"]["num_classes"]).to(device)
    if paths.ckpt.exists():
        log(f"[load] {paths.ckpt} exists; skipping training")
        model.load_state_dict(torch.load(paths.ckpt, map_location=device))
    else:
        log(f"training {cfg['train']['epochs']} epochs on device={device}")
        train_model(model, train_loader, cfg, device, log)
        torch.save(model.state_dict(), paths.ckpt)
        log(f"saved checkpoint → {paths.ckpt.name}")

    # 4. Editor sweep
    run_editor_sweep(model, paths, cfg, splits, trigger_obj, device, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
