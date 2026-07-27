"""Phase 1 entrypoint: load a poisoned T2 checkpoint, compute causal-tracing AIE,
write results to disk.

Usage (from experiments/causal-tracing-cv/):
    PYTHONPATH=../T2-phase-transition:. python -m src.run_phase1 \
        --trigger badnets --seed 0 --max_n 1000

Reuses T2's data/triggers/models modules; this script only orchestrates.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

# Import from sibling T2 milestone via a renamed virtual package `tsrc`
# (avoids collision with causal-tracing-cv's local `src/` package).
import importlib.util
from types import ModuleType
T2_ROOT = Path(__file__).resolve().parent.parent.parent / "T2-phase-transition"
T2_SRC = T2_ROOT / "src"
_pkg = ModuleType("tsrc")
_pkg.__path__ = [str(T2_SRC)]
sys.modules["tsrc"] = _pkg

def _load_t2(name: str):
    spec = importlib.util.spec_from_file_location(
        f"tsrc.{name}", T2_SRC / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

# Topological dependency order: data → utils → models → triggers
data_mod = _load_t2("data")
utils_mod = _load_t2("utils")
models_mod = _load_t2("models")
triggers_mod = _load_t2("triggers")

from . import patching


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trigger", required=True,
                   choices=["badnets", "blended", "wanet", "sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_n", type=int, default=1000,
                   help="number of paired samples to use")
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--t2_results", default=str(T2_ROOT / "results"),
                   help="root of T2 results dir holding {trigger}__{seed}/ckpt.pt")
    p.add_argument("--output_root", default="results")
    p.add_argument("--force", action="store_true",
                   help="recompute even if csvs already exist")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    utils_mod.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- locate checkpoint
    ckpt_path = Path(args.t2_results) / f"{args.trigger}__{args.seed}" / "ckpt.pt"
    if not ckpt_path.exists():
        print(f"[error] checkpoint not found: {ckpt_path}", file=sys.stderr)
        print(f"        run T2 train.py for ({args.trigger}, seed={args.seed}) first.",
              file=sys.stderr)
        return 1

    # ---- output paths
    out_dir = Path(args.output_root) / f"{args.trigger}__{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda m: utils_mod.log_line(out_dir / "log.txt", m)
    log(f"causal-tracing-cv phase1: trigger={args.trigger} seed={args.seed} n={args.max_n}")

    # ---- skip if already complete (idempotent re-runs)
    aie_csv = out_dir / "aie_block.csv"
    shift_csv = out_dir / "shift_block.csv"
    EXPECTED_BLOCKS = 8                                    # ResNet-18 BasicBlock count
    def _row_count(p):
        if not p.exists(): return -1
        with open(p) as f: return sum(1 for _ in f) - 1    # subtract header
    if (not args.force) and _row_count(aie_csv) >= EXPECTED_BLOCKS \
            and _row_count(shift_csv) >= EXPECTED_BLOCKS:
        log(f"[skip] both aie_block.csv and shift_block.csv already have "
            f"{EXPECTED_BLOCKS} rows; pass --force to recompute")
        return 0

    # ---- model
    model = models_mod.build_model("resnet18", num_classes=10).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    log(f"loaded checkpoint: {ckpt_path}")

    # ---- data
    splits = data_mod.get_cifar10_splits(root=str(T2_ROOT / "data"))
    trigger_fn = triggers_mod.build_trigger(args.trigger, {})
    paired_ds = triggers_mod.make_paired_dataset(splits.test_clean, trigger_fn,
                                                  n=args.max_n)
    paired_loader = data_mod.make_loader(paired_ds, args.batch_size,
                                          shuffle=False, num_workers=2)

    # ---- run causal trace (kept for record; produces uniform AIE across blocks
    # for ResNet — see DESIGN.md update; layer_shift below is the operational metric)
    aie = patching.causal_trace_dataset(
        model, paired_loader, target_label=args.target_label,
        device=device, max_n=args.max_n,
    )
    log(f"[AIE] p_corrupt={aie.p_corrupt:.4f}  n_samples={aie.n_samples}")

    csv_path = out_dir / "aie_block.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_name", "aie_mean", "aie_std", "p_restored"])
        for name, m, s, pr in zip(aie.block_names, aie.aie_mean,
                                   aie.aie_std, aie.p_restored):
            w.writerow([name, m, s, pr])
    log(f"wrote {csv_path.name}")

    # ---- run layer shift magnitude (path α: direct representation-shift diagnostic)
    # Re-build the loader because the previous one may be exhausted.
    paired_ds2 = triggers_mod.make_paired_dataset(splits.test_clean, trigger_fn,
                                                   n=args.max_n)
    paired_loader2 = data_mod.make_loader(paired_ds2, args.batch_size,
                                           shuffle=False, num_workers=2)
    shift = patching.layer_shift_dataset(
        model, paired_loader2, device=device, max_n=args.max_n,
    )
    log(f"[shift] n_samples={shift.n_samples}")

    shift_path = out_dir / "shift_block.csv"
    with open(shift_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_name", "rel_shift", "cos_distance", "spatial_sparsity"])
        for name, rs, cd, sp in zip(shift.block_names, shift.rel_shift,
                                     shift.cos_distance, shift.spatial_sparsity):
            w.writerow([name, rs, cd, sp])
            log(f"  {name:18s}  rel_shift={rs:.4f}  cos_dist={cd:.4f}  "
                f"spatial_sparsity={sp:.4f}")
    log(f"wrote {shift_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
