"""Aggregate Phase 1 AIE results into Figure CT-main."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_aie(csv_path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    with open(csv_path) as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["block_name"]] = (float(row["aie_mean"]), float(row["aie_std"]))
    return out


def discover(results_root: Path) -> dict[str, list[tuple[int, Path]]]:
    """Return {trigger: [(seed, csv_path), ...]} over completed cells."""
    out: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for d in sorted(results_root.iterdir()):
        if not d.is_dir() or "__" not in d.name:
            continue
        tag, seed_str = d.name.rsplit("__", 1)
        try:
            seed = int(seed_str)
        except ValueError:
            continue
        csv_path = d / "aie_block.csv"
        if csv_path.exists():
            out[tag].append((seed, csv_path))
    return out


def plot_ct_main(by_trigger: dict[str, list[tuple[int, Path]]], out_path: Path) -> None:
    """One line per trigger; x = block index, y = AIE (mean of means across seeds);
    error band = std across seeds."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    colors = {"badnets": "tab:blue", "blended": "tab:orange",
              "wanet": "tab:green", "sig": "tab:red"}

    for trigger, cells in sorted(by_trigger.items()):
        per_seed_curves = []
        block_names = None
        for _seed, csv_path in cells:
            d = load_aie(csv_path)
            if block_names is None:
                block_names = list(d.keys())
            per_seed_curves.append([d[b][0] for b in block_names])
        arr = np.array(per_seed_curves)            # (n_seeds, n_blocks)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        xs = np.arange(1, len(block_names) + 1)
        c = colors.get(trigger, None)
        ax.plot(xs, mean, marker="o", label=trigger, color=c)
        ax.fill_between(xs, mean - std, mean + std, alpha=0.15, color=c)

    ax.set_xlabel("ResNet-18 BasicBlock index")
    ax.set_ylabel(r"AIE = $p_{\mathrm{corrupt}} - p_{\mathrm{restored}}$")
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_title("Causal tracing of backdoor signal across CNN depth")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default="results")
    p.add_argument("--out", default="results/_figures/CT-main.png")
    args = p.parse_args()

    results_root = Path(args.results_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_trigger = discover(results_root)
    print(f"discovered {sum(len(v) for v in by_trigger.values())} cells across "
          f"{len(by_trigger)} triggers")
    if not by_trigger:
        print("nothing to plot; run src.run_phase1 first.")
        return 1
    plot_ct_main(by_trigger, out_path)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
