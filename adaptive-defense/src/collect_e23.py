"""Collect E23 component ablation results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-e23")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for p in sorted(Path(args.root).glob("*/e23_component_ablation.csv")):
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        print(f"[empty] no e23_component_ablation.csv under {args.root}")
        return 1

    print("variant,trigger,n,asr,acc,acc@target,test_fpr,trig_tpr")
    keys = sorted({(r["variant"], r["trigger"]) for r in rows})
    for variant, trigger in keys:
        g = [r for r in rows if r["variant"] == variant and r["trigger"] == trigger]
        print(
            f"{variant},{trigger},{len(g)},"
            f"{fmt([r['asr'] for r in g])},"
            f"{fmt([r['acc'] for r in g])},"
            f"{fmt([r['acc_target'] for r in g])},"
            f"{fmt([r['test_fpr'] for r in g])},"
            f"{fmt([r['trig_tpr'] for r in g])}"
        )

    print("\nvariant,n,asr,acc,acc@target,test_fpr,trig_tpr")
    for variant in sorted({r["variant"] for r in rows}):
        g = [r for r in rows if r["variant"] == variant]
        print(
            f"{variant},{len(g)},"
            f"{fmt([r['asr'] for r in g])},"
            f"{fmt([r['acc'] for r in g])},"
            f"{fmt([r['acc_target'] for r in g])},"
            f"{fmt([r['test_fpr'] for r in g])},"
            f"{fmt([r['trig_tpr'] for r in g])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
