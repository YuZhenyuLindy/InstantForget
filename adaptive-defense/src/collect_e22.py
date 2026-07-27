"""Collect E22 cross-domain results as mean/std tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-e22")
    return p.parse_args()


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def main():
    args = parse_args()
    rows = []
    for p in sorted(Path(args.root).glob("*/e22_result.json")):
        rows.append(json.load(open(p)))
    if not rows:
        print(f"[empty] no e22_result.json under {args.root}")
        return 1

    print("dataset,trigger,n,asr,acc,acc@target,test_fpr,trig_tpr")
    keys = sorted({(r["dataset"], r["trigger"]) for r in rows})
    for dataset, trigger in keys:
        g = [r for r in rows if r["dataset"] == dataset and r["trigger"] == trigger]
        print(
            f"{dataset},{trigger},{len(g)},"
            f"{fmt([r['asr'] for r in g])},"
            f"{fmt([r['acc'] for r in g])},"
            f"{fmt([r['acc_target'] for r in g])},"
            f"{fmt([r['test_fpr'] for r in g])},"
            f"{fmt([r['trig_tpr'] for r in g])}"
        )

    print("\ndataset,n,asr,acc,acc@target,test_fpr,trig_tpr")
    for dataset in sorted({r["dataset"] for r in rows}):
        g = [r for r in rows if r["dataset"] == dataset]
        print(
            f"{dataset},{len(g)},"
            f"{fmt([r['asr'] for r in g])},"
            f"{fmt([r['acc'] for r in g])},"
            f"{fmt([r['acc_target'] for r in g])},"
            f"{fmt([r['test_fpr'] for r in g])},"
            f"{fmt([r['trig_tpr'] for r in g])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
