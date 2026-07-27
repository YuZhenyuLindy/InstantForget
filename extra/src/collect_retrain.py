"""Collect clean-retraining upper-bound runs into mean±std tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-retrain")
    p.add_argument("--target_label", type=int, default=None)
    return p.parse_args()


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def main():
    args = parse_args()
    root = Path(args.root)
    rows = []
    for p in sorted(root.glob("**/retrain_results.json")):
        with open(p) as f:
            payload = json.load(f)
        if args.target_label is not None and payload.get("target_label") not in (None, args.target_label):
            continue
        seed = payload.get("seed")
        for trigger, vals in payload["per_trigger"].items():
            rows.append({
                "trigger": trigger,
                "seed": seed,
                "asr": float(vals["asr"]),
                "acc": float(vals["acc"]),
                "acc_target": float(vals["acc_target"]),
            })

    if not rows:
        print(f"[empty] no retrain_results.json under {root}")
        return 0

    print("\n=== Clean retraining upper bound ===")
    print("trigger,n,asr,acc,acc@target")
    for trigger in sorted({r["trigger"] for r in rows}):
        cell = [r for r in rows if r["trigger"] == trigger]
        print(",".join([
            trigger,
            str(len(cell)),
            fmt([r["asr"] for r in cell]),
            fmt([r["acc"] for r in cell]),
            fmt([r["acc_target"] for r in cell]),
        ]))
    print(",".join([
        "ALL",
        str(len(rows)),
        fmt([r["asr"] for r in rows]),
        fmt([r["acc"] for r in rows]),
        fmt([r["acc_target"] for r in rows]),
    ]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
