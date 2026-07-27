"""Collect E24 adaptive detector-evasion stress results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-e24-adaptive")
    return p.parse_args()


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def main():
    args = parse_args()
    root = Path(args.root)
    rows = []
    for p in sorted(root.glob("**/e24_adaptive_result.json")):
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        print(f"[empty] no e24_adaptive_result.json under {root}")
        return 0

    print("\n=== E24 adaptive detector-evasion stress ===")
    print("trigger,n,none_asr,ours_asr,ours_acc,acc@target,test_fpr,trig_tpr")
    for trigger in sorted({r["trigger"] for r in rows}):
        cell = [r for r in rows if r["trigger"] == trigger]
        print(",".join([
            trigger,
            str(len(cell)),
            fmt([r["none_asr"] for r in cell]),
            fmt([r["ours_asr"] for r in cell]),
            fmt([r["ours_acc"] for r in cell]),
            fmt([r["ours_acc_target"] for r in cell]),
            fmt([r["test_fpr"] for r in cell]),
            fmt([r["trig_tpr"] for r in cell]),
        ]))
    print(",".join([
        "ALL",
        str(len(rows)),
        fmt([r["none_asr"] for r in rows]),
        fmt([r["ours_asr"] for r in rows]),
        fmt([r["ours_acc"] for r in rows]),
        fmt([r["ours_acc_target"] for r in rows]),
        fmt([r["test_fpr"] for r in rows]),
        fmt([r["trig_tpr"] for r in rows]),
    ]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
