"""Collect E27 detection-baseline results (maha_gate vs scaleup vs strip)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


DETECTOR_ORDER = ["maha_gate", "scaleup", "strip"]


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def _order_key(d):
    return DETECTOR_ORDER.index(d) if d in DETECTOR_ORDER else len(DETECTOR_ORDER)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-e27")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for p in sorted(Path(args.root).glob("*/e27_detection_baselines.csv")):
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        print(f"[empty] no e27_detection_baselines.csv under {args.root}")
        return 1

    detectors = sorted({r["detector"] for r in rows}, key=_order_key)
    triggers = sorted({r["trigger"] for r in rows})

    print("detector,trigger,n,auroc,trig_tpr,test_fpr")
    for det in detectors:
        for trigger in triggers:
            g = [r for r in rows if r["detector"] == det and r["trigger"] == trigger]
            if not g:
                continue
            print(
                f"{det},{trigger},{len(g)},"
                f"{fmt([r['auroc'] for r in g])},"
                f"{fmt([r['trig_tpr'] for r in g])},"
                f"{fmt([r['test_fpr'] for r in g])}"
            )

    print("\ndetector,n,auroc,trig_tpr,test_fpr")
    for det in detectors:
        g = [r for r in rows if r["detector"] == det]
        print(
            f"{det},{len(g)},"
            f"{fmt([r['auroc'] for r in g])},"
            f"{fmt([r['trig_tpr'] for r in g])},"
            f"{fmt([r['test_fpr'] for r in g])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
