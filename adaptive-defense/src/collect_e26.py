"""Collect E26 projection-baseline results (svd / leace / damp_adapted vs mahareset)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


METHOD_ORDER = ["none", "svd_proj", "leace", "damp_adapted", "mahareset"]


def fmt(xs):
    xs = np.asarray(xs, dtype=float)
    return f"{xs.mean():.3f}±{xs.std(ddof=1) if len(xs) > 1 else 0.0:.3f}"


def _order_key(method):
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results-e26")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for p in sorted(Path(args.root).glob("*/e26_projection_baselines.csv")):
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        print(f"[empty] no e26_projection_baselines.csv under {args.root}")
        return 1

    print("method,trigger,n,asr,acc,acc@target,trigger_access")
    methods = sorted({r["method"] for r in rows}, key=_order_key)
    triggers = sorted({r["trigger"] for r in rows})
    for method in methods:
        for trigger in triggers:
            g = [r for r in rows if r["method"] == method and r["trigger"] == trigger]
            if not g:
                continue
            ta = g[0].get("assumes_trigger_access", "")
            print(
                f"{method},{trigger},{len(g)},"
                f"{fmt([r['asr'] for r in g])},"
                f"{fmt([r['acc_overall'] for r in g])},"
                f"{fmt([r['acc_target'] for r in g])},"
                f"{ta}"
            )

    print("\nmethod,n,asr,acc,acc@target,trigger_access")
    for method in methods:
        g = [r for r in rows if r["method"] == method]
        ta = g[0].get("assumes_trigger_access", "")
        print(
            f"{method},{len(g)},"
            f"{fmt([r['asr'] for r in g])},"
            f"{fmt([r['acc_overall'] for r in g])},"
            f"{fmt([r['acc_target'] for r in g])},"
            f"{ta}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
