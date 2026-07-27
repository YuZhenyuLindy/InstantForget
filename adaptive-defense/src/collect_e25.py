"""Collect E25 backbone-generalization results."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def mean_std(vals):
    vals = [float(v) for v in vals]
    if not vals:
        return None
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, var ** 0.5


def fmt(vals):
    ms = mean_std(vals)
    if ms is None:
        return "--"
    return f"{ms[0]:.3f}±{ms[1]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results-e25-backbone")
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for path in sorted(root.glob("*/e25_backbone_result.json")):
        d = json.load(open(path))
        r = d["ours"]
        rows.append({
            "arch": d["arch"],
            "trigger": d["trigger"],
            "seed": d["seed"],
            "none_asr": d["none"]["asr"],
            "asr": r["asr"],
            "acc": r["acc"],
            "acc_target": r["acc_target"],
            "test_fpr": r["test_fpr"],
            "trig_tpr": r["trig_tpr"],
        })

    if not rows:
        print(f"[empty] no e25_backbone_result.json under {root}")
        return 0

    by_cell = defaultdict(list)
    by_arch = defaultdict(list)
    for r in rows:
        by_cell[(r["arch"], r["trigger"])].append(r)
        by_arch[r["arch"]].append(r)

    print("arch,trigger,n,none_asr,ours_asr,ours_acc,acc@target,test_fpr,trig_tpr")
    for (arch, trig), rs in sorted(by_cell.items()):
        print(
            f"{arch},{trig},{len(rs)},"
            f"{fmt([r['none_asr'] for r in rs])},"
            f"{fmt([r['asr'] for r in rs])},"
            f"{fmt([r['acc'] for r in rs])},"
            f"{fmt([r['acc_target'] for r in rs])},"
            f"{fmt([r['test_fpr'] for r in rs])},"
            f"{fmt([r['trig_tpr'] for r in rs])}"
        )

    print("")
    print("arch,n,none_asr,ours_asr,ours_acc,acc@target,test_fpr,trig_tpr")
    for arch, rs in sorted(by_arch.items()):
        print(
            f"{arch},{len(rs)},"
            f"{fmt([r['none_asr'] for r in rs])},"
            f"{fmt([r['asr'] for r in rs])},"
            f"{fmt([r['acc'] for r in rs])},"
            f"{fmt([r['acc_target'] for r in rs])},"
            f"{fmt([r['test_fpr'] for r in rs])},"
            f"{fmt([r['trig_tpr'] for r in rs])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
