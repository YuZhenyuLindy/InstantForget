"""Collect E20 robustness-grid results into fixed-operating-point summaries.

Use this after `scripts/run_e20.sh`. It reports:
  1. A user-specified fixed configuration, suitable for the main paper table.
  2. The best single global configuration under a guarded score.

This avoids per-cell cherry-picking: one (n_fit, FPR, beta) is applied to every
trigger/seed cell.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


DEFAULT_TRIGGERS = ["badnets", "blended", "wanet", "sig"]
DEFAULT_SEEDS = [0, 1, 2]


def parse_csv_list(s: str, cast):
    return [cast(x) for x in s.split(",") if x.strip()]


def run_tag(trigger: str, target_label: int) -> str:
    return trigger if target_label == 0 else f"{trigger}_t{target_label}"


def read_rows(root: Path, triggers: list[str], seeds: list[int], target_label: int):
    rows = []
    for trig in triggers:
        tag = run_tag(trig, target_label)
        for seed in seeds:
            path = root / f"{tag}__{seed}" / "e20_robustness_grid.csv"
            if not path.exists():
                print(f"[missing] {path}")
                continue
            with open(path) as f:
                for r in csv.DictReader(f):
                    r["seed"] = int(r["seed"])
                    r["n_fit"] = int(r["n_fit"])
                    for k in ["fpr_target", "beta", "test_fpr", "trig_tpr",
                              "acc_overall", "acc_target", "asr"]:
                        r[k] = float(r[k])
                    rows.append(r)
    return rows


def mean(xs):
    return sum(xs) / max(len(xs), 1)


def summarize(rows, triggers: list[str]):
    by_trigger = defaultdict(list)
    for r in rows:
        by_trigger[r["trigger"]].append(r)
    out = {}
    for trig in triggers:
        rs = by_trigger.get(trig, [])
        out[trig] = {
            "n": len(rs),
            "asr": mean([r["asr"] for r in rs]),
            "acc": mean([r["acc_overall"] for r in rs]),
            "acc_target": mean([r["acc_target"] for r in rs]),
            "test_fpr": mean([r["test_fpr"] for r in rs]),
            "trig_tpr": mean([r["trig_tpr"] for r in rs]),
        }
    out["ALL"] = {
        "n": len(rows),
        "asr": mean([r["asr"] for r in rows]),
        "acc": mean([r["acc_overall"] for r in rows]),
        "acc_target": mean([r["acc_target"] for r in rows]),
        "test_fpr": mean([r["test_fpr"] for r in rows]),
        "trig_tpr": mean([r["trig_tpr"] for r in rows]),
    }
    return out


def print_summary(title, cfg, summary, triggers: list[str]):
    print(f"\n=== {title}: n_fit={cfg[0]} fpr={cfg[1]:.2f} beta={cfg[2]:.2f} ===")
    print("trigger,n,asr,acc,acc@target,test_fpr,trig_tpr")
    for trig in triggers + ["ALL"]:
        s = summary[trig]
        print(f"{trig},{s['n']},{s['asr']:.3f},{s['acc']:.3f},{s['acc_target']:.3f},"
              f"{s['test_fpr']:.3f},{s['trig_tpr']:.3f}")


def guarded_score(summary, min_acc=0.90, min_acc_target=0.85):
    all_s = summary["ALL"]
    return (
        all_s["asr"]
        + max(0.0, min_acc - all_s["acc"])
        + max(0.0, min_acc_target - all_s["acc_target"])
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--triggers", default="badnets,blended,wanet,sig")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--n_fit", type=int, default=2000)
    p.add_argument("--fpr", type=float, default=0.10)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--min_acc", type=float, default=0.90)
    p.add_argument("--min_acc_target", type=float, default=0.85)
    return p.parse_args()


def main():
    args = parse_args()
    triggers = parse_csv_list(args.triggers, str)
    seeds = parse_csv_list(args.seeds, int)
    rows = read_rows(Path(args.root), triggers, seeds, args.target_label)
    if not rows:
        raise SystemExit("[error] no E20 rows found")

    fixed_cfg = (args.n_fit, args.fpr, args.beta)
    fixed_rows = [
        r for r in rows
        if r["n_fit"] == args.n_fit
        and abs(r["fpr_target"] - args.fpr) < 1e-9
        and abs(r["beta"] - args.beta) < 1e-9
    ]
    print_summary("FIXED", fixed_cfg, summarize(fixed_rows, triggers), triggers)

    cfgs = sorted({(r["n_fit"], r["fpr_target"], r["beta"]) for r in rows})
    scored = []
    for cfg in cfgs:
        cfg_rows = [r for r in rows if (r["n_fit"], r["fpr_target"], r["beta"]) == cfg]
        if len(cfg_rows) < len(triggers) * len(seeds):
            continue
        s = summarize(cfg_rows, triggers)
        scored.append((guarded_score(s, args.min_acc, args.min_acc_target), cfg, s))
    if not scored:
        raise SystemExit("[error] no complete global configurations found")
    score, cfg, s = min(scored, key=lambda x: x[0])
    print_summary(f"BEST_GLOBAL guarded_score={score:.3f}", cfg, s, triggers)


if __name__ == "__main__":
    main()
