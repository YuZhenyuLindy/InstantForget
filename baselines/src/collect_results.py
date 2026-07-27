"""Collect post-defense ASR/ACC from BackdoorBench defense logs into tables.

BackdoorBench logs each epoch as a python-dict-style line, e.g.:
    {'epoch': 99, 'test_acc': 0.9405, 'test_asr': 0.1806, 'test_ra': 0.8784, ...}
We grab the LAST occurrence of test_acc / test_asr in each defense log (final epoch).

Run from the BackdoorBench root (where record/ lives):
    python <baselines_src>/collect_results.py --record record --out baseline_table.csv

Or export everything into the instaForget repo (recommended on the server):
    bash experiments/baselines/scripts/export_results.sh
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT_TRIGGERS = ["badnets", "blended", "wanet", "sig"]
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_DEFENSES = ["fp", "i-bau", "nad", "npd", "anp", "rnp", "clp",
                    "nc", "ft", "ft-sam", "sau", "fst"]

DEFENSE_LABELS = {
    "fp": "Fine-Pruning",
    "i-bau": "I-BAU",
    "nad": "NAD",
    "npd": "NPD",
    "anp": "ANP",
    "rnp": "RNP",
    "clp": "CLP",
    "nc": "NC",
    "ft": "FT",
    "ft-sam": "FT-SAM",
    "sau": "SAU",
    "fst": "FST",
}

RE_ACC = [
    re.compile(r"['\"]?test_acc['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
    re.compile(r"['\"]?clean_acc['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
    re.compile(r"['\"]?acc_clean['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
]
RE_ASR = [
    re.compile(r"['\"]?test_asr['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
    re.compile(r"['\"]?bd_asr['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
    re.compile(r"['\"]?asr['\"]?\s*[:=]\s*([0-9]*\.?[0-9]+)"),
]
FALLBACK_ACC = re.compile(r"(clean acc|test_acc|acc_clean)[^0-9]*([0-9]*\.?[0-9]+)", re.I)
FALLBACK_ASR = re.compile(r"(test_asr|asr|attack success|bd acc)[^0-9]*([0-9]*\.?[0-9]+)", re.I)


def normalize_unit(v):
    if v is None:
        return None
    return v / 100.0 if v > 1.0 else v


def last_match(path: Path, regexes, fallback=None):
    if not path.exists():
        return None
    val = None
    fallback_val = None
    with open(path, errors="ignore") as f:
        for line in f:
            for regex in regexes:
                m = regex.search(line)
                if m:
                    val = float(m.group(1))
            if fallback is not None:
                m = fallback.search(line)
                if m:
                    fallback_val = float(m.group(2))
    return normalize_unit(val if val is not None else fallback_val)


def fmt_mean_std(values):
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return "NA"
    if len(xs) == 1:
        return f"{xs[0]:.3f}±0.000"
    return f"{statistics.mean(xs):.3f}±{statistics.stdev(xs):.3f}"


def collect_rows(record_dir, triggers, seeds, defenses):
    rec = Path(record_dir)
    rows = []
    for trig in triggers:
        for seed in seeds:
            run = f"{trig}_resnet18_s{seed}"
            for defense in defenses:
                log = rec / run / "defense" / f"{defense}.log"
                rows.append({
                    "trigger": trig,
                    "seed": seed,
                    "defense": defense,
                    "defense_label": DEFENSE_LABELS.get(defense, defense),
                    "acc": last_match(log, RE_ACC, FALLBACK_ACC),
                    "asr": last_match(log, RE_ASR, FALLBACK_ASR),
                    "log_path": str(log),
                })
    return rows


def summarize_rows(rows, triggers, defenses):
    by_defense_trigger = defaultdict(lambda: defaultdict(list))
    by_defense = defaultdict(list)
    for row in rows:
        if row["asr"] is None or row["acc"] is None:
            continue
        by_defense_trigger[row["defense"]][row["trigger"]].append(row)
        by_defense[row["defense"]].append(row)

    per_trigger = []
    for defense in defenses:
        for trigger in triggers:
            group = by_defense_trigger[defense].get(trigger, [])
            per_trigger.append({
                "defense": defense,
                "defense_label": DEFENSE_LABELS.get(defense, defense),
                "trigger": trigger,
                "n": len(group),
                "asr": fmt_mean_std([r["asr"] for r in group]),
                "acc": fmt_mean_std([r["acc"] for r in group]),
            })

    overall = []
    for defense in defenses:
        group = by_defense.get(defense, [])
        overall.append({
            "defense": defense,
            "defense_label": DEFENSE_LABELS.get(defense, defense),
            "n": len(group),
            "asr": fmt_mean_std([r["asr"] for r in group]),
            "acc": fmt_mean_std([r["acc"] for r in group]),
        })

    missing = [
        f"{row['trigger']}_s{row['seed']}/{row['defense']}"
        for row in rows
        if row["asr"] is None or row["acc"] is None
    ]
    return per_trigger, overall, missing


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_text_summary(per_trigger, overall, triggers, defenses, missing):
    lines = []
    lines.append("=== BackdoorBench baseline summary ===")
    lines.append("")
    lines.append("defense,trigger,n,asr,acc")
    for row in per_trigger:
        lines.append(
            f"{row['defense']},{row['trigger']},{row['n']},{row['asr']},{row['acc']}"
        )
    lines.append("")
    lines.append("defense,n,asr,acc")
    for row in overall:
        lines.append(f"{row['defense']},{row['n']},{row['asr']},{row['acc']}")
    lines.append("")
    lines.append("=== 3-seed mean ASR (ACC) per defense x trigger ===")
    header = f"{'defense':10s}" + "".join(f"{t:>16s}" for t in triggers)
    lines.append(header)
    lookup = {(r["defense"], r["trigger"]): r for r in per_trigger}
    for defense in defenses:
        cells = []
        for trigger in triggers:
            row = lookup.get((defense, trigger))
            if row and row["n"] > 0 and row["asr"] != "NA":
                asr_mean = row["asr"].split("±")[0]
                acc_mean = row["acc"].split("±")[0]
                cells.append(f"{asr_mean}({acc_mean})")
            else:
                cells.append("--")
        lines.append(f"{defense:10s}" + "".join(f"{c:>16s}" for c in cells))
    if missing:
        lines.append("")
        lines.append(f"[!] {len(missing)} cells missing acc/asr:")
        for item in missing:
            lines.append(f"   {item}")
    return "\n".join(lines) + "\n"


def print_pivot(per_trigger, triggers, defenses):
    lookup = {(r["defense"], r["trigger"]): r for r in per_trigger}
    print("\n=== 3-seed mean ASR (ACC) per defense x trigger ===")
    header = f"{'defense':10s}" + "".join(f"{t:>16s}" for t in triggers)
    print(header)
    for defense in defenses:
        cells = []
        for trigger in triggers:
            row = lookup.get((defense, trigger))
            if row and row["n"] > 0 and row["asr"] != "NA":
                asr_mean = row["asr"].split("±")[0]
                acc_mean = row["acc"].split("±")[0]
                cells.append(f"{asr_mean}({acc_mean})")
            else:
                cells.append("--")
        print(f"{defense:10s}" + "".join(f"{c:>16s}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="record")
    ap.add_argument("--out", default="baseline_table.csv")
    ap.add_argument("--summary-out", default="")
    ap.add_argument("--summary-overall-out", default="")
    ap.add_argument("--text-out", default="")
    ap.add_argument("--triggers", default=",".join(DEFAULT_TRIGGERS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--defenses", default=",".join(DEFAULT_DEFENSES))
    args = ap.parse_args()

    triggers = [x.strip() for x in args.triggers.replace(" ", ",").split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.replace(" ", ",").split(",") if x.strip()]
    defenses = [x.strip() for x in args.defenses.replace(" ", ",").split(",") if x.strip()]

    rows = collect_rows(args.record, triggers, seeds, defenses)
    write_csv(
        args.out,
        ["trigger", "seed", "defense", "defense_label", "acc", "asr", "log_path"],
        rows,
    )
    print(f"wrote {args.out} ({len(rows)} rows)")

    per_trigger, overall, missing = summarize_rows(rows, triggers, defenses)
    print_pivot(per_trigger, triggers, defenses)

    if args.summary_out:
        write_csv(
            args.summary_out,
            ["defense", "defense_label", "trigger", "n", "asr", "acc"],
            per_trigger,
        )
        print(f"wrote {args.summary_out}")

    if args.summary_overall_out:
        write_csv(
            args.summary_overall_out,
            ["defense", "defense_label", "n", "asr", "acc"],
            overall,
        )
        print(f"wrote {args.summary_overall_out}")

    text = render_text_summary(per_trigger, overall, triggers, defenses, missing)
    if args.text_out:
        Path(args.text_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.text_out).write_text(text)
        print(f"wrote {args.text_out}")
    else:
        if missing:
            print(f"\n[!] {len(missing)} cells missing acc/asr (log absent or unparsed):")
            for item in missing:
                print("   ", item)


if __name__ == "__main__":
    main()
