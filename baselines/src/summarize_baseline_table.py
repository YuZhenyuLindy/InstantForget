"""Summarize baseline_table.csv into paper-ready summary files."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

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


def fmt_mean_std(values):
    xs = [float(v) for v in values if v not in ("", None, "NA")]
    if not xs:
        return "NA"
    if len(xs) == 1:
        return f"{xs[0]:.3f}±0.000"
    return f"{statistics.mean(xs):.3f}±{statistics.stdev(xs):.3f}"


def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            acc = row.get("acc")
            asr = row.get("asr")
            rows.append({
                "trigger": row["trigger"],
                "seed": int(row["seed"]),
                "defense": row["defense"],
                "defense_label": row.get("defense_label") or DEFENSE_LABELS.get(row["defense"], row["defense"]),
                "acc": None if acc in ("", None, "NA") else float(acc),
                "asr": None if asr in ("", None, "NA") else float(asr),
            })
    return rows


def summarize(rows, triggers, defenses):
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


def render_text(per_trigger, overall, triggers, defenses, missing):
    lines = ["=== BackdoorBench baseline summary ===", ""]
    lines.append("defense,trigger,n,asr,acc")
    for row in per_trigger:
        lines.append(f"{row['defense']},{row['trigger']},{row['n']},{row['asr']},{row['acc']}")
    lines.append("")
    lines.append("defense,n,asr,acc")
    for row in overall:
        lines.append(f"{row['defense']},{row['n']},{row['asr']},{row['acc']}")
    lines.append("")
    lines.append("=== 3-seed mean ASR (ACC) per defense x trigger ===")
    lookup = {(r["defense"], r["trigger"]): r for r in per_trigger}
    header = f"{'defense':10s}" + "".join(f"{t:>16s}" for t in triggers)
    lines.append(header)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--summary-overall-out", required=True)
    ap.add_argument("--text-out", required=True)
    args = ap.parse_args()

    rows = load_rows(args.inp)
    triggers = sorted({r["trigger"] for r in rows})
    defenses = sorted({r["defense"] for r in rows})
    per_trigger, overall, missing = summarize(rows, triggers, defenses)

    write_csv(
        args.summary_out,
        ["defense", "defense_label", "trigger", "n", "asr", "acc"],
        per_trigger,
    )
    write_csv(
        args.summary_overall_out,
        ["defense", "defense_label", "n", "asr", "acc"],
        overall,
    )
    Path(args.text_out).write_text(render_text(per_trigger, overall, triggers, defenses, missing))
    print(f"wrote {args.summary_out}")
    print(f"wrote {args.summary_overall_out}")
    print(f"wrote {args.text_out}")
    print(render_text(per_trigger, overall, triggers, defenses, missing))


if __name__ == "__main__":
    main()
