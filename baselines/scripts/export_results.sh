#!/usr/bin/env bash
# Aggregate BackdoorBench baseline logs into instaForget/experiments/baselines/results/
# and pack a single tarball for download.
#
# Run on the GPU server from anywhere inside the instaForget repo, e.g.:
#   cd /scr/user/yuzhenyu/mydir/unlearn/instaForget
#   bash experiments/baselines/scripts/export_results.sh
#
# Optional overrides:
#   BACKDOORBENCH_ROOT=/path/to/BackdoorBench
#   DEFENSES_STR="fp i-bau nad npd anp rnp clp nc ft ft-sam sau"
#   TRIGGERS_STR="badnets blended wanet sig"
#   SEEDS_STR="0 1 2"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BASELINES_SRC="$REPO_ROOT/experiments/baselines/src"
OUT_DIR="$REPO_ROOT/experiments/baselines/results"
BUNDLE="$OUT_DIR/baseline_bundle.tar.gz"

TRIGGERS="${TRIGGERS_STR:-badnets blended wanet sig}"
SEEDS="${SEEDS_STR:-0 1 2}"
DEFENSES="${DEFENSES_STR:-fp i-bau nad npd anp rnp clp nc ft ft-sam sau fst}"

if [[ -n "${BACKDOORBENCH_ROOT:-}" ]]; then
    RECORD_DIR="$BACKDOORBENCH_ROOT/record"
elif [[ -d "$REPO_ROOT/BackdoorBench/record" ]]; then
    RECORD_DIR="$REPO_ROOT/BackdoorBench/record"
elif [[ -d "$REPO_ROOT/../BackdoorBench/record" ]]; then
    RECORD_DIR="$REPO_ROOT/../BackdoorBench/record"
else
    echo "[error] cannot find BackdoorBench/record."
    echo "Set BACKDOORBENCH_ROOT=/path/to/BackdoorBench and retry."
    exit 1
fi

mkdir -p "$OUT_DIR"

echo "=== Export BackdoorBench baselines ==="
echo "repo root:        $REPO_ROOT"
echo "record dir:       $RECORD_DIR"
echo "output dir:       $OUT_DIR"
echo ""

COLLECT_ARGS=(
    --record "$RECORD_DIR"
    --out "$OUT_DIR/baseline_table.csv"
    --triggers "$TRIGGERS"
    --seeds "$SEEDS"
    --defenses "$DEFENSES"
)

if python "$BASELINES_SRC/collect_results.py" -h 2>&1 | grep -q -- '--summary-out'; then
    COLLECT_ARGS+=(
        --summary-out "$OUT_DIR/baseline_summary_by_trigger.csv"
        --summary-overall-out "$OUT_DIR/baseline_summary_overall.csv"
        --text-out "$OUT_DIR/baseline_summary.txt"
    )
fi

python "$BASELINES_SRC/collect_results.py" "${COLLECT_ARGS[@]}"

if [[ ! -f "$OUT_DIR/baseline_summary.txt" ]]; then
    python "$BASELINES_SRC/summarize_baseline_table.py" \
        --in "$OUT_DIR/baseline_table.csv" \
        --summary-out "$OUT_DIR/baseline_summary_by_trigger.csv" \
        --summary-overall-out "$OUT_DIR/baseline_summary_overall.csv" \
        --text-out "$OUT_DIR/baseline_summary.txt"
fi

tar -czf "$BUNDLE" \
    -C "$OUT_DIR" \
    baseline_table.csv \
    baseline_summary_by_trigger.csv \
    baseline_summary_overall.csv \
    baseline_summary.txt

echo ""
echo "[ok] wrote:"
echo "  $OUT_DIR/baseline_table.csv"
echo "  $OUT_DIR/baseline_summary_by_trigger.csv"
echo "  $OUT_DIR/baseline_summary_overall.csv"
echo "  $OUT_DIR/baseline_summary.txt"
echo "  $BUNDLE"
echo ""
echo "Download only the tarball:"
echo "  scp yuzhenyu@cpu13:$BUNDLE ."
