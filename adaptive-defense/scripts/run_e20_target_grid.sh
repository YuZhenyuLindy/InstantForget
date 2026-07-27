#!/usr/bin/env bash
# E20 robustness grid for non-default target labels.
# This assumes target-label checkpoints were trained by run_e21_target_sweep.sh.
set -euo pipefail

ADAPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ADAPT_ROOT/../.." && pwd)"
T2_ROOT="$REPO_ROOT/experiments/T2-phase-transition"

T2_TARGET_RESULTS="${T2_TARGET_RESULTS:-$T2_ROOT/results-targets}"
ADAPT_TARGET_RESULTS="${ADAPT_TARGET_RESULTS:-$ADAPT_ROOT/results-targets}"
TRIGGERS_STR="${TRIGGERS_STR:-badnets blended wanet sig}"
TARGETS_STR="${TARGETS_STR:-1 3}"
SEEDS_STR="${SEEDS_STR:-0 1 2}"
N_FITS="${N_FITS:-500,1000,2000,5000}"
FPRS="${FPRS:-0.01,0.02,0.05,0.10}"
BETAS="${BETAS:-0.25,0.5,0.75,1.0}"

cd "$ADAPT_ROOT"
for target in $TARGETS_STR; do
  echo "=== E20 target=$target robustness grid ==="
  TARGET_LABEL="$target" \
  TRIGGERS_STR="$TRIGGERS_STR" \
  SEEDS_STR="$SEEDS_STR" \
  N_FITS="$N_FITS" \
  FPRS="$FPRS" \
  BETAS="$BETAS" \
  T2_RESULTS="$T2_TARGET_RESULTS" \
  OUTPUT_ROOT="$ADAPT_TARGET_RESULTS" \
  bash scripts/run_e20.sh

  python -m src.collect_e20 \
    --root "$ADAPT_TARGET_RESULTS" \
    --target_label "$target" \
    --seeds "$(echo "$SEEDS_STR" | tr ' ' ',')" \
    --n_fit 2000 \
    --fpr 0.10 \
    --beta 1.0
done
