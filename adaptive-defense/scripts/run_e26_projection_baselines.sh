#!/usr/bin/env bash
# E26: feature/weight-space projection baselines (svd / LEACE / DAMP-adapted) vs MAHARESET.
#
# Runs on the EXISTING T2 poisoned checkpoints (no training). Mirrors the E19 unbiased
# protocol and the E20 fixed operating point (n_fit=2000, fpr=0.10, beta=1.0).
#
# Usage (from experiments/adaptive-defense):
#   TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
#     bash scripts/run_e26_projection_baselines.sh
#
# Smoke run:
#   TRIGGERS_STR="badnets" SEEDS_STR="0" bash scripts/run_e26_projection_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/.."

read -r -a TRIGGERS <<< "${TRIGGERS_STR:-badnets blended wanet sig}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"

TARGET_LABEL="${TARGET_LABEL:-0}"
N_FIT="${N_FIT:-2000}"
N_PAIRED="${N_PAIRED:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
SVD_ALPHA="${SVD_ALPHA:-1.0}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e26}"
T2_RESULTS="${T2_RESULTS:-../T2-phase-transition/results}"
PY_PATH="../T2-phase-transition:."

mkdir -p "$OUTPUT_ROOT/_logs"

for trigger in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "=== E26 trigger=$trigger seed=$seed target=$TARGET_LABEL ==="
        PYTHONPATH="$PY_PATH" python -m src.run_e26_projection_baselines \
            --trigger "$trigger" \
            --seed "$seed" \
            --target_label "$TARGET_LABEL" \
            --n_fit "$N_FIT" \
            --n_paired "$N_PAIRED" \
            --fpr "$FPR" \
            --beta "$BETA" \
            --svd_alpha "$SVD_ALPHA" \
            --device "$DEVICE" \
            --t2_results "$T2_RESULTS" \
            --output_root "$OUTPUT_ROOT" \
            > "$OUTPUT_ROOT/_logs/e26_${trigger}__${seed}.log" 2>&1 \
            || { echo "[FAIL] see $OUTPUT_ROOT/_logs/e26_${trigger}__${seed}.log"; continue; }
    done
done

echo ""
echo "=== E26 projection-baseline summary ==="
PYTHONPATH="$PY_PATH" python -m src.collect_e26 --root "$OUTPUT_ROOT"
