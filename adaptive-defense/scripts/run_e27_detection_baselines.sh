#!/usr/bin/env bash
# E27: inference-time DETECTION baselines (SCALE-UP, STRIP) vs our Mahalanobis gate.
#
# Runs on the EXISTING T2 poisoned checkpoints (no training). Reports AUROC and
# TPR @ matched FPR on the same held-out split as E19/E23.
#
# Usage (from experiments/adaptive-defense):
#   TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
#     bash scripts/run_e27_detection_baselines.sh
#
# Smoke run:
#   TRIGGERS_STR="badnets" SEEDS_STR="0" STRIP_OVERLAY=8 \
#     bash scripts/run_e27_detection_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/.."

read -r -a TRIGGERS <<< "${TRIGGERS_STR:-badnets blended wanet sig}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"

TARGET_LABEL="${TARGET_LABEL:-0}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
SCALEUP_SCALES="${SCALEUP_SCALES:-2,3,4,5,6}"
STRIP_OVERLAY="${STRIP_OVERLAY:-20}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e27}"
T2_RESULTS="${T2_RESULTS:-../T2-phase-transition/results}"
PY_PATH="../T2-phase-transition:."

mkdir -p "$OUTPUT_ROOT/_logs"

for trigger in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "=== E27 trigger=$trigger seed=$seed target=$TARGET_LABEL ==="
        PYTHONPATH="$PY_PATH" python -m src.run_e27_detection_baselines \
            --trigger "$trigger" \
            --seed "$seed" \
            --target_label "$TARGET_LABEL" \
            --n_fit "$N_FIT" \
            --fpr "$FPR" \
            --scaleup_scales "$SCALEUP_SCALES" \
            --strip_overlay "$STRIP_OVERLAY" \
            --device "$DEVICE" \
            --t2_results "$T2_RESULTS" \
            --output_root "$OUTPUT_ROOT" \
            > "$OUTPUT_ROOT/_logs/e27_${trigger}__${seed}.log" 2>&1 \
            || { echo "[FAIL] see $OUTPUT_ROOT/_logs/e27_${trigger}__${seed}.log"; continue; }
    done
done

echo ""
echo "=== E27 detection-baseline summary ==="
PYTHONPATH="$PY_PATH" python -m src.collect_e27 --root "$OUTPUT_ROOT"
