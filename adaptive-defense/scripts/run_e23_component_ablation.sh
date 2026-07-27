#!/usr/bin/env bash
# E23: clean-only component ablation. Reuses existing T2 checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."

TRIGGERS_STR="${TRIGGERS_STR:-badnets blended wanet sig}"
SEEDS_STR="${SEEDS_STR:-0 1 2}"
TARGET_LABEL="${TARGET_LABEL:-0}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"
T2_RESULTS="${T2_RESULTS:-../T2-phase-transition/results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e23}"
PY_PATH="../T2-phase-transition:."

mkdir -p "$OUTPUT_ROOT/_logs"

for trig in $TRIGGERS_STR; do
    for seed in $SEEDS_STR; do
        run_tag="$trig"
        if [[ "$TARGET_LABEL" != "0" ]]; then
            run_tag="${trig}_t${TARGET_LABEL}"
        fi
        if [[ ! -f "$T2_RESULTS/${run_tag}__${seed}/ckpt.pt" ]]; then
            echo "[skip] no ckpt $T2_RESULTS/${run_tag}__${seed}/ckpt.pt"
            continue
        fi
        echo "[run] E23 $run_tag seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e23_component_ablation \
            --trigger "$trig" \
            --seed "$seed" \
            --target_label "$TARGET_LABEL" \
            --run_tag "$run_tag" \
            --n_fit "$N_FIT" \
            --fpr "$FPR" \
            --beta "$BETA" \
            --batch_size "$BATCH_SIZE" \
            --device "$DEVICE" \
            --t2_results "$T2_RESULTS" \
            --output_root "$OUTPUT_ROOT" \
            > "$OUTPUT_ROOT/_logs/e23_${run_tag}__${seed}.log" 2>&1 || {
                echo "[FAIL] see $OUTPUT_ROOT/_logs/e23_${run_tag}__${seed}.log"
                continue
            }
    done
done

echo ""
echo "=== E23 component ablation summary ==="
PYTHONPATH="$PY_PATH" python -m src.collect_e23 --root "$OUTPUT_ROOT"
