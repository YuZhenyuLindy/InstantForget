#!/usr/bin/env bash
# E20: MAHARESET robustness grid over n_fit × FPR × beta.
# Reuses existing target-0 checkpoints. No retraining.
set -euo pipefail
cd "$(dirname "$0")/.."

TRIGGERS_STR="${TRIGGERS_STR:-badnets blended wanet sig}"
SEEDS_STR="${SEEDS_STR:-0 1 2}"
TARGET_LABEL="${TARGET_LABEL:-0}"
N_FITS="${N_FITS:-500,1000,2000,5000}"
FPRS="${FPRS:-0.01,0.02,0.05,0.10}"
BETAS="${BETAS:-0.25,0.5,0.75,1.0}"
LOG_ROOT=results/_logs
mkdir -p "$LOG_ROOT"
T2_RESULTS="${T2_RESULTS:-../T2-phase-transition/results}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results}"
PY_PATH="../T2-phase-transition:."

for trig in $TRIGGERS_STR; do
    for seed in $SEEDS_STR; do
        run_tag="$trig"
        if [[ "$TARGET_LABEL" != "0" ]]; then
            run_tag="${trig}_t${TARGET_LABEL}"
        fi
        [[ -f "$T2_RESULTS/${run_tag}__${seed}/ckpt.pt" ]] || { echo "[skip] no ckpt $run_tag $seed"; continue; }
        mkdir -p "$OUTPUT_ROOT/_logs"
        echo "[run] E20 $run_tag seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e20_robustness_grid \
            --trigger "$trig" --target_label "$TARGET_LABEL" --run_tag "$run_tag" \
            --seed "$seed" --t2_results "$T2_RESULTS" --output_root "$OUTPUT_ROOT" \
            --n_fits "$N_FITS" --fprs "$FPRS" --betas "$BETAS" \
            > "$OUTPUT_ROOT/_logs/e20_${run_tag}__${seed}.log" 2>&1 || { echo "[FAIL] see $OUTPUT_ROOT/_logs/e20_${run_tag}__${seed}.log"; continue; }
    done
done

echo ""
echo "=== E20 robustness best guarded point per cell ==="
echo "trigger,target,seed,n_fit,fpr,beta,test_fpr,trig_tpr,asr,acc,acc@target"
for trig in $TRIGGERS_STR; do
    for seed in $SEEDS_STR; do
        run_tag="$trig"
        if [[ "$TARGET_LABEL" != "0" ]]; then
            run_tag="${trig}_t${TARGET_LABEL}"
        fi
        j="$OUTPUT_ROOT/${run_tag}__${seed}/e20_robustness_grid.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); b=d['best_by_guarded_score']
print(f\"{d['trigger']},{d['target_label']},{d['seed']},{b['n_fit']},{b['fpr_target']:.2f},{b['beta']:.2f},\"
      f\"{b['test_fpr']:.3f},{b['trig_tpr']:.3f},{b['asr']:.3f},{b['acc_overall']:.3f},{b['acc_target']:.3f}\")
"
    done
done
