#!/usr/bin/env bash
# Causal-tracing-cv Phase 1 sweep.
# Requires: corresponding T2 checkpoints exist at ../T2-phase-transition/results/<trigger>__<seed>/ckpt.pt
#
# Run from experiments/causal-tracing-cv/ :
#   bash scripts/run_all.sh

set -euo pipefail
mkdir -p "$(dirname "$0")/../scripts"
cd "$(dirname "$0")/.."

TRIGGERS=(badnets blended wanet sig)
SEEDS=(0 1 2)
LOG_ROOT=results/_sweep_logs
mkdir -p "$LOG_ROOT"

T2_RESULTS="../T2-phase-transition/results"
PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        ckpt="$T2_RESULTS/${trig}__${seed}/ckpt.pt"
        if [[ ! -f "$ckpt" ]]; then
            echo "[skip] missing $ckpt (run T2 train.py first)"
            continue
        fi
        log="$LOG_ROOT/${trig}__${seed}.log"
        echo "[run] trig=$trig seed=$seed → $log"
        PYTHONPATH="$PY_PATH" python -m src.run_phase1 \
            --trigger "$trig" --seed "$seed" --max_n 1000 \
            --t2_results "$T2_RESULTS" \
            > "$log" 2>&1 || {
                echo "[FAIL] $trig seed=$seed; see $log"; continue;
            }
    done
done

echo "[analyze] generating CT-main figure..."
PYTHONPATH="$PY_PATH" python -m src.analyze \
    --results_root results --out results/_figures/CT-main.png

echo "[done] inspect results/_figures/CT-main.png for layer-locality verdict."
