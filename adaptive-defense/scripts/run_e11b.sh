#!/usr/bin/env bash
# E11b: gated SVD projection (honest selective defense) with acc_clean@target metric.
set -euo pipefail
cd "$(dirname "$0")/.."

TRIGGERS=(badnets blended wanet sig)
SEEDS=(0 1 2)
LOG_ROOT=results/_logs
mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"
PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip] no ckpt $trig $seed"; continue; }
        echo "[run] $trig seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e11b_gated \
            --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
            > "$LOG_ROOT/e11b_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
    done
done

echo ""
echo "=== E11b gated summary (best α, κ=1.0) ==="
echo "trigger,seed,gate_catch_trig,best_a,asr,acc_overall,acc@target,dacc@target,J"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e11b_gated.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); b=d['best']
print(f\"{d['trigger']},{d['seed']},{d['gated_trig_frac']:.3f},{b['alpha']},{b['asr']:.3f},\"
      f\"{b['acc_overall']:.3f},{b['acc_target']:.3f},{b['dacc_target']:+.3f},{b['j']:.3f}\")
"
    done
done
