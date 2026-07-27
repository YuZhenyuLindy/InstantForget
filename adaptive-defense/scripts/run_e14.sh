#!/usr/bin/env bash
# E14: weight-space target-row edit — does it escape the feature-space barrier?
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
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
        echo "[run] $trig seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e14_weightspace \
            --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
            > "$LOG_ROOT/e14_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
    done
done

echo ""
echo "=== E14 weight-space escape summary (best config, κ=1.0) ==="
echo "trigger,seed,frac_delta_outside,best_r,best_a,asr,acc_overall,acc@target,escape?"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e14_weightspace.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); b=d['best']
esc='ESCAPE' if (b['asr']<0.2 and b['acc_target']>0.85) else 'no'
print(f\"{d['trigger']},{d['seed']},{b['frac_delta_outside_Tkeep']:.3f},{b['r']},{b['alpha']},\"
      f\"{b['asr']:.3f},{b['acc_overall']:.3f},{b['acc_target']:.3f},{esc}\")
"
    done
done
