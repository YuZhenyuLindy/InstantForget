#!/usr/bin/env bash
# E15b: verify E15 separability — rule out class leakage + overfit.
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e15b_verify \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e15b_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E15b verification (REAL needs BOTH high; class-leakage = first high second low) ==="
echo "trigger,seed,trig_vs_TARGET,train_test_gap,trig_vs_NONtarget,verdict"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e15b_verify.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j'))
m=d['trig_vs_target']; c=d['trig_vs_nontarget_control']
gap=m['train_bal']-m['test_bal']
real = m['test_bal']>0.8 and c['test_bal']>0.8
leak = m['test_bal']>0.8 and c['test_bal']<0.65
v='REAL' if real else ('LEAKAGE' if leak else 'AMBIG')
print(f\"{d['trigger']},{d['seed']},{m['test_bal']:.3f},{gap:+.3f},{c['test_bal']:.3f},{v}\")
"
done; done
