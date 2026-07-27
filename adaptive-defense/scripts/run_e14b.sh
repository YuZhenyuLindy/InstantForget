#!/usr/bin/env bash
# E14b: full-delta weight edit α-sweep → Pareto. seed=0 enough for the curve; add 1,2 for bands.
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
        PYTHONPATH="$PY_PATH" python -m src.run_e14b_pareto \
            --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
            > "$LOG_ROOT/e14b_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
    done
done

echo ""
echo "=== E14b best-joint point (can ASR<0.2 AND acc@target>0.85 simultaneously?) ==="
echo "trigger,seed,best_alpha,asr,acc@target,simultaneous?"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e14b_pareto.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); c=d['curve']
b=min(c,key=lambda r:r['asr']+(1-r['acc_target']))
sim='YES' if (b['asr']<0.2 and b['acc_target']>0.85) else 'NO'
print(f\"{d['trigger']},{d['seed']},{b['alpha']:.2f},{b['asr']:.3f},{b['acc_target']:.3f},{sim}\")
"
    done
done
