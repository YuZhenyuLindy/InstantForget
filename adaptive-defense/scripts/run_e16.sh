#!/usr/bin/env bash
# E16: MLP-gate + directional reset. Does a learned gate enable real defense?
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e16_mlpgate \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e16_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E16 MLP-gate + reset summary (want: asr LOW, acc@target HIGH simultaneously) ==="
echo "trigger,seed,best_b,asr,acc_overall,acc@target,gate_trig_fire,gate_clean_tgt_fire,verdict"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e16_mlpgate.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); b=d['best']; g=d['gate_fire_baseline']
v='SUCCESS' if (b['asr']<0.2 and b['acc_target']>0.85) else 'no'
print(f\"{d['trigger']},{d['seed']},{b['beta']},{b['asr']:.3f},{b['acc_overall']:.3f},\"
      f\"{b['acc_target']:.3f},{g['gate_trig_fire']:.3f},{g['gate_clean_target_fire']:.3f},{v}\")
"
done; done
