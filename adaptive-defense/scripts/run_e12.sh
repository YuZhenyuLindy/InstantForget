#!/usr/bin/env bash
# E12 Lever-2: gated directional reset. Tests nontarget_mean M_n by default.
set -euo pipefail
cd "$(dirname "$0")/.."

TRIGGERS=(badnets blended wanet sig)
SEEDS=(0 1 2)
MN_MODE="${1:-nontarget_mean}"   # or global_mean
LOG_ROOT=results/_logs
mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"
PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip] no ckpt $trig $seed"; continue; }
        echo "[run] $trig seed=$seed mn=$MN_MODE"
        PYTHONPATH="$PY_PATH" python -m src.run_e12_L2 \
            --trigger "$trig" --seed "$seed" --mn_mode "$MN_MODE" \
            --t2_results "$T2_RESULTS" \
            > "$LOG_ROOT/e12_${trig}__${seed}_${MN_MODE}.log" 2>&1 || { echo "[FAIL]"; continue; }
    done
done

echo ""
echo "=== E12 L2 directional reset summary (mn=$MN_MODE, best β, κ=1.0) ==="
echo "trigger,seed,gate_catch,best_b,asr,acc_overall,acc@target,dacc@target,J"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e12_L2_${MN_MODE}.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); b=d['best']
print(f\"{d['trigger']},{d['seed']},{d['gate_catch_trig']:.3f},{b['beta']},{b['asr']:.3f},\"
      f\"{b['acc_overall']:.3f},{b['acc_target']:.3f},{b['dacc_target']:+.3f},{b['j']:.3f}\")
"
    done
done
