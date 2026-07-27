#!/usr/bin/env bash
# E15: empirical TV (best-gate error) for triggered-vs-clean-target separability.
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e15_tv \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e15_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E15 TV summary (triggered-vs-target should be HARD; control should be EASY) ==="
echo "trigger,seed,trig_vs_tgt_acc,TV_lb,control_acc,pipeline_ok"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e15_tv.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); m=d['triggered_vs_target']; c=d['control_target_vs_nontarget']
ok='OK' if c['best_acc']>0.9 else 'SUSPECT'
print(f\"{d['trigger']},{d['seed']},{m['best_acc']:.3f},{m['tv_lower_bound']:.3f},{c['best_acc']:.3f},{ok}\")
"
done; done
