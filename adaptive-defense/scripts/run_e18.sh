#!/usr/bin/env bash
# E18: multi-layer Mahalanobis — does a shallow layer catch WaNet?
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e18_multilayer \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e18_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E18 per-layer tpr_triggered (find which layer catches WaNet) + Bonferroni-OR ==="
echo "trigger,seed,L4.0,L4.1,L5.0,L5.1,L6.0,L6.1,L7.0,L7.1,penult,bonfOR_tpr,bonfOR_fpr"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e18_multilayer.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); pl=d['per_layer']
L=['backbone.4.0','backbone.4.1','backbone.5.0','backbone.5.1','backbone.6.0','backbone.6.1','backbone.7.0','backbone.7.1','penult']
vals=','.join(f\"{pl[k]['tpr_triggered']:.2f}\" for k in L)
b=d['bonf_or']
print(f\"{d['trigger']},{d['seed']},{vals},{b['tpr']:.2f},{b['fpr']:.2f}\")
"
done; done
