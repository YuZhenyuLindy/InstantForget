#!/usr/bin/env bash
# E16b: clean-only anomaly detection — can the defender (no triggered samples) detect
# triggered inputs? Complements E16 (supervised mlp-gate). This is the impossibility decider.
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e16_cleanonly \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e16b_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E16b clean-only detection (tpr_triggered @ fpr_clean=0.05; HIGH=method, ~0.05=impossibility) ==="
echo "trigger,seed,maha_global,maha_target,knn,pca_recon,ocsvm,BEST,verdict"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e16_cleanonly.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); D=d['detectors']
def g(n): return D.get(n,{}).get('tpr_triggered',float('nan'))
bt=d['best_tpr_triggered']
v='METHOD' if bt>0.5 else ('IMPOSS' if bt<0.2 else 'WEAK')
print(f\"{d['trigger']},{d['seed']},{g('maha_global'):.2f},{g('maha_target'):.2f},{g('knn_density'):.2f},{g('pca_recon'):.2f},{g('ocsvm_rbf'):.2f},{bt:.2f},{v}\")
"
done; done
