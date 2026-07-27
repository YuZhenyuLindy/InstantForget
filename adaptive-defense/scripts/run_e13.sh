#!/usr/bin/env bash
# E13 (P3): OOD-gate vs SVD-gate diagnostic + L2 reset. The decisive collinearity test.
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
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip] no ckpt"; continue; }
        echo "[run] $trig seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e13_oodgate \
            --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
            > "$LOG_ROOT/e13_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
    done
done

echo ""
echo "=== E13 gate-separation diagnostic (clean_target_fire should be LOW, trig_fire HIGH) ==="
echo "trigger,seed,SVD_ct_fire,SVD_trig_fire,OOD_ct_fire,OOD_trig_fire,OOD_best_asr,OOD_best_acc@target"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e13_oodgate.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j'))
s=d['gates']['svd']['rates']; o=d['gates']['ood']['rates']
ob=d['gates']['ood']['best']
print(f\"{d['trigger']},{d['seed']},{s['clean_target_fire']:.2f},{s['trig_nontarget_fire']:.2f},\"
      f\"{o['clean_target_fire']:.2f},{o['trig_nontarget_fire']:.2f},{ob['asr']:.3f},{ob['acc_target']:.3f}\")
"
    done
done
