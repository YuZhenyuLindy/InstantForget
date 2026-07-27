#!/usr/bin/env bash
# E17: end-to-end MAHARESET vs baselines. The §7 main table.
set -euo pipefail
cd "$(dirname "$0")/.."
TRIGGERS=(badnets blended wanet sig); SEEDS=(0 1 2)
LOG_ROOT=results/_logs; mkdir -p "$LOG_ROOT"
T2_RESULTS="../T2-phase-transition/results"; PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip]"; continue; }
    echo "[run] $trig seed=$seed"
    PYTHONPATH="$PY_PATH" python -m src.run_e17_e2e \
        --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
        > "$LOG_ROOT/e17_${trig}__${seed}.log" 2>&1 || { echo "[FAIL]"; continue; }
done; done

echo ""
echo "=== E17 end-to-end: ASR / acc / acc@target per method (none | svd_proj | MAHARESET) ==="
echo "trigger,seed,none_asr,none_accT,svd_asr,svd_accT,OURS_asr,OURS_acc,OURS_accT"
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    j="results/${trig}__${seed}/e17_e2e.json"
    [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); M=d['methods']
n=M['none']; s=M['svd_proj']; o=M['mahareset']
print(f\"{d['trigger']},{d['seed']},{n['asr']:.3f},{n['acc_target']:.3f},\"
      f\"{s['asr']:.3f},{s['acc_target']:.3f},{o['asr']:.3f},{o['acc_overall']:.3f},{o['acc_target']:.3f}\")
"
done; done
