#!/usr/bin/env bash
# E11 Lever-1: SVD-of-D vs gradient-optimal (L1) projection, all 4 triggers x 3 seeds.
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
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || { echo "[skip] no ckpt $trig $seed"; continue; }
        log="$LOG_ROOT/e11_${trig}__${seed}.log"
        echo "[run] $trig seed=$seed"
        PYTHONPATH="$PY_PATH" python -m src.run_e11_L1 \
            --trigger "$trig" --seed "$seed" --t2_results "$T2_RESULTS" \
            > "$log" 2>&1 || { echo "[FAIL] see $log"; continue; }
    done
done

echo ""
echo "=== E11 L1 vs SVD summary (best J per editor, κ=1.0) ==="
echo "trigger,seed,align,J_SVD,J_L1,L1_minus_SVD"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/e11_L1.json"
        [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j'))
js=d['SVD']['best']['j']; jl=d['L1']['best']['j']
print(f\"{d['trigger']},{d['seed']},{d['align_uSVD_uL1']:.3f},{js:.3f},{jl:.3f},{jl-js:+.3f}\")
"
    done
done
