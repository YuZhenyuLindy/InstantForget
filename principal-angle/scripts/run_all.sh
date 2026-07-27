#!/usr/bin/env bash
# E09: principal angle + gradient alignment for all 4 triggers, seed=0.
# Requires T2 ckpts at ../T2-phase-transition/results/{trigger}__{seed}/ckpt.pt
#
# Run from experiments/principal-angle/ :
#   bash scripts/run_all.sh

set -euo pipefail
cd "$(dirname "$0")/.."

TRIGGERS=(badnets blended wanet sig)
SEEDS=(0)
LOG_ROOT=results/_logs
mkdir -p "$LOG_ROOT"

T2_RESULTS="../T2-phase-transition/results"
PY_PATH="../T2-phase-transition:."

for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        if [[ ! -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]]; then
            echo "[skip] missing $T2_RESULTS/${trig}__${seed}/ckpt.pt"
            continue
        fi
        log="$LOG_ROOT/${trig}__${seed}.log"
        echo "[run] $trig seed=$seed → $log"
        PYTHONPATH="$PY_PATH" python -m src.run_e09 \
            --trigger "$trig" --seed "$seed" \
            --t2_results "$T2_RESULTS" \
            > "$log" 2>&1 || {
                echo "[FAIL] $trig seed=$seed; see $log"; continue;
            }
    done
done

echo ""
echo "=== summary across triggers ==="
echo "trigger,rho_min_deg,rho_mean_deg,g_norm,align_g_U_top1,frac_g_in_U_1,frac_g_in_U_9,frac_g_in_T"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/principal_angle.json"
        if [[ -f "$j" ]]; then
            python3 -c "
import json, sys
d = json.load(open('$j'))
print(f\"{d['trigger']},{d['rho_min_deg']:.2f},{d['rho_mean_deg']:.2f},{d['g_norm']:.4f},{d['align_g_U_top1']:.4f},{d['frac_g_in_U']['1']:.4f},{d['frac_g_in_U']['9']:.4f},{d['frac_g_in_T']:.4f}\")
"
        fi
    done
done
