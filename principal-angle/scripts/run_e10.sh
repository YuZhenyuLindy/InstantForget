#!/usr/bin/env bash
# E10: logit margin & delta-logit quantification per trigger.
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
        [[ -f "$T2_RESULTS/${trig}__${seed}/ckpt.pt" ]] || {
            echo "[skip] missing $T2_RESULTS/${trig}__${seed}/ckpt.pt"; continue;
        }
        log="$LOG_ROOT/e10_${trig}__${seed}.log"
        echo "[run] $trig seed=$seed → $log"
        PYTHONPATH="$PY_PATH" python -m src.run_e10 \
            --trigger "$trig" --seed "$seed" \
            --t2_results "$T2_RESULTS" \
            > "$log" 2>&1 || { echo "[FAIL] see $log"; continue; }
    done
done

echo ""
echo "=== E10 summary (κ-free) ==="
echo "trigger,baseline_margin_mean,baseline_pred_target_rate,k1_Δlogit_mean,k1_flipped_frac,k9_Δlogit_mean,k9_flipped_frac"
for trig in "${TRIGGERS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        j="results/${trig}__${seed}/logit_stats.json"
        [[ -f "$j" ]] && python3 -c "
import json
d = json.load(open('$j'))
b = d['baseline']
k1 = d['per_k']['1']; k9 = d['per_k']['9']
print(f\"{d['trigger']},{b['margin_mean']:.4f},{b['predicted_target_rate']:.4f},\"
      f\"{k1['delta_logit_target_mean']:.4f},{k1['fraction_margin_exceeded']:.4f},\"
      f\"{k9['delta_logit_target_mean']:.4f},{k9['fraction_margin_exceeded']:.4f}\")
"
    done
done
