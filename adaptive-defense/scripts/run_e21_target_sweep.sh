#!/usr/bin/env bash
# E21: Multi-target-label stress test.
#
# This trains new poisoned checkpoints for nonzero target labels, then runs the unbiased
# E19 MAHARESET evaluation on them. Defaults are intentionally modest; expand via env vars:
#   TARGETS_STR="1 3 7" SEEDS_STR="0 1 2" TRIGGERS_STR="badnets blended wanet sig" bash scripts/run_e21_target_sweep.sh
set -euo pipefail

ADAPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ADAPT_ROOT/../.." && pwd)"
T2_ROOT="$REPO_ROOT/experiments/T2-phase-transition"
T2_TARGET_RESULTS="${T2_TARGET_RESULTS:-$T2_ROOT/results-targets}"
ADAPT_TARGET_RESULTS="${ADAPT_TARGET_RESULTS:-$ADAPT_ROOT/results-targets}"

TRIGGERS_STR="${TRIGGERS_STR:-badnets blended wanet sig}"
TARGETS_STR="${TARGETS_STR:-1 3}"
SEEDS_STR="${SEEDS_STR:-0 1 2}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
LOG_ROOT="$ADAPT_TARGET_RESULTS/_logs"
mkdir -p "$LOG_ROOT" "$T2_TARGET_RESULTS"

echo "T2_TARGET_RESULTS=$T2_TARGET_RESULTS"
echo "ADAPT_TARGET_RESULTS=$ADAPT_TARGET_RESULTS"
echo "E19 config: n_fit=$N_FIT fpr=$FPR beta=$BETA"

echo ""
echo "=== Step 1: train target-label checkpoints ==="
cd "$T2_ROOT"
for target in $TARGETS_STR; do
    for trig in $TRIGGERS_STR; do
        for seed in $SEEDS_STR; do
            run_tag="${trig}_t${target}"
            if [[ -f "$T2_TARGET_RESULTS/${run_tag}__${seed}/sweep.csv" ]]; then
                echo "[skip train] $run_tag seed=$seed"
                continue
            fi
            echo "[train] trigger=$trig target=$target seed=$seed"
            PYTHONPATH=. python -m src.train \
                --config configs/default.yaml \
                --trigger.kind "$trig" \
                --target_label "$target" \
                --seed "$seed" \
                --output_root "$T2_TARGET_RESULTS" \
                > "$LOG_ROOT/train_${run_tag}__${seed}.log" 2>&1 || {
                    echo "[FAIL train] see $LOG_ROOT/train_${run_tag}__${seed}.log"
                    continue
                }
        done
    done
done

echo ""
echo "=== Step 2: unbiased E19 evaluation on target-label checkpoints ==="
cd "$ADAPT_ROOT"
for target in $TARGETS_STR; do
    for trig in $TRIGGERS_STR; do
        for seed in $SEEDS_STR; do
            run_tag="${trig}_t${target}"
            [[ -f "$T2_TARGET_RESULTS/${run_tag}__${seed}/ckpt.pt" ]] || { echo "[skip eval] no ckpt $run_tag seed=$seed"; continue; }
            echo "[eval] $run_tag seed=$seed"
            PYTHONPATH="../T2-phase-transition:." python -m src.run_e19_unbiased \
                --trigger "$trig" \
                --target_label "$target" \
                --run_tag "$run_tag" \
                --seed "$seed" \
                --n_fit "$N_FIT" \
                --fpr "$FPR" \
                --beta "$BETA" \
                --t2_results "$T2_TARGET_RESULTS" \
                --output_root "$ADAPT_TARGET_RESULTS" \
                --force \
                > "$LOG_ROOT/e19_${run_tag}__${seed}.log" 2>&1 || {
                    echo "[FAIL eval] see $LOG_ROOT/e19_${run_tag}__${seed}.log"
                    continue
                }
        done
    done
done

echo ""
echo "=== E21 target sweep summary ==="
echo "trigger,target,seed,test_fpr,none_asr,svd_asr,OURS_asr,OURS_acc,OURS_accT"
for target in $TARGETS_STR; do
    for trig in $TRIGGERS_STR; do
        for seed in $SEEDS_STR; do
            run_tag="${trig}_t${target}"
            j="$ADAPT_TARGET_RESULTS/${run_tag}__${seed}/e19_unbiased.json"
            [[ -f "$j" ]] && python3 -c "
import json
d=json.load(open('$j')); M=d['methods']
print(f\"{d['trigger']},{d['target_label']},{d['seed']},{d['test_fpr']:.3f},\"
      f\"{M['none']['asr']:.3f},{M['svd_proj']['asr']:.3f},\"
      f\"{M['mahareset']['asr']:.3f},{M['mahareset']['acc_overall']:.3f},{M['mahareset']['acc_target']:.3f}\")
"
        done
    done
done
