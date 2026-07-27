#!/usr/bin/env bash
# Adaptive detector-evasion stress test.
# Run from experiments/adaptive-defense.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e24-adaptive}"
TRIGGERS_STR="${TRIGGERS_STR:-badnets,blended,wanet,sig}"
SEEDS_STR="${SEEDS_STR:-0,1,2}"
LAMBDAS_STR="${LAMBDAS_STR:-1.0}"
TARGET_LABEL="${TARGET_LABEL:-0}"
EPOCHS="${EPOCHS:-200}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-20}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"

IFS=',' read -r -a TRIGGERS <<< "$TRIGGERS_STR"
IFS=',' read -r -a SEEDS <<< "$SEEDS_STR"
IFS=',' read -r -a LAMBDAS <<< "$LAMBDAS_STR"

for trigger in "${TRIGGERS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for lambda_compact in "${LAMBDAS[@]}"; do
      echo "=== E24 trigger=$trigger seed=$seed lambda=$lambda_compact target=$TARGET_LABEL ==="
      python -m src.run_e24_adaptive_attack \
        --trigger "$trigger" \
        --seed "$seed" \
        --target_label "$TARGET_LABEL" \
        --lambda_compact "$lambda_compact" \
        --epochs "$EPOCHS" \
        --warmup_epochs "$WARMUP_EPOCHS" \
        --n_fit "$N_FIT" \
        --fpr "$FPR" \
        --beta "$BETA" \
        --batch_size "$BATCH_SIZE" \
        --data_root "$DATA_ROOT" \
        --output_root "$OUTPUT_ROOT" \
        --device "$DEVICE"
    done
  done
done

python -m src.collect_e24 --root "$OUTPUT_ROOT"
