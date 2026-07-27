#!/usr/bin/env bash
# Clean retraining upper bound for CIFAR-10 trigger ASR.
# Run from experiments/extra or the repository root.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXTRA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXTRA_ROOT/../.." && pwd)"

T2_SRC="${T2_SRC:-$REPO_ROOT/experiments/T2-phase-transition/src}"
DATA_ROOT="${DATA_ROOT:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$EXTRA_ROOT/results-retrain}"
SEEDS_STR="${SEEDS_STR:-0,1,2}"
EPOCHS="${EPOCHS:-200}"
TARGET_LABEL="${TARGET_LABEL:-0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"

IFS=',' read -r -a SEEDS <<< "$SEEDS_STR"

cd "$EXTRA_ROOT"
for seed in "${SEEDS[@]}"; do
  echo "=== retrain upper bound seed=$seed target=$TARGET_LABEL ==="
  python -m src.run_retrain \
    --t2_src "$T2_SRC" \
    --data_root "$DATA_ROOT" \
    --epochs "$EPOCHS" \
    --target_label "$TARGET_LABEL" \
    --seed "$seed" \
    --batch_size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --out "$OUTPUT_ROOT/target${TARGET_LABEL}__seed${seed}"
done

python -m src.collect_retrain --root "$OUTPUT_ROOT" --target_label "$TARGET_LABEL"
