#!/usr/bin/env bash
# E25: backbone generalization for InstantForget.
#
# Recommended strong-accept run:
#   ARCHES_STR="resnet34 vgg16_bn mobilenet_v2 densenet121" TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
#     bash scripts/run_e25_backbone_generalization.sh
#
# Full architecture sweep:
#   ARCHES_STR="resnet18 resnet34 vgg11_bn vgg16_bn mobilenet_v2 densenet121 efficientnet_b0 shufflenet_v2" \
#   TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
#     bash scripts/run_e25_backbone_generalization.sh
#
# Practical note:
#   vgg16_bn and densenet121 are heavier; mobilenet_v2 and shufflenet_v2 are good
#   fast sanity checks. For the paper, at least one residual, one VGG-style, and one
#   mobile/dense architecture is enough to answer the architecture-generalization
#   reviewer question.
#
# Faster smoke run:
#   ARCHES_STR="vgg16_bn" TRIGGERS_STR="badnets blended" SEEDS_STR="0" EPOCHS=2 \
#     bash scripts/run_e25_backbone_generalization.sh
set -euo pipefail
cd "$(dirname "$0")/.."

read -r -a ARCHES <<< "${ARCHES_STR:-resnet34 vgg16_bn mobilenet_v2 densenet121}"
read -r -a TRIGGERS <<< "${TRIGGERS_STR:-badnets blended wanet sig}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"

DATA_ROOT="${DATA_ROOT:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e25-backbone}"
TARGET_LABEL="${TARGET_LABEL:-0}"
EPOCHS="${EPOCHS:-200}"
LR="${LR:-0.1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
DEVICE="${DEVICE:-cuda}"
PY_PATH="../T2-phase-transition:."

mkdir -p "$OUTPUT_ROOT/_logs"

for arch in "${ARCHES[@]}"; do
    for trigger in "${TRIGGERS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            echo "=== E25 arch=$arch trigger=$trigger seed=$seed target=$TARGET_LABEL ==="
            PYTHONPATH="$PY_PATH" python -m src.run_e25_backbone_generalization \
                --arch "$arch" \
                --trigger "$trigger" \
                --seed "$seed" \
                --target_label "$TARGET_LABEL" \
                --data_root "$DATA_ROOT" \
                --output_root "$OUTPUT_ROOT" \
                --epochs "$EPOCHS" \
                --lr "$LR" \
                --batch_size "$BATCH_SIZE" \
                --n_fit "$N_FIT" \
                --fpr "$FPR" \
                --beta "$BETA" \
                --device "$DEVICE" \
                > "$OUTPUT_ROOT/_logs/e25_${arch}_${trigger}__${seed}.log" 2>&1 \
                || { echo "[FAIL] see $OUTPUT_ROOT/_logs/e25_${arch}_${trigger}__${seed}.log"; continue; }
        done
    done
done

echo ""
echo "=== E25 backbone generalization summary ==="
PYTHONPATH="$PY_PATH" python -m src.collect_e25 --root "$OUTPUT_ROOT"
