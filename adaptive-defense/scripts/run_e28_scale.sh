#!/usr/bin/env bash
# E28: scale-up of InstantForget to Tiny-ImageNet with larger CNN + ViT backbones.
#
# Step 0 (once): prepare the dataset into an ImageFolder layout.
#   python ../T2-phase-transition/scripts/prepare_tinyimagenet.py \
#       --out_root ../T2-phase-transition/data/tiny-imagenet-200-if
#
# Recommended strong-accept run (answers "only CIFAR-10 + ResNet-18" reviewer gap):
#   DATA_ROOT=../T2-phase-transition/data/tiny-imagenet-200-if \
#   ARCHES_STR="resnet50 vit_small" TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
#     bash scripts/run_e28_scale.sh
#
# Add the pretrained ViT-B/16 (needs 224px, more compute) as an extra column:
#   DATA_ROOT=... ARCHES_STR="vit_b16" PRETRAINED=1 IMG_SIZE=224 BATCH_SIZE=64 EPOCHS=15 \
#   TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" bash scripts/run_e28_scale.sh
#
# Fast smoke run (sanity only):
#   DATA_ROOT=... ARCHES_STR="resnet18" TRIGGERS_STR="badnets" SEEDS_STR="0" EPOCHS=2 \
#     bash scripts/run_e28_scale.sh
set -euo pipefail
cd "$(dirname "$0")/.."

read -r -a ARCHES <<< "${ARCHES_STR:-resnet50 vit_small}"
read -r -a TRIGGERS <<< "${TRIGGERS_STR:-badnets blended wanet sig}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT to the prepared Tiny-ImageNet ImageFolder root}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e28-scale}"
DATASET_TAG="${DATASET_TAG:-tinyimagenet}"
TARGET_LABEL="${TARGET_LABEL:-0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-128}"
IMG_SIZE="${IMG_SIZE:-0}"          # 0 = backbone default (64 for cnn/vit_small, 224 for vit_b16)
N_FIT="${N_FIT:-4000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PRETRAINED="${PRETRAINED:-0}"
PY_PATH="../T2-phase-transition:."

PRETRAINED_FLAG=""
[ "$PRETRAINED" = "1" ] && PRETRAINED_FLAG="--pretrained"

mkdir -p "$OUTPUT_ROOT/_logs"

for arch in "${ARCHES[@]}"; do
    for trigger in "${TRIGGERS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            tag="${DATASET_TAG}_${arch}_${trigger}__${seed}"
            echo "=== E28 arch=$arch trigger=$trigger seed=$seed ==="
            PYTHONPATH="$PY_PATH" python -m src.run_e28_scale \
                --arch "$arch" \
                --trigger "$trigger" \
                --seed "$seed" \
                --target_label "$TARGET_LABEL" \
                --data_root "$DATA_ROOT" \
                --output_root "$OUTPUT_ROOT" \
                --dataset_tag "$DATASET_TAG" \
                --img_size "$IMG_SIZE" \
                --epochs "$EPOCHS" \
                --batch_size "$BATCH_SIZE" \
                --n_fit "$N_FIT" \
                --fpr "$FPR" \
                --beta "$BETA" \
                --num_workers "$NUM_WORKERS" \
                --device "$DEVICE" \
                $PRETRAINED_FLAG \
                > "$OUTPUT_ROOT/_logs/${tag}.log" 2>&1 \
                || { echo "[FAIL] see $OUTPUT_ROOT/_logs/${tag}.log"; continue; }
        done
    done
done

echo ""
echo "=== E28 scale-up summary ==="
PYTHONPATH="$PY_PATH" python -m src.collect_e28 --root "$OUTPUT_ROOT"
