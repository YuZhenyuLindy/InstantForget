#!/usr/bin/env bash
# E22: cross-domain clean-only InstantForget experiments.
#
# Required data roots:
#   MODELNET_ROOT=/path/to/ModelNet10_or_ModelNet40
#   BRAIN_MRI_ROOT=/path/to/brain_mri_imagefolder
#   COVID_ROOT=/path/to/covid_radiography_imagefolder
#
# ImageFolder layouts:
#   root/train/<class>/* and root/test/<class>/*
#   OR root/<class>/*, in which case this script's Python runner creates a fixed split.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/data}"
SEEDS_STR="${SEEDS_STR:-0 1 2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results-e22}"
DEVICE="${DEVICE:-cuda}"
TARGET_LABEL="${TARGET_LABEL:-0}"
MODELNET_DATASET="${MODELNET_DATASET:-modelnet10}"
N_FIT="${N_FIT:-2000}"
FPR="${FPR:-0.10}"
BETA="${BETA:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"

MODELNET_ROOT="${MODELNET_ROOT:-$DATA_ROOT/ModelNet10}"
BRAIN_MRI_ROOT="${BRAIN_MRI_ROOT:-$DATA_ROOT/BrainMRI}"
COVID_ROOT="${COVID_ROOT:-$DATA_ROOT/COVID-19_Radiography}"

if [[ "$MODELNET_DATASET" == "modelnet40" && "${MODELNET_ROOT}" == "$DATA_ROOT/ModelNet10" ]]; then
    MODELNET_ROOT="$DATA_ROOT/ModelNet40"
fi

mkdir -p "$OUTPUT_ROOT/_logs"

if [[ "$AUTO_DOWNLOAD" == "1" ]]; then
    missing=()
    [[ -e "$MODELNET_ROOT" ]] || missing+=("$MODELNET_DATASET")
    [[ -e "$BRAIN_MRI_ROOT" ]] || missing+=("brain_mri")
    [[ -e "$COVID_ROOT" ]] || missing+=("covid_radiography")
    if [[ "${#missing[@]}" -gt 0 ]]; then
        echo "[prepare] missing data roots; attempting download into $DATA_ROOT"
        DATASETS_CSV="$(IFS=,; echo "${missing[*]}")"
        PYTHONPATH="." python -m src.prepare_e22_data \
            --data_root "$DATA_ROOT" \
            --datasets "$DATASETS_CSV"
    fi
fi

run_cell() {
    local dataset="$1"
    local root="$2"
    local trigger="$3"
    local seed="$4"
    local extra="${5:-}"
    if [[ -z "$root" || ! -e "$root" ]]; then
        echo "[skip] missing root for $dataset: $root"
        return 0
    fi
    echo "[run] E22 dataset=$dataset trigger=$trigger seed=$seed"
    PYTHONPATH="." python -m src.run_e22_cross_domain \
        --dataset "$dataset" \
        --data_root "$root" \
        --trigger "$trigger" \
        --seed "$seed" \
        --target_label "$TARGET_LABEL" \
        --n_fit "$N_FIT" \
        --fpr "$FPR" \
        --beta "$BETA" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --device "$DEVICE" \
        --output_root "$OUTPUT_ROOT" \
        $extra \
        > "$OUTPUT_ROOT/_logs/e22_${dataset}_${trigger}__${seed}.log" 2>&1 || {
            echo "[FAIL] see $OUTPUT_ROOT/_logs/e22_${dataset}_${trigger}__${seed}.log"
            return 0
        }
}

for seed in $SEEDS_STR; do
    run_cell "$MODELNET_DATASET" "${MODELNET_ROOT:-}" "point_patch" "$seed" "--epochs ${MODELNET_EPOCHS:-100} --lr ${MODELNET_LR:-0.01} --batch_size ${MODELNET_BATCH_SIZE:-32}"
    run_cell "$MODELNET_DATASET" "${MODELNET_ROOT:-}" "point_blend" "$seed" "--epochs ${MODELNET_EPOCHS:-100} --lr ${MODELNET_LR:-0.01} --batch_size ${MODELNET_BATCH_SIZE:-32}"

    run_cell "brain_mri" "${BRAIN_MRI_ROOT:-}" "badnets" "$seed" "--epochs ${IMAGE_EPOCHS:-30} --lr ${IMAGE_LR:-0.01} ${PRETRAINED:+--pretrained}"
    run_cell "brain_mri" "${BRAIN_MRI_ROOT:-}" "blended" "$seed" "--epochs ${IMAGE_EPOCHS:-30} --lr ${IMAGE_LR:-0.01} ${PRETRAINED:+--pretrained}"

    run_cell "covid_radiography" "${COVID_ROOT:-}" "badnets" "$seed" "--epochs ${IMAGE_EPOCHS:-30} --lr ${IMAGE_LR:-0.01} ${PRETRAINED:+--pretrained}"
    run_cell "covid_radiography" "${COVID_ROOT:-}" "blended" "$seed" "--epochs ${IMAGE_EPOCHS:-30} --lr ${IMAGE_LR:-0.01} ${PRETRAINED:+--pretrained}"
done

echo ""
echo "=== E22 cross-domain summary ==="
python -m src.collect_e22 --root "$OUTPUT_ROOT"
