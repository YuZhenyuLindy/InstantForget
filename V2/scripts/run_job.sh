#!/bin/bash
# =============================================================
# Independent job runner for InstantForget experiments
# =============================================================
# Usage:
#   bash run_job.sh <DATASET> <ARCH> [STEP]
#
# Examples:
#   bash run_job.sh CIFAR10 resnet18          # Full pipeline: train + eval + extras
#   bash run_job.sh CIFAR10 resnet18 train    # Only train models
#   bash run_job.sh CIFAR10 resnet18 eval     # Only evaluate (needs trained models)
#   bash run_job.sh CIFAR10 vgg16             # VGG-16: train + eval only
#   bash run_job.sh CIFAR100 wrn2810 train    # Only train WRN on CIFAR-100
#
# STEPs: train, eval, baselines, ablation, sensitivity, tsne, all (default)
#
# NOTE: baselines/ablation/sensitivity/tsne only run for resnet18.
#       For vgg16/wrn2810, "all" = train + eval.
# =============================================================

set -e

DS=${1:?"Usage: bash run_job.sh <DATASET> <ARCH> [STEP]"}
ARCH=${2:?"Usage: bash run_job.sh <DATASET> <ARCH> [STEP]"}
STEP=${3:-"all"}

DATA_DIR="./data"
SAVE_DIR="./models_eccv"
OUTPUT_DIR="./results_eccv"

ATTACKS="badnets blended wanet sig"
SEEDS="42 22 88 100 1000"

mkdir -p $SAVE_DIR $OUTPUT_DIR logs

LOG="logs/${DS}_${ARCH}.log"
echo "============================================================"
echo "Job: $DS / $ARCH / step=$STEP"
echo "Log: $LOG"
echo "============================================================"

{
    echo "============================================================"
    echo "Dataset: $DS | Arch: $ARCH | Step: $STEP | $(date)"
    echo "============================================================"

    # Step 1: Train backdoored models (4 attacks)
    if [[ "$STEP" == "all" || "$STEP" == "train" ]]; then
        echo ">>> Training backdoored models..."
        for attack in $ATTACKS; do
            echo "  [Train] $DS / $ARCH / $attack"
            python run_experiments_v2.py --mode train \
                --dataset $DS --arch $ARCH --attack $attack \
                --train_epochs 200 --save_dir $SAVE_DIR \
                --data_dir $DATA_DIR --seed 42
        done
    fi

    # Step 2: Evaluate InstantForget (5 seeds x 4 attacks)
    if [[ "$STEP" == "all" || "$STEP" == "eval" ]]; then
        echo ">>> Evaluating InstantForget..."
        for attack in $ATTACKS; do
            for seed in $SEEDS; do
                echo "  [Eval] $DS / $ARCH / $attack / seed=$seed"
                python run_experiments_v2.py --mode single \
                    --dataset $DS --arch $ARCH --attack $attack \
                    --seed $seed --save_dir $SAVE_DIR \
                    --output_dir $OUTPUT_DIR --data_dir $DATA_DIR
            done
        done
    fi

    # Steps below only run for resnet18 (main architecture)
    if [[ "$ARCH" == "resnet18" ]]; then

        # Step 3: Baseline defenses
        if [[ "$STEP" == "all" || "$STEP" == "baselines" ]]; then
            echo ">>> Running baseline defenses..."
            for attack in $ATTACKS; do
                echo "  [Baselines] $DS / resnet18 / $attack"
                python run_experiments_v2.py --mode baselines \
                    --dataset $DS --arch resnet18 --attack $attack \
                    --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                    --data_dir $DATA_DIR
            done
        fi

        # Step 4: Ablation
        if [[ "$STEP" == "all" || "$STEP" == "ablation" ]]; then
            echo ">>> Ablation study..."
            python run_experiments_v2.py --mode ablation \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi

        # Step 5: Sensitivity
        if [[ "$STEP" == "all" || "$STEP" == "sensitivity" ]]; then
            echo ">>> Hyperparameter sensitivity..."
            python run_experiments_v2.py --mode sensitivity \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi

        # Step 6: t-SNE
        if [[ "$STEP" == "all" || "$STEP" == "tsne" ]]; then
            echo ">>> t-SNE visualization..."
            python run_experiments_v2.py --mode tsne \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi
    fi

    echo ""
    echo "============================================================"
    echo "Job $DS/$ARCH complete! $(date)"
    echo "============================================================"
} 2>&1 | tee "$LOG"
