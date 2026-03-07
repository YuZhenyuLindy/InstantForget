#!/bin/bash
# =============================================================
# InstantForget ECCV 2026 — Per-Dataset Parallel Experiment Suite
# =============================================================
# Usage:
#   bash run_all.sh              # Launch all 5 datasets in parallel
#   bash run_all.sh CIFAR10      # Run only CIFAR10
#   bash run_all.sh CIFAR10 train  # Only train CIFAR10 models
# =============================================================

set -e

DATA_DIR="./data"
SAVE_DIR="./models_eccv"
OUTPUT_DIR="./results_eccv"

DATASET=${1:-"all"}
STEP=${2:-"all"}

mkdir -p $SAVE_DIR $OUTPUT_DIR logs

# ----- Per-dataset runner function -----
run_dataset() {
    local DS=$1
    local STEP=$2
    local LOG="logs/${DS}.log"

    echo "[$(date +%H:%M:%S)] Starting $DS (step=$STEP) → $LOG"

    ATTACKS="badnets blended wanet sig"
    ARCHS="resnet18 vgg16 wrn2810"
    SEEDS="42 22 88 100 1000"

    {
        echo "============================================================"
        echo "Dataset: $DS | Step: $STEP | $(date)"
        echo "============================================================"

        # Step 1: Train
        if [[ "$STEP" == "all" || "$STEP" == "train" ]]; then
            echo ">>> Training backdoored models..."
            for arch in $ARCHS; do
                for attack in $ATTACKS; do
                    echo "  [Train] $DS / $arch / $attack"
                    python run_experiments.py --mode train \
                        --dataset $DS --arch $arch --attack $attack \
                        --train_epochs 200 --save_dir $SAVE_DIR \
                        --data_dir $DATA_DIR --seed 42
                done
            done
        fi

        # Step 2: Evaluate InstantForget (multi-seed)
        if [[ "$STEP" == "all" || "$STEP" == "eval" ]]; then
            echo ">>> Evaluating InstantForget..."
            for arch in $ARCHS; do
                for attack in $ATTACKS; do
                    for seed in $SEEDS; do
                        echo "  [Eval] $DS / $arch / $attack / seed=$seed"
                        python run_experiments.py --mode single \
                            --dataset $DS --arch $arch --attack $attack \
                            --seed $seed --save_dir $SAVE_DIR \
                            --output_dir $OUTPUT_DIR --data_dir $DATA_DIR
                    done
                done
            done
        fi

        # Step 3: Baselines
        if [[ "$STEP" == "all" || "$STEP" == "baselines" ]]; then
            echo ">>> Running baseline defenses..."
            for attack in $ATTACKS; do
                echo "  [Baselines] $DS / resnet18 / $attack"
                python run_experiments.py --mode baselines \
                    --dataset $DS --arch resnet18 --attack $attack \
                    --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                    --data_dir $DATA_DIR
            done
        fi

        # Step 4: Ablation
        if [[ "$STEP" == "all" || "$STEP" == "ablation" ]]; then
            echo ">>> Ablation study..."
            python run_experiments.py --mode ablation \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi

        # Step 5: Sensitivity
        if [[ "$STEP" == "all" || "$STEP" == "sensitivity" ]]; then
            echo ">>> Hyperparameter sensitivity..."
            python run_experiments.py --mode sensitivity \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi

        # Step 6: t-SNE
        if [[ "$STEP" == "all" || "$STEP" == "tsne" ]]; then
            echo ">>> t-SNE visualization..."
            python run_experiments.py --mode tsne \
                --dataset $DS --arch resnet18 \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        fi

        echo ""
        echo "============================================================"
        echo "Dataset $DS complete! $(date)"
        echo "============================================================"
    } > "$LOG" 2>&1
}

# ----- Main logic -----
if [[ "$DATASET" == "all" ]]; then
    echo "============================================================"
    echo "Launching ALL datasets in parallel..."
    echo "Logs: logs/{DATASET}.log"
    echo "============================================================"

    run_dataset MNIST    "$STEP" &
    run_dataset FashionMNIST "$STEP" &
    run_dataset CIFAR10  "$STEP" &
    run_dataset CIFAR20  "$STEP" &
    run_dataset CIFAR100 "$STEP" &

    echo "All 5 datasets launched. Waiting for completion..."
    echo "Monitor progress: tail -f logs/CIFAR10.log"
    wait
    echo ""
    echo "============================================================"
    echo "ALL DONE! Results in: $OUTPUT_DIR"
    echo "============================================================"
else
    # Run single dataset (foreground, with live output)
    echo "Running $DATASET (step=$STEP)..."
    ATTACKS="badnets blended wanet sig"
    ARCHS="resnet18 vgg16 wrn2810"
    SEEDS="42 22 88 100 1000"

    if [[ "$STEP" == "all" || "$STEP" == "train" ]]; then
        for arch in $ARCHS; do
            for attack in $ATTACKS; do
                echo "  [Train] $DATASET / $arch / $attack"
                python run_experiments.py --mode train \
                    --dataset $DATASET --arch $arch --attack $attack \
                    --train_epochs 200 --save_dir $SAVE_DIR \
                    --data_dir $DATA_DIR --seed 42
            done
        done
    fi

    if [[ "$STEP" == "all" || "$STEP" == "eval" ]]; then
        for arch in $ARCHS; do
            for attack in $ATTACKS; do
                for seed in $SEEDS; do
                    echo "  [Eval] $DATASET / $arch / $attack / seed=$seed"
                    python run_experiments.py --mode single \
                        --dataset $DATASET --arch $arch --attack $attack \
                        --seed $seed --save_dir $SAVE_DIR \
                        --output_dir $OUTPUT_DIR --data_dir $DATA_DIR
                done
            done
        done
    fi

    if [[ "$STEP" == "all" || "$STEP" == "baselines" ]]; then
        for attack in $ATTACKS; do
            python run_experiments.py --mode baselines \
                --dataset $DATASET --arch resnet18 --attack $attack \
                --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
                --data_dir $DATA_DIR
        done
    fi

    if [[ "$STEP" == "all" || "$STEP" == "ablation" ]]; then
        python run_experiments.py --mode ablation \
            --dataset $DATASET --arch resnet18 \
            --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
            --data_dir $DATA_DIR
    fi

    if [[ "$STEP" == "all" || "$STEP" == "sensitivity" ]]; then
        python run_experiments.py --mode sensitivity \
            --dataset $DATASET --arch resnet18 \
            --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
            --data_dir $DATA_DIR
    fi

    if [[ "$STEP" == "all" || "$STEP" == "tsne" ]]; then
        python run_experiments.py --mode tsne \
            --dataset $DATASET --arch resnet18 \
            --save_dir $SAVE_DIR --output_dir $OUTPUT_DIR \
            --data_dir $DATA_DIR
    fi

    echo "Done: $DATASET"
fi
