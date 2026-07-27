#!/usr/bin/env bash
# Sweep orchestrator for T2 phase-transition milestone.
# Trains 42 models = 14 trigger cells × 3 seeds, runs the editor sweep on each,
# then produces the decisive figures.
#
# Idempotent: each cell skips itself if sweep.csv is complete.
# Single-GPU friendly: runs cells sequentially. Parallelize across machines if needed.

set -euo pipefail

cd "$(dirname "$0")/.."
PYTHONPATH=. python -m src.train --help > /dev/null    # smoke test imports

SEEDS=(0 1 2)
KNOWN_TRIGGERS=(badnets blended wanet sig)
SYNTH_BETAS=(0.005 0.02 0.05 0.2 1.0)
LOG_ROOT=results/_sweep_logs
mkdir -p "$LOG_ROOT"

run_one() {
    local kind="$1"; local seed="$2"; local extra="${3:-}"
    local tag="$kind"
    if [[ -n "$extra" ]]; then
        tag="${kind}_$(echo "$extra" | tr ' =' '__')"
    fi
    local log="$LOG_ROOT/${tag}__${seed}.log"
    echo "[run] $tag seed=$seed → $log"
    # shellcheck disable=SC2086
    PYTHONPATH=. python -m src.train \
        --config configs/default.yaml \
        --seed "$seed" \
        --trigger.kind "$kind" \
        $extra \
        > "$log" 2>&1 || {
            echo "[FAIL] $tag seed=$seed; see $log"; return 1;
        }
}

for seed in "${SEEDS[@]}"; do
    for kind in "${KNOWN_TRIGGERS[@]}"; do
        run_one "$kind" "$seed" || true
    done
    for beta in "${SYNTH_BETAS[@]}"; do
        run_one synth_pix  "$seed" "--trigger.beta $beta" || true
        run_one synth_feat "$seed" "--trigger.beta $beta" || true
    done
done

echo "[analyze] producing figures..."
PYTHONPATH=. python -m src.analyze --results_root results --out results/_figures

echo "[done] full sweep complete. Open results/_figures/T2-main.png to decide Go/No-Go."
