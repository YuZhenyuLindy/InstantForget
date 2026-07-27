#!/usr/bin/env bash
# Run BackdoorBench baselines (FP, I-BAU, NAD, NPD) on OUR ResNet-18 checkpoints.
#
# PREREQUISITES (do once):
#   1. git clone https://github.com/SCLBD/BackdoorBench && cd BackdoorBench
#   2. pip install -r requirements.txt   (or ensure torch/torchvision present)
#   3. python <baselines_src>/patch_backdoorbench.py     # CIFAR stem + npd assert
#
# Then set the paths below and run this from the BackdoorBench root.

set -uo pipefail

# ---- EDIT THESE PATHS ----
BASELINES_SRC="${BASELINES_SRC:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/baselines/src}"
T2_SRC="${T2_SRC:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/T2-phase-transition/src}"
T2_RESULTS="${T2_RESULTS:-/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/T2-phase-transition/results}"
# --------------------------

read -r -a TRIGGERS <<< "${TRIGGERS_STR:-badnets blended wanet sig}"
read -r -a SEEDS <<< "${SEEDS_STR:-0 1 2}"
# Default defense set spans: pruning (fp, anp, rnp, clp), input-space unlearning (i-bau),
# distillation (nad), fine-tuning (ft, ft-sam), reconstruction/detection (nc), neural
# polarizer (npd), and 2023 SOTA removal (sau, fst). Names must match BOTH
# defense/<name>.py and config/defense/<name>/ in your BackdoorBench checkout; any that
# are absent are skipped with a message (see the guards in Step 2), so an over-broad
# default is safe. Confirm exact filenames once with: ls defense/ ; ls config/defense/
read -r -a DEFENSES <<< "${DEFENSES_STR:-fp i-bau nad npd anp rnp clp nc ft ft-sam sau fst}"

find_yaml() {
    local defense="$1"
    local override_var="${defense^^}_YAML"
    override_var="${override_var//-/_}"
    local override="${!override_var:-}"
    if [[ -n "$override" ]]; then
        echo "$override"
        return
    fi
    local preferred="./config/defense/${defense}/cifar10.yaml"
    if [[ -f "$preferred" ]]; then
        echo "$preferred"
        return
    fi
    local generic="./config/defense/${defense}/config.yaml"
    if [[ -f "$generic" ]]; then
        echo "$generic"
        return
    fi
    local tiny="./config/defense/${defense}/tiny.yaml"
    if [[ -f "$tiny" ]]; then
        echo "$tiny"
        return
    fi
    local found=""
    found="$(find ./config -path "*defense*${defense}*" -iname "*cifar10*.yaml" -print 2>/dev/null | head -n 1 || true)"
    if [[ -z "$found" ]]; then
        found="$(find ./config -path "*defense*${defense}*" -iname "*.yaml" -print 2>/dev/null | head -n 1 || true)"
    fi
    echo "$found"
}

echo "=== Step 1: build attack_result.pt for all 12 cells ==="
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    ckpt="$T2_RESULTS/${trig}__${seed}/ckpt.pt"
    run="${trig}_resnet18_s${seed}"
    [[ -f "$ckpt" ]] || { echo "[skip] missing $ckpt"; continue; }
    if [[ -f "record/$run/attack_result.pt" ]]; then echo "[skip] record/$run exists"; continue; fi
    echo "[build] $run"
    PYTHONPATH=. python "$BASELINES_SRC/make_attack_result.py" \
        --ckpt "$ckpt" --trigger "$trig" --seed "$seed" \
        --t2_src "$T2_SRC" --run_name "$run" \
        2>&1 | tail -3
done; done

echo ""
echo "=== Step 2: run defenses ==="
for trig in "${TRIGGERS[@]}"; do for seed in "${SEEDS[@]}"; do
    run="${trig}_resnet18_s${seed}"
    [[ -f "record/$run/attack_result.pt" ]] || { echo "[skip] no attack_result for $run"; continue; }
    mkdir -p "record/$run/defense"
    for d in "${DEFENSES[@]}"; do
        [[ -f "./defense/${d}.py" ]] || { echo "[skip] defense/${d}.py not found"; continue; }
        outlog="record/$run/defense/${d}.log"
        echo "[defense] $run / $d"
        extra=""
        yaml_path="$(find_yaml "$d")"
        if [[ -z "$yaml_path" || ! -f "$yaml_path" ]]; then
            echo "    [FAIL] missing yaml for $d; set ${d^^}_YAML=/path/to/yaml" | tee "$outlog"
            continue
        fi
        # only fp accepts --num_classes; i-bau/nad/npd infer it from attack_result.
        [[ "$d" == "fp" ]] && extra="$extra --num_classes 10"
        [[ "$d" == "npd" ]] && extra="$extra --target_layer_name layer4.1.conv1"
        if [[ -f "$outlog" && "${FORCE_DEFENSE:-0}" != "1" ]]; then
            echo "    [skip] existing $outlog"
            continue
        fi
        PYTHONPATH=. python "./defense/${d}.py" \
            --result_file "$run" --model resnet18 --dataset cifar10 \
            --yaml_path "$yaml_path" \
            $extra \
            > "$outlog" 2>&1 || echo "    [FAIL] see $outlog"
    done
done; done

echo ""
echo "=== Step 3: collect post-defense ASR/ACC (normalized to fractions) ==="
PYTHONPATH=. python "$BASELINES_SRC/collect_results.py" \
    --record record --out baseline_table.csv \
    --triggers "${TRIGGERS_STR:-badnets blended wanet sig}" \
    --seeds "${SEEDS_STR:-0 1 2}" \
    --defenses "${DEFENSES_STR:-fp i-bau nad npd anp rnp clp nc ft ft-sam sau fst}"
echo ""
echo "Wrote baseline_table.csv. Values are normalized to fractions, even if a defense logs percentages."
