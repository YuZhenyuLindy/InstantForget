#!/usr/bin/env bash
# Convenience runner for the remaining local experiments before paper update.
# Run from experiments/adaptive-defense.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== E20: operating-point robustness ==="
bash scripts/run_e20.sh

echo ""
echo "=== E20 target-label robustness grid ==="
bash scripts/run_e20_target_grid.sh

echo ""
echo "=== E23: clean-only component ablation ==="
bash scripts/run_e23_component_ablation.sh

echo ""
echo "=== E22: cross-domain experiments ==="
echo "Set DATA_ROOT / MODELNET_ROOT / BRAIN_MRI_ROOT / COVID_ROOT as needed."
bash scripts/run_e22_cross_domain.sh

echo ""
echo "=== E24: adaptive detector-evasion stress ==="
bash scripts/run_e24_adaptive_attack.sh

echo ""
echo "=== Done ==="
echo "BackdoorBench baselines must be run from the BackdoorBench root:"
echo "  DEFENSES_STR=\"fp i-bau nad npd rnp anp\" bash /path/to/experiments/baselines/scripts/run_baselines.sh"
echo "Clean retraining upper bound can be run separately:"
echo "  bash /path/to/experiments/extra/scripts/run_retrain_upper_bound.sh"
