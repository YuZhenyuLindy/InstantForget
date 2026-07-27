# Baselines via BackdoorBench (Path B1)

Run BackdoorBench's official post-hoc defenses on OUR ResNet-18 backdoored checkpoints,
for the §7 main-table baseline rows. Default defense set:

- **Pruning family**: `fp` (Fine-Pruning), `anp` (Adversarial Neuron Pruning),
  `rnp` (Reconstructive Neuron Pruning), `clp` (Channel-Lipschitzness Pruning, data-free).
- **Input-space unlearning**: `i-bau`.
- **Distillation**: `nad`.
- **Fine-tuning**: `ft`, `ft-sam` (sharpness-aware FT).
- **Reconstruction / detection**: `nc` (Neural Cleanse).
- **Neural polarizer**: `npd`.
- **2023 SOTA removal**: `sau` (Shared Adversarial Unlearning), `fst` (Feature Shift Tuning).

Override with `DEFENSES_STR="fp anp ..."` to run a subset. Any defense whose
`defense/<name>.py` or `config/defense/<name>/*.yaml` is absent in your checkout is skipped
with a message — confirm exact names once with `ls defense/ ; ls config/defense/`.

> **Out of scope for this harness** (live in `experiments/adaptive-defense`, they reuse our
> feature/checkpoint pipeline and report different metrics):
> - *Projection / unlearning ablations* (svd / LEACE / DAMP-adapted vs MAHARESET), reporting
>   ASR/ACC/acc@target — run `scripts/run_e26_projection_baselines.sh` (collector: `collect_e26`).
> - *Inference-time detection* (SCALE-UP, STRIP vs our Mahalanobis gate), reporting
>   AUROC and TPR @ matched FPR — run `scripts/run_e27_detection_baselines.sh`
>   (collector: `collect_e27`). IBD-PSC / TeCo are left to their official repos.

## One-time setup (on the GPU server)

```bash
cd /scr/user/yuzhenyu/mydir/unlearn/instaForget   # or any workdir
git clone https://github.com/SCLBD/BackdoorBench.git
cd BackdoorBench
# install deps (BackdoorBench needs torch/torchvision + a few extras)
pip install --user -r requirements.txt   # if requirements.txt errors, the defenses mainly need: torch torchvision numpy pyyaml tqdm pandas scikit-learn

# patch resnet18 CIFAR stem + npd/rnp/anp resnet18 routing (idempotent)
python ../experiments/baselines/src/patch_backdoorbench.py
```

`patch_backdoorbench.py` must be run from the BackdoorBench root. It edits:
- `utils/aggregate_block/model_trainer_generate.py` (resnet18 → CIFAR 3x3 stem, no maxpool)
- `defense/npd.py` (allow `--model resnet18`)
- `defense/rnp.py` (route resnet18 through the patched global model factory)
- `defense/anp.py` (build CIFAR-stem resnet18 with ANP's NoisyBatchNorm norm layer)

`clp / nc / ft / ft-sam / sau / fst` build their model via the global factory, so the stem
patch (edit #1) already covers them — no extra patch needed. If any prints `MANUAL`, open the
file and apply the change shown in the script comments.

## Run everything

From the **BackdoorBench root**:

```bash
export BASELINES_SRC=/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/baselines/src
export T2_SRC=/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/T2-phase-transition/src
export T2_RESULTS=/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/T2-phase-transition/results

bash $BASELINES_SRC/../scripts/run_baselines.sh
```

This does 3 steps:
1. **Build** `record/<trigger>_resnet18_s<seed>/attack_result.pt` for all 12 cells
   (packages our checkpoint + our triggered CIFAR-10 test set, BackdoorBench format).
   Prints a sanity raw-model ASR per cell — should be high (>0.8), confirming the trigger
   + checkpoint loaded correctly.
2. **Defend**: runs fp / i-bau / nad / npd on each cell. Logs to
   `record/<run>/defense/<defense>.log`.
3. **Collect**: greps post-defense ASR/ACC from logs into a CSV-ish table.

## Important checks

- **Sanity ASR (step 1)**: if any cell's raw-model ASR is low (<0.5), the trigger packaging
  is wrong for that trigger — check the `make_attack_result.py` PIL↔tensor conversion for
  wanet/sig (they warp/add in tensor space).
- **Step-3 parsing is heuristic.** BackdoorBench log formats vary; if acc/asr show `NA`,
  open one log and adjust the grep, or read the final-epoch line by hand. The authoritative
  numbers are BackdoorBench's own `defense_result.pt` / final-epoch log line per run.
- **Hyperparameters**: defenses use `config/defense/<name>/cifar10.yaml` (5% clean data,
  100 epochs for fp/nad/i-bau, 50 for npd). These are the standard BackdoorBench settings —
  cite them as-is for comparability.

## What each defense covers (for §7 table)

| defense | family | clean-data | our-setup runnable? |
|---|---|---|---|
| Fine-Pruning (`fp`) | neuron pruning | 5% | yes (`--num_classes 10`) |
| I-BAU (`i-bau`) | input-space unlearning | 5% | yes |
| NAD (`nad`) | attention distillation | 5% | yes (has resnet18 branch) |
| NPD (`npd`) | neural polarizer | 5% | yes after patch (layer4.1.conv1) |
| ANP (`anp`) | adversarial neuron pruning | 5% | yes after patch (NoisyBatchNorm resnet18) |
| RNP (`rnp`) | reconstructive neuron pruning | 5% | yes after patch (global factory route) |
| CLP (`clp`) | channel-Lipschitzness pruning | **0% (data-free)** | yes (global factory) |
| NC (`nc`) | trigger reconstruction | 5% | yes (global factory) |
| FT (`ft`) | vanilla fine-tuning | 5% | yes (global factory) |
| FT-SAM (`ft-sam`) | sharpness-aware FT | 5% | yes (global factory) |
| SAU (`sau`) | shared adversarial unlearning | 5% | yes (global factory) |
| FST (`fst`) | feature shift tuning | 5% | yes (global factory) |

ANP and RNP are now wired via `patch_backdoorbench.py` (no longer deferred). If a defense
file or its yaml is missing in your BackdoorBench checkout, Step 2 skips it with a message;
adjust `DEFENSES_STR` or add the missing `config/defense/<name>/cifar10.yaml`.

## Retrain upper bound (separate, our own)

The "retrain on clean data" ideal upper bound isn't in any benchmark — produce it ourselves:
retrain ResNet-18 from scratch on the clean (un-poisoned) CIFAR-10 train set, same recipe as
T2 training. ASR should be ~random (10%) and clean acc ~baseline. Add as the top row of §7.

## Output → paper

Post-defense (ASR, ACC) per (defense × trigger × seed) → average over seeds → §7 main table
rows above our MAHARESET row (E19). Our method should show: lower ASR on Blended/SIG than all
baselines, comparable/ better acc@target, clean-only (no trigger knowledge).

### One-command export (recommended before download)

After defenses finish (or even while some are still running — missing cells show as `NA`),
aggregate everything into the repo and pack one tarball:

```bash
cd /scr/user/yuzhenyu/mydir/unlearn/instaForget

# if BackdoorBench is not at ./BackdoorBench, set:
# export BACKDOORBENCH_ROOT=/path/to/BackdoorBench

bash experiments/baselines/scripts/export_results.sh
```

This writes:

```text
experiments/baselines/results/
├── baseline_table.csv                 # raw: trigger,seed,defense,acc,asr (48+ rows per defense set)
├── baseline_summary_by_trigger.csv    # mean±std over seeds, per defense × trigger
├── baseline_summary_overall.csv       # mean±std over all 12 cells, per defense
├── baseline_summary.txt               # human-readable pivot + missing-cell list
└── baseline_bundle.tar.gz             # all four files above — download this one file
```

Download to your laptop:

```bash
scp yuzhenyu@gpu07:/scr/user/yuzhenyu/mydir/unlearn/instaForget/experiments/baselines/results/baseline_bundle.tar.gz .
tar -xzf baseline_bundle.tar.gz
```

If you only ran a subset of defenses, override before export:

```bash
DEFENSES_STR="fp i-bau nad npd anp rnp clp nc ft ft-sam sau" \
bash experiments/baselines/scripts/export_results.sh
```

## Follow-up experiments to run after baselines

These are not BackdoorBench baselines; they strengthen the submission claims around
MAHARESET.

### E20: operating-point robustness, no retraining

From `experiments/adaptive-defense`:

```bash
bash scripts/run_e20.sh
```

This sweeps `n_fit × FPR × beta` on the existing 12 target-0 checkpoints and writes:

- `results/<trigger>__<seed>/e20_robustness_grid.json`
- `results/<trigger>__<seed>/e20_robustness_grid.csv`

Useful overrides:

```bash
N_FITS="250,500,1000,2000,5000" \
FPRS="0.005,0.01,0.02,0.05,0.10" \
BETAS="0.25,0.5,0.75,1.0" \
bash scripts/run_e20.sh
```

Paper use: threshold/sample-size sensitivity table. This answers whether MAHARESET only works
at one cherry-picked operating point.

### E21: multi-target-label stress test, retraining required

From `experiments/adaptive-defense`:

```bash
bash scripts/run_e21_target_sweep.sh
```

Default is modest: targets `{1,3}`, seeds `{0,1}`, all four triggers. To run the full version:

```bash
TARGETS_STR="1 3 7" SEEDS_STR="0 1 2" \
TRIGGERS_STR="badnets blended wanet sig" \
bash scripts/run_e21_target_sweep.sh
```

This trains new checkpoints under:

- `experiments/T2-phase-transition/results-targets/<trigger>_t<label>__<seed>/`

and writes unbiased E19 evaluations under:

- `experiments/adaptive-defense/results-targets/<trigger>_t<label>__<seed>/`

Paper use: target-label generalization table. This answers whether target class 0 was a lucky
artifact of the original setup.
