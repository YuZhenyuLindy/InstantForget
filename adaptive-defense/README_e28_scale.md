# E28 — Scale-up to Tiny-ImageNet with larger CNN and ViT backbones

Purpose: close the top-venue reviewer gap that the main benchmark is CIFAR-10 +
ResNet-18. Same clean-only InstantForget protocol; only dataset scale and backbone
family change.

## What was added
- `T2-phase-transition/scripts/prepare_tinyimagenet.py` — download + reshape
  Tiny-ImageNet-200 into an ImageFolder layout (`train/<wnid>/`, `test/<wnid>/`).
- `adaptive-defense/src/run_e28_scale.py` — the runner. Backbones: `resnet18`,
  `resnet50`, `vit_small` (ViT-S/8 @64, from scratch), `vit_b16` (ImageNet-pretrained,
  fine-tuned @224, opt-in). Triggers: `badnets`, `blended`, `wanet`, `sig`.
- `adaptive-defense/src/collect_e28.py` — aggregate results (mean±std over seeds).
- `adaptive-defense/scripts/run_e28_scale.sh` — grid launcher.

## Run it

```bash
# 0) prepare data once (~240MB download)
cd adaptive-defense
python ../T2-phase-transition/scripts/prepare_tinyimagenet.py \
    --out_root ../T2-phase-transition/data/tiny-imagenet-200-if

# 1) headline run: larger CNN + from-scratch ViT, 4 triggers, 3 seeds
DATA_ROOT=../T2-phase-transition/data/tiny-imagenet-200-if \
ARCHES_STR="resnet50 vit_small" TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
  bash scripts/run_e28_scale.sh

# 2) optional: pretrained ViT-B/16 column (needs 224px, more compute)
DATA_ROOT=../T2-phase-transition/data/tiny-imagenet-200-if \
ARCHES_STR="vit_b16" PRETRAINED=1 IMG_SIZE=224 BATCH_SIZE=64 EPOCHS=15 \
TRIGGERS_STR="badnets blended wanet sig" SEEDS_STR="0 1 2" \
  bash scripts/run_e28_scale.sh
```

Results land in `results-e28-scale/<tag>/e28_result.json`; the shell prints the
aggregated table at the end (or re-run `python -m src.collect_e28`).

## Protocol (unchanged from the main paper)
1. Fit Mahalanobis `(mu, Sigma)` on clean, no-aug train features (`--n_fit`, default 4000).
2. Calibrate `tau` on the even-index clean test half at clean FPR `q` (`--fpr`, default 0.10).
3. Evaluate ASR / clean acc / target-class acc on the odd-index held-out half.
4. Flagged features moved toward the clean non-target mean (`--beta`, default 1.0).

`ckpt.pt` is cached per cell; re-running skips finished cells. Use `--force_train` /
`--force_eval` to redo.

## Compute notes
- `resnet18/resnet50/vit_small` run at 64px — a single modern GPU trains one cell
  (100 epochs) in well under an hour. 2 archs × 4 triggers × 3 seeds = 24 cells.
- `vit_b16 --pretrained` runs at 224px and is the heaviest; 15 fine-tune epochs is
  usually enough since it starts from ImageNet weights.
- Defaults: SGD (cosine) for CNNs; AdamW for ViTs; `lr_vit=3e-4`, `lr_ft=1e-4`.
  Tune `--epochs`, `--lr*`, `--batch_size` to your hardware.

## Any-dataset note
`run_e28_scale.py` reads a generic ImageFolder (`--data_root` with `train/`+`test/`).
Point it at ImageNet-100, Imagenette, or full ImageNet-1k without code changes;
set `--dataset_tag` for clean result naming.
