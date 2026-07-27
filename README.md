# InstantForget

*Why Direction Erasure Fails on Distributed Backdoors, and a Clean-Calibrated Reset That Crosses the Boundary*

Reference implementation for the AAAI submission (anonymous, double-blind). The
code covers the full pipeline: the oracle projection audit and the Logit
Triplet Gap (LTG) diagnosis of *why* direction erasure fails, and the
clean-calibrated gated reset (InstantForget) that fixes it, together with every
baseline and stress test reported in the paper.

## Method in one paragraph

A backdoor is unlearned at inference time with **no retraining and no weight
updates**. A clean-calibrated **Mahalanobis gate** flags anomalous penultimate
features — mean `mu` and regularized covariance `Sigma = Cov + lambda*I` are fit
on clean data only, and the threshold `tau` is the `(1-q)` quantile of the score
on a held-out clean split. Flagged features are corrected by a **neutral reset**
toward the clean non-target mean, `h <- (1-beta)*h + beta*M_n`. The gate is
target-agnostic (`mu, Sigma` over all clean features); only `M_n` uses the known
target class. Theorem 1 (LTG) explains why erasing a direction cannot flip a
positive-gap trigger, and Proposition 1 shows the reset provably crosses the
boundary.

## Repository layout

Each subproject is self-contained (its own `src/`, `scripts/`, and, where
present, `DESIGN.md`). Roughly, the mapping to the paper is:

| Folder | Role in the paper |
|---|---|
| `T2-phase-transition/` | Poisoned-model training, SVD-of-`D` projection editor, and the rank–strength sweep behind the **oracle projection audit** (§Auditing Oracle Projection). |
| `principal-angle/` | **Subspace-alignment** and **logit-margin / LTG** diagnostics (`run_e09` principal angles, `run_e10` target margin and Δlogit-from-projection). |
| `causal-tracing-cv/` | **Causal feature-shift** diagnostics (spatial localization, early-vs-late block shift). |
| `adaptive-defense/` | The **InstantForget method** and its evaluations: gate + reset (`run_e13_oodgate`, `run_e11b_gated`, `run_e16_cleanonly`), operating-point robustness (`run_e20`), cross-domain stress (`run_e22`), component ablation (`run_e23`), adaptive feature-compactness attack (`run_e24`), backbone generalization (`run_e25`), closed-form erasure baselines SVD/LEACE/DAMP (`run_e26`), and detection baselines STRIP/SCALE-UP (`run_e27`). |
| `baselines/` | **Post-training BackdoorBench** baselines (Fine-Pruning, I-BAU, NAD, NPD) via the upstream BackdoorBench harness. |
| `extra/` | **Clean-retraining upper bound** (`run_retrain`). |

Result files that back the paper tables are kept as small CSV/JSON under each
`*/results/`. Checkpoints, large logs, and datasets are not versioned (see
`.gitignore`); the scripts regenerate them.

## Setup

```bash
pip install -r requirements.txt
```

Python >= 3.9, PyTorch >= 2.0. A CUDA GPU is recommended for training the
poisoned checkpoints; the inference-time defense itself runs on CPU.

## Reproducing the main results

Each subproject exposes runnable scripts under its `scripts/` directory, and the
experiment entry points are the `run_e*.py` files under
`adaptive-defense/src/`. A typical flow is:

1. Train poisoned CIFAR-10 ResNet-18 checkpoints (four triggers, three seeds)
   under `T2-phase-transition/`.
2. Run the projection audit and LTG diagnostics (`T2-phase-transition/`,
   `principal-angle/`).
3. Run InstantForget and all baselines from `adaptive-defense/src/run_e*.py`.

The cross-domain stress test additionally uses a Brain Tumor MRI dataset, the
COVID-19 Radiography database, and ModelNet10; download helpers live in
`adaptive-defense/src/prepare_e22_data.py`.

## Notes

- The closed-form erasure editors (SVD-of-`D`, LEACE, DAMP-style) and the
  projection audit are given **oracle paired clean/triggered features**, i.e.
  strictly more information than InstantForget receives. InstantForget itself
  uses clean calibration data only at deployment.
- The BackdoorBench baselines rely on the upstream
  [BackdoorBench](https://github.com/SCLBD/BackdoorBench) repository; see
  `baselines/README.md` for the exact integration steps.
