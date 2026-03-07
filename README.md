# InstantForget

**Inference-Time Backdoor Removal Without Retraining via Subspace Projection and Gated Smoothing**

*ECCV 2026*

## Overview

InstantForget is a **training-free** framework for backdoor unlearning that operates entirely at inference time. Instead of modifying model parameters, it edits intermediate representations through two stages:

- **Stage I: Subspace Projection** — Identifies trigger-sensitive directions via PCA on paired clean/triggered features and attenuates them through a shrinkage operator.
- **Stage II: Gated Randomized Smoothing** — Selectively applies perturb-and-aggregate inference to suppress residual nonlinear dependencies.

The method achieves substantial ASR reduction with ~800x speedup and 12,000x fewer FLOPs compared to retraining.

## Key Findings

- **Functional unlearning paradigm**: Forgetting can be achieved by editing representations at inference time, without parameter updates.
- **Spectral compactness condition**: Projection-based unlearning succeeds when the trigger-induced feature shift is spectrally compact (concentrated in few singular values) and fails when it is diffuse.
- **Efficiency**: Training-free operation enables deployment on edge devices, Model-as-a-Service endpoints, and concurrent multi-client federated settings.

## Repository Structure

```
InstantForget/
├── instant_forget.py       # Core algorithm (subspace projection + gated smoothing)
├── attacks.py              # Backdoor attack implementations (BadNets, Blended, WaNet, SIG)
├── defenses.py             # Baseline defense methods (Fine-Pruning, NAD, ANP, I-BAU)
├── models.py               # Model wrappers (ResNet-18, VGG-16, WRN-28-10)
├── run_experiments.py       # Main experiment runner (Adam training)
├── run_experiments_v2.py    # Experiment runner (SGD training with augmentation)
├── visualize.py             # t-SNE visualization and sensitivity plotting
├── spectral_analysis.py     # SVD spectral analysis of trigger-task entanglement
├── restyle_figures.py       # Publication figure styling
├── scripts/
│   ├── run_all.sh           # Run all experiments for a dataset
│   └── run_job.sh           # Run experiments for a dataset x architecture
├── notebooks/
│   └── InstantForget_ECCV_Colab.ipynb  # Google Colab notebook
└── results/                 # Example experimental results (JSON)
```

## Requirements

```bash
pip install -r requirements.txt
```

- Python >= 3.8
- PyTorch >= 1.12
- torchvision
- scikit-learn
- matplotlib
- numpy

## Quick Start

### Single dataset experiment

```bash
python run_experiments.py --mode full --dataset CIFAR10 --device cuda
```

### Run specific experiment modes

```bash
# Train backdoored model
python run_experiments.py --mode train --dataset CIFAR10

# Main evaluation
python run_experiments.py --mode single --dataset CIFAR10

# Ablation study
python run_experiments.py --mode ablation --dataset CIFAR10

# Hyperparameter sensitivity
python run_experiments.py --mode sensitivity --dataset CIFAR10

# t-SNE visualization
python run_experiments.py --mode tsne --dataset CIFAR10

# Baseline defenses comparison
python run_experiments.py --mode baselines --dataset CIFAR10
```

### Multi-architecture evaluation (SGD training)

```bash
python run_experiments_v2.py --mode full --dataset CIFAR10 --arch resnet18 --device cuda
python run_experiments_v2.py --mode full --dataset CIFAR10 --arch vgg16 --device cuda
python run_experiments_v2.py --mode full --dataset CIFAR10 --arch wrn2810 --device cuda
```

### Run all datasets in parallel

```bash
bash scripts/run_all.sh
```

### Google Colab

Open `notebooks/InstantForget_ECCV_Colab.ipynb` in Google Colab for a self-contained demo.

## Supported Configurations

| Component | Options |
|-----------|---------|
| **Datasets** | MNIST, FashionMNIST, CIFAR-10, CIFAR-20, CIFAR-100 |
| **Architectures** | ResNet-18, VGG-16, WideResNet-28-10 |
| **Attacks** | BadNets, Blended, WaNet, SIG |
| **Defenses** | Fine-Pruning, NAD, ANP, I-BAU, Fine-tune, Retrain |

## Hyperparameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `k` | Subspace dimension | 35 |
| `alpha` | Projection strength | 0.95 |
| `K` | Smoothing samples | 10 |
| `sigma` | Noise standard deviation | 1.0 |
| `tau` | Gating threshold | Calibrated on validation set |

## Citation

```bibtex
@inproceedings{instantforget2026,
  title={InstantForget: Inference-Time Backdoor Removal Without Retraining via Subspace Projection and Gated Smoothing},
  author={Anonymous},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
