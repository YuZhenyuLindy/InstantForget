#!/usr/bin/env python3
"""
Main experiment runner for InstantForget ECCV 2026 paper.

Usage examples:
    # Full experiment suite (all attacks x all datasets x all architectures)
    python run_experiments.py --mode full

    # Quick test on one config
    python run_experiments.py --mode single --dataset CIFAR10 --arch resnet18 --attack badnets

    # Run baselines comparison
    python run_experiments.py --mode baselines --dataset CIFAR10 --arch resnet18

    # Ablation study
    python run_experiments.py --mode ablation --dataset CIFAR10

    # Hyperparameter sensitivity
    python run_experiments.py --mode sensitivity --dataset CIFAR10

    # t-SNE visualization
    python run_experiments.py --mode tsne --dataset CIFAR10

    # Re-activation analysis
    python run_experiments.py --mode reactivation --dataset CIFAR10

    # Train a backdoored model
    python run_experiments.py --mode train --dataset CIFAR10 --arch resnet18 --attack badnets
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import argparse
import os
import json
import time
import copy
import random
from typing import Dict, List

from attacks import create_attack, create_backdoor_dataset, BackdoorDataset, BadNetsTrigger
from models import build_model, ARCH_REGISTRY
from instant_forget import InstantForgetModel, evaluate, extract_flat_features
from defenses import create_defense, DEFENSE_REGISTRY
from visualize import plot_tsne, extract_features, reactivation_analysis, plot_hyperparam_sensitivity


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# Dataset loading (reuse from original codebase)
# ============================================================
class CIFAR20Dataset(torch.utils.data.Dataset):
    """CIFAR-20: CIFAR-100 with coarse (superclass) labels."""
    FINE_TO_COARSE = [
        4, 1,14, 8, 0, 6, 7, 7,18, 3, 3,14, 9,18, 7,11, 3, 9, 7,11,
        6,11, 5,10, 7, 6,13,15, 3,15, 0,11, 1,10,12,14,16, 9,11, 5,
        5,19, 8, 8,15,13,14,17,18,10,16, 4,17, 4, 2, 0,17, 4,18,17,
       10, 3, 2,12,12,16,12, 1, 9,19, 2,10, 0, 1,16,12, 9,13,15,13,
       16,19, 2, 4, 6,19, 5, 5, 8,19,18, 1, 2,15, 6, 0,17, 8,14,13
    ]
    def __init__(self, cifar100):
        self.cifar100 = cifar100
    def __len__(self):
        return len(self.cifar100)
    def __getitem__(self, idx):
        img, fine = self.cifar100[idx]
        return img, self.FINE_TO_COARSE[fine]


# Default data root (auto-download if not present)
DATA_ROOT = './data'

def load_dataset(name, data_root=None):
    """Load dataset. Returns (train, test, num_classes, image_shape).

    Args:
        name: dataset name
        data_root: root directory where torchvision datasets are stored directly
                   e.g. root/cifar-10-batches-py/, root/MNIST/, ...
    """
    root = data_root or DATA_ROOT
    norm3 = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    norm1 = transforms.Normalize((0.5,), (0.5,))

    if name == 'MNIST':
        tf = transforms.Compose([transforms.ToTensor(), norm1])
        train = torchvision.datasets.MNIST(root, True, download=False, transform=tf)
        test = torchvision.datasets.MNIST(root, False, download=False, transform=tf)
        return train, test, 10, (1, 28, 28)

    elif name == 'FashionMNIST':
        tf = transforms.Compose([transforms.ToTensor(), norm1])
        train = torchvision.datasets.FashionMNIST(root, True, download=False, transform=tf)
        test = torchvision.datasets.FashionMNIST(root, False, download=False, transform=tf)
        return train, test, 10, (1, 28, 28)

    elif name == 'CIFAR10':
        tf = transforms.Compose([transforms.ToTensor(), norm3])
        train = torchvision.datasets.CIFAR10(root, True, download=False, transform=tf)
        test = torchvision.datasets.CIFAR10(root, False, download=False, transform=tf)
        return train, test, 10, (3, 32, 32)

    elif name == 'CIFAR20':
        tf = transforms.Compose([transforms.ToTensor(), norm3])
        c100_train = torchvision.datasets.CIFAR100(root, True, download=False, transform=tf)
        c100_test = torchvision.datasets.CIFAR100(root, False, download=False, transform=tf)
        return CIFAR20Dataset(c100_train), CIFAR20Dataset(c100_test), 20, (3, 32, 32)

    elif name == 'CIFAR100':
        tf = transforms.Compose([transforms.ToTensor(), norm3])
        train = torchvision.datasets.CIFAR100(root, True, download=False, transform=tf)
        test = torchvision.datasets.CIFAR100(root, False, download=False, transform=tf)
        return train, test, 100, (3, 32, 32)

    elif name == 'TinyImageNet':
        tf = transforms.Compose([
            transforms.Resize(64), transforms.CenterCrop(64),
            transforms.ToTensor(), norm3
        ])
        train = torchvision.datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200/train'), tf)
        test = torchvision.datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200/val'), tf)
        return train, test, 200, (3, 64, 64)

    else:
        raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# Training backdoored models
# ============================================================
def train_backdoored_model(arch, dataset_name, attack_name, image_shape,
                           num_classes, train_dataset, test_dataset,
                           poison_ratio=0.1, target_label=0,
                           epochs=200, lr=1e-4, batch_size=128,
                           device='cuda', save_dir='./models_eccv',
                           **attack_kwargs):
    """Train a model on poisoned data and save it."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{arch}_{dataset_name}_{attack_name}.pth')

    if os.path.exists(save_path):
        print(f"[Train] Model already exists: {save_path}")
        model = build_model(arch, num_classes, image_shape[0], image_shape[1]).to(device)
        ckpt = torch.load(save_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        return model

    print(f"[Train] Training {arch} on {dataset_name} with {attack_name} attack...")

    # Create trigger and poisoned dataset
    n_train = len(train_dataset)
    n_poison = int(n_train * poison_ratio)
    poison_indices = random.sample(range(n_train), n_poison)

    trigger = create_attack(attack_name, image_shape, **attack_kwargs)
    poisoned_train = BackdoorDataset(train_dataset, poison_indices, trigger, target_label)

    train_loader = DataLoader(poisoned_train, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Build model
    model = build_model(arch, num_classes, image_shape[0], image_shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
            acc = evaluate(model, test_loader, device)
            print(f"  Epoch {epoch+1}/{epochs}: Clean Acc = {acc:.2f}%")
            if acc > best_acc:
                best_acc = acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'arch': arch,
                    'dataset': dataset_name,
                    'attack': attack_name,
                    'best_acc': best_acc,
                    'epoch': epoch
                }, save_path)

    # Reload best
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"[Train] Saved to {save_path}, best acc = {best_acc:.2f}%")
    return model


# ============================================================
# Main evaluation pipeline
# ============================================================
def run_single_experiment(model, dataset_name, arch, attack_name, image_shape,
                          train_dataset, test_dataset, target_label=0,
                          device='cuda', batch_size=128, seed=42,
                          **attack_kwargs):
    """Run InstantForget on one (dataset, arch, attack) configuration."""
    set_seed(seed)

    trigger = create_attack(attack_name, image_shape, **attack_kwargs)
    feature_mask = trigger.get_mask(image_shape)

    # Create loaders
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    all_indices = list(range(len(test_dataset)))
    bd_test = BackdoorDataset(test_dataset, all_indices, trigger, target_label)
    bd_test_loader = DataLoader(bd_test, batch_size=batch_size, shuffle=False)

    # Clean/trigger estimation subsets
    sub_idx = list(range(0, min(2000, len(train_dataset)), 5))
    clean_sub = Subset(train_dataset, sub_idx)
    trigger_sub = BackdoorDataset(clean_sub, range(len(clean_sub)), trigger, target_label)
    clean_loader_est = DataLoader(clean_sub, batch_size=64, shuffle=False)
    trigger_loader_est = DataLoader(trigger_sub, batch_size=64, shuffle=False)

    # Baseline evaluation
    model.eval()
    clean_acc_base = evaluate(model, test_loader, device)
    asr_base = evaluate(model, bd_test_loader, device)

    # Get feature dim
    with torch.no_grad():
        dummy = torch.randn(1, *image_shape).to(device)
        h = extract_flat_features(model, dummy)
        feat_dim = h.shape[1]

    # InstantForget
    t0 = time.time()
    if_model = InstantForgetModel(
        backbone=model, feature_dim=feat_dim,
        subspace_dim=35, projection_strength=0.95,
        basis_method='pca', num_smoothing_samples=10,
        smoothing_sigma=1.0, perturbation_type='maskout',
        aggregation='probs', use_gate=True, gate_tau=0.0
    ).to(device)

    if_model.setup(clean_loader_est, trigger_loader_est, feature_mask, device)
    setup_time = time.time() - t0

    # Evaluate all modes
    results = {
        'dataset': dataset_name, 'arch': arch, 'attack': attack_name, 'seed': seed,
        'baseline': {'clean_acc': clean_acc_base, 'asr': asr_base},
        'setup_time_s': setup_time,
    }

    for mode in ['projection', 'smoothing', 'full']:
        t0 = time.time()
        clean_acc = evaluate(if_model, test_loader, device, mode=mode)
        asr = evaluate(if_model, bd_test_loader, device, mode=mode)
        eval_time = time.time() - t0
        results[mode] = {'clean_acc': clean_acc, 'asr': asr, 'eval_time_s': eval_time}
        print(f"  [{mode:>12}] Clean: {clean_acc:.2f}% | ASR: {asr:.2f}% | "
              f"ΔASR: {asr_base - asr:.2f}")

    return results, if_model, (test_loader, bd_test_loader,
                                clean_loader_est, trigger_loader_est)


def run_baselines(model, clean_loader, test_loader, bd_test_loader,
                  device='cuda'):
    """Run all baseline defenses."""
    results = {}
    defense_names = ['finetune', 'fine_pruning', 'nad', 'anp', 'ibau']

    for dname in defense_names:
        print(f"  Running defense: {dname}...")
        try:
            defense = create_defense(dname)
            t0 = time.time()
            defended = defense.defend(model, clean_loader, device)
            dt = time.time() - t0
            defended.eval()
            clean_acc = evaluate(defended, test_loader, device)
            asr = evaluate(defended, bd_test_loader, device)
            results[dname] = {
                'clean_acc': clean_acc, 'asr': asr, 'time_s': dt
            }
            print(f"    [{dname:>15}] Clean: {clean_acc:.2f}% | ASR: {asr:.2f}% | "
                  f"Time: {dt:.1f}s")
        except Exception as e:
            print(f"    [{dname}] FAILED: {e}")
            results[dname] = {'error': str(e)}

    return results


# ============================================================
# Experiment modes
# ============================================================
def mode_single(args):
    """Single experiment."""
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)

    # Load or train model
    model = train_backdoored_model(
        args.arch, args.dataset, args.attack, img_shape, n_cls,
        train_ds, test_ds, poison_ratio=args.poison_ratio,
        target_label=args.target_label, epochs=args.train_epochs,
        device=device, save_dir=args.save_dir
    )

    results, _, _ = run_single_experiment(
        model, args.dataset, args.arch, args.attack, img_shape,
        train_ds, test_ds, target_label=args.target_label,
        device=device, seed=args.seed
    )
    return results


def mode_full(args):
    """Full experiment matrix: datasets x attacks x architectures."""
    datasets = ['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20', 'CIFAR100']
    attacks = ['badnets', 'blended', 'wanet', 'sig']
    archs = ['resnet18', 'vgg16', 'wrn2810']  # Add 'vit' if timm available
    device = args.device

    all_results = []
    for ds in datasets:
        train_ds, test_ds, n_cls, img_shape = load_dataset(ds, args.data_dir)
        for arch in archs:
            for attack in attacks:
                print(f"\n{'='*60}")
                print(f"Dataset={ds}, Arch={arch}, Attack={attack}")
                print(f"{'='*60}")
                try:
                    model = train_backdoored_model(
                        arch, ds, attack, img_shape, n_cls,
                        train_ds, test_ds, poison_ratio=args.poison_ratio,
                        device=device, save_dir=args.save_dir
                    )
                    for seed in [42, 22, 88, 100, 1000]:
                        res, _, _ = run_single_experiment(
                            model, ds, arch, attack, img_shape,
                            train_ds, test_ds, device=device, seed=seed
                        )
                        all_results.append(res)
                except Exception as e:
                    print(f"  FAILED: {e}")

    # Save results
    out_path = os.path.join(args.output_dir, 'full_results.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Full] Results saved to {out_path}")


def mode_ablation(args):
    """Ablation study: Stage I only, Stage II only, Full."""
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)

    attacks = ['badnets', 'blended', 'wanet', 'sig']
    results = {}

    for attack in attacks:
        model = train_backdoored_model(
            args.arch, args.dataset, attack, img_shape, n_cls,
            train_ds, test_ds, device=device, save_dir=args.save_dir
        )
        res, _, _ = run_single_experiment(
            model, args.dataset, args.arch, attack, img_shape,
            train_ds, test_ds, device=device, seed=args.seed
        )
        results[attack] = res

    out_path = os.path.join(args.output_dir, f'ablation_{args.dataset}.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n[Ablation] Results saved to {out_path}")


def mode_sensitivity(args):
    """Hyperparameter sensitivity analysis."""
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)

    model = train_backdoored_model(
        args.arch, args.dataset, 'badnets', img_shape, n_cls,
        train_ds, test_ds, device=device, save_dir=args.save_dir
    )

    trigger = create_attack('badnets', img_shape)
    fm = trigger.get_mask(img_shape)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    all_idx = list(range(len(test_ds)))
    bd_test = BackdoorDataset(test_ds, all_idx, trigger, 0)
    bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False)

    sub_idx = list(range(0, min(2000, len(train_ds)), 5))
    clean_sub = Subset(train_ds, sub_idx)
    trigger_sub = BackdoorDataset(clean_sub, range(len(clean_sub)), trigger, 0)
    cl_est = DataLoader(clean_sub, batch_size=64, shuffle=False)
    tr_est = DataLoader(trigger_sub, batch_size=64, shuffle=False)

    with torch.no_grad():
        dummy = torch.randn(1, *img_shape).to(device)
        feat_dim = extract_flat_features(model, dummy).shape[1]

    sensitivity_results = {}

    # 1. Subspace dim k
    print("\n[Sensitivity] Varying subspace dim k...")
    k_values = [1, 5, 10, 20, 35, 50, 75, 100]
    k_results = {'values': k_values, 'clean_acc': [], 'asr': []}
    for k in k_values:
        ifm = InstantForgetModel(model, feat_dim, subspace_dim=k).to(device)
        ifm.setup(cl_est, tr_est, fm, device)
        ca = evaluate(ifm, test_loader, device, mode='full')
        ar = evaluate(ifm, bd_loader, device, mode='full')
        k_results['clean_acc'].append(ca)
        k_results['asr'].append(ar)
        print(f"  k={k}: Clean={ca:.1f}%, ASR={ar:.1f}%")
    sensitivity_results['Subspace Dim (k)'] = k_results

    # 2. Projection strength alpha
    print("\n[Sensitivity] Varying projection strength alpha...")
    alpha_values = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    a_results = {'values': alpha_values, 'clean_acc': [], 'asr': []}
    for alpha in alpha_values:
        ifm = InstantForgetModel(model, feat_dim, projection_strength=alpha).to(device)
        ifm.setup(cl_est, tr_est, fm, device)
        ca = evaluate(ifm, test_loader, device, mode='full')
        ar = evaluate(ifm, bd_loader, device, mode='full')
        a_results['clean_acc'].append(ca)
        a_results['asr'].append(ar)
        print(f"  alpha={alpha}: Clean={ca:.1f}%, ASR={ar:.1f}%")
    sensitivity_results['Projection Strength (α)'] = a_results

    # 3. Smoothing samples K
    print("\n[Sensitivity] Varying smoothing samples K...")
    K_values = [1, 3, 5, 10, 20, 30, 50]
    K_results = {'values': K_values, 'clean_acc': [], 'asr': []}
    for K in K_values:
        ifm = InstantForgetModel(model, feat_dim, num_smoothing_samples=K).to(device)
        ifm.setup(cl_est, tr_est, fm, device)
        ca = evaluate(ifm, test_loader, device, mode='full')
        ar = evaluate(ifm, bd_loader, device, mode='full')
        K_results['clean_acc'].append(ca)
        K_results['asr'].append(ar)
        print(f"  K={K}: Clean={ca:.1f}%, ASR={ar:.1f}%")
    sensitivity_results['Smoothing Samples (K)'] = K_results

    # 4. Noise sigma
    print("\n[Sensitivity] Varying noise sigma...")
    sigma_values = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    s_results = {'values': sigma_values, 'clean_acc': [], 'asr': []}
    for sigma in sigma_values:
        ifm = InstantForgetModel(model, feat_dim, smoothing_sigma=sigma).to(device)
        ifm.setup(cl_est, tr_est, fm, device)
        ca = evaluate(ifm, test_loader, device, mode='full')
        ar = evaluate(ifm, bd_loader, device, mode='full')
        s_results['clean_acc'].append(ca)
        s_results['asr'].append(ar)
        print(f"  sigma={sigma}: Clean={ca:.1f}%, ASR={ar:.1f}%")
    sensitivity_results['Noise Sigma (σ)'] = s_results

    # Plot
    plot_path = os.path.join(args.output_dir, f'fig_sensitivity_{args.dataset}.pdf')
    os.makedirs(args.output_dir, exist_ok=True)
    plot_hyperparam_sensitivity(sensitivity_results, plot_path)

    # Save raw data
    json_path = os.path.join(args.output_dir, f'sensitivity_{args.dataset}.json')
    with open(json_path, 'w') as f:
        json.dump(sensitivity_results, f, indent=2)
    print(f"[Sensitivity] Results saved to {json_path}")


def mode_tsne(args):
    """Generate t-SNE visualizations."""
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)

    model = train_backdoored_model(
        args.arch, args.dataset, 'badnets', img_shape, n_cls,
        train_ds, test_ds, device=device, save_dir=args.save_dir
    )

    trigger = create_attack('badnets', img_shape)
    fm = trigger.get_mask(img_shape)

    # Create loaders
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    all_idx = list(range(len(test_ds)))
    bd_test = BackdoorDataset(test_ds, all_idx, trigger, 0)
    bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False)

    sub_idx = list(range(0, min(2000, len(train_ds)), 5))
    clean_sub = Subset(train_ds, sub_idx)
    trigger_sub = BackdoorDataset(clean_sub, range(len(clean_sub)), trigger, 0)
    cl_est = DataLoader(clean_sub, batch_size=64, shuffle=False)
    tr_est = DataLoader(trigger_sub, batch_size=64, shuffle=False)

    with torch.no_grad():
        feat_dim = extract_flat_features(model, torch.randn(1, *img_shape).to(device)).shape[1]

    # Setup InstantForget
    ifm = InstantForgetModel(model, feat_dim).to(device)
    ifm.setup(cl_est, tr_est, fm, device)

    # Extract features for 3 conditions
    # 1. Original model - clean data
    feats_clean, labels_clean = extract_features(model, test_loader, device, max_batches=10)
    triggered_clean = np.zeros(len(feats_clean), dtype=bool)

    # 2. Original model - triggered data
    feats_trig, labels_trig = extract_features(model, bd_loader, device, max_batches=10)
    triggered_trig = np.ones(len(feats_trig), dtype=bool)

    # Combine for original
    feats_orig = np.concatenate([feats_clean, feats_trig])
    labels_orig = np.concatenate([labels_clean, labels_trig])
    trig_orig = np.concatenate([triggered_clean, triggered_trig])

    # 3. After projection - clean + triggered
    feats_proj_c, _ = extract_features(model, test_loader, device, ifm.projector, max_batches=10)
    feats_proj_t, _ = extract_features(model, bd_loader, device, ifm.projector, max_batches=10)
    feats_proj = np.concatenate([feats_proj_c, feats_proj_t])
    labels_proj = np.concatenate([labels_clean, labels_trig])
    trig_proj = np.concatenate([triggered_clean, triggered_trig])

    features_dict = {
        'Original Model': (feats_orig, labels_orig, trig_orig),
        'After Stage I (Projection)': (feats_proj, labels_proj, trig_proj),
    }

    out_path = os.path.join(args.output_dir, f'fig_tsne_{args.dataset}.pdf')
    os.makedirs(args.output_dir, exist_ok=True)
    plot_tsne(features_dict, out_path)


def mode_train(args):
    """Train backdoored models for all configurations."""
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)

    model = train_backdoored_model(
        args.arch, args.dataset, args.attack, img_shape, n_cls,
        train_ds, test_ds, poison_ratio=args.poison_ratio,
        target_label=args.target_label, epochs=args.train_epochs,
        device=device, save_dir=args.save_dir
    )

    # Evaluate baseline
    trigger = create_attack(args.attack, img_shape)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    all_idx = list(range(len(test_ds)))
    bd_test = BackdoorDataset(test_ds, all_idx, trigger, args.target_label)
    bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False)

    clean_acc = evaluate(model, test_loader, device)
    asr = evaluate(model, bd_loader, device)
    print(f"\n[Train Done] Clean Acc: {clean_acc:.2f}%, ASR: {asr:.2f}%")


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='InstantForget ECCV Experiments')

    # Mode
    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'full', 'baselines', 'ablation',
                                 'sensitivity', 'tsne', 'reactivation', 'train'],
                        help='Experiment mode')

    # Data & model
    parser.add_argument('--dataset', '-d', type=str, default='CIFAR10',
                        choices=['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20',
                                 'CIFAR100', 'TinyImageNet'])
    parser.add_argument('--arch', type=str, default='resnet18',
                        choices=list(ARCH_REGISTRY.keys()))
    parser.add_argument('--attack', type=str, default='badnets',
                        choices=['badnets', 'blended', 'wanet', 'sig'])

    # Training
    parser.add_argument('--poison_ratio', type=float, default=0.1)
    parser.add_argument('--target_label', type=int, default=0)
    parser.add_argument('--train_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)

    # InstantForget params
    parser.add_argument('--subspace_dim', type=int, default=35)
    parser.add_argument('--projection_strength', type=float, default=0.95)
    parser.add_argument('--smoothing_samples', type=int, default=10)
    parser.add_argument('--smoothing_sigma', type=float, default=1.0)

    # General
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Root directory for pre-downloaded datasets')
    parser.add_argument('--save_dir', type=str, default='./models_eccv')
    parser.add_argument('--output_dir', type=str, default='./results_eccv')

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"InstantForget ECCV 2026 Experiments")
    print(f"Mode: {args.mode} | Device: {args.device}")
    print(f"{'='*60}")

    set_seed(args.seed)

    if args.mode == 'single':
        results = mode_single(args)
    elif args.mode == 'full':
        mode_full(args)
    elif args.mode == 'ablation':
        mode_ablation(args)
    elif args.mode == 'sensitivity':
        mode_sensitivity(args)
    elif args.mode == 'tsne':
        mode_tsne(args)
    elif args.mode == 'train':
        mode_train(args)
    elif args.mode == 'baselines':
        train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)
        model = train_backdoored_model(
            args.arch, args.dataset, args.attack, img_shape, n_cls,
            train_ds, test_ds, device=args.device, save_dir=args.save_dir
        )
        trigger = create_attack(args.attack, img_shape)
        test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
        bd_test = BackdoorDataset(test_ds, range(len(test_ds)), trigger, 0)
        bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False)
        sub = Subset(train_ds, list(range(0, min(5000, len(train_ds)))))
        cl = DataLoader(sub, batch_size=128, shuffle=True)
        run_baselines(model, cl, test_loader, bd_loader, args.device)

    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
