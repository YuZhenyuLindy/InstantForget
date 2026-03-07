#!/usr/bin/env python3
"""
InstantForget ECCV 2026 — Fixed training configuration (v2).

Changes vs run_experiments.py:
  1. Data augmentation: RandomCrop(32,padding=4) + RandomHorizontalFlip for CIFAR train sets
  2. Optimizer: SGD(lr=0.1, momentum=0.9, wd=5e-4) instead of Adam(lr=1e-4)

Usage: same as run_experiments.py, e.g.:
  python run_experiments_v2.py --mode train --dataset CIFAR10 --arch resnet18 --attack badnets
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import os
import time
import random

# ---- Import everything from original module ----
from run_experiments import (
    CIFAR20Dataset, DATA_ROOT, set_seed,
    run_single_experiment, run_baselines,
    mode_full, mode_ablation, mode_sensitivity, mode_tsne,
    BackdoorDataset, BadNetsTrigger,
)
from attacks import create_attack, create_backdoor_dataset
from models import build_model, ARCH_REGISTRY
from instant_forget import InstantForgetModel, evaluate, extract_flat_features
from defenses import create_defense, DEFENSE_REGISTRY
from visualize import plot_tsne, extract_features, reactivation_analysis, plot_hyperparam_sensitivity

import argparse
import json
import copy


# ============================================================
# FIXED: load_dataset with data augmentation for CIFAR
# ============================================================
def load_dataset(name, data_root=None):
    """Load dataset with proper data augmentation for CIFAR variants."""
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
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), norm3
        ])
        tf_test = transforms.Compose([transforms.ToTensor(), norm3])
        train = torchvision.datasets.CIFAR10(root, True, download=False, transform=tf_train)
        test = torchvision.datasets.CIFAR10(root, False, download=False, transform=tf_test)
        return train, test, 10, (3, 32, 32)

    elif name == 'CIFAR20':
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), norm3
        ])
        tf_test = transforms.Compose([transforms.ToTensor(), norm3])
        c100_train = torchvision.datasets.CIFAR100(root, True, download=False, transform=tf_train)
        c100_test = torchvision.datasets.CIFAR100(root, False, download=False, transform=tf_test)
        return CIFAR20Dataset(c100_train), CIFAR20Dataset(c100_test), 20, (3, 32, 32)

    elif name == 'CIFAR100':
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), norm3
        ])
        tf_test = transforms.Compose([transforms.ToTensor(), norm3])
        train = torchvision.datasets.CIFAR100(root, True, download=False, transform=tf_train)
        test = torchvision.datasets.CIFAR100(root, False, download=False, transform=tf_test)
        return train, test, 100, (3, 32, 32)

    elif name == 'TinyImageNet':
        tf_train = transforms.Compose([
            transforms.Resize(64), transforms.CenterCrop(64),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), norm3
        ])
        tf_test = transforms.Compose([
            transforms.Resize(64), transforms.CenterCrop(64),
            transforms.ToTensor(), norm3
        ])
        train = torchvision.datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200/train'), tf_train)
        test = torchvision.datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200/val'), tf_test)
        return train, test, 200, (3, 64, 64)

    else:
        raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# FIXED: train_backdoored_model with SGD optimizer
# ============================================================
def train_backdoored_model(arch, dataset_name, attack_name, image_shape,
                           num_classes, train_dataset, test_dataset,
                           poison_ratio=0.1, target_label=0,
                           epochs=200, lr=1e-4, batch_size=128,
                           device='cuda', save_dir='./models_eccv',
                           **attack_kwargs):
    """Train a model on poisoned data and save it. Uses SGD with proper lr."""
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

    # Build model — FIXED: use SGD with higher lr
    model = build_model(arch, num_classes, image_shape[0], image_shape[1]).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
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
# Experiment modes (override to use fixed load_dataset / train)
# ============================================================
def mode_single(args):
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)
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


def mode_train(args):
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(args.dataset, args.data_dir)
    model = train_backdoored_model(
        args.arch, args.dataset, args.attack, img_shape, n_cls,
        train_ds, test_ds, poison_ratio=args.poison_ratio,
        target_label=args.target_label, epochs=args.train_epochs,
        device=device, save_dir=args.save_dir
    )
    trigger = create_attack(args.attack, img_shape)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    all_idx = list(range(len(test_ds)))
    bd_test = BackdoorDataset(test_ds, all_idx, trigger, args.target_label)
    bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False)
    clean_acc = evaluate(model, test_loader, device)
    asr = evaluate(model, bd_loader, device)
    print(f"\n[Train Done] Clean Acc: {clean_acc:.2f}%, ASR: {asr:.2f}%")


def mode_full_v2(args):
    datasets = ['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20', 'CIFAR100']
    attacks = ['badnets', 'blended', 'wanet', 'sig']
    archs = ['resnet18', 'vgg16', 'wrn2810']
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

    out_path = os.path.join(args.output_dir, 'full_results.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Full] Results saved to {out_path}")


def mode_ablation_v2(args):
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


def mode_sensitivity_v2(args):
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

    plot_path = os.path.join(args.output_dir, f'fig_sensitivity_{args.dataset}.pdf')
    os.makedirs(args.output_dir, exist_ok=True)
    plot_hyperparam_sensitivity(sensitivity_results, plot_path)
    json_path = os.path.join(args.output_dir, f'sensitivity_{args.dataset}.json')
    with open(json_path, 'w') as f:
        json.dump(sensitivity_results, f, indent=2)
    print(f"[Sensitivity] Results saved to {json_path}")


def mode_tsne_v2(args):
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
        feat_dim = extract_flat_features(model, torch.randn(1, *img_shape).to(device)).shape[1]

    ifm = InstantForgetModel(model, feat_dim).to(device)
    ifm.setup(cl_est, tr_est, fm, device)

    feats_clean, labels_clean = extract_features(model, test_loader, device, max_batches=10)
    triggered_clean = np.zeros(len(feats_clean), dtype=bool)
    feats_trig, labels_trig = extract_features(model, bd_loader, device, max_batches=10)
    triggered_trig = np.ones(len(feats_trig), dtype=bool)

    feats_orig = np.concatenate([feats_clean, feats_trig])
    labels_orig = np.concatenate([labels_clean, labels_trig])
    trig_orig = np.concatenate([triggered_clean, triggered_trig])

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


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='InstantForget ECCV Experiments (v2 - fixed training)')

    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'full', 'baselines', 'ablation',
                                 'sensitivity', 'tsne', 'reactivation', 'train'])
    parser.add_argument('--dataset', '-d', type=str, default='CIFAR10',
                        choices=['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20',
                                 'CIFAR100', 'TinyImageNet'])
    parser.add_argument('--arch', type=str, default='resnet18',
                        choices=list(ARCH_REGISTRY.keys()))
    parser.add_argument('--attack', type=str, default='badnets',
                        choices=['badnets', 'blended', 'wanet', 'sig'])
    parser.add_argument('--poison_ratio', type=float, default=0.1)
    parser.add_argument('--target_label', type=int, default=0)
    parser.add_argument('--train_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--subspace_dim', type=int, default=35)
    parser.add_argument('--projection_strength', type=float, default=0.95)
    parser.add_argument('--smoothing_samples', type=int, default=10)
    parser.add_argument('--smoothing_sigma', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--save_dir', type=str, default='./models_eccv')
    parser.add_argument('--output_dir', type=str, default='./results_eccv')

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"InstantForget ECCV 2026 Experiments (v2 - fixed training)")
    print(f"Mode: {args.mode} | Device: {args.device}")
    print(f"{'='*60}")

    set_seed(args.seed)

    if args.mode == 'single':
        mode_single(args)
    elif args.mode == 'full':
        mode_full_v2(args)
    elif args.mode == 'ablation':
        mode_ablation_v2(args)
    elif args.mode == 'sensitivity':
        mode_sensitivity_v2(args)
    elif args.mode == 'tsne':
        mode_tsne_v2(args)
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
