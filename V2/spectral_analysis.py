#!/usr/bin/env python3
"""
Spectral Analysis for InstantForget — Experiments A & B.

Experiment A: SVD singular-value decay of D = H_t - H_c per attack type.
  → Shows BadNets (patch) is low-rank; Blended/WaNet/SIG are full-rank.

Experiment B: Overlap Ω = ||U_task^T  U_trigger||_F^2 vs ASR.
  → Quantifies trigger–task entanglement and correlates it with unlearning failure.

Usage (on GPU machine):
  python spectral_analysis.py --dataset CIFAR10
  python spectral_analysis.py --dataset all          # run all 5 datasets
  python spectral_analysis.py --plot_only             # skip extraction, just plot from saved JSON

Outputs:
  results_spectral/spectral_{dataset}.json   — per-attack SVD + Ω data
  ../figs/fig_svd_decay.pdf                  — Experiment A figure
  ../figs/fig_overlap_asr.pdf                — Experiment B figure
"""

import torch
import torch.nn as nn
import numpy as np
import os, json, argparse, random
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import rcParams

# ── reuse existing infrastructure ─────────────────────────
from run_experiments_v2 import (
    load_dataset, train_backdoored_model, BackdoorDataset
)
from attacks import create_attack
from models import build_model
from instant_forget import extract_flat_features, InstantForgetModel, evaluate

# ── style (matches cartoon figures; fallback for Linux) ──
import matplotlib.font_manager as _fm
_preferred = ['Comic Sans MS', 'Comic Neue', 'DejaVu Sans']
_available = {f.name for f in _fm.fontManager.ttflist}
FONT = next((f for f in _preferred if f in _available), 'sans-serif')
print(f'[Font] Using: {FONT}')
rcParams['font.family']    = FONT
rcParams['font.size']      = 12
rcParams['axes.linewidth'] = 2.0
rcParams['lines.linewidth']= 3.0
rcParams['lines.solid_capstyle'] = 'round'
rcParams['lines.solid_joinstyle']= 'round'
rcParams['legend.fancybox'] = True
rcParams['legend.shadow']   = True
rcParams['legend.framealpha']= 0.92
rcParams['savefig.facecolor']= 'white'

SHADOW = [pe.SimpleLineShadow(offset=(1.5,-1.5), shadow_color='#CCC', alpha=0.4, linewidth=4),
          pe.Normal()]

ATTACK_COLORS = {
    'badnets': '#27AE60',   # green  — low-rank
    'blended': '#E74C3C',   # red    — full-rank
    'wanet':   '#8E44AD',   # purple — full-rank
    'sig':     '#E67E22',   # orange — full-rank
}
ATTACK_LABELS = {
    'badnets': 'BadNets (patch)',
    'blended': 'Blended',
    'wanet':   'WaNet',
    'sig':     'SIG',
}
ATTACK_MARKERS = {'badnets':'o', 'blended':'s', 'wanet':'D', 'sig':'^'}

DATASETS = ['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20', 'CIFAR100']
ATTACKS  = ['badnets', 'blended', 'wanet', 'sig']


# ================================================================
#  Feature extraction
# ================================================================
@torch.no_grad()
def extract_features_batch(model, loader, device, max_batches=30):
    """Extract flat features from model for all samples in loader."""
    model.eval()
    feats = []
    for i, (x, _) in enumerate(loader):
        h = extract_flat_features(model, x.to(device))
        feats.append(h.cpu())
        if i >= max_batches:
            break
    return torch.cat(feats, dim=0).numpy()


# ================================================================
#  Core analysis: SVD + Overlap for one (dataset, attack) pair
# ================================================================
def analyze_one(model, dataset_name, attack_name, img_shape,
                test_dataset, target_label, device, k_trigger=35, k_task=50):
    """
    Returns dict with:
      singular_values: list of floats (all singular values of D)
      cumulative_energy: list of floats (cumulative % energy)
      omega: float (overlap metric)
      asr_full: float (ASR after full InstantForget)
      clean_acc: float (clean accuracy of backdoored model)
      asr_baseline: float (ASR of backdoored model, no defense)
    """
    # ── loaders ──
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    trigger = create_attack(attack_name, img_shape)
    all_idx = list(range(len(test_dataset)))
    bd_test = BackdoorDataset(test_dataset, all_idx, trigger, target_label)
    bd_loader = DataLoader(bd_test, batch_size=128, shuffle=False, num_workers=2)

    # ── baseline metrics ──
    clean_acc = evaluate(model, test_loader, device)
    asr_baseline = evaluate(model, bd_loader, device)

    # ── extract features ──
    H_c = extract_features_batch(model, test_loader, device)
    H_t = extract_features_batch(model, bd_loader, device)
    n = min(len(H_c), len(H_t))
    H_c, H_t = H_c[:n], H_t[:n]

    # ── D = H_t - H_c ──
    D = H_t - H_c

    # ── SVD of D ──
    U_d, S, Vt = np.linalg.svd(D, full_matrices=False)
    total_energy = np.sum(S ** 2)
    cum_energy = np.cumsum(S ** 2) / (total_energy + 1e-12) * 100.0

    # ── trigger subspace: top-k_trigger directions of D ──
    from sklearn.decomposition import PCA
    k_t = min(k_trigger, D.shape[1], D.shape[0])
    pca_trigger = PCA(n_components=k_t)
    pca_trigger.fit(D)
    U_trigger = pca_trigger.components_.T  # (feat_dim, k_t)

    # ── task subspace: top-k_task PCA directions of H_c ──
    k_tk = min(k_task, H_c.shape[1], H_c.shape[0])
    pca_task = PCA(n_components=k_tk)
    pca_task.fit(H_c)
    U_task = pca_task.components_.T  # (feat_dim, k_tk)

    # ── overlap Ω = ||U_task^T U_trigger||_F^2 ──
    overlap_matrix = U_task.T @ U_trigger   # (k_tk, k_t)
    omega = float(np.sum(overlap_matrix ** 2))

    # ── run InstantForget (projection only) to get ASR after defense ──
    feat_dim = H_c.shape[1]
    ifm = InstantForgetModel(model, feat_dim, subspace_dim=k_trigger).to(device)
    # estimate subspace — call projector directly (no mask needed for projection)
    n_est = min(500, len(test_dataset))
    est_idx = random.sample(range(len(test_dataset)), n_est)
    from torch.utils.data import Subset
    cl_est = DataLoader(Subset(test_dataset, est_idx), batch_size=128, shuffle=False)
    tr_est = DataLoader(Subset(bd_test, est_idx), batch_size=128, shuffle=False)
    ifm.projector.estimate_subspace(model, cl_est, tr_est, device)
    asr_full = evaluate(ifm, bd_loader, device, mode='projection')

    result = {
        'singular_values': S.tolist(),
        'cumulative_energy': cum_energy.tolist(),
        'omega': omega,
        'asr_baseline': asr_baseline,
        'asr_full': asr_full,
        'clean_acc': clean_acc,
        'k_trigger': k_t,
        'k_task': k_tk,
        'feat_dim': feat_dim,
        'n_samples': n,
    }
    return result


# ================================================================
#  Run analysis for all attacks on one dataset
# ================================================================
def run_dataset(dataset_name, args):
    device = args.device
    train_ds, test_ds, n_cls, img_shape = load_dataset(dataset_name, args.data_dir)
    results = {}

    for attack in ATTACKS:
        print(f'\n  [{dataset_name}] Attack: {attack}')
        try:
            model = train_backdoored_model(
                'resnet18', dataset_name, attack, img_shape, n_cls,
                train_ds, test_ds, device=device, save_dir=args.save_dir
            )
            r = analyze_one(model, dataset_name, attack, img_shape,
                            test_ds, args.target_label, device)
            results[attack] = r
            print(f'    SVD top-5: {r["singular_values"][:5]}')
            print(f'    Ω = {r["omega"]:.4f}')
            print(f'    ASR (baseline/proj): {r["asr_baseline"]:.2f}% / {r["asr_full"]:.2f}%')
        except Exception as e:
            print(f'    FAILED: {e}')
            import traceback; traceback.print_exc()

    # save
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f'spectral_{dataset_name}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'  Saved → {out_path}')
    return results


# ================================================================
#  Plotting: Experiment A — SVD decay curves
# ================================================================
def plot_svd_decay(all_data, fig_dir):
    """One subplot per dataset; one line per attack."""
    ds_list = [d for d in DATASETS if d in all_data]
    n = len(ds_list)
    fig, axes = plt.subplots(1, n, figsize=(4.5*n, 4.2))
    fig.patch.set_facecolor('white')
    if n == 1:
        axes = [axes]

    for idx, ds in enumerate(ds_list):
        ax = axes[idx]
        ax.set_facecolor('white')
        for atk in ATTACKS:
            if atk not in all_data[ds]:
                continue
            sv = np.array(all_data[ds][atk]['singular_values'])
            # Normalize: fraction of total energy per component
            sv_norm = (sv ** 2) / (np.sum(sv ** 2) + 1e-12) * 100.0
            x = np.arange(1, min(51, len(sv_norm)+1))
            y = sv_norm[:50]
            ax.plot(x, y, color=ATTACK_COLORS[atk], linewidth=2.8,
                    marker=ATTACK_MARKERS[atk], markersize=6,
                    markerfacecolor='white', markeredgewidth=2,
                    markeredgecolor=ATTACK_COLORS[atk],
                    markevery=5, label=ATTACK_LABELS[atk],
                    path_effects=SHADOW)

        ax.set_xlabel('Singular Value Index', fontsize=12, fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Energy (%)', fontsize=12, fontweight='bold')
        ax.set_title(ds, fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_xlim(0, 52)

    plt.tight_layout(pad=1.5)
    out = os.path.join(fig_dir, 'fig_svd_decay.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[Plot] SVD decay → {out}')


# ================================================================
#  Plotting: Experiment B — Ω vs ASR scatter
# ================================================================
def plot_overlap_asr(all_data, fig_dir):
    """Scatter: x = Ω (overlap), y = ASR after unlearning. One point per (dataset, attack)."""
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    DS_MARKERS = {'MNIST':'o', 'FashionMNIST':'s', 'CIFAR10':'D',
                  'CIFAR20':'^', 'CIFAR100':'v'}
    DS_LABELS  = {'MNIST':'MNIST', 'FashionMNIST':'FMNIST', 'CIFAR10':'CIFAR-10',
                  'CIFAR20':'CIFAR-20', 'CIFAR100':'CIFAR-100'}

    for ds in DATASETS:
        if ds not in all_data:
            continue
        for atk in ATTACKS:
            if atk not in all_data[ds]:
                continue
            omega = all_data[ds][atk]['omega']
            asr   = all_data[ds][atk]['asr_full']
            c = ATTACK_COLORS[atk]
            m = DS_MARKERS.get(ds, 'o')
            ax.scatter(omega, asr, color=c, marker=m, s=160, zorder=5,
                       edgecolors='#333333', linewidths=0.8, alpha=0.9)

    # ── Legend 1: Attack type (color) — bottom-right ──
    atk_handles = [Line2D([0],[0], marker='o', color='w',
                          markerfacecolor=ATTACK_COLORS[a], markeredgecolor='#333',
                          markersize=9, label=ATTACK_LABELS[a]) for a in ATTACKS]
    leg1 = ax.legend(handles=atk_handles, title='Attack', loc='lower right',
                     fontsize=9, title_fontsize=10, handletextpad=0.4,
                     borderpad=0.5, labelspacing=0.35)
    ax.add_artist(leg1)

    # ── Legend 2: Dataset (marker shape) — center-right ──
    ds_handles = [Line2D([0],[0], marker=DS_MARKERS[d], color='w',
                         markerfacecolor='#888888', markeredgecolor='#333',
                         markersize=9, label=DS_LABELS[d])
                  for d in DATASETS if d in all_data]
    ax.legend(handles=ds_handles, title='Dataset', loc='center right',
              fontsize=9, title_fontsize=10, handletextpad=0.4,
              borderpad=0.5, labelspacing=0.35)

    ax.set_xlabel(r'Subspace Overlap $\Omega$', fontsize=13, fontweight='bold')
    ax.set_ylabel('ASR after Projection (%)', fontsize=13, fontweight='bold')
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.2, linestyle='--')

    # ── trend arrows ──
    ax.annotate('Low $\\Omega$\nUnlearning succeeds',
                xy=(0.04, 0.06), xycoords='axes fraction',
                fontsize=9, color='#27AE60', fontweight='bold', alpha=0.75,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#27AE60', alpha=0.5))
    ax.annotate('High $\\Omega$\nUnlearning fails',
                xy=(0.55, 0.88), xycoords='axes fraction',
                fontsize=9, color='#E74C3C', fontweight='bold', alpha=0.75,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#E74C3C', alpha=0.5))

    plt.tight_layout(pad=0.8)
    out = os.path.join(fig_dir, 'fig_overlap_asr.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[Plot] Overlap vs ASR → {out}')


# ================================================================
#  Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(description='Spectral analysis for InstantForget')
    parser.add_argument('--dataset', type=str, default='all',
                        help='Dataset name or "all"')
    parser.add_argument('--arch', type=str, default='resnet18')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_dir', type=str, default='./models_eccv')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./results_spectral')
    parser.add_argument('--fig_dir', type=str, default='./figs')
    parser.add_argument('--target_label', type=int, default=0)
    parser.add_argument('--plot_only', action='store_true',
                        help='Skip feature extraction; plot from existing JSON')
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)

    if args.dataset == 'all':
        ds_list = DATASETS
    else:
        ds_list = [args.dataset]

    # ── Run analysis or load existing ──
    all_data = {}
    for ds in ds_list:
        json_path = os.path.join(args.output_dir, f'spectral_{ds}.json')
        if args.plot_only and os.path.exists(json_path):
            print(f'[Load] {json_path}')
            with open(json_path) as f:
                all_data[ds] = json.load(f)
        else:
            print(f'\n{"="*60}')
            print(f'  Spectral analysis: {ds}')
            print(f'{"="*60}')
            all_data[ds] = run_dataset(ds, args)

    # ── Plot ──
    print(f'\n{"="*60}')
    print('  Generating figures ...')
    print(f'{"="*60}')
    plot_svd_decay(all_data, args.fig_dir)
    plot_overlap_asr(all_data, args.fig_dir)
    print('\nAll done!')


if __name__ == '__main__':
    main()
