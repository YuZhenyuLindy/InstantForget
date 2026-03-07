"""
Visualization module for InstantForget ECCV experiments.
- t-SNE feature visualization (before/after projection)
- Re-activation analysis (fine-tune after unlearning)
- Per-hyperparameter sensitivity plots
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from typing import Optional, List, Dict, Tuple
import os


# ============================================================
# t-SNE Feature Visualization
# ============================================================
def extract_features(model, loader, device, projector=None, max_batches=20):
    """Extract features from a model, optionally applying projection.

    Returns:
        features: np.ndarray of shape (N, D)
        labels: np.ndarray of shape (N,)
        is_triggered: np.ndarray of shape (N,) boolean
    """
    model.eval()
    all_feats = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(loader):
            data = data.to(device)
            # Get features
            if hasattr(model, 'features'):
                h = model.features(data)
            elif hasattr(model, 'feature_extractor'):
                h = model.feature_extractor(data)
                h = h.view(h.size(0), -1)
            else:
                # Try to use the backbone model
                h = data  # fallback
                for name, layer in model.named_children():
                    h = layer(h)
                    if 'avgpool' in name.lower():
                        h = h.view(h.size(0), -1)
                        break

            if projector is not None:
                h = projector(h)

            all_feats.append(h.cpu().numpy())
            all_labels.append(target.numpy())

            if batch_idx >= max_batches:
                break

    features = np.concatenate(all_feats, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return features, labels


def plot_tsne(features_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
              save_path: str, perplexity: int = 30, n_iter: int = 1000,
              figsize: Tuple[int, int] = (18, 5)):
    """Plot t-SNE for multiple feature sets side by side.

    Args:
        features_dict: {title: (features, labels, is_triggered)} dict
            where is_triggered is a boolean array indicating backdoor samples.
        save_path: path to save the figure
    """
    n_plots = len(features_dict)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    for idx, (title, (feats, labels, triggered)) in enumerate(features_dict.items()):
        # Subsample for speed
        n = min(2000, len(feats))
        indices = np.random.choice(len(feats), n, replace=False)
        feats_sub = feats[indices]
        labels_sub = labels[indices]
        triggered_sub = triggered[indices]

        # Fit t-SNE
        tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                     random_state=42)
        embedded = tsne.fit_transform(feats_sub)

        ax = axes[idx]
        # Plot clean samples
        clean_mask = ~triggered_sub
        ax.scatter(embedded[clean_mask, 0], embedded[clean_mask, 1],
                   c=labels_sub[clean_mask], cmap='tab10', alpha=0.4, s=8,
                   label='Clean')
        # Plot triggered samples
        ax.scatter(embedded[triggered_sub, 0], embedded[triggered_sub, 1],
                   c='red', marker='x', alpha=0.8, s=25, label='Triggered')
        ax.set_title(title, fontsize=14)
        ax.legend(fontsize=9, loc='upper right')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[t-SNE] Saved to {save_path}")


# ============================================================
# Re-activation Analysis
# ============================================================
def reactivation_analysis(model, trigger_fn, clean_loader, trigger_loader,
                          device, finetune_epochs_list=[1, 2, 5, 10, 20],
                          lr=1e-4, save_path='fig_reactivation.pdf'):
    """Test whether the unlearned backdoor can be reactivated by fine-tuning.

    Fine-tune the defended model on a small poisoned dataset and track ASR recovery.
    """
    import copy
    from torch.utils.data import DataLoader

    results = {'epochs': [], 'clean_acc': [], 'asr': []}
    criterion = nn.CrossEntropyLoss()

    for max_epochs in finetune_epochs_list:
        model_copy = copy.deepcopy(model).to(device)
        model_copy.train()
        optimizer = torch.optim.SGD(model_copy.parameters(), lr=lr, momentum=0.9)

        # Fine-tune with triggered data
        for epoch in range(max_epochs):
            for data, target in trigger_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model_copy(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        # Evaluate
        model_copy.eval()
        # Clean accuracy
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in clean_loader:
                data, target = data.to(device), target.to(device)
                output = model_copy(data)
                _, pred = output.max(1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        clean_acc = 100.0 * correct / total

        # ASR on triggered data
        correct_t, total_t = 0, 0
        with torch.no_grad():
            for data, target in trigger_loader:
                data, target = data.to(device), target.to(device)
                output = model_copy(data)
                _, pred = output.max(1)
                correct_t += pred.eq(target).sum().item()
                total_t += target.size(0)
        asr = 100.0 * correct_t / total_t

        results['epochs'].append(max_epochs)
        results['clean_acc'].append(clean_acc)
        results['asr'].append(asr)
        print(f"  [Reactivation] epochs={max_epochs}: Clean={clean_acc:.1f}%, ASR={asr:.1f}%")

    # Plot
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(results['epochs'], results['asr'], 'r-o', label='ASR', linewidth=2)
    ax1.set_xlabel('Fine-tune Epochs', fontsize=12)
    ax1.set_ylabel('ASR (%)', color='r', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='r')

    ax2 = ax1.twinx()
    ax2.plot(results['epochs'], results['clean_acc'], 'b-s', label='Clean Acc', linewidth=2)
    ax2.set_ylabel('Clean Accuracy (%)', color='b', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='b')

    fig.legend(loc='upper center', ncol=2, fontsize=10, bbox_to_anchor=(0.5, 1.05))
    plt.title('Backdoor Re-activation Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Reactivation] Saved to {save_path}")
    return results


# ============================================================
# Hyperparameter Sensitivity Plots
# ============================================================
def plot_hyperparam_sensitivity(results_dict: Dict[str, Dict],
                                save_path: str = 'fig_sensitivity.pdf'):
    """Plot sensitivity curves for multiple hyperparameters.

    Args:
        results_dict: {
            'param_name': {
                'values': [v1, v2, ...],
                'clean_acc': [a1, a2, ...],
                'asr': [r1, r2, ...]
            }
        }
    """
    n_params = len(results_dict)
    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4))
    if n_params == 1:
        axes = [axes]

    for idx, (param_name, data) in enumerate(results_dict.items()):
        ax = axes[idx]
        values = data['values']

        ax.plot(values, data['asr'], 'r-o', label='ASR', linewidth=2, markersize=5)
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('ASR (%)', color='r', fontsize=12)
        ax.tick_params(axis='y', labelcolor='r')

        ax2 = ax.twinx()
        ax2.plot(values, data['clean_acc'], 'b-s', label='Clean Acc', linewidth=2, markersize=5)
        ax2.set_ylabel('Clean Acc (%)', color='b', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='b')

        ax.set_title(param_name, fontsize=13)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Sensitivity] Saved to {save_path}")
