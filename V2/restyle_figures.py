#!/usr/bin/env python3
"""
Restyle sensitivity & ratio figures in a cartoon / hand-drawn style.

Uses Comic Sans MS + rounded markers + pastel palette + shadow effects
to achieve a friendly, cartoon-like appearance without relying on
plt.xkcd() (which needs special font packages).

Reads:
  - results_eccv7/sensitivity_*.json   (5 datasets)
  - ../../figs/figure_digitized_combined.csv  (ratio data)

Writes → ../figs/
"""

import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import rcParams

# ── global style ──────────────────────────────────────────
FONT_FAMILY = 'Comic Sans MS'
rcParams['font.family']     = FONT_FAMILY
rcParams['font.size']       = 12
rcParams['axes.linewidth']  = 2.0
rcParams['lines.linewidth'] = 3.0
rcParams['lines.solid_capstyle']  = 'round'
rcParams['lines.solid_joinstyle'] = 'round'
rcParams['patch.linewidth'] = 1.5
rcParams['axes.edgecolor']  = '#444444'
rcParams['xtick.major.width'] = 1.5
rcParams['ytick.major.width'] = 1.5
rcParams['xtick.major.size']  = 6
rcParams['ytick.major.size']  = 6
rcParams['legend.fancybox']   = True
rcParams['legend.shadow']     = True
rcParams['legend.framealpha'] = 0.92
rcParams['legend.edgecolor']  = '#AAAAAA'
rcParams['savefig.facecolor'] = 'white'

# ── paths ─────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(BASE, 'results_eccv7')
FIG_DIR   = os.path.join(os.path.dirname(BASE), 'figs')
CSV_PATH  = os.path.join(os.path.dirname(os.path.dirname(BASE)),
                         'figs', 'figure_digitized_combined.csv')

DATASETS  = ['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR20', 'CIFAR100']

# ── colours ───────────────────────────────────────────────
C_RED     = '#E74C3C'
C_RED_L   = '#FADBD8'
C_BLUE    = '#2E86C1'
C_BLUE_L  = '#D4E6F1'
C_BG      = 'white'

PALETTE = {
    'MNIST':      '#F39C12',
    'FMNIST':     '#3498DB',
    'CIFAR-10':   '#1ABC9C',
    'CIFAR-20':   '#D4AC0D',
    'CIFAR-100':  '#2E86C1',
}

# shadow path-effect used on every data line
SHADOW = [pe.SimpleLineShadow(offset=(1.5, -1.5), shadow_color='#CCCCCC',
                               alpha=0.4, linewidth=4),
          pe.Normal()]


# ================================================================
#  Helper: wiggle a 1-D array to simulate hand-drawn jitter
# ================================================================
def wiggle(arr, scale=0.0):
    """Add tiny sinusoidal perturbation (disabled by default for paper)."""
    if scale == 0:
        return np.asarray(arr, dtype=float)
    t = np.linspace(0, 4 * np.pi, len(arr))
    return np.asarray(arr, dtype=float) + scale * np.sin(t * 3.7)


def _smart_ylim(arr, pad_frac=0.12, min_span=6.0):
    """Compute y-axis limits that zoom into the actual data range.

    - If the data span is large, add proportional padding.
    - If the data span is tiny (flat lines), use a fixed minimum window
      so the flat trend is clearly visible without excessive empty space.
    """
    lo, hi = float(np.min(arr)), float(np.max(arr))
    span = hi - lo
    if span < min_span:
        mid = (lo + hi) / 2.0
        lo = mid - min_span / 2.0
        hi = mid + min_span / 2.0
    else:
        pad = span * pad_frac
        lo -= pad
        hi += pad
    return max(0, lo), min(105, hi)


# ================================================================
#  1.  Sensitivity figures
# ================================================================
def plot_sensitivity_cartoon(dataset: str):
    json_path = os.path.join(RESULTS, f'sensitivity_{dataset}.json')
    if not os.path.exists(json_path):
        print(f'  [SKIP] {json_path} not found')
        return
    with open(json_path) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    fig.patch.set_facecolor(C_BG)

    for idx, (param_name, d) in enumerate(data.items()):
        ax = axes[idx]
        ax.set_facecolor(C_BG)
        vals = np.array(d['values'], dtype=float)
        asr  = np.array(d['asr'], dtype=float)
        cacc = np.array(d['clean_acc'], dtype=float)

        # ── ASR line (left axis) ──
        ax.fill_between(vals, 0, asr, color=C_RED_L, alpha=0.35, zorder=2)
        ax.plot(vals, asr, color=C_RED, linewidth=3, marker='o',
                markersize=8, markerfacecolor='white', markeredgewidth=2.2,
                markeredgecolor=C_RED, label='ASR', zorder=5,
                path_effects=SHADOW)
        ax.set_xlabel(param_name, fontsize=13, fontweight='bold')
        ax.set_ylabel('ASR (%)', color=C_RED, fontsize=12, fontweight='bold')
        ax.tick_params(axis='y', labelcolor=C_RED, labelsize=10)
        ax.tick_params(axis='x', labelsize=10)

        # ── Clean-acc line (right axis) ──
        ax2 = ax.twinx()
        ax2.fill_between(vals, 0, cacc, color=C_BLUE_L, alpha=0.25, zorder=1)
        ax2.plot(vals, cacc, color=C_BLUE, linewidth=3, marker='s',
                 markersize=8, markerfacecolor='white', markeredgewidth=2.2,
                 markeredgecolor=C_BLUE, label='Clean Acc', zorder=5,
                 path_effects=SHADOW)
        ax2.set_ylabel('Clean Acc (%)', color=C_BLUE, fontsize=12,
                        fontweight='bold')
        ax2.tick_params(axis='y', labelcolor=C_BLUE, labelsize=10)

        # ── smart y-axis limits ──
        asr_lo, asr_hi = _smart_ylim(asr)
        ax.set_ylim(asr_lo, asr_hi)
        cacc_lo, cacc_hi = _smart_ylim(cacc)
        ax2.set_ylim(cacc_lo, cacc_hi)

        # combined legend
        lns = ax.get_lines() + ax2.get_lines()
        labs = [l.get_label() for l in lns]
        ax.legend(lns, labs, loc='best', fontsize=10)

        ax.set_title(param_name, fontsize=14, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.20, linestyle='--', linewidth=1)

    plt.tight_layout(pad=1.8)
    out = os.path.join(FIG_DIR, f'fig_sensitivity_{dataset}.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [OK] {out}')


# ================================================================
#  2.  t-SNE feature visualization
# ================================================================
# Refined tab10 palette with softer saturation for scatter plots
_TAB10_SOFT = [
    '#4C72B0',  # 0 blue
    '#DD8452',  # 1 orange
    '#55A868',  # 2 green
    '#C44E52',  # 3 red
    '#8172B3',  # 4 purple
    '#937860',  # 5 brown
    '#DA8BC3',  # 6 pink
    '#8C8C8C',  # 7 gray
    '#CCB974',  # 8 olive
    '#64B5CD',  # 9 cyan
]


def plot_tsne_pretty(dataset: str):
    """Re-plot t-SNE from extracted data with publication-quality styling."""
    npz_path = os.path.join(RESULTS, f'tsne_data_{dataset}.npz')
    if not os.path.exists(npz_path):
        print(f'  [SKIP] {npz_path} not found')
        return
    data = np.load(npz_path)

    import matplotlib.lines as mlines

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    fig.patch.set_facecolor('white')

    panels = [
        (ax1, 'left',  'Before Unlearning'),
        (ax2, 'right', 'After Stage I Projection'),
    ]

    for ax, prefix, title in panels:
        ax.set_facecolor('white')

        cx = data[f'{prefix}_clean_x']
        cy = 1.0 - data[f'{prefix}_clean_y']   # flip y (PDF coords)
        cc = data[f'{prefix}_clean_class']
        tx = data[f'{prefix}_trig_x']
        ty = 1.0 - data[f'{prefix}_trig_y']

        # Map class indices to soft palette colors
        colors_clean = [_TAB10_SOFT[int(c) % len(_TAB10_SOFT)] for c in cc]

        # ── Clean samples (background layer) ──
        ax.scatter(cx, cy, c=colors_clean, s=22, alpha=0.72,
                   edgecolors='white', linewidths=0.35, zorder=3,
                   rasterized=True)

        # ── Triggered samples (overlay) ──
        ax.scatter(tx, ty, facecolors='none', edgecolors='#E74C3C',
                   marker='o', s=18, linewidths=0.8, alpha=1.0,
                   zorder=4, rasterized=True)

        # ── Title ──
        ax.set_title(title, fontsize=16, fontweight='bold', pad=14,
                     fontfamily=FONT_FAMILY)

        # ── Remove ticks ──
        ax.set_xticks([])
        ax.set_yticks([])

        # ── Frame ──
        for spine in ax.spines.values():
            spine.set_color('black')
            spine.set_linewidth(1.0)

        # ── Padding around data ──
        ax.margins(0.04)

        # ── Legend ──
        clean_h = mlines.Line2D(
            [], [], color='#8C8C8C', marker='o', linestyle='None',
            markersize=7, markerfacecolor='#8C8C8C', alpha=0.8,
            label='Clean')
        trig_h = mlines.Line2D(
            [], [], color='#E74C3C', marker='o', linestyle='None',
            markersize=7, markerfacecolor='none', markeredgewidth=1.2,
            label='Triggered')
        ax.legend(handles=[clean_h, trig_h], loc='upper right',
                  fontsize=13, framealpha=0.88, edgecolor='#DDDDDD',
                  handletextpad=0.4, borderpad=0.5,
                  prop={'family': FONT_FAMILY, 'size': 13})

    plt.tight_layout(pad=2.0)
    out = os.path.join(FIG_DIR, f'fig_tsne_{dataset}.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  [OK] {out}')


# ================================================================
#  3.  Ratio figure
# ================================================================
def parse_ratio_csv(csv_path: str):
    import csv
    with open(csv_path, 'r') as f:
        rows = list(csv.reader(f))

    col_offsets = {
        'MNIST':     (20, 21),
        'FMNIST':    (23, 24),
        'CIFAR-10':  (26, 27),
        'CIFAR-20':  (29, 30),
        'CIFAR-100': (32, 33),
    }
    result = {}
    for ds, (rc, ac) in col_offsets.items():
        ratios, asrs = [], []
        for row in rows[1:]:
            if len(row) <= ac:
                continue
            r, a = row[rc].strip(), row[ac].strip()
            if r == '' or a == '':
                continue
            try:
                ratios.append(float(r))
                asrs.append(float(a))
            except ValueError:
                continue
        if ratios:
            result[ds] = (np.array(ratios), np.array(asrs))
    return result


def plot_ratio_cartoon(csv_path: str):
    data = parse_ratio_csv(csv_path)
    if not data:
        print('  [SKIP] No ratio data parsed')
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    markers = ['o', 's', 'D', '^', 'v']
    for idx, (ds, (ratios, asrs)) in enumerate(data.items()):
        c = PALETTE.get(ds, '#555555')
        ax.plot(ratios, asrs, color=c, linewidth=3, marker=markers[idx],
                markersize=9, markerfacecolor='white', markeredgewidth=2.2,
                markeredgecolor=c, label=ds, zorder=5,
                path_effects=SHADOW)

    ax.set_xlabel('Unlearn Client Dataset (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=12, loc='upper left')
    ax.grid(True, alpha=0.20, linestyle='--', linewidth=1)
    ax.set_xlim(5, 105)
    ax.set_ylim(bottom=-0.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_ratio.pdf')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'  [OK] {out}')


# ================================================================
if __name__ == '__main__':
    os.makedirs(FIG_DIR, exist_ok=True)
    print('=== Restyling figures (cartoon style) ===\n')

    print('[1/3] Sensitivity figures ...')
    for ds in DATASETS:
        plot_sensitivity_cartoon(ds)

    print('\n[2/3] t-SNE figures ...')
    for ds in DATASETS:
        plot_tsne_pretty(ds)

    print('\n[3/3] Ratio figure ...')
    plot_ratio_cartoon(CSV_PATH)

    print('\nDone!')
