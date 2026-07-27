"""Post-sweep analysis: aggregate cell results, produce decisive figures.

Inputs (read from disk):
  results/{trigger_tag}__{seed}/sweep.csv
  results/{trigger_tag}__{seed}/features.npz  (optional — for spectrum plots)

Outputs:
  results/_figures/T2-main_kappa{0.5,1.0,2.0}.png  ← decisive plot
  results/_figures/T2-aux_spectra.png              ← per-trigger SV spectrum
  results/_figures/T2-pareto_{trigger}.png         ← per-trigger Pareto frontier
  results/summary.csv                              ← all aggregated rows
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Inlined from src.eval to avoid pulling torch in (analyze.py is pure CPU
# post-processing; T2's editor/eval modules do `import torch` at module top).

def _j_kappa(asr: float, dacc: float, kappa: float) -> float:
    return asr + kappa * max(dacc, 0.0)


def _pareto_frontier(points: np.ndarray) -> np.ndarray:
    keep = np.ones(len(points), dtype=bool)
    for i, (a, d) in enumerate(points):
        dom = (points[:, 0] <= a) & (points[:, 1] <= d) & \
              ((points[:, 0] < a) | (points[:, 1] < d))
        if dom.any():
            keep[i] = False
    return points[keep]


# ---------- I/O ----------

def load_sweep_csv(path: Path) -> dict[str, np.ndarray]:
    """Return dict with keys 'k', 'alpha', 'asr', 'acc', 'dacc' as numpy arrays."""
    cols: dict[str, list] = {"k": [], "alpha": [], "asr": [], "acc": [], "dacc": []}
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.array(v) for k, v in cols.items()}


def discover_cells(results_root: Path) -> list[tuple[str, int, Path]]:
    """Return list of (trigger_tag, seed, run_dir) for all completed cells."""
    cells = []
    for d in sorted(results_root.iterdir()):
        if not d.is_dir() or "__" not in d.name:
            continue
        tag, seed_str = d.name.rsplit("__", 1)
        try:
            seed = int(seed_str)
        except ValueError:
            continue
        if (d / "sweep.csv").exists():
            cells.append((tag, seed, d))
    return cells


# ---------- aggregation ----------

def aggregate_cell(sweep: dict[str, np.ndarray], kappa: float) -> dict:
    """For one cell: compute J_kappa-optimal (k, alpha) and the Pareto corner."""
    # Skip the baseline row (k=0, alpha=0).
    mask = sweep["k"] > 0
    asr = sweep["asr"][mask]
    dacc = sweep["dacc"][mask]
    k = sweep["k"][mask]
    a = sweep["alpha"][mask]
    j = np.array([_j_kappa(s, d, kappa) for s, d in zip(asr, dacc)])
    idx = int(np.argmin(j))
    return {
        "j_min": float(j[idx]),
        "k_opt": int(k[idx]),
        "alpha_opt": float(a[idx]),
        "asr_at_opt": float(asr[idx]),
        "dacc_at_opt": float(dacc[idx]),
        "n_dominated": int(len(_pareto_frontier(np.stack([asr, dacc], 1)))),
    }


def compute_eps_k_star(sigma: np.ndarray) -> tuple[int, float]:
    """Return (k*, eps_{k*}) for one cell. Pure numpy (no torch dependency)."""
    s = np.asarray(sigma, dtype=np.float64)
    # knee detection: argmax of relative drop (sigma_k - sigma_{k+1}) / sigma_k
    upto = max(1, len(s) // 2)
    ratios = np.zeros(upto - 1)
    for k in range(1, upto):
        denom = s[k - 1]
        if denom > 1e-12:
            ratios[k - 1] = (s[k - 1] - s[k]) / denom
    k_star = int(np.argmax(ratios)) + 1
    # spectral diffuseness: eps_k = 1 - sum_{i<=k} sigma_i^2 / sum_{i<=d} sigma_i^2
    s2 = s ** 2
    total = s2.sum()
    head = s2[:k_star].sum()
    eps = 1.0 - head / total if total > 0 else 0.0
    return k_star, float(eps)


# ---------- plotting ----------

def plot_T2_main(rows: list[dict], out_path: Path) -> None:
    """Decisive figure: scatter of (eps_k*, j_min). One panel per kappa,
    color by pixel/feature injection group."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    kappas = sorted({r["kappa"] for r in rows})
    for ax, kappa in zip(axes, kappas):
        for inj_group, marker in (("pixel", "o"), ("feature", "s")):
            xs, ys, labels = [], [], []
            for r in rows:
                if r["kappa"] != kappa or r["inj_group"] != inj_group:
                    continue
                xs.append(r["eps_k_star"])
                ys.append(r["j_min"])
                labels.append(r["trigger_tag"])
            ax.scatter(xs, ys, marker=marker, label=f"{inj_group}-injected", alpha=0.7)
        ax.set_xlabel(r"spectral diffuseness $\varepsilon_{k^*}$")
        ax.set_ylabel(r"$\min_{k, \alpha} (\mathrm{ASR} + \kappa \cdot \Delta\mathrm{Acc})$")
        ax.set_title(f"κ = {kappa}")
        ax.set_xlim(-0.02, 1.02)
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("T2 phase transition — pivot decision figure")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_T2_aux_spectra(spectra: dict[str, np.ndarray], out_path: Path) -> None:
    """Singular value spectra of D = H_t - H_c for each trigger (averaged over seeds)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for tag, s in spectra.items():
        s_norm = s / s[0]                       # normalize so leading SV = 1
        ax.plot(np.arange(1, len(s) + 1), s_norm, label=tag, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("singular value index")
    ax.set_ylabel("relative magnitude")
    ax.set_title("Singular value spectra of $D = H_t - H_c$")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------- main ----------

def _inj_group(tag: str) -> str:
    return "feature" if tag.startswith("synth_feat") else "pixel"


def _plot_per_trigger_pareto(cells: list[tuple[str, int, Path]], out_dir: Path) -> None:
    """One Pareto plot per trigger (averaging over seeds is not meaningful for
    individual (k, alpha) points; we overlay all seeds and draw the joint frontier)."""
    by_tag: dict[str, list[tuple[int, dict]]] = {}
    for tag, seed, d in cells:
        by_tag.setdefault(tag, []).append((seed, load_sweep_csv(d / "sweep.csv")))

    for tag, runs in by_tag.items():
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        all_pts = []
        for seed, sweep in runs:
            mask = sweep["k"] > 0
            xs, ys = sweep["asr"][mask], sweep["dacc"][mask]
            ax.scatter(xs, ys, s=10, alpha=0.4, label=f"seed={seed}")
            all_pts.append(np.stack([xs, ys], axis=1))
        joint = np.concatenate(all_pts, axis=0)
        front = _pareto_frontier(joint)
        order = np.lexsort((front[:, 1], front[:, 0]))
        front_sorted = front[order]
        ax.plot(front_sorted[:, 0], front_sorted[:, 1], color="black",
                linewidth=1.5, label="Pareto front")
        ax.set_xlabel("ASR")
        ax.set_ylabel(r"$\Delta$Acc")
        ax.set_title(f"{tag} — ASR / ΔAcc trade-off")
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"T2-pareto_{tag}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default="results")
    p.add_argument("--out", default="results/_figures")
    args = p.parse_args()

    results_root = Path(args.results_root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    cells = discover_cells(results_root)
    print(f"discovered {len(cells)} completed cells")
    if not cells:
        print("nothing to plot; run T2 train.py sweep first.")
        return 1

    # ---- per cell, per kappa: aggregate to one row
    rows: list[dict] = []
    spectra: dict[str, list[np.ndarray]] = {}
    for tag, seed, d in cells:
        sweep_path = d / "sweep.csv"
        feats_path = d / "features.npz"
        if not (sweep_path.exists() and feats_path.exists()):
            print(f"  skip {tag}__{seed}: missing artifacts")
            continue
        sweep = load_sweep_csv(sweep_path)
        feats = np.load(feats_path)
        sigma = feats["sigma"]
        k_star, eps = compute_eps_k_star(sigma)
        spectra.setdefault(tag, []).append(sigma)

        for kappa in (0.5, 1.0, 2.0):
            agg = aggregate_cell(sweep, kappa)
            rows.append({
                "trigger_tag": tag,
                "seed": seed,
                "kappa": kappa,
                "inj_group": _inj_group(tag),
                "k_star": k_star,
                "eps_k_star": eps,
                "j_min": agg["j_min"],
                "k_opt": agg["k_opt"],
                "alpha_opt": agg["alpha_opt"],
                "asr_at_opt": agg["asr_at_opt"],
                "dacc_at_opt": agg["dacc_at_opt"],
            })

    # ---- summary csv
    summary_path = results_root / "summary.csv"
    fieldnames = ["trigger_tag", "seed", "kappa", "inj_group",
                  "k_star", "eps_k_star",
                  "j_min", "k_opt", "alpha_opt",
                  "asr_at_opt", "dacc_at_opt"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {summary_path}")

    # ---- Figure T2-main (3 κ subplots)
    plot_T2_main(rows, out_root / "T2-main.png")
    print(f"wrote {out_root / 'T2-main.png'}")

    # ---- Figure T2-aux (singular value spectra averaged across seeds)
    spectra_avg = {tag: np.mean(np.stack(v, axis=0), axis=0)
                   for tag, v in spectra.items()}
    plot_T2_aux_spectra(spectra_avg, out_root / "T2-aux_spectra.png")
    print(f"wrote {out_root / 'T2-aux_spectra.png'}")

    # ---- Per-trigger Pareto frontiers
    _plot_per_trigger_pareto(cells, out_root)
    print(f"wrote per-trigger Pareto figures into {out_root}/")

    # ---- Go/No-Go summary
    print("\n=== Decision support summary ===")
    for kappa in (0.5, 1.0, 2.0):
        sub = [r for r in rows if r["kappa"] == kappa]
        if not sub:
            continue
        eps_arr = np.array([r["eps_k_star"] for r in sub])
        j_arr = np.array([r["j_min"] for r in sub])
        if len(eps_arr) >= 4 and eps_arr.std() > 0:
            corr = float(np.corrcoef(eps_arr, j_arr)[0, 1])
        else:
            corr = float("nan")
        print(f"  κ={kappa}: pearson(eps_k*, J_min) = {corr:+.3f}   "
              f"low-ε J̄={j_arr[eps_arr < eps_arr.mean()].mean():.3f}   "
              f"high-ε J̄={j_arr[eps_arr >= eps_arr.mean()].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
