"""generate_figures.py — Publication-quality figures for all datasets.

Produces:
  figures/
  ├── cifar100/
  │   ├── pareto.pdf            accuracy vs sparsity, all methods
  │   ├── energy_pareto.pdf     accuracy vs energy
  │   ├── bn_crossover.pdf      FP global with/without BN recalib
  │   ├── main_table.csv
  │   └── stats_table.csv
  ├── nmnist/
  │   ├── pareto.pdf
  │   ├── main_table.csv
  │   └── stats_table.csv
  ├── tiny_imagenet/            (skipped if no results found)
  │   ├── pareto.pdf
  │   └── main_table.csv
  └── combined/
      ├── multi_dataset_pareto.pdf   3-panel figure for paper (one panel per dataset)
      ├── improvement_under_pruning.pdf  N-MNIST FP improvement effect
      └── all_tables.csv             long-format table of all datasets

Usage:
    python3 scripts/generate_figures.py \
        --results-root results \
        --out figures

Dependencies: matplotlib, pandas, numpy, scipy (optional, for stats)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Map results directory names to human-readable dataset labels
DATASET_CONFIG = {
    "cifar100_wide_vggsnn": {
        "label": "CIFAR-100 (Wide VGG-SNN, 37.7M)",
        "short": "CIFAR-100",
        "chance": 0.05,      # 1/20 target classes
        "n_classes": 20,
    },
    "nmnist_scnn": {
        "label": "N-MNIST (SCNN)",
        "short": "N-MNIST",
        "chance": 1/3,
        "n_classes": 3,
    },
    "tiny_imagenet_resnet19snn": {
        "label": "Tiny-ImageNet (ResNet-19 SNN)",
        "short": "Tiny-ImageNet",
        "chance": 0.025,     # 1/40 target classes
        "n_classes": 40,
    },
    "cifar10_dvs_scnn": {
        "label": "CIFAR10-DVS (SCNN)",
        "short": "CIFAR10-DVS",
        "chance": 1/3,
        "n_classes": 3,
    },
}

# Method display properties — consistent across all plots
METHOD_STYLE = {
    "finepruning_global": dict(
        color="#1f77b4", ls="-", marker="o", lw=2.5, ms=7,
        label="FP-SNN Global", zorder=5),
    "finepruning_per_layer": dict(
        color="#17becf", ls="-", marker="s", lw=2.5, ms=7,
        label="FP-SNN Per-layer", zorder=4),
    "finepruning_global_bnrecalib": dict(
        color="#2ca02c", ls="--", marker="^", lw=2.0, ms=7,
        label="FP-SNN Global +BN", zorder=4),
    "finepruning_per_layer_bnrecalib": dict(
        color="#9467bd", ls="--", marker="v", lw=2.0, ms=7,
        label="FP-SNN Per-layer +BN", zorder=4),
    "random": dict(
        color="#7f7f7f", ls=":", marker="x", lw=1.5, ms=6,
        label="Random", zorder=2),
    "random_bnrecalib": dict(
        color="#bcbd22", ls=":", marker="x", lw=1.5, ms=6,
        label="Random +BN", zorder=2),
    "magnitude": dict(
        color="#8c564b", ls=":", marker="+", lw=1.5, ms=6,
        label="Magnitude", zorder=2),
    "magnitude_bnrecalib": dict(
        color="#e377c2", ls=":", marker="+", lw=1.5, ms=6,
        label="Magnitude +BN", zorder=2),
    "snip": dict(
        color="#ff7f0e", ls=":", marker="D", lw=1.5, ms=5,
        label="SNIP", zorder=2),
    "snip_bnrecalib": dict(
        color="#d62728", ls=":", marker="D", lw=1.5, ms=5,
        label="SNIP +BN", zorder=2),
    "grasp": dict(
        color="#aec7e8", ls=":", marker="*", lw=1.5, ms=6,
        label="GraSP", zorder=2),
    "grasp_bnrecalib": dict(
        color="#ffbb78", ls=":", marker="*", lw=1.5, ms=6,
        label="GraSP +BN", zorder=2),
}

def _style(method: str) -> dict:
    return METHOD_STYLE.get(method, dict(
        color="#aaaaaa", ls="-", marker=".", lw=1.5, ms=5,
        label=method, zorder=1))

# Order for legend (FP methods first, then baselines)
METHOD_ORDER = [
    "finepruning_global",
    "finepruning_global_bnrecalib",
    "finepruning_per_layer",
    "finepruning_per_layer_bnrecalib",
    "random_bnrecalib",
    "random",
    "magnitude_bnrecalib",
    "magnitude",
    "snip_bnrecalib",
    "snip",
    "grasp_bnrecalib",
    "grasp",
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Data loading and aggregation
# ---------------------------------------------------------------------------

def load_dataset(results_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results_dir.glob("*_seed*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            print(f"    Warning: could not parse {f.name}: {e}")
            continue
        method = d.get("method", f.stem.rsplit("_seed", 1)[0])
        seed = d.get("seed", 0)
        for sp_key, vals in d.get("by_sparsity", {}).items():
            rows.append({
                "method": method,
                "seed": int(seed),
                "sparsity": float(vals.get("sparsity_target", sp_key)),
                "top1": float(vals.get("top1", 0)),
                "top5": float(vals.get("top5", 0)),
                "ece": float(vals.get("ece", 0)),
                "energy_nJ": float(vals.get("energy_nJ_per_sample") or 0),
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "sparsity"])
    t = g.agg(
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        top5_mean=("top5", "mean"),
        energy_mean=("energy_nJ", "mean"),
        n_seeds=("top1", "count"),
    ).reset_index()
    t["top1_std"] = t["top1_std"].fillna(0)
    return t.sort_values(["method", "sparsity"])


def make_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    if not SCIPY_OK:
        return pd.DataFrame()
    src_by_seed = df[df["sparsity"] == 0.0].groupby("seed")["top1"].mean()
    rows = []
    for method in df["method"].unique():
        mdf = df[df["method"] == method]
        src = mdf[mdf["sparsity"] == 0.0][["seed", "top1"]].rename(
            columns={"top1": "src"})
        if src.empty:
            src = src_by_seed.reset_index().rename(columns={"top1": "src"})
        for sp in sorted(mdf["sparsity"].unique()):
            if sp == 0.0:
                continue
            pruned = mdf[mdf["sparsity"] == sp][["seed", "top1"]]
            m = pruned.merge(src, on="seed", how="inner")
            if len(m) < 2:
                continue
            diffs = m["top1"].values - m["src"].values
            if np.allclose(diffs, 0):
                p_gt = p_2s = 1.0
            else:
                try:
                    p_gt = scipy_stats.wilcoxon(
                        m["top1"].values, m["src"].values,
                        alternative="greater").pvalue
                    p_2s = scipy_stats.wilcoxon(
                        m["top1"].values, m["src"].values,
                        alternative="two-sided").pvalue
                except Exception:
                    p_gt = p_2s = 1.0
            rows.append({
                "method": method, "sparsity": sp,
                "n_seeds": len(m),
                "top1_mean": m["top1"].mean(),
                "src_mean": m["src"].mean(),
                "delta_pp": (m["top1"].mean() - m["src"].mean()) * 100,
                "p_greater": p_gt,
                "p_two_sided": p_2s,
            })
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    n = len(t)
    t["p_greater_bonf"] = (t["p_greater"] * n).clip(upper=1.0)
    t["p_two_sided_bonf"] = (t["p_two_sided"] * n).clip(upper=1.0)
    return t.sort_values(["method", "sparsity"])


# ---------------------------------------------------------------------------
# Per-dataset figures
# ---------------------------------------------------------------------------

def _sorted_methods(methods):
    """Return methods in canonical display order."""
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    return sorted(methods, key=lambda m: order.get(m, 99))


def plot_pareto(tbl: pd.DataFrame, out_path: Path, title: str,
                chance_level: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))

    src = tbl[tbl["sparsity"] == 0.0]["top1_mean"].mean()
    if not np.isnan(src):
        ax.axhline(src * 100, color="black", ls="--", lw=1.3, alpha=0.6,
                   label=f"Source ({src*100:.1f}%)", zorder=6)
    if chance_level is not None:
        ax.axhline(chance_level * 100, color="#cccccc", ls=":", lw=1.0,
                   alpha=0.8, label=f"Chance ({chance_level*100:.0f}%)", zorder=1)

    pruning_methods = tbl[tbl["sparsity"] > 0]["method"].unique()
    for method in _sorted_methods(pruning_methods):
        sub = tbl[(tbl["method"] == method) & (tbl["sparsity"] > 0)].sort_values("sparsity")
        if sub.empty:
            continue
        s = _style(method)
        ax.errorbar(
            sub["sparsity"] * 100,
            sub["top1_mean"] * 100,
            yerr=sub["top1_std"] * 100,
            color=s["color"], ls=s["ls"], marker=s["marker"],
            lw=s["lw"], ms=s["ms"], capsize=3, capthick=1.2,
            label=s["label"], zorder=s.get("zorder", 2),
        )

    ax.set_xlabel("Sparsity $\\sigma$ (%)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.set_xlim(5, 95)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0] - 2))
    ax.legend(loc="upper right", ncol=2, framealpha=0.92, edgecolor="#cccccc")
    ax.grid(True, alpha=0.25, lw=0.7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


def plot_energy_pareto(tbl: pd.DataFrame, out_path: Path, title: str) -> None:
    tbl = tbl[(tbl["energy_mean"] > 0) & (tbl["sparsity"] > 0)]
    if tbl.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in _sorted_methods(tbl["method"].unique()):
        sub = tbl[tbl["method"] == method].sort_values("energy_mean")
        if sub.empty:
            continue
        s = _style(method)
        ax.errorbar(
            sub["energy_mean"],
            sub["top1_mean"] * 100,
            yerr=sub["top1_std"] * 100,
            color=s["color"], ls=s["ls"], marker=s["marker"],
            lw=s["lw"], ms=s["ms"], capsize=3,
            label=s["label"], zorder=s.get("zorder", 2),
        )
    ax.set_xlabel("Energy per Inference (nJ)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2, framealpha=0.92, edgecolor="#cccccc")
    ax.grid(True, alpha=0.25, lw=0.7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


def plot_bn_crossover(df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Compare FP global with vs without BN recalib to show the crossover."""
    tbl = summarize(df)
    no_bn = tbl[(tbl["method"] == "finepruning_global") & (tbl["sparsity"] > 0)]
    with_bn = tbl[(tbl["method"] == "finepruning_global_bnrecalib") & (tbl["sparsity"] > 0)]
    if no_bn.empty or with_bn.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    for ax, sub, label, color in [
        (ax1, no_bn, "Without BN recalib", "#1f77b4"),
        (ax1, with_bn, "With BN recalib", "#2ca02c"),
    ]:
        ax.errorbar(sub["sparsity"] * 100, sub["top1_mean"] * 100,
                    yerr=sub["top1_std"] * 100,
                    color=color, ls="-", marker="o", lw=2, ms=6,
                    capsize=3, label=label)

    src_acc = tbl[tbl["sparsity"] == 0.0]["top1_mean"].mean() * 100
    ax1.axhline(src_acc, color="black", ls="--", lw=1.2, alpha=0.6,
                label=f"Source ({src_acc:.1f}%)")
    ax1.set_xlabel("Sparsity $\\sigma$ (%)")
    ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_title("Accuracy vs Sparsity")
    ax1.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax1.legend(framealpha=0.9)
    ax1.grid(True, alpha=0.25)

    # Delta plot: BN recalib - no recalib
    merged = no_bn.merge(with_bn, on="sparsity", suffixes=("_no", "_bn"))
    delta = (merged["top1_mean_bn"] - merged["top1_mean_no"]) * 100
    colors = ["#2ca02c" if d > 0 else "#d62728" for d in delta]
    ax2.bar(merged["sparsity"] * 100, delta, color=colors, width=6, alpha=0.8)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Sparsity $\\sigma$ (%)")
    ax2.set_ylabel("$\\Delta$ Accuracy (pp)\n[+BN $-$ no BN]")
    ax2.set_title("BN Recalibration Effect")
    ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax2.grid(True, alpha=0.25, axis="y")

    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


def plot_improvement_under_pruning(tbl: pd.DataFrame, out_path: Path,
                                   title: str, source_acc: float) -> None:
    """Highlight the accuracy-improving regime for FP global (N-MNIST phenomenon)."""
    fp = tbl[(tbl["method"] == "finepruning_global") & (tbl["sparsity"] > 0)].sort_values("sparsity")
    rnd = tbl[(tbl["method"] == "random_bnrecalib") & (tbl["sparsity"] > 0)].sort_values("sparsity")
    if fp.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Shade the improvement region
    above = fp[fp["top1_mean"] > source_acc]
    if not above.empty:
        x_shade = above["sparsity"].values * 100
        y_upper = above["top1_mean"].values * 100
        ax.fill_between(x_shade, source_acc * 100, y_upper,
                        alpha=0.15, color="#1f77b4",
                        label="Improvement over source")

    ax.axhline(source_acc * 100, color="black", ls="--", lw=1.3, alpha=0.6,
               label=f"Source ({source_acc*100:.1f}%)", zorder=5)

    ax.errorbar(fp["sparsity"] * 100, fp["top1_mean"] * 100,
                yerr=fp["top1_std"] * 100,
                color="#1f77b4", ls="-", marker="o", lw=2.5, ms=7,
                capsize=3, label="FP-SNN Global", zorder=5)

    if not rnd.empty:
        ax.errorbar(rnd["sparsity"] * 100, rnd["top1_mean"] * 100,
                    yerr=rnd["top1_std"] * 100,
                    color="#bcbd22", ls=":", marker="x", lw=1.5, ms=6,
                    capsize=3, label="Random +BN", zorder=2)

    ax.set_xlabel("Sparsity $\\sigma$ (%)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.set_xlim(5, 95)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", framealpha=0.92)
    ax.grid(True, alpha=0.25, lw=0.7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Multi-dataset combined figure
# ---------------------------------------------------------------------------

def plot_multi_dataset(dataset_tables: dict, out_path: Path) -> None:
    """3-panel (or N-panel) figure showing FP-SNN vs best baseline per dataset.
    This is the main combined figure for the paper.
    """
    n = len(dataset_tables)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (ds_key, (tbl, cfg)) in zip(axes, dataset_tables.items()):
        src = tbl[tbl["sparsity"] == 0.0]["top1_mean"].mean()

        if not np.isnan(src):
            ax.axhline(src * 100, color="black", ls="--", lw=1.3, alpha=0.6,
                       label=f"Source ({src*100:.1f}%)", zorder=6)

        # FP methods — solid lines, prominent
        for method in ["finepruning_global", "finepruning_per_layer_bnrecalib"]:
            sub = tbl[(tbl["method"] == method) & (tbl["sparsity"] > 0)].sort_values("sparsity")
            if sub.empty:
                continue
            s = _style(method)
            ax.errorbar(sub["sparsity"] * 100, sub["top1_mean"] * 100,
                        yerr=sub["top1_std"] * 100,
                        color=s["color"], ls=s["ls"], marker=s["marker"],
                        lw=s["lw"], ms=s["ms"], capsize=3,
                        label=s["label"], zorder=s.get("zorder", 2))

        # Best single baseline: random+BN (consistently the strongest)
        for method in ["random_bnrecalib"]:
            sub = tbl[(tbl["method"] == method) & (tbl["sparsity"] > 0)].sort_values("sparsity")
            if sub.empty:
                continue
            s = _style(method)
            ax.errorbar(sub["sparsity"] * 100, sub["top1_mean"] * 100,
                        yerr=sub["top1_std"] * 100,
                        color=s["color"], ls=s["ls"], marker=s["marker"],
                        lw=s["lw"], ms=s["ms"], capsize=3,
                        label=s["label"], zorder=s.get("zorder", 2))

        ax.set_xlabel("Sparsity $\\sigma$ (%)")
        ax.set_ylabel("Top-1 Accuracy (%)" if ax == axes[0] else "")
        ax.set_title(cfg["short"])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
        ax.set_xlim(5, 95)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
        ax.grid(True, alpha=0.25, lw=0.7)

    fig.suptitle("FP-SNN vs.~Best Baseline Across Datasets", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


def plot_baseline_comparison(dataset_tables: dict, out_path: Path,
                             target_sparsity: float = 0.5) -> None:
    """Bar chart comparing all methods at a fixed sparsity level across datasets.
    Useful for a compact summary figure.
    """
    methods_to_show = [
        "finepruning_global",
        "finepruning_per_layer_bnrecalib",
        "random_bnrecalib",
        "magnitude_bnrecalib",
        "snip_bnrecalib",
        "grasp_bnrecalib",
    ]
    dataset_labels = [cfg["short"] for _, (_, cfg) in dataset_tables.items()]
    n_ds = len(dataset_labels)
    n_m = len(methods_to_show)

    # Collect values
    values = np.full((n_m, n_ds), np.nan)
    errors = np.full((n_m, n_ds), 0.0)
    for j, (ds_key, (tbl, cfg)) in enumerate(dataset_tables.items()):
        for i, method in enumerate(methods_to_show):
            row = tbl[(tbl["method"] == method) &
                      np.isclose(tbl["sparsity"], target_sparsity)]
            if not row.empty:
                values[i, j] = row["top1_mean"].values[0] * 100
                errors[i, j] = row["top1_std"].values[0] * 100

    x = np.arange(n_ds)
    bar_w = 0.12
    offsets = np.linspace(-(n_m - 1) / 2 * bar_w, (n_m - 1) / 2 * bar_w, n_m)

    fig, ax = plt.subplots(figsize=(max(7, 3 * n_ds), 4.8))
    for i, method in enumerate(methods_to_show):
        s = _style(method)
        mask = ~np.isnan(values[i])
        ax.bar(x[mask] + offsets[i], values[i, mask],
               width=bar_w * 0.9, color=s["color"], alpha=0.85,
               label=s["label"], yerr=errors[i, mask], capsize=3,
               error_kw=dict(lw=1.2))

    ax.set_xticks(x)
    ax.set_xticklabels(dataset_labels)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(f"Method Comparison at $\\sigma = {target_sparsity:.1f}$ Sparsity")
    ax.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.25, axis="y", lw=0.7)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Generate all publication figures for FP-SNN paper.")
    ap.add_argument("--results-root", default="results",
                    help="Root directory containing per-dataset result subdirectories")
    ap.add_argument("--out", default="figures",
                    help="Output directory for all figures and tables")
    ap.add_argument("--sparsity-bar", type=float, default=0.5,
                    help="Fixed sparsity level for the cross-dataset bar chart (default 0.5)")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # Discover datasets — any subdirectory of results_root with *_seed*.json files
    all_dataset_data = {}
    for ds_dir in sorted(results_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        json_files = list(ds_dir.glob("*_seed*.json"))
        if not json_files:
            continue
        ds_key = ds_dir.name
        cfg = DATASET_CONFIG.get(ds_key, {
            "label": ds_key,
            "short": ds_key,
            "chance": None,
            "n_classes": None,
        })
        print(f"\nLoading {ds_key} ({len(json_files)} files) ...")
        df = load_dataset(ds_dir)
        if df.empty:
            print(f"  No data found, skipping.")
            continue
        print(f"  {len(df)} rows, {df['seed'].nunique()} seeds, "
              f"{df['method'].nunique()} methods")
        all_dataset_data[ds_key] = (df, cfg)

    if not all_dataset_data:
        print("No datasets found. Check --results-root.")
        return

    # -----------------------------------------------------------------------
    # Per-dataset figures and tables
    # -----------------------------------------------------------------------
    combined_tables = []
    for ds_key, (df, cfg) in all_dataset_data.items():
        print(f"\n  Processing {cfg['short']} ...")
        ds_out = out_root / ds_key
        ds_out.mkdir(parents=True, exist_ok=True)
        tbl = summarize(df)

        # Source accuracy
        src_rows = tbl[tbl["sparsity"] == 0.0]
        src_acc = src_rows["top1_mean"].mean() if not src_rows.empty else np.nan

        # Save tables
        tbl.to_csv(ds_out / "main_table.csv", index=False)
        stats = make_stats_table(df)
        if not stats.empty:
            stats.to_csv(ds_out / "stats_table.csv", index=False)

        # Pareto figure
        plot_pareto(
            tbl,
            ds_out / "pareto.pdf",
            title=cfg["label"],
            chance_level=cfg.get("chance"),
        )

        # Energy Pareto
        plot_energy_pareto(
            tbl,
            ds_out / "energy_pareto.pdf",
            title=f"{cfg['short']}: Accuracy–Energy Pareto",
        )

        # BN recalibration crossover (if both variants present)
        has_bn = "finepruning_global_bnrecalib" in df["method"].values
        has_no_bn = "finepruning_global" in df["method"].values
        if has_bn and has_no_bn:
            plot_bn_crossover(
                df,
                ds_out / "bn_crossover.pdf",
                title=f"{cfg['short']}: BN Recalibration Effect",
            )

        # Improvement-under-pruning figure (meaningful when FP exceeds source)
        if not np.isnan(src_acc):
            fp_rows = tbl[(tbl["method"] == "finepruning_global") &
                          (tbl["sparsity"] > 0)]
            if not fp_rows.empty and (fp_rows["top1_mean"] > src_acc).any():
                plot_improvement_under_pruning(
                    tbl,
                    ds_out / "improvement_under_pruning.pdf",
                    title=f"{cfg['short']}: Improvement Under Pruning",
                    source_acc=src_acc,
                )

        # Accumulate for combined table
        tbl_copy = tbl.copy()
        tbl_copy.insert(0, "dataset", cfg["short"])
        combined_tables.append(tbl_copy)

        # Print summary
        fp_global = tbl[(tbl["method"] == "finepruning_global") &
                        (tbl["sparsity"] > 0)]
        best_fp = fp_global.loc[fp_global["top1_mean"].idxmax()] \
            if not fp_global.empty else None
        if best_fp is not None:
            print(f"  Source acc: {src_acc*100:.2f}%")
            print(f"  Best FP global: σ={best_fp['sparsity']:.1f}, "
                  f"top1={best_fp['top1_mean']*100:.2f}±"
                  f"{best_fp['top1_std']*100:.2f}% "
                  f"(n={int(best_fp['n_seeds'])} seeds)")

    # -----------------------------------------------------------------------
    # Combined figures (multi-dataset)
    # -----------------------------------------------------------------------
    combined_out = out_root / "combined"
    combined_out.mkdir(parents=True, exist_ok=True)

    # Save combined long-format table
    if combined_tables:
        pd.concat(combined_tables, ignore_index=True).to_csv(
            combined_out / "all_tables.csv", index=False)
        print(f"\n  Saved combined/all_tables.csv")

    # Multi-dataset Pareto (3-panel figure for paper)
    if len(all_dataset_data) >= 2:
        # Use summarized tables
        summarized = {k: (summarize(df), cfg)
                      for k, (df, cfg) in all_dataset_data.items()}
        plot_multi_dataset(
            summarized,
            combined_out / "multi_dataset_pareto.pdf",
        )
        print(f"  Saved combined/multi_dataset_pareto.pdf")

    # Cross-dataset bar chart at fixed sparsity
    if len(all_dataset_data) >= 2:
        plot_baseline_comparison(
            {k: (summarize(df), cfg) for k, (df, cfg) in all_dataset_data.items()},
            combined_out / f"bar_sigma{int(args.sparsity_bar*100)}.pdf",
            target_sparsity=args.sparsity_bar,
        )

    # N-MNIST improvement figure standalone (key paper result)
    nmnist_key = next((k for k in all_dataset_data
                       if "nmnist" in k.lower()), None)
    if nmnist_key:
        df_nm, cfg_nm = all_dataset_data[nmnist_key]
        tbl_nm = summarize(df_nm)
        src_nm = tbl_nm[tbl_nm["sparsity"] == 0.0]["top1_mean"].mean()
        if not np.isnan(src_nm):
            plot_improvement_under_pruning(
                tbl_nm,
                combined_out / "nmnist_improvement.pdf",
                title="N-MNIST: Improvement Under Pruning (FP-SNN vs Random)",
                source_acc=src_nm,
            )

    print(f"\nAll figures written to {out_root}/")
    print("\nDirectory layout:")
    for p in sorted(out_root.rglob("*.pdf")):
        print(f"  {p.relative_to(out_root)}")


if __name__ == "__main__":
    main()
