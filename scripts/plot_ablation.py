"""plot_ablation.py — Criterion ablation figures and layer retention visualization.

Combines three result sources from the results directory:
  - magnitude_bnrecalib_seed*.json   →  Magnitude-only  (|w|)
  - spike_count_only_seed*.json      →  Spike-count-only (Σs)
  - finepruning_global_seed*.json    →  Activation-energy (|w|·Σs)

Produces:
  figures/ablation/
    ablation_pareto.pdf      — 3-curve Pareto comparison
    ablation_table.csv       — mean ± std table
    layer_retention.pdf      — per-layer retention fraction at σ=0.3 and σ=0.6

Usage:
    python3 scripts/plot_ablation.py \
        --results-dir results/cifar100_wide_vggsnn \
        --out figures/ablation \
        --dataset-name "CIFAR-100"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

ABLATION_METHODS = {
    "magnitude_bnrecalib": {
        "label": "Magnitude-only  $|w_{ij}|$",
        "color": "#d62728", "ls": ":", "marker": "+", "lw": 1.8, "ms": 8,
        "pattern": "magnitude_bnrecalib_seed*.json",
    },
    "spike_count_only": {
        "label": "Spike-count-only  $\\sum_t s_i$",
        "color": "#ff7f0e", "ls": "--", "marker": "s", "lw": 2.0, "ms": 7,
        "pattern": "spike_count_only_seed*.json",
    },
    "finepruning_global": {
        "label": "Activation-energy  $|w_{ij}|\\cdot\\sum_t s_i$  (FP-SNN)",
        "color": "#1f77b4", "ls": "-", "marker": "o", "lw": 2.5, "ms": 7,
        "pattern": "finepruning_global_seed*.json",
    },
}


def load_method(results_dir: Path, pattern: str) -> pd.DataFrame:
    rows = []
    for f in sorted(results_dir.glob(pattern)):
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            print(f"  Warning: {f.name}: {e}")
            continue
        seed = d.get("seed", 0)
        for sp_key, vals in d.get("by_sparsity", {}).items():
            rows.append({
                "seed": seed,
                "sparsity": float(vals.get("sparsity_target", sp_key)),
                "top1": float(vals.get("top1", 0)),
                "top5": float(vals.get("top5", 0)),
                "layer_retention": vals.get("layer_retention", {}),
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    g = df.groupby("sparsity").agg(
        top1_mean=("top1", "mean"),
        top1_std=("top1", "std"),
        n_seeds=("top1", "count"),
    ).reset_index()
    g["top1_std"] = g["top1_std"].fillna(0)
    return g.sort_values("sparsity")


# ---------------------------------------------------------------------------
# Ablation Pareto figure
# ---------------------------------------------------------------------------

def plot_ablation_pareto(
    method_data: dict[str, pd.DataFrame],
    source_acc: float,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))

    ax.axhline(source_acc * 100, color="black", ls="--", lw=1.2, alpha=0.6,
               label=f"Source ({source_acc*100:.1f}%)", zorder=6)

    for key, cfg in ABLATION_METHODS.items():
        df = method_data.get(key, pd.DataFrame())
        if df.empty:
            print(f"  Warning: no data for {key}")
            continue
        tbl = summarize(df)
        ax.errorbar(
            tbl["sparsity"] * 100,
            tbl["top1_mean"] * 100,
            yerr=tbl["top1_std"] * 100,
            color=cfg["color"], ls=cfg["ls"], marker=cfg["marker"],
            lw=cfg["lw"], ms=cfg["ms"], capsize=3, capthick=1.2,
            label=cfg["label"], zorder=4,
        )

    ax.set_xlabel("Sparsity $\\sigma$ (%)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.set_xlim(5, 95)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.92, edgecolor="#cccccc")
    ax.grid(True, alpha=0.25, lw=0.7)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Ablation table
# ---------------------------------------------------------------------------

def make_ablation_table(method_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for key, cfg in ABLATION_METHODS.items():
        df = method_data.get(key, pd.DataFrame())
        if df.empty:
            continue
        tbl = summarize(df)
        for _, row in tbl.iterrows():
            rows.append({
                "method": cfg["label"],
                "sparsity": row["sparsity"],
                "top1_mean": row["top1_mean"],
                "top1_std": row["top1_std"],
                "n_seeds": int(row["n_seeds"]),
                "top1_fmt": f"{row['top1_mean']*100:.1f}±{row['top1_std']*100:.1f}%",
            })
    return pd.DataFrame(rows)


def print_ablation_table(tbl: pd.DataFrame) -> None:
    methods = list(dict.fromkeys(tbl["method"].tolist()))
    sparsities = sorted(tbl["sparsity"].unique())
    w = 42
    print("  σ    " + "  ".join(f"{m[:w]:>{w}}" for m in methods))
    print("  " + "-" * (5 + len(methods) * (w + 2)))
    for sp in sparsities:
        row = f"  {sp:.1f}  "
        for m in methods:
            cell = tbl[(tbl["method"] == m) & np.isclose(tbl["sparsity"], sp)]
            row += f"{cell['top1_fmt'].values[0] if not cell.empty else '—':>{w}}  "
        print(row)


# ---------------------------------------------------------------------------
# Layer retention visualization
# ---------------------------------------------------------------------------

def plot_layer_retention(
    method_data: dict[str, pd.DataFrame],
    target_sparsities: list[float],
    out_path: Path,
    title: str,
) -> None:
    """Bar chart showing per-layer weight retention for each method at fixed σ values.

    Uses the layer_retention dicts stored in the JSON by run_ablation.py and the
    FP global run. Shows clearly why gradient-based methods decapitate deep layers
    while FP-SNN distributes pruning more evenly.
    """
    # Collect layer retention from seed 0 for each method at each target sparsity
    # (seed 0 is representative; per-layer stats are deterministic given the mask)
    layer_data = {}  # {method_key: {sparsity: {layer_name: retention}}}

    # We need to re-read the raw JSON files to get layer_retention dicts
    # (they aren't in the aggregated DataFrames above)
    results_dir = None  # Will be set by caller

    fig, axes = plt.subplots(
        1, len(target_sparsities),
        figsize=(6 * len(target_sparsities), 4.5),
        sharey=True,
    )
    if len(target_sparsities) == 1:
        axes = [axes]

    colors = {k: v["color"] for k, v in ABLATION_METHODS.items()}
    labels = {k: v["label"] for k, v in ABLATION_METHODS.items()}

    for ax, sigma in zip(axes, target_sparsities):
        ax.set_title(f"$\\sigma = {sigma:.1f}$", fontsize=11)
        ax.set_xlabel("Layer index")
        ax.set_ylabel("Fraction retained" if ax == axes[0] else "")
        ax.set_ylim(0, 1.05)
        ax.axhline(1 - sigma, color="black", ls="--", lw=0.8, alpha=0.5,
                   label=f"Target ({(1-sigma)*100:.0f}%)")
        ax.grid(True, alpha=0.2, axis="y")

        # We use pre-loaded data from method_data (layer_retention per row)
        method_layers = {}
        for key in ABLATION_METHODS:
            df = method_data.get(key, pd.DataFrame())
            if df.empty or "layer_retention" not in df.columns:
                continue
            # Get the row for this sparsity (seed 0 or average over seeds)
            rows = df[np.isclose(df["sparsity"], sigma)]
            if rows.empty:
                continue
            # Gather retention dicts across seeds and average per layer
            all_ret = [r for r in rows["layer_retention"] if isinstance(r, dict) and r]
            if not all_ret:
                continue
            all_keys = all_ret[0].keys()
            avg_ret = {k: np.mean([r.get(k, 1.0) for r in all_ret]) for k in all_keys}
            method_layers[key] = avg_ret

        if not method_layers:
            ax.text(0.5, 0.5, "No layer retention data\n(add --scope global to run_ablation.py)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="#888888")
            continue

        # Get consistent layer ordering from any method
        layer_names = list(next(iter(method_layers.values())).keys())
        n_layers = len(layer_names)
        n_methods = len(method_layers)
        bar_w = 0.7 / n_methods
        x = np.arange(n_layers)

        for i, (key, ret) in enumerate(method_layers.items()):
            vals = [ret.get(ln, 1.0) for ln in layer_names]
            offset = (i - (n_methods - 1) / 2) * bar_w
            ax.bar(x + offset, vals, width=bar_w * 0.9,
                   color=colors[key], alpha=0.8,
                   label=labels[key].split("$")[0].strip())

        ax.set_xticks(x)
        ax.set_xticklabels([f"L{i+1}" for i in range(n_layers)], fontsize=8)

    axes[-1].legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.suptitle(f"{title}: Per-layer Retention", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default="figures/ablation")
    ap.add_argument("--dataset-name", default=None)
    ap.add_argument("--source-acc", type=float, default=None,
                    help="Source accuracy (fraction). Auto-detected if omitted.")
    ap.add_argument("--retention-sparsities", type=float, nargs="+",
                    default=[0.3, 0.6],
                    help="Sparsity levels at which to plot per-layer retention.")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.dataset_name or results_dir.name

    print(f"Loading ablation results from {results_dir} ...")

    # Load all three conditions
    method_data = {}
    for key, cfg in ABLATION_METHODS.items():
        df = load_method(results_dir, cfg["pattern"])
        if df.empty:
            print(f"  Warning: no files found for '{key}' ({cfg['pattern']})")
        else:
            print(f"  {key}: {df['seed'].nunique()} seeds, "
                  f"{df['sparsity'].nunique()} sparsities")
        method_data[key] = df

    # Auto-detect source accuracy from FP global results
    source_acc = args.source_acc
    if source_acc is None:
        fp_df = method_data.get("finepruning_global", pd.DataFrame())
        if not fp_df.empty:
            # FP global at sigma=0.0 or sigma=0.1 (unpruned) is essentially source
            # We infer source from the smallest sparsity result
            min_sp = fp_df["sparsity"].min()
            source_acc = fp_df[fp_df["sparsity"] == min_sp]["top1"].mean()
            print(f"  Auto-detected source acc: {source_acc*100:.1f}% "
                  f"(from FP global at σ={min_sp})")
        else:
            source_acc = 0.65  # fallback
            print(f"  Using default source acc: {source_acc*100:.1f}%")

    # Ablation Pareto
    print(f"\nGenerating ablation figures for {name} ...")
    plot_ablation_pareto(
        method_data,
        source_acc=source_acc,
        out_path=out_dir / "ablation_pareto.pdf",
        title=f"Criterion Ablation — {name}",
    )

    # Ablation table
    tbl = make_ablation_table(method_data)
    if not tbl.empty:
        tbl.to_csv(out_dir / "ablation_table.csv", index=False)
        print(f"  Saved ablation_table.csv")
        print(f"\n=== Ablation Table: {name} ===")
        print_ablation_table(tbl)

    # Layer retention figure
    plot_layer_retention(
        method_data,
        target_sparsities=args.retention_sparsities,
        out_path=out_dir / "layer_retention.pdf",
        title=name,
    )

    print(f"\nDone. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
