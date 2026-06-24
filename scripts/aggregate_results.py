"""Aggregate per-seed JSON results into publication-ready tables and figures.

Usage:
    python3 scripts/aggregate_results.py \
        --results-dir results/cifar100_wide_vggsnn \
        --out figures/cifar100_wide_vggsnn
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats; SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.ticker as mticker; MPL_OK = True
except ImportError:
    MPL_OK = False


def load_results(results_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(results_dir.glob("*_seed*.json")):
        try: d = json.loads(f.read_text())
        except Exception as e: print(f"  Warning: {f}: {e}"); continue
        method = d.get("method", f.stem.rsplit("_seed", 1)[0])
        seed = d.get("seed", 0)
        for sp_key, vals in d.get("by_sparsity", {}).items():
            rows.append({"method": method, "seed": seed,
                "sparsity": float(vals.get("sparsity_target", sp_key)),
                "top1": float(vals.get("top1", 0)),
                "top5": float(vals.get("top5", 0)),
                "ece": float(vals.get("ece", 0)),
                "energy_nJ": float(vals.get("energy_nJ_per_sample") or 0),
            })
    if not rows: raise ValueError(f"No results in {results_dir}")
    return pd.DataFrame(rows)


def make_main_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "sparsity"])
    t = g.agg(top1_mean=("top1","mean"), top1_std=("top1","std"),
              top5_mean=("top5","mean"), ece_mean=("ece","mean"),
              energy_mean=("energy_nJ","mean"), n_seeds=("top1","count")).reset_index()
    t["top1_std"] = t["top1_std"].fillna(0)
    return t.sort_values(["method","sparsity"])


def make_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    if not SCIPY_OK: return pd.DataFrame()
    rows = []
    src_by_seed = df[df["sparsity"]==0.0].groupby("seed")["top1"].mean()
    for method in df["method"].unique():
        mdf = df[df["method"]==method]
        src = mdf[mdf["sparsity"]==0.0][["seed","top1"]].rename(columns={"top1":"src"})
        if src.empty: src = src_by_seed.reset_index().rename(columns={"top1":"src"})
        for sp in sorted(mdf["sparsity"].unique()):
            if sp == 0.0: continue
            pruned = mdf[mdf["sparsity"]==sp][["seed","top1"]]
            m = pruned.merge(src, on="seed", how="inner")
            if len(m) < 2: continue
            diffs = m["top1"].values - m["src"].values
            if np.allclose(diffs,0): p_gt=p_2s=1.0
            else:
                try:
                    p_gt = scipy_stats.wilcoxon(m["top1"].values, m["src"].values, alternative="greater").pvalue
                    p_2s = scipy_stats.wilcoxon(m["top1"].values, m["src"].values, alternative="two-sided").pvalue
                except: p_gt=p_2s=1.0
            rows.append({"method":method,"sparsity":sp,"n_seeds":len(m),
                "top1_mean":m["top1"].mean(),"src_mean":m["src"].mean(),
                "delta_pp":(m["top1"].mean()-m["src"].mean())*100,
                "p_greater":p_gt,"p_two_sided":p_2s})
    if not rows: return pd.DataFrame()
    t = pd.DataFrame(rows)
    n = len(t)
    t["p_greater_bonf"] = (t["p_greater"]*n).clip(upper=1.0)
    t["p_two_sided_bonf"] = (t["p_two_sided"]*n).clip(upper=1.0)
    return t.sort_values(["method","sparsity"])


STYLES = {
    "finepruning_global":              dict(color="#1f77b4",ls="-", marker="o",lw=2.2,label="FP Global"),
    "finepruning_per_layer":           dict(color="#17becf",ls="-", marker="s",lw=2.2,label="FP Per-layer"),
    "finepruning_global_bnrecalib":    dict(color="#2ca02c",ls="--",marker="^",lw=2.0,label="FP Global +BN"),
    "finepruning_per_layer_bnrecalib": dict(color="#9467bd",ls="--",marker="v",lw=2.0,label="FP Per-layer +BN"),
    "random_bnrecalib":                dict(color="#bcbd22",ls=":", marker="x",lw=1.5,label="Random +BN"),
    "random":                          dict(color="#7f7f7f",ls=":", marker="x",lw=1.5,label="Random"),
    "magnitude_bnrecalib":             dict(color="#e377c2",ls=":", marker="+",lw=1.5,label="Magnitude +BN"),
    "magnitude":                       dict(color="#8c564b",ls=":", marker="+",lw=1.5,label="Magnitude"),
    "snip_bnrecalib":                  dict(color="#d62728",ls=":", marker="D",lw=1.5,label="SNIP +BN"),
    "snip":                            dict(color="#ff7f0e",ls=":", marker="D",lw=1.5,label="SNIP"),
    "grasp_bnrecalib":                 dict(color="#ffbb78",ls=":", marker="*",lw=1.5,label="GraSP +BN"),
    "grasp":                           dict(color="#aec7e8",ls=":", marker="*",lw=1.5,label="GraSP"),
}
def _s(m): return STYLES.get(m, dict(color="#999",ls="-",marker=".",lw=1.5,label=m))


def plot_pareto(df, out_dir, name):
    if not MPL_OK: return
    tbl = make_main_table(df)
    src = tbl[tbl["sparsity"]==0.0]["top1_mean"].mean() if 0.0 in tbl["sparsity"].values else None
    fig, ax = plt.subplots(figsize=(8,5))
    if src: ax.axhline(src*100, color="black", ls="--", lw=1.2, alpha=0.5, label=f"Source ({src*100:.1f}%)")
    for method in sorted(tbl[tbl["sparsity"]>0]["method"].unique()):
        sub = tbl[(tbl["method"]==method)&(tbl["sparsity"]>0)].sort_values("sparsity")
        if sub.empty: continue
        s = _s(method)
        ax.errorbar(sub["sparsity"]*100, sub["top1_mean"]*100, yerr=sub["top1_std"]*100,
                    color=s["color"],ls=s["ls"],marker=s["marker"],lw=s["lw"],capsize=3,label=s["label"])
    ax.set_xlabel("Sparsity σ (%)"); ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(f"Fine-Pruning Pareto — {name}")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.set_xlim(5,95); ax.set_ylim(bottom=0)
    ax.legend(loc="upper right",fontsize=8,ncol=2,framealpha=0.9)
    ax.grid(True,alpha=0.3); fig.tight_layout()
    p = out_dir/"pareto.pdf"; fig.savefig(p,dpi=200,bbox_inches="tight"); plt.close(fig)
    print(f"  Saved {p}")


def print_summary(tbl):
    methods = sorted(tbl["method"].unique())
    w = 20
    print("  σ    " + "  ".join(f"{m[:w]:>{w}}" for m in methods))
    print("  " + "-"*(6+len(methods)*(w+2)))
    for sp in sorted(tbl["sparsity"].unique()):
        row = f"  {sp:4.1f} "
        for m in methods:
            c = tbl[(tbl["method"]==m)&(tbl["sparsity"]==sp)]
            if c.empty: row += f"{'—':>{w}}  "
            else:
                mu = c["top1_mean"].values[0]*100; sd = c["top1_std"].values[0]*100
                row += f"{mu:5.1f}±{sd:4.1f}%".rjust(w)+"  "
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--dataset-name", default=None)
    args = ap.parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    name = args.dataset_name or results_dir.name

    print(f"Loading {results_dir} ...")
    df = load_results(results_dir)
    print(f"  {len(df)} rows, {df['seed'].nunique()} seeds, {df['method'].nunique()} methods")

    tbl = make_main_table(df)
    tbl.to_csv(out_dir/"main_table.csv", index=False)
    print(f"  Saved main_table.csv")

    stats = make_stats_table(df)
    if not stats.empty:
        stats.to_csv(out_dir/"stats_table.csv", index=False)
        print(f"  Saved stats_table.csv")

    print(f"\n=== {name} ===")
    print_summary(tbl)

    fp = tbl[tbl["method"].str.startswith("finepruning_global") &
             ~tbl["method"].str.contains("bnrecalib") & (tbl["sparsity"]>0)]
    if not fp.empty:
        best = fp.loc[fp["top1_mean"].idxmax()]
        src = tbl[tbl["sparsity"]==0.0]["top1_mean"].mean()*100
        print(f"\nBest FP global: σ={best['sparsity']:.1f}, "
              f"top1={best['top1_mean']*100:.1f}±{best['top1_std']*100:.1f}% "
              f"(source={src:.1f}%, n={int(best['n_seeds'])} seeds)")

    print("\nGenerating plots ...")
    plot_pareto(df, out_dir, name)
    print(f"\nDone → {out_dir}/")

if __name__ == "__main__":
    main()
