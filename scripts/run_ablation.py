"""run_ablation.py — Criterion ablation: magnitude-only vs spike-count-only vs activation-energy.

Runs the spike-count-only condition (the only one not already in the main
experiment results). Magnitude-only and activation-energy results are taken
from the existing baseline and FP result JSONs respectively.

Usage:
    python3 scripts/run_ablation.py \
        --config configs/cifar100_wide_vggsnn.yaml \
        --seeds 0 1 2 3 4

Outputs:
    results/<dataset>/spike_count_only_seed{N}.json
    (one file per seed, same schema as other result JSONs)

To generate the ablation figure and table after running:
    python3 scripts/plot_ablation.py \
        --results-dir results/cifar100_wide_vggsnn \
        --out figures/ablation
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from snn_fp.data import SPECS, get_loaders
from snn_fp.models import build_model
from snn_fp.pruning import (
    apply_masks,
    layer_retention_stats,
    measured_sparsity,
    spike_count_prune,
)
from snn_fp.metrics import evaluate
from snn_fp.energy import SynOpsCounter
from snn_fp.utils import load_config, save_json


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_and_load(cfg, spec, seed: int, dev: torch.device) -> torch.nn.Module:
    ckpt_path = Path(cfg.out_dir) / f"source_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found: {ckpt_path}. Run scripts/train_source.py first."
        )
    model = build_model(
        arch=cfg.snn.architecture,
        num_classes=spec.num_classes,
        in_channels=spec.in_channels,
        time_steps=cfg.snn.time_steps,
        snn_cfg={
            "beta": cfg.snn.beta,
            "threshold": cfg.snn.threshold,
            "surrogate": cfg.snn.surrogate,
            "surrogate_slope": cfg.snn.surrogate_slope,
        },
        input_size=spec.input_size,
        widening_factor=getattr(cfg.snn, "widening_factor", 2),
    )
    state = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(state["model_state"])
    model.to(dev).eval()
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scope", default="global", choices=["global", "per_layer"])
    ap.add_argument("--sparsities", type=float, nargs="+",
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = SPECS[cfg.data.name]
    dev = device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        print(f"\n=== Spike-count-only ablation: {cfg.name} (seed={seed}) ===")
        torch.manual_seed(seed)

        # Loaders
        loaders = get_loaders(
            name=cfg.data.name,
            root=cfg.data.root,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            time_steps=cfg.snn.time_steps,
            target_num_classes=cfg.data.target_num_classes,
            target_samples_per_class=getattr(cfg.data, "target_samples_per_class", 100),
            target_seed=getattr(cfg.data, "target_seed", 1234),
            autoaugment=False,
            cutout=0,
        )

        print(f"Target classes: {loaders['target_classes']}")

        # Source model
        base_model = _build_and_load(cfg, spec, seed, dev)

        # Evaluate unpruned baseline
        src_metrics = evaluate(base_model, loaders["target_test"], dev)
        print(f"  Source on target: top1={src_metrics.top1:.4f} "
              f"top5={src_metrics.top5:.4f}")

        results = {
            "method": "spike_count_only",
            "seed": seed,
            "config": cfg.name,
            "scope": args.scope,
            "source_top1": src_metrics.top1,
            "source_top5": src_metrics.top5,
            "by_sparsity": {},
        }

        for sigma in args.sparsities:
            print(f"\n[seed={seed}] σ={sigma:.2f} → computing spike counts ...")
            model = copy.deepcopy(base_model)
            model.eval()

            t0 = time.time()
            masks = spike_count_prune(
                model,
                loaders["target_train"],
                sparsity=sigma,
                device=dev,
                scope=args.scope,
                verbose=False,
            )
            apply_masks(model, masks)

            # Per-layer retention stats
            layer_stats = layer_retention_stats(model, masks)

            # Evaluate
            metrics = evaluate(model, loaders["target_test"], dev)

            # Energy estimate
            counter = SynOpsCounter(model)
            sp_meas = measured_sparsity(model)
            n_samples = 0
            with torch.no_grad():
                for batch in loaders["target_test"]:
                    x = batch[0].to(dev).float()
                    n_samples += x.size(0)
                    _ = model(x)
            counter.close()
            energy_nJ = counter.energy_per_sample(n_samples)

            elapsed = time.time() - t0
            print(f"  → top1={metrics.top1:.4f} top5={metrics.top5:.4f} "
                  f"measured_sparsity={sp_meas:.3f} ({elapsed:.1f}s)")

            results["by_sparsity"][str(sigma)] = {
                "sparsity_target": sigma,
                "sparsity_measured": sp_meas,
                "top1": metrics.top1,
                "top5": metrics.top5,
                "ece": metrics.ece,
                "energy_nJ_per_sample": energy_nJ,
                "layer_retention": layer_stats,
            }

            del model

        out_path = out_dir / f"spike_count_only_seed{seed}.json"
        save_json(results, out_path)
        print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
