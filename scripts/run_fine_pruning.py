"""Run the Fine-Pruning sparsity sweep.

For each seed and each sparsity level in cfg.pruning.sparsities, we:
  1. Load the trained source checkpoint
  2. Sample a target class subset (deterministic per cfg.data.target_seed)
  3. Compute activation energy on the unlabeled target stream
  4. Prune at the given sparsity
  5. Evaluate top-1, top-5, ECE, robustness, and SynOps on the target test split
  6. Also evaluate the unpruned source model on the same target test split
     to give us the per-seed paired baseline for the Wilcoxon test

Outputs results/<cfg.name>/finepruning_seed{N}.json
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from snn_fp.data import SPECS, dataset_hash, get_loaders
from snn_fp.energy import SynOpsCounter, count_parameters
from snn_fp.metrics import evaluate, robustness_sweep
from snn_fp.models import build_model
from snn_fp.pruning import apply_masks, fine_prune, layer_retention_stats, measured_sparsity, recalibrate_bn
from snn_fp.utils import device, load_config, save_json, set_seed


def _build_and_load(cfg, spec, seed: int, dev) -> torch.nn.Module:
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
    ckpt_path = Path(cfg.out_dir) / f"source_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found: {ckpt_path}. "
            "Run scripts/train_source.py first."
        )
    state = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(state["model_state"])
    model.to(dev)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sparsities", type=float, nargs="*", default=None,
                    help="Override config sparsities")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="Override config seeds")
    ap.add_argument("--scope", choices=["global", "per_layer"], default=None)
    ap.add_argument("--max-batches", type=int, default=None,
                    help="Cap activation-energy batches (useful for ImageNet)")
    ap.add_argument("--bn-recalib", action="store_true",
                    help="Unsupervised BN statistics recalibration after pruning. "
                         "Recommended for σ ≥ 0.5 on SNNs.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or cfg.seeds
    sparsities = args.sparsities or cfg.pruning.sparsities
    scope = args.scope or cfg.pruning.scope
    dev = device()
    spec = SPECS[cfg.data.name]

    for seed in seeds:
        set_seed(seed)
        print(f"\n=== Fine-Pruning sweep: {cfg.name} (seed={seed}) ===")
        loaders = get_loaders(
            name=cfg.data.name,
            root=cfg.data.root,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            time_steps=cfg.snn.time_steps,
            target_num_classes=cfg.data.target_num_classes,
            target_samples_per_class=cfg.data.target_samples_per_class,
            target_seed=cfg.data.target_seed,
        )
        ds_hash = dataset_hash(
            cfg.data.name,
            loaders["target_classes"],
            cfg.data.target_samples_per_class,
        )
        print(f"Target classes: {loaders['target_classes']}")
        print(f"Dataset hash: {ds_hash}")

        # Per-seed results, keyed by sparsity (with sparsity=0.0 = unpruned baseline)
        seed_results = {
            "config_name": cfg.name,
            "seed": seed,
            "dataset_hash": ds_hash,
            "target_classes": loaders["target_classes"],
            "method": f"finepruning_{scope}" + ("_bnrecalib" if args.bn_recalib else ""),
            "by_sparsity": {},
        }

        # Save the source state dict once for cheap restoration between sparsities.
        # (Deepcopy fails on SNN models after a forward pass because snnTorch's
        # Leaky neuron holds non-leaf membrane state.)
        base_model = _build_and_load(cfg, spec, seed, dev)
        source_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        print("Evaluating unpruned source on target test split...")
        ev_base = evaluate(base_model, loaders["target_test"], dev, verbose=False)
        rob_base = robustness_sweep(base_model, loaders["target_test"], dev)
        seed_results["by_sparsity"]["0.000"] = {
            "sparsity_target": 0.0,
            "sparsity_measured": 0.0,
            "top1": ev_base.top1, "top5": ev_base.top5, "ece": ev_base.ece,
            "robustness": rob_base,
            "n_params_alive": count_parameters(base_model, only_prunable=True),
        }
        print(f"  Source on target: top1={ev_base.top1:.4f} top5={ev_base.top5:.4f}")

        # Sweep sparsities (reload source state at each iteration)
        for sp in sparsities:
            t0 = time.time()
            model = _build_and_load(cfg, spec, seed, dev)
            model.load_state_dict(source_state)
            print(f"\n[seed={seed}] σ={sp:.2f} → computing activation energy ...")
            masks = fine_prune(
                model=model,
                target_loader=loaders["target_train"],
                sparsity=sp,
                device=dev,
                scope=scope,
                max_batches=args.max_batches,
                verbose=True,
            )
            apply_masks(model, masks)
            if args.bn_recalib:
                recalibrate_bn(model, loaders["target_train"], dev)
            measured = measured_sparsity(model)
            retention = layer_retention_stats(model, masks)

            # Evaluation
            ev = evaluate(model, loaders["target_test"], dev, verbose=False)
            rob = robustness_sweep(model, loaders["target_test"], dev)

            # SynOps on the target test set
            counter = SynOpsCounter(model)
            n_samples = 0
            with torch.no_grad():
                for batch in loaders["target_test"]:
                    x = batch[0].to(dev).float()
                    n_samples += x.size(0)
                    _ = model(x)
            counter.close()

            seed_results["by_sparsity"][f"{sp:.3f}"] = {
                "sparsity_target": sp,
                "sparsity_measured": measured,
                "top1": ev.top1, "top5": ev.top5, "ece": ev.ece,
                "robustness": rob,
                "n_params_alive": count_parameters(model, only_prunable=True),
                "total_synops": counter.total_synops(),
                "energy_nJ_per_sample": counter.energy_per_sample(n_samples),
                "layer_retention": retention,
                "wall_clock_s": time.time() - t0,
            }
            print(f"  → top1={ev.top1:.4f} top5={ev.top5:.4f} measured_sparsity={measured:.3f} "
                  f"E/sample={counter.energy_per_sample(n_samples):.2f} nJ "
                  f"({time.time()-t0:.1f}s)")
            del model

        # Derive a unique filename suffix from the run variant
        variant = scope + ("_bnrecalib" if args.bn_recalib else "")
        out_path = Path(cfg.out_dir) / f"finepruning_{variant}_seed{seed}.json"
        save_json(seed_results, out_path)
        print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
