"""Run baseline pruners (random, magnitude, SNIP, GraSP) on the same
sparsities/seeds/target as the Fine-Pruning sweep.

Saves results/<cfg.name>/<pruner>_seed{N}.json for each baseline.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from snn_fp.data import SPECS, get_loaders
from snn_fp.energy import SynOpsCounter, count_parameters
from snn_fp.metrics import evaluate, robustness_sweep
from snn_fp.models import build_model
from snn_fp.pruning import (
    apply_masks, grasp_prune, magnitude_prune, measured_sparsity,
    random_prune, recalibrate_bn, snip_prune,
)
from snn_fp.utils import device, load_config, save_json, set_seed


def _build_and_load(cfg, spec, seed, dev):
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
    state = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(state["model_state"])
    model.to(dev)
    return model


def _apply_pruner(pruner, model, sparsity, loaders, dev, generator=None):
    if pruner == "random":
        return random_prune(model, sparsity, generator=generator)
    if pruner == "magnitude":
        return magnitude_prune(model, sparsity, scope="global")
    if pruner == "snip":
        # SNIP uses LABELED data (we use the target_test split's labels — this
        # is a slight advantage over Fine-Pruning, which is unsupervised)
        return snip_prune(model, loaders["target_test"], sparsity, dev)
    if pruner == "grasp":
        return grasp_prune(model, loaders["target_test"], sparsity, dev)
    raise ValueError(f"Unknown pruner: {pruner}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pruners", nargs="+", default=["random", "magnitude", "snip", "grasp"])
    ap.add_argument("--sparsities", type=float, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--bn-recalib", action="store_true",
                    help="Unsupervised BN statistics recalibration after pruning.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or cfg.seeds
    sparsities = args.sparsities or cfg.pruning.sparsities
    dev = device()
    spec = SPECS[cfg.data.name]

    for pruner in args.pruners:
        print(f"\n############ Pruner: {pruner} ############")
        for seed in seeds:
            set_seed(seed)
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
            base_model = _build_and_load(cfg, spec, seed, dev)
            source_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            print(f"\n=== {pruner} | seed={seed} ===")

            method_tag = pruner + ("_bnrecalib" if args.bn_recalib else "")
            seed_results = {
                "config_name": cfg.name,
                "seed": seed,
                "method": method_tag,
                "by_sparsity": {},
            }

            # Random-pruner deterministic generator
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed * 9973 + 1)

            for sp in sparsities:
                t0 = time.time()
                model = _build_and_load(cfg, spec, seed, dev)
                model.load_state_dict(source_state)
                masks = _apply_pruner(pruner, model, sp, loaders, dev, generator=gen)
                apply_masks(model, masks)
                if args.bn_recalib:
                    recalibrate_bn(model, loaders["target_train"], dev)
                measured = measured_sparsity(model)
                ev = evaluate(model, loaders["target_test"], dev, verbose=False)
                rob = robustness_sweep(model, loaders["target_test"], dev)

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
                    "wall_clock_s": time.time() - t0,
                }
                print(f"  σ={sp:.2f}: top1={ev.top1:.4f} ({time.time()-t0:.1f}s)")
                del model

            out_path = Path(cfg.out_dir) / f"{method_tag}_seed{seed}.json"
            save_json(seed_results, out_path)
            print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
