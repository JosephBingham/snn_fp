"""Train a source SNN model on the full source distribution.

Usage:
    python scripts/train_source.py --config configs/cifar100_vggsnn.yaml [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_fp.data import SPECS, get_loaders
from snn_fp.models import build_model
from snn_fp.training import train_source
from snn_fp.utils import device, load_config, save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="Override checkpoint path (default: <out_dir>/source_seed{N}.pt)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    dev = device()

    print(f"=== Training source SNN: {cfg.name} (seed={args.seed}) ===")
    print(f"Device: {dev}")

    loaders = get_loaders(
        name=cfg.data.name,
        root=cfg.data.root,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.data.num_workers,
        time_steps=cfg.snn.time_steps,
        target_num_classes=None,  # source training uses all classes
        autoaugment=getattr(cfg.data, "autoaugment", False),
        cutout=getattr(cfg.data, "cutout", 0),
    )
    spec = SPECS[cfg.data.name]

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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {cfg.snn.architecture}, parameters: {n_params/1e6:.2f}M")

    ckpt_path = args.ckpt or str(Path(cfg.out_dir) / f"source_seed{args.seed}.pt")
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    result = train_source(
        model=model,
        train_loader=loaders["source_train"],
        test_loader=loaders["source_test"],
        cfg=cfg,
        device=dev,
        ckpt_path=ckpt_path,
    )
    save_json({
        "config": cfg,
        "seed": args.seed,
        "best_top1": result["best_top1"],
        "history": result["history"],
        "n_params": n_params,
    }, Path(cfg.out_dir) / f"source_seed{args.seed}.json")
    print(f"\nDone. Best top-1: {result['best_top1']:.4f}")


if __name__ == "__main__":
    main()
