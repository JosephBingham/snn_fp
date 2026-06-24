"""Reproducibility utilities."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Seed every RNG that affects training/eval determinism.

    Note: we do not flip ``torch.use_deterministic_algorithms`` because several
    SNN kernels (and snnTorch's surrogate gradients) currently lack deterministic
    implementations on CUDA. We instead report per-seed variance in our results.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # cuDNN: deterministic at modest cost to speed; we accept the trade.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 128
    lr: float = 5e-3
    weight_decay: float = 5e-4
    optimizer: str = "adamw"          # {adamw, sgd}
    momentum: float = 0.9             # SGD only
    scheduler: str = "cosine"         # {cosine, step, none}
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    loss_type: str = "ce"             # {ce, tet}  — TET = Deng et al. ICLR'22
    tet_lambda: float = 0.05          # MSE-mean regularization weight (TET only)


@dataclass
class SNNConfig:
    architecture: str = "vggsnn"      # {vggsnn, resnet19_snn, wide_resnet19_snn, scnn}
    time_steps: int = 4               # T — number of simulation steps per sample
    beta: float = 0.5                 # LIF decay
    threshold: float = 1.0            # LIF firing threshold
    surrogate: str = "fast_sigmoid"   # {fast_sigmoid, atan, sigmoid}
    surrogate_slope: float = 25.0
    coding: str = "direct"            # {direct, poisson} — input encoding
    init: str = "kaiming"
    widening_factor: int = 2          # for wide_resnet19_snn only


@dataclass
class DataConfig:
    name: str = "cifar100"            # one of the supported datasets
    root: str = "./data"
    num_workers: int = 4
    # Personalization split: each "target" is a subset of classes that simulates
    # an individual user's narrower data distribution. We sample N_target classes
    # at random from the full label set; the source model is trained on all classes.
    target_num_classes: int = 20      # K classes per target (paper uses 10 for ImageNet)
    target_samples_per_class: int = 100  # how much unlabeled data each "device" has
    target_seed: int = 1234           # RNG for class selection (held fixed across seeds)
    # Source-training augmentation flags (only used during source training; the
    # activation-energy pass and evaluation always use eval transforms)
    autoaugment: bool = False
    cutout: int = 0                   # patch size in pixels; 0 = off


@dataclass
class PruningConfig:
    # Sweep across these sparsities by default; CLI can override
    sparsities: list = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    scope: str = "global"             # {global, per_layer}
    fine_tune: bool = False           # Paper's main protocol does no fine-tuning
    fine_tune_epochs: int = 0
    fine_tune_lr: float = 1e-4


@dataclass
class ExpConfig:
    name: str
    data: DataConfig = field(default_factory=DataConfig)
    snn: SNNConfig = field(default_factory=SNNConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    out_dir: str = "./results"


def load_config(path: str | Path) -> ExpConfig:
    """Load a YAML config into a typed ExpConfig dataclass.

    Unknown keys raise — we'd rather fail loudly than silently drop options.
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    def _build(cls, data: dict):
        if data is None:
            return cls()
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(data.keys()) - fields
        if unknown:
            raise ValueError(f"Unknown keys for {cls.__name__}: {unknown}")
        return cls(**data)

    cfg = ExpConfig(
        name=raw["name"],
        data=_build(DataConfig, raw.get("data")),
        snn=_build(SNNConfig, raw.get("snn")),
        train=_build(TrainConfig, raw.get("train")),
        pruning=_build(PruningConfig, raw.get("pruning")),
        seeds=raw.get("seeds", [0, 1, 2, 3, 4]),
        out_dir=raw.get("out_dir", "./results"),
    )
    return cfg


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist() if o.numel() > 1 else o.item()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if hasattr(o, "__dataclass_fields__"):
            return asdict(o)
        raise TypeError(f"Not serializable: {type(o)}")

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)
