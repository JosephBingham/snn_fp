"""Dataset loaders and source/target personalization splits.

The Fine-Pruning protocol assumes a *broad* source dataset (used to train the
general model) and *narrower* target subsets (used at deployment to prune the
model into a personalized one). For static image datasets we simulate
personalization by sampling a subset of classes; for neuromorphic data we
likewise pick a subset of gestures/digits. Each "target" represents one
device's on-board data distribution.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    name: str
    num_classes: int
    in_channels: int
    input_size: int
    time_steps: int            # recommended T for SNN
    is_neuromorphic: bool


SPECS: dict[str, DatasetSpec] = {
    "cifar10":       DatasetSpec("cifar10",       10,   3,  32, 4,  False),
    "cifar100":      DatasetSpec("cifar100",      100,  3,  32, 4,  False),
    "tiny_imagenet": DatasetSpec("tiny_imagenet", 200,  3,  64, 4,  False),
    "imagenet":      DatasetSpec("imagenet",      1000, 3, 224, 4,  False),
    "nmnist":        DatasetSpec("nmnist",        10,   2,  34, 20, True),
    "dvs_gesture":   DatasetSpec("dvs_gesture",   11,   2, 128, 20, True),
    "cifar10_dvs":   DatasetSpec("cifar10_dvs",   10,   2,  48, 10, True),
}


# ---------------------------------------------------------------------------
# Static-image datasets
# ---------------------------------------------------------------------------


_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class _Cutout:
    """Cutout augmentation: zero out a random square patch. DeVries & Taylor 2017."""
    def __init__(self, size: int = 16):
        self.size = size

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        # img: (C, H, W) tensor
        _, h, w = img.shape
        cy = int(torch.randint(0, h, (1,)).item())
        cx = int(torch.randint(0, w, (1,)).item())
        y1, y2 = max(0, cy - self.size // 2), min(h, cy + self.size // 2)
        x1, x2 = max(0, cx - self.size // 2), min(w, cx + self.size // 2)
        img = img.clone()
        img[:, y1:y2, x1:x2] = 0
        return img


def _cifar_train_tf(use_autoaugment: bool = False, cutout: int = 0):
    """CIFAR training transforms. Set ``use_autoaugment=True`` for AutoAugment
    (CIFAR10 policy; works for CIFAR-100 too) and ``cutout=16`` for Cutout."""
    parts = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if use_autoaugment:
        # AutoAugment with CIFAR10 policy applies before ToTensor (PIL image input)
        parts.append(transforms.AutoAugment(
            policy=transforms.AutoAugmentPolicy.CIFAR10,
        ))
    parts.append(transforms.ToTensor())
    parts.append(transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD))
    if cutout > 0:
        parts.append(_Cutout(size=cutout))
    return transforms.Compose(parts)


def _cifar_eval_tf():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
    ])


def _imagenet_train_tf(size: int = 224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def _imagenet_eval_tf(size: int = 224):
    resize = int(size * 256 / 224)
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def _build_static(name: str, root: str, train: bool,
                  autoaugment: bool = False, cutout: int = 0):
    if name == "cifar10":
        return datasets.CIFAR10(
            root, train=train, download=True,
            transform=_cifar_train_tf(autoaugment, cutout) if train else _cifar_eval_tf(),
        )
    if name == "cifar100":
        return datasets.CIFAR100(
            root, train=train, download=True,
            transform=_cifar_train_tf(autoaugment, cutout) if train else _cifar_eval_tf(),
        )
    if name == "tiny_imagenet":
        # Tiny-ImageNet expected on disk under <root>/tiny-imagenet-200/{train,val}
        # The dataset's val/ has a special format; we expect the user to have
        # restructured it into per-class folders (the standard preprocessing step).
        split = "train" if train else "val"
        path = Path(root) / "tiny-imagenet-200" / split
        if not path.exists():
            raise FileNotFoundError(
                f"Tiny-ImageNet not found at {path}. "
                "Download from http://cs231n.stanford.edu/tiny-imagenet-200.zip "
                "and run the standard val-folder restructuring."
            )
        tf = _imagenet_train_tf(64) if train else _imagenet_eval_tf(64)
        return datasets.ImageFolder(str(path), transform=tf)
    if name == "imagenet":
        split = "train" if train else "val"
        path = Path(root) / "imagenet" / split
        if not path.exists():
            raise FileNotFoundError(
                f"ImageNet not found at {path}. Expected ILSVRC2012 layout."
            )
        tf = _imagenet_train_tf(224) if train else _imagenet_eval_tf(224)
        return datasets.ImageFolder(str(path), transform=tf)
    raise ValueError(f"Not a static dataset: {name}")


# ---------------------------------------------------------------------------
# Neuromorphic datasets (Tonic)
# ---------------------------------------------------------------------------


def _build_neuromorphic(name: str, root: str, train: bool, time_steps: int):
    try:
        import tonic
        import tonic.transforms as ttf
    except ImportError as e:
        raise ImportError(
            "tonic is required for neuromorphic datasets. `pip install tonic`."
        ) from e

    if name == "nmnist":
        sensor_size = tonic.datasets.NMNIST.sensor_size
        transform = ttf.Compose([
            ttf.Denoise(filter_time=10000),
            ttf.ToFrame(sensor_size=sensor_size, n_time_bins=time_steps),
        ])
        return tonic.datasets.NMNIST(save_to=root, train=train, transform=transform)

    if name == "dvs_gesture":
        sensor_size = tonic.datasets.DVSGesture.sensor_size
        transform = ttf.Compose([
            ttf.Downsample(spatial_factor=0.25),  # 128 → 32 already? keep at 128/4=32?
            ttf.ToFrame(sensor_size=(128, 128, 2), n_time_bins=time_steps),
        ])
        return tonic.datasets.DVSGesture(save_to=root, train=train, transform=transform)

    if name == "cifar10_dvs":
        sensor_size = tonic.datasets.CIFAR10DVS.sensor_size
        transform = ttf.Compose([
            ttf.Downsample(spatial_factor=0.375),  # 128 → 48
            ttf.ToFrame(sensor_size=(48, 48, 2), n_time_bins=time_steps),
        ])
        # CIFAR10-DVS doesn't have a train/test split; we make a deterministic 9:1
        full = tonic.datasets.CIFAR10DVS(save_to=root, transform=transform)
        rng = np.random.default_rng(seed=42)
        idx = np.arange(len(full))
        rng.shuffle(idx)
        cut = int(0.9 * len(full))
        sub = idx[:cut] if train else idx[cut:]
        return Subset(full, sub.tolist())

    raise ValueError(f"Not a neuromorphic dataset: {name}")


# ---------------------------------------------------------------------------
# Source/target personalization splits
# ---------------------------------------------------------------------------


def _labels_of(ds: Dataset) -> np.ndarray:
    """Best-effort label extraction for a dataset (used to filter to a class subset)."""
    if hasattr(ds, "targets"):
        return np.asarray(ds.targets)
    if hasattr(ds, "labels"):
        return np.asarray(ds.labels)
    # Tonic datasets and Subsets need iteration; we cache the labels on disk.
    cache = getattr(ds, "_label_cache", None)
    if cache is not None:
        return cache
    labels = []
    for _, y in ds:
        labels.append(int(y))
    arr = np.asarray(labels)
    try:
        ds._label_cache = arr
    except AttributeError:
        pass
    return arr


def make_target_split(
    ds: Dataset,
    target_classes: list[int],
    samples_per_class: Optional[int] = None,
    seed: int = 1234,
) -> Subset:
    """Filter ``ds`` to only examples whose label is in ``target_classes``,
    then (optionally) sub-sample to ``samples_per_class`` per class.

    This is the unlabeled-target stream the Fine-Pruning step sees. Crucially,
    we never use the labels of this split during pruning — they are stripped
    away by ``UnlabeledDataset`` below.
    """
    labels = _labels_of(ds)
    rng = np.random.default_rng(seed)
    selected = []
    for c in target_classes:
        idx = np.where(labels == c)[0]
        if samples_per_class is not None and len(idx) > samples_per_class:
            idx = rng.choice(idx, size=samples_per_class, replace=False)
        selected.append(idx)
    selected = np.concatenate(selected) if selected else np.array([], dtype=np.int64)
    rng.shuffle(selected)
    return Subset(ds, selected.tolist())


def pick_target_classes(num_classes_total: int, k: int, seed: int) -> list[int]:
    """Deterministically pick K classes out of the full label set."""
    rng = np.random.default_rng(seed)
    return sorted(int(c) for c in rng.choice(num_classes_total, size=k, replace=False))


class UnlabeledDataset(Dataset):
    """Wraps a dataset and discards labels. Used for the target stream."""

    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, _ = self.base[idx]
        return x


# ---------------------------------------------------------------------------
# Top-level loader API
# ---------------------------------------------------------------------------


def get_loaders(
    name: str,
    root: str,
    batch_size: int = 128,
    num_workers: int = 4,
    time_steps: int = 4,
    target_num_classes: Optional[int] = None,
    target_samples_per_class: Optional[int] = None,
    target_seed: int = 1234,
    autoaugment: bool = False,
    cutout: int = 0,
) -> dict:
    """Return a dict with loaders for: source train/test, target train (unlabeled)
    and target test (with labels, for evaluation only).

    ``autoaugment`` and ``cutout`` apply only to source training. The activation-
    energy pass and all evaluation use eval transforms regardless.
    """
    spec = SPECS[name]

    if spec.is_neuromorphic:
        ds_train = _build_neuromorphic(name, root, train=True, time_steps=time_steps)
        ds_test = _build_neuromorphic(name, root, train=False, time_steps=time_steps)
    else:
        ds_train = _build_static(name, root, train=True,
                                 autoaugment=autoaugment, cutout=cutout)
        ds_test = _build_static(name, root, train=False)

    source_train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    source_test_loader = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    out = {
        "spec": spec,
        "source_train": source_train_loader,
        "source_test": source_test_loader,
        "target_train": None,
        "target_test": None,
        "target_classes": None,
    }

    if target_num_classes is None:
        return out

    target_classes = pick_target_classes(spec.num_classes, target_num_classes, target_seed)

    # Target train: unlabeled subset of the training set. Note we pull from
    # ds_train (which has augmentations) but disable shuffling — Fine-Pruning
    # is a one-pass estimation, so a deterministic stream is what we want.
    # We also turn OFF augmentation for the activation-energy pass by rebuilding
    # the dataset with eval transforms.
    if spec.is_neuromorphic:
        ds_eval_aug = ds_train  # neuromorphic ToFrame is deterministic
    else:
        # rebuild with eval transforms
        ds_eval_aug = _build_static(name, root, train=True)
        ds_eval_aug.transform = _cifar_eval_tf() if name.startswith("cifar") \
            else _imagenet_eval_tf(spec.input_size)

    target_train_sub = make_target_split(
        ds_eval_aug, target_classes, target_samples_per_class, target_seed,
    )
    target_train_unlabeled = UnlabeledDataset(target_train_sub)
    target_train_loader = DataLoader(
        target_train_unlabeled, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    target_test_sub = make_target_split(
        ds_test, target_classes, samples_per_class=None, seed=target_seed,
    )
    target_test_loader = DataLoader(
        target_test_sub, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    out["target_train"] = target_train_loader
    out["target_test"] = target_test_loader
    out["target_classes"] = target_classes
    return out


def dataset_hash(name: str, target_classes: list[int], samples_per_class: Optional[int]) -> str:
    """A short stable hash of the split spec — written into result JSONs so we
    can verify two runs share the same target distribution."""
    s = f"{name}|{sorted(target_classes)}|{samples_per_class}"
    return hashlib.sha256(s.encode()).hexdigest()[:12]
