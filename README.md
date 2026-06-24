# FP-SNN: Activation-Energy Pruning for Spiking Neural Networks

**Unsupervised personalization of SNNs via spike-count saliency**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

FP-SNN extends the [Fine-Pruning](https://doi.org/10.1016/j.patter.2025.101242) framework to spiking neural networks by replacing continuous pre-activations with binary spike counts. In an SNN, the resulting saliency metric

$$E[w_{ij}] = |w_{ij}| \cdot \sum_{t,x} s_i(x, t)$$

is a physically meaningful proxy for synaptic energy expenditure rather than an empirical heuristic — the product of connection magnitude and the total number of spike events transmitted through that synapse on the unlabeled target stream.

**The method is one-shot and fully unsupervised:** a single forward pass over unlabeled on-device data is sufficient. No labels, no gradients, no fine-tuning.

---

## Key Findings

| Finding | Result |
|---|---|
| FP-SNN at 50% sparsity (CIFAR-100) | **63.6 ± 1.6%** vs source 65.0 ± 0.9% |
| Best gradient-based baseline at 50% | 9.4 ± 1.6% (random + BN recalib.) |
| FP-SNN at 80% sparsity (N-MNIST) | **98.4 ± 0.4%** vs source 97.2 ± 0.7% |
| SNIP, GraSP, magnitude collapse at | σ = 0.1–0.2 across all tested architectures |

Three findings distinguish the SNN setting from conventional networks:

1. **Gradient-based methods consistently fail.** SNIP and GraSP collapse to near-chance by σ = 0.2 on both datasets. Global magnitude pruning decapitates deep layers even at σ = 0.1 due to the weight-magnitude distribution induced by training on many source classes.

2. **Pruning can improve accuracy.** On N-MNIST, removing 80% of weights while specialising to a 3-class target *increases* accuracy from 97.2% to 98.4% — consistent with a lottery-ticket interpretation of target specialisation.

3. **BN recalibration has a sparsity-dependent crossover.** Unsupervised BatchNorm recalibration (reset running statistics via one unlabeled forward pass) is harmful at low sparsity but essential at high sparsity, with a crossover near σ ≈ 0.4, driven by the fixed LIF firing threshold.

---

## Installation

```bash
git clone https://github.com/[anonymized]/snn-fine-pruning.git
cd snn-fine-pruning

pip install -r requirements.txt

# For neuromorphic datasets (N-MNIST, CIFAR10-DVS)
pip install tonic
```

**Requirements:** PyTorch ≥ 2.0, snnTorch, numpy, scipy, matplotlib, pandas, PyYAML.

---

## Repository Structure

```
snn_fine_pruning/
├── snn_fp/                     # Core library
│   ├── models.py               # Architectures: VGGSNN, SCNN, ResNet19SNN
│   ├── pruning.py              # Pruning methods + ablation criteria
│   ├── training.py             # Source model training loop (TET loss)
│   ├── data.py                 # Dataset loaders (CIFAR-100, N-MNIST, Tiny-ImageNet)
│   ├── metrics.py              # Evaluation, Wilcoxon tests, Bonferroni correction
│   ├── energy.py               # SynOps counter, energy estimation
│   └── utils.py                # Config loading, seeding, JSON serialization
│
├── scripts/
│   ├── train_source.py         # Train source SNN (with --resume support)
│   ├── run_fine_pruning.py     # FP-SNN sweep (global or per-layer scope)
│   ├── run_baselines.py        # Baseline sweep (random, magnitude, SNIP, GraSP)
│   ├── run_ablation.py         # Criterion ablation (spike-count-only)
│   ├── run_experiment.sh       # One-command pipeline: train → prune → baselines
│   ├── aggregate_results.py    # Aggregate JSONs → CSV tables
│   ├── generate_figures.py     # All paper figures (per-dataset + combined)
│   ├── plot_ablation.py        # Ablation Pareto + layer retention figures
│   └── diagnose_magnitude.py   # Per-layer retention diagnostic (appendix figure)
│
├── configs/
│   ├── cifar100_wide_vggsnn.yaml       # Wide VGG-SNN, w=2, 37.7M params
│   ├── nmnist_scnn.yaml                # SCNN, T=20
│   ├── tiny_imagenet_resnet19snn.yaml  # ResNet-19 SNN, T=4
│   └── cifar10_dvs_scnn.yaml           # CIFAR10-DVS (DVS-Gesture requires manual download)
│
└── requirements.txt
```

---

## Reproducing Experiments

### Quick start: full pipeline for one dataset

```bash
chmod +x scripts/run_experiment.sh

# N-MNIST (~2 hours for 5 seeds)
bash scripts/run_experiment.sh configs/nmnist_scnn.yaml 0 1 2 3 4

# CIFAR-100 (~50 hours for 5 seeds, run overnight)
bash scripts/run_experiment.sh configs/cifar100_wide_vggsnn.yaml 0 1 2 3 4
```

The script trains the source model, runs FP-SNN (global scope), FP-SNN (per-layer + BN recalib.), and all baselines for each seed sequentially, skipping training if a checkpoint already exists.

### Step-by-step

**1. Train source model**
```bash
python3 scripts/train_source.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seed 0

# Resume an interrupted run
python3 scripts/train_source.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seed 0 --resume
```

**2. Run FP-SNN pruning sweep**
```bash
# Global scope (recommended for σ ≤ 0.6)
python3 scripts/run_fine_pruning.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seeds 0 --scope global

# Per-layer scope + BN recalib. (recommended for σ ≥ 0.7)
python3 scripts/run_fine_pruning.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seeds 0 --scope per_layer --bn-recalib
```

**3. Run baselines**
```bash
python3 scripts/run_baselines.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seeds 0 \
    --pruners random magnitude snip grasp \
    --bn-recalib
```

**4. Run criterion ablation (spike-count-only)**
```bash
python3 scripts/run_ablation.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seeds 0 1 2 3 4 \
    --scope global
```

**5. Generate all figures and tables**
```bash
# Per-dataset and combined figures
python3 scripts/generate_figures.py \
    --results-root results \
    --out figures

# Criterion ablation figures
python3 scripts/plot_ablation.py \
    --results-dir results/cifar100_wide_vggsnn \
    --out figures/ablation \
    --dataset-name "CIFAR-100"

# Magnitude diagnostic (appendix figure)
python3 scripts/diagnose_magnitude.py \
    --config configs/cifar100_wide_vggsnn.yaml \
    --seed 0 \
    --sparsities 0.1 0.3 0.6 \
    --out figures/ablation/magnitude_layer_retention.pdf
```

---

## Scope and BN Recalibration Guide

| Sparsity | Recommended configuration |
|---|---|
| σ ≤ 0.5 | FP-SNN **global**, no BN recalib. |
| σ ≈ 0.5–0.6 | Either scope; BN recalib. begins to help |
| σ ≥ 0.7 | FP-SNN **per-layer** + BN recalib. |

**Why:** Global scope exploits the natural energy distribution across depth and avoids over-pruning thin layers. Above σ ≈ 0.65, global scope begins to decapitate deep layers; per-layer scope enforces uniform sparsity and protects classifier-adjacent connections. BN recalibration is harmful at low sparsity (small unlabeled sample introduces noise) but essential at high sparsity (pruning-induced drift causes LIF neurons to saturate or go silent).

---

## Supported Datasets

| Dataset | Type | Architecture | Status |
|---|---|---|---|
| CIFAR-100 | Static | Wide VGG-SNN (37.7M) | ✅ Full 5-seed results |
| N-MNIST | Neuromorphic (DVS) | SCNN | ✅ Full 5-seed results |
| Tiny-ImageNet | Static | ResNet-19 SNN | ⚠️ Preliminary (undertrained sources) |
| CIFAR10-DVS | Neuromorphic (DVS) | SCNN | ⚙️ Config provided, not evaluated |
| DVS-Gesture | Neuromorphic (DVS) | SCNN | ❌ IBM license required for download |

---

## Pruning API

All methods in `snn_fp/pruning.py` follow the same interface:

```python
from snn_fp.pruning import fine_prune, spike_count_prune, magnitude_prune, apply_masks

# FP-SNN (activation-energy) — recommended
masks = fine_prune(model, target_loader, sparsity=0.5, device=device, scope="global")

# Ablation: spike-count-only
masks = spike_count_prune(model, target_loader, sparsity=0.5, device=device, scope="global")

# Ablation: magnitude-only
masks = magnitude_prune(model, sparsity=0.5)

# Apply any mask dict to the model (zeroes weights in-place)
apply_masks(model, masks)
```

---

## Configuration Notes

```yaml
snn:
  beta: 0.9        # LIF membrane decay — use 0.9, not 0.5
  threshold: 0.5   # LIF firing threshold — use 0.5, not 1.0

train:
  optimizer: adamw  # AdamW recommended; SGD produces unstable gradients here
  lr: 5.0e-3
```

> **Important:** Using `beta=0.5` / `threshold=1.0` (common SNN defaults) causes dead neurons in this codebase. The values above are required for stable training and were validated across all experiments.

---

## Citation

If you use this code, please cite both this work and the original Fine-Pruning paper:

```bibtex
@article{bingham2025fpsnn,
  title   = {Activation-Energy Pruning for Spiking Neural Networks:
             Unsupervised Personalization via Spike-Count Saliency},
  author  = {Bingham, Joseph},
  journal = {Neural Networks},
  year    = {2025},
  note    = {Under review}
}

@article{BINGHAM2025101242,
  title   = {Fine-Pruning: A biologically inspired algorithm for personalization
             of machine learning models},
  author  = {Bingham, Joseph and Zonouz, Saman and Aran, Dvir},
  journal = {Patterns},
  volume  = {6},
  number  = {5},
  pages   = {101242},
  year    = {2025},
  doi     = {10.1016/j.patter.2025.101242}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

Technion – Israel Institute of Technology, Faculty of Computer Science.
GPU resources provided by the Technion High-Performance Computing facility.
