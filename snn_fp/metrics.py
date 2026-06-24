"""Evaluation metrics suitable for a top-tier publication.

Includes:
- Top-1 / Top-5 accuracy
- Expected Calibration Error (ECE) — Naeini et al. 2015
- Robustness sweep against Gaussian noise (σ ∈ {0.0, 0.05, 0.1, 0.15, 0.2})
- Wilcoxon signed-rank tests with Bonferroni correction across seeds for
  pairwise sparsity comparisons against the unpruned baseline
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


@dataclass
class EvalResult:
    top1: float
    top5: float
    ece: float
    n: int


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_bins: int = 15,
    verbose: bool = True,
) -> EvalResult:
    """Standard eval pass returning top-1, top-5, and ECE."""
    model.eval()
    correct_1 = 0
    correct_5 = 0
    total = 0
    # ECE bins
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    bin_acc = torch.zeros(n_bins)
    bin_conf = torch.zeros(n_bins)
    bin_count = torch.zeros(n_bins)

    iterator = loader
    if verbose:
        iterator = tqdm(loader, desc="Eval", leave=False)
    for batch in iterator:
        x, y = batch[0].to(device).float(), batch[1].to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        correct = pred.eq(y)
        correct_1 += correct.sum().item()
        # Top-5
        if logits.size(1) >= 5:
            top5 = logits.topk(5, dim=1).indices
            correct_5 += top5.eq(y.unsqueeze(1)).any(dim=1).sum().item()
        else:
            correct_5 += correct.sum().item()
        total += y.size(0)

        # ECE
        for i in range(n_bins):
            in_bin = (conf > bin_lowers[i]) & (conf <= bin_uppers[i])
            n_in = in_bin.sum().item()
            if n_in > 0:
                bin_acc[i] += correct[in_bin].float().sum().item()
                bin_conf[i] += conf[in_bin].sum().item()
                bin_count[i] += n_in

    ece = 0.0
    for i in range(n_bins):
        if bin_count[i] > 0:
            acc_i = bin_acc[i] / bin_count[i]
            conf_i = bin_conf[i] / bin_count[i]
            ece += (bin_count[i] / total) * abs(acc_i.item() - conf_i.item())

    return EvalResult(
        top1=correct_1 / total,
        top5=correct_5 / total,
        ece=ece,
        n=total,
    )


@torch.no_grad()
def robustness_sweep(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    sigmas: list[float] = (0.0, 0.05, 0.1, 0.15, 0.2),
) -> dict[float, float]:
    """Add zero-mean Gaussian noise to inputs and measure top-1 at each level.

    For neuromorphic data we *flip* a fraction of events instead, with
    probability equal to ``sigma`` (clamped to [0, 0.5]).
    """
    model.eval()
    results = {}
    for sigma in sigmas:
        correct = 0
        total = 0
        for batch in loader:
            x, y = batch[0].to(device).float(), batch[1].to(device)
            if x.dtype.is_floating_point and (x.dim() == 4):
                x_n = x + torch.randn_like(x) * sigma
            elif x.dim() == 5:
                # event tensor; flip events with prob = sigma/2
                flip = (torch.rand_like(x.float()) < min(sigma / 2, 0.5))
                x_n = torch.where(flip, 1 - x.clamp(0, 1), x.float())
            else:
                x_n = x + torch.randn_like(x.float()) * sigma
            logits = model(x_n)
            pred = logits.argmax(dim=1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
        results[float(sigma)] = correct / max(total, 1)
    return results


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def wilcoxon_vs_baseline(
    accs_pruned: list[float],
    accs_baseline: list[float],
    alternative: str = "greater",
) -> dict:
    """Paired Wilcoxon signed-rank test between pruned and baseline accuracies
    across seeds. Returns p-value and median difference.
    """
    if len(accs_pruned) != len(accs_baseline):
        raise ValueError("Must have same number of seeds")
    diffs = np.array(accs_pruned) - np.array(accs_baseline)
    if np.allclose(diffs, 0):
        return {
            "p_value": 1.0,
            "median_diff": 0.0,
            "n_seeds": len(diffs),
            "alternative": alternative,
        }
    try:
        stat = stats.wilcoxon(accs_pruned, accs_baseline, alternative=alternative)
        p = float(stat.pvalue)
    except ValueError:
        p = 1.0
    return {
        "p_value": p,
        "median_diff": float(np.median(diffs)),
        "n_seeds": len(diffs),
        "alternative": alternative,
    }


def bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Bonferroni correction over a family of m tests."""
    m = len(p_values)
    return [min(p * m, 1.0) for p in p_values]
