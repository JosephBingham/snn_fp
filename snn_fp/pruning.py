"""Pruning algorithms.

Implementations:

- ``fine_prune``  — the algorithm from Bingham, Zonouz & Aran (Patterns 2025),
                    generalized to SNN spike trains as the pre-synaptic signal.
- ``random_prune`` — uniform random mask at the same sparsity. The weakest
                     baseline; included as a sanity floor.
- ``magnitude_prune`` — global weight-magnitude pruning. The strongest
                       data-free baseline.
- ``snip_prune`` — Lee, Ajanthan & Torr (ICLR'19), one-shot saliency from a
                   single labeled gradient step. We adapt to SNNs by using the
                   rate-coded logits.
- ``grasp_prune`` — Wang et al. (ICLR'20), Hessian-aware saliency.

All pruners return a ``dict[str, torch.Tensor]`` of binary masks keyed by the
qualified module name (matching ``snn_fp.models.prunable_layers``). The mask
has the same shape as the weight; ``1`` means keep, ``0`` means prune.

We apply masks via PyTorch's ``torch.nn.utils.prune`` framework so that the
weight is rewritten as ``weight = weight_orig * weight_mask`` and the mask is
preserved across saves/loads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .models import ActivationProbe, prunable_layers


# ---------------------------------------------------------------------------
# Activation-energy estimation (Eq. 1 of the paper, generalized to SNNs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_activation_energy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Run unlabeled target data through ``model`` once, recording each weight's
    activation energy E[w_ij] = |w_ij| * Σ_t Σ_x s_i(x, t).

    Returns a dict {layer_name: energy_tensor_same_shape_as_weight}.

    No gradients are needed — this is the key efficiency property of
    Fine-Pruning, and what makes it viable for on-device deployment.
    """
    model.eval()
    probes: dict[str, ActivationProbe] = {}
    for name, mod in prunable_layers(model):
        probes[name] = ActivationProbe(mod)

    n_done = 0
    iterator = enumerate(loader)
    if verbose:
        iterator = tqdm(iterator, total=len(loader), desc="Activation energy", leave=False)
    for batch_idx, batch in iterator:
        # Handle both (x,) and (x, y) batches transparently
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch
        x = x.to(device, non_blocking=True)
        # Neuromorphic event tensors arrive as (B, T, C, H, W) — pass through.
        # Static images arrive as (B, C, H, W) — the SNN broadcasts over T inside.
        _ = model(x.float())
        n_done += 1
        if max_batches is not None and n_done >= max_batches:
            break

    return {name: probe.close() for name, probe in probes.items()}


# ---------------------------------------------------------------------------
# Mask application
# ---------------------------------------------------------------------------


def apply_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Apply binary masks to the named layers via torch.nn.utils.prune.

    After this call, ``module.weight`` is replaced by a buffer ``weight_orig``
    multiplied by a buffer ``weight_mask``. Subsequent forward passes route
    through the masked weight automatically.
    """
    layer_lookup = dict(prunable_layers(model))
    for name, mask in masks.items():
        if name not in layer_lookup:
            raise KeyError(f"Mask refers to unknown layer: {name}")
        mod = layer_lookup[name]
        # Remove any pre-existing pruning so we can re-apply cleanly
        if hasattr(mod, "weight_orig"):
            torch_prune.remove(mod, "weight")
        torch_prune.custom_from_mask(mod, name="weight", mask=mask.to(mod.weight.device))


def measured_sparsity(model: nn.Module) -> float:
    """Fraction of weights == 0 across all prunable layers (excluding classifier)."""
    n_zero = 0
    n_total = 0
    for _, mod in prunable_layers(model):
        w = mod.weight  # after pruning, this is the masked weight
        n_zero += (w == 0).sum().item()
        n_total += w.numel()
    return n_zero / max(n_total, 1)


# ---------------------------------------------------------------------------
# Fine-Pruning (the paper's algorithm)
# ---------------------------------------------------------------------------


def fine_prune(
    model: nn.Module,
    target_loader: DataLoader,
    sparsity: float,
    device: torch.device,
    scope: str = "global",
    max_batches: int | None = None,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Fine-Pruning (Bingham, Zonouz, Aran 2025).

    Args:
        model: a trained source SNN. Must remain in eval mode.
        target_loader: an *unlabeled* loader over the target distribution. Labels
            are not consumed.
        sparsity: σ ∈ (0, 1) — fraction of weights to prune (lowest activation
            energy). Paper recommends 0.6–0.7 as broadly safe.
        scope: 'global' (pool energies across all prunable layers — paper's
            default) or 'per_layer' (prune σ fraction independently in each).
        max_batches: optional cap on activation-energy pass; useful for very
            large target streams (e.g. ImageNet).

    Returns:
        Masks dict; pass to ``apply_masks``.
    """
    if not 0.0 < sparsity < 1.0:
        raise ValueError(f"sparsity must be in (0, 1), got {sparsity}")

    energies = compute_activation_energy(
        model, target_loader, device=device,
        max_batches=max_batches, verbose=verbose,
    )

    masks: dict[str, torch.Tensor] = {}
    if scope == "global":
        masks = _global_threshold_mask(energies, sparsity)
    elif scope == "per_layer":
        for name, e in energies.items():
            masks[name] = _per_tensor_threshold_mask(e, sparsity)
    else:
        raise ValueError(f"Unknown scope: {scope}")

    return masks


def _global_threshold_mask(scores: dict[str, torch.Tensor], sparsity: float) -> dict[str, torch.Tensor]:
    """Prune the lowest-``sparsity`` fraction across all tensors jointly.

    Uses ``topk`` on the concatenated scores rather than thresholding by value,
    which correctly handles ties (common when many scores are exactly zero in
    deep SNN layers that don't fire on the target stream — those layers should
    be the *first* to be pruned).
    """
    flat = torch.cat([s.flatten() for s in scores.values()])
    n_total = flat.numel()
    n_keep = max(1, int(round((1.0 - sparsity) * n_total)))
    # indices of the top-n_keep scores (ties broken arbitrarily by torch's topk)
    keep_idx = torch.topk(flat, k=n_keep, largest=True).indices
    keep_mask_flat = torch.zeros(n_total, dtype=flat.dtype, device=flat.device)
    keep_mask_flat[keep_idx] = 1.0
    masks = {}
    offset = 0
    for name, s in scores.items():
        n = s.numel()
        masks[name] = keep_mask_flat[offset:offset + n].view_as(s)
        offset += n
    return masks


def _per_tensor_threshold_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    flat = score.flatten()
    n_total = flat.numel()
    n_keep = max(1, int(round((1.0 - sparsity) * n_total)))
    if n_keep >= n_total:
        return torch.ones_like(score)
    keep_idx = torch.topk(flat, k=n_keep, largest=True).indices
    keep_mask_flat = torch.zeros(n_total, dtype=score.dtype, device=score.device)
    keep_mask_flat[keep_idx] = 1.0
    return keep_mask_flat.view_as(score)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_spike_counts(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Accumulate pre-synaptic spike counts per weight WITHOUT multiplying by |w|.

    Returns a dict {layer_name: count_tensor_same_shape_as_weight} where each
    entry is Σ_t Σ_x s_i(x,t), broadcast over the output dimension.

    Note: because spike counts depend only on the pre-synaptic neuron (not on
    the individual weight), all weights from the same pre-synaptic neuron
    receive the same saliency score. This makes spike-count-only pruning
    effectively a neuron-level criterion, in contrast to the weight-level
    criterion in activation-energy pruning.
    """
    model.eval()
    probes: dict[str, ActivationProbe] = {}
    for name, mod in prunable_layers(model):
        probes[name] = ActivationProbe(mod)

    n_done = 0
    iterator = enumerate(loader)
    if verbose:
        iterator = tqdm(iterator, total=len(loader), desc="Spike counts", leave=False)
    for batch_idx, batch in iterator:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        x = x.to(device, non_blocking=True)
        _ = model(x.float())
        n_done += 1
        if max_batches is not None and n_done >= max_batches:
            break

    # Use close_raw() to get raw spike counts without |w| multiplication
    return {name: probe.close_raw() for name, probe in probes.items()}


def spike_count_prune(
    model: nn.Module,
    target_loader: DataLoader,
    sparsity: float,
    device: torch.device,
    scope: str = "global",
    max_batches: int | None = None,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Spike-count-only pruning: E[w_ij] = Σ_t Σ_x s_i(x,t) (no |w| factor).

    Ablation condition for the activation-energy criterion. Serves as the
    'spike-count-only' arm of the ablation study comparing:
      - Magnitude-only: |w_ij|                           (magnitude_prune)
      - Spike-count-only: Σ_t s_i(x,t)                  (this function)
      - Activation-energy: |w_ij| * Σ_t s_i(x,t)        (fine_prune)

    Because the spike count is shared across all weights from the same
    pre-synaptic neuron, this criterion is structurally a neuron-level
    selection rule: neurons that rarely fire on the target stream have all
    their outgoing weights pruned together, regardless of weight magnitude.
    """
    if not 0.0 < sparsity < 1.0:
        raise ValueError(f"sparsity must be in (0, 1), got {sparsity}")

    counts = compute_spike_counts(
        model, target_loader, device=device,
        max_batches=max_batches, verbose=verbose,
    )

    if scope == "global":
        return _global_threshold_mask(counts, sparsity)
    elif scope == "per_layer":
        return {name: _per_tensor_threshold_mask(c, sparsity) for name, c in counts.items()}
    else:
        raise ValueError(f"Unknown scope: {scope}")


def layer_retention_stats(
    model: nn.Module,
    masks: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute per-layer weight retention fraction from a mask dict.

    Returns {layer_name: fraction_retained} for each prunable layer.
    Useful for diagnosing layer-decapitation effects.
    """
    stats = {}
    for name, mask in masks.items():
        stats[name] = float(mask.sum()) / float(mask.numel())
    return stats
    """Uniform random mask at the same global sparsity."""
    masks = {}
    for name, mod in prunable_layers(model):
        # Generate on CPU then move to the weight's device — torch.rand can't
        # accept a CPU generator while writing to a CUDA tensor.
        prob = torch.rand(mod.weight.shape, generator=generator)
        mask = (prob >= sparsity).to(mod.weight.dtype)
        masks[name] = mask.to(mod.weight.device)
    return masks


def magnitude_prune(model: nn.Module, sparsity: float, scope: str = "global") -> dict[str, torch.Tensor]:
    """Global (or per-layer) magnitude pruning — the strongest data-free baseline."""
    scores = {name: mod.weight.detach().abs() for name, mod in prunable_layers(model)}
    if scope == "global":
        return _global_threshold_mask(scores, sparsity)
    return {n: _per_tensor_threshold_mask(s, sparsity) for n, s in scores.items()}


def snip_prune(
    model: nn.Module,
    loader: DataLoader,
    sparsity: float,
    device: torch.device,
    loss_fn: nn.Module | None = None,
    max_batches: int | None = 4,
) -> dict[str, torch.Tensor]:
    """SNIP (Lee, Ajanthan, Torr — ICLR'19): saliency = |w * ∂L/∂w| on a
    single labeled batch. Note SNIP USES labels, unlike Fine-Pruning — we
    include it as an upper-bound style baseline.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    model.eval()
    # Zero existing grads
    model.zero_grad()
    scores = {name: torch.zeros_like(mod.weight) for name, mod in prunable_layers(model)}

    iterator = enumerate(loader)
    for batch_idx, batch in iterator:
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError("SNIP requires a labeled loader")
        x, y = batch[0].to(device).float(), batch[1].to(device)
        model.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        for name, mod in prunable_layers(model):
            if mod.weight.grad is not None:
                scores[name] += (mod.weight.detach() * mod.weight.grad.detach()).abs()
        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    return _global_threshold_mask(scores, sparsity)


def grasp_prune(
    model: nn.Module,
    loader: DataLoader,
    sparsity: float,
    device: torch.device,
    loss_fn: nn.Module | None = None,
    max_batches: int | None = 4,
) -> dict[str, torch.Tensor]:
    """GraSP (Wang et al. — ICLR'20): saliency = -w ⊙ (H g), the second-order
    extension of SNIP. We approximate the Hessian-vector product by a finite
    difference of gradients along ``g``."""
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    model.eval()

    # First pass: get g = ∇L w.r.t. weights, averaged across max_batches
    grads_first = {name: torch.zeros_like(mod.weight) for name, mod in prunable_layers(model)}
    n_batches = 0
    for batch_idx, batch in enumerate(loader):
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError("GraSP requires a labeled loader")
        x, y = batch[0].to(device).float(), batch[1].to(device)
        model.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        for name, mod in prunable_layers(model):
            if mod.weight.grad is not None:
                grads_first[name] += mod.weight.grad.detach()
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break
    for name in grads_first:
        grads_first[name] /= n_batches

    # Second pass: gradient at perturbed weights to estimate Hg
    eps = 1e-3
    for name, mod in prunable_layers(model):
        mod.weight.data.add_(eps * grads_first[name])

    grads_second = {name: torch.zeros_like(mod.weight) for name, mod in prunable_layers(model)}
    n_batches = 0
    for batch_idx, batch in enumerate(loader):
        x, y = batch[0].to(device).float(), batch[1].to(device)
        model.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        for name, mod in prunable_layers(model):
            if mod.weight.grad is not None:
                grads_second[name] += mod.weight.grad.detach()
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break
    for name in grads_second:
        grads_second[name] /= n_batches

    # Undo perturbation
    for name, mod in prunable_layers(model):
        mod.weight.data.sub_(eps * grads_first[name])

    # Hg ≈ (g(w+εg) - g(w)) / ε; score = -w ⊙ Hg
    scores = {}
    for name, mod in prunable_layers(model):
        Hg = (grads_second[name] - grads_first[name]) / eps
        scores[name] = -(mod.weight.detach() * Hg)

    return _global_threshold_mask(scores, sparsity)


# ---------------------------------------------------------------------------
# Unsupervised BatchNorm recalibration (essential for SNN Fine-Pruning at high σ)
# ---------------------------------------------------------------------------


@torch.no_grad()
def recalibrate_bn(model: nn.Module, loader: DataLoader, device: torch.device,
                   n_batches: int | None = None) -> None:
    """Unsupervised BN running-statistics recalibration on the target stream.

    After pruning, the activation distributions feeding each BN layer have
    shifted. The source model's stored running mean/var no longer match the
    pruned forward pass, which is especially harmful for SNNs because the
    LIF firing threshold is fixed — BN drift moves the membrane potential
    away from it and silences neurons.

    This pass uses no labels: BN layers are temporarily set to train() mode
    with reset running stats, then unlabeled target batches are forwarded
    through the model. Everything outside BN stays in eval(). The protocol
    therefore remains fully unsupervised, preserving the Fine-Pruning premise.

    Empirically, this recovers 10-25pp at σ ≥ 0.5 on SNN models. Below σ=0.3
    it can hurt (small-sample noise > genuine drift), so prefer to enable
    only when applying high-sparsity pruning.
    """
    bn_modules = [m for m in model.modules()
                  if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    if not bn_modules:
        return
    for m in bn_modules:
        m.train()
        m.reset_running_stats()
    seen = 0
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        x = x.to(device).float()
        _ = model(x)
        seen += 1
        if n_batches is not None and seen >= n_batches:
            break
    for m in bn_modules:
        m.eval()
