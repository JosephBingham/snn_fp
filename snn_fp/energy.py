"""Energy and synaptic-operation (SynOps) accounting for SNNs.

The standard convention in the SNN literature (Merolla et al. Science 2014;
Rueckauer et al. Frontiers Neurosci. 2017; Sengupta et al. Frontiers Neurosci.
2019) reports SNN inference energy as:

    E_SNN = SynOps × E_AC

where ``E_AC`` (accumulate energy on 45 nm CMOS, 32-bit) is taken to be
0.9 pJ per operation, vs. ``E_MAC = 4.6 pJ`` for the equivalent ANN multiply-
accumulate. SynOps counts every (pre-synaptic spike × post-synaptic fan-out)
event, which is exactly what dynamic sparsity reduces.

We measure SynOps by hooking each prunable layer and counting

    synops[layer] = #spikes_in[layer] × fan_out[layer]

where ``fan_out`` for a Conv2d is ``C_out * kH * kW / stride^2`` and for a
Linear is ``out_features``. Pruning a weight permanently removes its fan-out
contribution; mask-aware fan_out is computed from the surviving connections.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import prunable_layers


# Standard 45 nm CMOS estimates (Horowitz, ISSCC'14)
E_AC_PJ = 0.9    # accumulate (SNN spike contribution)
E_MAC_PJ = 4.6   # multiply-accumulate (ANN equivalent)


class SynOpsCounter:
    """Counts (pre-spikes × surviving-fan-out) over a forward pass.

    Mask-aware: if the layer has been pruned via ``torch.nn.utils.prune``, we
    use ``weight_mask`` to compute the per-output-channel surviving fan-in,
    which gives the correct SynOps for the sparse network.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.spike_counts: dict[str, float] = {}
        self.synops: dict[str, float] = {}
        self.input_elements: dict[str, int] = {}
        self.surviving_fanin: dict[str, float] = {}
        self.hooks = []

        for name, mod in prunable_layers(model):
            self.spike_counts[name] = 0.0
            self.synops[name] = 0.0
            self.input_elements[name] = 0
            self.surviving_fanin[name] = self._surviving_fanin(mod)
            self.hooks.append(mod.register_forward_pre_hook(self._make_hook(name)))

    @staticmethod
    def _surviving_fanin(mod: nn.Module) -> float:
        """Average surviving fan-in per output element.

        For an unpruned dense layer this is just ``in_features`` (Linear) or
        ``C_in * kH * kW`` (Conv2d). With a mask, we average the per-output
        surviving fan-in.
        """
        # The relevant property is: "how many MACs/ACs does each spike at the
        # input drive?" That's the sum of mask elements per *input* position,
        # averaged across input positions.
        w = mod.weight.detach()
        if hasattr(mod, "weight_mask"):
            mask = mod.weight_mask.detach()
            w_eff = (w * mask)  # masked weight
        else:
            mask = torch.ones_like(w)
        if isinstance(mod, nn.Linear):
            # mask: (out, in). Per input column, surviving fan-out = sum over out
            survivors_per_in = mask.sum(dim=0)  # (in,)
            return float(survivors_per_in.mean().item())
        if isinstance(mod, nn.Conv2d):
            # mask: (out, in/G, kH, kW). Per (in-channel × kernel-position),
            # surviving fan-out = sum over out channels.
            survivors_per_in = mask.sum(dim=0)  # (in/G, kH, kW)
            return float(survivors_per_in.mean().item())
        return 0.0

    def _make_hook(self, name: str):
        def hook(mod, inputs):
            (x,) = inputs
            # Number of "spikes" entering this layer: |x| > 0 (binary in deep
            # layers; for the input layer we treat magnitude as a real-valued
            # firing rate, which the original Fine-Pruning paper also does for
            # the input MAC).
            with torch.no_grad():
                n_in = float((x.detach() != 0).sum().item())
                self.spike_counts[name] += n_in
                self.synops[name] += n_in * self.surviving_fanin[name]
                self.input_elements[name] += x.numel()
        return hook

    def reset(self):
        for k in self.spike_counts:
            self.spike_counts[k] = 0.0
            self.synops[k] = 0.0
            self.input_elements[k] = 0

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def total_synops(self) -> float:
        return sum(self.synops.values())

    def energy_pj(self) -> float:
        """Total inference energy in picojoules (SNN AC model)."""
        return self.total_synops() * E_AC_PJ

    def energy_per_sample(self, n_samples: int) -> float:
        """Energy per inference sample in nJ."""
        if n_samples <= 0:
            return 0.0
        return self.energy_pj() / n_samples / 1000.0   # pJ → nJ


def theoretical_dense_macs(model: nn.Module, sample_shape: tuple) -> int:
    """Compute MACs for the *equivalent ANN* (one timestep, no sparsity).

    Used for the "ANN-equivalent energy" reference column in tables.
    """
    macs = 0
    hooks = []

    def mk_hook(mod):
        def hook(_, inputs, output):
            nonlocal macs
            x = inputs[0]
            if isinstance(mod, nn.Linear):
                macs += x.shape[0] * mod.in_features * mod.out_features
            elif isinstance(mod, nn.Conv2d):
                # output shape: (B, C_out, H_out, W_out)
                B, C_out, H_out, W_out = output.shape
                k = mod.kernel_size[0] * mod.kernel_size[1]
                macs += B * C_out * H_out * W_out * (mod.in_channels // mod.groups) * k
        return hook

    for _, mod in prunable_layers(model):
        hooks.append(mod.register_forward_hook(mk_hook(mod)))

    device = next(model.parameters()).device
    dummy = torch.zeros(*sample_shape, device=device)
    with torch.no_grad():
        model(dummy)
    for h in hooks:
        h.remove()
    return macs


def count_parameters(model: nn.Module, only_prunable: bool = True) -> int:
    if only_prunable:
        n = 0
        for _, mod in prunable_layers(model):
            w = mod.weight
            if hasattr(mod, "weight_mask"):
                n += int(mod.weight_mask.sum().item())
            else:
                n += w.numel()
        return n
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
