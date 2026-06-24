"""SNN architectures with activation-energy instrumentation.

We expose a small set of architectures covering the scales reported in the
paper (small VGG → ResNet-50 equivalent). All are built on snnTorch with the
Leaky integrate-and-fire (LIF) neuron and direct or Poisson input encoding.

Each "prunable" layer (Conv2d / Linear) is wrapped so that during a single
forward pass we can record the per-weight activation energy:

    E[w_ij] = |w_ij| * Σ_t Σ_x s_i(x, t)

where s_i is the pre-synaptic spike. This matches Equation 1 of Bingham et al.
(Patterns 2025) generalized from real-valued activations to spike trains.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

try:
    import snntorch as snn
    from snntorch import surrogate
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "snntorch is required. Install with `pip install snntorch`."
    ) from e


# ---------------------------------------------------------------------------
# Activation-energy tracking
# ---------------------------------------------------------------------------


class ActivationProbe:
    """Attach to a single Linear / Conv2d to accumulate Σ_t Σ_x |input| per weight.

    For Conv2d we use the "unfolded" trick: each spatial location of every input
    sample is a separate vector dotted with the kernel, so the per-weight energy
    is the sum over those vectors of (input_patch ⊗ output_position_indicator).
    Concretely, we accumulate the per-element |input| absolute value summed over
    batch and spatial dims, which gives us the energy contribution to each kernel
    weight after a single ``einsum``/``unfold`` reduction.
    """

    def __init__(self, module: nn.Module) -> None:
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            raise TypeError(f"ActivationProbe only supports Conv2d/Linear, got {type(module)}")
        self.module = module
        # energy has shape == module.weight.shape after we close the probe
        self.energy = torch.zeros_like(module.weight, requires_grad=False)
        self.hook = module.register_forward_pre_hook(self._pre_hook)
        self.n_calls = 0

    def _pre_hook(self, module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        (x,) = inputs
        x = x.detach()
        # Pre-synaptic signal: in an SNN this is a spike train ∈ {0,1}, but
        # for the input layer (image pixels) it may be real-valued. We use |x|
        # in both cases, which matches the original Fine-Pruning definition.
        x_abs = x.abs()
        if isinstance(module, nn.Linear):
            # x: (B, in_features). Energy contribution per weight w[out, in]:
            # |w[out, in]| * Σ_b |x[b, in]|  (out dim broadcasts).
            # We accumulate Σ_b |x[b, in]| into a 1D vector and combine with
            # |w| at the very end (in `close`) so memory stays cheap.
            self.energy += x_abs.sum(dim=0).unsqueeze(0).expand_as(self.energy)
        elif isinstance(module, nn.Conv2d):
            # For conv layers we use unfold to enumerate every (batch, h, w)
            # receptive field, then accumulate |patch| into a tensor matching
            # the kernel shape. This is exact (no approximation) and keeps
            # memory at O(C_in * kH * kW) per layer.
            kh, kw = module.kernel_size
            patches = nn.functional.unfold(
                x_abs,
                kernel_size=(kh, kw),
                dilation=module.dilation,
                padding=module.padding,
                stride=module.stride,
            )  # (B, C_in*kH*kW, L)
            # Sum over batch and spatial positions
            patch_sum = patches.sum(dim=(0, 2))                            # (C_in*kH*kW,)
            c_in_per_group = module.in_channels // module.groups
            patch_sum = patch_sum.view(c_in_per_group, kh, kw)             # (C_in/G, kH, kW)
            # Broadcast over output channels:
            self.energy += patch_sum.unsqueeze(0).expand_as(self.energy)
        self.n_calls += 1

    def close(self) -> torch.Tensor:
        """Finalize: multiply by |w| and detach the hook.
        Returns E[w_ij] = |w_ij| * Σ_t Σ_x s_i(x,t)  (activation energy).
        """
        self.hook.remove()
        with torch.no_grad():
            self.energy.mul_(self.module.weight.detach().abs())
        return self.energy

    def close_raw(self) -> torch.Tensor:
        """Finalize WITHOUT multiplying by |w|.
        Returns spike-count-only saliency: Σ_t Σ_x s_i(x,t) broadcast to
        weight shape. All weights from the same pre-synaptic neuron receive
        the same score; this is effectively a neuron-level criterion.
        """
        self.hook.remove()
        return self.energy.detach()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _surrogate(name: str, slope: float):
    if name == "fast_sigmoid":
        return surrogate.fast_sigmoid(slope=slope)
    if name == "atan":
        return surrogate.atan(alpha=slope / 10)
    if name == "sigmoid":
        return surrogate.sigmoid(slope=slope)
    raise ValueError(f"Unknown surrogate: {name}")


class LIFConv(nn.Module):
    """Conv2d → BN → LIF block."""

    def __init__(self, in_c, out_c, k=3, s=1, p=1, beta=0.5, threshold=1.0,
                 surrogate_name="fast_sigmoid", surrogate_slope=25.0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.lif = snn.Leaky(
            beta=beta, threshold=threshold,
            spike_grad=_surrogate(surrogate_name, surrogate_slope),
            init_hidden=False,
        )

    def init_state(self):
        return self.lif.init_leaky()

    def forward(self, x, mem):
        cur = self.bn(self.conv(x))
        spk, mem = self.lif(cur, mem)
        return spk, mem


class LIFLinear(nn.Module):
    def __init__(self, in_f, out_f, beta=0.5, threshold=1.0,
                 surrogate_name="fast_sigmoid", surrogate_slope=25.0):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=True)
        self.lif = snn.Leaky(
            beta=beta, threshold=threshold,
            spike_grad=_surrogate(surrogate_name, surrogate_slope),
            init_hidden=False,
        )

    def init_state(self):
        return self.lif.init_leaky()

    def forward(self, x, mem):
        cur = self.fc(x)
        spk, mem = self.lif(cur, mem)
        return spk, mem


# ---------------------------------------------------------------------------
# VGG-SNN (CIFAR-10/100 scale)
# ---------------------------------------------------------------------------


class VGGSNN(nn.Module):
    """VGG-style SNN for CIFAR-*.

    With ``widening_factor=1`` this is the standard 5.7M-param model.
    With ``widening_factor=4`` channels are [256,256,M,512,512,M,1024,1024,M,
    2048,2048,M,2048,2048,M] → ~88M params, clearly over-parameterised for
    CIFAR-100 (180× the training-set size), giving Fine-Pruning plenty of
    slack to work with.
    """

    _base_cfg = [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]

    def __init__(self, num_classes: int = 100, in_channels: int = 3,
                 time_steps: int = 4, snn_cfg=None, widening_factor: int = 1):
        super().__init__()
        snn_cfg = snn_cfg or {}
        self.time_steps = time_steps
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.widening_factor = widening_factor

        w = widening_factor
        cfg = [v * w if isinstance(v, int) else v for v in self._base_cfg]
        final_channels = [v for v in cfg if isinstance(v, int)][-1]

        feats = []
        c = in_channels
        for v in cfg:
            if v == "M":
                feats.append(nn.AvgPool2d(2))
            else:
                feats.append(LIFConv(c, v, **snn_cfg))
                c = v
        self.features = nn.ModuleList(feats)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(final_channels, num_classes, bias=True)

    def forward(self, x: torch.Tensor,
                return_per_step: bool = False) -> torch.Tensor:
        """x: (B, C, H, W). Returns rate-coded logits (B, num_classes),
        or (T, B, num_classes) if return_per_step=True (for TET loss)."""
        mems = [m.init_state() if isinstance(m, LIFConv) else None
                for m in self.features]

        step_logits = []
        for t in range(self.time_steps):
            h = x
            for i, m in enumerate(self.features):
                if isinstance(m, LIFConv):
                    h, mems[i] = m(h, mems[i])
                else:
                    h = m(h)
            h = self.gap(h).flatten(1)
            step_logits.append(self.classifier(h))

        stacked = torch.stack(step_logits, dim=0)   # (T, B, K)
        if return_per_step:
            return stacked
        return stacked.mean(dim=0)


# ---------------------------------------------------------------------------
# ResNet-19 SNN (Tiny-ImageNet / ImageNet)
# ---------------------------------------------------------------------------


class SpikingBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_c, out_c, stride=1, **snn_cfg):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.lif1 = snn.Leaky(
            beta=snn_cfg.get("beta", 0.5),
            threshold=snn_cfg.get("threshold", 1.0),
            spike_grad=_surrogate(
                snn_cfg.get("surrogate_name", "fast_sigmoid"),
                snn_cfg.get("surrogate_slope", 25.0),
            ),
            init_hidden=False,
        )
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.lif2 = snn.Leaky(
            beta=snn_cfg.get("beta", 0.5),
            threshold=snn_cfg.get("threshold", 1.0),
            spike_grad=_surrogate(
                snn_cfg.get("surrogate_name", "fast_sigmoid"),
                snn_cfg.get("surrogate_slope", 25.0),
            ),
            init_hidden=False,
        )
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def init_state(self):
        return self.lif1.init_leaky(), self.lif2.init_leaky()

    def forward(self, x, m1, m2):
        out = self.bn1(self.conv1(x))
        spk1, m1 = self.lif1(out, m1)
        out = self.bn2(self.conv2(spk1))
        out = out + self.shortcut(x)
        spk2, m2 = self.lif2(out, m2)
        return spk2, m1, m2


class ResNet19SNN(nn.Module):
    """ResNet-19 SNN (~12M params). Used for Tiny-ImageNet, ImageNet."""

    def __init__(self, num_classes=200, in_channels=3, time_steps=4, snn_cfg=None):
        super().__init__()
        snn_cfg = snn_cfg or {}
        self.time_steps = time_steps
        self.num_classes = num_classes

        self.stem_conv = nn.Conv2d(in_channels, 128, 3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(128)
        self.stem_lif = snn.Leaky(
            beta=snn_cfg.get("beta", 0.5),
            threshold=snn_cfg.get("threshold", 1.0),
            spike_grad=_surrogate(
                snn_cfg.get("surrogate_name", "fast_sigmoid"),
                snn_cfg.get("surrogate_slope", 25.0),
            ),
            init_hidden=False,
        )

        # 3 stages, channels 128/256/512, blocks (3, 3, 2)
        self.layer1 = self._make_layer(128, 128, 3, stride=1, snn_cfg=snn_cfg)
        self.layer2 = self._make_layer(128, 256, 3, stride=2, snn_cfg=snn_cfg)
        self.layer3 = self._make_layer(256, 512, 2, stride=2, snn_cfg=snn_cfg)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, in_c, out_c, blocks, stride, snn_cfg):
        layers = [SpikingBasicBlock(in_c, out_c, stride, **snn_cfg)]
        for _ in range(blocks - 1):
            layers.append(SpikingBasicBlock(out_c, out_c, 1, **snn_cfg))
        return nn.ModuleList(layers)

    def forward(self, x, return_per_step: bool = False):
        # init states
        stem_m = self.stem_lif.init_leaky()
        layer_states = [[blk.init_state() for blk in stage]
                        for stage in (self.layer1, self.layer2, self.layer3)]

        step_logits = []
        for t in range(self.time_steps):
            h = self.stem_bn(self.stem_conv(x))
            h, stem_m = self.stem_lif(h, stem_m)
            for s_idx, stage in enumerate((self.layer1, self.layer2, self.layer3)):
                for b_idx, blk in enumerate(stage):
                    m1, m2 = layer_states[s_idx][b_idx]
                    h, m1, m2 = blk(h, m1, m2)
                    layer_states[s_idx][b_idx] = (m1, m2)
            h = self.gap(h).flatten(1)
            step_logits.append(self.classifier(h))

        stacked = torch.stack(step_logits, dim=0)   # (T, B, K)
        if return_per_step:
            return stacked
        return stacked.mean(dim=0)


# ---------------------------------------------------------------------------
# SCNN (lightweight, for N-MNIST / DVS-Gesture)
# ---------------------------------------------------------------------------


class SCNN(nn.Module):
    """A small spiking CNN for neuromorphic event streams.
    Designed for inputs of shape (T, C=2, H, W) — the on/off polarity channels
    of frame-binned event data (Tonic's default representation).
    """

    def __init__(self, num_classes=10, in_channels=2, time_steps=20, snn_cfg=None,
                 input_size=34):
        super().__init__()
        snn_cfg = snn_cfg or {}
        self.time_steps = time_steps

        self.l1 = LIFConv(in_channels, 32, k=3, s=1, p=1, **snn_cfg)
        self.p1 = nn.AvgPool2d(2)
        self.l2 = LIFConv(32, 64, k=3, s=1, p=1, **snn_cfg)
        self.p2 = nn.AvgPool2d(2)
        self.l3 = LIFConv(64, 128, k=3, s=1, p=1, **snn_cfg)
        self.p3 = nn.AvgPool2d(2)
        feat_size = (input_size // 8)  # three pool/2 layers
        self.flatten_dim = 128 * feat_size * feat_size
        self.fc1 = LIFLinear(self.flatten_dim, 256, **snn_cfg)
        self.fc_out = nn.Linear(256, num_classes)

    def forward(self, x, return_per_step: bool = False):
        """x: (B, T, C, H, W) — frame-binned event tensor."""
        # If a static image was passed as (B, C, H, W), broadcast over T:
        if x.dim() == 4:
            x = x.unsqueeze(1).expand(-1, self.time_steps, -1, -1, -1)
        T = x.size(1)
        m1 = self.l1.init_state()
        m2 = self.l2.init_state()
        m3 = self.l3.init_state()
        mfc = self.fc1.init_state()
        step_logits = []
        for t in range(T):
            h = x[:, t]
            h, m1 = self.l1(h, m1); h = self.p1(h)
            h, m2 = self.l2(h, m2); h = self.p2(h)
            h, m3 = self.l3(h, m3); h = self.p3(h)
            h = h.flatten(1)
            h, mfc = self.fc1(h, mfc)
            step_logits.append(self.fc_out(h))

        stacked = torch.stack(step_logits, dim=0)   # (T, B, K)
        if return_per_step:
            return stacked
        return stacked.mean(dim=0)


# ---------------------------------------------------------------------------
# Factory + prunable-layer helpers
# ---------------------------------------------------------------------------


def build_model(arch: str, num_classes: int, in_channels: int, time_steps: int,
                snn_cfg: dict, input_size: int | None = None,
                widening_factor: int = 2) -> nn.Module:
    snn_kwargs = dict(
        beta=snn_cfg.get("beta", 0.5),
        threshold=snn_cfg.get("threshold", 1.0),
        surrogate_name=snn_cfg.get("surrogate", "fast_sigmoid"),
        surrogate_slope=snn_cfg.get("surrogate_slope", 25.0),
    )
    if arch == "vggsnn":
        return VGGSNN(num_classes, in_channels, time_steps, snn_kwargs,
                      widening_factor=1)
    if arch == "wide_vggsnn":
        return VGGSNN(num_classes, in_channels, time_steps, snn_kwargs,
                      widening_factor=widening_factor)
    if arch == "resnet19_snn":
        return ResNet19SNN(num_classes, in_channels, time_steps, snn_kwargs)
    if arch == "wide_resnet19_snn":
        # Imported lazily to keep the base module import light
        from .models_wide import WideResNet19SNN
        return WideResNet19SNN(
            num_classes=num_classes,
            in_channels=in_channels,
            time_steps=time_steps,
            widening_factor=widening_factor,
            threshold=snn_cfg.get("threshold", 1.0),
            surrogate_name=snn_cfg.get("surrogate", "atan"),
            surrogate_slope=snn_cfg.get("surrogate_slope", 2.0),
        )
    if arch == "scnn":
        return SCNN(num_classes, in_channels, time_steps, snn_kwargs,
                    input_size=input_size if input_size is not None else 34)
    raise ValueError(f"Unknown architecture: {arch}")


def prunable_layers(model: nn.Module) -> Iterable[tuple[str, nn.Module]]:
    """Yield (qualified_name, module) for every Conv2d / Linear in the model
    *except* the final classifier layer.

    Following the standard convention in the pruning literature (and matching
    Bingham et al.'s description of pruning the body of the model), we do not
    prune the output layer. This avoids degenerate cases where a target subset
    has a class with no surviving output weights.
    """
    last_linear_name = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last_linear_name = name

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)) and name != last_linear_name:
            yield name, mod
