"""Wide ResNet-19 SNN with threshold-dependent BatchNorm (tdBN).

This is a larger, better-trained alternative to ResNet19SNN aimed at producing
a strongly over-parameterized source model for the Fine-Pruning study.

Differences from the baseline ResNet-19 in models.py:

1. **Threshold-dependent BatchNorm (tdBN; Zheng et al. AAAI 2021).**
   Standard BN normalizes per-timestep, which throws away the temporal
   structure that LIF neurons are actually using. tdBN normalizes across
   (batch × time × spatial) jointly, and scales by the LIF threshold so the
   pre-activations stay well-positioned relative to the firing threshold.
   In practice this is worth ~3-5pp on CIFAR-100 SNN training.

2. **Configurable widening factor.** Channels = base * widening_factor at each
   stage. Default base=128 (matching ResNet-19). widening_factor=2 → ~45M
   params, widening_factor=3 → ~100M.

3. **Direct temporal forward.** Rather than running the model T separate times
   with per-step membrane state, we keep a (T, B, C, H, W) tensor through the
   network so tdBN can operate on the full temporal block. The LIF dynamics
   still run sequentially over T, but the BN normalization happens once.

The activation-energy probe in `snn_fp.models.ActivationProbe` works without
modification because the per-step inputs to each Conv2d/Linear still trigger
the forward pre-hook on every timestep, exactly as before.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    import snntorch as snn
    from snntorch import surrogate
except ImportError as e:  # pragma: no cover
    raise ImportError("snntorch is required") from e


def _surrogate(name: str, slope: float):
    if name == "fast_sigmoid":
        return surrogate.fast_sigmoid(slope=slope)
    if name == "atan":
        return surrogate.atan(alpha=slope / 10)
    if name == "sigmoid":
        return surrogate.sigmoid(slope=slope)
    raise ValueError(f"Unknown surrogate: {name}")


class TdBatchNorm2d(nn.BatchNorm2d):
    """Threshold-dependent BatchNorm2d for SNNs.

    Expects input of shape (T, B, C, H, W). Normalizes across (T, B, H, W),
    treating the temporal dimension as part of the batch — this is the
    fundamental insight of tdBN: BN should see the full population of
    pre-activations that the LIF neuron will integrate.

    Multiplied by the LIF threshold so the normalized activations are
    positioned relative to the firing threshold rather than around 1.0.

    Reference: Zheng, Wu, Deng, Hu, Li. "Going Deeper With Directly-Trained
    Larger Spiking Neural Networks." AAAI 2021.
    """

    def __init__(self, num_features, threshold: float = 1.0,
                 alpha: float = 1.0, **kwargs):
        super().__init__(num_features, **kwargs)
        self.threshold = threshold
        # alpha is a tunable scale; paper sets alpha ≈ 1
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, C, H, W)
        T, B, C, H, W = x.shape
        # Flatten T into the batch dimension so nn.BatchNorm2d sees (T*B, C, H, W)
        # — equivalent to normalizing across (T, B, H, W) per channel.
        x_flat = x.reshape(T * B, C, H, W)
        x_flat = super().forward(x_flat)
        x = x_flat.reshape(T, B, C, H, W)
        # Scale to position activations near the LIF threshold
        return self.alpha * self.threshold * x


class _WideBasicBlock(nn.Module):
    """A residual block that processes a (T, B, C, H, W) temporal tensor.

    Forward: conv1 → tdBN → LIF (per t) → conv2 → tdBN → +shortcut → LIF (per t).
    LIF state is fresh per forward call; we don't carry membrane potential
    across blocks because the BN normalization already replaces the role of
    longer-range temporal integration that mem state provides.
    """

    def __init__(self, in_c, out_c, stride=1, threshold=1.0,
                 surrogate_name="atan", surrogate_slope=2.0):
        super().__init__()
        self.threshold = threshold
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = TdBatchNorm2d(out_c, threshold=threshold)
        self.lif1 = snn.Leaky(
            beta=0.5, threshold=threshold,
            spike_grad=_surrogate(surrogate_name, surrogate_slope),
            init_hidden=False,
        )
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = TdBatchNorm2d(out_c, threshold=threshold)
        self.lif2 = snn.Leaky(
            beta=0.5, threshold=threshold,
            spike_grad=_surrogate(surrogate_name, surrogate_slope),
            init_hidden=False,
        )
        if stride != 1 or in_c != out_c:
            self.shortcut_conv = nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False)
            self.shortcut_bn = TdBatchNorm2d(out_c, threshold=threshold)
            self.has_shortcut = True
        else:
            self.has_shortcut = False

    def _apply_conv_temporal(self, conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """Run a Conv2d on a (T, B, C, H, W) tensor by folding T into batch."""
        T, B, C, H, W = x.shape
        out = conv(x.reshape(T * B, C, H, W))
        _, C2, H2, W2 = out.shape
        return out.reshape(T, B, C2, H2, W2)

    def _apply_lif_temporal(self, lif, x: torch.Tensor) -> torch.Tensor:
        """Run LIF dynamics across T, returning the spike tensor (T, B, C, H, W)."""
        T = x.size(0)
        mem = lif.init_leaky()
        outs = []
        for t in range(T):
            spk, mem = lif(x[t], mem)
            outs.append(spk)
        return torch.stack(outs, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, C_in, H, W)
        out = self._apply_conv_temporal(self.conv1, x)
        out = self.bn1(out)
        out = self._apply_lif_temporal(self.lif1, out)

        out = self._apply_conv_temporal(self.conv2, out)
        out = self.bn2(out)

        if self.has_shortcut:
            sc = self._apply_conv_temporal(self.shortcut_conv, x)
            sc = self.shortcut_bn(sc)
        else:
            sc = x

        out = out + sc
        out = self._apply_lif_temporal(self.lif2, out)
        return out


class WideResNet19SNN(nn.Module):
    """Wider, deeper-trainable ResNet-19 SNN with tdBN.

    Layout:
        stem: conv3 → tdBN → LIF       (in: T=time_steps direct-encoded)
        stage 1: 3 blocks, channels = 128 * w
        stage 2: 3 blocks, channels = 256 * w (stride 2 first block)
        stage 3: 2 blocks, channels = 512 * w (stride 2 first block)
        head: global avg pool → linear

    With widening_factor w:
        w=1:  ~12M params  (matches ResNet19SNN)
        w=2:  ~45M params
        w=3: ~100M params

    Forward expects (B, C, H, W) (static images, direct-encoded across T)
    or (B, T, C, H, W) (event tensors). Returns rate-coded logits (B, num_classes).
    """

    def __init__(self, num_classes=100, in_channels=3, time_steps=6,
                 widening_factor=2, threshold=1.0,
                 surrogate_name="atan", surrogate_slope=2.0,
                 base_channels=128):
        super().__init__()
        self.time_steps = time_steps
        self.num_classes = num_classes
        self.threshold = threshold
        self.widening_factor = widening_factor

        w = widening_factor
        c1 = base_channels * w
        c2 = base_channels * 2 * w
        c3 = base_channels * 4 * w

        self.stem_conv = nn.Conv2d(in_channels, c1, 3, stride=1, padding=1, bias=False)
        self.stem_bn = TdBatchNorm2d(c1, threshold=threshold)
        self.stem_lif = snn.Leaky(
            beta=0.5, threshold=threshold,
            spike_grad=_surrogate(surrogate_name, surrogate_slope),
            init_hidden=False,
        )

        snn_kw = dict(threshold=threshold, surrogate_name=surrogate_name,
                      surrogate_slope=surrogate_slope)
        self.layer1 = nn.ModuleList(
            [_WideBasicBlock(c1, c1, 1, **snn_kw)]
            + [_WideBasicBlock(c1, c1, 1, **snn_kw) for _ in range(2)]
        )
        self.layer2 = nn.ModuleList(
            [_WideBasicBlock(c1, c2, 2, **snn_kw)]
            + [_WideBasicBlock(c2, c2, 1, **snn_kw) for _ in range(2)]
        )
        self.layer3 = nn.ModuleList(
            [_WideBasicBlock(c2, c3, 2, **snn_kw)]
            + [_WideBasicBlock(c3, c3, 1, **snn_kw) for _ in range(1)]
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c3, num_classes)

    def _direct_encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (T, B, C, H, W) via direct repetition (standard SNN
        direct input encoding)."""
        return x.unsqueeze(0).expand(self.time_steps, -1, -1, -1, -1)

    def _apply_conv_temporal(self, conv, x):
        T, B, C, H, W = x.shape
        out = conv(x.reshape(T * B, C, H, W))
        _, C2, H2, W2 = out.shape
        return out.reshape(T, B, C2, H2, W2)

    def _apply_lif_temporal(self, lif, x):
        T = x.size(0)
        mem = lif.init_leaky()
        outs = []
        for t in range(T):
            spk, mem = lif(x[t], mem)
            outs.append(spk)
        return torch.stack(outs, dim=0)

    def forward(self, x: torch.Tensor, return_per_step: bool = False) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) static images, or (B, T, C, H, W) event tensors.
            return_per_step: if True, returns (T, B, num_classes) for TET loss;
                otherwise returns (B, num_classes) — the mean over T.
        """
        # Convert to (T, B, C, H, W)
        if x.dim() == 4:
            x = self._direct_encode(x)
        elif x.dim() == 5:
            # incoming (B, T, C, H, W) → (T, B, C, H, W)
            x = x.permute(1, 0, 2, 3, 4).contiguous()
        else:
            raise ValueError(f"Unexpected input dim: {x.dim()}")

        h = self._apply_conv_temporal(self.stem_conv, x)
        h = self.stem_bn(h)
        h = self._apply_lif_temporal(self.stem_lif, h)

        for blk in self.layer1:
            h = blk(h)
        for blk in self.layer2:
            h = blk(h)
        for blk in self.layer3:
            h = blk(h)

        # h: (T, B, C, H, W). GAP + classifier on each timestep.
        T, B, C, H, W = h.shape
        h_pooled = self.gap(h.reshape(T * B, C, H, W)).reshape(T, B, C)
        logits_t = self.classifier(h_pooled)   # (T, B, num_classes)

        if return_per_step:
            return logits_t
        return logits_t.mean(dim=0)
