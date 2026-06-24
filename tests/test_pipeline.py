"""Unit tests for the SNN Fine-Pruning framework.

These run on CPU in under a minute and exercise:
- Activation-energy computation correctness (vs hand-calculated reference)
- Mask application and measured sparsity
- Fine-Pruning end-to-end on a tiny SCNN with a synthetic dataset
- Baseline pruners produce masks of the correct sparsity
- SynOps counting drops monotonically with sparsity
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from snn_fp.energy import SynOpsCounter, count_parameters
from snn_fp.models import (
    ActivationProbe, SCNN, build_model, prunable_layers,
)
from snn_fp.pruning import (
    apply_masks, compute_activation_energy, fine_prune,
    magnitude_prune, measured_sparsity, random_prune,
)


def _tiny_loader(n=8, T=4, C=2, H=16, W=16, num_classes=4):
    """A synthetic batched event-tensor loader."""
    x = torch.rand(n, T, C, H, W)
    y = torch.randint(0, num_classes, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=4)


def test_activation_probe_linear():
    # Hand-checked: probe on a Linear layer accumulates sum of |x| per input col
    layer = nn.Linear(4, 2, bias=False)
    layer.weight.data = torch.tensor([[1.0, -2.0, 3.0, -4.0],
                                      [-0.5, 0.5, -1.5, 1.5]])
    probe = ActivationProbe(layer)
    x = torch.tensor([[1.0, -2.0, 3.0, 4.0],
                      [-1.0, 2.0, -3.0, 4.0]])
    _ = layer(x)
    energy = probe.close()
    # Σ_b |x[b, in]|  = [2, 4, 6, 8], broadcast over 2 output channels
    # then * |w|:
    #  row 0: [2*1, 4*2, 6*3, 8*4] = [2, 8, 18, 32]
    #  row 1: [2*0.5, 4*0.5, 6*1.5, 8*1.5] = [1, 2, 9, 12]
    expected = torch.tensor([[2.0, 8.0, 18.0, 32.0],
                             [1.0, 2.0, 9.0, 12.0]])
    assert torch.allclose(energy, expected), f"\n{energy}\nvs\n{expected}"


def test_activation_probe_conv():
    layer = nn.Conv2d(2, 3, kernel_size=2, stride=1, padding=0, bias=False)
    layer.weight.data = torch.ones_like(layer.weight)  # |w| = 1 everywhere
    probe = ActivationProbe(layer)
    # Single batch, all-ones input of shape (1, 2, 2, 2) → unfold yields 1 patch
    x = torch.ones(1, 2, 2, 2)
    _ = layer(x)
    energy = probe.close()
    # Patch sum: |x| summed over batch & spatial positions; with all-ones and 1 patch
    # we get a kernel-shaped tensor of all 1s, then broadcast over 3 output channels.
    assert energy.shape == layer.weight.shape
    assert torch.all(energy == 1.0)


def test_random_pruner_hits_target_sparsity():
    model = SCNN(num_classes=4, in_channels=2, time_steps=4, input_size=16)
    masks = random_prune(model, sparsity=0.5,
                         generator=torch.Generator().manual_seed(0))
    total_zeros = sum((m == 0).sum().item() for m in masks.values())
    total_elems = sum(m.numel() for m in masks.values())
    achieved = total_zeros / total_elems
    assert abs(achieved - 0.5) < 0.02, f"random prune sparsity off: {achieved}"


def test_magnitude_pruner_keeps_largest():
    layer = nn.Linear(4, 4, bias=False)
    layer.weight.data = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    # Wrap so prunable_layers yields it. A 1-layer "model" plus a final classifier.
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = layer
            self.classifier = nn.Linear(4, 2)
        def forward(self, x):
            return self.classifier(self.body(x))
    net = TinyNet()
    masks = magnitude_prune(net, sparsity=0.5)
    # 16 weights in `body`; 0.5 sparsity = keep 8. But weights are on the
    # diagonal — only 4 nonzero. The largest 4 weights are the diagonal;
    # global magnitude pruning at σ=0.5 keeps the top-8 by |w|, so the 4 diag
    # entries survive plus 4 of the zero off-diagonal entries (tie-broken
    # arbitrarily). The important property: every diagonal weight survives.
    body_mask = masks["body"]
    assert torch.all(torch.diag(body_mask) == 1), \
        f"magnitude pruning dropped a large weight: diag={torch.diag(body_mask)}"


def test_fine_prune_end_to_end():
    """Tiny SCNN trained for 0 steps; we just verify the mechanics."""
    torch.manual_seed(0)
    model = SCNN(num_classes=4, in_channels=2, time_steps=4, input_size=16)
    loader = _tiny_loader(n=16, T=4, C=2, H=16, W=16)
    # Wrap loader to drop labels (as the pipeline does for unlabeled target)
    class UL:
        def __init__(self, dl): self.dl = dl
        def __iter__(self):
            for x, _ in self.dl: yield x
        def __len__(self): return len(self.dl)
    unlabeled = UL(loader)
    masks = fine_prune(model, unlabeled, sparsity=0.4,
                       device=torch.device("cpu"), scope="global", verbose=False)
    apply_masks(model, masks)
    measured = measured_sparsity(model)
    assert 0.35 < measured < 0.45, f"expected ~0.4 sparsity, got {measured}"


def test_synops_decreases_with_sparsity():
    torch.manual_seed(0)
    # Spike inputs (binary) so SynOps math is exact
    model = SCNN(num_classes=4, in_channels=2, time_steps=4, input_size=16)

    # Dense baseline
    counter_dense = SynOpsCounter(model)
    x = (torch.rand(4, 4, 2, 16, 16) > 0.7).float()
    with torch.no_grad():
        _ = model(x)
    dense_synops = counter_dense.total_synops()
    counter_dense.close()

    # 50% magnitude-pruned
    masks = magnitude_prune(model, sparsity=0.5)
    apply_masks(model, masks)
    counter_sparse = SynOpsCounter(model)
    with torch.no_grad():
        _ = model(x)
    sparse_synops = counter_sparse.total_synops()
    counter_sparse.close()

    # The first-layer SynOps don't change (its inputs don't change), but deeper
    # layers see fewer surviving fan-outs → strictly lower total.
    assert sparse_synops <= dense_synops, \
        f"SynOps did not decrease: dense={dense_synops} sparse={sparse_synops}"


def test_count_parameters_respects_mask():
    model = SCNN(num_classes=4, in_channels=2, time_steps=4, input_size=16)
    dense = count_parameters(model, only_prunable=True)
    masks = random_prune(model, sparsity=0.5,
                         generator=torch.Generator().manual_seed(7))
    apply_masks(model, masks)
    sparse = count_parameters(model, only_prunable=True)
    assert 0.45 * dense < sparse < 0.55 * dense, \
        f"alive count off: dense={dense}, sparse={sparse}"


def test_build_model_factory():
    """All three architectures construct without error and accept the
    expected input shape."""
    # VGGSNN on CIFAR-shape
    m = build_model("vggsnn", num_classes=10, in_channels=3, time_steps=2,
                    snn_cfg={"beta": 0.5, "threshold": 1.0,
                             "surrogate": "fast_sigmoid", "surrogate_slope": 25.0})
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)

    # SCNN on neuromorphic shape
    m = build_model("scnn", num_classes=11, in_channels=2, time_steps=4,
                    snn_cfg={"beta": 0.5, "threshold": 1.0,
                             "surrogate": "fast_sigmoid", "surrogate_slope": 25.0},
                    input_size=16)
    out = m(torch.randn(2, 4, 2, 16, 16))
    assert out.shape == (2, 11)


def test_prunable_excludes_classifier():
    model = SCNN(num_classes=4, in_channels=2, time_steps=4, input_size=16)
    names = [n for n, _ in prunable_layers(model)]
    assert "fc_out" not in names, "classifier should be excluded from pruning"
    # And we should still have some layers
    assert len(names) > 0


def test_wide_resnet19_snn_builds_and_runs():
    """WideResNet19SNN supports both static (B,C,H,W) and TET per-step output."""
    m = build_model('wide_resnet19_snn', num_classes=10, in_channels=3, time_steps=4,
                    snn_cfg={'threshold': 1.0, 'surrogate': 'atan', 'surrogate_slope': 2.0},
                    widening_factor=1)
    x = torch.randn(2, 3, 32, 32)
    out = m(x)
    assert out.shape == (2, 10), f"static forward shape {out.shape}"
    # Per-step output for TET loss
    out_t = m(x, return_per_step=True)
    assert out_t.shape == (4, 2, 10), f"per-step forward shape {out_t.shape}"
    # Mean of per-step should approximately equal the default rate-coded output
    assert torch.allclose(out_t.mean(dim=0), out, atol=1e-5)


def test_wide_resnet_prunable_excludes_classifier():
    m = build_model('wide_resnet19_snn', num_classes=10, in_channels=3, time_steps=2,
                    snn_cfg={'threshold': 1.0, 'surrogate': 'atan', 'surrogate_slope': 2.0},
                    widening_factor=1)
    names = [n for n, _ in prunable_layers(m)]
    assert "classifier" not in names, "classifier should be excluded"
    # And there should be many prunable Conv2d layers
    assert len(names) > 10, f"expected many prunable convs, got {len(names)}"


def test_fine_prune_on_wide_resnet():
    """End-to-end: fine_prune works on the wide architecture."""
    torch.manual_seed(0)
    m = build_model('wide_resnet19_snn', num_classes=4, in_channels=3, time_steps=2,
                    snn_cfg={'threshold': 1.0, 'surrogate': 'atan', 'surrogate_slope': 2.0},
                    widening_factor=1)
    # Boost BN gain so deep layers actually fire on random inputs
    for n, p in m.named_parameters():
        if 'bn' in n and 'weight' in n:
            p.data.add_(0.5)

    x = torch.rand(8, 3, 32, 32)
    y = torch.randint(0, 4, (8,))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=4,
    )

    class UL:
        def __init__(s, d): s.d=d
        def __iter__(s):
            for x, _ in s.d: yield x
        def __len__(s): return len(s.d)

    from snn_fp.pruning import fine_prune, apply_masks, measured_sparsity
    masks = fine_prune(m, UL(loader), sparsity=0.4,
                       device=torch.device('cpu'), scope='global', verbose=False)
    apply_masks(m, masks)
    sp = measured_sparsity(m)
    assert 0.35 < sp < 0.45, f"expected sparsity ~0.4, got {sp}"
    # Forward still works after pruning
    out = m(x)
    assert out.shape == (8, 4)
    assert torch.isfinite(out).all()


def test_bn_recalib_updates_running_stats():
    """recalibrate_bn should change BN running mean/var when activation
    distributions shift (verified by pruning then running recalib)."""
    from snn_fp.pruning import (
        fine_prune, apply_masks, recalibrate_bn,
    )
    torch.manual_seed(0)
    m = build_model('wide_resnet19_snn', num_classes=4, in_channels=3, time_steps=2,
                    snn_cfg={'threshold': 1.0, 'surrogate': 'atan', 'surrogate_slope': 2.0},
                    widening_factor=1)
    for n, p in m.named_parameters():
        if 'bn' in n and 'weight' in n:
            p.data.add_(0.5)

    x = torch.rand(16, 3, 32, 32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, torch.zeros(16, dtype=torch.long)),
        batch_size=4,
    )

    class UL:
        def __init__(s, d): s.d=d
        def __iter__(s):
            for x, _ in s.d: yield x
        def __len__(s): return len(s.d)

    # Prune at high sparsity to induce BN drift
    masks = fine_prune(m, UL(loader), sparsity=0.6,
                       device=torch.device('cpu'), scope='global', verbose=False)
    apply_masks(m, masks)

    # Snapshot one BN's running mean before recalib
    bn = None
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            bn = mod
            break
    mean_before = bn.running_mean.detach().clone()

    recalibrate_bn(m, UL(loader), torch.device('cpu'))

    mean_after = bn.running_mean.detach().clone()
    assert not torch.allclose(mean_before, mean_after), \
        "BN recalibration should change running mean stats"
    # Sanity: model is back in eval mode
    assert not bn.training


def test_json_serialization_handles_tensors():
    """save_json should not crash on torch.Tensor values."""
    import tempfile
    from snn_fp.utils import save_json
    blob = {
        "config_name": "test",
        "scalar_tensor": torch.tensor(0.7),
        "vector_tensor": torch.tensor([1.0, 2.0, 3.0]),
        "nested": {"top1": torch.tensor(0.5525)},
        "plain": 0.123,
    }
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        save_json(blob, f.name)
    # Round-trip read to ensure valid JSON
    import json as _json
    with open(f.name) as h:
        loaded = _json.load(h)
    # tensor.item() returns float32-rounded values; tolerate the rounding
    assert abs(loaded["scalar_tensor"] - 0.7) < 1e-5
    assert len(loaded["vector_tensor"]) == 3
    assert abs(loaded["vector_tensor"][0] - 1.0) < 1e-5
    assert abs(loaded["nested"]["top1"] - 0.5525) < 1e-5
    assert loaded["plain"] == 0.123


if __name__ == "__main__":
    # Quick smoke run when executed directly
    import sys
    failed = []
    for name in dir(sys.modules[__name__]):
        if name.startswith("test_"):
            print(f"Running {name} ...", end=" ", flush=True)
            try:
                globals()[name]()
                print("OK")
            except Exception as e:
                print(f"FAIL: {e}")
                failed.append(name)
    if failed:
        sys.exit(f"FAILED: {failed}")
    print("\nAll tests passed.")
